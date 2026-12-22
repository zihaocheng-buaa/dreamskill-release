"""Trajectory-owned, independently configured method and environment model calls."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from inspect import isawaitable
import json
import re
from typing import Annotated, Any, Self
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI
from pydantic import ConfigDict, Field, model_validator

from eval import ModelConfig, Phase
from eval._client import REPLY_GENERATION_ROLE, RETRY_DELAYS, STRUCTURED_OBSERVER, _AttemptFailure
from eval._completion_transport import UNKNOWN_OUTCOME, CompletionTransport, TrackedOpenAI, _build_tracked_http_client
from eval.types import FrozenModel, NonEmptyText, ReasoningEffort

from .context import ContextBudget
from .models_evidence import CallScope, EvidenceWriteError, ModelCallError, Purpose, Record, summarize_calls

__all__ = ["CompletionTruncated", "MethodModel", "ModelCallError", "ModelServices", "ModelSettings", "summarize_calls"]

_SAMPLING_FIELDS = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"}


class CompletionTruncated(ModelCallError):
    """The provider reported a length limit. The partial answer is never delivered."""


class InvalidOutput(ValueError):
    """A method's output parser rejected a completed generation before any state was changed."""

    def __init__(self, message: str, *, raw_text: str | None = None, retry_feedback: str | None = None):
        super().__init__(message)
        self.raw_text = raw_text
        self.retry_feedback = retry_feedback


class ChatTemplateSettings(FrozenModel):
    reasoning_effort: ReasoningEffort
    preserve_thinking: bool | None = Field(default=None, exclude_if=lambda v: v is None)


class ModelSettings(ModelConfig):
    """Explicit reasoning policy for a single OpenAI-compatible chat endpoint."""

    model_config = ConfigDict(hide_input_in_errors=True, allow_inf_nan=False)
    thinking: bool | None = None
    context_window: int | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    replay_safe_inference: bool = Field(default=False, strict=True, exclude_if=lambda v: not v)
    retry_timeout_seconds: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    connect_timeout_seconds: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    expected_response_model: NonEmptyText | None = None
    chat_template_kwargs: ChatTemplateSettings | None = Field(default=None, exclude_if=lambda v: v is None)
    temperature: Annotated[float, Field(ge=0, le=2)] | None = Field(default=None, exclude_if=lambda v: v is None)
    top_p: Annotated[float, Field(ge=0, le=1)] | None = Field(default=None, exclude_if=lambda v: v is None)
    top_k: Annotated[int, Field(ge=-1)] | None = Field(default=None, exclude_if=lambda v: v is None)
    min_p: Annotated[float, Field(ge=0, le=1)] | None = Field(default=None, exclude_if=lambda v: v is None)
    presence_penalty: Annotated[float, Field(ge=-2, le=2)] | None = Field(default=None, exclude_if=lambda v: v is None)
    repetition_penalty: Annotated[float, Field(gt=0)] | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _check_controls(self) -> Self:
        if sum(value is not None for value in (self.thinking, self.reasoning_effort, self.chat_template_kwargs)) != 1:
            raise ValueError("provide exactly one of thinking, reasoning_effort or chat_template_kwargs")
        if self.stream:
            raise ValueError("metered Chat Completions require stream=false")
        return self

    def extra_reasoning_body(self) -> dict[str, Any]:
        if self.thinking is not None:
            return {"thinking": {"type": "enabled" if self.thinking else "disabled"}}
        if self.chat_template_kwargs is not None:
            return {"chat_template_kwargs": self.chat_template_kwargs.model_dump()}
        return {}

    def sampling_body(self) -> dict[str, Any]:
        return self.model_dump(include=_SAMPLING_FIELDS)

    def environment_config(self) -> ModelConfig:
        base_url, _ = self.resolve_endpoint()
        return ModelConfig.model_validate({
            **self.model_dump(include=set(ModelConfig.model_fields)), "base_url": base_url,
        })


@dataclass
class _MethodScope(CallScope):
    closed: bool = False


class MethodModel:
    """The only model capability given to a method. Accounting stays with the runner."""

    def __init__(
        self, settings: ModelSettings, client: AsyncOpenAI, scope: ContextVar[_MethodScope | None],
        *, auto_recover: bool = False,
    ) -> None:
        self._settings = settings
        self._client = client
        self._scope = scope
        self._auto_recover = auto_recover
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self.budget = ContextBudget.load(settings)
        self._closing = False
        self._active: dict[asyncio.Task, tuple[_MethodScope, asyncio.Future[None]]] = {}

    @property
    def model(self) -> str:
        return self._settings.model

    @property
    def concurrency(self) -> int:
        return self._settings.concurrency

    def transport(
        self, role: str, *, purpose: Purpose | None = None, native_repair: bool = False,
    ) -> httpx.AsyncBaseTransport:
        """Bind an SDK's chat requests to this trajectory, including retries and evidence."""
        return _SDKTransport(self, role, purpose, native_repair=native_repair)

    async def complete(
        self, role: str, messages: Sequence[dict[str, Any]], *, purpose: Purpose | None = None, **options: Any,
    ) -> str | dict[str, Any]:
        """Return text or an assistant tool-call message without adding or rewriting history."""
        answer, _ = await self._generate(role, purpose, {"messages": messages, **options})
        return answer

    async def parsed[T](
        self, role: str, messages: Sequence[dict[str, Any]], parse: Callable[[str], T | Awaitable[T]], *,
        purpose: Purpose | None = None, **options: Any,
    ) -> T:
        """Validate a generation before committing it, sharing the physical request retry limit."""
        result, _ = await self._generate(role, purpose, {"messages": messages, **options}, parse=parse)
        return result

    def _prepare(self, body: dict[str, Any]) -> dict[str, Any]:
        settings = self._settings
        options = deepcopy(body)
        if options.pop("model", self.model) != self.model:
            raise ValueError("method model override is not allowed")
        if options.pop("stream", False) is not False or options.get("n", 1) != 1:
            raise ValueError("expected a single non-streaming completion")
        if options.pop("reasoning_effort", settings.reasoning_effort) != settings.reasoning_effort:
            raise ValueError("reasoning_effort differs from the configured method")
        reasoning = settings.extra_reasoning_body()
        for name in ("thinking", "chat_template_kwargs"):
            if options.pop(name, reasoning.get(name)) != reasoning.get(name):
                raise ValueError(f"{name} differs from the configured method")
        sampling = settings.sampling_body()
        for name in _SAMPLING_FIELDS | {"max_tokens", "max_completion_tokens", "seed", "frequency_penalty"}:
            options.pop(name, None)
        if {"extra_body", "extra_headers", "extra_query", "timeout", "stream_options"} & options.keys():
            raise ValueError("method transport and extra fields are managed by the runner")
        if options.get("tools") is not None and not isinstance(options["tools"], (list, tuple)):
            raise ValueError("provide a sequence of tool definitions")
        messages = options.get("messages")
        if not isinstance(messages, (tuple, list)) or not messages:
            raise ValueError("provide a nonempty sequence of chat messages")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "user", "assistant", "system", "developer", "tool", "function",
            ):
                raise ValueError("invalid chat message role")
        options["model"] = self.model
        if settings.reasoning_effort is not None:
            options["reasoning_effort"] = settings.reasoning_effort
        if reasoning or sampling:
            options["extra_body"] = {**reasoning, **sampling}
        if settings.max_completion_tokens is not None:
            options[settings.token_limit_param()] = settings.max_completion_tokens
        return options

    async def _generate(
        self, role: str, purpose: Purpose | None, body: dict[str, Any], *, parse: Callable | None = None,
        native_repair: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        scope = self._scope.get()
        if scope is None or scope.closed or self._closing or self._client.is_closed():
            raise RuntimeError("method call requires an active model scope")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", role):
            raise ValueError("use a static identifier for the model role")
        if purpose not in (None, "answer", "mixed", "update"):
            raise ValueError("invalid method call purpose")
        request = self._prepare(body)
        task = asyncio.current_task()
        finished = asyncio.get_running_loop().create_future()
        self._active[task] = (scope, finished)
        try:
            return await self._request(scope, role, purpose, request, parse, native_repair=native_repair)
        finally:
            del self._active[task]
            finished.set_result(None)

    async def _shutdown(self, scope: _MethodScope | None = None) -> None:
        """Seal one response or the whole trajectory and wait for the matching accounting."""
        if scope is None:
            self._closing = True
        else:
            scope.closed = True
        current = asyncio.current_task()
        pending = [
            (task, done) for task, (owner, done) in self._active.items()
            if task is not current and (scope is None or owner is scope)
        ]
        if pending:
            for task, _ in pending:
                task.cancel()
            drained = asyncio.gather(*(done for _, done in pending))
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                await drained
                raise

    async def _request(
        self, scope: CallScope, role: str, purpose: Purpose | None, request: dict[str, Any],
        parse: Callable | None, *, native_repair: bool,
    ) -> tuple[Any, dict[str, Any]]:
        call_id = uuid4().hex
        allow_tools = bool(request.get("tools")) and request.get("tool_choice") != "none"
        original_messages = request["messages"]
        attempt = 1
        while True:
            retry_empty_limit = False
            try:
                with scope.attempt(
                    role, call_id, attempt, purpose, expected_response_model=self._settings.expected_response_model,
                ) as wire:
                    if self.budget is not None:
                        self.budget.check(request["messages"], request.get("tools"))
                    timeout = self._settings.timeout_seconds
                    if attempt > 1 and self._settings.retry_timeout_seconds is not None:
                        timeout = self._settings.retry_timeout_seconds
                    connect = self._settings.connect_timeout_seconds or timeout
                    async with self._semaphore, asyncio.timeout(timeout):
                        response = await self._client.chat.completions.create(
                            **request, timeout=httpx.Timeout(timeout, connect=min(connect, timeout)),
                        )
                    if len(response.choices) == 1:
                        choice = response.choices[0]
                        message = choice.message
                        blank = (
                            "content" in message.model_fields_set
                            and not message.tool_calls and message.function_call is None and not message.refusal
                            and (message.content is None or isinstance(message.content, str) and not message.content.strip())
                        )
                        empty = blank and choice.finish_reason == "stop"
                        if native_repair and (choice.finish_reason == "length" or empty):
                            return None, wire.body
                        if empty:
                            raise InvalidOutput(f"{role} expected nonempty text")
                        retry_empty_limit = (
                            blank and choice.finish_reason == "length" and self._auto_recover
                            and self._settings.replay_safe_inference and (purpose or scope.purpose) == "answer"
                        )
                    if response.choices and response.choices[0].finish_reason == "length":
                        raise CompletionTruncated("model output reached the token limit")
                    answer = CompletionTransport._extract_completion(response, allow_tools=allow_tools)
                    if parse is not None and isinstance(answer, str):
                        try:
                            answer = parse(answer)
                        except ValueError as exc:
                            if self._auto_recover and isinstance(exc, InvalidOutput):
                                raise
                            raise InvalidOutput(str(exc), raw_text=answer) from exc
                        if isawaitable(answer):
                            answer = await answer
                    return answer, wire.body
            except (InvalidOutput, CompletionTruncated) as exc:
                if attempt > self._settings.max_retries:
                    raise
                if parse is None and isinstance(exc, CompletionTruncated) and not retry_empty_limit:
                    raise
                if isinstance(exc, InvalidOutput) and exc.retry_feedback:
                    last = original_messages[-1]
                    request["messages"] = [
                        *original_messages[:-1],
                        {**last, "content": last["content"] + "\n\n" + exc.retry_feedback},
                    ]
                attempt += 1
                continue
            except APIStatusError as exc:
                transient = exc.status_code in (408, 409, 429) or exc.status_code >= 500
                error = ModelCallError(f"model request failed with HTTP {exc.status_code}", status_code=exc.status_code)
            except (APIConnectionError, httpx.RequestError, TimeoutError) as exc:
                if wire.outcome_unknown and (
                    not self._settings.replay_safe_inference or attempt > self._settings.max_retries
                ):
                    raise ModelCallError(UNKNOWN_OUTCOME) from None
                transient = True
                error = ModelCallError(type(exc).__name__)
            except (APIError, ValueError, TypeError, AttributeError) as exc:
                raise ModelCallError(f"invalid model request or completion ({type(exc).__name__})") from None
            if not transient or attempt > self._settings.max_retries:
                raise error
            await asyncio.sleep(RETRY_DELAYS[attempt - 1])
            attempt += 1


class _SDKTransport(httpx.AsyncBaseTransport):
    def __init__(self, method: MethodModel, role: str, purpose: Purpose | None, *, native_repair: bool) -> None:
        self.method = method
        self.role = role
        self.purpose = purpose
        self.native_repair = native_repair

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            raise ValueError("only POST chat completions are supported")
        body = json.loads(await request.aread())
        if not isinstance(body, dict) or "model" not in body:
            raise ValueError("SDK request requires an explicit model")
        try:
            _, response = await self.method._generate(self.role, self.purpose, body, native_repair=self.native_repair)
        except (ModelCallError, InvalidOutput, EvidenceWriteError) as exc:
            status_code = (exc.status_code or 502) if isinstance(exc, ModelCallError) else 500
            return httpx.Response(
                status_code, json={"error": {"message": str(exc)}}, headers={"x-should-retry": "false"},
            )
        return httpx.Response(200, json=response)


class ModelServices:
    """Own the method client and journal for one trajectory. EvalEnv owns its online clients."""

    def __init__(
        self, method: ModelSettings, simulator: ModelSettings, *,
        rubric_check: ModelSettings | None = None,
        rubric_check_reasoning_effort: ReasoningEffort | None = None,
        rubric_check_max_tokens: int | None = None,
        rubric_check_retry_max_tokens: int | None = None,
        record: Callable[[Record], None] | None = None,
        trace: Callable[[Record], None] | None = None,
        start: Callable[[Record], None] | None = None,
        auto_recover: bool = False,
    ) -> None:
        self.simulator = simulator.environment_config()
        self.rubric_check = rubric_check.environment_config() if rubric_check is not None else None
        judge = rubric_check if rubric_check is not None else simulator
        self._simulator_response_model = simulator.expected_response_model
        self._rubric_response_model = judge.expected_response_model
        self._simulator_body = {**simulator.extra_reasoning_body(), **simulator.sampling_body()}
        rubric_reasoning = (
            {"reasoning_effort": rubric_check_reasoning_effort}
            if rubric_check_reasoning_effort is not None else judge.extra_reasoning_body()
        )
        self._rubric_body = {**judge.sampling_body(), **rubric_reasoning}
        if rubric_check_max_tokens is not None:
            self._rubric_body[judge.token_limit_param()] = rubric_check_max_tokens
        self._rubric_retry_limit = rubric_check_retry_max_tokens
        self._record = record
        self._trace = trace
        self._start = start
        self._records: list[Record] = []
        self._scope: ContextVar[_MethodScope | None] = ContextVar("method_scope", default=None)
        base_url, key = method.resolve_endpoint()
        self._client = TrackedOpenAI(
            base_url=base_url, api_key=key, max_retries=0, timeout=method.timeout_seconds,
            http_client=_build_tracked_http_client(
                trust_env=method.trust_env, loopback_attempt_headers=method.loopback_attempt_headers,
            ),
        )
        self.method = MethodModel(method, self._client, self._scope, auto_recover=auto_recover)

    @property
    def records(self) -> list[Record]:
        return deepcopy(self._records)

    def _append(self, row: Record) -> None:
        self._records.append(row)
        if self._record is not None:
            self._record(deepcopy(row))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Cancel and drain managed calls before closing the trajectory's client."""
        try:
            await self.method._shutdown()
        finally:
            await self._client.close()

    async def finish_response(self) -> None:
        """Finalize this response's direct and SDK usage before submitting the reply."""
        scope = self._scope.get()
        if scope is None or scope.purpose != "answer":
            raise RuntimeError("expected an active response scope")
        await self.method._shutdown(scope)

    @contextmanager
    def scope(
        self, phase: Phase, *, session_id: str | None = None, turn: int | None = None, purpose: Purpose = "answer",
    ) -> Iterator[CallScope]:
        """Attribute calls in a method callback without revealing the phase to the method."""
        if purpose not in ("answer", "update", "mixed"):
            raise ValueError("invalid method call purpose")
        scope = _MethodScope(phase, session_id, turn, purpose, self._append, trace=self._trace, start=self._start)
        token = self._scope.set(scope)
        try:
            yield scope
        finally:
            self._scope.reset(token)

    @contextmanager
    def environment(
        self, phase: Phase, *, session_id: str | None = None, turn: int | None = None,
    ) -> Iterator[CallScope]:
        """Instrument Judge and simulated-user calls made inside EvalEnv.step()."""
        truncated_checks: set[str] = set()

        def record(row: Record) -> None:
            if row["role"] == "rubric_check" and row["response"].get("finish_reason") == "length":
                truncated_checks.add(row["call_id"])
            self._append(row)

        scope = CallScope(phase, session_id, turn, "environment", record, trace=self._trace, start=self._start)

        @contextmanager
        def observe(config: ModelConfig, schema: str, call_id: str, attempt: int) -> Iterator[dict[str, Any]]:
            role = {
                "RubricCheckDecision": "rubric_check",
                "RubricCheckOutput": "rubric_check",
                "WithdrawnRubricCheckOutput": "rubric_check",
                "ReplyGenerationOutput": REPLY_GENERATION_ROLE,
                REPLY_GENERATION_ROLE: REPLY_GENERATION_ROLE,
            }.get(schema, "structured")
            if role == "rubric_check":
                expected_config = self.rubric_check or self.simulator
                expected_model = self._rubric_response_model
                body = self._rubric_body
                if call_id in truncated_checks and self._rubric_retry_limit is not None:
                    body = {**body, config.token_limit_param(): self._rubric_retry_limit}
            else:
                expected_config = self.simulator
                expected_model = self._simulator_response_model
                body = self._simulator_body
            if config != expected_config:
                raise RuntimeError(f"active {role} configuration differs from the trajectory")
            try:
                with scope.attempt(role, call_id, attempt, expected_response_model=expected_model):
                    yield body
            except ModelCallError as exc:
                raise _AttemptFailure(str(exc), retryable=False) from None

        token = STRUCTURED_OBSERVER.set(observe)
        try:
            yield scope
        finally:
            STRUCTURED_OBSERVER.reset(token)
