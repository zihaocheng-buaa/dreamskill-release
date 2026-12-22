"""Internal PydanticAI + OpenAI SDK adapter with raw termination, usage, and HTTP tracing."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
import contextvars
from dataclasses import dataclass, field
import json
import time
from typing import Any, Literal

import httpx
from openai.types import chat
from openai.types.chat import ChatCompletionChunk
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIStreamedResponse, _ChatCompletion
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.settings import ModelSettings

from dreamskill.contracts.runs import CallAttempt, HttpAttemptRecord
from dreamskill.contracts.types import RunFailure, TokenUsage
from dreamskill.json_input import model_json_text
from dreamskill.storage.runs import redact

DeliveryMode = Literal["text", "native", "tool"]

class RawTerminationError(RuntimeError):
    """Raised when the raw provider completion violates termination or protocol invariants."""

    def __init__(
        self,
        kind: Literal["refusal", "truncated", "incomplete", "invalid_output", "repair_exhausted"],
        message: str,
    ) -> None:
        self.kind = kind
        super().__init__(message)


class RetryableOutput(RawTerminationError):
    """A provider-confirmed empty or length-limited completion, before tool dispatch."""

    @property
    def feedback(self) -> str:
        if self.kind == "truncated":
            return "The previous output reached the length limit. Return a shorter, complete result."
        return "The previous output was empty. Return the complete requested result."


def json_safe(value: Any) -> Any:
    """Convert wire payloads into plain JSON-compatible structures for strict CallRecord archiving."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def parse_raw_usage(raw_usage: Any) -> tuple[int, int, int] | None:
    """Extract (input_tokens, output_tokens, total_tokens) from raw OpenAI CompletionUsage.

    Preserves explicit zeros and differing reported totals; derives total_tokens from
    input_tokens + output_tokens when total_tokens is omitted/None.
    """
    if raw_usage is None:
        return None
    if isinstance(raw_usage, Mapping):
        prompt = raw_usage.get("prompt_tokens")
        completion = raw_usage.get("completion_tokens")
        total = raw_usage.get("total_tokens")
    else:
        prompt = getattr(raw_usage, "prompt_tokens", None)
        completion = getattr(raw_usage, "completion_tokens", None)
        total = getattr(raw_usage, "total_tokens", None)

    if type(prompt) is not int or type(completion) is not int or prompt < 0 or completion < 0:
        return None
    if total is None:
        return (prompt, completion, prompt + completion)
    if type(total) is not int or total < 0:
        return None
    return (prompt, completion, total)


def _extract_raw_reasoning(obj: Any) -> str | None:
    for field_name in ("reasoning_content", "reasoning"):
        value = getattr(obj, field_name, None)
        if isinstance(value, str) and value:
            return value
    return None


def _extract_error_response_usage(content: bytes) -> tuple[int, int, int] | None:
    """Extract raw token usage from an HTTP error JSON body when the server reports it."""
    if not content:
        return None
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    parsed = parse_raw_usage(payload.get("usage"))
    if parsed is not None:
        return parsed
    err_obj = payload.get("error")
    if isinstance(err_obj, Mapping):
        return parse_raw_usage(err_obj.get("usage"))
    return None


@dataclass
class HttpAttempt:
    retry_count: int
    sent: bool = False
    status_code: int | None = None
    raw_usage: tuple[int, int, int] | None = None

    def token_usage(self) -> TokenUsage:
        if not self.sent:
            return TokenUsage()
        if self.raw_usage is not None:
            in_tok, out_tok, total_tok = self.raw_usage
            return TokenUsage(
                calls=1,
                missing_usage_calls=0,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
            )
        return TokenUsage(calls=1, missing_usage_calls=1)

    def to_record(self) -> HttpAttemptRecord:
        return HttpAttemptRecord(
            retry_count=self.retry_count,
            status_code=self.status_code,
            usage=self.token_usage(),
        )


@dataclass
class AttemptState:
    attempt_number: int
    repair_feedback: str | None = None
    request_messages: list[dict[str, Any]] = field(default_factory=list)
    transport_attempts: list[HttpAttempt] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    saw_content: bool = False
    reasoning_parts: list[str] = field(default_factory=list)
    reasoning_provided: bool = False
    refusal_parts: list[str] = field(default_factory=list)
    tool_calls_by_index: dict[int, dict[str, str]] = field(default_factory=dict)
    saw_function_call: bool = False
    raw_role: str | None = None
    raw_finish_reason: str | None = None
    seen_choice_indices: set[int] = field(default_factory=set)
    chunk_count: int = 0
    parsed_output: Any = None
    validation_error: str | None = None
    status: Literal["running", "succeeded", "failed", "cancelled"] = "running"
    error: RunFailure | None = None
    finalized: bool = False

    def token_usage(self) -> TokenUsage:
        total = TokenUsage()
        for item in self.transport_attempts:
            if item.sent:
                total = total + item.token_usage()
        return total

    def record_raw_usage(self, raw_usage: Any) -> None:
        if raw_usage is None:
            return
        parsed = parse_raw_usage(raw_usage)
        if parsed is not None and self.transport_attempts:
            self.transport_attempts[-1].raw_usage = parsed

    def observe_completion(self, response: chat.ChatCompletion) -> None:
        self.record_raw_usage(getattr(response, "usage", None))
        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or len(choices) != 1:
            count = len(choices) if isinstance(choices, list) else type(choices).__name__
            raise RawTerminationError("invalid_output", f"expected exactly one completion choice, got {count}")
        choice = choices[0]
        idx = getattr(choice, "index", 0)
        if type(idx) is not int or idx != 0:
            raise RawTerminationError("invalid_output", f"unexpected completion choice index: {idx!r}")
        self.seen_choice_indices.add(idx)
        self.raw_finish_reason = getattr(choice, "finish_reason", None)
        msg = getattr(choice, "message", None)
        if msg is None:
            raise RawTerminationError("invalid_output", "completion choice has no message object")
        self.raw_role = getattr(msg, "role", None)
        refusal = getattr(msg, "refusal", None)
        if isinstance(refusal, str) and refusal:
            self.refusal_parts.append(refusal)
        reasoning = _extract_raw_reasoning(msg)
        if reasoning is not None:
            self.reasoning_provided = True
            self.reasoning_parts.append(reasoning)
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            self.saw_content = True
            self.text_parts.append(content)
        tool_calls = getattr(msg, "tool_calls", None) or ()
        for pos, tc in enumerate(tool_calls):
            fn = getattr(tc, "function", None)
            self.tool_calls_by_index[pos] = {
                "id": getattr(tc, "id", "") or "",
                "name": (getattr(fn, "name", "") or "") if fn is not None else "",
                "arguments": (getattr(fn, "arguments", "") or "") if fn is not None else "",
            }
        if getattr(msg, "function_call", None) is not None:
            self.saw_function_call = True

    def observe_stream_chunk(self, chunk: ChatCompletionChunk) -> None:
        self.chunk_count += 1
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            self.record_raw_usage(chunk_usage)
        for choice in getattr(chunk, "choices", None) or ():
            idx = getattr(choice, "index", 0)
            if type(idx) is int:
                self.seen_choice_indices.add(idx)
            delta = getattr(choice, "delta", None)
            if delta is not None:
                role = getattr(delta, "role", None)
                if isinstance(role, str) and role and self.raw_role is None:
                    self.raw_role = role
                refusal = getattr(delta, "refusal", None)
                if isinstance(refusal, str) and refusal:
                    self.refusal_parts.append(refusal)
                reasoning = _extract_raw_reasoning(delta)
                if reasoning is not None:
                    self.reasoning_provided = True
                    self.reasoning_parts.append(reasoning)
                content = getattr(delta, "content", None)
                if isinstance(content, str):
                    self.saw_content = True
                    self.text_parts.append(content)
                for tc in getattr(delta, "tool_calls", None) or ():
                    tc_idx = getattr(tc, "index", None)
                    key = tc_idx if type(tc_idx) is int else len(self.tool_calls_by_index)
                    entry = self.tool_calls_by_index.setdefault(key, {"id": "", "name": "", "arguments": ""})
                    tc_id = getattr(tc, "id", None)
                    if isinstance(tc_id, str) and tc_id:
                        entry["id"] = tc_id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        fn_name = getattr(fn, "name", None)
                        if isinstance(fn_name, str) and fn_name:
                            entry["name"] += fn_name
                        fn_args = getattr(fn, "arguments", None)
                        if isinstance(fn_args, str) and fn_args:
                            entry["arguments"] += fn_args
                if getattr(delta, "function_call", None) is not None:
                    self.saw_function_call = True
            finish = getattr(choice, "finish_reason", None)
            if finish is not None:
                self.raw_finish_reason = finish

    def check_raw_termination(self, mode: DeliveryMode, *, streamed: bool) -> None:
        if self.refusal_parts:
            raise RawTerminationError("refusal", f"model refused response: {''.join(self.refusal_parts)}")
        if self.raw_finish_reason == "content_filter":
            raise RawTerminationError("refusal", "content filter triggered (finish_reason='content_filter')")
        if streamed and not self.seen_choice_indices:
            raise RawTerminationError("incomplete", "streaming response contained no completion choices")
        if len(self.seen_choice_indices) > 1 or (self.seen_choice_indices and 0 not in self.seen_choice_indices):
            raise RawTerminationError(
                "invalid_output", f"unexpected completion choice indices: {sorted(self.seen_choice_indices)}"
            )
        if self.raw_role is not None and self.raw_role != "assistant":
            raise RawTerminationError("invalid_output", f"unexpected assistant message role: {self.raw_role!r}")
        if self.raw_finish_reason == "length":
            raise RetryableOutput("truncated", "model response truncated (finish_reason='length')")
        if self.raw_finish_reason is None:
            raise RawTerminationError("incomplete", "incomplete model response: missing finish_reason")
        allowed = {"tool_calls", "stop"} if mode == "tool" else {"stop"}
        if self.raw_finish_reason not in allowed:
            raise RawTerminationError("invalid_output", f"unexpected finish_reason: {self.raw_finish_reason!r}")
        if self.saw_function_call:
            raise RawTerminationError("invalid_output", "unexpected legacy function_call in response")
        if self.tool_calls_by_index and mode != "tool":
            raise RawTerminationError("invalid_output", f"unexpected tool call in {mode} response")
        if self.raw_finish_reason == "stop" and not self.tool_calls_by_index and not "".join(self.text_parts).strip():
            if self.reasoning_provided:
                raise RetryableOutput("invalid_output", "thinking-only response has no visible assistant text")
            raise RetryableOutput("invalid_output", "missing visible assistant text content")

    def merge_model_response(self, response: ModelResponse) -> None:
        """Backfill partial text, reasoning, or tool calls from a captured PydanticAI ModelResponse."""
        if not self.text_parts:
            texts = [part.content for part in response.parts if isinstance(part, TextPart) and part.content]
            if texts:
                self.saw_content = True
                self.text_parts.extend(texts)
        if not self.reasoning_provided:
            thoughts = [part.content for part in response.parts if isinstance(part, ThinkingPart) and part.content]
            if thoughts:
                self.reasoning_provided = True
                self.reasoning_parts.extend(thoughts)
        if not self.tool_calls_by_index:
            tool_parts = [part for part in response.parts if isinstance(part, ToolCallPart)]
            for pos, part in enumerate(tool_parts):
                self.tool_calls_by_index[pos] = {
                    "id": part.tool_call_id or "",
                    "name": part.tool_name,
                    "arguments": part.args_as_json_str() if part.args is not None else "",
                }

    def to_call_attempt(self) -> CallAttempt:
        tool_calls = [dict(self.tool_calls_by_index[idx]) for idx in sorted(self.tool_calls_by_index)]
        response_text = "".join(self.text_parts) if (self.saw_content or self.text_parts) else None
        reasoning_content = "".join(self.reasoning_parts) if self.reasoning_provided else None
        sent_records = [item.to_record() for item in self.transport_attempts if item.sent]
        return CallAttempt(
            attempt_number=self.attempt_number,
            http_attempts=len(sent_records),
            transport_attempts=sent_records,
            request_messages=self.request_messages,
            tool_calls=tool_calls,
            response_text=response_text,
            parsed_output=self.parsed_output,
            reasoning_provided=self.reasoning_provided,
            reasoning_content=reasoning_content,
            repair_feedback=self.repair_feedback,
            status=self.status,
            usage=self.token_usage(),
            error=self.error,
        )


@dataclass
class CallTrace:
    """Task-local trace binding HTTP attempts, raw stream chunks, and logical repair attempts."""

    mode: DeliveryMode
    streamed: bool
    stage: str
    call_id: str
    deadline: float
    secrets: tuple[str, ...]
    attempts: list[AttemptState] = field(default_factory=list)
    current: AttemptState | None = None
    pending_repair: str | None = None

    def retry_output(self, error: RetryableOutput, limit: int) -> bool:
        if sum(item.status == "failed" for item in self.attempts) >= limit:
            return False
        self.finalize_current(status="failed", error=RunFailure(
            kind=error.kind, message=str(error), stage=self.stage, call_id=self.call_id,
        ))
        self.pending_repair = error.feedback
        return True

    def begin_attempt(self, *, repair_feedback: str | None = None) -> AttemptState:
        attempt = AttemptState(attempt_number=len(self.attempts) + 1, repair_feedback=repair_feedback or self.pending_repair)
        self.pending_repair = None
        self.attempts.append(attempt)
        self.current = attempt
        return attempt

    def finalize_current(
        self,
        *,
        status: Literal["succeeded", "failed", "cancelled"],
        error: RunFailure | None = None,
    ) -> None:
        if self.current is None or self.current.finalized:
            return
        self.current.status = status
        self.current.error = error
        self.current.finalized = True

    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for attempt in self.attempts:
            total = total + attempt.token_usage()
        return total


ACTIVE_TRACE: contextvars.ContextVar[CallTrace | None] = contextvars.ContextVar(
    "dreamskill_runtime_active_trace", default=None
)


def explicit_openai_profile() -> OpenAIModelProfile:
    """Chat Completions profile that forwards configured temperature and reasoning_effort faithfully."""
    return OpenAIModelProfile(
        json_schema_transformer=OpenAIJsonSchemaTransformer,
        supports_json_schema_output=True,
        supports_json_object_output=True,
        supports_inline_system_prompts=True,
        openai_system_prompt_role=None,
        openai_supports_reasoning=False,
        openai_supports_strict_tool_definition=True,
        openai_supports_tool_choice_required=True,
    )


class DreamSkillStreamedResponse(OpenAIStreamedResponse):
    """OpenAI SSE response wrapper that observes raw chunks for usage, termination, and partial evidence."""

    async def _validate_response(self) -> AsyncIterator[ChatCompletionChunk]:
        trace = ACTIVE_TRACE.get()
        attempt = trace.current if trace is not None else None
        async for chunk in self._response:
            if attempt is not None:
                attempt.observe_stream_chunk(chunk)
            yield chunk


class DreamSkillOpenAIChatModel(OpenAIChatModel):
    """OpenAIChatModel preserving wire messages, raw termination, and raw token usage."""

    @property
    def _streamed_response_cls(self) -> type[OpenAIStreamedResponse]:
        return DreamSkillStreamedResponse

    async def _map_messages(
        self,
        messages: Sequence[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        *,
        model_settings: ModelSettings | None = None,
    ) -> list[chat.ChatCompletionMessageParam]:
        mapped = await super()._map_messages(
            messages, model_request_parameters, model_settings=model_settings
        )
        if model_request_parameters.output_mode == "native":
            output_object = model_request_parameters.output_object
            assert output_object is not None
            schema_text = json.dumps(
                output_object.json_schema, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            instructions = (
                "Return exactly one JSON object conforming to the JSON Schema below. "
                "Do not include prose or Markdown fences.\nJSON Schema:\n" + schema_text
            )
            if mapped and mapped[0]["role"] == "system":
                mapped[0]["content"] = f"{mapped[0]['content']}\n\n{instructions}"
            else:
                mapped.insert(0, {"role": "system", "content": instructions})
        trace = ACTIVE_TRACE.get()
        if trace is not None and trace.current is not None:
            trace.current.request_messages = json_safe(mapped)
        return mapped

    def _validate_completion(self, response: chat.ChatCompletion) -> _ChatCompletion:
        dumped = response.model_dump()
        raw_usage = dumped.get("usage")
        if raw_usage is not None:
            parsed = parse_raw_usage(raw_usage)
            if parsed is None:
                dumped["usage"] = None
            elif raw_usage.get("total_tokens") is None:
                dumped["usage"] = {**raw_usage, "total_tokens": parsed[2]}
        return _ChatCompletion.model_validate(dumped)

    def _process_response(self, response: chat.ChatCompletion | str) -> ModelResponse:
        if not isinstance(response, chat.ChatCompletion):
            raise RawTerminationError("invalid_output", "service returned non-ChatCompletion response")
        trace = ACTIVE_TRACE.get()
        if trace is not None and trace.current is not None:
            trace.current.observe_completion(response)
            trace.current.check_raw_termination(trace.mode, streamed=False)
        return super()._process_response(response)


def _extract_retry_feedback(messages: Sequence[ModelMessage]) -> str | None:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, ModelRequest):
        return None
    prompts = [part.model_response() for part in last.parts if isinstance(part, RetryPromptPart)]
    return "\n\n".join(prompts) if prompts else None


class DeliveryCapability(AbstractCapability[Any]):
    """Enforces shared delivery deadline, tracks repair transitions, and checks streamed termination."""

    def __init__(self, trace: CallTrace, max_repairs: int) -> None:
        super().__init__()
        self._trace = trace
        self._max_repairs = max_repairs

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        repair_feedback = _extract_retry_feedback(request_context.messages)
        if self._trace.current is not None and not self._trace.current.finalized:
            reason = self._trace.current.validation_error or repair_feedback or "output validation failed"
            self._trace.finalize_current(
                status="failed",
                error=RunFailure(
                    kind="invalid_output",
                    message=redact(reason, self._trace.secrets),
                    stage=self._trace.stage,
                    call_id=self._trace.call_id,
                ),
            )
        if len(self._trace.attempts) > self._max_repairs:
            raise RawTerminationError("repair_exhausted", repair_feedback or "output repair limit reached")
        remaining = self._trace.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("shared delivery deadline exhausted before model request")
        self._trace.begin_attempt(repair_feedback=repair_feedback)
        settings = dict(request_context.model_settings or {})
        settings["timeout"] = remaining
        request_context.model_settings = settings
        return request_context

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        attempt = self._trace.current
        if attempt is not None:
            attempt.merge_model_response(response)
            if self._trace.streamed:
                attempt.check_raw_termination(self._trace.mode, streamed=True)
            for part in response.parts:
                if self._trace.mode == "native" and isinstance(part, TextPart):
                    part.content = model_json_text(part.content)
                if self._trace.mode == "tool" and isinstance(part, ToolCallPart) and isinstance(part.args, str):
                    part.args = model_json_text(part.args)
        return response


class _ErrorUsageStream(httpx.AsyncByteStream):
    """Observe error bodies when read, including responses the SDK closes before retrying."""

    def __init__(self, response: httpx.Response, attempt: HttpAttempt):
        self.stream = response.stream
        self.headers = response.headers
        self.attempt = attempt
        self.started = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started = True
        body = bytearray()
        async for chunk in self.stream:
            body.extend(chunk)
            yield chunk
        try:
            decoded = httpx.Response(200, headers=self.headers, content=bytes(body)).content
        except httpx.DecodingError:
            return
        self.attempt.raw_usage = _extract_error_response_usage(decoded)

    async def aclose(self) -> None:
        try:
            if not self.started:
                try:
                    async for _ in self:
                        pass
                except httpx.RequestError:
                    pass
        finally:
            await self.stream.aclose()


def build_traced_http_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient that records only genuinely sent HTTP attempts per active CallTrace."""

    async def on_request(request: httpx.Request) -> None:
        trace = ACTIVE_TRACE.get()
        if trace is None or trace.current is None:
            return
        retry_raw = request.headers.get("x-stainless-retry-count", "0")
        retry_count = int(retry_raw) if retry_raw.isdigit() else 0
        http_attempt = HttpAttempt(retry_count=retry_count)
        trace.current.transport_attempts.append(http_attempt)
        request.extensions["dreamskill_http_attempt"] = http_attempt

        existing_trace = request.extensions.get("trace")

        model_headers = False

        async def on_trace(event_name: str, info: dict[str, Any]) -> None:
            nonlocal model_headers
            if event_name.endswith(".send_request_headers.started"):
                model_headers = info["request"].method == request.method.encode("ascii")
            elif event_name.endswith(".send_request_headers.complete") and model_headers:
                http_attempt.sent = True
            if existing_trace is not None:
                await existing_trace(event_name, info)

        request.extensions["trace"] = on_trace

    async def on_response(response: httpx.Response) -> None:
        http_attempt = response.request.extensions.get("dreamskill_http_attempt")
        if isinstance(http_attempt, HttpAttempt):
            http_attempt.sent = True
            http_attempt.status_code = response.status_code
            if response.status_code >= 400:
                response.stream = _ErrorUsageStream(response, http_attempt)

    return httpx.AsyncClient(
        transport=transport, trust_env=transport is None,
        event_hooks={"request": [on_request], "response": [on_response]},
    )
