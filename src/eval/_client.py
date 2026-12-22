"""OpenAI-compatible Judge and simulated-user requests with retries and accounting."""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, TypeVar
from uuid import uuid4

import httpx
import json_repair
from openai import APIError, APIStatusError
from pydantic import BaseModel

from ._completion_transport import (
    UNKNOWN_OUTCOME, HttpAttempt, TrackedOpenAI, _ACTIVE_HTTP, _build_tracked_http_client, track_http,
)
from .recorder import redact_secret
from .types import ModelConfig, StrictModel, TokenUsage

RETRY_DELAYS: tuple[float, ...] = (5.0, 10.0, 15.0)

TModel = TypeVar("TModel", bound=BaseModel)
T = TypeVar("T")
REPLY_GENERATION_ROLE = "reply_generation"
AttemptObserver = Callable[[ModelConfig, str, str, int], AbstractContextManager[dict[str, Any] | None]]
STRUCTURED_OBSERVER: ContextVar[AttemptObserver | None] = ContextVar("structured_observer", default=None)


def enforce_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Ensure every object property is listed in `required` for strict structured output."""
    if "properties" in schema:
        schema["required"] = list(schema["properties"].keys())
    for definition in schema.get("$defs", {}).values():
        if isinstance(definition, dict) and "properties" in definition:
            definition["required"] = list(definition["properties"].keys())
    return schema


class StrictSchemaModel(StrictModel):
    """Pydantic model whose exported JSON Schema marks every property required."""

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return enforce_strict_schema(super().model_json_schema(*args, **kwargs))


def structured_system_prompt(system_prompt: str, response_format: dict[str, Any]) -> str:
    """Append JSON Schema guidance so compatible servers without native schema enforcement still comply."""
    schema_text = json.dumps(
        response_format["json_schema"]["schema"],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (
        system_prompt
        + "\n\nReturn exactly one JSON object conforming to the JSON Schema below. "
        + "Do not include prose or Markdown fences.\nJSON Schema:\n"
        + schema_text
    )


@dataclass(frozen=True)
class _CompletionPayload:
    """Normalized single-choice completion data consumed by StructuredLLMClient."""

    content: str | None
    finish_reason: str | None
    has_refusal: bool
    has_tool_call: bool
    choice_count: int


@dataclass
class CallProgress:
    """Mutable attempt and token-usage tracker for a Judge or user request."""

    attempts: int = 0
    attempt_errors: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)


async def _collect_stream_payload(
    stream_resp: Any,
    usage_out: list[Any],
) -> _CompletionPayload:
    """Consume a single-choice OpenAI stream into text, flags, finish_reason, and usage."""
    choice_indices: set[int] = set()
    content_parts: list[str] = []
    saw_content = False
    has_refusal = False
    has_tool_call = False
    finish_reason: str | None = None

    async with stream_resp as active_stream:
        async for chunk in active_stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage_out[0] = chunk_usage

            for choice in getattr(chunk, "choices", None) or ():
                index = getattr(choice, "index", 0)
                if type(index) is not int or index < 0:
                    raise ValueError(f"invalid streaming choice index: {index!r}")
                choice_indices.add(index)
                if len(choice_indices) > 1:
                    continue

                delta = getattr(choice, "delta", None)
                if delta is not None:
                    content = getattr(delta, "content", None)
                    if content is not None:
                        if not isinstance(content, str):
                            raise ValueError("streaming delta content must be a string")
                        saw_content = True
                        content_parts.append(content)
                    refusal = getattr(delta, "refusal", None)
                    if refusal is not None:
                        if not isinstance(refusal, str):
                            raise ValueError("streaming delta refusal must be a string")
                        if refusal:
                            has_refusal = True
                    if getattr(delta, "tool_calls", None) or getattr(delta, "function_call", None) is not None:
                        has_tool_call = True

                chunk_finish = getattr(choice, "finish_reason", None)
                if chunk_finish is not None:
                    finish_reason = chunk_finish

    return _CompletionPayload(
        content="".join(content_parts) if saw_content else None,
        finish_reason=finish_reason,
        has_refusal=has_refusal,
        has_tool_call=has_tool_call,
        choice_count=len(choice_indices),
    )


def _extract_completion_payload(response: Any) -> _CompletionPayload:
    """Extract single-choice completion fields from a non-streaming OpenAI ChatCompletion."""
    choices = getattr(response, "choices", None) or ()
    if len(choices) != 1:
        return _CompletionPayload(
            content=None,
            finish_reason=None,
            has_refusal=False,
            has_tool_call=False,
            choice_count=len(choices),
        )
    choice = choices[0]
    message = choice.message
    return _CompletionPayload(
        content=message.content,
        finish_reason=choice.finish_reason,
        has_refusal=bool(getattr(message, "refusal", None)),
        has_tool_call=bool(getattr(message, "tool_calls", None))
        or getattr(message, "function_call", None) is not None,
        choice_count=1,
    )


class _AttemptFailure(RuntimeError):
    def __init__(self, message: str, *, retryable: bool, validation_error: str | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.validation_error = validation_error


def _reject_non_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"invalid JSON constant: {value}")
    if isinstance(value, dict):
        for entry in value.values():
            _reject_non_finite(entry)
    elif isinstance(value, list):
        for entry in value:
            _reject_non_finite(entry)


def _loads_llm_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty JSON response")
    result = json_repair.loads(text)
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    _reject_non_finite(result)
    return result


def _completion_text(completion: _CompletionPayload, kind: str) -> str:
    if completion.choice_count == 0:
        raise ValueError("completion response contained no choices")
    if completion.choice_count != 1:
        raise ValueError("expected exactly one completion choice")
    if completion.finish_reason is None:
        raise ValueError("incomplete completion response: missing finish_reason")
    if completion.has_tool_call:
        raise ValueError(f"disallowed tool call in {kind} response: {completion.finish_reason}")
    if completion.has_refusal or completion.finish_reason != "stop" or completion.content is None:
        raise ValueError(f"incomplete or invalid {kind} response: {completion.finish_reason}")
    return completion.content


def _parse_text_completion(completion: _CompletionPayload) -> str:
    content = _completion_text(completion, "text")
    if not isinstance(content, str) or not (text := content.strip()):
        raise ValueError("expected non-blank text response")
    return text


def _parse_strict_completion(completion: _CompletionPayload, output_model: type[TModel]) -> TModel:
    raw_obj = _loads_llm_object(_completion_text(completion, "structured"))
    missing = sorted(set(output_model.model_fields) - set(raw_obj))
    if missing:
        raise ValueError(f"{output_model.__name__} response omitted required fields: {missing!r}")
    return output_model.model_validate(raw_obj)


class StructuredLLMClient:
    """Async OpenAI-compatible client for structured judgments and plain text replies."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.base_url, self._api_key = config.resolve_endpoint()
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._client = TrackedOpenAI(
            api_key=self._api_key,
            base_url=self.base_url,
            max_retries=0,
            timeout=config.timeout_seconds,
            http_client=_build_tracked_http_client(
                trust_env=config.trust_env, loopback_attempt_headers=config.loopback_attempt_headers,
            ),
        )
        self._closed = False

    async def __aenter__(self) -> "StructuredLLMClient":
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.close()

    def _build_request(
        self,
        prompt: str,
        payload: str | dict[str, Any],
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        request: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": body},
            ],
        }
        if response_format is not None:
            request["response_format"] = response_format
        if self.config.reasoning_effort is not None:
            request["reasoning_effort"] = self.config.reasoning_effort
        if self.config.max_completion_tokens is not None:
            request[self.config.token_limit_param()] = self.config.max_completion_tokens
        if self.config.stream:
            request["stream"] = True
            request["stream_options"] = {"include_usage": True}
        return request

    def redact(self, text: str) -> str:
        return redact_secret(text, self._api_key)

    async def _call_once(
        self,
        request: dict[str, Any],
        parse: Callable[[_CompletionPayload], T],
        tracker: CallProgress,
        wire: HttpAttempt,
    ) -> T:
        stream_usage: list[Any] = [None]
        completed = False
        observed = wire.validate_response is not None
        try:
            async with self._semaphore, asyncio.timeout(self.config.timeout_seconds):
                raw_response = await self._client.chat.completions.create(**request)
                completion = (
                    await _collect_stream_payload(raw_response, stream_usage)
                    if self.config.stream
                    else _extract_completion_payload(raw_response)
                )
            completed = True
            return parse(completion)
        except APIStatusError as exc:
            status_code = exc.status_code
            retryable = status_code in (408, 409, 429) or status_code >= 500 or (not wire.managed and status_code < 400)
            message = (
                f"model request failed with HTTP {status_code}"
                if observed else f"{type(exc).__name__}: {self.redact(str(exc))}"
            )
            raise _AttemptFailure(message, retryable=retryable) from None
        except (APIError, httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
            if wire.managed and not completed and wire.outcome_unknown:
                raise _AttemptFailure(UNKNOWN_OUTCOME, retryable=False) from None
            message = type(exc).__name__ if observed else f"{type(exc).__name__}: {self.redact(str(exc))}"
            raise _AttemptFailure(
                message, retryable=True, validation_error=message if isinstance(exc, ValueError) else None,
            ) from None
        finally:
            if wire.sent:
                call_usage = TokenUsage.from_openai(stream_usage[0]) if stream_usage[0] is not None else wire.usage
                tracker.attempts += 1
                tracker.usage += call_usage

    async def call_structured(
        self,
        prompt: str,
        payload: str | dict[str, Any],
        output_model: type[TModel],
        validate: Callable[[TModel], None] | None = None,
        *,
        inject_validation_error: bool = False,
        progress: CallProgress | None = None,
    ) -> tuple[TModel | None, str | None, dict[str, Any], TokenUsage]:
        """Request structured output with a Markdown or legacy JSON input body."""
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": output_model.__name__,
                "strict": True,
                "schema": output_model.model_json_schema(),
            },
        }
        if isinstance(payload, dict):
            prompt = structured_system_prompt(prompt, response_format)
        return await self._call(
            prompt, payload, output_model.__name__, lambda completion: _parse_strict_completion(completion, output_model),
            validate, response_format=response_format, inject_validation_error=inject_validation_error, progress=progress,
        )

    async def call_text(
        self,
        prompt: str,
        payload: str,
        validate: Callable[[str], None] | None = None,
        *,
        progress: CallProgress | None = None,
    ) -> tuple[str | None, str | None, dict[str, Any], TokenUsage]:
        """Request one plain text user reply and validate the trimmed response."""
        return await self._call(prompt, payload, REPLY_GENERATION_ROLE, _parse_text_completion, validate, progress=progress)

    async def _call(
        self,
        prompt: str,
        payload: str | dict[str, Any],
        role_or_schema: str,
        parse: Callable[[_CompletionPayload], T],
        validate: Callable[[T], None] | None,
        *,
        response_format: dict[str, Any] | None = None,
        inject_validation_error: bool = False,
        progress: CallProgress | None = None,
    ) -> tuple[T | None, str | None, dict[str, Any], TokenUsage]:
        tracker = progress if progress is not None else CallProgress()
        last_validation_error: str | None = None
        observe = STRUCTURED_OBSERVER.get()
        call_id = uuid4().hex if observe else ""

        for attempt in range(self.config.max_retries + 1):
            attempts_before = tracker.attempts
            call_payload = payload
            if inject_validation_error and last_validation_error is not None:
                call_payload = (
                    f"{payload}\n\n## Previous Attempt Error\n\n{last_validation_error}"
                    if isinstance(payload, str) else {**payload, "previous_attempt_error": last_validation_error}
                )
            try:
                observation = (
                    observe(self.config, role_or_schema, call_id, attempt + 1)
                    if observe else nullcontext()
                )
                with observation as extra_body:
                    request = self._build_request(prompt, call_payload, response_format)
                    if extra_body:
                        request["extra_body"] = extra_body
                    observed_wire = _ACTIVE_HTTP.get() if observe else None
                    tracking = nullcontext(observed_wire) if observed_wire is not None else track_http(
                        managed=isinstance(payload, str),
                    )
                    with tracking as wire:
                        parsed = await self._call_once(request, parse, tracker, wire)
                    if validate is not None:
                        validate(parsed)
                return (
                    parsed,
                    None,
                    {"attempts": tracker.attempts, "attempt_errors": list(tracker.attempt_errors)},
                    tracker.usage,
                )
            except _AttemptFailure as exc:
                last_validation_error = exc.validation_error
                tracker.attempt_errors.append(str(exc))
                if not exc.retryable:
                    break
            except ValueError as exc:
                last_validation_error = self.redact(str(exc))
                kind = "structured" if response_format is not None else "text"
                tracker.attempt_errors.append(f"{kind} validation failed" if observe else last_validation_error)
            except BaseException as exc:
                if tracker.attempts > attempts_before:
                    message = type(exc).__name__
                    if not observe:
                        message += f": {self.redact(str(exc)) or 'cancelled'}"
                    tracker.attempt_errors.append(message)
                raise
            if attempt < self.config.max_retries:
                await asyncio.sleep(RETRY_DELAYS[attempt])

        return (
            None,
            tracker.attempt_errors[-1],
            {"attempts": tracker.attempts, "attempt_errors": list(tracker.attempt_errors)},
            tracker.usage,
        )
