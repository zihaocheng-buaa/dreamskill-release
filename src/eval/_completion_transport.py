"""OpenAI completion transport and per-request accounting for tool-using baseline agents."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
import json
from typing import Any

import httpx
from openai import APIError, APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient

from .types import TokenUsage

UNKNOWN_OUTCOME = "model request outcome unknown after dispatch"


@dataclass
class HttpAttempt:
    """Transient HTTP state for one SDK attempt, including cancellation before a response."""

    managed: bool = False
    sent: bool = False
    request: httpx.Request | None = None
    response: httpx.Response | None = None
    validate_response: Callable[[HttpAttempt], None] | None = None
    call_attempt: tuple[str, int] | None = None

    @cached_property
    def request_body(self) -> dict[str, Any]:
        return json.loads(self.request.content) if self.request is not None else {}

    @cached_property
    def body(self) -> dict[str, Any]:
        if self.response is None:
            return {}
        try:
            payload = self.response.json()
        except (ValueError, httpx.ResponseNotRead):
            return {}
        return payload if isinstance(payload, dict) else {}

    @cached_property
    def raw_usage(self) -> dict[str, Any]:
        error = self.body.get("error")
        usage = self.body.get("usage")
        if isinstance(error, dict) and TokenUsage.from_openai(usage).status != "complete":
            usage = error.get("usage", usage)
        return usage if isinstance(usage, dict) else {}

    @cached_property
    def usage(self) -> TokenUsage:
        return TokenUsage.from_openai(self.raw_usage) if self.sent else TokenUsage()

    @property
    def outcome_unknown(self) -> bool:
        """A sent request without a complete HTTP result may already have been billed."""
        if self.response is None:
            return self.sent
        if self.response.is_success:
            return not self.body
        try:
            self.response.content
        except httpx.ResponseNotRead:
            return True
        return False

    def echoed_credential(self) -> bool:
        """Reject credential echoes before returning provider content or SDK metadata."""
        if self.request is None:
            return False
        _, _, credential = self.request.headers.get("authorization", "").partition(" ")

        def contains(value: Any) -> bool:
            if isinstance(value, dict):
                return any(contains(item) for item in value.values())
            if isinstance(value, list):
                return any(contains(item) for item in value)
            return isinstance(value, str) and credential in value

        return bool(credential) and contains(self.body)


_ACTIVE_HTTP: ContextVar[HttpAttempt | None] = ContextVar("_ACTIVE_HTTP", default=None)


class TrackedOpenAI(AsyncOpenAI):
    """Use the configured endpoint's authorization alone during managed chat calls."""

    @property
    def default_headers(self) -> dict[str, Any]:
        state = _ACTIVE_HTTP.get()
        if state is None or not state.managed:
            return super().default_headers
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }


@contextmanager
def track_http(*, managed: bool = True, call_attempt: tuple[str, int] | None = None) -> Iterator[HttpAttempt]:
    state = HttpAttempt(managed=managed, call_attempt=call_attempt)
    token = _ACTIVE_HTTP.set(state)
    try:
        yield state
    finally:
        _ACTIVE_HTTP.reset(token)


def _extract_error_usage(exc: APIStatusError) -> Any:
    candidates: list[Any] = []
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            payload = resp.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            candidates.append(payload.get("usage"))
            err_obj = payload.get("error")
            if isinstance(err_obj, Mapping):
                candidates.append(err_obj.get("usage"))
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        candidates.append(body.get("usage"))
        err_body = body.get("error")
        if isinstance(err_body, Mapping):
            candidates.append(err_body.get("usage"))
    for cand in candidates:
        if cand is not None and TokenUsage.from_openai(cand).status == "complete":
            return cand
    return None


class _TrackedClient(DefaultAsyncHttpxClient):
    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        state = _ACTIVE_HTTP.get()
        if state is not None and state.managed:
            kwargs["follow_redirects"] = False
        return await super().send(request, **kwargs)


def _build_tracked_http_client(
    *, trust_env: bool = True, loopback_attempt_headers: bool = False,
) -> DefaultAsyncHttpxClient:
    async def on_request(request: httpx.Request) -> None:
        state = _ACTIVE_HTTP.get()
        if loopback_attempt_headers:
            if state is None or state.call_attempt is None or request.url.host != "127.0.0.1":
                raise RuntimeError("attempt headers require a managed request to 127.0.0.1")
            call_id, attempt = state.call_attempt
            request.headers["X-DreamSkill-Call-Id"] = call_id
            request.headers["X-DreamSkill-Attempt"] = str(attempt)
        if state is None:
            return
        state.request = request
        existing = request.extensions.get("trace")
        matched = False

        async def on_trace(event_name: str, info: dict[str, Any]) -> None:
            nonlocal matched
            if event_name.endswith(".send_request_headers.started"):
                matched = info["request"].method == request.method.encode("ascii")
            elif event_name.endswith(".send_request_headers.complete") and matched:
                state.sent = True
            if existing is not None:
                await existing(event_name, info)

        request.extensions["trace"] = on_trace

    async def on_response(response: httpx.Response) -> None:
        state = _ACTIVE_HTTP.get()
        if state is not None:
            state.sent = True
            state.response = response
            if state.validate_response is not None and response.is_success:
                await response.aread()
                state.validate_response(state)

    return _TrackedClient(trust_env=trust_env, event_hooks={"request": [on_request], "response": [on_response]})


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def _format_error(exc: BaseException, secret: str) -> str:
    detail = _redact(str(exc), secret).strip()
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


class _RespondProgress:
    def __init__(self) -> None:
        self.attempts = 0
        self.usage = TokenUsage()
        self.last_error: str | None = None


class _AttemptFailure(RuntimeError):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def _tool_message(content: str | None, calls: list[dict[str, Any]], reasoning: str | None) -> dict[str, Any]:
    if content is not None and not isinstance(content, str):
        raise ValueError("tool completion content must be a string or null")
    ids = [call.get("id") for call in calls]
    if any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("tool calls require non-empty, unique call IDs")
    for call in calls:
        function = call.get("function")
        if not isinstance(function, dict):
            raise ValueError("expected a tool function")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool calls require a function name")
        if not isinstance(function.get("arguments"), str):
            raise ValueError("tool calls require string arguments")
    message = {"role": "assistant", "content": content, "tool_calls": calls}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message


class CompletionTransport:
    async def _call_once(self, request: dict[str, Any], progress: _RespondProgress) -> str | dict[str, Any]:
        await asyncio.sleep(0)

        attempt_usage = TokenUsage.unknown(calls=1)
        state = HttpAttempt()
        token = _ACTIVE_HTTP.set(state)

        def record_usage(raw_usage: Any) -> None:
            nonlocal attempt_usage
            if raw_usage is not None:
                parsed = TokenUsage.from_openai(raw_usage)
                if parsed.status == "complete":
                    attempt_usage = parsed

        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                if self.config.stream:
                    return await self._call_stream(request, record_usage)
                response = await self._client.chat.completions.create(**request)
                return self._extract_completion(response, record_usage, allow_tools=request.get("tool_choice") == "auto")
        except APIStatusError as exc:
            state.sent = True
            record_usage(_extract_error_usage(exc))
            status_code = getattr(exc, "status_code", None)
            retryable = not (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code not in {408, 409, 429}
            )
            raise _AttemptFailure(
                _format_error(exc, self._api_key),
                retryable=retryable,
            ) from exc
        except (APIError, httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
            raise _AttemptFailure(
                _format_error(exc, self._api_key),
                retryable=True,
            ) from exc
        finally:
            _ACTIVE_HTTP.reset(token)
            if state.sent:
                progress.attempts += 1
                progress.usage = progress.usage + attempt_usage

    @staticmethod
    def _extract_completion(
        response: Any,
        record_usage: Callable[[Any], None] | None = None,
        *,
        allow_tools: bool,
    ) -> str | dict[str, Any]:
        if record_usage is not None:
            record_usage(getattr(response, "usage", None))
        choices = getattr(response, "choices", None)
        if not choices or len(choices) != 1:
            raise ValueError("expected exactly one completion choice")
        choice = choices[0]
        message = choice.message
        calls = getattr(message, "tool_calls", None)
        if allow_tools and calls and choice.finish_reason == "tool_calls" and not message.refusal:
            if any(call.type != "function" for call in calls):
                raise ValueError("expected function tool calls")
            return _tool_message(
                message.content,
                [call.model_dump(include={"id", "type", "function"}) for call in calls],
                getattr(message, "reasoning_content", None),
            )
        if calls or getattr(message, "function_call", None) is not None:
            raise ValueError(f"disallowed tool call in completion: finish_reason={choice.finish_reason!r}")
        if choice.finish_reason != "stop" or getattr(message, "refusal", None) or message.content is None:
            raise ValueError(f"incomplete or invalid completion: finish_reason={choice.finish_reason!r}")
        if not isinstance(message.content, str):
            raise ValueError(f"completion content must be a string, got {type(message.content).__name__}")
        return message.content

    async def _call_stream(
        self,
        request: dict[str, Any],
        record_usage: Callable[[Any], None],
    ) -> str | dict[str, Any]:
        parts: list[str] = []
        saw_content = False
        choice_indices: set[int] = set()
        has_refusal = False
        has_tool_call = False
        allow_tools = request.get("tool_choice") == "auto"
        tool_calls: dict[int, dict[str, Any]] = {}
        reasoning: list[str] = []
        finish_reason: str | None = None
        stream_resp = await self._client.chat.completions.create(**request)
        async with stream_resp as stream:
            async for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    record_usage(chunk.usage)
                for choice in getattr(chunk, "choices", None) or ():
                    index = getattr(choice, "index", 0)
                    if type(index) is not int or index < 0:
                        raise ValueError(f"invalid streaming choice index: {index!r}")
                    choice_indices.add(index)
                    if len(choice_indices) > 1:
                        continue
                    delta = getattr(choice, "delta", None)
                    if delta is not None:
                        if getattr(delta, "refusal", None):
                            has_refusal = True
                        if getattr(delta, "function_call", None) is not None:
                            has_tool_call = True
                        for part in getattr(delta, "tool_calls", None) or ():
                            if not allow_tools or part.type not in (None, "function"):
                                has_tool_call = True
                                continue
                            call = tool_calls.setdefault(
                                part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            call["id"] += part.id or ""
                            if part.function is not None:
                                call["function"]["name"] += part.function.name or ""
                                call["function"]["arguments"] += part.function.arguments or ""
                        if allow_tools and (reason := getattr(delta, "reasoning_content", None)) is not None:
                            reasoning.append(reason)
                        content = getattr(delta, "content", None)
                        if content is not None:
                            if not isinstance(content, str):
                                raise ValueError("streaming delta content must be a string")
                            saw_content = True
                            parts.append(content)
                    if getattr(choice, "finish_reason", None) is not None:
                        finish_reason = choice.finish_reason

        if len(choice_indices) != 1:
            raise ValueError("expected exactly one streaming completion choice")
        if has_tool_call:
            raise ValueError(f"disallowed tool call in streaming completion: finish_reason={finish_reason!r}")
        if tool_calls:
            if has_refusal or finish_reason != "tool_calls":
                raise ValueError(f"incomplete streaming tool calls: finish_reason={finish_reason!r}")
            return _tool_message(
                "".join(parts) if saw_content else None,
                [tool_calls[index] for index in sorted(tool_calls)],
                "".join(reasoning) if reasoning else None,
            )
        if has_refusal or finish_reason != "stop" or not saw_content:
            raise ValueError(f"incomplete streaming completion: finish_reason={finish_reason!r}")
        return "".join(parts)
