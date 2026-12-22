from __future__ import annotations

from collections.abc import Sequence
import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic_ai import ModelRetry, RunCancelled, UnexpectedModelBehavior
from pydantic_ai.exceptions import ContentFilterError, IncompleteToolCall, ModelAPIError, ModelHTTPError, ToolRetryError
from pydantic_ai.messages import ModelMessage, ModelResponse
from dreamskill.runtime.openai_adapter import CallTrace, RawTerminationError


class _ValidatorBugError(Exception):
    """Internal wrapper so unexpected caller validator bugs are not misclassified as model errors."""

    def __init__(self, original: Exception) -> None:
        self.original = original
        super().__init__(str(original))


def _recover_partial_response(
    exc: BaseException,
    captured_messages: Sequence[ModelMessage],
    trace: CallTrace,
    *,
    history_len: int,
) -> None:
    """Merge only a genuine partial ModelResponse produced during this run into the active attempt."""
    if trace.current is None or trace.current.finalized:
        return
    sources: list[Sequence[ModelMessage]] = []
    cancelled = RunCancelled.from_cancellation(exc)
    if cancelled is not None:
        sources.append(cancelled.new_messages())
    if len(captured_messages) > history_len:
        sources.append(captured_messages[history_len:])

    expected_responses = len(trace.attempts)
    for msg_list in sources:
        if not msg_list or not isinstance(msg_list[-1], ModelResponse):
            continue
        responses = [msg for msg in msg_list if isinstance(msg, ModelResponse)]
        if len(responses) >= expected_responses:
            trace.current.merge_model_response(responses[-1])
            return


def _walk_causes(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return chain


def _extract_validation_detail(exc: UnexpectedModelBehavior, trace: CallTrace) -> str:
    if trace.current is not None and trace.current.validation_error:
        return trace.current.validation_error
    for item in _walk_causes(exc):
        if isinstance(item, ToolRetryError):
            return item.tool_retry.model_response()
        if isinstance(item, ModelRetry):
            return item.message
    return str(exc)


def _classify_error(exc: BaseException, trace: CallTrace, *, max_repairs: int) -> tuple[str, str]:
    chain = _walk_causes(exc)
    if any(isinstance(item, (TimeoutError, httpx.TimeoutException, APITimeoutError)) for item in chain):
        return "timeout", str(exc) or "model delivery deadline exceeded"
    for item in chain:
        if isinstance(item, RawTerminationError):
            return item.kind, str(item)
    for item in chain:
        if isinstance(item, ContentFilterError):
            return "refusal", str(item)
    for item in chain:
        if isinstance(item, IncompleteToolCall):
            return "truncated", str(item)
    for item in chain:
        if isinstance(item, (ModelHTTPError, APIStatusError)):
            if item.status_code in {401, 403}:
                return "auth_error", str(item)
            if item.status_code == 429:
                return "rate_limit", str(item)
            return "api_error", str(item)
    for item in chain:
        if isinstance(item, (httpx.TransportError, APIConnectionError)):
            return "connection_error", str(item)
    for item in chain:
        if isinstance(item, ModelAPIError):
            return "connection_error", str(item)
    if isinstance(exc, UnexpectedModelBehavior):
        msg = str(exc)
        if "Streamed response ended without" in msg or (trace.current and trace.streamed and trace.current.chunk_count == 0):
            return "incomplete", msg
        detail = _extract_validation_detail(exc, trace)
        if trace.mode != "text" and max_repairs > 0 and "Exceeded maximum" in msg:
            return "repair_exhausted", f"{msg}: {detail}" if detail and detail != msg else msg
        return "invalid_output", detail or msg
    return "api_error", str(exc) or type(exc).__name__
