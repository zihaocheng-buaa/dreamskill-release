"""Redacted evidence from serialized requests and actual HTTP outcomes."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import time
from typing import Any, Literal

import httpx
from openai import OpenAIError

from eval import Phase, TokenUsage
from eval._completion_transport import UNKNOWN_OUTCOME, HttpAttempt, track_http
from eval.recorder import utc_timestamp

Purpose = Literal["answer", "update", "mixed"]
Record = dict[str, Any]


class ModelCallError(RuntimeError, OpenAIError):
    """A safe failure the SDK must propagate without treating it as a connection error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EvidenceWriteError(RuntimeError):
    """Failure after recording an attempt in memory. Replaying the request is unsafe."""


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def _message(message: dict[str, Any]) -> Record:
    role = message.get("role")
    if role not in ("assistant", "system", "user", "tool", "developer", "function"):
        role = "unknown"
    result: Record = {"role": role, "sha256": _digest(message)}
    if "tool_call_id" in message:
        result["tool_call_id_sha256"] = _digest(message["tool_call_id"])
    if isinstance(message.get("tool_calls"), list):
        result["tool_calls"] = [
            {"id_sha256": _digest(call.get("id")), "sha256": _digest(call)}
            for call in message["tool_calls"] if isinstance(call, dict)
        ]
    return result


def _request(wire: HttpAttempt) -> Record:
    if wire.request is None:
        return {}
    body = wire.request_body
    result: Record = {
        "sha256": _digest(body),
        "model": body["model"],
        "messages": [_message(m) for m in body["messages"]],
        "tools": [_digest(tool) for tool in body.get("tools") or ()],
    }
    for key in ("thinking", "reasoning_effort"):
        if key in body:
            result[key] = body[key]
    template = body.get("chat_template_kwargs")
    if isinstance(template, dict):
        result["chat_template_kwargs"] = {
            key: template[key] for key in ("reasoning_effort", "preserve_thinking") if key in template
        }
    for key in (
        "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty",
        "max_completion_tokens", "max_tokens", "seed", "parallel_tool_calls",
    ):
        value = body.get(key)
        if type(value) in (int, bool) or (type(value) is float and math.isfinite(value)):
            result[key] = value
    choice = body.get("tool_choice")
    if choice is not None:
        result["tool_choice"] = choice if choice in ("auto", "none", "required") else _digest(choice)
    fmt = body.get("response_format")
    if isinstance(fmt, dict):
        kind = fmt.get("type")
        result["response_format"] = {
            "type": kind if kind in ("json_object", "json_schema", "text") else "unknown",
            "sha256": _digest(fmt),
        }
        schema = fmt.get("json_schema")
        if isinstance(schema, dict):
            result["response_format"]["strict"] = schema.get("strict") is True
    return result


def _reasoning_tokens(usage: Record) -> int | None:
    details = usage.get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if value is None:
        value = usage.get("reasoning_tokens")
    return value if type(value) is int and value >= 0 else None


def _cached_input_tokens(usage: Record) -> int | None:
    details = usage.get("prompt_tokens_details")
    value = details.get("cached_tokens") if isinstance(details, dict) else None
    if value is None:
        value = usage.get("prompt_cache_hit_tokens")
    return value if type(value) is int and value >= 0 else None


def _first_choice(body: Record) -> tuple[Record, Record]:
    choices = body.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message")
    return choice, message if isinstance(message, dict) else {}


def _response_checks(wire: HttpAttempt, expected_model: str | None) -> Record:
    request = wire.request_body
    body = wire.body
    model = body.get("model")
    match = "unconfirmed"
    if isinstance(model, str) and model:
        match = "matched" if model == (expected_model or request.get("model")) else "mismatch"
    _, message = _first_choice(body)
    reasoning = bool(message.get("reasoning_content") or message.get("reasoning") or _reasoning_tokens(wire.raw_usage))
    requested_effort = request.get("reasoning_effort")
    template = request.get("chat_template_kwargs")
    if isinstance(template, dict):
        requested_effort = template.get("reasoning_effort")
    disabled = request.get("thinking") == {"type": "disabled"} or requested_effort == "none"
    reported = body.get("thinking")
    reported_type = reported.get("type") if isinstance(reported, dict) else None
    effort = body.get("reasoning_effort")
    conflict = (
        (disabled and reasoning)
        or (reported_type == "enabled" and disabled)
        or (reported_type == "disabled" and not disabled)
        or (effort in ("none", "minimal", "low", "medium", "high") and (effort == "none") != disabled)
        or (effort is not None and requested_effort is not None and effort != requested_effort)
    )
    return {
        "model_check": match,
        "thinking_check": "mismatch" if conflict else "unconfirmed",
        "reasoning_observed": reasoning,
    }


def _validate_response(wire: HttpAttempt, expected_model: str | None) -> None:
    if wire.outcome_unknown:
        raise ModelCallError(UNKNOWN_OUTCOME)
    checks = _response_checks(wire, expected_model)
    if wire.echoed_credential():
        raise ModelCallError("provider response contains a credential")
    if checks["model_check"] == "mismatch":
        raise ModelCallError("response model differs from expected model")
    if expected_model is not None and checks["model_check"] == "unconfirmed":
        raise ModelCallError("response omitted the required model identity")
    if checks["thinking_check"] == "mismatch":
        raise ModelCallError("response contradicts requested reasoning settings")


def _response(wire: HttpAttempt, expected_model: str | None) -> Record:
    body = wire.body
    result = _response_checks(wire, expected_model)
    result["sha256"] = _digest(body) if body else None
    error = body.get("error")
    if isinstance(error, dict) and error.get("code") == "context_length_exceeded":
        result["error_code"] = "context_length_exceeded"
    if result["model_check"] == "mismatch":
        result["model_sha256"] = _digest(body["model"])
    elif result["model_check"] == "matched":
        result["model"] = body["model"]
    choice, message = _first_choice(body)
    if message:
        result["message"] = _message(message)
    finish = choice.get("finish_reason")
    if finish in ("stop", "tool_calls", "length", "content_filter", "function_call"):
        result["finish_reason"] = finish
    return result


def _usage(wire: HttpAttempt) -> Record:
    summary = wire.usage.to_summary().model_dump(mode="json")
    if summary["status"] == "unknown":
        for source, target in (
            ("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"), ("total_tokens", "total_tokens"),
        ):
            count = wire.raw_usage.get(source)
            if type(count) is int and count >= 0:
                summary[target] = count
    return summary


def _visible_message(message: Record) -> Record:
    return {k: v for k, v in message.items() if k not in ("reasoning", "reasoning_content", "reasoning_details")}


def _payloads(wire: HttpAttempt) -> Record:
    """Keep the actual chat payloads separate from accounting, headers and private reasoning."""
    request = None
    if wire.request is not None:
        request = dict(wire.request_body)
        request["messages"] = [_visible_message(m) for m in request["messages"]]
    response = None
    if wire.body:
        response = _visible_message(wire.body)
        if isinstance(response.get("choices"), list):
            choices = []
            for choice in response["choices"]:
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    choice = {**choice, "message": _visible_message(choice["message"])}
                choices.append(choice)
            response["choices"] = choices
    elif wire.response is not None:
        try:
            response = wire.response.text
        except httpx.ResponseNotRead:
            pass
    return {"request": request, "response": response}


@dataclass
class CallScope:
    """One runner-owned callback. Concurrent tasks retain their originating scope."""

    phase: Phase
    session_id: str | None
    turn: int | None
    purpose: Purpose | Literal["environment"]
    record: Callable[[Record], None]
    usage: TokenUsage = field(default_factory=TokenUsage)
    trace: Callable[[Record], None] | None = None
    start: Callable[[Record], None] | None = None

    def __post_init__(self) -> None:
        if self.phase not in ("learning", "terminal"):
            raise ValueError("invalid evaluation phase")

    @contextmanager
    def attempt(
        self, role: str, call_id: str, number: int, purpose: Purpose | None = None, *,
        expected_response_model: str | None = None,
    ) -> Iterator[HttpAttempt]:
        intent = self.purpose if purpose is None else purpose
        if intent == "environment":
            bucket = "environment"
        elif self.phase == "terminal":
            bucket = "terminal"
        else:
            bucket = "learning_update" if intent == "update" else "learning_answer"
        started_at = utc_timestamp()
        started = time.monotonic()
        failure = None
        detail = None
        cancelled = None
        status = "succeeded"
        if self.start is not None:
            self.start({
                "call_id": call_id, "attempt": number, "role": role, "started_at": started_at,
                "bucket": bucket, "session_id": self.session_id, "turn": self.turn,
            })
        with track_http(call_attempt=(call_id, number)) as wire:
            wire.validate_response = lambda response: _validate_response(response, expected_response_model)
            try:
                yield wire
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    cancelled = exc
                status = "cancelled" if cancelled is not None else "failed"
                failure = str(exc) if isinstance(exc, ModelCallError) else type(exc).__name__
                detail = str(exc)
                raise
            finally:
                elapsed = (time.monotonic() - started) * 1000
                self.usage += wire.usage
                request = _request(wire)
                reasoning_tokens = _reasoning_tokens(wire.raw_usage)
                row = {
                    "call_id": call_id, "attempt": number, "role": role,
                    "phase": self.phase, "session_id": self.session_id, "turn": self.turn,
                    "purpose": intent, "bucket": bucket, "sent": wire.sent, "started_at": started_at,
                    "status": status, "error": failure, "latency_ms": elapsed,
                    "outcome_unknown": wire.outcome_unknown,
                    "status_code": wire.response.status_code if wire.response is not None else None,
                    "request": request, "response": _response(wire, expected_response_model),
                    "usage": _usage(wire),
                    "reasoning_tokens": reasoning_tokens,
                    "cached_input_tokens": _cached_input_tokens(wire.raw_usage),
                }
                try:
                    self.record(row)
                    if self.trace is not None:
                        self.trace({**row, **_payloads(wire), "detail": detail})
                except Exception as exc:
                    if cancelled is not None:
                        raise cancelled from exc
                    raise EvidenceWriteError("writing model evidence failed") from exc


def summarize_calls(records: Iterable[Record]) -> dict[str, Record]:
    """Sum each physical request once. Unknown totals stay absent, partial sums stay labelled."""
    grouped: dict[str, list[Record]] = {
        "learning_answer": [], "learning_update": [], "terminal": [], "environment": [],
    }
    for row in records:
        grouped[row["bucket"]].append(row)
    totals = {}
    for bucket, rows in grouped.items():
        first = [r for r in rows if r["attempt"] == 1]
        failed = {r["call_id"] for r in first if r["status"] == "failed"}
        last = {}
        for row in rows:
            key = row["call_id"]
            if key not in last or row["attempt"] > last[key]["attempt"]:
                last[key] = row
        recovered = sum(last[key]["status"] == "succeeded" for key in failed)
        sent = [r["usage"] for r in rows if r["sent"]]
        usage = TokenUsage(calls=len(sent), missing_usage_calls=sum(u["missing_usage_calls"] for u in sent))
        counts = usage.to_summary().model_dump(mode="json")
        for field_name in ("input_tokens", "output_tokens", "total_tokens"):
            known = [u[field_name] for u in sent if u[field_name] is not None]
            counts[field_name] = sum(known) if known or not sent else None
        reasoning = [r["reasoning_tokens"] for r in rows if r["reasoning_tokens"] is not None]
        totals[bucket] = {
            **counts,
            "reasoning_tokens": sum(reasoning) if reasoning else None,
            "missing_reasoning_calls": usage.calls - len(reasoning),
            "retries": sum(r["attempt"] > 1 and r["sent"] for r in rows),
            "first_attempts": len(first),
            "first_attempt_failures": len(failed),
            "first_attempt_failure_rate": len(failed) / len(first) if first else None,
            "recovered": recovered,
            "recovery_rate": recovered / len(failed) if failed else None,
            "final_failures": sum(r["status"] == "failed" for r in last.values()),
            "unknown_outcomes": sum(r["outcome_unknown"] for r in last.values()),
            "unsent": len(rows) - len(sent),
            "failures": sum(r["status"] == "failed" for r in rows),
            "cancelled": sum(r["status"] == "cancelled" for r in rows),
            "latency_ms": sum(r["latency_ms"] for r in rows),
        }
    return totals
