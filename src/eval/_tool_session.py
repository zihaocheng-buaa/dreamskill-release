"""Tool execution and evidence scoped to one Level 3 session."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Sequence

from pydantic import JsonValue

from .dataset import PublicSession
from .recorder import redact_secrets
from .tools import ToolEnvSpec, VitaBenchBackend, compute_env_diff, create_tool_backend
from .tools.business_records import select_business_records
from .types import FrozenModel, NonEmptyText, ToolCall, ToolCallRecord, ToolOutput


class MalformedToolCall(FrozenModel):
    """A named action with undecodable arguments. Record the attempt without executing it."""

    call_id: NonEmptyText
    name: NonEmptyText
    raw_arguments: str
    error: NonEmptyText


def _secret_patterns(secrets: Sequence[str]) -> tuple[str, ...]:
    return (
        *secrets,
        *(
            json.dumps(secret, ensure_ascii=ascii_only)[1:-1]
            for secret in secrets
            for ascii_only in (False, True)
            if secret
        ),
    )


def _unique_key(key: str, used: set[str]) -> str:
    if key not in used:
        used.add(key)
        return key
    suffix = 2
    while f"{key}#{suffix}" in used:
        suffix += 1
    deduped = f"{key}#{suffix}"
    used.add(deduped)
    return deduped


def _collect_unredacted_keys(
    value: Any,
    patterns: Sequence[str],
    used_by_path: dict[str, set[str]],
    path: str = "$",
) -> None:
    if isinstance(value, dict):
        used = used_by_path.setdefault(path, set())
        for key, item in value.items():
            if redact_secrets(key, patterns) == key:
                used.add(key)
            _collect_unredacted_keys(item, patterns, used_by_path, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            _collect_unredacted_keys(item, patterns, used_by_path, f"{path}[]")


def _redact_business_tree(
    value: Any,
    patterns: Sequence[str],
    key_map: dict[tuple[str, str], str],
    used_by_path: dict[str, set[str]],
    path: str = "$",
) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, patterns)
    if isinstance(value, dict):
        used = used_by_path.setdefault(path, set())
        out: dict[str, Any] = {}
        for key, item in value.items():
            clean_key = key_map.get((path, key))
            if clean_key is None:
                base = redact_secrets(key, patterns)
                clean_key = base if base == key else _unique_key(base, used)
                key_map[(path, key)] = clean_key
            out[clean_key] = _redact_business_tree(item, patterns, key_map, used_by_path, f"{path}.{key}")
        return out
    if isinstance(value, list):
        return [_redact_business_tree(item, patterns, key_map, used_by_path, f"{path}[]") for item in value]
    return value


def _redact_business_value(value: Any, patterns: Sequence[str]) -> Any:
    used_by_path: dict[str, set[str]] = {}
    _collect_unredacted_keys(value, patterns, used_by_path)
    return _redact_business_tree(value, patterns, {}, used_by_path)


def _redact_snapshot_pair(
    initial_snapshot: dict[str, JsonValue],
    target_snapshot: dict[str, JsonValue],
    patterns: Sequence[str],
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    used_by_path: dict[str, set[str]] = {}
    key_map: dict[tuple[str, str], str] = {}
    _collect_unredacted_keys(initial_snapshot, patterns, used_by_path)
    _collect_unredacted_keys(target_snapshot, patterns, used_by_path)
    clean_initial = _redact_business_tree(initial_snapshot, patterns, key_map, used_by_path)
    clean_target = _redact_business_tree(target_snapshot, patterns, key_map, used_by_path)
    return clean_initial, clean_target


def _compute_redacted_diff(
    initial_snapshot: dict[str, JsonValue],
    target_snapshot: dict[str, JsonValue] | None,
    patterns: Sequence[str],
) -> dict[str, JsonValue] | None:
    if target_snapshot is None:
        return None
    return compute_env_diff(*_redact_snapshot_pair(initial_snapshot, target_snapshot, patterns))


class ToolSession:
    def __init__(self, session: PublicSession, env_spec: ToolEnvSpec | None) -> None:
        self._env_spec = env_spec
        self._initial_prompt = session.initial_prompt
        tool_names = [tool.name for tool in session.tools]
        self._tool_names = set(tool_names)
        self.backend = (
            create_tool_backend(env_spec, allowed_tool_names=tool_names)
            if env_spec is not None else None
        )
        self.initial_snapshot = self.backend.snapshot() if self.backend is not None else {}
        self.turn1_snapshot: dict[str, JsonValue] | None = None
        self.final_snapshot: dict[str, JsonValue] = deepcopy(self.initial_snapshot)
        self.turn_calls = 0
        self.trace: list[ToolCallRecord] = []
        self.turn1_diff: dict[str, JsonValue] | None = None
        self.final_diff: dict[str, JsonValue] = {}

    def call(self, turn_index: int, call: ToolCall | MalformedToolCall) -> ToolOutput:
        if isinstance(call, MalformedToolCall):
            output = ToolOutput(call_id=call.call_id, name=call.name, content=call.error, is_error=True)
        elif self.backend is None:
            output = ToolOutput(
                call_id=call.call_id, name=call.name, content=f"Error: tool {call.name!r} is not available",
                is_error=True,
            )
        else:
            output = self.backend.call(call)
        self.turn_calls += 1
        arguments = {"unparsed_arguments": call.raw_arguments} if isinstance(call, MalformedToolCall) else call.arguments
        owner_only = False
        if call.name == "create_calendar_event" and isinstance(participants := arguments.get("participants"), list):
            owner = self.initial_snapshot.get("calendar", {}).get("account_email")
            owner_only = bool(participants) and isinstance(owner, str) and all(
                isinstance(p, str) and p.strip().casefold() == owner.casefold() for p in participants
            )
        self.trace.append(ToolCallRecord(
            turn_index=turn_index, call_index=self.turn_calls, call_id=call.call_id, name=call.name,
            arguments=deepcopy(arguments), output=output.content, is_error=output.is_error,
            calendar_owner_only=owner_only,
        ))
        return output

    def capture_diff(self) -> None:
        if self.backend is not None:
            self.final_snapshot = deepcopy(self.backend.snapshot())
            self.final_diff = deepcopy(compute_env_diff(self.initial_snapshot, self.final_snapshot))

    def finish_turn(self, turn_index: int) -> None:
        self.capture_diff()
        if turn_index == 1:
            self.turn1_snapshot = deepcopy(self.final_snapshot)
            self.turn1_diff = deepcopy(self.final_diff)
        self.turn_calls = 0

    def business_records(self) -> dict[str, JsonValue]:
        """Return current business evidence for the private Judge."""
        if self.backend is None or self._env_spec is None:
            return {}
        snapshot = self.backend.snapshot()
        if isinstance(self.backend, VitaBenchBackend):
            clock = self.backend.business_clock()
        else:
            calendar = snapshot.get("calendar")
            day = calendar.get("current_day") if isinstance(calendar, dict) else None
            clock = {"source": "calendar.current_day", "date": day} if day is not None else None
        before, current = select_business_records(
            self._env_spec, self.initial_snapshot, snapshot, self._tool_names, self.trace, self._initial_prompt,
        )
        return {"clock": clock, "before": deepcopy(before), "current": current}

    def redacted_business_records(self, secrets: Sequence[str]) -> dict[str, JsonValue]:
        records = self.business_records()
        if not records:
            return {}
        patterns = _secret_patterns(secrets)
        before, current = _redact_snapshot_pair(records["before"], records["current"], patterns)
        return {"clock": _redact_business_value(records["clock"], patterns), "before": before, "current": current}

    def redacted_trace(self, secrets: Sequence[str]) -> tuple[ToolCallRecord, ...]:
        patterns = _secret_patterns(secrets)
        return tuple(
            record.model_copy(
                update={
                    "call_id": redact_secrets(record.call_id, patterns),
                    "name": redact_secrets(record.name, patterns),
                    "arguments": _redact_business_value(record.arguments, patterns),
                    "output": redact_secrets(record.output, patterns),
                }
            )
            for record in self.trace
        )

    def redacted_final_diff(self, secrets: Sequence[str]) -> dict[str, JsonValue]:
        redacted = _compute_redacted_diff(self.initial_snapshot, self.final_snapshot, _secret_patterns(secrets))
        return redacted if redacted is not None else {}

    def archive(self, secrets: Sequence[str]) -> dict[str, Any]:
        patterns = _secret_patterns(secrets)
        return {
            "tool_trace": [record.model_dump(mode="json") for record in self.redacted_trace(secrets)],
            "turn1_env_diff": _compute_redacted_diff(self.initial_snapshot, self.turn1_snapshot, patterns),
            "final_env_diff": _compute_redacted_diff(self.initial_snapshot, self.final_snapshot, patterns),
        }
