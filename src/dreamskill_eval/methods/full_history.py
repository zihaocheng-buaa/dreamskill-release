"""Keep each person's public learning events and budget the newest suffix per request."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from typing import Any

from pydantic import Field, model_validator

from ..discovery import MethodSettings
from ..events import Experience, Message, ToolRequest, ToolResult, Turn
from ..method import Receipt, Resources, Session
from ..response import chat_messages, respond
from . import _history_tokens

_EARLIER = {"role": "system", "content": "Earlier conversation with this user."}
_CURRENT = {"role": "system", "content": "Current conversation."}
_FRAGMENT = "[Earlier text omitted]\n"


class Method:
    """Keep a bounded suffix of public learning history for any chat model."""

    version = "3"

    class Settings(MethodSettings):
        max_history_tokens: int | None = Field(default=None, gt=0)
        max_history_chars: int | None = Field(
            default_factory=lambda data: None if data.get("max_history_tokens") else 32768, gt=0,
        )

        @model_validator(mode="after")
        def one_budget(self):
            if (self.max_history_tokens is None) == (self.max_history_chars is None):
                raise ValueError("specify exactly one history budget")
            return self

    @staticmethod
    def preflight(settings: Method.Settings) -> tuple[str, ...]:
        if settings.max_history_tokens is not None:
            try:
                _history_tokens.load_counter(_history_tokens.tokenizer_data())
            except (ImportError, ValueError) as exc:
                return (str(exc),)
        return ()

    @staticmethod
    async def init(settings: Method.Settings, resources: Resources) -> _Learner:
        if settings.max_history_tokens is not None:
            count = _history_tokens.load_counter(_history_tokens.tokenizer_data())
            resources.record("history_tokenizer", model=_history_tokens.MODEL, sha256=_history_tokens.TOKENIZER_SHA256)
            return _Learner(_Snapshot(settings.max_history_tokens, resources, count, "tokens"))
        return _Learner(_Snapshot(settings.max_history_chars, resources, _size, "chars"))


def _size(messages: list[dict[str, Any]]) -> int:
    """Count Unicode characters in each compact JSON chat message."""
    return sum(len(json.dumps(message, ensure_ascii=False, separators=(",", ":"))) for message in messages)


@dataclass(frozen=True)
class _Group:
    session_ref: str
    events: tuple[Message] | tuple[ToolRequest, ToolResult]
    size: int


@dataclass(frozen=True)
class _Snapshot:
    budget: int
    resources: Resources
    count: Callable[[list[dict[str, Any]]], int]
    unit: str
    version: str = "empty"
    groups: tuple[_Group, ...] = ()
    original_size: int = 0

    async def open_session(self) -> _HistorySession:
        return _HistorySession(self)

    def select(self) -> list[dict[str, Any]]:
        budget = self.budget
        boundary = self.count([_EARLIER])
        available = budget - self.count([_CURRENT])
        start = len(self.groups)
        offset = 0
        prior = None
        for index in reversed(range(len(self.groups))):
            group = self.groups[index]
            if group.session_ref != prior:
                available -= boundary
                prior = group.session_ref
            if group.size <= available:
                start = index
                available -= group.size
                continue
            if available > 0 and isinstance(group.events[0], Message):
                message = group.events[0]
                low, high = 1, len(message.content)
                while low < high:
                    mid = (low + high) // 2
                    fragment = {"role": message.kind, "content": _FRAGMENT + message.content[mid:]}
                    size = self.count([fragment])
                    if size <= available:
                        start, offset = index, mid
                        high = mid
                    else:
                        low = mid + 1
            break

        prefix = []
        events = []
        pairs = []
        earliest = None
        retained = 0
        prior = None
        for group in self.groups[start:]:
            if prior != group.session_ref:
                prefix.append(_EARLIER.copy())
                prior = group.session_ref
            messages = chat_messages(group.events)
            if earliest is None:
                earliest = {"session_ref": prior, "ref": group.events[0].ref, "offset": offset}
                if offset:
                    messages[0]["content"] = _FRAGMENT + messages[0]["content"][offset:]
            prefix.extend(messages)
            events.extend(event.ref for event in group.events)
            if len(group.events) == 2:
                pairs.append({"request": group.events[0].ref, "result": group.events[1].ref})
        if prefix:
            prefix.append(_CURRENT.copy())
            retained = self.count(prefix)

        self.resources.record(
            "full_history", version=self.version, model=self.resources.model.model,
            **{f"max_history_{self.unit}": budget, f"original_{self.unit}": self.original_size,
               f"retained_{self.unit}": retained},
            earliest=earliest, fragment=bool(offset),
            events=events, tool_pairs=pairs, truncated=bool(start or offset),
        )
        return prefix


class _HistorySession(Session):
    def __init__(self, snapshot: _Snapshot) -> None:
        self._snapshot = snapshot

    async def respond(self, turn: Turn) -> str:
        return await respond(turn, self._snapshot.resources.model, extra_messages=self._snapshot.select())


class _Learner:
    def __init__(self, snapshot: _Snapshot) -> None:
        self._snapshot = snapshot

    def checkpoint(self):
        return {
            "version": self.version, "original_size": self._snapshot.original_size,
            "groups": [[g.session_ref, [e.model_dump(mode="json") for e in g.events]] for g in self._snapshot.groups],
        }

    def restore(self, state, workspace):
        groups = []
        for ref, data in state["groups"]:
            if len(data) == 1:
                events = (Message.model_validate(data[0]),)
            else:
                events = (ToolRequest.model_validate(data[0]), ToolResult.model_validate(data[1]))
            groups.append(_Group(ref, events, self._snapshot.count(chat_messages(events))))
        self._snapshot = replace(self._snapshot, groups=tuple(groups), version=state["version"],
                                 original_size=state["original_size"])

    @property
    def version(self) -> str:
        return self._snapshot.version

    async def open_session(self) -> _HistorySession:
        return await self._snapshot.open_session()

    async def learn_session(self, session: Session, experience: Experience) -> Receipt:
        if not experience.events:
            return Receipt(decision="unchanged", version=self.version, reason="No public events")
        snapshot = self._snapshot
        events = experience.model_copy(deep=True).events
        groups = []
        i = 0
        while i < len(events):
            event = events[i]
            if isinstance(event, ToolRequest):
                result = events[i + 1]
                if not isinstance(result, ToolResult) or (result.call_id, result.name) != (event.call_id, event.name):
                    raise ValueError("mismatched history tool result")
                unit = event, result
            elif isinstance(event, Message):
                unit = (event,)
            else:
                raise ValueError("unpaired history tool result")
            size = snapshot.count(chat_messages(unit))
            groups.append(_Group(experience.session_ref, unit, size))
            i += len(unit)
        content = [event.model_dump(mode="json", exclude={"ref"}) for event in events]
        version = sha256((self.version + json.dumps(content, ensure_ascii=False)).encode()).hexdigest()
        ref = snapshot.resources.record(
            "history_commit", version=version, session_ref=experience.session_ref, events=[e.ref for e in events],
        )
        original = snapshot.original_size or snapshot.count([_CURRENT])
        original += snapshot.count([_EARLIER]) + sum(group.size for group in groups)
        self._snapshot = replace(
            snapshot, version=version, groups=snapshot.groups + tuple(groups), original_size=original,
        )
        return Receipt(decision="commit", version=version, reason="Stored complete public session", evidence=(ref,))

    async def freeze(self) -> _Snapshot:
        return self._snapshot
