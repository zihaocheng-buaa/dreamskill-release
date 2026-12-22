"""Keep environment handles and evidence joins on the runner side of the method API."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any
from uuid import uuid4

from eval import Message as RawMessage
from eval import SessionEnd, ToolCall, ToolOutput, TurnInput, parse_tool_arguments
from eval._tool_session import MalformedToolCall
from eval.types import JsonObject

from .events import Exchange, Experience, Message, ToolRequest, ToolResult, Turn

_TOOL_LIMIT = 20
_Execute = Callable[[TurnInput, ToolCall | MalformedToolCall], Awaitable[ToolOutput]]


class Timeline:
    """Project one environment session, associating each event with its archive position."""

    def __init__(self, person_ref: str, raw: TurnInput, *, record: Callable[[dict[str, Any]], None]) -> None:
        if raw.turn != 1 or len(raw.messages) != 1:
            raise ValueError("expected an initial user message")
        self.person_ref = person_ref
        self.session_ref = uuid4().hex
        self._record = record
        self._events: list[Message | ToolRequest | ToolResult] = []
        self._pending = raw
        self._ready = True
        self._answered = False
        self._prompt = self._message(raw.messages[0])

    def _append(self, event: Message | ToolRequest | ToolResult, **link: Any) -> None:
        self._events.append(event)
        self._record({
            "ref": event.ref, "person_ref": self.person_ref, "session_ref": self.session_ref,
            "turn": event.turn, "kind": event.kind, **link,
        })

    def _message(self, raw: RawMessage) -> Message:
        message = Message(turn=self._pending.turn, kind=raw.role, content=raw.content)
        self._append(message, message_id=raw.message_id)
        return message

    @contextmanager
    def bind(self, raw: TurnInput, execute: _Execute) -> Iterator[Turn]:
        """Grant one response access to the original pending turn, revoking it on all exits."""
        if not self._ready or raw is not self._pending:
            raise RuntimeError("expected the pending turn from this session")
        self._ready = False
        self._start = len(self._events)
        remaining = _TOOL_LIMIT if raw.tools else 0

        async def invoke(call_id: str, name: str, arguments: JsonObject | str) -> ToolOutput:
            nonlocal remaining
            if execute is None:
                raise RuntimeError("turn tool access has expired")
            if remaining == 0:
                raise RuntimeError("no business tool calls remaining")
            remaining -= 1
            index = _TOOL_LIMIT - remaining
            try:
                if isinstance(arguments, str):
                    arguments = parse_tool_arguments(arguments)
            except (ValueError, RecursionError) as exc:
                call = MalformedToolCall(
                    call_id=call_id, name=name, raw_arguments=arguments, error=f"Error: invalid JSON arguments: {exc}",
                )
            else:
                call = ToolCall(call_id=call_id, name=name, arguments=arguments)
            self._append(ToolRequest(
                turn=raw.turn, call_id=call_id, name=name, arguments=arguments,
            ), call_index=index)
            output = await execute(raw, call)
            if not isinstance(output, ToolOutput) or (output.call_id, output.name) != (call_id, name):
                raise ValueError("tool result does not match the request")
            self._append(ToolResult(
                turn=raw.turn, call_id=call_id, name=name, content=output.content, is_error=output.is_error,
            ), call_index=index)
            return output

        try:
            yield Turn(
                self.person_ref, self.session_ref, raw.turn, raw.max_turns,
                deepcopy(tuple(self._events)), deepcopy(raw.tools), lambda: remaining, invoke,
            )
            self._answered = True
        finally:
            execute = None
            remaining = 0

    def advance(self, result: TurnInput | SessionEnd) -> Exchange:
        """Project only messages added by a successful step. Ignore scoring and virtual turns."""
        raw = self._pending
        if not self._answered or result.user_id != raw.user_id or result.session_id != raw.session_id:
            raise RuntimeError("unexpected step result")
        continuing = isinstance(result, TurnInput)
        if not continuing and result.stop_reason in ("system_error", "simulator_error"):
            raise ValueError("cannot learn from an interrupted step")
        transcript = result.messages if continuing else result.public_transcript
        added = transcript[len(raw.messages):]
        if not added or added[0].role != "assistant" or len(added) > 2:
            raise ValueError("missing delivered answer or unexpected messages")
        prompt = self._prompt
        tools = self._events[self._start:]
        answer = self._message(added[0])
        feedback = self._message(added[1]) if len(added) == 2 else None
        self._answered = False
        self._ready = continuing
        if continuing:
            self._pending = result
            self._prompt = feedback
        else:
            self._pending = None
        return Exchange(
            person_ref=self.person_ref, session_ref=self.session_ref, turn=raw.turn,
            prompt=prompt, tools=tuple(tools), answer=answer, feedback=feedback,
        ).model_copy(deep=True)

    def experience(self) -> Experience:
        """Return the ordered public history after a normal end of session."""
        if self._pending is not None:
            raise RuntimeError("session has not ended normally")
        return Experience(
            person_ref=self.person_ref, session_ref=self.session_ref, events=tuple(self._events),
        ).model_copy(deep=True)
