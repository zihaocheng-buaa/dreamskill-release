"""Detached session data and the business capability granted during one response."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

from pydantic import Field

from eval import ToolCall, ToolOutput, ToolSpec
from eval.types import FrozenModel, JsonObject


class _Event(FrozenModel):
    ref: str = Field(default_factory=lambda: uuid4().hex)
    turn: int


class Message(_Event):
    """One actual user or assistant utterance, identified only by its public ref."""

    kind: Literal["user", "assistant"]
    content: str


class ToolRequest(_Event):
    """An attempted business action. Unparseable arguments retain the submitted text."""

    kind: Literal["tool_call"] = "tool_call"
    call_id: str
    name: str
    arguments: JsonObject | str


class ToolResult(_Event):
    """The actual observable result of one business request, including errors."""

    kind: Literal["tool_result"] = "tool_result"
    call_id: str
    name: str
    content: str
    is_error: bool


class Exchange(FrozenModel):
    """One completed step. A subsequent turn reuses the feedback ref as its prompt."""

    person_ref: str
    session_ref: str
    turn: int
    prompt: Message
    tools: tuple[ToolRequest | ToolResult, ...]
    answer: Message
    feedback: Message | None


class Experience(FrozenModel):
    """All public events in one session, including any closing user message."""

    person_ref: str
    session_ref: str
    events: tuple[Message | ToolRequest | ToolResult, ...]


@dataclass(frozen=True, slots=True)
class Turn:
    """The public session at response time and access to this turn's tools only."""

    person_ref: str
    session_ref: str
    turn: int
    max_turns: int
    events: tuple[Message | ToolRequest | ToolResult, ...]
    tools: tuple[ToolSpec, ...]
    _remaining: Callable[[], int] = field(repr=False)
    _invoke: Callable[[str, str, JsonObject | str], Awaitable[ToolOutput]] = field(repr=False)

    @property
    def remaining_tool_calls(self) -> int:
        """Return the number of business calls still available for this response."""
        return self._remaining()

    async def call_tool(self, call: ToolCall) -> ToolOutput:
        """Perform a business action now. An error result still consumes one call."""
        if not isinstance(call, ToolCall):
            raise TypeError("expected a ToolCall")
        return await self._invoke(call.call_id, call.name, call.arguments)
