"""Shared assistant with optional retrieved messages and active history search."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
import json
from typing import Any

from eval import ToolCall, ToolOutput, ToolSpec, parse_tool_arguments

from .events import Message, ToolRequest, ToolResult, Turn
from .models import MethodModel
from .prompts import system_prompt


@dataclass(frozen=True, slots=True)
class HistoryRequest:
    """Required inputs before adding history, refreshed after every tool response."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: str | None
    model: str
    max_completion_tokens: int | None


@dataclass(frozen=True, slots=True)
class SearchTool:
    """One method-owned search function with a declared per-response call limit."""

    spec: ToolSpec
    execute: Callable[[ToolCall], Awaitable[ToolOutput]]
    limit: int

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("search limit must be a positive integer")


def _result_message(output: ToolOutput | ToolResult) -> dict[str, str]:
    text = output.content
    if output.is_error and not text.startswith("Error:"):
        text = f"Error: {text}"
    return {"role": "tool", "tool_call_id": output.call_id, "content": text}


def chat_messages(events: Sequence[Message | ToolRequest | ToolResult]) -> list[dict[str, Any]]:
    """Replay public events as ordered chat messages with paired business calls and results."""
    messages = []
    for event in events:
        if isinstance(event, Message):
            messages.append({"role": event.kind, "content": event.content})
        elif isinstance(event, ToolRequest):
            arguments = event.arguments
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False)
            call = {
                "type": "function", "id": event.call_id,
                "function": {"name": event.name, "arguments": arguments},
            }
            messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        else:
            messages.append(_result_message(event))
    return messages


async def _lookup(search: SearchTool, call_id: str, name: str, arguments: str) -> ToolOutput:
    try:
        parsed = parse_tool_arguments(arguments, search.spec.parameters)
    except (ValueError, RecursionError) as exc:
        return ToolOutput(call_id=call_id, name=name, content=f"Error: invalid search arguments: {exc}", is_error=True)
    result = await search.execute(ToolCall(call_id=call_id, name=name, arguments=parsed))
    if not isinstance(result, ToolOutput) or (result.call_id, result.name) != (call_id, name):
        raise ValueError("search output does not match the request")
    return result


async def respond(
    turn: Turn,
    model: MethodModel,
    *,
    extra_messages: Sequence[dict[str, Any]] = (),
    history: Callable[[HistoryRequest], Sequence[dict[str, Any]]] | None = None,
    search: SearchTool | None = None,
    role: str = "answer",
) -> str:
    """Rebuild the optional history prefix each call, run tools in order and return one answer."""
    if search and any(tool.name == search.spec.name for tool in turn.tools):
        raise ValueError("search name conflicts with a business tool")
    messages = [*deepcopy(extra_messages), *chat_messages(turn.events)]
    business = [tool.to_openai_tool() for tool in turn.tools]
    searches = search.limit if search else 0
    while True:
        remaining = turn.remaining_tool_calls
        tools = business.copy() if remaining else []
        if search and searches:
            tools.append(search.spec.to_openai_tool())
        options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        system = {"role": "system", "content": system_prompt(
            has_tools=bool(business), has_search=search is not None, remaining_tool_calls=remaining,
        )}
        request = [system, *messages]
        if history is not None:
            prefix = history(HistoryRequest(
                messages=deepcopy(request), tools=deepcopy(tools), tool_choice=options.get("tool_choice"),
                model=model.model, max_completion_tokens=model._settings.max_completion_tokens,
            ))
            request = [system, *prefix, *messages]
        response = await model.complete(role, request, **options)
        if isinstance(response, str):
            if not response.strip():
                raise ValueError("empty assistant response")
            return response
        messages.append(response)
        before = searches + turn.remaining_tool_calls
        for raw in response["tool_calls"]:
            function = raw["function"]
            call_id, name, arguments = raw["id"], function["name"], function["arguments"]
            if search and name == search.spec.name and searches:
                searches -= 1
                output = await _lookup(search, call_id, name, arguments)
            elif (not search or name != search.spec.name) and turn.remaining_tool_calls:
                output = await turn._invoke(call_id, name, arguments)
            else:
                output = ToolOutput(
                    call_id=call_id, name=name, content="Error: tool call budget exceeded.", is_error=True,
                )
            messages.append(_result_message(output))
        if before == searches + turn.remaining_tool_calls:
            raise ValueError("model requested only unavailable tools")
