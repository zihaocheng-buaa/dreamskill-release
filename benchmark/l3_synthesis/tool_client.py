"""Run a single assistant turn against the public sandbox."""

import asyncio
import json
import time
from collections.abc import Sequence

import httpx
from openai import APIError, APIStatusError

from benchmark.client import CallFailure, collect_stream_completion
from benchmark.data import require
from benchmark.l1_synthesis.client import RETRY_DELAYS, RETRYABLE_HTTP_STATUS, Client
from eval._tool_args import parse_tool_arguments
from eval._tool_session import ToolSession
from eval.types import ToolCall, ToolSpec


async def _request(client: Client, label: str, messages: list[dict], wire_tools: list[dict], tool_choice: str):
    request = dict(
        model=client.model, reasoning_effort=client.effort, messages=messages,
        tools=wire_tools, tool_choice=tool_choice,
    )
    if client.stream:
        request.update(stream=True, stream_options={"include_usage": True})
    for attempt in range(len(RETRY_DELAYS) + 1):
        async with client.limit:
            start = time.monotonic()
            record = dict(
                stage=client.stage, label=label, model=client.model, reasoning_effort=client.effort,
                retry=attempt > 0, failure=None, missing_usage=True, input_tokens=None, output_tokens=None,
            )
            try:
                response = await client.api.chat.completions.create(**request)
                if client.stream:
                    response = await collect_stream_completion(response)
                if response.usage is not None:
                    record.update(
                        missing_usage=False, input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                    )
                require(len(response.choices) == 1, "expected exactly one completion choice")
                choice = response.choices[0]
                message = choice.message
                calls = []
                for call in message.tool_calls or ():
                    require(call.type == "function" and call.id and call.function.name, "invalid function call")
                    calls.append(call.model_dump(mode="json", include={"id", "type", "function"}))
                require(len({call["id"] for call in calls}) == len(calls), "duplicate tool call ID")
                if calls:
                    require(choice.finish_reason in {"stop", "tool_calls"}, f"incomplete response: {choice.finish_reason}")
                    require(tool_choice == "auto", "assistant returned tool calls with tool_choice=none")
                else:
                    require(choice.finish_reason == "stop", f"incomplete response: {choice.finish_reason}")
                    require(isinstance(message.content, str) and message.content.strip(), "empty plain-text response")
                return message.content, calls
            except (APIError, httpx.HTTPError) as exc:
                record["failure"] = type(exc).__name__
                if isinstance(exc, APIStatusError) and exc.status_code not in RETRYABLE_HTTP_STATUS:
                    raise
                if attempt == len(RETRY_DELAYS):
                    raise
            except CallFailure as exc:
                record["failure"] = type(exc).__name__
                if str(exc) != "incomplete streaming response: missing finish_reason" or attempt == len(RETRY_DELAYS):
                    raise
            except (Exception, asyncio.CancelledError) as exc:
                record["failure"] = type(exc).__name__
                raise
            finally:
                record["elapsed_seconds"] = round(time.monotonic() - start, 3)
                with (client.output / "api_metrics.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(record), file=stream)
        await asyncio.sleep(RETRY_DELAYS[attempt])


async def run_blind_tool_turn(
    client: Client, label: str, *, system_prompt: str, initial_prompt: str,
    tool_session: ToolSession, tools: Sequence[ToolSpec], max_tool_calls: int = 20,
) -> str:
    require(type(max_tool_calls) is int and max_tool_calls >= 0, "max_tool_calls must be a non-negative integer")
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": initial_prompt}]
    wire_tools = [tool.to_openai_tool() for tool in tools]
    invalid_calls = 0
    round_index = 0
    while True:
        round_index += 1
        budget_used = tool_session.turn_calls + invalid_calls
        choice = "auto" if wire_tools and budget_used < max_tool_calls else "none"
        reply, calls = await _request(client, f"{label}-r{round_index}", messages, wire_tools, choice)
        if not calls:
            tool_session.finish_turn(1)
            return reply

        messages.append(dict(role="assistant", content=reply, tool_calls=calls))
        for call in calls:
            call_id, function = call["id"], call["function"]
            if tool_session.turn_calls + invalid_calls >= max_tool_calls:
                content = "Error: tool call limit reached"
            else:
                try:
                    arguments = parse_tool_arguments(function["arguments"])
                except ValueError as exc:
                    invalid_calls += 1
                    content = f"ValidationError: {exc}"
                else:
                    output = tool_session.call(1, ToolCall(call_id=call_id, name=function["name"], arguments=arguments))
                    content = output.content
            messages.append(dict(role="tool", tool_call_id=call_id, content=content))
