"""Native OpenAI tool execution within one archived responder call."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any

from json_repair import repair_json
from jsonschema import Draft202012Validator, SchemaError, ValidationError as JsonSchemaValidationError
from openai import AsyncOpenAI, omit
from pydantic import JsonValue

from dreamskill.config import DataError, RoleConfig
from dreamskill.json_input import model_json_text, read_json
from dreamskill.runtime.openai_adapter import CallTrace, RawTerminationError, RetryableOutput
from dreamskill.runtime.types import ChatMessage, ToolExecutor, UseToolCall, UseToolOutput, UseToolSpec

_STRINGS_OR_TRAILING_COMMAS = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', re.DOTALL)
_STRINGS_OR_NONFINITE = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?<![\w.])(-?Infinity|NaN)(?![\w.])""",
    re.DOTALL,
)
_KEY_SCAN_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}\[\]:,]|[^\s{}\[\]:,"\' ]+', re.DOTALL)


class ToolCallbackError(Exception):
    def __init__(self, original: Exception) -> None:
        super().__init__(str(original))
        self.original = original


def _ensure_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{path}[{index}]")


def validate_parameters_schema(schema: Mapping[str, Any] | bool | None) -> None:
    if schema is None:
        return
    if not isinstance(schema, (Mapping, bool)):
        raise ValueError("parameters schema must be a JSON object or boolean")
    try:
        Draft202012Validator.check_schema(dict(schema) if isinstance(schema, Mapping) else schema)
    except SchemaError as exc:
        raise ValueError(f"invalid JSON Schema: {exc.message}") from exc


def _validate_schema_node(value: Any, schema: Mapping[str, Any] | bool) -> None:
    validate_parameters_schema(schema)
    validator = Draft202012Validator(dict(schema) if isinstance(schema, Mapping) else schema)
    try:
        validator.validate(value)
    except JsonSchemaValidationError as exc:
        if exc.validator == "required":
            raise ValueError(f"missing required field: {exc.message}") from exc
        raise ValueError(exc.message) from exc


def _decode_key_token(raw: str) -> str:
    if raw[0] == '"':
        try:
            return json.loads(raw)
        except ValueError:
            return raw[1:-1]
    if raw[0] == "'":
        inner = raw[1:-1].replace('\\"', '"').replace("\\'", "'")
        try:
            return json.loads(f'"{inner}"')
        except ValueError:
            return inner
    return raw


def _check_no_duplicate_keys(text: str) -> None:
    tokens = [match.group(0) for match in _KEY_SCAN_TOKEN.finditer(text)]
    stack: list[tuple[str, set[str]]] = []
    for idx, tok in enumerate(tokens):
        if tok == "{":
            stack.append(("obj", set()))
        elif tok == "[":
            stack.append(("arr", set()))
        elif tok in ("}", "]"):
            if stack:
                stack.pop()
        elif (
            stack
            and stack[-1][0] == "obj"
            and tok not in (":", ",")
            and idx + 1 < len(tokens)
            and tokens[idx + 1] == ":"
            and (idx == 0 or tokens[idx - 1] != ":")
        ):
            key = _decode_key_token(tok)
            if key in stack[-1][1]:
                raise ValueError(f"duplicate JSON key: {key!r}")
            stack[-1][1].add(key)


def parse_tool_arguments(raw_arguments: str, parameters: dict[str, JsonValue] | None) -> dict[str, JsonValue]:
    trimmed = model_json_text(raw_arguments.strip())
    if not trimmed:
        raise ValueError("empty arguments string")
    try:
        parsed = read_json(_STRINGS_OR_TRAILING_COMMAS.sub(lambda match: match[1] or "", trimmed))
    except json.JSONDecodeError as exc:
        if not trimmed.startswith("{") or not trimmed.endswith("}"):
            raise ValueError(str(exc)) from exc
        for token in _STRINGS_OR_NONFINITE.finditer(trimmed):
            if token[1] is not None:
                raise ValueError(f"invalid JSON constant: {token[1]}")
        _check_no_duplicate_keys(trimmed)
        repaired = repair_json(trimmed, strict=True)
        if not isinstance(repaired, str) or not repaired.strip():
            raise ValueError(str(exc)) from exc
        parsed = read_json(repaired)
    if not isinstance(parsed, dict):
        raise ValueError("arguments must be a JSON object")
    _ensure_finite(parsed)
    if parameters is not None:
        _validate_schema_node(parsed, parameters)
    return parsed


@dataclass
class ToolBudget:
    exec_remaining: int
    error_remaining: int

    @property
    def choice(self) -> str:
        return "auto" if self.exec_remaining > 0 and self.error_remaining > 0 else "none"


@dataclass(frozen=True)
class ToolAttemptExecutor:
    """Delegate invalid attempts as well as parsed calls to a budgeted environment."""

    invoke: Callable[[str, str, dict[str, JsonValue] | str], Awaitable[UseToolOutput]]

    async def __call__(self, call: UseToolCall) -> UseToolOutput:
        return await self.invoke(call.call_id, call.name, call.arguments)


async def dispatch_tool_call(
    *,
    call_id: str,
    name: str,
    raw_arguments: str,
    specs_by_name: Mapping[str, UseToolSpec],
    executor: ToolExecutor,
    budget: ToolBudget,
    deadline: float,
    executor_label: str = "tool_executor",
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if check_cancelled is not None:
        check_cancelled()
    spec = specs_by_name.get(name)
    if budget.choice == "none":
        return {"call_id": call_id, "name": name, "content": "Error: tool call budget exceeded.", "is_error": True}
    call = None
    if spec is None:
        content = f"Error: unknown tool {name!r}."
    else:
        try:
            arguments = parse_tool_arguments(raw_arguments, spec.parameters)
            call = UseToolCall(call_id=call_id, name=name, arguments=arguments)
        except (ValueError, RecursionError) as exc:
            content = f"Error: invalid JSON arguments: {exc}"
    if call is None and not isinstance(executor, ToolAttemptExecutor):
        budget.error_remaining -= 1
        return {"call_id": call_id, "name": name, "content": content, "is_error": True}
    if time.monotonic() >= deadline:
        raise TimeoutError("shared delivery deadline exhausted before tool execution")
    budget.exec_remaining -= 1
    if call is None:
        output = await executor.invoke(call_id, name, raw_arguments)
    else:
        output = await executor(call)
    if not isinstance(output, UseToolOutput) or (output.call_id, output.name) != (call_id, name):
        raise DataError(f"{executor_label} must return a UseToolOutput matching its call ID and name")
    content = output.content
    if output.is_error and not content.startswith("Error:"):
        content = f"Error: {content}"
    return {"call_id": call_id, "name": name, "content": content, "is_error": output.is_error}


@dataclass(frozen=True)
class ToolLoop:
    specs: tuple[UseToolSpec, ...]
    executor: ToolExecutor
    max_calls: int
    tool_prompt: Callable[[int], str] | None = None

    async def run(
        self, client: AsyncOpenAI, config: RoleConfig, initial: tuple[ChatMessage, ...], trace: CallTrace,
    ) -> str:
        messages = [message.model_dump() for message in initial]
        tools = [spec.to_openai_tool() for spec in self.specs]
        specs_by_name = {spec.name: spec for spec in self.specs}
        budget = ToolBudget(self.max_calls, self.max_calls)
        while True:
            timeout = trace.deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError("shared delivery deadline exhausted before model request")
            tool_choice = "none" if trace.pending_repair and budget.exec_remaining < self.max_calls else budget.choice
            attempt = trace.begin_attempt()
            attempt.request_messages = list(messages)
            if self.tool_prompt is not None:
                remaining = budget.exec_remaining if tool_choice == "auto" else 0
                attempt.request_messages[0] = {"role": "system", "content": self.tool_prompt(remaining)}
            if attempt.repair_feedback:
                first = attempt.request_messages[0]
                if first["role"] == "system":
                    attempt.request_messages[0] = dict(first, content=first["content"] + "\n\n" + attempt.repair_feedback)
                else:
                    attempt.request_messages.insert(0, {"role": "system", "content": attempt.repair_feedback})
            tool_results: list[dict[str, Any]] = []
            attempt.parsed_output = {"tool_choice": tool_choice, "tool_results": tool_results}
            request = {
                "model": config.model,
                "messages": attempt.request_messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "temperature": config.temperature if config.temperature is not None else omit,
                "reasoning_effort": config.reasoning_effort or omit,
                "timeout": timeout,
            }
            if config.stream:
                async with await client.chat.completions.create(
                    **request, stream=True, stream_options={"include_usage": True},
                ) as stream:
                    async for chunk in stream:
                        attempt.observe_stream_chunk(chunk)
            else:
                completion = await client.chat.completions.create(**request, stream=False)
                attempt.observe_completion(completion)
            mode = "tool" if attempt.tool_calls_by_index and tool_choice == "auto" else "text"
            try:
                attempt.check_raw_termination(mode, streamed=config.stream)
            except RetryableOutput as error:
                if not trace.retry_output(error, config.max_repair_attempts):
                    raise
                continue
            if not attempt.tool_calls_by_index:
                return "".join(attempt.text_parts)

            tool_calls = [attempt.tool_calls_by_index[i] for i in sorted(attempt.tool_calls_by_index)]
            call_ids = [tool["id"] for tool in tool_calls]
            if any(not isinstance(call_id, str) or not call_id.strip() for call_id in call_ids):
                raise RawTerminationError("invalid_output", "tool call is missing a call ID")
            if len(set(call_ids)) != len(call_ids):
                raise RawTerminationError("invalid_output", "tool call IDs must be unique within a response")
            assistant = {
                "role": "assistant",
                "content": "".join(attempt.text_parts) if attempt.saw_content else None,
                "tool_calls": [
                    {"id": tool["id"], "type": "function", "function": {
                        "name": tool["name"], "arguments": tool["arguments"],
                    }}
                    for tool in tool_calls
                ],
            }
            if attempt.reasoning_provided:
                assistant["reasoning_content"] = "".join(attempt.reasoning_parts)
            messages.append(assistant)
            for tool in tool_calls:
                try:
                    res = await dispatch_tool_call(
                        call_id=tool["id"],
                        name=tool["name"],
                        raw_arguments=tool["arguments"],
                        specs_by_name=specs_by_name,
                        executor=self.executor,
                        budget=budget,
                        deadline=trace.deadline,
                    )
                except TimeoutError:
                    raise
                except Exception as exc:
                    raise ToolCallbackError(exc) from exc
                tool_results.append(res)
                messages.append({"role": "tool", "tool_call_id": res["call_id"], "content": res["content"]})
            trace.finalize_current(status="succeeded")
