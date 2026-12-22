"""Benchmark-owned OpenAI requests, structured parsing, and call usage."""

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Any, Callable, Literal
from urllib.parse import urlsplit

import httpx
from openai import APIError, APIStatusError, AsyncOpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .data import Contract, loads_llm_object


class CallConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = "gpt-6.1-sol"
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "low"
    concurrency: Annotated[int, Field(ge=1)] = 4
    timeout_seconds: Annotated[float, Field(gt=0)] = 240.0
    max_completion_tokens: Annotated[int, Field(ge=256)] = 12000
    max_retries: Annotated[int, Field(ge=0, le=3)] = 3
    stream: bool = False


class CallFailure(RuntimeError):
    pass


async def call_with_retries(client, prompt, payload, output_model, validate):
    """Retry one stateless model request, including parsing and contract checks."""
    errors = []
    for attempt in range(client.config.max_retries + 1):
        result = None
        try:
            result = await client.call_once(prompt, payload, output_model)
            validate(result)
            return result, None, {"attempts": attempt + 1, "attempt_errors": errors}
        except (CallFailure, ValueError) as exc:
            errors.append(str(exc))
        if attempt < client.config.max_retries:
            await asyncio.sleep(2 ** attempt)
    return result, errors[-1], {"attempts": len(errors), "attempt_errors": errors}


def request_schema(output_model, payload):
    schema = output_model.model_json_schema()
    definitions = schema.get("$defs", {})
    if "UserAnnotation" in definitions and "messages" in payload:
        ids = [message["message_id"] for message in payload["messages"] if message["role"] == "user"]
        definitions["UserAnnotation"]["properties"]["user_message_id"]["enum"] = ids
        schema["properties"]["annotations"].update(minItems=len(ids), maxItems=len(ids))
        schema["properties"]["snippet_id"]["enum"] = [payload["snippet_id"]]
    if "UsageCheck" in definitions and "target_user_message" in payload:
        ids = [m["message_id"] for m in payload["context_messages"]]
        ids.append(payload["target_user_message"]["message_id"])
        ids += [entry["user_message_id"] for entry in payload["historical_du"]]
        definitions["UsageCheck"]["properties"]["evidence"]["items"]["enum"] = ids
        for field in ("snippet_id", "before_message_id"):
            schema["properties"][field]["enum"] = [payload[field]]
    return schema


def build_request(config, prompt, payload, output_model):
    schema = request_schema(output_model, payload)
    return {"model": config.model, "reasoning_effort": config.reasoning_effort, "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ], "response_format": {"type": "json_schema", "json_schema": {
        "name": output_model.__name__, "strict": True, "schema": schema,
    }}, "max_completion_tokens": config.max_completion_tokens}


def parse_completion(response, output_model):
    if len(response.choices) != 1:
        raise ValueError("expected exactly one completion")
    choice = response.choices[0]
    if choice.finish_reason != "stop" or choice.message.refusal or choice.message.tool_calls or choice.message.content is None:
        raise ValueError(f"incomplete or invalid structured response: {choice.finish_reason}")
    return output_model.model_validate(loads_llm_object(choice.message.content))


class Client:
    def __init__(self, directory: Path, config: CallConfig):
        key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "")
        if not key.strip() or not base_url.strip():
            raise ValueError("OPENAI_API_KEY and OPENAI_BASE_URL must be provided (uv --env-file .env)")
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise ValueError("OPENAI_BASE_URL must be an HTTP API base URL without credentials or query")
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.config = config
        self.calls_started = 0
        self.semaphore = asyncio.Semaphore(config.concurrency)
        self.api = AsyncOpenAI(api_key=key, base_url=self.base_url, max_retries=0,
                               timeout=config.timeout_seconds)

    async def __aenter__(self):
        await self.api.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.api.__aexit__(*args)

    async def call_once(self, prompt: str, payload: dict, output_model):
        """One structured request; the batch caller owns the compact result file."""
        request = build_request(self.config, prompt, payload, output_model)
        try:
            async with self.semaphore, asyncio.timeout(self.config.timeout_seconds):
                self.calls_started += 1
                response = await self.api.chat.completions.create(**request)
            return parse_completion(response, output_model)
        except (APIError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
            raise CallFailure(f"{type(exc).__name__}: {str(exc).replace(self.key, '[REDACTED]')}") from None


def structured_system_prompt(system_prompt: str, response_format: dict) -> str:
    return (system_prompt
            + "\n\nReturn exactly one JSON object conforming to the JSON Schema below. "
              "Do not include prose or Markdown fences.\nJSON Schema:\n"
            + json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False))


async def collect_stream_completion(stream_resp) -> ChatCompletion:
    """Aggregate an OpenAI ChatCompletionChunk async stream into a standard ChatCompletion."""
    completion_id: str | None = None
    model_name: str | None = None
    created: int | None = None
    usage: dict | None = None
    choices_by_index: dict[int, dict] = {}

    async def _consume(iterator):
        nonlocal completion_id, model_name, created, usage
        async for chunk in iterator:
            chunk_id = getattr(chunk, "id", None)
            if isinstance(chunk_id, str) and chunk_id and completion_id is None:
                completion_id = chunk_id
            chunk_model = getattr(chunk, "model", None)
            if isinstance(chunk_model, str) and chunk_model and model_name is None:
                model_name = chunk_model
            chunk_created = getattr(chunk, "created", None)
            if type(chunk_created) is int and created is None:
                created = chunk_created
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = chunk_usage.model_dump(mode="json") if hasattr(chunk_usage, "model_dump") else dict(chunk_usage)

            for choice in getattr(chunk, "choices", None) or ():
                index = getattr(choice, "index", 0)
                if type(index) is not int or index < 0:
                    raise CallFailure(f"invalid streaming choice index: {index!r}")
                entry = choices_by_index.setdefault(index, {
                    "role": None,
                    "content_parts": [],
                    "saw_content": False,
                    "refusal_parts": [],
                    "saw_refusal": False,
                    "tool_calls": {},
                    "function_call": None,
                    "finish_reason": None,
                })
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    role = getattr(delta, "role", None)
                    if isinstance(role, str) and role and entry["role"] is None:
                        entry["role"] = role
                    content = getattr(delta, "content", None)
                    if content is not None:
                        if not isinstance(content, str):
                            raise CallFailure("streaming delta content must be a string")
                        entry["saw_content"] = True
                        entry["content_parts"].append(content)
                    refusal = getattr(delta, "refusal", None)
                    if refusal is not None:
                        if not isinstance(refusal, str):
                            raise CallFailure("streaming delta refusal must be a string")
                        entry["saw_refusal"] = True
                        entry["refusal_parts"].append(refusal)
                    delta_tcs = getattr(delta, "tool_calls", None)
                    if delta_tcs:
                        for tc in delta_tcs:
                            tc_idx = getattr(tc, "index", len(entry["tool_calls"]))
                            tc_entry = entry["tool_calls"].setdefault(tc_idx, {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            tc_id = getattr(tc, "id", None)
                            if isinstance(tc_id, str) and tc_id:
                                tc_entry["id"] = tc_id
                            tc_type = getattr(tc, "type", None)
                            if isinstance(tc_type, str) and tc_type:
                                tc_entry["type"] = tc_type
                            fn = getattr(tc, "function", None)
                            if fn is not None:
                                fn_name = getattr(fn, "name", None)
                                if isinstance(fn_name, str) and fn_name:
                                    tc_entry["function"]["name"] += fn_name
                                fn_args = getattr(fn, "arguments", None)
                                if isinstance(fn_args, str) and fn_args:
                                    tc_entry["function"]["arguments"] += fn_args
                    delta_fc = getattr(delta, "function_call", None)
                    if delta_fc is not None:
                        if entry["function_call"] is None:
                            entry["function_call"] = {"name": "", "arguments": ""}
                        fc_name = getattr(delta_fc, "name", None)
                        if isinstance(fc_name, str) and fc_name:
                            entry["function_call"]["name"] += fc_name
                        fc_args = getattr(delta_fc, "arguments", None)
                        if isinstance(fc_args, str) and fc_args:
                            entry["function_call"]["arguments"] += fc_args
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason is not None:
                    entry["finish_reason"] = finish_reason

    if hasattr(stream_resp, "__aenter__") and hasattr(stream_resp, "__aexit__"):
        async with stream_resp as active_stream:
            await _consume(active_stream)
    else:
        try:
            await _consume(stream_resp)
        finally:
            aclose = getattr(stream_resp, "aclose", None)
            if callable(aclose):
                await aclose()

    if not choices_by_index:
        raise CallFailure("streaming response contained no completion choices")
    if not completion_id or not model_name:
        raise CallFailure("streaming response missed completion id or model")

    choices = []
    for index in sorted(choices_by_index):
        entry = choices_by_index[index]
        if entry["finish_reason"] is None:
            raise CallFailure("incomplete streaming response: missing finish_reason")
        message = {
            "role": entry["role"] or "assistant",
            "content": "".join(entry["content_parts"]) if entry["saw_content"] else None,
            "refusal": "".join(entry["refusal_parts"]) if entry["saw_refusal"] else None,
        }
        if entry["tool_calls"]:
            message["tool_calls"] = [entry["tool_calls"][idx] for idx in sorted(entry["tool_calls"])]
        if entry["function_call"] is not None:
            message["function_call"] = entry["function_call"]
        choices.append({
            "index": index,
            "finish_reason": entry["finish_reason"],
            "message": message,
        })

    payload = {
        "id": completion_id,
        "object": "chat.completion",
        "created": 0 if created is None else created,
        "model": model_name,
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    try:
        return ChatCompletion.model_validate(payload)
    except ValidationError as exc:
        raise CallFailure(str(exc)) from exc


class TokenUsage(Contract):
    """Explicit token and call accounting; missing usage is tracked rather than faked as zero."""

    input_tokens: Annotated[int, Field(ge=0)] = 0
    output_tokens: Annotated[int, Field(ge=0)] = 0
    total_tokens: Annotated[int, Field(ge=0)] = 0
    calls: Annotated[int, Field(ge=0)] = 0
    missing_usage_calls: Annotated[int, Field(ge=0)] = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
            missing_usage_calls=self.missing_usage_calls + other.missing_usage_calls,
        )

    def usage_status(self) -> Literal["none", "complete", "partial", "missing"]:
        if self.calls == 0:
            return "none"
        if self.missing_usage_calls == 0:
            return "complete"
        if self.missing_usage_calls < self.calls:
            return "partial"
        return "missing"

    def to_summary_dict(self) -> dict[str, Any]:
        return {**self.model_dump(), "usage_status": self.usage_status()}


def usage_from_openai_dict(usage: dict[str, Any] | None) -> TokenUsage:
    """Convert one OpenAI-style usage dict into a single-call TokenUsage."""
    if (
        isinstance(usage, dict)
        and type(usage.get("prompt_tokens")) is int
        and type(usage.get("completion_tokens")) is int
        and usage["prompt_tokens"] >= 0
        and usage["completion_tokens"] >= 0
    ):
        inp = usage["prompt_tokens"]
        out = usage["completion_tokens"]
        tot = usage.get("total_tokens")
        if type(tot) is not int or tot < 0:
            tot = inp + out
        return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=tot, calls=1, missing_usage_calls=0)
    return TokenUsage(calls=1, missing_usage_calls=1)


class TrackedCallFailure(CallFailure):
    """Structured call failure carrying per-attempt TokenUsage and retryability."""

    def __init__(
        self,
        message: str,
        *,
        usage: TokenUsage,
        retryable: bool = True,
        raw_usage: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.usage = usage
        self.retryable = retryable
        self.raw_usage = raw_usage


def _redact_error(exc: BaseException | str, secret: str | None = None) -> str:
    msg = str(exc)
    return msg.replace(secret, "[REDACTED]") if secret else msg


def _parse_strict_completion(response, output_model):
    if len(response.choices) != 1:
        raise ValueError("expected exactly one completion")
    choice = response.choices[0]
    if (
        choice.finish_reason != "stop"
        or choice.message.refusal
        or choice.message.tool_calls
        or choice.message.content is None
    ):
        raise ValueError(f"incomplete or invalid structured response: {choice.finish_reason}")
    raw_obj = loads_llm_object(choice.message.content)
    missing = sorted(set(output_model.model_fields) - set(raw_obj))
    if missing:
        raise ValueError(f"{output_model.__name__} response omitted required fields: {missing!r}")
    return output_model.model_validate(raw_obj)


class UsageTrackingClient(Client):
    """Concurrent OpenAI structured client returning per-attempt TokenUsage alongside each parsed output."""

    async def call_once_with_raw(
        self,
        prompt: str,
        payload: dict,
        output_model,
    ) -> tuple[Any, TokenUsage, dict[str, Any] | None]:
        request = build_request(self.config, prompt, payload, output_model)
        if "response_format" in request:
            request["messages"][0]["content"] = structured_system_prompt(
                request["messages"][0]["content"],
                request["response_format"],
            )
        if self.config.stream:
            request["stream"] = True
            request["stream_options"] = {"include_usage": True}
        call_usage = TokenUsage(calls=1, missing_usage_calls=1)
        raw_usage: dict[str, Any] | None = None
        try:
            async with self.semaphore, asyncio.timeout(self.config.timeout_seconds):
                self.calls_started += 1
                raw_response = await self.api.chat.completions.create(**request)
                response = (
                    await collect_stream_completion(raw_response)
                    if self.config.stream
                    else raw_response
                )
            raw_usage = (
                response.usage.model_dump(mode="json")
                if getattr(response, "usage", None) is not None
                else None
            )
            call_usage = usage_from_openai_dict(raw_usage)
            return _parse_strict_completion(response, output_model), call_usage, raw_usage
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            retryable = not (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code not in {408, 409, 429}
            )
            raise TrackedCallFailure(
                f"{type(exc).__name__}: {_redact_error(exc, self.key)}",
                usage=call_usage,
                retryable=retryable,
                raw_usage=raw_usage,
            ) from None
        except (APIError, httpx.HTTPError, CallFailure, TimeoutError, ValueError, TypeError, AttributeError) as exc:
            raise TrackedCallFailure(
                f"{type(exc).__name__}: {_redact_error(exc, self.key)}",
                usage=call_usage,
                retryable=True,
                raw_usage=raw_usage,
            ) from None

    async def call_once(self, prompt: str, payload: dict, output_model) -> tuple[Any, TokenUsage]:
        parsed, call_usage, _ = await self.call_once_with_raw(prompt, payload, output_model)
        return parsed, call_usage


async def _call_client_once(
    client,
    prompt: str,
    payload: dict,
    output_model,
) -> tuple[Any, TokenUsage, dict[str, Any] | None]:
    if hasattr(client, "call_once_with_raw"):
        return await client.call_once_with_raw(prompt, payload, output_model)
    result, attempt_usage = await client.call_once(prompt, payload, output_model)
    attempt_raw_usage = (
        {
            "prompt_tokens": attempt_usage.input_tokens,
            "completion_tokens": attempt_usage.output_tokens,
            "total_tokens": attempt_usage.total_tokens,
        }
        if attempt_usage.missing_usage_calls == 0
        else None
    )
    return result, attempt_usage, attempt_raw_usage


async def _call_with_retries_and_usage(
    client,
    prompt: str,
    payload: dict,
    output_model,
    validate: Callable[[Any], None] | None = None,
    *,
    inject_validation_error: bool = False,
):
    """Execute one structured LLM call with bounded retries on transient network/JSON/contract errors."""
    errors: list[str] = []
    usage = TokenUsage()
    raw_usages: list[dict[str, Any] | None] = []
    last_validation_error: str | None = None

    for attempt in range(client.config.max_retries + 1):
        call_payload = (
            {**payload, "previous_attempt_error": last_validation_error}
            if attempt > 0 and inject_validation_error and last_validation_error is not None
            else payload
        )
        try:
            result, attempt_usage, attempt_raw_usage = await _call_client_once(
                client, prompt, call_payload, output_model
            )
            usage = usage + attempt_usage
            raw_usages.append(attempt_raw_usage)
            if validate is not None:
                validate(result)
            return (
                result,
                None,
                {"attempts": attempt + 1, "attempt_errors": errors, "raw_usages": raw_usages},
                usage,
            )
        except TrackedCallFailure as exc:
            last_validation_error = None
            usage = usage + exc.usage
            raw_usages.append(exc.raw_usage)
            errors.append(str(exc))
            if not exc.retryable:
                break
        except CallFailure as exc:
            last_validation_error = None
            usage = usage + TokenUsage(calls=1, missing_usage_calls=1)
            raw_usages.append(None)
            errors.append(str(exc))
        except ValueError as exc:
            last_validation_error = str(exc)
            errors.append(str(exc))
        if attempt < client.config.max_retries:
            await asyncio.sleep(2**attempt)

    return (
        None,
        errors[-1],
        {"attempts": len(errors), "attempt_errors": errors, "raw_usages": raw_usages},
        usage,
    )
