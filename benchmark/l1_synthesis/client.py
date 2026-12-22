import asyncio
import hashlib
import json
import os
import time
from contextvars import ContextVar
from pathlib import Path

import httpx
from openai import APIError, APIStatusError, AsyncOpenAI

from benchmark.data import loads_llm_object, read_json, require, write_json

validation_attempt = ContextVar("validation_attempt", default=None)
RETRY_DELAYS = (5.0, 10.0, 15.0)
RETRYABLE_HTTP_STATUS = {408, 409, 429, 500, 502, 503, 504, 524}


def _usage_int(obj, *names):
    if obj is None:
        return None
    extra = getattr(obj, "model_extra", None)
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is None and isinstance(extra, dict):
            value = extra.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _usage_fields(usage) -> dict:
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    cached_input = _usage_int(prompt_details, "cached_tokens")
    if cached_input is None:
        cached_input = _usage_int(usage, "effectiveCachedTokens", "cache_read_tokens", "cached_tokens",
                                  "prompt_cache_hit_tokens")
    cache_write = _usage_int(prompt_details, "cache_write_tokens")
    if cache_write is None:
        cache_write = _usage_int(usage, "cache_write_tokens")
    reasoning = _usage_int(completion_details, "reasoning_tokens")
    if reasoning is None:
        reasoning = _usage_int(usage, "reasoning_tokens")
    return dict(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cached_input_tokens=cached_input,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
    )


class Client:
    def __init__(self, output: Path, concurrency: int = 64, *, base_url=None, api_key=None,
                 model="gpt-6.2-astra", reasoning_effort="high", timeout_seconds=300.0, limit=None,
                 stream: bool = True, use_response_format: bool = True, api: AsyncOpenAI | None = None,
                 request_deadline_seconds: float | None = None, max_tokens: int | None = None):
        require(max_tokens is None or type(max_tokens) is int and max_tokens > 0,
                "max_tokens must be a positive integer")
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.effort = reasoning_effort
        self.stream = stream
        self.use_response_format = use_response_format
        self.max_tokens = max_tokens
        self.request_deadline_seconds = request_deadline_seconds
        self.limit = limit if limit is not None else asyncio.Semaphore(concurrency)
        self.stage = None
        self._owns_api = api is None
        if api is None:
            endpoint = base_url or os.environ["OPENAI_BASE_URL"]
            key = api_key or os.environ["OPENAI_API_KEY"]
            limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
            timeout = httpx.Timeout(timeout_seconds, connect=min(20, timeout_seconds))
            api = AsyncOpenAI(base_url=endpoint, api_key=key, timeout=timeout, max_retries=0,
                              http_client=httpx.AsyncClient(limits=limits, timeout=timeout))
        self.api = api

    async def __aenter__(self):
        if self._owns_api:
            await self.api.__aenter__()
        return self

    async def __aexit__(self, *exc):
        if self._owns_api:
            await self.api.__aexit__(*exc)

    async def ask(self, label, prompt, data, *, cache: bool = True):
        messages = [
            {"role": "system", "content": prompt + "\nReturn exactly one JSON object."},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        return await self._request(label, messages, parse_object=True, cache=cache)

    async def ask_messages(self, label, messages, *, json_mode: bool = True, cache: bool = True):
        return await self._request(label, messages, parse_object=False, json_mode=json_mode, cache=cache)

    async def ask_text(
        self, label: str, system_prompt: str, user_text: str, *, cache: bool = False,
        temperature: float | None = None,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        return await self._request(label, messages, parse_object=False, json_mode=False, cache=cache,
                                   temperature=temperature)

    async def _complete(self, request):
        if not self.stream:
            response = await self.api.chat.completions.create(**request)
            choice = response.choices[0]
            return choice.message.content, choice.finish_reason, response.usage
        stream = await self.api.chat.completions.create(
            **request, stream=True, stream_options={"include_usage": True},
        )
        parts, finish_reason, usage = [], None, None
        async with stream as chunks:
            async for chunk in chunks:
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta and choice.delta.content:
                        parts.append(choice.delta.content)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
        return "".join(parts), finish_reason, usage

    async def _request(self, label, messages, *, parse_object, json_mode: bool = True, cache: bool = True,
                       temperature: float | None = None):
        request = dict(model=self.model, messages=messages)
        if json_mode and self.use_response_format:
            request["response_format"] = {"type": "json_object"}
        if self.effort is not None:
            request["reasoning_effort"] = self.effort
        if self.max_tokens is not None:
            request["max_tokens"] = self.max_tokens
        if temperature is not None:
            request["temperature"] = temperature
        digest = hashlib.sha256(json.dumps([request, parse_object]).encode()).hexdigest()[:16]
        path = self.output / "calls" / f"{label}-{digest}.json"
        if cache and path.exists():
            return read_json(path)["result"]
        outer_attempt = validation_attempt.get()
        delays = RETRY_DELAYS if outer_attempt is None else ()
        for attempt in range(len(delays) + 1):
            async with self.limit:
                start = time.monotonic()
                record = dict(stage=self.stage, label=label, model=self.model, reasoning_effort=self.effort,
                              retry=bool(outer_attempt or attempt), failure=None, missing_usage=True, input_tokens=None,
                              output_tokens=None, cached_input_tokens=None, cache_write_tokens=None,
                              reasoning_tokens=None)
                try:
                    async with asyncio.timeout(self.request_deadline_seconds):
                        content, finish_reason, usage = await self._complete(request)
                    record["missing_usage"] = usage is None
                    if usage is not None:
                        record.update(_usage_fields(usage))
                    require(finish_reason == "stop", f"incomplete response: {finish_reason}")
                    if not json_mode:
                        require(isinstance(content, str) and content.strip(), "empty plain-text response")
                    result = loads_llm_object(content) if parse_object else content
                    if cache:
                        write_json(path, dict(result=result))
                    return result
                except (APIError, httpx.HTTPError, TimeoutError) as exc:
                    record["failure"] = type(exc).__name__
                    if isinstance(exc, APIStatusError) and exc.status_code not in RETRYABLE_HTTP_STATUS:
                        raise
                    if attempt == len(delays):
                        raise
                except (Exception, asyncio.CancelledError) as exc:
                    record["failure"] = type(exc).__name__
                    raise
                finally:
                    record["elapsed_seconds"] = round(time.monotonic() - start, 3)
                    with (self.output / "api_metrics.jsonl").open("a", encoding="utf-8") as stream:
                        print(json.dumps(record), file=stream)
            await asyncio.sleep(delays[attempt])
