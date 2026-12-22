"""Model-service boundary tests; these do not establish annotation quality."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict

from benchmark.client import (
    CallConfig,
    CallFailure,
    Client,
    TrackedCallFailure,
    UsageTrackingClient,
    _call_with_retries_and_usage,
    request_schema,
)
from benchmark.data import UsageAnnotation


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    result: str


def completion(content='{"result":"ok"}', finish_reason="stop"):
    return ChatCompletion.model_validate({"id": "test-call", "object": "chat.completion", "created": 0,
        "model": "gpt-6.1-sol", "choices": [{"index": 0, "finish_reason": finish_reason,
        "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


@pytest.fixture
def environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-not-a-real-credential")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")


def test_call_once_sends_structured_request_and_returns_parsed_result(tmp_path, environment, monkeypatch):
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(return_value=completion())
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            assert (await client.call_once("instruction", {"x": 1}, Answer)).result == "ok"
            assert remote.await_count == 1
            request = remote.call_args.kwargs
            assert request["messages"] == [{"role": "system", "content": "instruction"},
                                           {"role": "user", "content": '{"x": 1}'}]
            assert request["response_format"]["json_schema"]["strict"] is True
            assert client.api.max_retries == 0
    asyncio.run(run())


@pytest.mark.parametrize("result", [completion("{broken"), completion(finish_reason="length")])
def test_invalid_response_fails_without_silent_retry(tmp_path, environment, monkeypatch, result):
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(return_value=result)
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            with pytest.raises(CallFailure):
                await client.call_once("instruction", {}, Answer)
            assert remote.await_count == 1
    asyncio.run(run())


def test_response_schema_constrains_real_message_ids_and_empty_history():
    packet = {"snippet_id": "s0", "before_message_id": "s0:a", "historical_du": [],
              "target_user_message": {"message_id": "s0:u", "role": "user", "content": "Hello"},
              "context_messages": []}
    schema = request_schema(UsageAnnotation, packet)
    rubric = schema["$defs"]["UsageCheck"]["properties"]
    assert rubric["evidence"]["items"]["enum"] == ["s0:u"]
    assert schema["properties"]["snippet_id"]["enum"] == ["s0"]
    assert schema["properties"]["before_message_id"]["enum"] == ["s0:a"]


def test_call_once_does_not_retry_explicit_service_failure(tmp_path, environment, monkeypatch):
    class ServiceFailure(ValueError):
        status_code = 524
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(side_effect=ServiceFailure("relay returned 524"))
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            with pytest.raises(CallFailure, match="524"):
                await client.call_once("instruction", {}, Answer)
            assert remote.await_count == 1
    asyncio.run(run())


def test_service_error_redacts_credentials(tmp_path, environment, monkeypatch):
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(side_effect=ValueError("echoed test-only-not-a-real-credential"))
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            with pytest.raises(CallFailure, match=r"\[REDACTED\]") as error:
                await client.call_once("instruction", {}, Answer)
            assert "test-only-not-a-real-credential" not in str(error.value)
            assert remote.await_count == 1
    asyncio.run(run())


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"result": "ok",}\n```',
        'Sure, here is the JSON:\n{"result": "ok",}\nDone.',
    ],
)
def test_clients_repair_fenced_and_trailing_comma_json(tmp_path, environment, monkeypatch, content):
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(return_value=completion(content))
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            assert (await client.call_once("instruction", {}, Answer)).result == "ok"
        async with UsageTrackingClient(tmp_path, CallConfig(stream=False)) as tracked:
            remote = AsyncMock(return_value=completion(content))
            monkeypatch.setattr(tracked.api.chat.completions, "create", remote)
            parsed, usage = await tracked.call_once("instruction", {}, Answer)
            assert parsed.result == "ok" and usage.calls == 1
    asyncio.run(run())


@pytest.mark.parametrize(
    "bad_content",
    [
        "",
        "   ",
        "not json at all",
        "Sorry: I cannot help with that.",
        "Sorry {I cannot: help} you.",
        "[1, 2]",
        '{"result": NaN}',
    ],
)
def test_clients_reject_non_json_and_non_object_outputs(tmp_path, environment, monkeypatch, bad_content):
    async def run():
        async with Client(tmp_path, CallConfig()) as client:
            remote = AsyncMock(return_value=completion(bad_content))
            monkeypatch.setattr(client.api.chat.completions, "create", remote)
            with pytest.raises(CallFailure):
                await client.call_once("instruction", {}, Answer)
        async with UsageTrackingClient(tmp_path, CallConfig(stream=False, max_retries=1)) as tracked:
            remote = AsyncMock(return_value=completion(bad_content))
            monkeypatch.setattr(tracked.api.chat.completions, "create", remote)
            with pytest.raises(TrackedCallFailure):
                await tracked.call_once("instruction", {}, Answer)
            remote = AsyncMock(side_effect=[completion(bad_content), completion('```json\n{"result":"ok",}\n```')])
            monkeypatch.setattr(tracked.api.chat.completions, "create", remote)
            monkeypatch.setattr("benchmark.client.asyncio.sleep", AsyncMock())
            parsed, err, meta, usage = await _call_with_retries_and_usage(tracked, "instruction", {}, Answer)
            assert err is None and parsed == Answer(result="ok")
            assert meta["attempts"] == 2 and len(meta["attempt_errors"]) == 1 and usage.calls == 2
    asyncio.run(run())
