"""Verify StructuredLLMClient repairs minor LLM JSON formatting defects and rejects non-JSON."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from eval._client import StrictSchemaModel, StructuredLLMClient
from eval.types import ModelConfig
from tests.eval.helpers import LocalOpenAIServer, chat_completion


class ReplyModel(StrictSchemaModel):
    reply: str


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"reply": "hello",}\n```',
        'Here is the response:\n```json\n{"reply": "hello",}\n```\nHope that helps.',
        'Sure! {"reply": "hello",}',
    ],
)
def test_structured_llm_client_repairs_fenced_and_trailing_comma_json(monkeypatch, content):
    monkeypatch.setenv("EVAL_REPAIR_TEST_KEY", "repair-test-key")

    def handler(body: dict) -> dict:
        return chat_completion(content, model=body["model"])

    async def _call():
        with LocalOpenAIServer(handler) as server:
            config = ModelConfig(
                model="sim-model",
                base_url=server.base_url,
                api_key_env="EVAL_REPAIR_TEST_KEY",
                max_retries=0,
                stream=False,
            )
            async with StructuredLLMClient(config) as client:
                return await client.call_structured("Return JSON.", {"turn": 1}, ReplyModel)

    parsed, err, meta, usage = asyncio.run(_call())
    assert err is None
    assert parsed == ReplyModel(reply="hello")
    assert meta["attempts"] == 1
    assert usage.calls == 1


@pytest.mark.parametrize(
    "bad_content",
    [
        "",
        "   ",
        "not json at all",
        "Sorry: I cannot help with that.",
        "Sorry {I cannot: help} you.",
        "[1, 2]",
        '{"reply": NaN}',
    ],
)
def test_structured_llm_client_rejects_non_json_and_retries_cleanly(monkeypatch, bad_content):
    monkeypatch.setenv("EVAL_REPAIR_TEST_KEY", "repair-test-key")
    monkeypatch.setattr("eval._client.asyncio.sleep", AsyncMock())
    replies = iter([bad_content, '```json\n{"reply": "recovered",}\n```'])

    def handler(body: dict) -> dict:
        return chat_completion(next(replies), model=body["model"])

    async def _call():
        with LocalOpenAIServer(handler) as server:
            config = ModelConfig(
                model="sim-model",
                base_url=server.base_url,
                api_key_env="EVAL_REPAIR_TEST_KEY",
                max_retries=1,
                stream=False,
            )
            async with StructuredLLMClient(config) as client:
                return await client.call_structured("Return JSON.", {"turn": 1}, ReplyModel)

    parsed, err, meta, usage = asyncio.run(_call())
    assert err is None
    assert parsed == ReplyModel(reply="recovered")
    assert meta["attempts"] == 2
    assert len(meta["attempt_errors"]) == 1
    assert usage.calls == 2


def test_structured_llm_client_fails_when_non_json_persists(monkeypatch):
    monkeypatch.setenv("EVAL_REPAIR_TEST_KEY", "repair-test-key")
    monkeypatch.setattr("eval._client.asyncio.sleep", AsyncMock())

    def handler(body: dict) -> dict:
        return chat_completion("Sorry: I cannot help with that.", model=body["model"])

    async def _call():
        with LocalOpenAIServer(handler) as server:
            config = ModelConfig(
                model="sim-model",
                base_url=server.base_url,
                api_key_env="EVAL_REPAIR_TEST_KEY",
                max_retries=1,
                stream=False,
            )
            async with StructuredLLMClient(config) as client:
                return await client.call_structured("Return JSON.", {"turn": 1}, ReplyModel)

    parsed, err, meta, usage = asyncio.run(_call())
    assert parsed is None
    assert err is not None and "expected JSON object" in err
    assert meta["attempts"] == 2
    assert len(meta["attempt_errors"]) == 2
    assert usage.calls == 2
