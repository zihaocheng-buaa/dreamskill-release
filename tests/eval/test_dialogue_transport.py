"""Verify Judge and user requests through the Chat Completions HTTP boundary."""

import asyncio
import json
import threading

import pytest

from dreamskill_eval.models import ModelServices, ModelSettings, summarize_calls
from eval._client import CallProgress, StructuredLLMClient
from eval._simulator_helpers import RubricCheckOutput, WithdrawnRubricCheckOutput
from eval.types import ModelConfig, TokenUsage
from tests.eval.helpers import LocalOpenAIServer, chat_completion, sse_chat_completion

MODEL = "test-flash"
KEY_ENV = "DIALOGUE_TRANSPORT_TEST_KEY"
JUDGE_PROMPT = "# Task\nCheck the work.\n\n# Output Schema\nReturn the judgment object."
JUDGE_INPUT = "## Conversation\n\n### Turn 1 · User\n> Révise la note.\n\n## Rubric\nCheck the revision."
USER_PROMPT = "# Task\nWrite the user's next message.\n\n# Output Schema\nPlain text."
USER_INPUT = "## Conversation\n\n### Turn 1 · User\n> Révise la note.\n\n## Reply Goal\nAcknowledge the revision."


@pytest.fixture(autouse=True)
def offline_endpoint(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv(KEY_ENV, "synthetic-dialogue-test-key")
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0, 0, 0))


@pytest.mark.parametrize("output_model", [RubricCheckOutput, WithdrawnRubricCheckOutput])
def test_markdown_judge_keeps_one_prompt_schema_and_role_settings(output_model):
    result = {
        "item_checks": [{"item_id": "T1", "reason": "The assistant revised the note.", "status": "pass"}],
        "selected_item_id": None,
        "rubric_feedback": None,
    }
    if output_model is WithdrawnRubricCheckOutput:
        result["misused_withdrawn_facts"] = []
    truncated = chat_completion("{", model=MODEL, finish_reason="length")
    truncated["usage"]["completion_tokens_details"] = {"reasoning_tokens": 4}
    responses = iter([
        truncated,
        chat_completion(json.dumps(result), model=MODEL),
        chat_completion("  Merci !\n", model=MODEL),
    ])

    async def run(server):
        config = ModelSettings(model=MODEL, thinking=False, api_key_env=KEY_ENV, base_url=server.base_url, max_retries=1)
        async with (
            ModelServices(
                config, config, rubric_check_reasoning_effort="high", rubric_check_max_tokens=65536,
                rubric_check_retry_max_tokens=70000,
            ) as models,
            StructuredLLMClient(models.simulator) as client,
        ):
            with models.environment("learning", session_id="s1", turn=1) as costs:
                parsed, error, meta, judge_usage = await client.call_structured(JUDGE_PROMPT, JUDGE_INPUT, output_model)
                reply, reply_error, reply_meta, user_usage = await client.call_text(USER_PROMPT, USER_INPUT)
                assert costs.usage == judge_usage + user_usage
            assert error is None and parsed.model_dump() == result
            assert meta["attempts"] == judge_usage.calls == 2
            assert len(meta["attempt_errors"]) == 1
            assert (reply, reply_error) == ("Merci !", None)
            assert reply_meta == {"attempts": 1, "attempt_errors": []}
            assert user_usage == TokenUsage(calls=1, input_tokens=12, output_tokens=6, total_tokens=18)
        return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        rows = asyncio.run(run(server))

    first, retry, user = server.requests
    for request, limit in ((first, 65536), (retry, 70000)):
        assert request["messages"] == [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": JUDGE_INPUT}]
        assert request["reasoning_effort"] == "high" and request["max_tokens"] == limit
        assert "thinking" not in request
        response_format = request["response_format"]
        assert response_format["type"] == "json_schema"
        schema = response_format["json_schema"]
        assert schema["name"] == output_model.__name__ and schema["strict"] is True
        assert set(schema["schema"]["required"]) == result.keys()
    assert user["messages"] == [{"role": "system", "content": USER_PROMPT}, {"role": "user", "content": USER_INPUT}]
    assert user["thinking"] == {"type": "disabled"} and user["max_tokens"] == 12000
    assert "response_format" not in user and "reasoning_effort" not in user
    assert [row["role"] for row in rows] == ["rubric_check", "rubric_check", "reply_generation"]
    assert [row["status"] for row in rows] == ["failed", "succeeded", "succeeded"]
    assert all((row["phase"], row["session_id"], row["turn"]) == ("learning", "s1", 1) for row in rows)
    assert rows[0]["call_id"] == rows[1]["call_id"] != rows[2]["call_id"]
    summary = summarize_calls(rows)["environment"]
    assert summary["calls"] == 3 and summary["retries"] == summary["failures"] == 1
    assert summary["total_tokens"] == 54 and summary["reasoning_tokens"] == 4


@pytest.mark.parametrize("payload", [JUDGE_INPUT, {"turn": 1}])
def test_judge_retry_retains_context_and_requires_nullable_fields(payload):
    incomplete = {
        "item_checks": [{"item_id": "T1", "reason": "The assistant revised the note.", "status": "pass"}],
        "selected_item_id": None,
    }
    fixed = {**incomplete, "rubric_feedback": None}
    replies = iter([incomplete, fixed])

    async def run(server):
        config = ModelConfig(model=MODEL, api_key_env=KEY_ENV, base_url=server.base_url, max_retries=1)
        async with StructuredLLMClient(config) as client:
            return await client.call_structured(JUDGE_PROMPT, payload, RubricCheckOutput, inject_validation_error=True)

    with LocalOpenAIServer(lambda _: chat_completion(json.dumps(next(replies)), model=MODEL)) as server:
        parsed, error, meta, usage = asyncio.run(run(server))

    assert parsed.model_dump() == fixed and error is None
    assert meta["attempts"] == usage.calls == 2
    (attempt_error,) = meta["attempt_errors"]
    assert "omitted required fields: ['rubric_feedback']" in attempt_error
    first, second = server.requests
    system = first["messages"][0]["content"]
    assert first["messages"][0] == second["messages"][0]
    assert first["response_format"] == second["response_format"]
    if isinstance(payload, str):
        assert system == JUDGE_PROMPT
        assert first["messages"][1]["content"] == payload
        assert second["messages"][1]["content"] == f"{payload}\n\n## Previous Attempt Error\n\n{attempt_error}"
    else:
        assert system.startswith(JUDGE_PROMPT) and system.count("\nJSON Schema:\n") == 1
        assert json.loads(first["messages"][1]["content"]) == payload
        assert json.loads(second["messages"][1]["content"]) == {**payload, "previous_attempt_error": attempt_error}


def test_text_retries_preserve_original_messages_and_account_for_failures():
    responses = iter([
        (503, {"error": {"message": "busy", "usage": {"prompt_tokens": 3, "completion_tokens": 0}}}),
        chat_completion("  \n  ", model=MODEL),
        chat_completion("  Rewrite it.  ", model=MODEL, completion_tokens=None),
        chat_completion('  {"reply": "Merci !"}\n\nBonne journée. \n', model=MODEL),
    ])
    validated = []

    def validate(text):
        validated.append(text)
        if text == "Rewrite it.":
            raise ValueError("The reply did not acknowledge the revision.")

    async def run(server):
        config = ModelSettings(model=MODEL, thinking=False, api_key_env=KEY_ENV, base_url=server.base_url, max_retries=3)
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            with models.environment("learning") as costs:
                reply, error, meta, usage = await client.call_text(USER_PROMPT, USER_INPUT, validate)
                assert usage == costs.usage
            assert error is None and reply == '{"reply": "Merci !"}\n\nBonne journée.'
            assert validated == ["Rewrite it.", reply]
            assert meta["attempts"] == usage.calls == 4
            assert len(meta["attempt_errors"]) == 3
            assert meta["attempt_errors"][-1] == "text validation failed"
            assert usage == TokenUsage(calls=4, missing_usage_calls=1, input_tokens=27, output_tokens=12, total_tokens=39)
            return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        rows = asyncio.run(run(server))

    assert server.requests == [server.requests[0]] * 4
    assert "response_format" not in server.requests[0]
    assert [row["status"] for row in rows] == ["failed", "failed", "failed", "succeeded"]
    assert {row["role"] for row in rows} == {"reply_generation"}
    assert len({row["call_id"] for row in rows}) == 1
    assert rows[0]["status_code"] == 503 and rows[0]["usage"]["total_tokens"] == 3
    assert rows[2]["usage"]["status"] == "unknown"


@pytest.mark.parametrize("stream", [False, True])
def test_blank_text_fails_with_usage_in_standalone_client(stream):
    completion = sse_chat_completion if stream else chat_completion

    async def run(server):
        config = ModelConfig(model=MODEL, api_key_env=KEY_ENV, base_url=server.base_url, stream=stream, max_retries=0)
        async with StructuredLLMClient(config) as client:
            return await client.call_text(USER_PROMPT, USER_INPUT)

    with LocalOpenAIServer(lambda _: completion("  \n  ", model=MODEL)) as server:
        reply, error, meta, usage = asyncio.run(run(server))

    assert reply is None and "non-blank text" in error
    assert meta == {"attempts": 1, "attempt_errors": [error]}
    assert usage == TokenUsage(calls=1, input_tokens=12, output_tokens=6, total_tokens=18)
    assert "response_format" not in server.requests[0]


def test_cancelled_text_accounts_only_for_dispatched_attempts():
    received = threading.Event()
    release = threading.Event()

    def handle(_):
        received.set()
        release.wait(5)
        return chat_completion("Merci !", model=MODEL)

    async def run(server):
        config = ModelSettings(model=MODEL, thinking=False, api_key_env=KEY_ENV, base_url=server.base_url, concurrency=1)
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            sent, queued = CallProgress(), CallProgress()
            with models.environment("learning") as costs:
                active = asyncio.create_task(client.call_text(USER_PROMPT, USER_INPUT, progress=sent))
                try:
                    assert await asyncio.to_thread(received.wait, 3)
                    waiting = asyncio.create_task(client.call_text(USER_PROMPT, USER_INPUT, progress=queued))
                    await asyncio.sleep(0)
                    for task in (waiting, active):
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                finally:
                    release.set()
            assert costs.usage == sent.usage == TokenUsage.unknown()
            assert sent.attempts == 1 and sent.attempt_errors == ["CancelledError"]
            assert queued == CallProgress()
            return models.records

    with LocalOpenAIServer(handle) as server:
        rows = asyncio.run(run(server))

    assert len(server.requests) == 1
    assert all(row["status"] == "cancelled" and row["role"] == "reply_generation" for row in rows)
    assert [(row["sent"], row["outcome_unknown"]) for row in rows] == [(False, False), (True, True)]
