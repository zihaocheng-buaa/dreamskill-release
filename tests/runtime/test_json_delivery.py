"""Malformed structured JSON cannot silently change model intent."""

import asyncio
import json

import pytest

from dreamskill import AppConfig, SelectionReview
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from tests.runtime.local_openai import (
    JsonResponse,
    SseResponse,
    chat_completion,
    local_openai_server,
    sse_chunk,
    sse_usage_chunk,
)


@pytest.mark.parametrize("stream", [False, True])
def test_native_schema_is_in_system_message_on_initial_request_and_repair(monkeypatch, stream):
    monkeypatch.setenv("VERIFY_KEY", "local-native-schema-key")
    system = "Select skills by name."
    user = "Choose the report skill."
    invalid = '{"selected_skills":[]}'
    valid = '{"skill_ids":["reports"]}'
    supplied = iter([invalid, valid])

    def handler(request):
        content = next(supplied)
        model = request.body["model"]
        if stream:
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", content=content),
                sse_chunk(model=model, finish_reason="stop"),
                sse_usage_chunk(model=model, prompt_tokens=20, completion_tokens=10, total_tokens=30),
            ])
        return JsonResponse(chat_completion(content, model=model))

    async def select(config):
        async with ModelRuntime(config) as runtime:
            return await runtime.structured(
                "skill_selector",
                [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
                SelectionReview,
                call=CallSpec(call_id="select", kind="use", stage="use", action="select"),
            )

    with local_openai_server(handler) as (url, requests):
        config = AppConfig.model_validate({"defaults": {
            "base_url": url, "model": "test-model", "api_key_env": "VERIFY_KEY", "stream": stream,
            "output_mode": "native", "max_retries": 0, "max_repair_attempts": 1,
        }})
        result = asyncio.run(select(config))

    assert result == SelectionReview.model_validate_json(valid)
    assert len(requests) == 2
    prefix = (
        system + "\n\nReturn exactly one JSON object conforming to the JSON Schema below. "
        "Do not include prose or Markdown fences.\nJSON Schema:\n"
    )
    for request in requests:
        assert request.path == "/v1/chat/completions"
        assert request.body["stream"] is stream
        assert "tools" not in request.body
        response_format = request.body["response_format"]
        assert response_format["type"] == "json_schema"
        json_schema = response_format["json_schema"]
        assert json_schema["name"] == "SelectionReview" and json_schema["strict"] is True
        schema = json_schema["schema"]
        assert schema["type"] == "object" and schema["required"] == ["skill_ids"]
        assert schema["properties"]["skill_ids"]["items"]["type"] == "string"
        assert schema["additionalProperties"] is False
        system_message, user_message, *_ = request.body["messages"]
        assert system_message["role"] == "system"
        assert system_message["content"].startswith(prefix)
        assert json.loads(system_message["content"][len(prefix):]) == schema
        assert user_message == {"role": "user", "content": user}

    assert requests[0].body["response_format"] == requests[1].body["response_format"]
    previous, feedback = requests[1].body["messages"][2:]
    assert previous["role"] == "assistant" and previous["content"] == invalid
    assert feedback["role"] == "user" and "skill_ids" in feedback["content"]


@pytest.mark.parametrize("mode", ["native", "tool"])
def test_duplicate_json_fields_require_repair(monkeypatch, mode):
    monkeypatch.setenv("VERIFY_KEY", "local-json-repair-key")
    valid = '{"skill_ids":["reports"]}'
    ambiguous = '{"skill_ids":[],' + valid[1:]
    supplied = iter([ambiguous, valid])

    def handler(request):
        output = next(supplied)
        model = request.body["model"]
        if mode == "native":
            return JsonResponse(chat_completion(output, model=model))
        name = request.body["tools"][0]["function"]["name"]
        tool_call = {"id": "check", "type": "function", "function": {"name": name, "arguments": output}}
        return JsonResponse(chat_completion(None, model=model, finish_reason="tool_calls", tool_calls=[tool_call]))

    async def select(config):
        async with ModelRuntime(config) as runtime:
            result = await runtime.structured(
                "skill_selector", [ChatMessage(role="user", content="Choose the report skill.")],
                SelectionReview, call=CallSpec(call_id="select", kind="use", stage="use", action="select"),
            )
            return result, runtime.call_records["select"]

    with local_openai_server(handler) as (url, requests):
        config = AppConfig.model_validate({"defaults": {
            "base_url": url, "model": "test-model", "api_key_env": "VERIFY_KEY",
            "output_mode": mode, "max_retries": 0, "max_repair_attempts": 1,
        }})
        result, record = asyncio.run(select(config))

    assert len(requests) == record.usage.calls == 2
    assert requests[0].body["messages"][0]["role"] == ("system" if mode == "native" else "user")
    assert result.skill_ids == ["reports"]
    assert record.attempts[0].status == "failed"
    assert record.attempts[0].parsed_output is None
    assert "duplicate JSON key" in json.dumps(requests[1].body["messages"])


@pytest.mark.parametrize("mode", ["native", "tool"])
@pytest.mark.parametrize("stream", [True, False])
def test_single_json_block_normalization_preserves_wire_text_and_rejects_ambiguity(monkeypatch, mode, stream):
    monkeypatch.setenv("VERIFY_KEY", "local-json-fence-key")
    answers = [
        '```json\n{"skill_ids": [], "skill_ids": ["other"]}\n```',
        'Note\n```json\n{"skill_ids": ["other"]}\n```',
        '  ```json\n{"skill_ids": [" reports ", "reports"]}\n```  ',
    ]

    def handler(request):
        output = answers[len(requests) - 1]
        name = "SelectionReview"
        tool = {"id": "choose", "type": "function", "function": {"name": name, "arguments": output}}
        stop = "stop" if mode == "native" else "tool_calls"
        if stream:
            part = {"content": output} if mode == "native" else {"tool_calls": [dict(tool, index=0)]}
            return SseResponse(chunks=[
                sse_chunk(model="test", role="assistant", **part),
                sse_chunk(model="test", finish_reason=stop),
                sse_usage_chunk(model="test", prompt_tokens=20, completion_tokens=10, total_tokens=30),
            ])
        return JsonResponse(chat_completion(output if mode == "native" else None, finish_reason=stop,
                                            tool_calls=[tool] if mode == "tool" else None))

    async def exercise():
        config = AppConfig.model_validate({"defaults": {
            "base_url": url, "model": "test", "api_key_env": "VERIFY_KEY", "stream": stream,
            "output_mode": mode, "max_retries": 0, "max_repair_attempts": 2,
        }})
        async with ModelRuntime(config) as runtime:
            result = await runtime.structured(
                "skill_selector", [{"role": "user", "content": "Choose."}], SelectionReview,
                call=CallSpec(call_id="select", kind="use", stage="use", action="select"),
            )
            assert result.skill_ids == ["reports"]
            attempts = runtime.call_records["select"].attempts
            assert [a.status for a in attempts] == ["failed", "failed", "succeeded"]
            assert [a.response_text if mode == "native" else a.tool_calls[0]["arguments"] for a in attempts] == answers

    with local_openai_server(handler) as (url, requests):
        asyncio.run(exercise())
