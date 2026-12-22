"""Tool-assisted use and closed-book learning through the public entry points."""

import asyncio
import json

import pytest

import dreamskill
from dreamskill.storage.runs import read_call
from dreamskill_eval import system_prompt
from tests.integration.learning_cases import LearningService, create, selection, task
from tests.runtime.local_openai import (
    JsonResponse, SseResponse, chat_completion, local_openai_server, sse_chunk, sse_usage_chunk,
)
from tests.runtime.material import model_input


SEARCH = {
    "name": "find_rooms",
    "description": "Find available meeting rooms.",
    "parameters": {"type": "object", "properties": {"floor": {"type": "integer"}}},
}


def config_for(tmp_path, monkeypatch, url, **options):
    monkeypatch.setenv("DREAMSKILL_TEST_KEY", "test-runtime-secret")
    return dreamskill.AppConfig.model_validate({
        "workspace": tmp_path / "workspace",
        "defaults": {
            "base_url": url, "api_key_env": "DREAMSKILL_TEST_KEY", "model": "primary",
            "timeout_seconds": 5, "max_retries": 0, **options,
        },
    })


def tool_call(call_id, arguments, *, name="find_rooms"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.mark.parametrize("options, message", [
    ({"tools": [SEARCH]}, "tool_executor"),
    ({"max_tool_calls": 0}, "max_tool_calls"),
])
def test_use_validates_tool_options_before_starting(tmp_path, options, message):
    config = dreamskill.AppConfig(workspace=tmp_path / "workspace")
    with pytest.raises(dreamskill.DataError, match=message):
        asyncio.run(dreamskill.use(config, request="Find a meeting room.", **options))
    assert not config.workspace.exists()


def test_empty_tools_use_the_same_text_request(tmp_path, monkeypatch):
    with local_openai_server(lambda _: JsonResponse(chat_completion("The agenda is ready."))) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url)
        plain = asyncio.run(dreamskill.use(config, request="Write a meeting agenda."))
        empty = asyncio.run(dreamskill.use(config, request="Write a meeting agenda.", tools=[]))

    assert plain.status == empty.status == "completed"
    assert plain.response == empty.response == "The agenda is ready."
    assert plain.usage == empty.usage
    assert requests[0].body == requests[1].body
    assert {"tools", "tool_choice"}.isdisjoint(requests[0].body)
    assert requests[0].body["messages"][0]["content"] == system_prompt(has_tools=False)
    assert "no external tools are provided" in requests[0].body["messages"][0]["content"]


def test_use_executes_multiple_tool_steps_and_archives_the_response(tmp_path, monkeypatch):
    completions = iter([
        chat_completion(selection(["rooms"])),
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("first", '{"floor": 2}')]),
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("second", '{"floor": 3}')]),
        chat_completion("Room Fern on floor 3 is available."),
    ])
    executed = []

    async def execute(call):
        executed.append((call.call_id, call.name, call.arguments))
        content = "No rooms" if call.call_id == "first" else "Room Fern is available"
        return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content=content)

    with local_openai_server(lambda _: JsonResponse(next(completions))) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url, temperature=0.2, reasoning_effort="low")
        seed = tmp_path / "room.md"
        seed.write_text("---\nname: Room searches\ndescription: Find meeting rooms.\n---\n"
                        "## Search order\n- Search lower floors first.\n", encoding="utf-8")
        dreamskill.init(config, skill_files={"rooms": seed})
        result = asyncio.run(dreamskill.use(
            config, request="Find a meeting room on floor 2 or 3.", tools=[SEARCH],
            tool_executor=execute,
        ))

    assert result.status == "completed"
    assert result.response == "Room Fern on floor 3 is available."
    assert result.respond_call_id == "respond"
    assert executed == [("first", "find_rooms", {"floor": 2}), ("second", "find_rooms", {"floor": 3})]
    assert requests[0].headers["authorization"] == "Bearer test-runtime-secret"
    selector, *requests = requests
    assert "tools" not in selector.body
    assert model_input(selector.body)["skill_catalog"] == [{
        "skill_id": "rooms", "name": "Room searches", "description": "Find meeting rooms.", "headings": ["Search order"],
    }]
    for request, remaining in zip(requests, (20, 19, 18), strict=True):
        assert request.body["messages"][0]["content"] == system_prompt(has_tools=True, remaining_tool_calls=remaining)
        assert request.body["messages"][1]["role"] == "system"
        assert "Apply the relevant parts together" in request.body["messages"][1]["content"]
        assert request.body["tools"] == [{"type": "function", "function": SEARCH}]
        assert request.body["model"] == "primary"
        assert request.body["temperature"] == 0.2
        assert request.body["reasoning_effort"] == "low"
        assert model_input(request.body)["skills"] == [{
            "name": "Room searches", "description": "Find meeting rooms.",
            "content": "## Search order\n- Search lower floors first.",
        }]
    assert requests[1].body["messages"][-2]["tool_calls"] == [tool_call("first", '{"floor": 2}')]
    assert requests[1].body["messages"][-1] == {"role": "tool", "tool_call_id": "first", "content": "No rooms"}
    assert requests[2].body["messages"][-1]["tool_call_id"] == "second"
    record = read_call(result.run_dir / "calls" / "respond.json")
    assert record.result == result.response
    assert record.usage == dreamskill.TokenUsage(
        calls=3, missing_usage_calls=0, input_tokens=60, output_tokens=30, total_tokens=90,
    )
    assert result.usage == record.usage + read_call(result.run_dir / "calls" / "select.json").usage
    assert [attempt.http_attempts for attempt in record.attempts] == [1, 1, 1]


def test_tool_budget_returns_errors_for_invalid_and_unexecuted_calls(tmp_path, monkeypatch):
    completions = iter([
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("malformed", '{"floor":')]),
        chat_completion(None, finish_reason="tool_calls", tool_calls=[
            tool_call("valid", '{"floor":4}'), tool_call("also-valid", '{"floor":5}'),
            tool_call("over-budget", '{"floor":6}'),
        ]),
        chat_completion("Room Aspen is available."),
    ])
    executed = []

    async def execute(call):
        executed.append(call.call_id)
        return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content="Room Aspen")

    with local_openai_server(lambda _: JsonResponse(next(completions))) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url)
        result = asyncio.run(dreamskill.use(
            config, request="Find a room.", tools=[{"type": "function", "function": SEARCH}],
            tool_executor=execute, max_tool_calls=2,
        ))

    assert result.status == "completed"
    assert result.response == "Room Aspen is available."
    assert executed == ["valid", "also-valid"]
    assert requests[1].body["messages"][-1]["content"].startswith("Error: invalid JSON arguments:")
    assert requests[2].body["tool_choice"] == "none"
    assert requests[2].body["messages"][0]["content"] == system_prompt(has_tools=True, remaining_tool_calls=0)
    assert all(request.body["messages"][1] == {"role": "user", "content": "Find a room."} for request in requests)
    assert requests[2].body["messages"][-3:] == [
        {"role": "tool", "tool_call_id": "valid", "content": "Room Aspen"},
        {"role": "tool", "tool_call_id": "also-valid", "content": "Room Aspen"},
        {"role": "tool", "tool_call_id": "over-budget", "content": "Error: tool call budget exceeded."},
    ]


def test_streamed_tools_replay_deltas_and_account_for_retries_and_missing_usage(tmp_path, monkeypatch):
    calls = [tool_call("rooms", '{"floor":'), {"index": 0, "function": {"arguments": "3}"}}]
    replies = iter([
        JsonResponse({"error": {"message": "Try again"}}, status=429, headers={"retry-after-ms": "1"}),
        SseResponse([
            sse_chunk(role="assistant", reasoning_content="Look for a room"),
            sse_chunk(tool_calls=[{"index": 0, **calls[0]}]),
            sse_chunk(tool_calls=calls[1:]),
            sse_chunk(finish_reason="tool_calls"),
            sse_usage_chunk(prompt_tokens=17, completion_tokens=7, total_tokens=24),
        ]),
        SseResponse([
            sse_chunk(role="assistant", content="No rooms."),
            sse_chunk(finish_reason="stop"),
        ]),
    ])
    executed = []

    async def execute(call):
        executed.append(call.arguments)
        return dreamskill.UseToolOutput(
            call_id=call.call_id, name=call.name, content="No rooms. test-runtime-secret",
        )

    with local_openai_server(lambda _: next(replies)) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url, stream=True, max_retries=1)
        result = asyncio.run(dreamskill.use(
            config, request="Find a room.", tools=[dreamskill.UseToolSpec(**SEARCH)], tool_executor=execute,
        ))

    assert result.status == "completed"
    assert result.response == "No rooms."
    assert executed == [{"floor": 3}]
    assert all(request.body["stream_options"] == {"include_usage": True} for request in requests)
    assert requests[-1].body["messages"][-2]["reasoning_content"] == "Look for a room"
    archive = result.run_dir / "calls" / "respond.json"
    assert "test-runtime-secret" not in archive.read_text()
    record = read_call(archive)
    assert record.usage == result.usage == dreamskill.TokenUsage(
        calls=3, missing_usage_calls=2, input_tokens=17, output_tokens=7, total_tokens=24,
    )
    assert [(a.status_code, a.retry_count) for a in record.attempts[0].transport_attempts] == [
        (429, 0), (200, 1),
    ]


def test_tool_execution_shares_responder_deadline(tmp_path, monkeypatch):
    cancelled = []

    async def execute(call):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(call.call_id)

    completion = chat_completion(
        None, finish_reason="tool_calls", tool_calls=[tool_call("pending", '{"floor":3}')],
    )
    with local_openai_server(lambda _: JsonResponse(completion)) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url, timeout_seconds=1)
        result = asyncio.run(dreamskill.use(
            config, request="Find a room.", tools=[SEARCH], tool_executor=execute,
        ))

    assert result.status == "execution_failed"
    assert result.error.kind == "timeout"
    assert cancelled == ["pending"]
    assert len(requests) == result.usage.calls == 1
    record = read_call(result.run_dir / "calls" / "respond.json")
    assert record.status == "failed"
    assert record.usage == result.usage


def test_tool_trace_supports_closed_book_validation_and_publication(tmp_path, monkeypatch):
    trace = '{"tool":"find_rooms","arguments":{"floor":3},"result":{"available":["Fern"]}}'
    conversation = {
        "conversation_id": "room-search",
        "messages": [
            {"role": "user", "message_id": "u0", "content": (
                "When arranging meetings, list rooms on the same floor before other options. "
                "Ask me to confirm my choice before reserving a room."
            )},
            {"role": "assistant", "content": "Fern is free on your floor. Shall I reserve it?"},
        ],
        "task_results": [{"content": trace}],
    }
    instruction = "List same-floor rooms first and request confirmation before reserving."
    service = LearningService(create("meeting-room-reservations", ref="u0") | {
        "requirements": [instruction],
        "reason": "The user specified room order and confirmation before reservation.",
    })
    responder_requests = []
    room_request = (
        "Find a room for our review on floor 4. Available rooms are Aspen on floor 4 and Cedar on floor 6."
    )
    agenda_request = "Summarize this meeting agenda: staffing and the rollout schedule."
    positive_answer = "Aspen on floor 4 is my first choice, followed by Cedar on floor 6. Shall I reserve Aspen?"
    restraint_answer = "The agenda covers staffing and the rollout schedule."

    def handler(request):
        body = request.body
        fmt = body.get("response_format")
        kind = fmt["json_schema"]["name"] if fmt else "text"
        payload = model_input(body)
        if kind in {"DecisionOutput", "CandidateDraft", "SkillReview", "ValidationTaskOutput"}:
            assert payload["task_results"][0]["content"] == trace
        else:
            assert "task_results" not in payload and "Fern" not in json.dumps(payload)
        if kind == "CandidateDraft":
            return JsonResponse(chat_completion({
                "description": "Use when finding and reserving meeting rooms.",
                "content": f"## Room selection\n- {instruction}",
            }, model=body["model"]))
        if kind == "ValidationTaskOutput":
            return JsonResponse(chat_completion(task(room_request) | {
                "task_checks": ["Use only available rooms listed in the request."],
                "preference_checks": ["List Aspen first and ask for confirmation before reserving."],
            }, model=body["model"]))
        if kind == "SelectionReview" and payload["task_input"][-1]["content"] == agenda_request:
            return JsonResponse(chat_completion(selection([]), model=body["model"]))
        if kind == "text":
            responder_requests.append(payload)
            if payload["messages"][0]["content"] == room_request:
                assert instruction in payload["skills"][0]["content"]
                answer = positive_answer
            else:
                assert payload["messages"][0]["content"] == agenda_request
                assert payload["skills"] == []
                answer = restraint_answer
            assert "tools" not in body
            return JsonResponse(chat_completion(answer, model=body["model"]))
        if kind == "JudgeOutput":
            assert payload["response"] == positive_answer
            return JsonResponse(chat_completion({"criterion_results": [
                {"criterion_id": "T1", "score": 1, "reason": "Only Aspen and Cedar appear."},
                {"criterion_id": "P1", "score": 1, "reason": "Aspen appears first with a confirmation request."},
            ]}, model=body["model"]))
        return service(request)

    with local_openai_server(handler) as (url, _):
        config = config_for(tmp_path, monkeypatch, url)
        result = asyncio.run(dreamskill.learn(config, conversations=[conversation]))
        assert result.status == "completed" and result.published is True
        assert [p["messages"][0]["content"] for p in responder_requests] == [room_request] * 3
        agenda = asyncio.run(dreamskill.use(config, request=agenda_request))

    assert any(item.status == "adopted" for item in result.items)
    assert list(config.libraries_dir.rglob("SKILL.md"))
    assert agenda.response == restraint_answer and agenda.selection.status == "no_applicable"


def test_zero_arg_tool_and_repaired_or_invalid_schema_arguments(tmp_path, monkeypatch):
    zero_arg = {"type": "function", "function": {"name": "get_clock"}}
    strict_room = {
        "name": "book_room",
        "description": "Book a room on a given floor.",
        "parameters": {
            "type": "object",
            "properties": {"floor": {"type": "integer"}},
            "required": ["floor"],
            "additionalProperties": False,
        },
    }
    completions = iter([
        chat_completion(None, finish_reason="tool_calls", tool_calls=[
            tool_call("clock", "{}", name="get_clock"),
            tool_call("repaired", '{"floor": 2,}', name="book_room"),
            tool_call("wrong-type", '{"floor": "four"}', name="book_room"),
            tool_call("overflow", '{"floor": 1e400}', name="book_room"),
        ]),
        chat_completion("Booked floor 2 at 09:00."),
    ])
    executed = []

    async def execute(call):
        executed.append((call.call_id, call.name, call.arguments))
        if call.name == "get_clock":
            return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content="09:00")
        return dreamskill.UseToolOutput(
            call_id=call.call_id, name=call.name, content="room locked", is_error=True,
        )

    with local_openai_server(lambda _: JsonResponse(next(completions))) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url)
        result = asyncio.run(dreamskill.use(
            config, request="Check clock and book.", tools=[zero_arg, strict_room],
            tool_executor=execute, max_tool_calls=4,
        ))

    assert result.status == "completed"
    assert executed == [("clock", "get_clock", {}), ("repaired", "book_room", {"floor": 2})]
    tool_msgs = [m for m in requests[1].body["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == "09:00"
    assert tool_msgs[1]["content"] == "Error: room locked"
    assert tool_msgs[2]["content"].startswith("Error: invalid JSON arguments:")
    assert tool_msgs[3]["content"].startswith("Error: invalid JSON arguments:")


def test_invalid_calls_are_bounded_and_archive_records_tool_choice_and_partial_results(tmp_path, monkeypatch):
    completions = iter([
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("bad-1", "{}", name="unknown_fn")]),
        chat_completion("Stopped after error budget."),
    ])
    with local_openai_server(lambda _: JsonResponse(next(completions))) as (url, requests):
        config = config_for(tmp_path, monkeypatch, url)
        result = asyncio.run(dreamskill.use(
            config, request="Try unknown.", tools=[SEARCH],
            tool_executor=lambda call: asyncio.sleep(0), max_tool_calls=1,
        ))

    assert result.status == "completed"
    assert len(requests) == 2
    assert requests[1].body["tool_choice"] == "none"
    record = read_call(result.run_dir / "calls" / "respond.json")
    assert record.attempts[0].parsed_output["tool_choice"] == "auto"
    assert record.attempts[1].parsed_output["tool_choice"] == "none"

    async def partial_execute(call):
        if call.call_id == "ok-1":
            return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content="confirmed-room")
        await asyncio.Event().wait()

    batch_reply = chat_completion(None, finish_reason="tool_calls", tool_calls=[
        tool_call("ok-1", '{"floor": 2}'),
        tool_call("hang-2", '{"floor": 3}'),
    ])
    with local_openai_server(lambda _: JsonResponse(batch_reply)) as (url2, _):
        config2 = config_for(tmp_path / "second", monkeypatch, url2, timeout_seconds=1)
        failed = asyncio.run(dreamskill.use(
            config2, request="Book two.", tools=[SEARCH], tool_executor=partial_execute,
        ))

    assert failed.status == "execution_failed"
    failed_record = read_call(failed.run_dir / "calls" / "respond.json")
    assert failed_record.attempts[0].parsed_output["tool_results"] == [{
        "call_id": "ok-1", "name": "find_rooms", "content": "confirmed-room", "is_error": False,
    }]


def test_archive_redacts_json_escaped_secrets(tmp_path, monkeypatch):
    secret = r"sk-live/secret\token-99"
    monkeypatch.setenv("DREAMSKILL_ESC_KEY", secret)
    unicode_escaped = r'{"note": "\u0073k-live\/secret\\token-99"}'
    completions = iter([
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("c1", unicode_escaped, name="echo")]),
        chat_completion("Done."),
    ])
    params = {"type": "object", "properties": {"note": {"type": "string"}}}
    spec_obj = dreamskill.UseToolSpec(name="echo", description=f"Echo note ({secret}).", parameters=params)
    params["properties"]["note"]["type"] = "integer"

    async def execute(call):
        return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content="ok")

    with local_openai_server(lambda _: JsonResponse(next(completions))) as (url, _):
        config = dreamskill.AppConfig.model_validate({
            "workspace": tmp_path / "ws",
            "defaults": {
                "base_url": url, "api_key_env": "DREAMSKILL_ESC_KEY", "model": "primary",
                "timeout_seconds": 5, "max_retries": 0,
            },
        })
        result = asyncio.run(dreamskill.use(
            config, request="Run echo.", tools=[spec_obj], tool_executor=execute,
        ))

    input_raw = (result.run_dir / "input.json").read_text(encoding="utf-8")
    record = read_call(result.run_dir / "calls" / "respond.json")
    decoded_args = json.loads(record.attempts[0].tool_calls[0]["arguments"])
    assert secret not in input_raw
    assert decoded_args == {"note": "[REDACTED]"}


def test_repair_after_a_tool_result_never_replays_the_action(tmp_path, monkeypatch):
    replies = iter([
        chat_completion(None, finish_reason="tool_calls", tool_calls=[tool_call("one", '{"floor": 2}')]),
        chat_completion("partial", finish_reason="length"), chat_completion("  "), chat_completion("Found room 2."),
    ])
    executed = []

    async def execute(call):
        executed.append(call.call_id)
        return dreamskill.UseToolOutput(call_id=call.call_id, name=call.name, content="Found room 2.")

    with local_openai_server(lambda _: JsonResponse(next(replies))) as (url, requests):
        result = asyncio.run(dreamskill.use(
            config_for(tmp_path, monkeypatch, url), request="Find a room.", tools=[SEARCH], tool_executor=execute,
        ))
    assert result.status == "completed" and result.response == "Found room 2."
    assert executed == ["one"] and len(result.tool_activity) == 1
    assert result.usage.calls == len(requests) == 4
    assert [req.body["tool_choice"] for req in requests] == ["auto", "auto", "none", "none"]
    assert all(req.body["messages"][-1]["tool_call_id"] == "one" for req in requests[1:])
    assert dreamskill.read_repair_stats(result.run_dir)["use.respond"]["repaired"] == 1
