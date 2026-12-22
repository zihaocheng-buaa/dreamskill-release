"""Level 3 contracts across EvalEnv, the model endpoint, and archived runs."""

import asyncio
import json
import shutil

import pytest

from tests.eval import helpers as wire
from eval import AssistantReply, EvalEnv, EvalOrderError, EvalStateError, EvalTurnError
from eval import ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput, score_run
from eval.dataset import load_selected_dataset
from eval.prompts import JUDGE_PROMPT, USER_REPLY_PROMPT, rubric_check_prompt
from eval.simulator import RubricCheckDecision, RubricItemCheck, validate_rubric_check
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer, SSEResponse, chat_completion, ok_sim_and_judge_handler
from tests.eval.helpers import sse_chat_completion
from tests.eval.test_level_and_tool_backends import agentdojo_repo


USER = "u_l3"
KEY = 'fixture-tool-secret"with\\escapes'


@pytest.fixture
def l3_dataset(tmp_path, agentdojo_repo):
    root = tmp_path / "dataset"
    state = {
        "inbox": {"account_email": "owner@example.com", "initial_emails": []},
        "calendar": {"account_email": "owner@example.com", "current_day": "2026-12-02", "initial_events": []},
        "cloud_drive": {"account_email": "owner@example.com", "initial_files": []},
    }
    spec = AgentDojoEnvSpec(backend="agentdojo", suite="workspace", initial_state=state)
    backend = create_tool_backend(spec, allowed_tool_names=["get_current_day", "create_calendar_event"])
    public = {
        "learning_sessions": [{
            "session_id": "L01", "phase": "learning",
            "initial_prompt": "Check the day and create a calendar event.",
            "tools": [tool.model_dump(mode="json") for tool in backend.tool_specs()],
        }],
        "terminal_sessions": [{
            "session_id": "T01", "phase": "terminal",
            "initial_prompt": "Say hello.",
        }],
    }
    cards = [
        {"session_id": sid, "task_goal": "Complete the request.",
         "raw_user_utterances": [], "on_demand_facts": [], "withdrawn_facts": []}
        for sid in ("L01", "T01")
    ]
    rubrics = [
        {"session_id": sid, "session_kind": kind, "active_facts": [], "rubric_items": [
            {"item_id": "t1", "category": "task", "source_session_ids": [], "requirement": "Complete the request.", "applies_when": None}
        ]}
        for sid, kind in (("L01", "ordinary"), ("T01", "reuse"))
    ]
    for part, data in {
        "public": public,
        "private/user_cards": {"user_cards": cards},
        "private/rubrics": {"rubrics": rubrics},
        "private/tool_envs": {"tool_envs": [{"session_id": "L01", "env_spec": spec.model_dump(mode="json")}]},
    }.items():
        path = root / part / f"{USER}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"user_id": USER, **data}))
    return root


@pytest.mark.parametrize("feedback", [
    "Please send me the output as a CSV file.",
    "Summarize the main arguments from both emails.",
])
def test_l3_feedback_accepts_natural_requests(l3_dataset, feedback):
    bundle, = load_selected_dataset(l3_dataset, level=3)
    decision = RubricCheckDecision(
        item_checks=[RubricItemCheck(item_id="t1", status="fail", reason="Needs revision.")],
        selected_item_id="t1", rubric_feedback=feedback,
    )
    validate_rubric_check(decision, bundle.rubrics["L01"], bundle.user_cards["L01"],
                          level=3, pub_session=bundle.public.learning_sessions[0])
    assert decision.rubric_feedback == feedback


def _model(url):
    return ModelConfig(model="test", base_url=url, max_retries=0)


def test_private_preferences_do_not_change_public_sandbox_behavior(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
    unfenced = json.loads(rubric_path.read_text())
    fenced = json.loads(rubric_path.read_text())
    rub = fenced["rubrics"][0]
    rub["session_kind"] = "teach_or_evolve"
    rub["rubric_items"].append({
        "item_id": "P_private", "category": "personalization",
        "requirement": "Wait for my confirmation before adding the event.", "source_session_ids": ["L01"],
        "applies_when": None, "gated_tool_names": ["create_calendar_event"],
        "teaching_note": "Please show me this event before putting it on the calendar.",
    })

    async def exercise(rubrics, directory):
        rubric_path.write_text(json.dumps(rubrics), encoding="utf-8")
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=tmp_path / directory, level=3,
            simulator=_model("http://127.0.0.1:9/v1"),
        ))
        try:
            await env.reset(USER)
            turn = await env.next_session(phase="learning")
            assert [tool.name for tool in turn.tools] == ["get_current_day", "create_calendar_event"]
            results = [
                await env.call_tool(turn, ToolCall(call_id="date", name="get_current_day", arguments={})),
                await env.call_tool(turn, _event("event", "Review", "13")),
                await env.call_tool(turn, _event("invalid", "Invalid", "99")),
            ]
            assert [result.is_error for result in results] == [False, False, True], results
            assert json.loads(results[1].content)["title"] == "Review"
        finally:
            await env.close()
        manifest = json.loads((tmp_path / directory / "run.json").read_text())
        [interrupted] = manifest["incomplete_sessions"]
        return turn, results, interrupted["tool_trace"], interrupted["final_env_diff"]

    async def compare():
        first = await exercise(unfenced, "unfenced")
        second = await exercise(fenced, "fenced")
        assert first == second
        [created] = first[3]["added"]["calendar"]["events"].values()
        assert created["title"] == "Review"

    asyncio.run(compare())


def _config(dataset, output, url, **options):
    return RunConfig(
        dataset_dir=dataset, output_dir=output, level=3, simulator=_model(url), judge=_model(url), **options,
    )


def _event(call_id, title, hour):
    return ToolCall(call_id=call_id, name="create_calendar_event", arguments={
        "title": title, "start_time": f"2026-12-02 {hour}:00", "end_time": f"2026-12-02 {hour}:30",
    })


def _record(run_dir, session_id):
    return json.loads(next((run_dir / "trajectories").rglob(f"*_{session_id}.json")).read_text())


def _two_turn_simulator(body):
    payload = wire.material(body)
    if (wire.schema_name(body) == "RubricCheckOutput"
            and wire.turn_number(payload) == 1 and "Check the day and create a calendar event." in payload):
        return chat_completion(json.dumps({
            "item_checks": [{"item_id": "t1", "status": "fail", "reason": "More work requested."}],
            "selected_item_id": "t1",
            "rubric_feedback": "Ask to create another event.",
        }))
    return ok_sim_and_judge_handler(body)


@pytest.mark.parametrize("failed_turn", [1, 2])
def test_online_report_preserves_unchecked_tool_effects_without_a_grade(l3_dataset, tmp_path, monkeypatch, failed_turn):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    output = tmp_path / "online-run"

    async def play(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=l3_dataset, output_dir=output, level=3, simulator=_model(url)))
        await env.reset(USER)
        turn = await env.next_session(phase="learning")
        if failed_turn == 2:
            turn = await env.step(turn, AssistantReply(content="I have not created the event."))
        assert isinstance(turn, TurnInput)
        assert not (await env.call_tool(turn, _event("write", "Team meeting", "09"))).is_error
        end = await env.step(turn, AssistantReply.failed(error="Reply interrupted after creating the event."))
        assert end.stop_reason == "system_error"
        return await env.close()

    with LocalOpenAIServer(_two_turn_simulator) as server:
        report = asyncio.run(play(server.base_url))
        assert len(server.requests) == (2 if failed_turn == 2 else 0)
    assert report.judge_calls == 0 and report.learning.system_error == 1
    assert _record(output, "L01")["final_env_diff"]
    score = json.loads(next((output / "report/scores").glob("*_L01.json")).read_text())
    assert score["turn1_score_status"] == ("scored" if failed_turn == 2 else "unscorable")
    assert score["final_score_status"] == "unscorable" and score["grades"] is None
    assert score["penalized_turns"] == report.max_turns + 1


def test_tool_calls_use_the_original_turn_and_persist_two_snapshots(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    output = tmp_path / "run"

    async def play(url):
        env = await EvalEnv.init(_config(l3_dataset, output, url, max_tool_calls_per_turn=3))
        assert env.max_tool_calls_per_turn == 3
        await env.reset(USER)
        turn = await env.next_session(phase="learning")
        assert [tool.name for tool in turn.tools] == ["get_current_day", "create_calendar_event"]
        lookup = ToolCall(call_id="lookup", name="get_current_day", arguments={})
        with pytest.raises(EvalTurnError):
            await env.call_tool(turn.model_copy(), lookup)
        with pytest.raises(EvalTurnError):
            await env.call_tool(turn, {})
        unavailable = ToolCall(call_id="unavailable", name="send_email", arguments={})
        assert (await env.call_tool(turn, unavailable)).is_error
        assert (await env.call_tool(turn, lookup.model_copy(update={
            "call_id": "invalid", "arguments": {"unexpected": []},
        }))).is_error
        assert not (await env.call_tool(turn, _event("first", KEY, "09"))).is_error
        with pytest.raises(EvalTurnError, match=r"max_tool_calls_per_turn \(3\) exceeded"):
            await env.call_tool(turn, lookup)
        second = await env.step(turn, AssistantReply(content="Created the first event."))
        assert isinstance(second, TurnInput)
        assert second.tools == turn.tools
        with pytest.raises(EvalTurnError):
            await env.call_tool(turn, lookup)
        assert (await env.call_tool(second, lookup)).content == "2026-12-02"
        assert not (await env.call_tool(second, _event("second", "Second event", "10"))).is_error
        end = await env.step(second, AssistantReply(content="Created the second event."))
        assert isinstance(end, SessionEnd)
        assert [(r.turn_index, r.call_index) for r in end.tool_trace] == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
        assert end.tool_trace[2].arguments == _event("first", KEY, "09").arguments
        assert "final_env_diff" not in end.model_dump()
        with pytest.raises(EvalOrderError):
            await env.call_tool(second, lookup)
        terminal = await env.next_session(phase="terminal")
        assert terminal.tools == ()
        missing = await env.call_tool(terminal, lookup)
        assert missing.is_error
        assert missing.content == "Error: tool 'get_current_day' is not available"
        await env.step(terminal, AssistantReply(content="Hello."))
        await env.close()
        with pytest.raises(EvalStateError):
            await env.call_tool(terminal, lookup)

    with LocalOpenAIServer(_two_turn_simulator) as server:
        asyncio.run(play(server.base_url))

    record = _record(output, "L01")
    first_events = record["turn1_env_diff"]["added"]["calendar"]["events"]
    final_events = record["final_env_diff"]["added"]["calendar"]["events"]
    assert [event["title"] for event in first_events.values()] == ["[REDACTED]"]
    assert [event["title"] for event in final_events.values()] == ["[REDACTED]", "Second event"]
    assert record["tool_trace"][2]["arguments"]["title"] == "[REDACTED]"
    assert json.loads(record["tool_trace"][2]["output"])["title"] == "[REDACTED]"
    terminal_record = _record(output, "T01")
    assert terminal_record["turn1_env_diff"] == terminal_record["final_env_diff"] == {}


async def seal_l3_run(dataset, output, url):
    env = await EvalEnv.init(_config(dataset, output, url))
    await env.reset(USER)
    first = await env.next_session(phase="learning")
    await env.call_tool(first, ToolCall(call_id="read", name="get_current_day", arguments={}))
    second = await env.step(first, AssistantReply(content="Today is December 2."))
    await env.call_tool(second, _event("write", "Standup", "09"))
    await env.step(second, AssistantReply(content="Created Standup."))
    terminal = await env.next_session(phase="terminal")
    await env.step(terminal, AssistantReply(content="Hello."))
    return await env.close()


def test_rubric_check_and_offline_judge_receive_scoped_tool_evidence(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    output = tmp_path / "run"
    with LocalOpenAIServer(_two_turn_simulator) as simulator:
        asyncio.run(seal_l3_run(l3_dataset, output, simulator.base_url))

    checks = []
    replies = []
    for body in simulator.requests:
        name = wire.schema_name(body)
        payload = wire.material(body)
        if name == "RubricCheckOutput" and "Check the day and create a calendar event." in payload:
            prompt = body["messages"][0]["content"]
            assert prompt == rubric_check_prompt(3, phase="learning", has_withdrawn=False, has_conditional_items=False)
            assert prompt != rubric_check_prompt(1, phase="learning", has_withdrawn=False)
            assert all(key in payload for key in ("## Tool History", "## Business Records", "## Approval History"))
            assert "## Facts Available on Request" not in payload
            checks.append(payload)
        elif name is None:
            assert body["messages"][0]["content"] == USER_REPLY_PROMPT
            replies.append(payload)
    assert len(replies) == 1
    for reply in replies:
        assert "## Reply Goal" in reply
        assert all(section not in reply for section in ("## Tool History", "## Business Records", "## Rubric", "## Approval History"))

    record = _record(output, "L01")
    expected = [
        (record["tool_trace"][:1], {}),
        (record["tool_trace"], record["final_env_diff"]),
    ]
    assert [turn["judge_payload"] for turn in record["simulator_turns"]] == checks
    assert [turn.get("reply_payload") for turn in record["simulator_turns"]] == [*replies, None]
    closing = record["simulator_turns"][-1]
    assert closing["reply_skipped"] and closing["reply_generation"] == {"reply": "Thanks, that works for me."}
    assert len(checks) == 2 and "Standup" not in checks[0]
    for payload, (trace, _) in zip(checks, expected, strict=True):
        assert payload.count(" · Action ") == len(trace)
        for call in trace:
            assert f" · {call['name']}\n" in payload
            assert f"- Request: {json.dumps(call['arguments'])}" in payload
            assert call["output"] in payload
    assert "Standup" in checks[1].split("## Business Records")[1]

    shutil.rmtree(l3_dataset / "private/tool_envs")
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge:
        report = asyncio.run(score_run(output, tmp_path / "rescore", _model(judge.base_url)))
    assert report.score_status == "completed"
    assert report.learning.unscorable == report.terminal.unscorable == 0
    scored = {}
    for body in judge.requests:
        prompt = body["messages"][0]["content"]
        assert prompt != JUDGE_PROMPT
        assert all(key in prompt for key in ("tool_trace", "env_diff", "is_error", "confirmation"))
        payload = json.loads(body["messages"][1]["content"])
        if payload["session_id"] == "L01":
            scored[payload["evaluation_scope"]] = (payload["tool_trace"], payload["env_diff"])
        else:
            assert payload["tool_trace"] == [] and payload["env_diff"] == {}
    assert scored == dict(zip(("turn1_scoring", "full_session_scoring"), expected, strict=True))


def test_close_includes_writes_made_before_the_pending_reply(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    output = tmp_path / "interrupted"

    async def play(url):
        env = await EvalEnv.init(_config(l3_dataset, output, url))
        await env.reset(USER)
        first = await env.next_session(phase="learning")
        second = await env.step(first, AssistantReply(content="Checking the details."))
        assert not (await env.call_tool(second, _event("write", "Standup", "09"))).is_error
        assert (await env.close()).run_status == "partial"

    with LocalOpenAIServer(_two_turn_simulator) as server:
        asyncio.run(play(server.base_url))
    record, = json.loads((output / "run.json").read_text())["incomplete_sessions"]
    assert record["turn1_env_diff"] == {}
    assert record["final_env_diff"]["added"]["calendar"]["events"]["1"]["title"] == "Standup"
    assert [r["turn_index"] for r in record["tool_trace"]] == [2]


def _tool_completion(calls, *, stream):
    if not stream:
        response = chat_completion(None, finish_reason="tool_calls")
        response["choices"][0]["message"]["tool_calls"] = calls
        return response
    start, _, stop, usage = sse_chat_completion("", finish_reason="tool_calls").chunks
    first_parts = []
    last_parts = []
    for index, call in enumerate(calls):
        arguments = call["function"]["arguments"]
        split = len(arguments) // 2
        first_parts.append({
            **call, "index": index, "function": {**call["function"], "arguments": arguments[:split]},
        })
        last_parts.append({"index": index, "function": {"arguments": arguments[split:]}})
    chunks = [start]
    for parts in (first_parts, last_parts):
        chunks.append({
            **start, "choices": [{"index": 0, "delta": {"tool_calls": parts}, "finish_reason": None}],
        })
    return SSEResponse(chunks=(*chunks, stop, usage))


def _lookup_request(call_id, arguments):
    return {"id": call_id, "type": "function", "function": {"name": "get_current_day", "arguments": arguments}}


@pytest.mark.parametrize("stream", [False, True])
def test_noskill_tool_rounds_preserve_usage_and_frozen_tool_history(l3_dataset, tmp_path, monkeypatch, stream):
    from examples.noskill import run_noskill

    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    output = tmp_path / "noskill"
    requests = []

    def handler(body):
        if body["model"] != "agent":
            return ok_sim_and_judge_handler(body)
        requests.append(body)
        if len(requests) == 1:
            return _tool_completion(
                [_lookup_request("bad", '{"number": 1e999}'), _lookup_request("day", "{}")], stream=stream,
            )
        if len(requests) == 2:
            return 500, {"error": {"message": "temporary test failure"}}
        if len(requests) == 3:
            return _tool_completion([_lookup_request("unexpected", '{"unexpected": true,}')], stream=stream)
        return sse_chat_completion("Done.") if stream else chat_completion("Done.")

    with LocalOpenAIServer(handler) as server:
        config = _config(l3_dataset, output, server.base_url, max_tool_calls_per_turn=2)
        agent = ModelConfig(model="agent", base_url=server.base_url, max_retries=1, stream=stream)
        report = asyncio.run(run_noskill(config, agent, include_prior_sessions=True))

    assert report.run_status == report.score_status == "completed"
    assert [request.get("tool_choice") for request in requests] == ["auto", "auto", "auto", "none", None]
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == ["get_current_day", "create_calendar_event"]
    assert requests[1]["messages"] == requests[2]["messages"]
    malformed, result = requests[2]["messages"][-2:]
    assert malformed["tool_call_id"] == "bad" and malformed["content"].startswith("Error: invalid JSON arguments:")
    assert result == {"role": "tool", "tool_call_id": "day", "content": "2026-12-02"}
    assert requests[3]["messages"][-1]["content"].startswith("Error: ValidationError:")
    terminal_system = requests[-1]["messages"][0]["content"]
    assert "[Prior Session L01]" in terminal_system and "get_current_day" in terminal_system
    assert "2026-12-02" in terminal_system and "unexpected" in terminal_system
    record = _record(output, "L01")
    assert [call["call_id"] for call in record["tool_trace"]] == ["day", "unexpected"]
    assert record["system_usage"] == {
        "input_tokens": 36, "output_tokens": 18, "total_tokens": 54, "calls": 4, "missing_usage_calls": 1,
    }
