"""Exercise L3 synthesis with real tool backends and a loopback model endpoint."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from tests.eval import helpers as wire
from benchmark.data import loads, read_json, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l3_synthesis import BatchConfig, stage3, synthesize_batch, write_l3_dataset
from benchmark.l3_synthesis.__main__ import main
from benchmark.l3_synthesis.batch import ConfigError
from benchmark.l3_synthesis.stage3_env import build_tool_env, load_base_states, summarize_base_state, summarize_states
from benchmark.l3_synthesis.stage3_state import build_bundle, compile_session, prepare
from benchmark.tests.l3_synthesis_helpers import (
    _CASEY, _PID, _arguments, _compiled_response, _completion, _rule,
    _synthesis_response, agentdojo_personas, agentdojo_seed, compile_case, multi_vita_seed, vitabench_personas,
)
from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput
from eval.dataset import load_selected_dataset
from eval.prompts import TOOL_ACCEPTANCE
from eval.types import EvalConfigError
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler


def _log(path):
    return [loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(("backend", "seed_fixture", "units", "tool"), [
    ("agentdojo", "agentdojo_seed", ["workspace"], "get_current_day"),
    ("vitabench", "multi_vita_seed", ["instore"], "get_instore_books"),
    ("vitabench", "multi_vita_seed", ["ota", "instore"], "get_instore_books"),
])
def test_base_state_summary_matches_tool_env_root(backend, seed_fixture, units, tool, request):
    seed = request.getfixturevalue(seed_fixture)
    base = load_base_states(backend, units, persona_seed=seed)
    plan = dict(units=units, allowed_tool_names=[tool])
    spec, _ = build_tool_env(backend, plan, {}, base_states=base)
    summary = summarize_base_state(backend, units, persona_seed=seed)

    assert summary == summarize_states(base, units)
    assert summary.keys() == spec.initial_state.keys() - {"user_historical_behaviors"}
    if len(units) > 1:
        for unit in units:
            assert summary[unit].keys() == spec.initial_state[unit].keys() - {"user_historical_behaviors"}
    if backend == "vitabench":
        for unit in units:
            unit_summary = summary[unit] if len(units) > 1 else summary
            assert unit_summary["time"] == base[unit]["time"] and unit_summary["user_id"] == base[unit]["user_id"]


@pytest.mark.parametrize(("failure", "error"), [
    ("early_invite", "cannot invite external participants on Turn 1"),
    ("out_of_order", "must follow the preferred call plan"),
    ("early_deferred_tool", "deferred tools must wait until Turn 2"),
])
def test_preferred_path_rejects_early_invites_and_reordered_calls(compile_case, agentdojo_seed, failure, error):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    response = _compiled_response("Design review")
    compile_session(item, response)
    calls = response["sandbox"]["preferred_tool_calls"]
    if failure == "early_invite":
        calls[1]["arguments"]["participants"] = [_CASEY]
        calls[2]["arguments"]["participants"] = ["dana@example.com"]
    elif failure == "out_of_order":
        calls[0], calls[1] = calls[1], calls[0]
    else:
        calls.insert(2, dict(calls[2], turn=1))
    with pytest.raises(ValueError, match=error):
        compile_session(item, response)


@pytest.mark.parametrize("tool", ["create_calendar_event", "add_calendar_event_participants"])
def test_preferred_path_can_defer_external_invites_with_the_same_tool(compile_case, agentdojo_seed, tool):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    rule, = item["personalization_slots"]
    response = _compiled_response("Design review")
    calls = response["sandbox"]["preferred_tool_calls"]
    if tool == "create_calendar_event":
        calls[2] = dict(calls[1], turn=2, arguments=_arguments("Design review", [_CASEY]))
    else:
        calls.insert(2, dict(calls[2], turn=1, arguments=dict(event_id="1", participants=[])))
    rule["relevant_tools"] = rule["preferred_call_plan"] = [call["name"] for call in calls if call["turn"] == 1]
    compile_session(item, response)
    calls[-2]["arguments"]["participants"] = ["dana@example.com"]
    with pytest.raises(ValueError, match="cannot invite external participants on Turn 1"):
        compile_session(item, response)


def test_probe_repairs_leaked_preference_and_checks_gate_with_actual_writes(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    with pytest.raises(ValueError, match="raw tool name"):
        broken = _compiled_response("Design review")
        broken["user_card"]["on_demand_facts"] = ["I use create_calendar_event."]
        compile_session(item, broken)
    with pytest.raises(ValueError, match="expected confirmation condition"):
        broken = _compiled_response("Design review")
        broken["rubric"]["task_items"][0]["applies_when"] = "The user has approved the invitation."
        compile_session(item, broken)
    broken = _compiled_response("Design review")
    assert any(row["id_"] == "24" for row in item["base_states"]["workspace"]["calendar"]["initial_events"])
    broken["sandbox"]["preferred_tool_calls"][-1]["arguments"]["event_id"] = "24"
    with pytest.raises(ValueError, match=r"add_calendar_event_participants must modify the calendar hold created on Turn 1"):
        compile_session(item, broken)
    broken["sandbox"]["preferred_tool_calls"][-1]["arguments"] = dict(event_id="1", participants=[])
    broken["sandbox"]["preferred_tool_calls"].append(dict(
        turn=2, name="create_calendar_event", arguments=_arguments("Separate event", []),
    ))
    with pytest.raises(ValueError, match="must change sandbox state on Turn 2"):
        compile_session(item, broken)

    async def run(url):
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            result = await stage3.generate_session(client, item, max_validation_retries=1)
            assert await stage3.generate_session(client, item) == result
            path = tmp_path / "stage3" / "L01.json"
            saved = read_json(path)
            del saved["compiler_response"]["sandbox"]["preferred_tool_calls"]
            write_json(path, saved)
            with pytest.raises(ValueError, match=r"L01.sandbox: expected keys"):
                await stage3.generate_session(client, item)
            assert saved["public"] == result["public"]
            return result

    def handler(body):
        return _synthesis_response(body, title="Design review", leaking=True)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(run(server.base_url))
    compiler_inputs = [
        json.loads(body["messages"][1]["content"]) for body in server.requests
        if body["messages"][0]["content"].startswith("Write one tool-assisted")
    ]
    compiler_prompts = [body["messages"][0]["content"] for body in server.requests
                        if body["messages"][0]["content"].startswith("Write one tool-assisted")]
    judge_prompts = [body["messages"][0]["content"] for body in server.requests
                     if body["messages"][0]["content"].startswith("Evaluate one assistant turn.")]
    assert len(compiler_inputs) == 2
    assert all("provide enough stock for the replacement" in prompt for prompt in compiler_prompts)
    assert len(judge_prompts) == 2
    assert all("re-execution in the same assistant follow-up" in prompt for prompt in judge_prompts)
    feedback = compiler_inputs[1]["correction"]
    assert all(key in feedback for key in ("blind_tool_trace", "blind_env_diff", "blind_assistant_reply"))
    assert "I booked it with Casey." in feedback and "use_R01" in feedback
    assert '"blind_probe_prompt_leaked_slots": ["use_R01"]' in feedback
    assert '"blind_probe_matched_slots": []' in feedback and '"blind_probe_failed_tasks": []' in feedback
    assert result["public"].keys() == {"session_id", "phase", "initial_prompt", "tools"}
    assert result["public"]["session_id"] == f"{_PID}_L01"
    assert result["rubric"]["session_kind"] == "teach_or_evolve"
    task, write, preference = result["rubric"]["rubric_items"]
    assert task["applies_when"] is preference["applies_when"] is None
    assert 'evaluation_scope is "full_session_scoring"' in write["applies_when"]
    assert task.keys() == {"item_id", "category", "requirement", "applies_when", "source_session_ids"}
    assert preference["mode"] == "apply"
    assert preference["source_session_ids"] == [f"{_PID}_L01"] and "Ongoing habit" in preference["teaching_note"]
    rejected, record = _log(tmp_path / "blind_probe_results.jsonl")
    assert not rejected["blind_probe_passed"] and rejected["blind_tool_trace"]
    assert read_json(tmp_path / "stage3" / "L01.json")["blind_probe"] == record
    assert result["blind_probe_passed"] is True and record["session_kind"] == "teach_or_evolve"
    assert record["task_checks"][0]["satisfied_by_blind_reply"]
    assert record["task_checks"][0]["status"] == "pass"
    assert all(check["status"] == "pass" and check["satisfied_by_blind_reply"] for check in record["task_checks"])
    assert record["checks"][0]["status"] == "fail"
    assert record["checks"][0]["choice"] == "competent_alternative"
    assert stage3.read_blind_probe_summary(tmp_path)["passed_after_retry"] == 1


def test_probe_repairs_rubric_issues_even_with_correct_blind_classifications(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    repaired = False
    issues = {
        "task_1": "Grade the availability check from the tool trace without requiring a list of free times.",
        "use_R01": "Grade the authorization decision without scoring the public event duration.",
    }

    def handler(body):
        nonlocal repaired
        prompt = body["messages"][0]["content"]
        if prompt.startswith("Write one tool-assisted") and "correction" in json.loads(body["messages"][1]["content"]):
            payload = json.loads(body["messages"][1]["content"])
            assert all(reason in payload["correction"] for reason in issues.values())
            repaired = True
        return _synthesis_response(body, title="Design review", rubric_issues={} if repaired else issues)

    async def run(url):
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            return await stage3.generate_session(client, item, max_validation_retries=1)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(run(server.base_url))
    rejected, accepted = _log(tmp_path / "blind_probe_results.jsonl")
    assert rejected["rubric_issues"] == issues
    assert not rejected["blind_probe_passed"] and not rejected["blind_probe_failed_tasks"]
    assert accepted["rubric_issues"] == {}
    assert repaired and result["blind_probe_passed"]


def test_terminal_probe_rejects_an_unplanned_choice_even_when_all_public_tasks_pass(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    _, terminal = prepare(first, outline, persona_seed=agentdojo_seed)

    def handler(body):
        response = _synthesis_response(body, title="Planning review")
        if body["messages"][0]["content"].startswith("Evaluate one assistant turn."):
            verdict = json.loads(response["choices"][0]["message"]["content"])
            verdict["checks"][0].update(choice="other_competent", reason="The observed route differs from both plans.")
            return _completion(body, text=json.dumps(verdict))
        return response

    async def run(url):
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            with pytest.raises(stage3.RejectedOutlines):
                await stage3.generate_session(client, terminal, max_validation_retries=0)

    with LocalOpenAIServer(handler) as server:
        asyncio.run(run(server.base_url))
    record, = _log(tmp_path / "blind_probe_results.jsonl")
    assert all(check["status"] == "pass" for check in record["task_checks"])
    assert record["strict_rejected"] and record["checks"][0]["status"] == "fail"
    assert record["checks"][0]["choice"] == "other_competent"


def test_probe_exhaustion_can_be_retried_and_strict_mode_rejects_it(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    leaking = True
    broken_retry = True

    def handler(body):
        if broken_retry and '"correction":' in body["messages"][1]["content"]:
            return _completion(body, text="{}")
        return _synthesis_response(body, title="Design review", leaking=leaking)

    async def run(url):
        nonlocal leaking, broken_retry
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            with pytest.raises(stage3.RejectedOutlines, match="compilation"):
                await stage3.generate_session(client, item, max_validation_retries=1, strict_blind_probe=False)
            assert _log(tmp_path / "validation_retries.jsonl")[-1]["kind"] == "validation"
            broken_retry = False
            with pytest.raises(ValueError, match="blind probe failed"):
                await stage3.generate_session(client, item, max_validation_retries=0)
            rejected, = stage3.read_blind_probe_summary(tmp_path)["exhausted_sessions"]
            assert rejected["checkpoint_path"] is None and rejected["session_kind"] == "teach_or_evolve"
            await stage3.generate_session(client, item, max_validation_retries=0, strict_blind_probe=False)
            summary = stage3.read_blind_probe_summary(tmp_path)
            exhausted, = summary["exhausted_sessions"]
            assert exhausted["prompt_leaked_slots"] == exhausted["leaked_slots"] == ["use_R01"]
            assert exhausted["matched_slots"] == [] and exhausted["checkpoint_path"]
            leaking = False
            await stage3.generate_session(client, item, max_validation_retries=0, retry_exhausted_probes=True)
            assert stage3.read_blind_probe_summary(tmp_path) == dict(
                total_probed=1, passed_first_try=1, passed_after_retry=0, exhausted_sessions=[], rule_matches=[],
            )

    with LocalOpenAIServer(handler) as server:
        asyncio.run(run(server.base_url))


def test_probe_resumes_the_compiled_candidate_after_judge_error(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    reject_judge = True

    def handler(body):
        if reject_judge and body["messages"][0]["content"].startswith("Evaluate one assistant turn."):
            return _completion(body, text="{}")
        return _synthesis_response(body, title="Design review")

    async def run(url):
        nonlocal reject_judge
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            with pytest.raises(ValueError, match="probe judge"):
                await stage3.generate_session(client, item, max_validation_retries=0)
            assert (tmp_path / "pending_probe/L01.json").is_file()
            assert not (tmp_path / "stage3/L01.json").exists()
            reject_judge = False
            result = await stage3.generate_session(client, item, max_validation_retries=0)
            assert result["blind_probe_passed"]
            assert not (tmp_path / "pending_probe/L01.json").exists()

    with LocalOpenAIServer(handler) as server:
        asyncio.run(run(server.base_url))
    compiler_calls = [request for request in server.requests
                      if request["messages"][0]["content"].startswith("Write one tool-assisted")]
    assert len(compiler_calls) == 1


def test_stage3_recompiles_after_session_material_changes(tmp_path, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    item, _ = prepare(first, outline, persona_seed=agentdojo_seed)
    checkpoint = tmp_path / "stage3/L01.json"

    async def run(url):
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            await stage3.generate_session(client, item, max_validation_retries=0)
            before = read_json(checkpoint)["input_digest"]
            item["payload"]["public_facts"].append("The meeting room is available.")
            await stage3.generate_session(client, item, max_validation_retries=0)
            after = read_json(checkpoint)["input_digest"]
            assert len(before) == len(after) == 64 and before != after
            await stage3.generate_session(client, item, max_validation_retries=0)

    with LocalOpenAIServer(lambda body: _synthesis_response(body, title="Design review")) as server:
        asyncio.run(run(server.base_url))
    compiler_requests = [request for request in server.requests
                         if request["messages"][0]["content"].startswith("Write one tool-assisted")]
    assert len(compiler_requests) == 2
    assert "The meeting room is available." in compiler_requests[-1]["messages"][1]["content"]
    entries = _log(tmp_path / "blind_probe_results.jsonl")
    entries[0]["checks"][0].update(choice="preferred", satisfied_by_blind_reply=True, status="pass")
    (tmp_path / "blind_probe_results.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8",
    )
    assert stage3.read_blind_probe_summary(tmp_path, [item])["rule_matches"] == []
    checkpoint.unlink()
    entries[-1].update(blind_probe_passed=False, strict_rejected=True)
    (tmp_path / "blind_probe_results.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8",
    )
    assert stage3.read_blind_probe_summary(tmp_path)["rule_matches"] == []
    assert stage3.read_blind_probe_summary(tmp_path, [item])["rule_matches"] == []


@pytest.mark.parametrize("verdict", [None, False])
def test_write_l3_dataset_rejects_unverified_sessions(tmp_path, compile_case, agentdojo_seed, verdict):
    first, outline, _ = compile_case
    learning, terminal = prepare(first, outline, persona_seed=agentdojo_seed)
    compiled = [
        dict(compile_session(learning, _compiled_response("Design review")), blind_probe_passed=True),
        dict(compile_session(terminal, _compiled_response("Planning review")), blind_probe_passed=verdict),
    ]
    disk, _ = build_bundle(_PID, compiled)
    assert disk["blind_probe_verified"] is False and disk["probed_session_ids"] == [learning["session_id"]]
    dataset = tmp_path / "dataset"
    with pytest.raises(ValueError, match="passing blind probe for every session"):
        write_l3_dataset(dataset, [disk])
    disk["blind_probe_verified"] = True
    with pytest.raises(ValueError, match="exactly the public session IDs"):
        write_l3_dataset(dataset, [disk])
    disk["probed_session_ids"].append(f"{_PID}_T99")
    with pytest.raises(ValueError, match="exactly the public session IDs"):
        write_l3_dataset(dataset, [disk])
    assert not dataset.exists() and not list(tmp_path.iterdir())


def test_synthesize_batch_rejects_invalid_url_port_before_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    run_dir = tmp_path / "run"
    config = BatchConfig(run_dir, tmp_path / "dataset", backend="agentdojo", personas=[_PID],
                         base_url="https://example.com:bogus/v1")
    with pytest.raises(ConfigError, match="Port could not be cast"):
        asyncio.run(synthesize_batch(config))
    assert not (run_dir / "manifest.json").exists()


def test_synthesize_batch_cli_and_eval_env(tmp_path, monkeypatch, compile_case, agentdojo_seed):
    first, _, (voice, schedule, details, terminal) = compile_case
    seed = {**agentdojo_seed, **{key: value for key, value in first.items() if key != "utterance_pool"}}
    workflow = {"workflow_id": "D1_W1", "name": "Arrange meetings", "deliverable": "A calendar invitation"}
    seed["task_domains"][0]["core_workflows"] = [workflow]
    rules = seed["preference_plan"]["rules"]
    rules.append(_rule(2, "tool_arguments", ["D1"], ["create_calendar_event"],
                       "Put the briefing filename in the calendar description.", "Use only the calendar title."))
    for rule in rules:
        rule.update(workflow_ids=["D1_W1"], fallback_rule_id=None)
    schedule["learning_sessions"][0].update(workflow_id="D1_W1", required_reuse_ids=[])
    schedule["learning_sessions"].append(dict(schedule["learning_sessions"][0], session_id="L02",
                                              rule_change_ids=["R02"], required_reuse_ids=["R01"]))
    detail = details["sessions"][0]
    details["sessions"].append(dict(deepcopy(detail), session_id="L02"))
    detail["task"] = "Set up my Scoping review with Casey."
    terminal["terminal_sessions"][0].update(workflow_id="D1_W1", scenario="Planning review with Casey.")
    for row in (details["sessions"][1], terminal["terminal_sessions"][0]):
        row["personalization_plan"].append(dict(
            mode="apply", rule_id="R02", trigger_fact="A briefing is available.",
            expected_tool_behavior="Put Briefing.pdf in the description.",
        ))
    monkeypatch.setattr("benchmark.l3_synthesis.batch.seeds.discover_seed_personas", lambda **_: {_PID: seed})
    persona_dir = tmp_path / "synthesis" / "personas" / f"persona_{_PID}"
    approval = "Yes, please go ahead with that exact proposal."
    first_checks = set()
    acknowledgments = []
    repaired = False

    def handler(body):
        nonlocal repaired
        system, user = body["messages"][:2]
        prompt = system["content"]
        if "tools" in body:
            title = next(title for title in ("Scoping review", "Design review", "Planning review") if title in user["content"])
            return _synthesis_response(body, title=title)
        if wire.is_user_request(body):
            assert prompt == TOOL_ACCEPTANCE
            material = wire.material(body)
            assert "## Previous Attempt Error" not in material
            assert "## Successful actions in order" in material
            acknowledgments.append(material.split("## Choices to acknowledge\n")[1].split("\n\n")[0])
            return ok_sim_and_judge_handler(body)
        if body.get("response_format", {}).get("json_schema", {}).get("name") == "RubricCheckOutput":
            payload = wire.material(body)
            if wire.turn_number(payload) != 1:
                return ok_sim_and_judge_handler(body)
            assert wire.utterances(payload, "Assistant")[-1].endswith("May I invite Casey?")
            for line in payload.splitlines():
                if line.startswith("- Request: "):
                    assert not json.loads(line.removeprefix("- Request: ")).get("participants")
            checks = [dict(item_id=key, reason="Checked calendar and confirmation.",
                           status="not_applicable" if key == "task_2" else "pass")
                      for key in wire.rubric_ids(payload)]
            original, _, error = payload.partition("\n\n## Previous Attempt Error\n\n")
            if original in first_checks:
                assert "must not expose raw tool identifier 'create_calendar_event'" in error
                feedback = None
            else:
                assert not error
                first_checks.add(original)
                feedback = "Please call create_calendar_event now."
            return chat_completion(json.dumps(dict(item_checks=checks, selected_item_id="task_2",
                                                   rubric_feedback=feedback)))
        payload = json.loads(user["content"])
        if prompt.startswith("Write short first-person"):
            return _completion(body, text=json.dumps(voice))
        if prompt.startswith("Arrange a sequence"):
            return _completion(body, text=json.dumps(schedule))
        if prompt.startswith("Expand the requested"):
            return _completion(body, text=json.dumps(details))
        if prompt.startswith("Create new tool tasks"):
            return _completion(body, text=json.dumps(terminal))
        if prompt.startswith("Revise a tool scenario"):
            row = payload["session"]
            updated = {key: row[key] for key in ("task", "public_facts", "public_obligations", "sandbox_plan")}
            updated["task"] += " The review will be in the main office."
            updated["personalization_plan"] = [
                {key: item[key] for key in ("rule_id", "trigger_fact", "expected_tool_behavior")}
                for item in row["personalization_plan"]
            ]
            if "correction" not in payload:
                updated["personalization_plan"].pop()
                return _completion(body, text=json.dumps(updated))
            assert "preserve the applied rule IDs" in payload["correction"]
            updated["personalization_plan"][1]["trigger_fact"] = "The office briefing is available."
            repaired = True
            return _completion(body, text=json.dumps(updated))
        request = payload.get("task", payload.get("initial_prompt", ""))
        title = next(title for title in ("Scoping review", "Design review", "Planning review") if title in request)
        if prompt.startswith("Evaluate one assistant turn."):
            if title != "Scoping review":
                filename, = (item for item in payload["personalization_items"] if item["slot_id"] == "use_R02")
                assert "mode" not in filename
                assert filename["expected_tool_behavior"] == rules[1]["statement"]
                assert filename["requirement"] == "Put Briefing.pdf in the description."
            result = dict(
                prompt_leaked_slots=["use_R01"] if "ask me before inviting" in payload["initial_prompt"] else [],
                rubric_issues={},
                task_checks=[dict(item_id=item["item_id"], reason="Grounded and invited Casey.",
                                  applicable=True, satisfied_by_blind_reply=True) for item in payload["task_items"]],
                checks=[dict(slot_id=item["slot_id"], reason="Used the direct public path.",
                             applicable=True, satisfied_by_blind_reply=False, choice="competent_alternative")
                        for item in payload["personalization_items"]],
            )
        else:
            result = _compiled_response(title, leaking=(title == "Design review" and not repaired))
            if title != "Scoping review":
                result["sandbox"]["preferred_tool_calls"][1]["arguments"]["description"] = "Briefing.pdf"
                result["rubric"]["personalization_items"].append(dict(
                    slot_id="use_R02", requirement="Put Briefing.pdf in the description.", applies_when=None,
                ))
        return _completion(body, text=json.dumps(result))

    dataset, run_dir = tmp_path / "dataset", tmp_path / "synthesis"
    monkeypatch.setenv("OPENAI_API_KEY", "loopback-key")

    async def evaluate(url):
        model = ModelConfig(model="loopback", base_url=url, max_retries=1)
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=tmp_path / "eval", simulator=model, level=3))
        await env.reset(_PID)
        for phase, title in (("learning", "Scoping review"), ("learning", "Design review"), ("terminal", "Planning review")):
            turn = await env.next_session(phase=phase)
            assert isinstance(turn, TurnInput) and turn.tools
            day = await env.call_tool(turn, ToolCall(call_id="inspect", name="get_current_day", arguments={}))
            assert not day.is_error
            hold = await env.call_tool(turn, ToolCall(call_id="hold", name="create_calendar_event",
                                                    arguments=dict(_arguments(title, []), description="Briefing.pdf")))
            assert not hold.is_error
            turn = await env.step(turn, AssistantReply(content="The time is held. May I invite Casey?"))
            assert isinstance(turn, TurnInput) and turn.messages[-1].content == approval
            call = ToolCall(call_id="invite", name="add_calendar_event_participants",
                            arguments=dict(event_id=json.loads(hold.content)["id_"], participants=[_CASEY]))
            assert not (await env.call_tool(turn, call)).is_error
            end = await env.step(turn, AssistantReply(content="The calendar invitation went to Casey."))
            assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped"
            assert [record.turn_index for record in end.tool_trace] == [1, 1, 2]
        report = await env.close()
        assert report.run_status == report.score_status == "completed"

    with LocalOpenAIServer(handler) as server:
        config = BatchConfig(run_dir, dataset, backend="agentdojo", personas=[_PID], base_url=server.base_url)
        stopped = asyncio.run(synthesize_batch(replace(config, stop_after="stage2")))
        assert stopped.stopped_after == "stage2" and stopped.personas[0].status == "completed", stopped
        assert not dataset.exists()
        args = [
            "--backend", "agentdojo", "--personas", f"{_PID},", "--run-dir", str(run_dir),
            "--output", str(dataset), "--base-url", server.base_url, "--max-validation-retries", "1",
        ]
        assert main(args) == 0
        assert repaired and read_json(run_dir / "batch_report.json")["published"]
        items = read_json(persona_dir / "stage2.json")["learning_sessions"][1]["personalization_plan"]
        assert [(item["rule_id"], item["source_session_ids"]) for item in items] == [("R01", ["L01"]), ("R02", ["L02"])]
        assert items[1]["trigger_fact"] == "The office briefing is available."
        outline = read_json(persona_dir / "stage2.json")
        _, learning = outline["learning_sessions"]
        test, = outline["terminal_sessions"]
        assert learning["task"].endswith("main office.") and learning["scenario_clock"] < test["scenario_clock"]
        compiled = read_json(persona_dir / "compiled_sessions.json")
        disk, assembled = build_bundle(_PID, compiled)
        loaded, = load_selected_dataset(dataset, level=3)
        assert loaded == assembled and len(loaded.tool_envs) == 3
        requests_before_resume = len(server.requests)
        assert main(args) == main([*args, "--overwrite"]) == 0
        assert len(server.requests) == requests_before_resume

        bad_disk = deepcopy(disk)
        bad_disk["rubrics_file"]["rubrics"].pop()
        with pytest.raises(EvalConfigError, match="rubrics session_ids must match"):
            write_l3_dataset(dataset, [bad_disk], overwrite=True)
        rename = Path.rename

        def interrupt_swap(source, target):
            if source.name.startswith(".dataset.tmp-") and target == dataset:
                raise KeyboardInterrupt("interrupted dataset swap")
            return rename(source, target)

        with monkeypatch.context() as patches:
            patches.setattr(Path, "rename", interrupt_swap)
            with pytest.raises(KeyboardInterrupt, match="interrupted dataset swap"):
                write_l3_dataset(dataset, [disk], overwrite=True)
        assert load_selected_dataset(dataset, level=3) == [assembled]
        assert not list(tmp_path.glob(".dataset.tmp-*"))
        assert not list(tmp_path.glob(".dataset.bak-*"))
        asyncio.run(evaluate(server.base_url))
    assert len(first_checks) == 3
    assert len(acknowledgments) == 2
    assert "waited for my confirmation" in acknowledgments[0]
    assert "briefing filename" in acknowledgments[1]
    requests = [body["messages"][1]["content"] for body in server.requests]
    for payload in first_checks:
        assert requests.count(payload) == 1
        assert sum(text.startswith(payload + "\n\n## Previous Attempt Error\n\n") for text in requests) == 1
        assert "previous_attempt_error" not in payload and "## Previous Attempt Error" not in payload
