import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from openai import AsyncOpenAI

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l3_synthesis import seeds, stage1, stage2
from benchmark.l3_synthesis._validation import ask_validated
from benchmark.l3_synthesis.stage2_plan import (
    BEHAVIOR_KINDS, validate_and_enrich_schedule, validate_preference_plan, validate_user_facing_text,
)
from benchmark.l3_synthesis.stage2_sessions import validate_and_assemble_outline, validate_and_merge_batch
from benchmark.tests.l3_synthesis_helpers import (
    _detail, _rule, _schedule, _stage1_data, agentdojo_outline_inputs, agentdojo_personas, agentdojo_seed, compile_case,
)
from tests.eval.helpers import chat_completion


def test_sanitized_state_is_independent_and_retains_only_objective_fields():
    state = {"user_historical_behaviors": {"user id": "U1", "occupation": "Analyst", "home address": "Main St",
                                          "breakfast": "rice", "visited hotels": ["A"]}, "orders": None,
             "shops": {"S1": {"name": "A"}}}
    clean = seeds.sanitize_vitabench_state("instore", state)
    assert clean["user_historical_behaviors"] == {"user id": "U1", "occupation": "Analyst", "home address": "Main St"}
    assert clean["orders"] == {}
    clean["shops"]["S1"]["name"] = "B"
    assert state["shops"]["S1"]["name"] == "A" and state["orders"] is None
    assert "breakfast" in state["user_historical_behaviors"]
    with pytest.raises(ValueError, match="orders must be an object"):
        seeds.sanitize_vitabench_state("instore", {"orders": []})


def test_seed_selection_is_reproducible_with_exclusions():
    ids = ["vb_U1", "vb_U2", "ad_maya_ops", "ad_lin_exec"]
    selected = seeds.select_seed_personas(ids, sample=2, exclude=["vb_U1"])
    assert selected == seeds.select_seed_personas(ids[::-1], sample=2, exclude=["vb_U1"])
    assert len(set(selected)) == 2 and "vb_U1" not in selected
    assert seeds.select_seed_personas(ids, personas=["vb_U2", "ad_maya_ops"]) == ["vb_U2", "ad_maya_ops"]
    with pytest.raises(ValueError, match="duplicate, unknown or excluded"):
        seeds.select_seed_personas(ids, personas=["vb_U1"], exclude=["vb_U1"])


def _mock_api(responses, requests):
    pending = iter(responses)

    def respond(request):
        messages = json.loads(request.content)["messages"]
        requests.append((messages[0]["content"], json.loads(messages[-1]["content"])))
        content = next(pending)
        return httpx.Response(200, json=chat_completion(content if isinstance(content, str) else json.dumps(content)))

    return AsyncOpenAI(api_key="test", base_url="https://mock.invalid/v1", max_retries=0,
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))


def test_stage1_run_retries_and_reuses_validated_checkpoint(tmp_path):
    expected = _stage1_data()
    seed = dict(expected, voice_examples=[{"ref": "v", "text": "Let’s get this booked."}])
    output = {"utterance_pool": seed.pop("utterance_pool")}
    invalid = {"utterance_pool": output["utterance_pool"] * 2}
    requests = []

    async def run():
        async with _mock_api([invalid, "```json\n" + json.dumps(output) + "\n```"], requests) as api:
            client = Client(tmp_path, stream=False, api=api)
            assert await stage1.run(client, seed) == expected
            assert await stage1.run(client, seed) == expected
            changed = deepcopy(seed)
            changed["preference_plan"]["rules"][0]["reason"] = "A new reason."
            for other in (changed, dict(seed, persona_id="other")):
                with pytest.raises(ValueError, match="does not match the seed persona"):
                    await stage1.run(client, other)
            path = tmp_path / "stage1.json"
            assert read_json(path) == expected
            write_json(path, dict(expected, task_domains=[]))
            with pytest.raises(ValueError, match="does not match the seed persona"):
                await stage1.run(client, seed)
            write_json(path, dict(expected, utterance_pool=[]))
            with pytest.raises(ValueError, match="distinct"):
                await stage1.run(client, seed)

    asyncio.run(run())
    payload = requests[0][1]
    assert payload.keys() == {"persona_id", "backend", "profile", "ordinary_themes", "task_domains", "voice_examples"}
    assert payload["voice_examples"] == seed["voice_examples"]
    assert "preferences" not in payload["task_domains"][0]
    assert len(requests) == 2 and "distinct" in requests[1][1]["correction"]


@pytest.mark.parametrize("existing_checkpoint", [False, True])
@pytest.mark.parametrize("invalid", ["missing plan", "uncovered seed", "invalid rule"])
def test_invalid_blueprint_fails_before_checkpoint_or_model(tmp_path, existing_checkpoint, invalid):
    seed = _stage1_data()
    del seed["utterance_pool"]
    if invalid == "missing plan":
        del seed["preference_plan"]
        error = "missing"
    elif invalid == "uncovered seed":
        seed["seed_scenarios"]["new_trip"] = {"units": ["travel"], "task": "Plan a new trip."}
        error = "missing seed scenarios"
    else:
        seed["preference_plan"]["rules"][0]["statement"] = "Call [hold]."
        error = "R01.statement"
    if existing_checkpoint:
        (tmp_path / "stage1.json").write_text("broken checkpoint")
    requests = []

    async def run():
        async with _mock_api([], requests) as api:
            with pytest.raises(ValueError, match=error):
                await stage1.run(Client(tmp_path, stream=False, api=api), seed)

    asyncio.run(run())
    assert requests == []


@pytest.mark.parametrize(("field", "bad"), [
    ("candidate_tools", ["get_user_historical_behaviors"]),
    ("candidate_tools", ["create_calendar_event", "create_calendar_event"]),
    ("seed_refs", ["missing"]),
    ("unit", "ota"),
])
def test_stage1_rejects_invalid_domain_contracts(field, bad):
    data = _stage1_data()
    data["task_domains"][0][field] = bad
    with pytest.raises(ValueError, match="D1"):
        stage1.validate_stage1(data)


@pytest.mark.parametrize("label", ["D2.seed_refs", "D2_P1.evidence_refs", "ordinary theme seed_refs"])
def test_stage1_rejects_seeds_from_other_units(label):
    data = _stage1_data()
    _, travel = data["task_domains"]
    if label == "D2.seed_refs":
        travel["seed_refs"] = ["workspace"]
    elif label == "D2_P1.evidence_refs":
        travel["preferences"][0]["evidence_refs"] = ["workspace", "profile"]
    else:
        data["ordinary_themes"][0]["seed_refs"] = ["travel"]
    with pytest.raises(ValueError, match=label):
        stage1.validate_stage1(data)


def test_stage1_allows_one_citation_per_unit_for_a_cross_domain_seed():
    data = _stage1_data("vitabench")
    ref = "cross_domain/combined_trip"
    data["seed_scenarios"] = {ref: {"units": ["ota", "instore"], "task": "Arrange travel and dinner."}}
    for domain in data["task_domains"]:
        domain["seed_refs"] = [ref]
        domain["preferences"][0]["evidence_refs"] = [ref]
    assert stage1.validate_stage1(data) == data

    theme, = data["ordinary_themes"]
    theme["seed_refs"] = [ref]
    with pytest.raises(ValueError, match="at most once per unit"):
        stage1.validate_stage1(data)
    theme["seed_refs"] = []
    data["seed_scenarios"]["ota/return_trip"] = {"units": ["ota"], "task": "Arrange return travel."}
    with pytest.raises(ValueError, match="missing seed scenarios.*ota/return_trip"):
        stage1.validate_stage1(data)


def test_reuse_rejects_a_one_time_idea(agentdojo_outline_inputs):
    plan, schedule, _, _ = agentdojo_outline_inputs
    schedule["learning_sessions"][5]["one_time_idea"] = "Email these rates to Dana for this trip."
    with pytest.raises(ValueError, match="L06: reuse requires one_time_idea=null"):
        validate_and_enrich_schedule(schedule, _stage1_data(), plan)


def test_learning_requires_recovery_for_premature_invitation(agentdojo_outline_inputs):
    plan, schedule, details, _ = agentdojo_outline_inputs
    first = _stage1_data()
    rows = validate_and_enrich_schedule(schedule, first, plan)["learning_sessions"]
    row = deepcopy(details[0])
    by_id = {rule["rule_id"]: rule for rule in plan["rules"]}
    row["sandbox_plan"]["allowed_tool_names"].remove("cancel_calendar_event")
    with pytest.raises(ValueError, match=r"R01 requires recovery tools.*cancel_calendar_event"):
        validate_and_merge_batch({"sessions": [row]}, first, rows, 0, 1, 1, by_id)
    row["sandbox_plan"]["allowed_tool_names"].append("cancel_calendar_event")
    merged, _ = validate_and_merge_batch({"sessions": [row]}, first, rows, 0, 1, 1, by_id)
    assert "cancel_calendar_event" in merged[0]["sandbox_plan"]["allowed_tool_names"]


def test_one_time_rule_cannot_reorder_read_only_lookups(agentdojo_outline_inputs):
    plan, schedule, details, _ = agentdojo_outline_inputs
    first = _stage1_data()
    rows = validate_and_enrich_schedule(schedule, first, plan)["learning_sessions"]
    row = deepcopy(details[3])
    reads = ["get_day_calendar_events"]
    row["sandbox_plan"]["allowed_tool_names"] = reads
    row["one_time"][0].update(
        behavior_kind="tool_order", preferred_call_plan=reads * 2, alternative_call_plan=reads,
    )
    by_id = {rule["rule_id"]: rule for rule in plan["rules"]}
    with pytest.raises(ValueError, match="OT01 cannot test read-only call ordering"):
        validate_and_merge_batch({"sessions": [row]}, first, rows, 3, 4, 1, by_id)


def test_standalone_one_time_task_uses_unit_for_its_action(agentdojo_outline_inputs):
    plan, schedule, _, _ = agentdojo_outline_inputs
    first = _stage1_data()
    schedule["learning_sessions"][3]["domains"] = []
    rows = validate_and_enrich_schedule(schedule, first, plan)["learning_sessions"]
    row = _detail("L04", ["travel"], ["reserve_hotel"], ["OT01"])
    row["one_time"] = [{
        "rule_id": "OT01", "behavior_kind": "tool_arguments", "scope": "This booking only.",
        "statement": "Use Dana as the contact for this booking.",
        "competent_alternative": "Use me as the contact.",
        "preferred_tool_behavior": "Book the room with Dana as the contact.",
        "alternative_tool_behavior": "Book the room with the user as the contact.",
        "preferred_call_plan": ["reserve_hotel"], "alternative_call_plan": ["reserve_hotel"],
    }]
    by_id = {rule["rule_id"]: rule for rule in plan["rules"]}
    merged, _ = validate_and_merge_batch({"sessions": [row]}, first, rows, 3, 4, 1, by_id)
    assert merged[0]["sandbox_plan"]["units"] == ["travel"]
    ordinary = _detail("L07", ["travel"], ["get_all_hotels_in_city"])
    with pytest.raises(ValueError, match="ordinary tasks require a theme unit"):
        validate_and_merge_batch({"sessions": [ordinary]}, first, rows, 6, 7, 2, by_id)


@pytest.mark.parametrize("session_kind,applied", [("ordinary", True), ("reuse", False)])
def test_terminal_requires_reuse_with_a_final_active_rule(compile_case, session_kind, applied):
    first, learning, (_, _, _, terminals) = compile_case
    row = terminals["terminal_sessions"][0]
    row["session_kind"] = session_kind
    if not applied:
        row["personalization_plan"] = []
    with pytest.raises(ValueError, match="reuse.*at least one"):
        validate_and_assemble_outline(terminals, first, learning)


def test_stage2_run_retries_resumes_and_round_trips(tmp_path, agentdojo_outline_inputs):
    plan, schedule, details, terminal = agentdojo_outline_inputs
    stage1_data = dict(_stage1_data(), preference_plan=plan)
    invalid_schedule = deepcopy(schedule)
    invalid_schedule["learning_sessions"][0]["rule_change_ids"] = ["R99"]
    invalid_details = deepcopy(details[2:4])
    invalid_details[-1]["one_time"][0]["scope"] = "Use send_email here."
    uncovered = {"terminal_sessions": terminal["terminal_sessions"][:1]}
    missing_note = deepcopy(terminal)
    reason = missing_note["terminal_sessions"][0]["not_triggered_notes"].pop("R02")
    focused_notes = {"notes": [dict(session_id="T01", rule_id="R02", reason=reason)]}
    responses = [invalid_schedule, schedule, {"sessions": details[:2]},
                 {"sessions": invalid_details}, {"sessions": details[2:4]},
                 {"sessions": details[4:6]}, {"sessions": details[6:]}, uncovered, missing_note, focused_notes, terminal]
    requests = []

    async def run():
        async with _mock_api(responses, requests) as api:
            client = Client(tmp_path, stream=False, api=api)
            outline = await stage2.run(client, stage1_data, batch_size=2)
            assert await stage2.run(client, stage1_data, batch_size=2) == outline
            plan_path = tmp_path / "stage2" / "preference_plan.json"
            assert read_json(plan_path) == plan
            changed = deepcopy(plan)
            changed["rules"][0]["reason"] = "The group has changed."
            write_json(plan_path, changed)
            with pytest.raises(ValueError, match="preference_plan.*blueprint"):
                await stage2.run(client, stage1_data, batch_size=2)
            return outline

    outline = asyncio.run(run())
    assert requests[0][1]["preference_plan"] == plan
    assert requests[0][1]["task_domains"] == stage1_data["task_domains"]
    corrections = [request["correction"] for _, request in requests if "correction" in request]
    assert "R99" in corrections[0]
    assert [error.split(":")[0] for error in corrections[1:]] == [
        "OT01.scope", "terminal_sessions missing final active rules ['R02']",
    ]
    assert set(stage2.summarize_outline(outline)["behavior_kind_counts"]) == set(BEHAVIOR_KINDS)
    assert [row["session_kind"] for row in outline["learning_sessions"]] == [
        row["session_kind"] for row in schedule["learning_sessions"]
    ]
    assert [row["session_kind"] for row in outline["terminal_sessions"]] == ["reuse", "reuse"]
    inputs = next(payload for prompt, payload in requests if prompt.startswith("Create new tool tasks"))
    prior = inputs["retired_behaviors_by_active_rule"]
    scope_input = next(payload for prompt, payload in requests if prompt.startswith("Explain why each listed rule"))
    scope_case, = scope_input["cases"]
    assert (scope_case["session_id"], scope_case["rule_id"]) == ("T01", "R02")
    old, = prior["R04"]
    assert old["statement"] == plan["rules"][0]["statement"]
    assert old["preferred_call_plan"] == plan["rules"][0]["preferred_call_plan"]
    assert old["expected_tool_behavior"] == details[0]["personalization_plan"][0]["expected_tool_behavior"]
    assert prior["R02"][0]["rule_id"] == "R03"
    same_outcome = deepcopy(terminal)
    pair = same_outcome["terminal_sessions"][0]["retired_rule_outcomes"]["R01"]
    pair["old_tool_outcome"] = pair["current_tool_outcome"]
    with pytest.raises(ValueError, match="old and current tool outcomes must differ"):
        validate_and_assemble_outline(same_outcome, stage1_data, outline)
    l03, l04, l05, l06, l07 = outline["learning_sessions"][2:]
    assert l03["preferences_before"] == l03["preferences_after"] == ["R01", "R02"]
    assert l04["one_time"][0]["rule_id"] == "OT01" and "OT01" not in l04["preferences_after"]
    assert l05["execution_unit"] == "workspace" and l05["preferences_after"] == ["R04", "R02", "R05"]
    assert l06["personalization_plan"][0]["source_session_ids"] == ["L02", "L03"]
    assert l07["personalization_plan"] == [] and l07["sandbox_plan"]["units"] == ["workspace"]
    assert {row["status"] for row in outline["retired_or_expired_rules"]} == {
        "replaced", "expired_temporary", "expired_one_time",
    }
    assert sorted(path.name for path in (tmp_path / "stage2").glob("*.json")) == [
        "learning_batch_01.json", "learning_batch_02.json", "learning_batch_03.json", "learning_batch_04.json",
        "learning_outline.json", "learning_schedule.json", "preference_plan.json",
    ]
    path = tmp_path / "outline.json"
    write_json(path, outline)
    assert stage2.validate_checkpoint(stage1_data, read_json(path)) == outline
    changed = deepcopy(stage1_data)
    changed["preference_plan"]["rules"][0]["reason"] = "The group has changed."
    with pytest.raises(ValueError, match="preference_plan.*blueprint"):
        stage2.validate_checkpoint(changed, outline)
    outline["terminal_sessions"][0]["personalization_plan"][0]["source_session_ids"] = ["L01"]
    with pytest.raises(ValueError, match="rule ledger"):
        stage2.validate_checkpoint(stage1_data, outline)


@pytest.mark.parametrize("bad", ["[Hold]", "{hold}", "tool_trace", "CALL_INDEX", "create_calendar_event"])
def test_feedback_rejects_simulator_internal_text(bad):
    with pytest.raises(ValueError, match="feedback cannot contain"):
        validate_user_facing_text(f"Please use {bad} next time.", {"create_calendar_event"})


@pytest.mark.parametrize("feedback", [
    "Please send me the output as a CSV file.",
    "Summarize the main arguments from both emails.",
])
def test_feedback_accepts_natural_requests(feedback):
    validate_user_facing_text(feedback, {"create_calendar_event"})


@pytest.mark.parametrize("index,field", [(0, "scope"), (0, "statement"), (-1, "trigger_condition")])
@pytest.mark.parametrize("bad", ["[Hold]", "tool_trace", "create_calendar_event"])
def test_preference_plan_rejects_internal_feedback(index, field, bad, agentdojo_outline_inputs):
    plan, _, _, _ = agentdojo_outline_inputs
    rule = plan["rules"][index]
    rule[field] = f"Please use {bad} next time."
    with pytest.raises(ValueError, match=rf"{rule['rule_id']}.{field}"):
        validate_preference_plan(plan, _stage1_data())


def test_agentdojo_rejects_wrong_cross_suite_and_unavailable_rule_tools(agentdojo_outline_inputs):
    data = _stage1_data()
    plan, schedule, details, _ = agentdojo_outline_inputs
    bad_plan = deepcopy(plan)
    bad_plan["rules"][-1]["relevant_tools"] = ["reserve_hotel"]
    with pytest.raises(ValueError, match=r"R05.relevant_tools"):
        validate_preference_plan(bad_plan, data)
    bad_schedule = deepcopy(schedule)
    bad_schedule["learning_sessions"][0]["domains"].append("D2")
    with pytest.raises(ValueError, match="L01: AgentDojo requires one suite"):
        validate_and_enrich_schedule(bad_schedule, data, plan)
    schedule["learning_sessions"][4]["domains"].reverse()
    enriched = validate_and_enrich_schedule(schedule, data, plan)["learning_sessions"]
    assert enriched[4]["execution_unit"] == "workspace"
    rules = {rule["rule_id"]: rule for rule in plan["rules"]}
    details[4]["sandbox_plan"]["units"] = ["workspace", "travel"]
    with pytest.raises(ValueError, match="single execution suite workspace"):
        validate_and_merge_batch({"sessions": details[4:5]}, data, enriched, 4, 5, 2, rules)


def test_agentdojo_shared_rule_requires_tools_in_each_domain():
    data = _stage1_data()
    rule = _rule(1, "tool_arguments", ["D1", "D2"], ["send_email"],
                 "Send the booking update to the organizer.", "Send the booking update to the whole team.")
    rule["domain_scope"] = "shared_across_domains"
    assert validate_preference_plan({"rules": [rule]}, data)["rules"] == [rule]
    rule["relevant_tools"].append("share_file")
    with pytest.raises(ValueError, match="R01.relevant_tools"):
        validate_preference_plan({"rules": [rule]}, data)


def test_vitabench_multi_domain_uses_union_and_requires_applied_tools():
    data = _stage1_data("vitabench")
    tools = ["modify_train_order", "get_instore_books"]
    rule = _rule(1, "post_action_sync", ["D1", "D2"], tools,
                 "Check the dining booking after moving my train.", "Move the train only.", cross=True)
    plan = validate_preference_plan({"rules": [rule]}, data)
    schedule = {"learning_sessions": [_schedule(1, ["D1", "D2"], "teach_or_evolve", ["R01"])]}
    enriched = validate_and_enrich_schedule(schedule, data, plan)["learning_sessions"]
    assert enriched[0]["execution_units"] == ["ota", "instore"]
    detail = _detail("L01", ["ota", "instore"], tools, ["R01"])
    payload = {"sessions": [detail]}

    def validate():
        return validate_and_merge_batch(payload, data, enriched, 0, 1, 1, {"R01": rule})

    assert validate()[0][0]["sandbox_plan"]["allowed_tool_names"] == tools
    detail["sandbox_plan"]["allowed_tool_names"] = tools[:1]
    with pytest.raises(ValueError, match="R01 requires allowed tools"):
        validate()
    detail["sandbox_plan"]["allowed_tool_names"] = [*tools, "get_user_historical_behaviors"]
    with pytest.raises(ValueError, match="allowed_tool_names"):
        validate()


def test_vitabench_shared_rule_reuses_only_tools_in_the_terminal_units():
    data = _stage1_data("vitabench")
    ota, instore = [domain["candidate_tools"] for domain in data["task_domains"]]
    rule = _rule(1, "tool_order", ["D1", "D2"], ota + instore,
                 "Check the details before handling a booking.", "Handle the booking directly.")
    rule.update(domain_scope="shared_across_domains", alternative_call_plan=[ota[-1], instore[-1]])
    detail = _detail("T01", ["ota"], ota.copy(), ["R01"])
    detail.update(domains=["D1"], session_kind="reuse")
    del detail["one_time"]
    terminal = {"terminal_sessions": [detail]}

    def assemble():
        validate_preference_plan({"rules": [rule]}, data)
        learning = {"final_active_rules": [dict(rule, introduced_in="L01", source_session_ids=["L01"])],
                    "retired_or_expired_rules": [],
                    "preference_plan": {"rules": [rule]}, "learning_sessions": []}
        return validate_and_assemble_outline(terminal, data, learning)

    session, = assemble()["terminal_sessions"]
    assert session["execution_units"] == ["ota"]
    assert session["personalization_plan"][0]["source_session_ids"] == ["L01"]

    rule["alternative_call_plan"] = [*ota, instore[-1]]
    with pytest.raises(ValueError, match="Turn-1 call plans must differ in selected units"):
        assemble()

    rule.update(behavior_kind="tool_arguments", alternative_call_plan=instore[-1:])
    with pytest.raises(ValueError, match="tool_arguments call plans must share a tool in selected units"):
        assemble()

    rule.update(relevant_tools=instore, preferred_call_plan=instore, alternative_call_plan=instore[-1:])
    with pytest.raises(ValueError, match="no relevant tools in selected units"):
        assemble()


@pytest.mark.parametrize(("invalid", "error"), [({}, KeyError), ({"values": None}, TypeError)])
def test_validation_propagates_internal_errors_without_retrying(tmp_path, invalid, error):
    requests = []

    async def run():
        async with _mock_api([invalid, {"values": ["ready"]}], requests) as api:
            client = Client(tmp_path, stream=False, api=api)
            return await ask_validated(client, "test", "Check values.", {}, lambda row: row["values"][0], 1)

    with pytest.raises(error):
        asyncio.run(run())
    assert len(requests) == 1


def test_agentdojo_keeps_scheduled_target_when_cross_rule_does_not_trigger(agentdojo_outline_inputs):
    data = _stage1_data()
    plan, schedule, _, _ = agentdojo_outline_inputs
    schedule["learning_sessions"].append(_schedule(8, ["D2", "D1"], "reuse"))
    enriched = validate_and_enrich_schedule(schedule, data, plan)["learning_sessions"]
    rules = {rule["rule_id"]: rule for rule in plan["rules"]}
    detail = _detail("L08", ["workspace"], rules["R04"]["relevant_tools"], ["R04"],
                     notes={"R02": "The hotel is booked.", "R05": "The timing stayed the same."})
    merged, _ = validate_and_merge_batch({"sessions": [detail]}, data, enriched, 7, 8, 2, rules)
    assert merged[0]["execution_unit"] == "workspace"


def test_multi_domain_plan_and_schedule_require_cross_domain_coverage(agentdojo_outline_inputs):
    data = _stage1_data()
    plan, schedule, _, _ = agentdojo_outline_inputs
    single_domain = {"rules": plan["rules"][:1]}
    with pytest.raises(ValueError, match="requires a cross-domain rule"):
        validate_preference_plan(single_domain, data)
    with pytest.raises(ValueError, match=r"learning_sessions missing task domains \['D2'\]"):
        validate_and_enrich_schedule({"learning_sessions": schedule["learning_sessions"][:1]}, data, single_domain)
    rule = plan["rules"][-1]
    rule["alternative_call_plan"] = rule["preferred_call_plan"]
    with pytest.raises(ValueError, match="R05: Turn-1 call plans must differ"):
        validate_preference_plan(plan, data)
