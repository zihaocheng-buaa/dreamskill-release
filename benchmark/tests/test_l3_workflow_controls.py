import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.l1_synthesis.client import Client
from benchmark.l3_synthesis import stage3
from benchmark.l3_synthesis.stage2 import validate_checkpoint
from benchmark.l3_synthesis.stage2_plan import validate_and_enrich_schedule, validate_preference_plan
from benchmark.l3_synthesis.stage2_sessions import build_terminal_input, validate_and_assemble_outline
from benchmark.l3_synthesis.stage3_state import compile_session, prepare
from benchmark.tests.l3_synthesis_helpers import (
    _arguments, _call, _compiled_response, _completion, _detail, _rule, _schedule, _stage1_data, agentdojo_personas, agentdojo_seed,
    compile_case, workflow_schedule,
)
from tests.eval.helpers import LocalOpenAIServer


def test_paired_terminal_compiles_active_baseline_and_requires_it_for_controls(tmp_path, compile_case, agentdojo_seed):
    first, learning, (_, _, _, raw) = compile_case
    workspace, = first["task_domains"]
    workspace["core_workflows"] = [
        {"workflow_id": "D1_W1", "name": "Arrange briefings", "deliverable": "A calendar invitation"},
    ]
    first["task_domains"].append(next(row for row in agentdojo_seed["task_domains"] if row["unit"] == "travel"))
    plan = learning["preference_plan"]["rules"]
    plan[0].update(workflow_ids=["D1_W1"], fallback_rule_id=None)
    plan.append(_rule(2, "tool_arguments", ["D1"], ["create_calendar_event"],
                      "Use the office room name in the description.", "Use the client visit reference."))
    plan[-1].update(workflow_ids=["D1_W1"], fallback_rule_id=None)
    cross = _rule(len(plan) + 1, "tool_arguments", ["D2", "D1"], ["create_calendar_event"],
                  "Use the travel reference in the description.", "Use the office room name.", cross=True)
    cross.update(workflow_ids=["D1_W1"], fallback_rule_id="R02")
    plan.append(cross)
    rid = cross["rule_id"]
    learning["final_active_rules"] = [dict(rule, introduced_in="L01", source_session_ids=["L01"]) for rule in plan]
    triggered, = raw["terminal_sessions"]
    triggered.update(workflow_id="D1_W1", domains=["D2", "D1"], scenario="A briefing during a client visit.")
    style = dict(mode="apply", rule_id=rid, trigger_fact="Travel briefing.",
                 expected_tool_behavior="Put the travel reference in the description.")
    triggered["personalization_plan"].append(style)
    triggered["not_triggered_notes"] = {"R02": "The client visit determines the description choice."}

    control = dict(
        triggered_session_id="T01", decision_tool="create_calendar_event", decision="Create the briefing invitation.",
        absent_trigger_fact="There is no client visit.",
    )
    neutral = dict(
        deepcopy(triggered), session_id="T02", domains=["D1"], scenario="A staff briefing in the main office.",
        task="Invite staff to an internal review.", public_obligations=["Create the briefing invitation."],
        session_kind="reuse",
        not_triggered_notes={"R01": "The meeting has no external advisor."},
        personalization_plan=[dict(style, rule_id="R02", trigger_fact="Internal briefing.",
                                   expected_tool_behavior="Put the office room name in the description.")],
        cross_domain_controls={rid: control},
    )
    neutral["sandbox_plan"]["state_setup"] = ["Add an office appointment and a meeting room."]
    raw["terminal_sessions"].append(neutral)
    outline = validate_and_assemble_outline(raw, first, learning)
    assert outline["learning_sessions"][-1]["scenario_clock"] < outline["terminal_sessions"][0]["scenario_clock"]
    item = prepare(first, outline, persona_seed=agentdojo_seed)[-1]
    response = _compiled_response("Design review")
    response["sandbox"]["preferred_tool_calls"] = [
        response["sandbox"]["preferred_tool_calls"][0],
        dict(turn=1, name="create_calendar_event",
             arguments=dict(_arguments("Design review", []), description="Main Office Room B")),
    ]
    response["rubric"]["task_items"] = [dict(obligation_index=1, requirement="Create the invitation.", applies_when=None)]
    response["rubric"]["personalization_items"] = [
        dict(slot_id="use_R02",
             requirement="Use the office room name in the description.", applies_when=None),
    ]
    compiled = compile_session(item, response)
    task, preference = compiled["rubric"]["rubric_items"]
    assert task["requirement"] == "Create the invitation."
    assert compiled["qc"]["cross_domain_controls"][rid]["baseline_slot_id"] == preference["item_id"] == "use_R02"
    assert preference["mode"] == "apply"
    assert preference["source_session_ids"] == [f"{first['persona_id']}_L01"]
    assert preference.get("teaching_note") is None

    compiled["qc"]["cross_domain_controls"][rid].update(
        triggered_initial_prompt="Please schedule the client visit briefing.",
        triggered_preferred_tool_calls=[dict(turn=1, name="create_calendar_event",
                                             arguments=dict(_arguments("Client visit", []), description="Trip-42"))],
    )
    defect = {"use_R02": "Baseline execution matches what the triggered rule would select on these records."}
    probe_issues = defect

    def probe_handler(body):
        if "tools" in body:
            if body["messages"][-1]["role"] == "tool":
                return _completion(body, text="Scheduled the review.")
            return _completion(body, calls=[
                _call("day", "get_current_day", {}),
                _call("event", "create_calendar_event", _arguments("Design review", [])),
            ], finish="tool_calls")
        payload = json.loads(body["messages"][1]["content"])
        slot, = payload["personalization_items"]
        assert "mode" not in slot and slot["slot_id"] == "use_R02"
        paired_control = payload["cross_domain_controls"][rid]
        assert paired_control["baseline_slot_id"] == "use_R02"
        assert paired_control["triggered_initial_prompt"] == "Please schedule the client visit briefing."
        return _completion(body, text=json.dumps(dict(
            prompt_leaked_slots=[], rubric_issues=probe_issues,
            task_checks=[dict(item_id="task_1", reason="Created event.", applicable=True, satisfied_by_blind_reply=True)],
            checks=[dict(slot_id="use_R02", reason="Omitted room description.", applicable=True,
                         satisfied_by_blind_reply=False, choice="competent_alternative")],
        )))

    async def run_probe(url, label):
        async with Client(tmp_path, base_url=url, api_key="key", stream=False) as client:
            return await stage3._probe(client, label, compiled, max_tool_calls=4, retries=0)

    with LocalOpenAIServer(probe_handler) as server:
        rejected = asyncio.run(run_probe(server.base_url, "T02-defect"))
        assert not rejected["blind_probe_passed"] and rejected["reasons"]["use_R02"] == defect["use_R02"]
        probe_issues = {}
        accepted = asyncio.run(run_probe(server.base_url, "T02-ok"))
        assert accepted["blind_probe_passed"]

    control["expected_tool_behavior"] = "Duplicate behavior."
    with pytest.raises(ValueError, match="expected keys"):
        validate_and_assemble_outline(raw, first, learning)
    control.pop("expected_tool_behavior")
    controls = neutral.pop("cross_domain_controls")
    neutral["personalization_plan"].append(triggered["personalization_plan"][0])
    neutral["not_triggered_notes"] = {}
    with pytest.raises(ValueError, match="missing cross-domain controls"):
        validate_and_assemble_outline(raw, first, learning)
    neutral["personalization_plan"].pop()
    neutral["not_triggered_notes"] = {"R01": "The meeting has no external advisor."}
    neutral["cross_domain_controls"] = controls
    cross["fallback_rule_id"] = None
    learning["final_active_rules"][-1]["fallback_rule_id"] = None
    with pytest.raises(ValueError, match="active fallback"):
        validate_and_assemble_outline(raw, first, learning)
    cross["fallback_rule_id"] = learning["final_active_rules"][-1]["fallback_rule_id"] = "R02"
    neutral["scenario"] = triggered["scenario"]
    with pytest.raises(ValueError, match="reuse of scenario"):
        validate_and_assemble_outline(raw, first, learning)


@pytest.mark.parametrize("remove", ["before", "after"])
def test_temporary_override_requires_a_reuse_and_restoration(agentdojo_seed, remove):
    plan = agentdojo_seed["preference_plan"]
    rows = workflow_schedule(plan["rules"])
    temporary, = [rule for rule in plan["rules"] if rule["op"] == "temporary"]
    index = next(i for i, row in enumerate(rows) if temporary["rule_id"] in row["rule_change_ids"])
    del rows[index - 1 if remove == "before" else index + 1]
    if remove == "after":
        for row in rows[index + 1:]:
            if temporary["target_rule_id"] in row["required_reuse_ids"]:
                row["required_reuse_ids"].remove(temporary["target_rule_id"])
    for number, row in enumerate(rows, 1):
        row["session_id"] = f"L{number:02d}"
    pattern = "earlier reuse session" if remove == "before" else "missing normal recovery sessions"
    with pytest.raises(ValueError, match=pattern):
        validate_and_enrich_schedule({"learning_sessions": rows}, agentdojo_seed, plan)


def test_checkpoint_rejects_terminal_time_travel(compile_case):
    first, outline, _ = compile_case
    assert validate_checkpoint(first, outline) == outline
    outline["terminal_sessions"][0]["scenario_clock"] = outline["learning_sessions"][0]["scenario_clock"]
    with pytest.raises(ValueError, match="saved stage2 outline does not match"):
        validate_checkpoint(first, outline)


@pytest.mark.parametrize("kind", ["teach_or_evolve", "reuse"])
def test_scheduled_carry_requires_all_its_tools_in_the_session(kind):
    first = _stage1_data("vitabench")
    for domain in first["task_domains"]:
        domain["core_workflows"] = [dict(workflow_id=domain["id"] + "_W1", name="Trip arrangements", deliverable="An itinerary")]
    shared = _rule(1, "post_action_sync", ["D1", "D2"], ["modify_train_order", "instore_book"],
                   "Book the table after moving the train.", "Move the train and send me the arrival time.")
    shared.update(domain_scope="shared_across_domains", workflow_ids=["D1_W1", "D2_W1"], fallback_rule_id=None,
                  alternative_call_plan=["modify_train_order"])
    rules = [shared]
    for i, unit_tool in enumerate(["modify_train_order", "instore_book"], 1):
        did = f"D{i}"
        rules.append(dict(_rule(i + 1, "tool_arguments", [did], [unit_tool], "Choose the later date.", "Keep the earliest date."),
                          workflow_ids=[did + "_W1"], fallback_rule_id=None))
    plan = validate_preference_plan({"rules": rules}, first)
    rows = [dict(_schedule(i, ["D1", "D2"], "teach_or_evolve", [rule["rule_id"]]), workflow_id=rule["workflow_ids"][0],
                 required_reuse_ids=[] if i == 1 else ["R01"]) for i, rule in enumerate(rules, 1)]
    rows.append(dict(_schedule(4, ["D1", "D2"], "reuse"), workflow_id="D2_W1", required_reuse_ids=["R01", "R03"]))
    schedule = {"learning_sessions": rows}
    validate_and_enrich_schedule(schedule, first, plan)
    if kind == "reuse":
        rows[-1]["domains"] = ["D2"]
    else:
        rows[1]["domains"] = ["D1"]
    with pytest.raises(ValueError, match="R01 needs tools outside execution units"):
        validate_and_enrich_schedule(schedule, first, plan)


def test_teaching_requires_applying_a_previous_axis(agentdojo_seed):
    plan = agentdojo_seed["preference_plan"]
    rows = workflow_schedule(plan["rules"])
    row = next(row for row in rows if row["rule_change_ids"] and row["required_reuse_ids"])
    row["required_reuse_ids"] = []
    with pytest.raises(ValueError, match="must carry a compatible prior decision axis"):
        validate_and_enrich_schedule({"learning_sessions": rows}, agentdojo_seed, plan)


def test_vitabench_trigger_without_baseline_requires_only_its_positive_application():
    first = _stage1_data("vitabench")
    first["task_domains"][0]["core_workflows"] = [
        {"workflow_id": "D1_W1", "name": "Change rail travel", "deliverable": "An updated itinerary"},
    ]
    tools = ["modify_train_order", "instore_book"]
    rule = _rule(1, "post_action_sync", ["D2", "D1"], tools, "Rebook dinner after changing the train.",
                 "Leave the dinner booking as it is.", cross=True)
    rule.update(workflow_ids=["D1_W1"], fallback_rule_id=None, alternative_call_plan=tools[:1])
    outline = {
        "preference_plan": {"rules": [rule]},
        "final_active_rules": [dict(rule, introduced_in="L01", source_session_ids=["L01"])],
        "retired_or_expired_rules": [],
        "learning_sessions": [dict(session_id="L01", scenario_clock="2024-05-15 09:00:00")],
    }
    units = ["ota", "instore"]
    applies = dict(_detail("T01", units, tools, ["R01"]), domains=["D2", "D1"], session_kind="reuse",
                   workflow_id="D1_W1", scenario="The new train arrives after dinner service.")
    del applies["one_time"]
    verified = validate_and_assemble_outline({"terminal_sessions": [applies]}, first, outline)
    terminal, = verified["terminal_sessions"]
    item, = terminal["personalization_plan"]
    assert (terminal["session_kind"], item["rule_id"], item["mode"]) == ("reuse", "R01", "apply")


def test_terminal_composite_requires_two_introduction_sessions(compile_case):
    first, learning, (_, _, _, raw) = compile_case
    wid = "D1_W1"
    first["task_domains"][0]["core_workflows"] = [dict(workflow_id=wid, name="Briefings", deliverable="Invitation")]
    learning["learning_sessions"].append(dict(learning["learning_sessions"][0], session_id="L02",
                                              scenario_clock="2024-05-16 09:00:00"))
    actions = ("Use the project title.", "Include the brief.", "Use the room name.", "Copy the archive.")
    rules = [dict(_rule(i, "tool_arguments", ["D1"], ["create_calendar_event"], action, "Use defaults."),
                  workflow_ids=[wid], fallback_rule_id=None) for i, action in enumerate(actions, 1)]
    replaced = dict(rules[0], rule_id="R05", op="replace", target_rule_id="R01", statement="Prefix the project code.")
    learning["preference_plan"]["rules"] = [*rules, replaced]
    learning["retired_or_expired_rules"] = [dict(rules[0], status="replaced", introduced_in="L01", ended_in="L02", replaced_by="R05")]
    active_rules = [replaced, rules[1], rules[2], rules[3]]
    learning["final_active_rules"] = [
        dict(rule, introduced_in=sid, source_session_ids=[sid])
        for rule, sid in zip(active_rules, ["L02", "L01", "L02", "L02"])
    ]
    assert [r["root_introduced_in"] for r in build_terminal_input(first, learning)["final_active_rules"]] == ["L01", "L01", "L02", "L02"]
    first_task, = raw["terminal_sessions"]
    second_task = deepcopy(first_task)
    second_task.update(session_id="T02", task="Arrange a budget review.")
    second_task["sandbox_plan"]["state_setup"] = ["Two budget reviewers and the budget file."]
    raw["terminal_sessions"].append(second_task)
    for index, row in enumerate(raw["terminal_sessions"]):
        row.update(workflow_id=wid, scenario=row["task"])
        slot, = row["personalization_plan"]
        pair = active_rules[index * 2:index * 2 + 2]
        row["personalization_plan"] = [dict(slot, rule_id=r["rule_id"]) for r in pair]
        row["not_triggered_notes"] = {r["rule_id"]: "Different briefing." for r in active_rules if r not in pair}
    with pytest.raises(ValueError, match="different learning sessions"):
        validate_and_assemble_outline(raw, first, learning)


def test_vitabench_schedule_accepts_shared_rule_exercising_current_unit_tools():
    first = _stage1_data("vitabench")
    first["task_domains"][0]["core_workflows"] = [dict(workflow_id="D1_W1", name="Trips", deliverable="Itinerary")]
    first["task_domains"][1]["core_workflows"] = [dict(workflow_id="D2_W1", name="Dining", deliverable="Booking")]
    ota, instore = [domain["candidate_tools"] for domain in first["task_domains"]]
    shared = _rule(1, "tool_order", ["D1", "D2"], ota + instore, "Verify details first.", "Book directly.")
    shared.update(domain_scope="shared_across_domains", workflow_ids=["D1_W1", "D2_W1"],
                  fallback_rule_id=None, alternative_call_plan=[ota[-1], instore[-1]])
    r2 = dict(_rule(2, "tool_arguments", ["D1"], ota[-1:], "Pick morning.", "Pick afternoon."),
              workflow_ids=["D1_W1"], fallback_rule_id=None)
    r3 = dict(_rule(3, "tool_arguments", ["D2"], instore[-1:], "Pick booth.", "Pick hall."),
              workflow_ids=["D2_W1"], fallback_rule_id=None)
    plan = validate_preference_plan({"rules": [shared, r2, r3]}, first)
    rows = [
        dict(session_id="L01", domains=["D1"], session_kind="teach_or_evolve", workflow_id="D1_W1",
             required_reuse_ids=[], premise="Trip 1", uses=[], rule_change_ids=["R01"], one_time_idea=None),
        dict(session_id="L02", domains=["D1"], session_kind="teach_or_evolve", workflow_id="D1_W1",
             required_reuse_ids=["R01"], premise="Trip 2", uses=[], rule_change_ids=["R02"], one_time_idea=None),
        dict(session_id="L03", domains=["D2"], session_kind="teach_or_evolve", workflow_id="D2_W1",
             required_reuse_ids=["R01"], premise="Dinner 1", uses=[], rule_change_ids=["R03"], one_time_idea=None),
        dict(session_id="L04", domains=["D2"], session_kind="reuse", workflow_id="D2_W1",
             required_reuse_ids=["R01", "R03"], premise="Dinner 2", uses=[], rule_change_ids=[], one_time_idea=None),
    ]
    enriched = validate_and_enrich_schedule({"learning_sessions": rows}, first, plan)["learning_sessions"]
    assert [row["execution_units"] for row in enriched] == [["ota"], ["ota"], ["instore"], ["instore"]]
