"""Review one executable session and apply field-level edits to its validated inputs."""

from __future__ import annotations

import json

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.audit_io import unresolved, validate_decision
from benchmark.l1_synthesis.blueprint.b4_audit_io import previous_review
from benchmark.l1_synthesis.blueprint.common import ask_checked, fields, is_text
from benchmark.l1_synthesis.blueprint.contracts import run_audit

from .b4_prompts import L3_AUDIT_SESSION_PROMPT, L3_EDIT_SESSION_PROMPT
from .b4_session_io import _reference_calendar_markdown, _state_shape, action_requirements
from .b4_support import _new_active_records


def replay_evidence(session):
    """Project only facts needed for review from an already executed reference path."""
    calls = []
    for step, call in enumerate(session.trace, 1):
        if call.name == "get_user_information":
            output = {"Email": json.loads(call.output)["Email"]}
        elif call.name == "address_to_longitude_latitude":
            output = list(map(float, json.loads(call.output)))
        elif call.name in {"longitude_latitude_to_distance", "delivery_distance_to_time"}:
            output = float(json.loads(call.output))
        elif call.name in {"get_day_calendar_events", "search_calendar_events", "create_calendar_event",
                           "reschedule_calendar_event"}:
            events = json.loads(call.output)
            if isinstance(events, dict):
                events = [events]
            output = [{k: row[k] for k in ("start_time", "end_time", "status")} for row in events]
        elif call.name in {"get_current_day", "get_hotels_address", "get_car_rental_address",
                           "get_restaurants_address"}:
            output = call.output
        else:
            continue
        calls.append(dict(step=step, name=call.name, output=output))
    evidence = {"calls": calls} if calls else {}
    if any(call.name == "create_delivery_order" for call in session.trace):
        initial, final = session.initial_snapshot, session.final_snapshot
        orders = _new_active_records(initial.get("delivery", initial), final.get("delivery", final), "orders")
        evidence["active_delivery_orders"] = [
            {k: order[k] for k in ("store_id", "dispatch_time", "shipping_time", "delivery_time", "total_price")}
            for order in orders if order["order_type"] == "delivery"
        ]
    return evidence


def compiled_inputs(saved):
    opening = dict(
        initial_prompt=saved["public"]["initial_prompt"],
        task_goal=saved["user_card"]["task_goal"],
        on_demand_facts=saved["user_card"]["on_demand_facts"],
    )
    items = saved["rubric"]["rubric_items"]
    rubric = dict(
        task_items=[
            dict(requirement=it["requirement"], applies_when=it["applies_when"])
            for it in items if it["category"] == "task"
        ],
        personalization_items=[
            dict(dimension_id=it["item_id"].removeprefix("P_"), requirement=it["requirement"],
                 applies_when=it["applies_when"], teaching_note=it.get("teaching_note"))
            for it in items if it["category"] == "personalization"
        ],
    )
    return opening, dict(saved["trajectories"], rubric=rubric)


def review_input(spec, current, history):
    opening, sandbox = compiled_inputs(current["candidate"])
    rubric = sandbox.pop("rubric")
    record = dict(**opening, **sandbox, task_items=rubric["task_items"])
    for item in rubric["personalization_items"]:
        record[f"P_{item['dimension_id']}"] = item
    review = dict(
        phase=spec["phase"], has_active_gate=spec["has_active_gate"], scenario_clock=spec["scenario_clock"],
        public_goal=spec["public_goal"], sandbox_setup=spec["sandbox_setup"],
        reference_calendar=_reference_calendar_markdown(spec["scenario_clock"]),
        has_clock_tool="get_current_day" in spec["allowed_tool_names"],
        active_preferences=[
            {k: slot[k] for k in ("dimension_id", "template_id", "behavior_kind", "scope", "prefer",
                                  "competent_alternative", "write_bound")}
            for slot in spec["active_slots"]
        ],
        record=record,
    )
    if rules := action_requirements(spec):
        review["action_requirements"] = rules
    if any(slot["template_id"] == "VB-TO2" for slot in spec["active_slots"]):
        values = spec["generation_context"]["values"]
        review.update({k: values[k] for k in ("delivery_sites", "work address coordinates") if k in values})
    if prior := previous_review(current, history):
        review["previous_review"] = prior
    return review


async def review_l3_session(client, spec, draft, *, audit_client, audit_path, context, verify, max_validation_retries):
    sid = spec["session_id"]
    targets = review_input(spec, {"candidate": draft}, [])["record"].keys()

    def validate_verdict(value):
        return validate_decision(value, targets)

    def checked_replay(candidate):
        record, evidence = verify(*compiled_inputs(candidate))
        require(record == candidate, f"{sid}: checkpoint differs from tool replay")
        return evidence

    def review_for(current, history):
        review = review_input(spec, current, history)
        if outputs := checked_replay(current["candidate"]):
            review["sandbox_replay_outputs"] = outputs
        return review

    async def judge(pending, rounds):
        review = review_for(pending, rounds)
        return await ask_checked(
            audit_client, f"b4-{sid}-audit-{len(rounds) + 1}", L3_AUDIT_SESSION_PROMPT,
            json.dumps(review, ensure_ascii=False, indent=2), validate_verdict, max_validation_retries,
        )

    async def edit(current, history):
        review = review_for(current, history)
        before = review["record"]
        findings = current["verdict"]["findings"]
        allowed = {item["target"] for item in findings}
        review.update(authorized_targets=sorted(allowed), findings=findings)
        trajectories = current["candidate"]["trajectories"]
        if allowed.intersection(trajectories):
            shape = _state_shape(spec["base_state_summary"], spec["b1"]["profile"].get("user id"))
            review.update(available_tools=spec["available_tools"], base_state_summary=shape)

        def validate_edit(value):
            if reason := unresolved(value):
                return dict(unresolved=reason)
            fields(value, {"record", "summary"}, "L3 session edit")
            patch = value["record"]
            require(is_text(value["summary"]) and isinstance(patch, dict), "expected a summary and replacement fields")
            require(patch.keys() <= allowed, f"unauthorized fields: {sorted(patch.keys() - allowed)}")
            revised = before | patch
            opening = {k: revised[k] for k in ("initial_prompt", "task_goal", "on_demand_facts")}
            sandbox = {k: revised[k] for k in trajectories}
            sandbox["rubric"] = dict(
                task_items=revised["task_items"],
                personalization_items=[revised[f"P_{s['dimension_id']}"] for s in spec["active_slots"]],
            )
            candidate, _ = verify(opening, sandbox)
            require(candidate != current["candidate"], "unchanged record requires an unresolved reason")
            return dict(record=candidate, summary=value["summary"])

        return await ask_checked(
            client, f"b4-{sid}-edit-{len(history) + 1}", L3_EDIT_SESSION_PROMPT,
            json.dumps(review, ensure_ascii=False, indent=2), validate_edit, max_validation_retries,
        )

    def validate_candidate(candidate):
        checked_replay(candidate)
        return candidate

    state = await run_audit(
        audit_path, category="b4_static", subject_id=sid, draft=draft, context=context,
        judge=judge, edit=edit, validate_candidate=validate_candidate, validate_verdict=validate_verdict,
    )
    return state["rounds"][-1]["candidate"]
