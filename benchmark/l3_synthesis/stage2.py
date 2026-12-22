"""Plan, schedule, and assemble Level 3 sessions with validated checkpoints."""

import asyncio
from collections import Counter
from copy import deepcopy
from functools import partial

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.stage2_plan import array, rule_fits_session
from benchmark.l1_synthesis.stage2_sessions import compute_batch_ranges
from benchmark.l1_synthesis.stage2_workflows import fits_workflow

from ._validation import ask_validated, object_keys, validate_retry_count
from .stage1 import validate_stage1
from .stage2_plan import (
    schedule_input, validate_and_enrich_schedule, validate_schedule_checkpoint,
)
from .stage2_prompts import (
    LEARNING_DETAIL, LEARNING_SCHEDULE, REPAIR_TOOL_MATERIALS, TERMINAL_OUTLINE, TERMINAL_SCOPE_NOTES,
)
from .stage2_sessions import (
    DETAIL_LLM_KEYS, TERMINAL_LLM_KEYS, build_batch_input, build_learning_outline, build_terminal_input,
    checkpoint_session_input, validate_and_assemble_outline, validate_and_merge_batch,
)


def validate_checkpoint(stage1: dict, stage2_data: dict) -> dict:
    validate_stage1(stage1)
    keys = {
        "persona_id", "backend", "profile", "task_domains", "preference_plan", "learning_sessions",
        "final_active_rules", "retired_or_expired_rules", "terminal_sessions",
    }
    object_keys(stage2_data, keys, "saved stage2 outline")
    require(stage2_data["persona_id"] == stage1["persona_id"] and stage2_data["backend"] == stage1["backend"],
            "saved stage2 outline persona or backend mismatch")
    plan = stage1["preference_plan"]
    require(stage2_data["preference_plan"] == plan, "saved outline preference_plan does not match the blueprint")
    saved_sessions = array(stage2_data["learning_sessions"], "saved learning_sessions")
    schedule = validate_and_enrich_schedule(
        {"learning_sessions": [schedule_input(row, stage1) for row in saved_sessions]}, stage1, plan,
    )["learning_sessions"]
    details = {"sessions": [checkpoint_session_input(row, DETAIL_LLM_KEYS) for row in saved_sessions]}
    rules = {rule["rule_id"]: rule for rule in plan["rules"]}
    merged, _ = validate_and_merge_batch(details, stage1, schedule, 0, len(schedule), 1, rules)
    learning = build_learning_outline(stage1, plan, merged)
    terminals = array(stage2_data["terminal_sessions"], "saved terminal_sessions")
    computed = validate_and_assemble_outline(
        {"terminal_sessions": [checkpoint_session_input(row, TERMINAL_LLM_KEYS) for row in terminals]},
        stage1, learning,
    )
    require(computed == stage2_data, "saved stage2 outline does not match the rule ledger and execution units")
    return computed


async def run(client: Client, stage1: dict, *, batch_size: int = 5, max_validation_retries: int = 2) -> dict:
    validate_stage1(stage1)
    require(type(batch_size) is int and batch_size >= 1, "batch_size must be a positive integer")
    validate_retry_count(max_validation_retries)
    retries = max_validation_retries
    stage_dir = client.output / "stage2"

    client.stage = "2.1"
    plan_path = stage_dir / "preference_plan.json"
    plan = stage1["preference_plan"]
    if plan_path.exists():
        require(read_json(plan_path) == plan, "saved preference_plan does not match the blueprint")
    else:
        write_json(plan_path, plan)

    client.stage = "2.2a"
    schedule_path = stage_dir / "learning_schedule.json"
    if schedule_path.exists():
        schedule = validate_schedule_checkpoint(read_json(schedule_path), stage1, plan)
    else:
        payload = {
            key: stage1[key]
            for key in ("backend", "profile", "task_domains", "ordinary_themes")
        }
        schedule = await ask_validated(
            client, "learning_schedule", LEARNING_SCHEDULE, dict(payload, preference_plan=plan),
            partial(validate_and_enrich_schedule, stage1=stage1, preference_plan=plan), retries,
        )
        write_json(schedule_path, schedule)

    client.stage = "2.2b"
    completed = []
    next_ot = 1
    sessions = schedule["learning_sessions"]
    rules = {rule["rule_id"]: rule for rule in plan["rules"]}
    for number, (start, end) in enumerate(compute_batch_ranges(sessions, batch_size), 1):
        label = f"learning_batch_{number:02d}"
        path = stage_dir / f"{label}.json"
        validate_batch = partial(
            validate_and_merge_batch, stage1=stage1, schedule_sessions=sessions, batch_start=start,
            batch_end=end, next_ot_index=next_ot, plan_rules_by_id=rules,
        )
        saved = None
        if path.exists():
            saved = read_json(path)
            require(isinstance(saved, dict) and "sessions" in saved, f"saved {label}: missing sessions")
            details = [checkpoint_session_input(row, DETAIL_LLM_KEYS) for row in array(saved["sessions"], label)]
            batch, updated_ot = validate_batch({"sessions": details})
        else:
            payload = build_batch_input(stage1, sessions, completed, start, end, next_ot, rules)
            batch, updated_ot = await ask_validated(client, label, LEARNING_DETAIL, payload, validate_batch, retries)

        checkpoint = {
            "batch_index": number, "start_index": start, "end_index": end,
            "next_ot_index_before": next_ot, "next_ot_index_after": updated_ot, "sessions": batch,
        }
        if saved is not None:
            require(saved == checkpoint, f"saved {label} does not match the schedule and batch")
        else:
            write_json(path, checkpoint)
        completed.extend(batch)
        next_ot = updated_ot

    learning = build_learning_outline(stage1, plan, completed)
    learning_path = stage_dir / "learning_outline.json"
    if learning_path.exists():
        require(read_json(learning_path) == learning, "saved learning_outline does not match the rule ledger")
    else:
        write_json(learning_path, learning)

    client.stage = "2.3"
    outline = await ask_validated(
        client, "terminal_outline", TERMINAL_OUTLINE, build_terminal_input(stage1, learning),
        partial(validate_and_assemble_outline, stage1=stage1, learning=learning, require_notes=False), retries,
    )
    cases = []
    by_id = {row["session_id"]: row for row in outline["terminal_sessions"]}
    for row in by_id.values():
        applied = {item["rule_id"] for item in row["personalization_plan"]}
        for rule in outline["final_active_rules"]:
            rid = rule["rule_id"]
            if (rid in applied or rid in row["not_triggered_notes"] or not rule_fits_session(rule, row["domains"])
                    or not fits_workflow(rule, row)):
                continue
            cases.append(dict(session_id=row["session_id"], rule_id=rid, rule=rule, task=row["task"],
                              public_facts=row["public_facts"], starting_records=row["sandbox_plan"]["state_setup"]))
    if cases:
        def validate_notes(response):
            object_keys(response, {"notes"}, "terminal scope notes")
            notes = array(response["notes"], "notes")
            require(len(notes) == len(cases), "return one scope note per case")
            for entry, case in zip(notes, cases, strict=True):
                label = f"{case['session_id']}/{case['rule_id']}"
                object_keys(entry, {"session_id", "rule_id", "reason"}, label)
                require(all(entry[key] == case[key] for key in ("session_id", "rule_id")), f"{label}: note ID mismatch")
                reason = entry["reason"]
                require(reason is None or isinstance(reason, str) and reason.strip(), f"{label}: invalid reason")
            return notes

        notes = await ask_validated(client, "terminal_scope_notes", TERMINAL_SCOPE_NOTES, {"cases": cases},
                                    validate_notes, retries)
        for note in notes:
            sid, rid = note["session_id"], note["rule_id"]
            require(note["reason"] is not None, f"{sid}: review found rule {rid} applies to the proposed task")
            by_id[sid]["not_triggered_notes"][rid] = note["reason"]
    return validate_checkpoint(stage1, outline)


async def repair_outlines(
    client: Client, stage1: dict, outline: dict, rejections: dict, *, max_validation_retries: int,
) -> dict:
    client.stage = "2.repair"
    candidate = deepcopy(outline)
    rows = {row["session_id"]: row for phase in ("learning_sessions", "terminal_sessions") for row in candidate[phase]}
    rules = {rule["rule_id"]: rule for rule in outline["preference_plan"]["rules"]}
    material_fields = {"task", "public_facts", "public_obligations", "sandbox_plan", "personalization_plan"}

    async def repair(sid, evidence):
        row = rows[sid]
        linked = [other for oid, other in rows.items() if oid != sid and (
            any(use["session_id"] == oid for use in row.get("uses", ()))
            or any(use["session_id"] == sid for use in other.get("uses", ()))
            or (sid.startswith("T") and oid.startswith("T") and row.get("workflow_id") == other.get("workflow_id"))
        )]
        relevant = rules | {rule["rule_id"]: rule for rule in row.get("one_time", ())}
        payload = dict(
            session=row, linked_sessions=linked,
            rules=[relevant[item["rule_id"]] for item in row["personalization_plan"]],
            tools={unit: stage1["subdomains_catalog"][unit]["tools"] for unit in row["sandbox_plan"]["units"]},
            review={key: evidence[key] for key in ("initial_prompt", "blind_assistant_reply", "blind_tool_trace",
                                                   "blind_env_diff", "reasons")},
        )

        def validate(response):
            object_keys(response, material_fields, sid)
            items = array(response["personalization_plan"], f"{sid}.personalization_plan")
            for entry in items:
                object_keys(entry, {"rule_id", "trigger_fact", "expected_tool_behavior"}, f"{sid}.personalization_plan")
            require([entry["rule_id"] for entry in items] == [item["rule_id"] for item in row["personalization_plan"]],
                    f"{sid}: preserve the applied rule IDs in order when revising their triggering facts and behavior")
            merged_plan = [dict(old, trigger_fact=new["trigger_fact"], expected_tool_behavior=new["expected_tool_behavior"])
                           for old, new in zip(row["personalization_plan"], items, strict=True)]
            changes = dict(response, personalization_plan=merged_plan)
            require(changes != {key: row[key] for key in material_fields}, f"{sid}: revise the rejected materials")
            revised = deepcopy(outline)
            phase = "terminal_sessions" if sid.startswith("T") else "learning_sessions"
            next(item for item in revised[phase] if item["session_id"] == sid).update(changes)
            validate_checkpoint(stage1, revised)
            return changes

        revised = await ask_validated(client, f"outline_repair_{sid}", REPAIR_TOOL_MATERIALS, payload,
                                      validate, max_validation_retries)
        return sid, revised

    repairs = await asyncio.gather(*(repair(sid, evidence) for sid, evidence in rejections.items()),
                                   return_exceptions=True)
    for result in repairs:
        if isinstance(result, BaseException):
            raise result
        sid, revised = result
        rows[sid].update(revised)
    return validate_checkpoint(stage1, candidate)


def summarize_outline(outline: dict) -> dict:
    rules = outline["preference_plan"]["rules"]
    learning = outline["learning_sessions"]
    terminal = outline["terminal_sessions"]
    return {
        "persona_id": outline["persona_id"],
        "backend": outline["backend"],
        "rule_count": len(rules),
        "op_counts": dict(Counter(rule["op"] for rule in rules)),
        "domain_scope_counts": dict(Counter(rule["domain_scope"] for rule in rules)),
        "behavior_kind_counts": dict(Counter(rule["behavior_kind"] for rule in rules)),
        "one_time_count": sum(len(row["one_time"]) for row in learning),
        "learning_session_count": len(learning),
        "learning_kind_counts": dict(Counter(row["session_kind"] for row in learning)),
        "terminal_session_count": len(terminal),
        "final_active_rule_count": len(outline["final_active_rules"]),
        "retired_or_expired_rule_count": len(outline["retired_or_expired_rules"]),
    }
