import copy
from collections import Counter
from collections.abc import Sequence

from benchmark.data import require

from .stage2_plan import array, brief_domains, matching_session_counts, refs, rule_choices, rule_fits_session, strings

from benchmark.l1_synthesis.stage2_workflows import (
    TERMINAL_WORKFLOW_KEYS, base_introductions, fallback_rule_id, fits_workflow, formalize_cross_domain_controls,
    validate_independent_applications, validate_applied_axes, validate_composites, validate_required_reuse, validate_session_workflow, workflow_domains,
)


DETAIL_LLM_KEYS = {
    "session_id", "task", "required_materials", "public_obligations",
    "one_time", "personalization_plan", "not_triggered_notes",
}
TERMINAL_LLM_KEYS = (DETAIL_LLM_KEYS - {"one_time"}) | {"domains", "session_kind", "cross_domain_controls"}
ONE_TIME_KEYS = {"rule_id", "scope", "statement", "competent_alternative"}
PERSONALIZATION_ITEM_KEYS = {"mode", "rule_id", "trigger_fact", "expected_choice"}
RECOVERY_CHOICE_KEY = "choice_if_exception_continued"
_TERMINAL_RULE_STRIP_KEYS = {"motivating_situation", "reason", "seed_refs", "neutral_example"}
_RULE_REFERENCE_KEYS = ("rule_id", "scope", "statement")


def compute_batch_ranges(schedule_sessions: list[dict], batch_size: int) -> list[tuple[int, int]]:
    require(type(batch_size) is int and batch_size >= 1, "batch_size must be a positive integer")
    ranges = []
    start = 0
    for end, session in enumerate(schedule_sessions, 1):
        if end - start == batch_size or session["one_time_idea"] is not None:
            ranges.append((start, end))
            start = end
    if start < len(schedule_sessions):
        ranges.append((start, len(schedule_sessions)))
    return ranges


def _compact_rule(rule: dict, *, include_rationale: bool) -> dict:
    keys = (
        "rule_id", "op", "target_rule_id", "domain_scope", "domains", "trigger_condition",
        "scope", "statement", "competent_alternative",
    )
    if include_rationale:
        keys += ("motivating_situation", "reason")
    return {key: rule[key] for key in (*keys, "workflow_ids", "fallback_rule_id") if key in rule}


def compact_learning_session(session: dict, *, include_materials: bool = False) -> dict:
    out = {
        key: session[key]
        for key in ("session_id", "domains", "session_kind", "task", "rule_change_ids", "one_time", "workflow_id")
        if key in session
    }
    out["rule_change_ids"] = list(out["rule_change_ids"])
    if include_materials:
        out["required_materials"] = list(session["required_materials"])
    return out


def _application_counts(sessions: Sequence[dict]) -> Counter:
    return Counter(
        item["rule_id"] for session in sessions
        for item in session["personalization_plan"]
    )


def build_batch_input(
    stage1: dict,
    schedule_sessions: list[dict],
    completed_sessions: list[dict],
    batch_start: int,
    batch_end: int,
    next_ot_index: int,
) -> dict:
    batch_slice = schedule_sessions[batch_start:batch_end]
    batch_sids = {s["session_id"] for s in batch_slice}
    rule_catalog = {}
    for index, sched in enumerate(schedule_sessions[:batch_end]):
        for rule in sched["rule_changes"]:
            include_rationale = index >= batch_start and rule["op"] == "temporary"
            entry = _compact_rule(rule, include_rationale=include_rationale)
            rule_catalog[rule["rule_id"]] = dict(entry, introduced_in=sched["session_id"])

    used_earlier_sids = {u["session_id"] for s in batch_slice for u in s["uses"]}
    referenced_materials = {
        s["session_id"]: s["required_materials"]
        for s in completed_sessions
        if s["session_id"] in used_earlier_sids
    }
    batch_payload_sessions = [
        {
            **{key: sched[key] for key in (
                "session_id", "domains", "session_kind", "premise", "uses", "one_time_idea",
                "workflow_id", "required_reuse_ids",
            ) if key in sched},
            "rule_change_ids": list(sched["rule_change_ids"]),
            "domain_matching_prior_rule_ids": list(sched["domain_matching_prior_rules"]),
            "available_rule_ids": list(sched["available_rules"]),
            "restoration_sources": sched["restoration_sources"],
        }
        for sched in batch_slice
    ]
    downstream_uses = [
        {"from_session_id": later["session_id"], "uses_session_id": use["session_id"], "relation": use["relation"]}
        for later in schedule_sessions[batch_start:]
        for use in later["uses"]
        if use["session_id"] in batch_sids
    ]
    final_ids = schedule_sessions[-1]["preferences_after"]
    prior = _application_counts(completed_sessions)
    remaining = matching_session_counts(schedule_sessions[batch_end:])
    return {
        "pid": stage1["pid"],
        "profile": stage1["profile"],
        "task_domains": brief_domains(stage1),
        "rule_catalog": rule_catalog,
        "next_one_time_rule_id": f"OT{next_ot_index:02d}",
        "earlier_completed_sessions": [compact_learning_session(s) for s in completed_sessions],
        "referenced_materials": referenced_materials,
        "downstream_uses": downstream_uses,
        "batch_sessions": batch_payload_sessions,
        "final_active_rule_ids": list(final_ids),
        "prior_apply_counts": {rid: prior[rid] for rid in final_ids},
        "remaining_matching_sessions_after_batch": {rid: remaining[rid] for rid in final_ids},
    }


def _validate_session_materials(row: dict, sid: str) -> None:
    strings(row, "task", prefix=sid)
    for key in ("required_materials", "public_obligations"):
        items = array(row[key], f"{sid}.{key}")
        require(items, f"{sid}.{key}: expected at least 1 item(s), got 0")
        for index, item in enumerate(items, 1):
            require(isinstance(item, str) and item.strip(), f"{sid}.{key}[{index}]: expected non-empty string")


def _validate_personalization_plan(
    plan, sid: str, allowed_apply_ids: set[str], rules_by_id: dict[str, dict], domains: set[str],
    recovery_ids: set[str] = frozenset(),
) -> set[str]:
    items = array(plan, f"{sid}.personalization_plan")
    require(items, f"{sid}: expected non-empty personalization_plan")
    apply_ids = set()
    for index, entry in enumerate(items, 1):
        tag = f"{sid}.personalization_plan[{index}]"
        require(isinstance(entry, dict), f"{tag}: expected personalization item object")
        expected_keys = PERSONALIZATION_ITEM_KEYS
        if entry.get("rule_id") in recovery_ids:
            expected_keys = PERSONALIZATION_ITEM_KEYS | {RECOVERY_CHOICE_KEY}
        require(entry.keys() == expected_keys, f"{tag}: expected keys {sorted(expected_keys)}")
        require(entry["mode"] == "apply", f"{tag}: invalid mode {entry['mode']!r}")
        strings(entry, "rule_id", "trigger_fact", "expected_choice", prefix=tag)
        rid = entry["rule_id"]
        if rid in recovery_ids:
            strings(entry, RECOVERY_CHOICE_KEY, prefix=tag)
            require(entry[RECOVERY_CHOICE_KEY].strip().casefold() != entry["expected_choice"].strip().casefold(),
                    f"{tag}: continuing the temporary exception and restoring the rule must differ")
        require(rid not in apply_ids, f"{tag}: duplicate rule_id {rid} in personalization_plan")
        require(
            rid in allowed_apply_ids,
            f"{tag}: apply rule_id {rid} is not in allowed available rules {sorted(allowed_apply_ids)}",
        )
        if rid in rules_by_id:
            rule = rules_by_id[rid]
            require(
                rule_fits_session(rule, domains),
                f"{tag}: apply rule {rid} ({rule['domain_scope']}, {rule['domains']}) does not fit session domains {sorted(domains)}",
            )
        apply_ids.add(rid)
    return apply_ids


def _validate_not_triggered_notes(notes, expected_missing_ids: set[str], sid: str) -> None:
    require(isinstance(notes, dict), f"{sid}.not_triggered_notes: expected JSON object")
    for rid, reason in notes.items():
        require(isinstance(rid, str) and rid.strip(), f"{sid}.not_triggered_notes: invalid key {rid!r}")
        require(isinstance(reason, str) and reason.strip(), f"{sid}.not_triggered_notes[{rid}]: expected non-empty explanation")
    missing = sorted(expected_missing_ids - notes.keys())
    require(
        not missing,
        f"{sid}: domain-matching prior/active rules neither applied nor explained in not_triggered_notes: {missing}",
    )
    unexpected = sorted(notes.keys() - expected_missing_ids)
    require(
        not unexpected,
        f"{sid}: not_triggered_notes has keys that are already applied or outside domain-matching rules: {unexpected}",
    )


def validate_and_merge_batch(
    data: dict,
    schedule_sessions: list[dict],
    batch_start: int,
    batch_end: int,
    next_ot_index: int,
    plan_rules_by_id: dict[str, dict],
    completed_sessions: Sequence[dict] = (),
) -> tuple[list[dict], int]:
    require(isinstance(data, dict) and data.keys() == {"sessions"}, "learning_batch: expected top-level key 'sessions' only")
    raw_batch = array(data["sessions"], "sessions")
    expected_schedule = schedule_sessions[batch_start:batch_end]
    require(len(raw_batch) == len(expected_schedule), f"learning_batch: expected {len(expected_schedule)} session(s), got {len(raw_batch)}")

    merged_batch = []
    ot_cursor = next_ot_index
    for index, (sched, detail) in enumerate(zip(expected_schedule, raw_batch), batch_start):
        sid = sched["session_id"]
        require(isinstance(detail, dict) and detail.keys() == DETAIL_LLM_KEYS, f"{sid}: expected keys {sorted(DETAIL_LLM_KEYS)}")
        require(detail["session_id"] == sid, f"{sid}: expected session_id {sid}, got {detail['session_id']}")
        _validate_session_materials(detail, sid)

        one_time = array(detail["one_time"], f"{sid}.one_time")
        kind = sched["session_kind"]
        if kind == "ordinary":
            require(not one_time, f"{sid}: ordinary session must have one_time=[]")
        if sched["one_time_idea"] is None:
            require(not one_time, f"{sid}: null one_time_idea requires one_time=[]")
        else:
            require(one_time, f"{sid}: non-null one_time_idea requires at least one one_time entry")

        standing_choices = {}
        if one_time:
            standing_choices = {
                frozenset(rule_choices(rule)): rule["rule_id"]
                for prior in schedule_sessions[:index + 1]
                for rule in prior["rule_changes"]
                if rule["op"] in ("add", "replace")
            }
        ot_ids = set()
        for position, ot in enumerate(one_time, 1):
            tag = f"{sid}.one_time[{position}]"
            require(isinstance(ot, dict) and ot.keys() == ONE_TIME_KEYS, f"{tag}: expected keys {sorted(ONE_TIME_KEYS)}")
            strings(ot, "rule_id", "scope", "statement", "competent_alternative", prefix=tag)
            expected_ot = f"OT{ot_cursor:02d}"
            require(ot["rule_id"] == expected_ot, f"{tag}: expected sequential one-time rule_id {expected_ot}, got {ot['rule_id']}")
            statement, alternative = rule_choices(ot)
            require(statement != alternative, f"{tag}: statement and competent_alternative must differ")
            standing_rule = standing_choices.get(frozenset((statement, alternative)))
            require(standing_rule is None, f"{tag}: one-time choices overlap standing rule {standing_rule}")
            ot_ids.add(expected_ot)
            ot_cursor += 1

        change_ids = set(sched["rule_change_ids"])
        prior_ids = set(sched["domain_matching_prior_rules"])
        apply_ids = set()
        if kind == "ordinary":
            require(detail["personalization_plan"] == [], f"{sid}: ordinary session must have personalization_plan=[]")
        else:
            available_ids = set(sched["available_rules"]) | ot_ids
            apply_ids = _validate_personalization_plan(
                detail["personalization_plan"], sid, available_ids, plan_rules_by_id, set(sched["domains"]),
                recovery_ids=set(sched["restoration_sources"]),
            )
            missing_changes = sorted(change_ids - apply_ids)
            missing_ot = sorted(ot_ids - apply_ids)
            require(not missing_changes, f"{sid}: all session rule_changes must be in apply, missing {missing_changes}")
            require(not missing_ot, f"{sid}: all session one_time items must be in apply, missing {missing_ot}")
            if kind == "reuse":
                require(apply_ids & prior_ids, f"{sid}: reuse session must apply at least one domain-matching prior rule from {sorted(prior_ids)}")
        for rid in apply_ids & plan_rules_by_id.keys():
            require(fits_workflow(plan_rules_by_id[rid], sched), f"{sid}: {rid} does not fit workflow")
        _validate_not_triggered_notes(detail["not_triggered_notes"], prior_ids - apply_ids, sid)
        if "workflow_id" in sched:
            validate_applied_axes(sid, apply_ids, plan_rules_by_id)
        validate_required_reuse(sched, apply_ids)
        merged_batch.append(copy.deepcopy(sched) | detail)

    applied = _application_counts([*completed_sessions, *merged_batch])
    remaining = matching_session_counts(schedule_sessions[batch_end:])
    for rid in schedule_sessions[-1]["preferences_after"]:
        require(applied[rid] + remaining[rid] >= 2,
                f"{rid}: cannot reach two applications after this batch "
                f"({applied[rid]} applied, {remaining[rid]} matching sessions left)")
    return merged_batch, ot_cursor


def build_learning_outline(stage1: dict, preference_plan: dict, merged_sessions: list[dict]) -> dict:
    sessions = copy.deepcopy(merged_sessions)
    rules_by_id = {rule["rule_id"]: rule for rule in preference_plan["rules"]}
    introduced_in = {}
    applied_sids_by_rule = {}
    overridden_rules = set()
    restorations = {}
    retired_or_expired = []

    for session in sessions:
        sid = session["session_id"]
        new_ids = set(session["rule_change_ids"]) | {ot["rule_id"] for ot in session["one_time"]}
        introduced_in.update(dict.fromkeys(new_ids, sid))
        for item in session["personalization_plan"]:
            rid = item["rule_id"]
            applied = applied_sids_by_rule.setdefault(rid, [])
            item["source_session_ids"] = list(applied) if applied else [sid]
            applied.append(sid)
        for rid, exception in session["restoration_sources"].items():
            restorations.setdefault(rid, []).append({
                "exception_session_id": exception["session_id"],
                "exception_rule_id": exception["exception_rule_id"],
                "restoration_session_id": sid,
            })

        for rule in session["rule_changes"]:
            target = rule["target_rule_id"]
            if rule["op"] == "replace":
                retired_or_expired.append(dict(
                    copy.deepcopy(rules_by_id[target]), status="replaced",
                    introduced_in=introduced_in[target], ended_in=sid, replaced_by=rule["rule_id"],
                ))
            elif rule["op"] == "temporary":
                overridden_rules.add(target)
                retired_or_expired.append(dict(
                    copy.deepcopy(rule), status="expired_temporary", introduced_in=sid, ended_in=sid,
                ))
        for ot in session["one_time"]:
            retired_or_expired.append(dict(
                ot, domains=list(session["domains"]), status="expired_one_time", introduced_in=sid, ended_in=sid,
            ))

    if workflow_domains(stage1):
        validate_independent_applications(
            [rid for rid, rule in rules_by_id.items() if rule["op"] != "temporary"],
            sessions, applied_sids_by_rule,
        )
    final_active_rules = []
    for rid in sessions[-1]["preferences_after"]:
        rule = rules_by_id[rid]
        if rid in overridden_rules:
            status = "active_restored_after_temporary"
        elif rule["op"] == "replace":
            status = "active_replaced"
        else:
            status = "active_added"
        final_active_rules.append(dict(
            copy.deepcopy(rule), status=status, introduced_in=introduced_in[rid],
            source_session_ids=applied_sids_by_rule[rid],
            restoration_evidence=restorations.get(rid, []),
        ))

    active_ids = {r["rule_id"] for r in final_active_rules}
    retired_ids = {r["rule_id"] for r in retired_or_expired}
    require(active_ids.isdisjoint(retired_ids), "frozen state overlap between active and retired rules")
    require(active_ids | retired_ids == introduced_in.keys(), "frozen state does not partition all introduced rules")
    return {
        "pid": stage1["pid"],
        "task_domains": brief_domains(stage1),
        "preference_plan": preference_plan,
        "learning_sessions": sessions,
        "final_active_rules": final_active_rules,
        "retired_or_expired_rules": retired_or_expired,
    }


def build_terminal_input(stage1: dict, learning_outline: dict) -> dict:
    rules_by_id = {r["rule_id"]: r for r in learning_outline["preference_plan"]["rules"]}
    expired_temps_by_target = {}
    for entry in learning_outline["retired_or_expired_rules"]:
        if entry["status"] == "expired_temporary":
            expired_temps_by_target.setdefault(entry["target_rule_id"], []).append(
                {key: entry[key] for key in _RULE_REFERENCE_KEYS}
            )

    active = {rule["rule_id"]: rule for rule in learning_outline["final_active_rules"]}
    projected_active = []
    for rule in active.values():
        item = {key: copy.deepcopy(value) for key, value in rule.items() if key not in _TERMINAL_RULE_STRIP_KEYS}
        if "fallback_rule_id" in item:
            item["fallback_rule_id"] = fallback_rule_id(rule, active, rules_by_id)
        if rule["op"] == "replace":
            superseded = rules_by_id[rule["target_rule_id"]]
            item["superseded_rule"] = {key: superseded[key] for key in _RULE_REFERENCE_KEYS}
        if rule["rule_id"] in expired_temps_by_target:
            item["prior_temporary_exceptions"] = expired_temps_by_target[rule["rule_id"]]
        projected_active.append(item)
    return {
        "pid": stage1["pid"],
        "profile": stage1["profile"],
        "task_domains": learning_outline["task_domains"],
        "learning_sessions": [compact_learning_session(s, include_materials=True) for s in learning_outline["learning_sessions"]],
        "final_active_rules": projected_active,
    }


def validate_and_assemble_outline(data: dict, stage1: dict, learning_outline: dict) -> dict:
    require(isinstance(data, dict) and data.keys() == {"terminal_sessions"}, "terminal_outline: expected top-level key 'terminal_sessions' only")
    raw_terminals = array(data["terminal_sessions"], "terminal_sessions")
    require(raw_terminals, "terminal_sessions: expected at least one terminal session")
    valid_domains = {d["id"] for d in stage1["task_domains"]}
    active_by_id = {r["rule_id"]: r for r in learning_outline["final_active_rules"]}
    final_ids = list(active_by_id)
    active_ids = set(final_ids)
    workflows = workflow_domains(stage1)
    terminal_keys = TERMINAL_LLM_KEYS | (TERMINAL_WORKFLOW_KEYS if workflows else set())

    assembled_terminals = []
    covered_apply_ids = set()
    for index, row in enumerate(raw_terminals, 1):
        sid = f"T{index:02d}"
        require(isinstance(row, dict) and row.keys() == terminal_keys, f"{sid}: expected keys {sorted(terminal_keys)}")
        require(row["session_id"] == sid, f"{sid}: expected session_id {sid}, got {row['session_id']}")
        domains = set(refs(row["domains"], valid_domains, label=f"{sid}.domains"))
        _validate_session_materials(row, sid)
        if workflows:
            validate_session_workflow(row, workflows, allow_none=False)
            strings(row, "scenario", prefix=sid)
        require(isinstance(row["cross_domain_controls"], dict), f"{sid}: cross_domain_controls must be an object")
        require(row["session_kind"] == "reuse", f"{sid}: terminal requires session_kind=reuse")
        apply_ids = _validate_personalization_plan(
            row["personalization_plan"], sid, active_ids, active_by_id, domains,
        )
        require(all(fits_workflow(active_by_id[rid], row) for rid in apply_ids),
                f"{sid}: personalization rules must apply on the assigned workflow")
        covered_apply_ids.update(apply_ids)
        matching_ids = {rid for rid, rule in active_by_id.items()
                        if rule_fits_session(rule, domains) and fits_workflow(rule, row)}
        _validate_not_triggered_notes(row["not_triggered_notes"], matching_ids - apply_ids, sid)

        assembled = copy.deepcopy(row)
        for item in assembled["personalization_plan"]:
            item["source_session_ids"] = list(active_by_id[item["rule_id"]]["source_session_ids"])
        assembled.update(preferences_before=list(final_ids), available_rules=list(final_ids), preferences_after=list(final_ids))
        assembled_terminals.append(assembled)

    missing = sorted(active_ids - covered_apply_ids)
    require(not missing, f"terminal_sessions: every rule in final_active_rules must be applied in at least one terminal session, missing {missing}")
    rules = {rule["rule_id"]: rule for rule in learning_outline["preference_plan"]["rules"]}
    formalize_cross_domain_controls(assembled_terminals, active_by_id, rules)
    if workflows:
        validate_composites(assembled_terminals, active_by_id, rules,
                            introduced_in=base_introductions(learning_outline, rules))
    return {
        "pid": stage1["pid"],
        "profile": stage1["profile"],
        **{key: learning_outline[key] for key in (
            "task_domains", "preference_plan", "learning_sessions", "final_active_rules", "retired_or_expired_rules",
        )},
        "terminal_sessions": assembled_terminals,
    }


def checkpoint_session_input(session: dict, keys: set[str], label: str) -> dict:
    require(isinstance(session, dict) and keys <= session.keys(), f"saved {label} session missing required keys {sorted(keys)}")
    raw = {key: session[key] for key in keys}
    if "personalization_plan" in keys:
        raw_plan = array(raw["personalization_plan"], f"saved {label} personalization_plan")
        for item in raw_plan:
            require(isinstance(item, dict) and PERSONALIZATION_ITEM_KEYS <= item.keys(), f"saved {label} personalization_plan: missing item fields")
        raw["personalization_plan"] = [{key: item[key] for key in PERSONALIZATION_ITEM_KEYS | ({RECOVERY_CHOICE_KEY} & item.keys())}
                                       for item in raw_plan]
    return raw


def validate_outline_checkpoint(outline: dict, stage1: dict, learning_outline: dict) -> dict:
    require(isinstance(outline, dict) and "terminal_sessions" in outline, "saved outline: missing terminal_sessions")
    terminal_keys = TERMINAL_LLM_KEYS | (TERMINAL_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    raw_terminals = [
        checkpoint_session_input(session, terminal_keys, "terminal")
        for session in array(outline["terminal_sessions"], "saved terminal_sessions")
    ]
    recomputed = validate_and_assemble_outline({"terminal_sessions": raw_terminals}, stage1, learning_outline)
    require(recomputed == outline, "saved outline checkpoint does not match deterministic frozen-state assembly")
    return recomputed
