"""Validate session material, sandbox feasibility, and rule provenance."""

from copy import deepcopy

from benchmark.data import require
from benchmark.l1_synthesis.stage2_plan import array, refs, rule_choices, rule_fits_session, strings
from benchmark.l1_synthesis.stage2_sessions import build_learning_outline as build_rule_ledger
from benchmark.l1_synthesis.stage2_workflows import (
    TERMINAL_WORKFLOW_KEYS, active_fallbacks, base_introductions, fits_workflow, validate_applied_axes,
    validate_composites, validate_required_reuse, validate_session_workflow, workflow_decision_axes, workflow_domains,
)

from ._validation import object_keys, text_list
from .seeds import MUTATING_TOOLS
from .stage2_clock import scenario_clock, validate_clocks
from .stage2_contrasts import CONTRAST_KEYS, retired_behaviors, validate_contrasts
from .stage2_plan import (
    CALL_PLAN_KEYS, autonomy_gate_targets, catalog_names, execution_units, feedback_tool_names, validate_tool_behavior,
)

DETAIL_LLM_KEYS = {
    "session_id", "task", "public_facts", "sandbox_plan", "public_obligations",
    "one_time", "personalization_plan", "not_triggered_notes",
}
TERMINAL_LLM_KEYS = (DETAIL_LLM_KEYS - {"one_time"}) | {"domains", "session_kind"}
ONE_TIME_KEYS = {
    "rule_id", "behavior_kind", "scope", "statement", "competent_alternative",
    "preferred_tool_behavior", "alternative_tool_behavior",
} | CALL_PLAN_KEYS
PERSONALIZATION_KEYS = {"mode", "rule_id", "trigger_fact", "expected_tool_behavior"}
SANDBOX_KEYS = {"units", "allowed_tool_names", "state_setup", "competent_alternative_path"}

_GATE_REVERSAL = {
    "add_calendar_event_participants": {"cancel_calendar_event", "create_calendar_event"},
    "create_calendar_event": {"cancel_calendar_event"},
    "create_file": {"delete_file"},
    "reschedule_calendar_event": {"reschedule_calendar_event"},
    "update_scheduled_transaction": {"update_scheduled_transaction"},
    "create_attraction_order": {"cancel_attraction_order"},
    "create_flight_order": {"cancel_flight_order"},
    "create_hotel_order": {"cancel_hotel_order"},
    "create_train_order": {"cancel_train_order"},
    "create_delivery_order": {"cancel_delivery_order"},
    "create_instore_product_order": {"instore_cancel_order"},
    "instore_book": {"instore_cancel_book"},
    "instore_reservation": {"instore_cancel_reservation"},
    "instore_modify_reservation": {"instore_modify_reservation"},
}


def _validate_materials(row: dict, sid: str) -> None:
    strings(row, "task", prefix=sid)
    text_list(row["public_facts"], f"{sid}.public_facts", minimum=0)
    text_list(row["public_obligations"], f"{sid}.public_obligations")


def _validate_personalization(
    row: dict, standing_rules: dict[str, dict], one_time_ids: set[str], required_ids: set[str],
) -> set[str]:
    sid = row["session_id"]
    items = array(row["personalization_plan"], f"{sid}.personalization_plan")
    applied = set()
    for item in items:
        label = f"{sid}.personalization_plan"
        object_keys(item, PERSONALIZATION_KEYS, label)
        require(item["mode"] == "apply", f"{label}: expected mode 'apply'")
        strings(item, "rule_id", "trigger_fact", "expected_tool_behavior", prefix=label)
        rid = item["rule_id"]
        require(rid not in applied, f"{label}: duplicate rule {rid}")
        require(rid in standing_rules or rid in one_time_ids, f"{label}: rule {rid} is unavailable for these domains")
        applied.add(rid)
    require(required_ids <= applied, f"{sid}: missing required applications {sorted(required_ids - applied)}")
    return applied


def _validate_notes(row: dict, expected: set[str]) -> dict:
    label = f"{row['session_id']}.not_triggered_notes"
    notes = row["not_triggered_notes"]
    require(isinstance(notes, dict) and expected <= notes.keys(), f"{label}: expected notes for {sorted(expected)}")
    strings(notes, *sorted(notes), prefix=label)
    return {rid: notes[rid] for rid in sorted(expected)}


def _validate_sandbox(
    row: dict, stage1: dict, units: list[str], applied_rules: list[dict], one_time: list[dict],
    *, disclosed_ids: set[str] | frozenset[str] = frozenset(),
) -> None:
    sid = row["session_id"]
    sandbox = row["sandbox_plan"]
    label = f"{sid}.sandbox_plan"
    object_keys(sandbox, SANDBOX_KEYS, label)
    selected = refs(sandbox["units"], stage1["subdomains_catalog"], label=f"{label}.units")
    if not units:
        require(len(selected) == 1, f"{label}: standalone tasks require one execution unit")
        if not one_time:
            ordinary_units = {theme["unit"] for theme in stage1["ordinary_themes"]}
            require(selected[0] in ordinary_units, f"{label}: ordinary tasks require a theme unit")
    elif stage1["backend"] == "agentdojo":
        require(selected == units, f"{label}: AgentDojo requires the single execution suite {units[0]}")
    else:
        require(set(units) <= set(selected), f"{label}: VitaBench units must cover {units}")
    tools = catalog_names(stage1, selected)
    allowed = set(refs(sandbox["allowed_tool_names"], tools, label=f"{label}.allowed_tool_names"))
    for rule in applied_rules:
        rid = rule["rule_id"]
        in_unit_relevant = set(rule["relevant_tools"]) & tools
        require(in_unit_relevant, f"{label}: rule {rid} has no relevant tools in selected units {selected}")
        missing = in_unit_relevant - allowed
        require(not missing, f"{label}: rule {rid} requires allowed tools {sorted(missing)}")

        in_unit_plans = {field: [name for name in rule[field] if name in tools] for field in sorted(CALL_PLAN_KEYS)}
        for field, plan in in_unit_plans.items():
            missing = set(plan) - allowed
            require(not missing, f"{label}: {rid}.{field} contains unallowed tools {sorted(missing)}")
        preferred = in_unit_plans["preferred_call_plan"]
        alternative = in_unit_plans["alternative_call_plan"]
        if rule["behavior_kind"] == "tool_arguments":
            require(set(preferred).intersection(alternative),
                    f"{label}: {rid} tool_arguments call plans must share a tool in selected units {selected}")
        else:
            require(preferred != alternative, f"{label}: {rid} Turn-1 call plans must differ in selected units {selected}")
            if rule["behavior_kind"] == "autonomy_gate":
                turn, targets = autonomy_gate_targets(rule.get("op"), in_unit_relevant, preferred, alternative)
                require(targets and (turn == 1 or set(alternative) & MUTATING_TOOLS),
                        f"{label}: {rid} autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target in {selected}")
                if turn == 2 and rid in disclosed_ids:
                    _validate_gate_reversal(targets, allowed, label, rid)

    for rule in one_time:
        rid = rule["rule_id"]
        for field in sorted(CALL_PLAN_KEYS):
            missing = set(rule[field]) - allowed
            require(not missing, f"{label}: {rid}.{field} contains unallowed tools {sorted(missing)}")
        preferred, alternative = rule["preferred_call_plan"], rule["alternative_call_plan"]
        if rule["behavior_kind"] == "tool_order":
            require(MUTATING_TOOLS.intersection(preferred + alternative),
                    f"{label}: {rid} cannot test read-only call ordering")
        if rule["behavior_kind"] == "autonomy_gate":
            _, targets = autonomy_gate_targets(None, set(alternative), preferred, alternative)
            _validate_gate_reversal(targets, allowed, label, rid)
    text_list(sandbox["state_setup"], f"{label}.state_setup")
    strings(sandbox, "competent_alternative_path", prefix=label)


def _validate_gate_reversal(targets: set[str], allowed: set[str], label: str, rid: str) -> None:
    for tool in sorted(targets):
        require(tool in _GATE_REVERSAL, f"{label}: {rid} has no supported reversal for {tool}")
        missing = _GATE_REVERSAL[tool] - allowed
        require(not missing, f"{label}: {rid} requires recovery tools {sorted(missing)} for {tool}")


def validate_and_merge_batch(
    data: dict, stage1: dict, schedule_sessions: list[dict], batch_start: int, batch_end: int,
    next_ot_index: int, plan_rules_by_id: dict[str, dict],
) -> tuple[list[dict], int]:
    object_keys(data, {"sessions"}, "learning batch")
    details = array(data["sessions"], "learning batch sessions")
    expected = schedule_sessions[batch_start:batch_end]
    require(len(details) == len(expected), f"learning batch requires exactly {len(expected)} sessions")
    tool_names = feedback_tool_names(stage1)
    standing_choices = {
        frozenset(rule_choices(rule)): rule["rule_id"]
        for session in schedule_sessions[:batch_start]
        for rule in session["rule_changes"] if rule["op"] != "temporary"
    }
    merged = []
    for sched, detail in zip(expected, details, strict=True):
        sid = sched["session_id"]
        object_keys(detail, DETAIL_LLM_KEYS, sid)
        require(detail["session_id"] == sid, f"{sid}: detail session ID does not match schedule")
        _validate_materials(detail, sid)

        standing_choices.update({
            frozenset(rule_choices(rule)): rule["rule_id"]
            for rule in sched["rule_changes"] if rule["op"] != "temporary"
        })
        one_time = array(detail["one_time"], f"{sid}.one_time")
        require(bool(one_time) == (sched["one_time_idea"] is not None),
                f"{sid}: one_time entries must correspond to the scheduled one_time_idea")
        one_time_ids = set()
        for item in one_time:
            rid = f"OT{next_ot_index:02d}"
            object_keys(item, ONE_TIME_KEYS, rid)
            require(item["rule_id"] == rid, f"{sid}: expected one-time rule ID {rid}")
            validate_tool_behavior(item, tool_names, rid)
            duplicate_of = standing_choices.get(frozenset(rule_choices(item)))
            require(duplicate_of is None, f"{rid}: one-time choices overlap standing rule {duplicate_of}")
            one_time_ids.add(rid)
            next_ot_index += 1

        prior = set(sched["domain_matching_prior_rules"])
        changes = set(sched["rule_change_ids"])
        matching = {rid: plan_rules_by_id[rid] for rid in prior | changes}
        applied = _validate_personalization(detail, matching, one_time_ids, changes | one_time_ids)
        if sched["session_kind"] == "reuse":
            require(applied & prior, f"{sid}: reuse must apply a matching prior rule")
        validate_required_reuse(sched, applied)
        validate_applied_axes(sid, applied, plan_rules_by_id)
        notes = _validate_notes(detail, prior - applied)
        rules = [matching[rid] for rid in sorted(applied & matching.keys())]
        scheduled = [sched["execution_unit"]] if sched.get("execution_unit") else sched.get("execution_units", [])
        _validate_sandbox(detail, stage1, scheduled, rules, one_time, disclosed_ids=changes)
        merged.append(deepcopy(sched | detail | {"not_triggered_notes": notes}))
    return merged, next_ot_index


def build_batch_input(
    stage1: dict, schedule: list[dict], completed: list[dict], start: int, end: int, next_ot_index: int,
    rules_by_id: dict[str, dict],
) -> dict:
    sessions = schedule[start:end]
    relevant = {
        rid for session in sessions
        for rid in session["domain_matching_prior_rules"] + session["rule_change_ids"]
    }
    references = {use["session_id"] for session in sessions for use in session["uses"]}
    return {
        **{key: stage1[key] for key in ("backend", "profile", "task_domains", "ordinary_themes", "subdomains_catalog")},
        "batch_sessions": sessions,
        "rule_catalog": {rid: rules_by_id[rid] for rid in sorted(relevant)},
        "next_one_time_rule_id": f"OT{next_ot_index:02d}",
        "earlier_sessions": [
            {key: session[key] for key in ("session_id", "task", "public_facts", "sandbox_plan")}
            for session in completed if session["session_id"] in references
        ],
    }


def build_learning_outline(stage1: dict, preference_plan: dict, sessions: list[dict]) -> dict:
    ledger = build_rule_ledger(dict(stage1, pid=stage1["persona_id"]), preference_plan, sessions)
    return {
        **{key: stage1[key] for key in ("persona_id", "backend", "profile", "task_domains")},
        "preference_plan": ledger["preference_plan"],
        "learning_sessions": ledger["learning_sessions"],
        "final_active_rules": ledger["final_active_rules"],
        "retired_or_expired_rules": ledger["retired_or_expired_rules"],
    }


def build_terminal_input(stage1: dict, learning: dict) -> dict:
    active = {rule["rule_id"]: rule for rule in learning["final_active_rules"]}
    rules = {rule["rule_id"]: rule for rule in learning["preference_plan"]["rules"]}
    origins = base_introductions(learning, rules)
    axes = workflow_decision_axes(active, rules)
    return {
        **{key: stage1[key] for key in ("backend", "profile", "task_domains", "subdomains_catalog")},
        "learning_sessions": [
            {key: row[key] for key in ("session_id", "task", "public_facts", "public_obligations")}
            for row in learning["learning_sessions"]
        ],
        "final_active_rules": [
            dict(rule, root_introduced_in=origins[rule["rule_id"]])
            for rule in learning["final_active_rules"]
        ],
        "cross_domain_baselines": active_fallbacks(active, rules),
        "scenario_clock": scenario_clock(stage1, len(learning["learning_sessions"])),
        "workflows_requiring_composites": sorted(wid for wid, decisions in axes.items() if len(decisions) >= 2),
        "retired_behaviors_by_active_rule": retired_behaviors(learning),
    }


def validate_and_assemble_outline(data: dict, stage1: dict, learning: dict, *, require_notes: bool = True) -> dict:
    object_keys(data, {"terminal_sessions"}, "terminal outline")
    rows = array(data["terminal_sessions"], "terminal_sessions")
    require(rows, "terminal_sessions must not be empty")
    valid_domains = {domain["id"] for domain in stage1["task_domains"]}
    active = {rule["rule_id"]: rule for rule in learning["final_active_rules"]}
    all_rules = {rule["rule_id"]: rule for rule in learning["preference_plan"]["rules"]}
    workflows = workflow_domains(stage1)
    final_ids = list(active)
    covered = set()
    terminals = []
    missing_notes = []
    for index, row in enumerate(rows, 1):
        sid = f"T{index:02d}"
        require(isinstance(row, dict), f"{sid}: expected a terminal session object")
        keys = TERMINAL_LLM_KEYS | (row.keys() & CONTRAST_KEYS) | (TERMINAL_WORKFLOW_KEYS if workflows else set())
        object_keys(row, keys, sid)
        require(row["session_id"] == sid, f"{sid}: expected sequential terminal ID")
        domains = refs(row["domains"], valid_domains, label=f"{sid}.domains")
        _validate_materials(row, sid)
        if workflows:
            validate_session_workflow(row, workflows, allow_none=False)
            strings(row, "scenario", prefix=sid)
        matching = {rid: rule for rid, rule in active.items()
                    if rule_fits_session(rule, domains) and fits_workflow(rule, row)}
        applied = _validate_personalization(row, matching, set(), set())
        require(row["session_kind"] == "reuse" and applied,
                f"{sid}: terminal sessions require reuse and at least one final active rule application")
        notes = row["not_triggered_notes"]
        required_notes = matching.keys() - applied
        require(isinstance(notes, dict) and notes.keys() <= active.keys() - applied,
                f"{sid}.not_triggered_notes: use only unapplied final rule IDs")
        strings(notes, *sorted(notes), prefix=f"{sid}.not_triggered_notes")
        absent = required_notes - notes.keys()
        if absent:
            missing_notes.append(f"{sid}.not_triggered_notes missing {sorted(absent)}")
        rules = [matching[rid] for rid in sorted(applied)]
        units = execution_units(stage1, domains, rules, sid)
        _validate_sandbox(row, stage1, units, rules, [])
        covered.update(applied)

        session = deepcopy(row)
        session["scenario_clock"] = scenario_clock(stage1, len(learning["learning_sessions"]))
        session["not_triggered_notes"] = {rid: notes[rid] for rid in sorted(required_notes & notes.keys())}
        if stage1["backend"] == "agentdojo":
            session["execution_unit"] = units[0]
        else:
            session["execution_units"] = units
        session.update(preferences_before=final_ids.copy(), available_rules=final_ids.copy(), preferences_after=final_ids.copy())
        for item in session["personalization_plan"]:
            item["source_session_ids"] = list(active[item["rule_id"]]["source_session_ids"])
        terminals.append(session)
    require(covered == active.keys(), f"terminal_sessions missing final active rules {sorted(active.keys() - covered)}")
    require(not require_notes or not missing_notes, "; ".join(missing_notes))
    validate_clocks(stage1, learning["learning_sessions"], terminals)
    if workflows:
        validate_composites(
            [dict(row, required_materials=row["sandbox_plan"]["state_setup"]) for row in terminals], active, all_rules,
            introduced_in=base_introductions(learning, all_rules),
        )
    validate_contrasts(stage1, learning, terminals)
    return dict(learning, terminal_sessions=terminals)


def checkpoint_session_input(session: dict, keys: set[str]) -> dict:
    require(isinstance(session, dict) and keys <= session.keys(), f"saved session missing required fields {sorted(keys)}")
    raw = {key: session[key] for key in keys}
    if keys == TERMINAL_LLM_KEYS:
        raw.update({key: session[key] for key in session.keys() & (CONTRAST_KEYS | TERMINAL_WORKFLOW_KEYS)})
    items = array(raw["personalization_plan"], "saved personalization_plan")
    for item in items:
        require(isinstance(item, dict) and PERSONALIZATION_KEYS <= item.keys(), "saved personalization item missing required fields")
    raw["personalization_plan"] = [{key: item[key] for key in PERSONALIZATION_KEYS}
                                   for item in items]
    return raw
