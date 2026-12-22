"""Validate the longitudinal rule plan and resolve the learning schedule's tool environments."""

from collections import Counter
from collections.abc import Iterable, Sequence

from benchmark.data import require
from benchmark.l1_synthesis import stage2_plan as l1_plan
from benchmark.l1_synthesis.stage2_plan import (
    SCHEDULE_LLM_KEYS, array, refs, require_distinct_choices, strings,
)
from benchmark.l1_synthesis.stage2_workflows import (
    RULE_WORKFLOW_KEYS, SESSION_WORKFLOW_KEYS, workflow_domains,
)
from eval.simulator import _L3_FORBIDDEN_FEEDBACK_RE

from ._validation import object_keys, text_list
from .seeds import FORBIDDEN_PUBLIC_TOOLS, MUTATING_TOOLS, TOOL_SUPPORTED_YEARS
from .stage2_clock import scenario_clock

BEHAVIOR_KINDS = (
    "autonomy_gate", "tool_order", "channel_or_tool_choice", "tool_arguments", "post_action_sync",
)
CALL_PLAN_KEYS = {"preferred_call_plan", "alternative_call_plan"}
RULE_KEYS = l1_plan.RULE_KEYS | {
    "behavior_kind", "relevant_tools", "preferred_tool_behavior", "alternative_tool_behavior",
} | CALL_PLAN_KEYS


def catalog_names(stage1: dict, units: Iterable[str]) -> set[str]:
    return {tool["name"] for unit in units for tool in stage1["subdomains_catalog"][unit]["tools"]}


def feedback_tool_names(stage1: dict) -> set[str]:
    return catalog_names(stage1, stage1["subdomains_catalog"]) | FORBIDDEN_PUBLIC_TOOLS | set(TOOL_SUPPORTED_YEARS)


def validate_user_facing_text(text: str, tool_names: Iterable[str], label: str = "feedback") -> None:
    require(isinstance(text, str) and text.strip(), f"{label}: expected non-empty text")
    require(not any(char in text for char in "{}[]"), f"{label}: feedback cannot contain braces or brackets")
    match = _L3_FORBIDDEN_FEEDBACK_RE.search(text)
    if match:
        raise ValueError(f"{label}: feedback cannot contain internal field {match.group(0)!r}")
    folded = text.casefold()
    for name in sorted(tool_names):
        require("_" not in name or name.casefold() not in folded,
                f"{label}: feedback cannot contain raw tool name {name!r}")


def autonomy_gate_targets(
    op: str | None, scope_tools: set[str], preferred: Sequence[str], alternative: Sequence[str],
) -> tuple[int, set[str]]:
    writes = scope_tools & MUTATING_TOOLS
    preferred_counts, alternative_counts = Counter(preferred), Counter(alternative)
    deferred = (writes - set(preferred)) or (writes & (alternative_counts - preferred_counts).keys())
    if op in {"replace", "temporary"} and not deferred:
        immediate = writes & (preferred_counts - alternative_counts).keys()
        if immediate:
            return 1, immediate
    return 2, deferred


def validate_tool_behavior(rule: dict, tool_names: set[str], label: str) -> None:
    require(rule["behavior_kind"] in BEHAVIOR_KINDS, f"{label}: invalid behavior_kind {rule['behavior_kind']!r}")
    strings(rule, "scope", "statement", "competent_alternative",
            "preferred_tool_behavior", "alternative_tool_behavior", prefix=label)
    require_distinct_choices(rule, label)
    preferred, alternative = (
        " ".join(rule[key].casefold().split()) for key in ("preferred_tool_behavior", "alternative_tool_behavior")
    )
    require(preferred != alternative, f"{label}: preferred_tool_behavior and alternative_tool_behavior must differ")
    preferred_plan = text_list(rule["preferred_call_plan"], f"{label}.preferred_call_plan", minimum=0)
    alternative_plan = text_list(rule["alternative_call_plan"], f"{label}.alternative_call_plan", minimum=0)
    if rule["behavior_kind"] == "tool_arguments":
        require(set(preferred_plan).intersection(alternative_plan),
                f"{label}: tool_arguments call plans must share the tool whose arguments change")
    else:
        require(preferred_plan != alternative_plan, f"{label}: Turn-1 call plans must differ")
        if rule["behavior_kind"] == "autonomy_gate":
            relevant = set(text_list(rule.get("relevant_tools", []), f"{label}.relevant_tools", minimum=0))
            scope_tools = relevant or set(alternative_plan)
            turn, targets = autonomy_gate_targets(rule.get("op"), scope_tools, preferred_plan, alternative_plan)
            require(targets and (turn == 1 or set(alternative_plan) & MUTATING_TOOLS),
                    f"{label}: autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target")
    for field in ("scope", "statement"):
        validate_user_facing_text(rule[field], tool_names, f"{label}.{field}")
    if rule.get("trigger_condition") is not None:
        validate_user_facing_text(rule["trigger_condition"], tool_names, f"{label}.trigger_condition")


def validate_preference_plan(data: dict, stage1: dict) -> dict:
    object_keys(data, {"rules"}, "preference_plan")
    rules = array(data["rules"], "rules")
    shared_keys = l1_plan.RULE_KEYS | (RULE_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    keys = RULE_KEYS | shared_keys
    projected = []
    for index, rule in enumerate(rules, 1):
        object_keys(rule, keys, f"R{index:02d}")
        projected.append({key: rule[key] for key in shared_keys})
    l1_plan.validate_preference_plan({"rules": projected}, stage1)

    domains = {domain["id"]: domain for domain in stage1["task_domains"]}
    require(
        len(domains) < 2 or any(rule["domain_scope"] in {"shared_across_domains", "cross_domain_trigger"} for rule in rules),
        "preference_plan requires a cross-domain rule for multiple task domains",
    )
    tool_names = feedback_tool_names(stage1)
    for rule in rules:
        rid = rule["rule_id"]
        validate_tool_behavior(rule, tool_names, rid)
        domain_tools = [set(domains[did]["candidate_tools"]) for did in rule["domains"]]
        if stage1["backend"] == "agentdojo":
            if rule["domain_scope"] == "cross_domain_trigger":
                permitted = domain_tools[-1]
            else:
                permitted = set.intersection(*domain_tools)
        else:
            permitted = set.union(*domain_tools)
        refs(rule["relevant_tools"], permitted - FORBIDDEN_PUBLIC_TOOLS, label=f"{rid}.relevant_tools")
        for field in sorted(CALL_PLAN_KEYS):
            require(set(rule[field]) <= permitted, f"{rid}.{field}: tools must be in the rule's candidate tools")
        require(set(rule["preferred_call_plan"]) <= set(rule["relevant_tools"]),
                f"{rid}.relevant_tools must include the preferred call plan's tools")
    return data


def execution_units(stage1: dict, domains: list[str], rules: Iterable[dict], label: str) -> list[str]:
    units_by_domain = {domain["id"]: domain["unit"] for domain in stage1["task_domains"]}
    units = list(dict.fromkeys(units_by_domain[did] for did in domains))
    if stage1["backend"] != "agentdojo" or len(units) <= 1:
        return units
    targets = {
        units_by_domain[rule["domains"][1]]
        for rule in rules
        if rule["domain_scope"] == "cross_domain_trigger" and set(rule["domains"]) == set(domains)
    }
    require(
        len(targets) == 1,
        f"{label}: AgentDojo requires one suite or cross_domain_trigger rules with one target suite",
    )
    return list(targets)


def validate_and_enrich_schedule(data: dict, stage1: dict, preference_plan: dict) -> dict:
    schedule = l1_plan.validate_l1_schedule(data, stage1, preference_plan)
    by_id = {rule["rule_id"]: rule for rule in preference_plan["rules"]}
    covered = {did for row in schedule["learning_sessions"] for did in row["domains"]}
    missing = {domain["id"] for domain in stage1["task_domains"]} - covered
    require(not missing, f"learning_sessions missing task domains {sorted(missing)}")
    for index, row in enumerate(schedule["learning_sessions"]):
        row["scenario_clock"] = scenario_clock(stage1, index)
        sid = row["session_id"]
        domains = row["domains"]
        kind = row["session_kind"]
        require(domains or kind in {"ordinary", "one_time_only"}, f"{sid}: {kind} requires task domains")
        matching_rules = [by_id[rid] for rid in row["domain_matching_prior_rules"]]
        applied = row["rule_changes"] + [by_id[rid] for rid in row.get("required_reuse_ids", ())]
        cross = [rule for rule in applied if rule["domain_scope"] == "cross_domain_trigger"]
        ordered_prior = [
            rule for rule in matching_rules
            if rule["domain_scope"] == "cross_domain_trigger" and rule["domains"] == domains
        ]
        units = execution_units(stage1, domains, cross or ordered_prior or matching_rules, sid)
        tools = catalog_names(stage1, units)
        if stage1["backend"] == "agentdojo":
            row["execution_unit"] = units[0] if units else None
            for rule in applied:
                require(set(rule["relevant_tools"]) <= tools,
                        f"{sid}: rule {rule['rule_id']} needs tools outside suite {units[0]}")
            if kind == "reuse" and not applied:
                require(any(set(rule["relevant_tools"]) <= tools for rule in matching_rules),
                        f"{sid}: reuse has no applicable rules executable in suite {units[0]}")
        else:
            row["execution_units"] = units
            for rule in applied:
                if rule["domain_scope"] == "shared_across_domains" and rule["behavior_kind"] != "post_action_sync":
                    require(bool(set(rule["relevant_tools"]) & tools),
                            f"{sid}: rule {rule['rule_id']} has no relevant tools in execution units {units}")
                else:
                    require(set(rule["relevant_tools"]) <= tools,
                            f"{sid}: rule {rule['rule_id']} needs tools outside execution units {units}")
    return schedule


def schedule_input(session: dict, stage1: dict) -> dict:
    keys = SCHEDULE_LLM_KEYS | (SESSION_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    require(isinstance(session, dict) and keys <= session.keys(), "saved learning session missing schedule fields")
    return {key: session[key] for key in keys}


def validate_schedule_checkpoint(data: dict, stage1: dict, preference_plan: dict) -> dict:
    object_keys(data, {"learning_sessions"}, "saved learning_schedule")
    raw = [schedule_input(row, stage1) for row in array(data["learning_sessions"], "learning_sessions")]
    computed = validate_and_enrich_schedule({"learning_sessions": raw}, stage1, preference_plan)
    require(data == computed, "saved learning_schedule does not match the rule state and execution units")
    return computed
