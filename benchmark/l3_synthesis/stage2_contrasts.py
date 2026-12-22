"""Connect independent terminal tasks to the behavior differences they test."""

from graphlib import TopologicalSorter

from benchmark.data import require
from benchmark.l1_synthesis.stage2_plan import strings
from benchmark.l1_synthesis.stage2_workflows import active_fallbacks

from ._validation import object_keys
from .stage2_plan import catalog_names

CONTRAST_KEYS = {"retired_rule_outcomes", "cross_domain_controls"}


def retired_behaviors(learning: dict) -> dict[str, list[dict]]:
    active_ids = {rule["rule_id"] for rule in learning["final_active_rules"]}
    retired = learning.get("retired_or_expired_rules", [])
    replacements = {r["rule_id"]: r["replaced_by"] for r in retired if r["status"] == "replaced"}
    sessions = {row["session_id"]: row for row in learning.get("learning_sessions", [])}
    by_active: dict[str, list[dict]] = {}
    for rule in retired:
        if rule["status"] == "expired_one_time":
            continue
        rid = rule["rule_id"]
        current = rule["target_rule_id"] if rule["status"] == "expired_temporary" else rid
        while current in replacements:
            current = replacements[current]
        require(current in active_ids, f"{rid}: missing final rule for retired behavior")
        introduced = sessions[rule["introduced_in"]]
        behavior = next(item["expected_tool_behavior"] for item in introduced["personalization_plan"]
                        if item["rule_id"] == rid)
        by_active.setdefault(current, []).append({
            **{key: rule[key] for key in ("rule_id", "status", "statement", "preferred_tool_behavior",
                                          "preferred_call_plan")},
            "expected_tool_behavior": behavior,
        })
    return by_active


def validate_contrasts(stage1: dict, learning: dict, sessions: list[dict]) -> None:
    active = {rule["rule_id"]: rule for rule in learning["final_active_rules"]}
    all_rules = {rule["rule_id"]: rule for rule in learning["preference_plan"]["rules"]}
    retired = {old["rule_id"]: rid for rid, olds in retired_behaviors(learning).items() for old in olds}
    baselines = active_fallbacks(active, all_rules)
    by_id = {row["session_id"]: row for row in sessions}
    applies = {sid: {item["rule_id"] for item in row["personalization_plan"]} for sid, row in by_id.items()}
    units = {domain["id"]: domain["unit"] for domain in stage1["task_domains"]}
    compared = set()
    controlled = set()
    dependencies = TopologicalSorter()
    for sid, row in by_id.items():
        if "retired_rule_outcomes" in row:
            outcomes = row["retired_rule_outcomes"]
            require(isinstance(outcomes, dict) and outcomes, f"{sid}: retired_rule_outcomes must be a non-empty object")
            for old, outcome in outcomes.items():
                label = f"{sid}.retired_rule_outcomes.{old}"
                require(old in retired and retired[old] in applies[sid], f"{label}: apply its current rule in the same task")
                object_keys(outcome, {"old_tool_outcome", "current_tool_outcome"}, label)
                strings(outcome, "old_tool_outcome", "current_tool_outcome", prefix=label)
                old_result, current_result = (outcome[key].strip().casefold() for key in (
                    "old_tool_outcome", "current_tool_outcome",
                ))
                require(old_result != current_result, f"{label}: old and current tool outcomes must differ")
                compared.add(old)

        if "cross_domain_controls" not in row:
            continue
        controls = row["cross_domain_controls"]
        require(isinstance(controls, dict) and controls, f"{sid}: cross_domain_controls must be a non-empty object")
        for rid, control in controls.items():
            label = f"{sid}.cross_domain_controls.{rid}"
            require(rid in baselines, f"{label}: control requires a cross-domain rule with an active fallback")
            require(rid not in applies[sid] and baselines[rid] in applies[sid],
                    f"{label}: control must apply baseline {baselines[rid]} with {rid} untriggered")
            rule = active[rid]
            keys = {"triggered_session_id", "decision_tool", "decision", "absent_trigger_fact"}
            object_keys(control, keys, label)
            strings(control, "triggered_session_id", "decision_tool", "decision", "absent_trigger_fact", prefix=label)
            partner = control["triggered_session_id"]
            require(partner in by_id and rid in applies[partner], f"{label}: partner must apply {rid}")
            require(row.get("workflow_id") == by_id[partner].get("workflow_id"),
                    f"{label}: partner must use the same workflow")
            dependencies.add(sid, partner)
            target = rule["domains"][-1]
            require(target in row["domains"], f"{label}: control must exercise target domain {target}")
            if stage1["backend"] == "agentdojo":
                require(row["domains"] == [target], f"{label}: control must use the single target suite for {target}")
                decision_units = {units[target]}
            else:
                decision_units = set(row["sandbox_plan"]["units"]) & set(by_id[partner]["sandbox_plan"]["units"])
            decision_tool = control["decision_tool"]
            require(decision_tool in set(rule["relevant_tools"]) & catalog_names(stage1, decision_units),
                    f"{label}: decision_tool must be relevant to {rid} in the shared execution environment")
            require(all(decision_tool in case["sandbox_plan"]["allowed_tool_names"] for case in (row, by_id[partner])),
                    f"{label}: both tasks must provide the same decision_tool {decision_tool}")
            controlled.add(rid)
    require(compared == retired.keys(), f"terminal_sessions missing retired behavior comparisons {sorted(retired.keys() - compared)}")
    require(controlled == baselines.keys(), f"terminal_sessions missing cross-domain controls {sorted(baselines.keys() - controlled)}")
    dependencies.prepare()
