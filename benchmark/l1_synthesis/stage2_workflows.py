from itertools import combinations

from benchmark.data import require


RULE_WORKFLOW_KEYS = {"workflow_ids", "fallback_rule_id"}
SESSION_WORKFLOW_KEYS = {"workflow_id", "required_reuse_ids"}
TERMINAL_WORKFLOW_KEYS = {"workflow_id", "scenario"}


def workflow_domains(stage1: dict) -> dict[str, str]:
    return {
        workflow["workflow_id"]: domain["id"]
        for domain in stage1["task_domains"]
        for workflow in domain.get("core_workflows", ())
    }


def validate_rule_workflows(rule: dict, workflows: dict, active: dict) -> None:
    rid = rule["rule_id"]
    workflow_ids = rule["workflow_ids"]
    domains = rule["domains"]
    eligible = domains[-1:] if rule["domain_scope"] == "cross_domain_trigger" else domains
    require(isinstance(workflow_ids, list) and 1 <= len(workflow_ids) <= 2
            and all(isinstance(wid, str) and workflows.get(wid) in eligible for wid in workflow_ids)
            and len(set(workflow_ids)) == len(workflow_ids), f"{rid}: invalid workflow_ids")
    require({workflows[wid] for wid in workflow_ids} == set(eligible),
            f"{rid}: workflows must cover the domains where the deliverable is produced")
    target = rule["target_rule_id"]
    if target in active:
        target_workflows = set(active[target]["workflow_ids"])
        if rule["op"] == "replace":
            require(set(workflow_ids) == target_workflows, f"{rid}: replace must preserve target workflows")
        else:
            require(set(workflow_ids) <= target_workflows, f"{rid}: temporary must use target workflows")
    fallback = rule["fallback_rule_id"]
    if fallback is not None:
        require(rule["domain_scope"] == "cross_domain_trigger" and isinstance(fallback, str) and fallback in active
                and active[fallback]["domain_scope"] != "cross_domain_trigger"
                and set(workflow_ids) <= set(active[fallback]["workflow_ids"]),
                f"{rid}: fallback_rule_id must name an active baseline on the same workflow")


def validate_session_workflow(row: dict, workflows: dict, *, allow_none: bool) -> None:
    wid = row["workflow_id"]
    require((wid is None and allow_none)
            or (isinstance(wid, str) and workflows.get(wid) in row["domains"]),
            f"{row['session_id']}: workflow_id must be a core workflow in the session domains")


def rule_fits_session(rule: dict, session_domains: set[str] | list[str]) -> bool:
    doms = set(session_domains)
    scope = rule["domain_scope"]
    rule_domains = rule["domains"]
    if scope == "single_domain":
        return len(rule_domains) == 1 and rule_domains[0] in doms
    if scope == "shared_across_domains":
        return bool(set(rule_domains) & doms)
    if scope == "cross_domain_trigger":
        return len(rule_domains) == 2 and set(rule_domains) <= doms
    raise ValueError(f"unknown domain_scope: {scope}")


def fits_workflow(rule: dict, row: dict) -> bool:
    return "workflow_ids" not in rule or row.get("workflow_id") in rule["workflow_ids"]


def validate_required_reuse(row: dict, applied: set[str]) -> None:
    required = set(row.get("required_reuse_ids", ())) | row.get("restoration_sources", {}).keys()
    require(required <= applied, f"{row['session_id']}: must apply scheduled reuse or restoration {sorted(required - applied)}")


def material_ancestors(sessions: list[dict]) -> dict[str, set[str]]:
    ancestors = {}
    for row in sessions:
        sid = row["session_id"]
        ancestors[sid] = {sid}.union(*(ancestors[use["session_id"]] for use in row["uses"]))
    return ancestors


def disjoint_sources(session_ids: list[str], ancestors: dict[str, set[str]]) -> bool:
    return any(ancestors[left].isdisjoint(ancestors[right]) for left, right in combinations(session_ids, 2))


def validate_independent_applications(rule_ids, sessions: list[dict], applications: dict) -> None:
    ancestors = material_ancestors(sessions)
    missing = [rid for rid in rule_ids if not disjoint_sources(applications.get(rid, []), ancestors)]
    require(not missing, f"rules need two learning sessions with disjoint uses ancestor closures: {missing}")


def base_rule_id(rule: dict, rules: dict) -> str:
    rid = rule["rule_id"]
    while rules[rid]["op"] in {"replace", "temporary"}:
        rid = rules[rid]["target_rule_id"]
    return rid


def decision_axis(rid: str, rules: dict) -> str:
    rule = rules[rid]
    root = base_rule_id(rule, rules)
    fallback = rule.get("fallback_rule_id") or rules[root].get("fallback_rule_id")
    return base_rule_id(rules[fallback], rules) if fallback is not None else root


def validate_applied_axes(sid: str, applied: set[str], rules: dict) -> None:
    axes = [decision_axis(rid, rules) for rid in applied & rules.keys()]
    require(len(axes) == len(set(axes)), f"{sid}: multiple rules apply on the same decision axis")


def fallback_rule_id(rule: dict, active: dict, rules: dict) -> str | None:
    fallback = rule.get("fallback_rule_id")
    if fallback is None:
        return None
    baseline = base_rule_id(rules[fallback], rules)
    return next((rid for rid, item in active.items() if base_rule_id(item, rules) == baseline), None)


def workflow_decision_axes(active: dict, rules: dict) -> dict[str, set[str]]:
    axes: dict[str, set[str]] = {}
    for rid, rule in active.items():
        for wid in rule.get("workflow_ids", ()):
            axes.setdefault(wid, set()).add(decision_axis(rid, rules))
    return axes


def validate_domain_workflow_axes(stage1: dict, active: dict, rules: dict) -> dict[str, set[str]]:
    axes = workflow_decision_axes(active, rules)
    for domain in stage1["task_domains"]:
        workflows = [entry["workflow_id"] for entry in domain["core_workflows"]]
        for wid in workflows:
            require(wid in axes, f"{wid}: core workflow has no final-active decision axis")
        require(any(len(axes[wid]) >= 2 for wid in workflows),
                f"{domain['id']}: one core workflow must have two compatible final-active decision axes")
    return axes


def validate_workflow_progression(stage1: dict, schedule_sessions: list[dict], active: dict, rules: dict) -> None:
    axes = workflow_decision_axes(active, rules)
    first_session = {}
    workflow_introduced_axes: dict[str, set[str]] = {}
    workflow_visits: dict[str, int] = {}
    multi_axis_reuse_opportunities: set[str] = set()
    multi_axis_reuse_seen: set[str] = set()
    for row in schedule_sessions:
        wid = row["workflow_id"]
        for rid in row["rule_change_ids"]:
            axis = base_rule_id(rules[rid], rules)
            if axis not in first_session:
                first_session[axis] = row["session_id"]
                if wid is not None:
                    workflow_introduced_axes.setdefault(wid, set()).add(axis)
        kind = row["session_kind"]
        if kind not in {"teach_or_evolve", "reuse"}:
            continue
        workflow_visits[wid] = workflow_visits.get(wid, 0) + 1
        changed_axes = {decision_axis(rid, rules) for rid in row["rule_change_ids"]}
        prior_axes = {
            decision_axis(rid, rules)
            for rid in row["domain_matching_prior_rules"]
            if rules[rid]["domain_scope"] != "cross_domain_trigger"
        } - changed_axes
        reused_standing_axes = {
            decision_axis(rid, rules)
            for rid in row["required_reuse_ids"]
            if rules[rid]["domain_scope"] != "cross_domain_trigger"
        } - changed_axes
        reused_axes = {decision_axis(rid, rules) for rid in row["required_reuse_ids"]} - changed_axes
        if kind == "teach_or_evolve" and prior_axes:
            require(
                bool(reused_standing_axes & prior_axes) or not (prior_axes - reused_axes),
                f"{row['session_id']}: required_reuse_ids must carry a compatible prior decision axis on {wid}",
            )
        elif kind == "reuse" and len(prior_axes) >= 2:
            multi_axis_reuse_opportunities.add(wid)
            if len(reused_axes & prior_axes) >= 2:
                multi_axis_reuse_seen.add(wid)
    missing_reuse = sorted(multi_axis_reuse_opportunities - multi_axis_reuse_seen)
    require(not missing_reuse,
            f"learning_sessions: workflows with >=2 prior standing axes need a multi-axis reuse session: {missing_reuse}")
    for domain in stage1["task_domains"]:
        workflows = [entry["workflow_id"] for entry in domain["core_workflows"]]
        for wid in workflows:
            require(workflow_visits.get(wid, 0) >= 1, f"{wid}: core workflow has no learning sessions")
        require(any(
            len(axes[wid]) >= 2
            and workflow_visits.get(wid, 0) >= 2
            and bool(axes[wid] & workflow_introduced_axes.get(wid, set()))
            and len({first_session[axis] for axis in axes[wid]}) >= 2
            for wid in workflows
        ), f"{domain['id']}: one core workflow must span >=2 learning sessions, introduce an axis on that workflow, and span >=2 introduction sessions")


def base_introductions(learning_outline: dict, rules: dict) -> dict[str, str]:
    by_rule = {
        rule["rule_id"]: rule["introduced_in"]
        for group in ("final_active_rules", "retired_or_expired_rules")
        for rule in learning_outline[group]
        if rule["rule_id"] in rules
    }
    return {
        rid: by_rule[base_rule_id(rule, rules)]
        for rid, rule in rules.items()
        if base_rule_id(rule, rules) in by_rule
    }


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_composites(
    sessions: list[dict], active: dict, rules: dict, *,
    introduced_in: dict[str, str] | None = None, enforce_multi_axis_merge: bool | None = None,
) -> None:
    if enforce_multi_axis_merge is None:
        enforce_multi_axis_merge = introduced_in is not None

    def origin(rid: str) -> str:
        assert introduced_in is not None
        return introduced_in.get(base_rule_id(rules[rid], rules), introduced_in[rid])

    seen = set()
    composites = set()
    cross_session_composites = set()
    paired = set()
    if enforce_multi_axis_merge:
        for row in sessions:
            for control in row.get("cross_domain_controls", {}).values():
                paired.add(row["session_id"])
                partner = control.get("trigger_session_id") or control.get("triggered_session_id")
                if partner is not None:
                    paired.add(partner)
    for row in sessions:
        wid = row["workflow_id"]
        for field, value in (
            ("scenario", _normalized(row["scenario"])),
            ("task", _normalized(row["task"])),
            ("required_materials", frozenset(map(_normalized, row["required_materials"]))),
        ):
            key = wid, field, value
            require(key not in seen, f"{row['session_id']}: reuse of {field} on workflow {wid}")
            seen.add(key)
        applied = {item["rule_id"] for item in row["personalization_plan"]}
        validate_applied_axes(row["session_id"], applied, rules)
        if len(applied) >= 2:
            composites.add(wid)
            if introduced_in is not None and len({origin(rid) for rid in applied}) >= 2:
                cross_session_composites.add(wid)
        elif enforce_multi_axis_merge and row["session_id"] not in paired:
            standing_axes = {
                decision_axis(rid, rules) for rid, rule in active.items()
                if rule["domain_scope"] != "cross_domain_trigger"
                and fits_workflow(rule, row) and rule_fits_session(rule, row["domains"])
            }
            require(len(standing_axes) < 2,
                    f"{row['session_id']}: missing composite terminal on {wid}; combine compatible decisions")
    for wid, axes in workflow_decision_axes(active, rules).items():
        if len(axes) < 2:
            continue
        require(wid in composites, f"terminal_sessions: missing composite terminal on {wid}")
        if introduced_in is not None:
            sources = {origin(rid) for rid, rule in active.items() if wid in rule["workflow_ids"]}
            require(len(sources) < 2 or wid in cross_session_composites,
                    f"{wid}: a composite terminal must apply rules introduced in different learning sessions")


def active_fallbacks(active: dict, rules: dict) -> dict[str, str]:
    return {
        rid: baseline for rid, rule in active.items()
        if rule["domain_scope"] == "cross_domain_trigger" and (baseline := fallback_rule_id(rule, active, rules)) is not None
    }


def formalize_cross_domain_controls(sessions: list[dict], active: dict, rules: dict) -> None:
    baselines = active_fallbacks(active, rules)
    by_id = {row["session_id"]: row for row in sessions}
    covered = set()
    for row in sessions:
        sid = row["session_id"]
        applied = {item["rule_id"] for item in row["personalization_plan"]}
        for rid, control in row["cross_domain_controls"].items():
            label = f"{sid}.cross_domain_controls[{rid}]"
            require(rid in baselines, f"{label}: cross-domain control requires an active baseline")
            require(baselines[rid] in applied and rid not in applied, f"{label}: control must apply baseline {baselines[rid]}")
            require(active[rid]["domains"][1] in row["domains"] and fits_workflow(active[rid], row),
                    f"{label}: control must use the target workflow")
            keys = {"trigger_session_id", "missing_trigger", "expected_choice"}
            require(isinstance(control, dict) and control.keys() == keys
                    and all(isinstance(value, str) and value.strip() for value in control.values()),
                    f"{label}: expected fields {sorted(keys)}")
            trigger_sid = control["trigger_session_id"]
            trigger = by_id.get(trigger_sid)
            require(trigger is not None and trigger.get("workflow_id") == row.get("workflow_id")
                    and any(item["rule_id"] == rid for item in trigger["personalization_plan"]),
                    f"{label}: paired session must apply {rid} on the same workflow")
            covered.add(rid)
    require(covered == baselines.keys(), f"terminal_sessions: missing cross-domain controls for {sorted(baselines.keys() - covered)}")
