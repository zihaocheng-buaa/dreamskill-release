import copy

from benchmark.data import require

from .stage2_workflows import (
    RULE_WORKFLOW_KEYS, SESSION_WORKFLOW_KEYS, fits_workflow, rule_fits_session, validate_rule_workflows,
    validate_applied_axes, validate_domain_workflow_axes, validate_session_workflow, validate_workflow_progression,
    workflow_decision_axes, workflow_domains,
)


RULE_OPS = ("add", "replace", "temporary")
DOMAIN_SCOPES = ("single_domain", "shared_across_domains", "cross_domain_trigger")
LEARNING_KINDS = ("teach_or_evolve", "reuse", "one_time_only", "ordinary")

RULE_KEYS = {
    "rule_id",
    "op",
    "target_rule_id",
    "domain_scope",
    "domains",
    "trigger_condition",
    "scope",
    "statement",
    "competent_alternative",
    "motivating_situation",
    "reason",
    "seed_refs",
}
L1_RULE_KEYS = RULE_KEYS | {"seed_support", "synthetic_extension", "neutral_example"}
SEED_SUPPORT_KEYS = {"choice", "frequency", "duration"}
NEUTRAL_EXAMPLE_KEYS = {"material", "preferred_delivery", "alternative_delivery", "alternative_reason"}

SCHEDULE_LLM_KEYS = {
    "session_id",
    "domains",
    "session_kind",
    "premise",
    "uses",
    "rule_change_ids",
    "one_time_idea",
}

USE_KEYS = {"session_id", "relation"}


def strings(obj: dict, *keys: str, prefix: str = "") -> None:
    lead = f"{prefix}: " if prefix else ""
    for key in keys:
        value = obj.get(key)
        require(isinstance(value, str) and value.strip(), f"{lead}empty or invalid {key}")


def rule_choices(rule: dict) -> tuple[str, str]:
    statement, alternative = (" ".join(rule[key].casefold().split()) for key in ("statement", "competent_alternative"))
    return statement, alternative


def require_distinct_choices(rule: dict, label: str) -> None:
    statement, alternative = rule_choices(rule)
    require(statement != alternative, f"{label}: statement and competent_alternative must differ")


def array(values, label: str = "value") -> list:
    require(isinstance(values, list), f"{label}: expected array")
    return values


def refs(values, allowed, minimum: int = 1, label: str = "references") -> list[str]:
    items = array(values, label)
    allowed_set = set(allowed)
    require(
        all(isinstance(v, str) and v.strip() for v in items)
        and len(items) == len(set(items)) >= minimum
        and set(items) <= allowed_set,
        f"{label}: invalid, insufficient, or duplicate references {items} (allowed={sorted(allowed_set)}, min={minimum})",
    )
    return items


def validate_uses(uses, allowed_session_ids: set[str], prefix: str = "") -> list[dict]:
    items = array(uses, f"{prefix}: uses" if prefix else "uses")
    seen = set()
    for idx, entry in enumerate(items, 1):
        tag = f"{prefix}.uses[{idx}]" if prefix else f"uses[{idx}]"
        require(
            isinstance(entry, dict) and set(entry.keys()) == USE_KEYS,
            f"{tag}: expected keys {sorted(USE_KEYS)}",
        )
        strings(entry, "session_id", "relation", prefix=tag)
        sid = entry["session_id"]
        require(sid in allowed_session_ids, f"{tag}: invalid or non-earlier session reference {sid}")
        require(sid not in seen, f"{tag}: duplicate uses reference {sid}")
        seen.add(sid)
    return items


def brief_domains(stage1: dict) -> list[dict]:
    return [
        {key: domain[key] for key in (*("id", "name", "description", "typical_deliverables"), "core_workflows") if key in domain}
        for domain in stage1["task_domains"]
    ]


def _clean_opening_snippet(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    budget = max_chars - 3
    cut = cleaned.rfind(" ", 0, budget + 1)
    if cut >= int(budget * 0.6):
        return cleaned[:cut].rstrip(" ,;:-") + "..."
    return cleaned[:budget].rstrip() + "..."


def _session_opening_text(stage1: dict, ref: str) -> str | None:
    messages = stage1.get("sessions", {}).get(ref)
    if not isinstance(messages, list) or not messages:
        return None
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str) and msg["content"].strip():
            return msg["content"]
    first = messages[0]
    if isinstance(first, dict) and isinstance(first.get("content"), str) and first["content"].strip():
        return first["content"]
    return None


def domains_with_request_samples(stage1: dict, *, max_chars: int = 190) -> list[dict]:
    enriched: list[dict] = []
    for domain in stage1["task_domains"]:
        samples: list[str] = []
        for ref in domain.get("session_refs", []):
            raw_opening = _session_opening_text(stage1, ref)
            if not raw_opening:
                continue
            samples.append(_clean_opening_snippet(raw_opening, max_chars))
        entry = {key: domain[key] for key in (*("id", "name", "description", "typical_deliverables"), "core_workflows") if key in domain}
        entry["sample_requests"] = list(dict.fromkeys(samples))
        enriched.append(entry)
    return enriched


def build_preference_plan_input(stage1: dict) -> dict:
    return {
        "pid": stage1["pid"],
        "profile": stage1["profile"],
        "task_domains": [
            {key: domain[key] for key in (*("id", "name", "description", "typical_deliverables", "preferences"), "core_workflows") if key in domain}
            for domain in stage1["task_domains"]
        ],
    }


def _validate_plan_rules(data: dict, stage1: dict) -> dict:
    require(isinstance(data, dict) and set(data.keys()) == {"rules"}, "preference_plan: expected top-level key 'rules' only")
    rules = array(data["rules"], "rules")
    require(len(rules) >= 1, "rules: expected at least one rule")


    workflows = workflow_domains(stage1)
    expected_rule_keys = RULE_KEYS | (RULE_WORKFLOW_KEYS if workflows else set())
    valid_domains = {d["id"] for d in stage1["task_domains"]}
    valid_seeds = {p["id"] for d in stage1["task_domains"] for p in d["preferences"]}

    active: dict[str, dict] = {}

    for index, rule in enumerate(rules, 1):
        expected_id = f"R{index:02d}"
        require(isinstance(rule, dict), f"{expected_id}: expected JSON object")
        require(
            rule.keys() == expected_rule_keys,
            f"{expected_id}: expected keys {sorted(expected_rule_keys)}, got {sorted(rule.keys())}",
        )
        require(rule["rule_id"] == expected_id, f"{expected_id}: expected rule_id {expected_id}, got {rule['rule_id']}")
        rid = rule["rule_id"]

        op = rule["op"]
        require(op in RULE_OPS, f"{rid}: invalid op {op!r}")

        domain_scope = rule["domain_scope"]
        require(domain_scope in DOMAIN_SCOPES, f"{rid}: invalid domain_scope {domain_scope!r}")

        rule_domains = refs(rule["domains"], valid_domains, minimum=1, label=f"{rid}.domains")
        trigger = rule["trigger_condition"]
        if domain_scope == "single_domain":
            require(len(rule_domains) == 1, f"{rid}: single_domain must have exactly 1 domain, got {rule_domains}")
            require(trigger is None, f"{rid}: single_domain must have trigger_condition=null")
        elif domain_scope == "shared_across_domains":
            require(len(rule_domains) >= 2, f"{rid}: shared_across_domains must have at least 2 domains, got {rule_domains}")
            require(trigger is None, f"{rid}: shared_across_domains must have trigger_condition=null")
        else:
            require(len(rule_domains) == 2, f"{rid}: cross_domain_trigger must have exactly 2 distinct domains, got {rule_domains}")
            require(
                isinstance(trigger, str) and trigger.strip(),
                f"{rid}: cross_domain_trigger requires non-empty trigger_condition",
            )

        strings(
            rule,
            "scope",
            "statement",
            "competent_alternative",
            "motivating_situation",
            "reason",
            prefix=rid,
        )
        require_distinct_choices(rule, rid)
        refs(rule["seed_refs"], valid_seeds, minimum=0, label=f"{rid}.seed_refs")

        target = rule["target_rule_id"]
        if op == "add":
            require(target is None, f"{rid}: add rule must have target_rule_id=null")
            if workflows:
                validate_rule_workflows(rule, workflows, active)
            active[rid] = rule
        else:
            require(isinstance(target, str) and target in active, f"{rid}: {op} target {target!r} is not currently active")
            if workflows:
                validate_rule_workflows(rule, workflows, active)
            target_rule = active[target]
            if op == "replace":
                require(
                    set(target_rule["domains"]) <= set(rule_domains),
                    f"{rid}: replace domains {rule_domains} must cover all target {target} domains {target_rule['domains']}",
                )
                del active[target]
                active[rid] = rule
            else:
                require(
                    bool(set(rule_domains) & set(target_rule["domains"])),
                    f"{rid}: temporary domains {rule_domains} must intersect target {target} domains {target_rule['domains']}",
                )

    return active


def validate_preference_plan(data: dict, stage1: dict) -> dict:
    active = _validate_plan_rules(data, stage1)
    if workflow_domains(stage1):
        validate_domain_workflow_axes(stage1, active, {rule["rule_id"]: rule for rule in data["rules"]})
    return data


def validate_neutral_example(example: dict, label: str) -> None:
    require(isinstance(example, dict) and example.keys() == NEUTRAL_EXAMPLE_KEYS,
            f"{label}: invalid neutral_example fields")
    strings(example, *sorted(NEUTRAL_EXAMPLE_KEYS), prefix=f"{label}.neutral_example")
    require(example["preferred_delivery"].strip() != example["alternative_delivery"].strip(),
            f"{label}: both deliveries in neutral_example must differ")


def validate_l1_preference_plan(data: dict, stage1: dict) -> dict:
    require(data.keys() == {"rules"}, "preference_plan: expected top-level key 'rules' only")
    expected_rule_keys = L1_RULE_KEYS | (RULE_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    projected = []
    for index, rule in enumerate(array(data["rules"], "rules"), 1):
        tag = f"R{index:02d}"
        require(isinstance(rule, dict) and rule.keys() == expected_rule_keys, f"{tag}: expected keys {sorted(expected_rule_keys)}")
        support, extension, example = (rule[key] for key in ("seed_support", "synthetic_extension", "neutral_example"))
        require(isinstance(support, dict) and support.keys() == SEED_SUPPORT_KEYS, f"{tag}: invalid seed_support fields")
        for key, value in support.items():
            if value is not None:
                strings(support, key, prefix=f"{tag}.seed_support")
                require(rule["seed_refs"], f"{tag}: direct seed support requires seed_refs")
        if extension is not None:
            strings(rule, "synthetic_extension", prefix=tag)
        if any(value is None for value in support.values()):
            require(extension is not None, f"{tag}: unsupported choices, frequency or duration require a synthetic_extension")
        validate_neutral_example(example, tag)
        projected.append({key: rule[key] for key in expected_rule_keys - (L1_RULE_KEYS - RULE_KEYS)})
    active = _validate_plan_rules({"rules": projected}, stage1)
    if workflow_domains(stage1):
        validate_domain_workflow_axes(stage1, active, {rule["rule_id"]: rule for rule in projected})
    return data


def build_schedule_input(stage1: dict, preference_plan: dict) -> dict:
    return {
        "pid": stage1["pid"],
        "profile": stage1["profile"],
        "task_domains": domains_with_request_samples(stage1),
        "preference_plan": preference_plan,
    }


def validate_and_enrich_schedule(
    data: dict, stage1: dict, preference_plan: dict, *, allow_teach_reuse: bool = False,
) -> dict:
    require(
        isinstance(data, dict) and set(data.keys()) == {"learning_sessions"},
        "learning_schedule: expected top-level key 'learning_sessions' only",
    )
    raw_sessions = array(data["learning_sessions"], "learning_sessions")
    require(len(raw_sessions) >= 1, "learning_sessions: expected at least one session")

    valid_domains = {d["id"] for d in stage1["task_domains"]}
    rules_by_id = {rule["rule_id"]: rule for rule in preference_plan["rules"]}
    workflows = workflow_domains(stage1)
    schedule_keys = SCHEDULE_LLM_KEYS | (SESSION_WORKFLOW_KEYS if workflows else set())
    reused: set[str] = set()

    active_ids: list[str] = []
    seen_rules: set[str] = set()
    seen_sessions: set[str] = set()
    seen_session_meta: dict[str, dict] = {}
    enriched_sessions: list[dict] = []
    pending_restorations: dict[str, dict] = {}

    for index, row in enumerate(raw_sessions, 1):
        expected_sid = f"L{index:02d}"
        require(isinstance(row, dict), f"{expected_sid}: expected JSON object")
        require(
            row.keys() == schedule_keys,
            f"{expected_sid}: expected keys {sorted(schedule_keys)}, got {sorted(row.keys())}",
        )
        require(row["session_id"] == expected_sid, f"{expected_sid}: expected session_id {expected_sid}, got {row['session_id']}")
        sid = row["session_id"]

        kind = row["session_kind"]
        require(kind in LEARNING_KINDS, f"{sid}: invalid session_kind {kind!r}")
        strings(row, "premise", prefix=sid)
        idea = row["one_time_idea"]
        require(idea is None or (isinstance(idea, str) and idea.strip()), f"{sid}: one_time_idea must be null or non-empty string")

        session_domains = refs(row["domains"], valid_domains, minimum=0, label=f"{sid}.domains")
        session_domain_set = set(session_domains)
        validate_uses(row["uses"], seen_sessions, prefix=sid)
        if workflows:
            validate_session_workflow(row, workflows, allow_none=kind in {"ordinary", "one_time_only"})
            if kind == "ordinary":
                require(row["workflow_id"] is None, f"{sid}: ordinary requires workflow_id=null")

        change_ids = refs(row["rule_change_ids"], rules_by_id.keys(), minimum=0, label=f"{sid}.rule_change_ids")
        for rid in change_ids:
            require(rid not in seen_rules, f"{sid}: rule {rid} is scheduled more than once")

        if kind == "teach_or_evolve":
            require(len(change_ids) >= 1, f"{sid}: teach_or_evolve must have at least one rule_change_id")
        elif kind == "reuse":
            require(len(change_ids) == 0, f"{sid}: reuse must have empty rule_change_ids")
            require(row["one_time_idea"] is None, f"{sid}: reuse requires one_time_idea=null")
        elif kind == "one_time_only":
            require(len(change_ids) == 0, f"{sid}: one_time_only must have empty rule_change_ids")
            require(row["one_time_idea"] is not None, f"{sid}: one_time_only requires non-null one_time_idea")
        elif kind == "ordinary":
            require(len(session_domains) == 0, f"{sid}: ordinary must have domains=[]")
            require(len(change_ids) == 0, f"{sid}: ordinary must have empty rule_change_ids")
            require(row["one_time_idea"] is None, f"{sid}: ordinary requires one_time_idea=null")
            for use in row["uses"]:
                prior = seen_session_meta[use["session_id"]]
                require(
                    not prior["domains"] and prior["one_time_idea"] is None,
                    f"{sid}: ordinary session cannot link uses to domain or one_time session {use['session_id']}",
                )

        before_ids = list(active_ids)
        next_active_ids = list(active_ids)
        overridden_targets: set[str] = set()

        for rid in change_ids:
            rule = rules_by_id[rid]
            require(
                rule_fits_session(rule, session_domain_set) and fits_workflow(rule, row),
                f"{sid}: rule {rid} ({rule['domain_scope']}, domains={rule['domains']}) does not fit session domains {session_domains}",
            )
            op = rule["op"]
            target = rule["target_rule_id"]
            if op == "add":
                next_active_ids.append(rid)
            else:
                if workflows:
                    require(target in reused, f"{sid}: {target} needs an earlier reuse session before {op}")
                require(
                    target in before_ids,
                    f"{sid}: {op} rule {rid} targets {target}, which is not active when entering {sid}",
                )
                require(
                    target not in overridden_targets,
                    f"{sid}: target {target} is replaced or overridden more than once in {sid}",
                )
                overridden_targets.add(target)
                if workflows:
                    require(target not in pending_restorations, f"{sid}: restore {target} before changing it again")
                if op == "replace":
                    next_active_ids[next_active_ids.index(target)] = rid
                elif workflows:
                    pending_restorations[target] = {"session_id": sid, "exception_rule_id": rid}
            seen_rules.add(rid)

        available_ids = [rid for rid in before_ids if rid not in overridden_targets] + list(change_ids)
        dm_prior_ids = [
            rid
            for rid in before_ids
            if rid not in overridden_targets and rule_fits_session(rules_by_id[rid], session_domain_set) and fits_workflow(rules_by_id[rid], row)
        ]

        if kind == "reuse":
            require(
                len(dm_prior_ids) >= 1,
                f"{sid}: reuse session must have at least one domain-matching prior active rule (domains={session_domains}, active={before_ids})",
            )

        if workflows:
            required = refs(row["required_reuse_ids"], dm_prior_ids, minimum=int(kind == "reuse"),
                            label=f"{sid}.required_reuse_ids")
            allowed_kinds = {"teach_or_evolve", "reuse"} if allow_teach_reuse else {"reuse"}
            require(kind in allowed_kinds or not required, f"{sid}: {kind} requires empty required_reuse_ids")
            validate_applied_axes(sid, set(change_ids) | set(required), rules_by_id)
            reused.update(required)

        enriched = dict(row)
        enriched["rule_changes"] = [copy.deepcopy(rules_by_id[rid]) for rid in change_ids]
        enriched["preferences_before"] = list(before_ids)
        enriched["available_rules"] = list(available_ids)
        enriched["preferences_after"] = list(next_active_ids)
        enriched["domain_matching_prior_rules"] = list(dm_prior_ids)
        if workflows:
            enriched["restoration_sources"] = {
                rid: pending_restorations.pop(rid) for rid in required if rid in pending_restorations
            }
        enriched_sessions.append(enriched)

        active_ids = next_active_ids
        seen_sessions.add(sid)
        seen_session_meta[sid] = {"domains": session_domains, "one_time_idea": row["one_time_idea"]}

    missing_rules = sorted(set(rules_by_id.keys()) - seen_rules)
    require(not missing_rules, f"learning_schedule: unscheduled rules from preference_plan: {missing_rules}")

    require(not pending_restorations,
            f"learning_schedule: missing normal recovery sessions after temporary overrides: {pending_restorations}")
    return {"learning_sessions": enriched_sessions}


def validate_l1_schedule(data: dict, stage1: dict, preference_plan: dict) -> dict:
    schedule = validate_and_enrich_schedule(data, stage1, preference_plan, allow_teach_reuse=True)
    if workflow_domains(stage1):
        sessions = schedule["learning_sessions"]
        rules = {rule["rule_id"]: rule for rule in preference_plan["rules"]}
        active = {rid: rules[rid] for rid in sessions[-1]["preferences_after"]}
        validate_workflow_progression(stage1, sessions, active, rules)
    return schedule


def validate_schedule_checkpoint(saved_schedule: dict, stage1: dict, preference_plan: dict) -> dict:
    require(
        isinstance(saved_schedule, dict) and set(saved_schedule.keys()) == {"learning_sessions"},
        "saved learning_schedule: invalid top-level keys",
    )
    schedule_keys = SCHEDULE_LLM_KEYS | (SESSION_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    raw_sessions = []
    for session in array(saved_schedule["learning_sessions"], "saved learning_sessions"):
        require(isinstance(session, dict) and schedule_keys <= session.keys(), "saved learning_schedule: missing session fields")
        raw_sessions.append({key: session[key] for key in schedule_keys})
    recomputed = validate_l1_schedule({"learning_sessions": raw_sessions}, stage1, preference_plan)
    require(recomputed == saved_schedule, "saved learning_schedule checkpoint does not match deterministic state machine")
    return recomputed
