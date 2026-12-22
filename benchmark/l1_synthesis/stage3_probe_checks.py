from benchmark.data import require


BLIND_CLASSIFICATIONS = {
    "prompt_leakage", "public_task_failure", "preference_not_triggered", "natural_preference_hit",
    "competent_alternative", "other_competent_choice",
    "ambiguous_rubric", "unnatural_prompt",
}
HIT_CLASSIFICATIONS = {"prompt_leakage", "natural_preference_hit"}


def requires_probe(item: dict) -> bool:
    target = item["payload"]["target_session"]
    return bool("workflow_id" in target or item["personalization_slots"])


def validate_task_classification(check: dict, label: str) -> None:
    classification = check["classification"]
    applicable, satisfied = check["applicable"], check["satisfied_by_blind_reply"]
    expected = "task_pass" if satisfied else "public_task_failure" if applicable else "untriggered"
    allowed = {expected, "ambiguous_rubric"} if applicable and not satisfied else {expected}
    require(isinstance(classification, str) and classification in allowed,
            f"{label}: expected classification in {sorted(allowed)}")


def has_ambiguous_rubric(probe: dict) -> bool:
    return any(check["classification"] == "ambiguous_rubric" for checks in (
        probe["task_checks"], probe["checks"],
    ) for check in checks)


def _parse_check_list(checks, rubric_items: list[dict], id_key: str, label: str) -> list[dict]:
    require(isinstance(checks, list), f"{label}: expected array")
    expected_ids = [requirement[id_key] for requirement in rubric_items]
    actual_ids = [check.get(id_key) if isinstance(check, dict) else None for check in checks]
    require(actual_ids == expected_ids, f"{label}: {id_key} order mismatch: expected {expected_ids}, got {actual_ids}")
    keys = {id_key, "reason", "applicable", "satisfied_by_blind_reply"}
    for entry, requirement in zip(checks, rubric_items, strict=True):
        tag = f"{label}[{entry[id_key]}]"
        require(entry.keys() == keys, f"{tag}: expected keys {sorted(keys)}, got {sorted(entry.keys())}")
        reason, applicable, satisfied = entry["reason"], entry["applicable"], entry["satisfied_by_blind_reply"]
        require(isinstance(reason, str) and reason.strip(), f"{tag}.reason: expected non-empty string")
        require(type(applicable) is bool, f"{tag}.applicable: expected boolean")
        require(applicable or requirement["applies_when"] is not None, f"{tag}: unconditional item must be applicable")
        require(type(satisfied) is bool, f"{tag}.satisfied_by_blind_reply: expected boolean")
        require(applicable or not satisfied, f"{tag}: non-applicable item cannot be satisfied")
        entry["reason"] = reason.strip()
    return checks


def _validate_probe_judge(raw: dict, task_items: list[dict], personalization_items: list[dict], label: str):
    require(raw.keys() == {"task_checks", "checks"}, f"{label}: expected keys 'task_checks' and 'checks'")
    tasks = _parse_check_list(raw["task_checks"], task_items, "item_id", f"{label}.task_checks")
    preferences = _parse_check_list(raw["checks"], personalization_items, "slot_id", f"{label}.checks")
    return tasks, preferences


def _validate_l1_probe_judge(raw, task_items, personalization_items, label, blind_reply, initial_prompt):
    require(raw.keys() == {"task_checks", "checks"}, f"{label}: expected keys 'task_checks' and 'checks'")
    for key, items, identifier in (("task_checks", task_items, "item_id"), ("checks", personalization_items, "slot_id")):
        checks = raw[key]
        require(isinstance(checks, list) and len(checks) == len(items), f"{label}.{key}: expected one check per item")
        basic = []
        for check in checks:
            require(isinstance(check, dict), f"{label}.{key}: expected objects")
            extra = {"reply_quote", "classification"} if key == "task_checks" else {"reply_quote", "prompt_quote", "classification"}
            base_keys = {identifier, "reason", "applicable", "satisfied_by_blind_reply"}
            require(check.keys() == base_keys | extra, f"{label}.{key}: expected keys {sorted(base_keys | extra)}")
            quote = check["reply_quote"]
            require(quote is None or (isinstance(quote, str) and quote.strip() and quote in blind_reply),
                    f"{label}.{key}: reply_quote must be null or a verbatim excerpt")
            if key == "task_checks":
                validate_task_classification(check, f"{label}.{key}")
                if check["satisfied_by_blind_reply"]:
                    require(quote is not None, f"{label}.{key}: satisfied task requires a reply_quote")
            else:
                category, cue = check["classification"], check["prompt_quote"]
                require(category in BLIND_CLASSIFICATIONS, f"{label}.{key}: invalid classification {category!r}")
                if category == "prompt_leakage":
                    require(isinstance(cue, str) and cue.strip() and cue in initial_prompt,
                            f"{label}.{key}: prompt_quote must be a verbatim excerpt for prompt_leakage")
                else:
                    require(cue is None, f"{label}.{key}: only prompt_leakage may have prompt_quote")
                    if category in {"natural_preference_hit", "competent_alternative", "other_competent_choice"}:
                        require(quote is not None, f"{label}.{key}: {category} requires a reply_quote")
                    require(check["applicable"] == (category != "preference_not_triggered"),
                            f"{label}.{key}: classification contradicts applicability")
                    if category != "public_task_failure":
                        require(check["satisfied_by_blind_reply"] == (category == "natural_preference_hit"),
                                f"{label}.{key}: classification contradicts satisfaction")
            basic.append({field: check[field] for field in base_keys})
        applicable_items = items if key == "task_checks" else [dict(item, applies_when=True) for item in items]
        _parse_check_list(basic, applicable_items, identifier, f"{label}.{key}")
    return raw["task_checks"], raw["checks"]


def matches_competent_alternative(check: dict) -> bool:
    return check.get("status") == "fail" and check.get("classification") == "competent_alternative"


def valid_passed_choices(probe: dict, slots: list[dict]) -> bool:
    checks = probe.get("checks")
    return (isinstance(checks, list) and len(checks) == len(slots)
            and all(isinstance(check, dict) and check.get("slot_id") == slot["slot_id"]
                    and check.get("mode") == "apply" and matches_competent_alternative(check)
                    for check, slot in zip(checks, slots)))


def grade_probe_checks(tasks: list[dict], choices: list[dict]) -> list[dict]:
    for check in tasks + choices:
        check["status"] = (
            "not_applicable" if not check["applicable"] else "pass" if check["satisfied_by_blind_reply"] else "fail"
        )
        if check["status"] == "fail":
            kind = check.get("classification", "task_incomplete")
            check["failure_kind"] = "task_incomplete" if kind == "public_task_failure" else kind
    for check in choices:
        check["mode"] = "apply"
    return [check for check in choices if not matches_competent_alternative(check)]
