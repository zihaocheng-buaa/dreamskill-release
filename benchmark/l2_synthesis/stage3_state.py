import copy
from typing import Any

from benchmark.data import require
from benchmark.interactive_data import RubricItem, UserTrajectory


def _check_nonempty_text(value: Any, label: str) -> str:
    require(isinstance(value, str) and value.strip(), f"{label}: expected non-empty string")
    return value.strip()


def _inline_clause(text: str) -> str:
    s = text.strip().rstrip(".")
    if len(s) > 1 and s[0].isupper() and not s[:2].isupper():
        s = s[0].lower() + s[1:]
    return s


def format_rule_fact(rule: dict[str, Any]) -> str:
    scope, statement = rule["scope"].strip().rstrip("."), rule["statement"].strip()
    if rule.get("domain_scope") == "cross_domain_trigger" and rule.get("trigger_condition"):
        return f"When {_inline_clause(rule['trigger_condition'])} — {scope}: {statement}"
    return f"{scope}: {statement}"


def _extract_identity_facts(stage1: dict[str, Any]) -> list[str]:
    profile = stage1.get("profile")
    identity = profile.get("identity") if isinstance(profile, dict) else None
    raw_name = identity.get("name") if isinstance(identity, dict) else None
    return [f"User's name: {raw_name.strip()}"] if isinstance(raw_name, str) and raw_name.strip() else []


def _norm_cf(text: str) -> str:
    return " ".join(text.split()).casefold()


def _dedupe_norm_cf(items: list[str]) -> list[str]:
    unique = {}
    for item in items:
        if normalized := _norm_cf(item):
            unique.setdefault(normalized, item)
    return list(unique.values())


def _build_voice_pool(
    stage1: dict[str, Any], excluded_voice_refs: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    ref_to_domains: dict[str, list[str]] = {}
    for domain in stage1["task_domains"]:
        for ref in domain.get("session_refs", []):
            ref_to_domains.setdefault(ref, []).append(domain["id"])

    by_domain: dict[str, list[dict[str, Any]]] = {d["id"]: [] for d in stage1["task_domains"]}
    other_voices: list[dict[str, Any]] = []
    seen_cf: set[str] = set()

    for item in stage1.get("utterance_pool", []):
        ref, text = item["ref"], item["text"]
        norm = _norm_cf(text)
        if (ref in excluded_voice_refs or not norm or norm in seen_cf
                or stage1["sessions"][ref][0] != {"role": "user", "content": text}):
            continue
        seen_cf.add(norm)
        entry = {"ref": ref, "text": text, "len": len(" ".join(text.split()))}
        doms = ref_to_domains.get(ref)
        if doms:
            for did in doms:
                by_domain[did].append(entry)
        else:
            other_voices.append(entry)

    for pool in (*by_domain.values(), other_voices):
        pool.sort(key=lambda entry: (entry["len"], entry["ref"]))
    return by_domain, other_voices


def _rotate(items: list[dict[str, Any]], offset: int) -> list[dict[str, Any]]:
    if not items:
        return []
    shift = offset % len(items)
    return items[shift:] + items[:shift]


def select_voice_samples(
    by_domain: dict[str, list[dict]], other_voices: list[dict], *, session_domains: list[str], session_index: int
) -> list[str]:
    """Select up to five eligible voice examples, preferring the current task domains."""
    domain_candidates = [entry for did in session_domains for entry in by_domain.get(did, [])]
    other_domain_candidates = [entry for did, items in by_domain.items() if did not in session_domains for entry in items]
    dom_rot = _rotate(domain_candidates, session_index)
    other_voices_rot = _rotate(other_voices, session_index * 2)
    other_dom_rot = _rotate(other_domain_candidates, session_index)

    if session_domains:
        priorities = ((dom_rot, 3), (other_voices_rot, 2), (dom_rot, 5), (other_dom_rot, 5), (other_voices_rot, 5))
    else:
        priorities = ((other_voices_rot, 4), (other_dom_rot, 5), (other_voices_rot, 5))
    selected = {}
    for pool, limit in priorities:
        target = min(5, len(selected) + limit)
        for entry in pool:
            if len(selected) >= target:
                break
            text = entry["text"]
            selected.setdefault(_norm_cf(text), text)
    require(1 <= len(selected) <= 5, f"insufficient eligible voice samples (got {len(selected)})")
    return list(selected.values())


def _build_rule_catalog(outline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for rule in outline["preference_plan"]["rules"]:
        rid = rule["rule_id"]
        copied = copy.deepcopy(rule)
        copied["competent_alternative"] = _check_nonempty_text(copied.get("competent_alternative"), f"{rid}.competent_alternative")
        catalog[rid] = copied

    for session in outline["learning_sessions"]:
        sid = session["session_id"]
        for change in session["rule_changes"]:
            catalog[change["rule_id"]]["introduced_in"] = sid
        for rule in session["one_time"]:
            rid = rule["rule_id"]
            catalog[rid] = dict(
                rule_id=rid, op="one_time", target_rule_id=None, domain_scope=None, domains=list(session["domains"]),
                trigger_condition=None, scope=rule["scope"], statement=rule["statement"], introduced_in=sid,
                competent_alternative=_check_nonempty_text(rule.get("competent_alternative"), f"{rid}.competent_alternative"),
            )
    return catalog


def prepare(
    stage1: dict[str, Any], outline: dict[str, Any], *, excluded_voice_refs: set[str]
) -> list[dict[str, Any]]:
    """Deterministically prepare all learning + terminal session inputs for Stage 3 compilation."""
    require(stage1["pid"] == outline["pid"], "persona mismatch between stage1 and outline")
    pid = stage1["pid"]
    learning, terminal = outline["learning_sessions"], outline["terminal_sessions"]
    domains_by_id = {
        d["id"]: {k: d[k] for k in ("id", "name", "description", "typical_deliverables")}
        for d in stage1["task_domains"]
    }
    catalog = _build_rule_catalog(outline)
    learning_by_id = {s["session_id"]: s for s in learning}
    by_domain_voices, other_voices = _build_voice_pool(stage1, excluded_voice_refs)
    identity_facts = _extract_identity_facts(stage1)

    learning_index_rows = [
        dict(session_id=s["session_id"], domains=list(s["domains"]), session_kind=s["session_kind"], premise=s["premise"])
        for s in learning
    ]
    prepared: list[dict[str, Any]] = []
    all_rows = [(i, "learning", r) for i, r in enumerate(learning)] + [(i, "terminal", r) for i, r in enumerate(terminal)]

    for global_idx, (phase_idx, phase, row) in enumerate(all_rows):
        sid = row["session_id"]
        session_domains = list(row["domains"])
        plan = row["personalization_plan"]
        if phase == "learning":
            overridden = {c["target_rule_id"] for c in row["rule_changes"] if c["op"] in {"replace", "temporary"}}
            active_rules = [catalog[rid] for rid in row["preferences_before"] if rid not in overridden]
            earlier_index = learning_index_rows[:phase_idx]
            referenced_materials = []
            for ref in row.get("uses", []):
                previous = learning_by_id[ref["session_id"]]
                referenced_materials.append(dict(
                    session_id=ref["session_id"], relation=ref["relation"], task=previous["task"],
                    required_materials=list(previous["required_materials"]),
                ))
        else:
            active_rules = outline["final_active_rules"]
            earlier_index, referenced_materials = None, []

        active_facts = _dedupe_norm_cf([*identity_facts, *(format_rule_fact(rule) for rule in active_rules)])
        voice_samples = select_voice_samples(
            by_domain_voices, other_voices, session_domains=session_domains, session_index=global_idx
        )

        personalization_slots: list[dict[str, Any]] = []
        prompt_slots: list[dict[str, Any]] = []
        for item in plan:
            require(item["mode"] == "apply", f"{sid}: unsupported personalization mode {item['mode']!r}")
            rid = item["rule_id"]
            rule_obj = catalog[rid]
            prompt_slot = {
                "slot_id": f"use_{rid}",
                **{key: rule_obj[key] for key in ("scope", "statement", "competent_alternative")},
                "trigger_fact": item["trigger_fact"],
                "expected_choice": item["expected_choice"],
            }
            for key in ("domain_scope", "trigger_condition"):
                if rule_obj.get(key) is not None:
                    prompt_slot[key] = rule_obj[key]
            restoration = row.get("restoration_sources", {}).get(rid)
            competing_policies = []
            if restoration:
                competing_policies.append(
                    f'{catalog[restoration["exception_rule_id"]]["statement"]} '
                    f'On these materials: {item["choice_if_exception_continued"]}'
                )
            if phase == "terminal":
                competing_policies.extend(
                    candidate["statement"] for candidate in outline["retired_or_expired_rules"]
                    if (candidate["status"] == "expired_temporary" and candidate["target_rule_id"] == rid)
                    or (candidate["status"] == "replaced" and candidate["replaced_by"] == rid)
                )
            prompt_slots.append(prompt_slot)
            personalization_slots.append(dict(
                prompt_slot, mode="apply", rule_id=rid, source_session_ids=list(item["source_session_ids"]),
                competing_policies=competing_policies,
            ))

        target_payload = dict(
            session_id=sid, phase=phase, session_kind=row["session_kind"], task=row["task"],
            required_materials=list(row["required_materials"]), personalization_slots=prompt_slots,
            public_obligations=[
                dict(obligation_index=index, obligation=text) for index, text in enumerate(row["public_obligations"], 1)
            ],
        )

        if row.get("cross_domain_controls"):
            target_payload["cross_domain_controls"] = row["cross_domain_controls"]
        if "workflow_id" in row:
            target_payload["workflow_id"] = row["workflow_id"]
        payload = dict(
            persona_context=dict(pid=pid, profile=stage1["profile"], voice_samples=voice_samples),
            trajectory_context=dict(
                current_session_id=sid, phase=phase, session_kind=row["session_kind"], index_in_phase=phase_idx + 1,
                total_learning_sessions=len(learning), total_terminal_sessions=len(terminal),
                domains=[domains_by_id[d] for d in session_domains],
            ),
            target_session=target_payload,
        )
        if earlier_index is not None:
            payload["earlier_learning_index"] = earlier_index
        if referenced_materials:
            payload["referenced_session_materials"] = referenced_materials

        prepared.append(dict(
            pid=pid, session_id=sid, phase=phase, session_kind=row["session_kind"],
            voice_samples=voice_samples, active_facts=active_facts, payload=payload,
            public_obligations=list(row["public_obligations"]), personalization_slots=personalization_slots,
        ))

    return prepared


def _check_keys(obj: dict, keys: set[str], label: str) -> None:
    require(obj.keys() == keys, f"{label}: expected keys {sorted(keys)}, got {sorted(obj.keys())}")


def _rubric_item(entry, tag, item_id, category, sources, teaching_note, *, mode=None):
    when = entry["applies_when"]
    return RubricItem(
        item_id=item_id, category=category, source_session_ids=sources, teaching_note=teaching_note, mode=mode,
        requirement=_check_nonempty_text(entry["requirement"], f"{tag}.requirement"),
        applies_when=_check_nonempty_text(when, f"{tag}.applies_when") if when is not None else None,
    ).model_dump(mode="json")


def compile_session(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Validate LLM Stage 3 JSON output and assemble the three-part Level 2 session record."""
    require(isinstance(response, dict), "expected top-level JSON object")
    _check_keys(response, {"public", "user_card", "rubric"}, "session")
    prefix, phase = f"p{item['pid']}_", item["phase"]
    sid = prefix + item["session_id"]
    public_raw, card_raw, rubric_raw = response["public"], response["user_card"], response["rubric"]
    for name, obj in (("public", public_raw), ("user_card", card_raw), ("rubric", rubric_raw)):
        require(isinstance(obj, dict), f"{sid}: {name} must be a JSON object")

    _check_keys(public_raw, {"initial_prompt"}, f"{sid}: public")

    initial_prompt = _check_nonempty_text(public_raw["initial_prompt"], f"{sid}.initial_prompt")
    require(
        _norm_cf(initial_prompt) not in {_norm_cf(v) for v in item["voice_samples"]},
        f"{sid}: initial_prompt copied a voice_sample verbatim",
    )

    _check_keys(card_raw, {"task_goal", "on_demand_facts"}, f"{sid}: user_card")
    task_goal = _check_nonempty_text(card_raw["task_goal"], f"{sid}.task_goal")
    raw_facts = card_raw["on_demand_facts"]
    require(isinstance(raw_facts, list), f"{sid}.on_demand_facts: expected array")
    on_demand_facts: list[str] = []
    seen_facts_cf: set[str] = set()
    for idx, entry in enumerate(raw_facts, 1):
        fact_text = _check_nonempty_text(entry, f"{sid}.on_demand_facts[{idx}]")
        cf = _norm_cf(fact_text)
        require(cf not in seen_facts_cf, f"{sid}.on_demand_facts: duplicate fact {fact_text!r}")
        seen_facts_cf.add(cf)
        on_demand_facts.append(fact_text)

    _check_keys(rubric_raw, {"task_items", "personalization_items"}, f"{sid}: rubric")
    raw_task_items = rubric_raw["task_items"]
    expected_obligations = item["public_obligations"]
    require(
        isinstance(raw_task_items, list) and len(raw_task_items) == len(expected_obligations),
        f"{sid}: expected {len(expected_obligations)} task_items matching public_obligations 1-to-1, "
        f"got {len(raw_task_items) if isinstance(raw_task_items, list) else type(raw_task_items).__name__}",
    )

    rubric_items: list[dict[str, Any]] = []
    for expected_idx, entry in enumerate(raw_task_items, 1):
        tag = f"{sid}.task_items[{expected_idx}]"
        require(isinstance(entry, dict), f"{tag}: expected object")
        _check_keys(entry, {"obligation_index", "requirement", "applies_when"}, tag)
        index = entry["obligation_index"]
        require(type(index) is int and index == expected_idx, f"{tag}: expected obligation_index {expected_idx}, got {index!r}")
        rubric_items.append(_rubric_item(entry, tag, f"task_{expected_idx}", "task", [], None))

    expected_slots = item["personalization_slots"]
    raw_personalization_items = rubric_raw["personalization_items"]
    require(isinstance(raw_personalization_items, list), f"{sid}.personalization_items: expected array")
    expected_slot_ids = [s["slot_id"] for s in expected_slots]
    actual_slot_ids = [c.get("slot_id") if isinstance(c, dict) else None for c in raw_personalization_items]
    require(
        actual_slot_ids == expected_slot_ids,
        f"{sid}: personalization_items slot_ids mismatch: expected {expected_slot_ids}, got {actual_slot_ids}",
    )

    for slot, entry in zip(expected_slots, raw_personalization_items, strict=True):
        tag = f"{sid}.personalization_items[{slot['slot_id']}]"
        keys = {"slot_id", "requirement", "applies_when"}
        if phase == "learning":
            _check_keys(entry, keys | {"teaching_note"}, tag)
            note = _check_nonempty_text(entry["teaching_note"], f"{tag}.teaching_note")
        else:
            _check_keys(entry, keys, tag)
            note = None
        rubric_items.append(_rubric_item(
            entry, tag, slot["slot_id"], "personalization",
            [prefix + src for src in slot["source_session_ids"]], note,
            mode="apply",
        ))

    return dict(
        public=dict(session_id=sid, phase=phase, initial_prompt=initial_prompt),
        user_card=dict(
            session_id=sid, task_goal=task_goal,
            raw_user_utterances=list(item["voice_samples"]), on_demand_facts=on_demand_facts,
        ),
        rubric=dict(
            session_id=sid, session_kind=item["session_kind"], rubric_items=rubric_items,
            active_facts=list(item["active_facts"]),
        ),
    )


def build_trajectory(pid: int, compiled_sessions: list[dict[str, Any]]) -> UserTrajectory:
    return UserTrajectory.model_validate(dict(
        user_id=str(pid),
        level=2,
        public=dict(
            level=2, user_id=str(pid),
            learning_sessions=[c["public"] for c in compiled_sessions if c["public"]["phase"] == "learning"],
            terminal_sessions=[c["public"] for c in compiled_sessions if c["public"]["phase"] == "terminal"],
        ),
        user_cards={c["public"]["session_id"]: c["user_card"] for c in compiled_sessions},
        rubrics={c["public"]["session_id"]: c["rubric"] for c in compiled_sessions},
    ))
