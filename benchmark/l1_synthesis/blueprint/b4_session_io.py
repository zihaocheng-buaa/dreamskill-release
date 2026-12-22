from benchmark.data import require

from .common import fields, is_text, normalized, strings


PROMPT_FIELDS = {"initial_prompt", "task_goal", "on_demand_facts"}
RUBRIC_FIELDS = {"task_items", "personalization_items"}


def teaching_slots(spec):
    if spec.get("level") == 2:
        return spec["active_slots"] if spec["phase"] == "learning" else []
    return [slot for slot in spec["active_slots"] if slot["state"] in ("introduce", "replace")]


def check_user_text(spec, texts):
    if spec.get("level") == 2:
        from benchmark.l2_synthesis.blueprint.policy import check_public_text

        ids = [slot["dimension_id"] for slot in spec["active_slots"] + spec["inactive_slots"]]
        check_public_text("\n".join(texts), ids)


def workflow_reference(spec):
    return (
        "## Workflow reference for response medium only\n"
        "Use only to distinguish direct advice or explanation from a deliverable for an outside recipient. "
        "No topics, categories, methods or subrequests here are required by this session.\n"
        f"- Workflow: {spec['workflow_name']}\n- Typical output: {spec['deliverable']}"
    )


def build_session_prompt_markdown(spec: dict, *, frozen=False) -> str:
    voices = (
        "\n".join(f'- Sample {idx}: "{sample}"' for idx, sample in enumerate(spec["voice_samples"], 1))
        if spec["voice_samples"]
        else "- None available"
    )
    materials = (
        spec["materials"]
        if spec["materials"] is not None
        else "None — self-contained conversational request"
    )

    def scope_line(slot):
        prefix = "" if spec.get("level") == 2 else f"[{slot['dimension_id']}] "
        return f"- {prefix}{slot['scope']}"

    active_lines = [scope_line(slot) for slot in spec["active_slots"]]
    inactive_lines = [scope_line(slot) for slot in spec["inactive_slots"]] or ["- None"]
    request = f"- Draft Request: {spec['query']}\n- Materials Specification: {materials}"
    if frozen:
        brief = (f"## Session Brief\n- Workflow: {spec['workflow_name']}\n- Target Deliverable: {spec['deliverable']}"
                 f"\n{request}")
    else:
        brief = f"## Session Brief\n{request}\n\n{workflow_reference(spec)}"
    return "\n\n".join([
        spec["role_style_md"],
        f"## Voice Samples\n{voices}",
        brief,
        "## Scope Checklist\n"
        "### Active Decision Scopes (Trigger via Raw Facts & Keep Alternatives Viable)\n"
        + "\n".join(active_lines)
        + "\n\n### Out-of-Scope Conditions\n"
        + "\n".join(inactive_lines),
    ])


def validate_session_prompt(value: dict, voice_samples: list[str]) -> dict:
    fields(value, PROMPT_FIELDS, "session prompt")
    prompt, goal, facts = value["initial_prompt"], value["task_goal"], value["on_demand_facts"]
    require(is_text(prompt) and is_text(goal), "session prompt: empty initial_prompt or task_goal")
    require(normalized(prompt) not in {normalized(v) for v in voice_samples},
            "session prompt: initial_prompt copied a voice sample verbatim")
    require(isinstance(facts, list) and all(map(is_text, facts)),
            "session prompt: on_demand_facts must be a list of non-empty strings")
    seen = set()
    for fact in facts:
        key = normalized(fact)
        require(key not in seen, f"session prompt: duplicate on_demand_fact {fact!r}")
        seen.add(key)
    return dict(initial_prompt=prompt.strip(), task_goal=goal.strip(), on_demand_facts=[f.strip() for f in facts])


def validate_session_card(value, spec):
    card = validate_session_prompt(value, spec.get("voice_samples", []))
    check_user_text(spec, [card["initial_prompt"], card["task_goal"], *card["on_demand_facts"]])
    return card


def build_session_rubric_markdown(spec: dict, prompt_result: dict) -> str:
    prefs = []
    for idx, slot in enumerate(spec["active_slots"], 1):
        rule = (f"### [{idx}] {slot['dimension_id']}\n- State: {slot['state']}\n- Scope: {slot['scope']}"
                f"\n- Prefer: {slot['prefer']}\n- Learning sources: {', '.join(slot['source_session_ids'])}")
        if slot.get("superseded_prefer") is not None:
            rule += ("\n- Superseded Earlier Rule (must score fail if followed instead of Prefer): "
                     + slot["superseded_prefer"])
        prefs.append(rule)
    facts = "\n".join(f"- {fact}" for fact in prompt_result["on_demand_facts"])
    return "\n\n".join([
        f"## Draft Request (task scope only)\n{spec['query']}",
        f"## Public Prompt\n{prompt_result['initial_prompt']}",
        f"## Task Goal\n- {prompt_result['task_goal']}",
        f"## Optional Background\n{facts or '- None'}",
        f"## Session Kind\n{spec['session_kind']}",
        "## Active Preferences to Score\n" + "\n\n".join(prefs),
    ])


def validate_session_rubric(value: dict, expected_dim_ids: list[str]) -> dict:
    notes = {}
    if isinstance(value, dict) and "teaching_notes" in value:
        notes["teaching_notes"] = strings(value["teaching_notes"], "teaching_notes", minimum=0)
    fields(value, RUBRIC_FIELDS | notes.keys(), "session rubric")
    tasks, prefs = value["task_items"], value["personalization_items"]
    require(isinstance(tasks, list) and tasks, "session rubric: expected non-empty task_items")
    seen_reqs = set()
    cleaned_tasks = []
    for idx, item in enumerate(tasks, 1):
        fields(item, {"requirement"}, f"task_item {idx}")
        require(is_text(item["requirement"]), f"task_item {idx}: empty requirement")
        key = normalized(item["requirement"])
        require(key not in seen_reqs, f"task_item {idx}: duplicate requirement")
        seen_reqs.add(key)
        cleaned_tasks.append(dict(requirement=item["requirement"].strip()))

    require(isinstance(prefs, list) and len(prefs) == len(expected_dim_ids),
            f"session rubric: expected {len(expected_dim_ids)} personalization_items matching Active Preferences")
    cleaned_prefs = []
    for idx, (item, expected_id) in enumerate(zip(prefs, expected_dim_ids), 1):
        fields(item, {"dimension_id", "requirement"}, f"personalization_item {idx}")
        require(item["dimension_id"] == expected_id,
                f"personalization_item {idx}: expected dimension_id {expected_id!r}, got {item['dimension_id']!r}")
        require(is_text(item["requirement"]), f"personalization_item {idx}: empty requirement")
        key = normalized(item["requirement"])
        require(key not in seen_reqs, f"personalization_item {idx}: duplicate requirement across rubric items")
        seen_reqs.add(key)
        cleaned_prefs.append(dict(dimension_id=expected_id, requirement=item["requirement"].strip()))

    return dict(task_items=cleaned_tasks, personalization_items=cleaned_prefs, **notes)
