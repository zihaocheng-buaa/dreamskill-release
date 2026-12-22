import json
from copy import deepcopy

from benchmark.data import require

from .audit_io import unresolved
from .b4_audit_io import effective_preferences
from .b4_editor_prompts import EDIT_B4_SESSION
from .b4_session_io import check_user_text, teaching_slots, validate_session_card, validate_session_rubric
from .common import ask_checked, fields, is_text, strings
from .contracts import SessionRecord, SessionSpec, compute_unified_field_diffs


def validate_session_record(spec: SessionSpec, record: dict) -> SessionRecord:
    fields(record, {"session_id", "prompt", "rubric"}, "session record")
    require(record["session_id"] == spec["session_id"], "session_id changed")
    prompt = validate_session_card(record["prompt"], spec)
    rubric = record["rubric"]
    fields(rubric, {"task_items", "personalization_items", "teaching_notes"}, "session rubric")
    slots = spec["active_slots"]
    criteria = validate_session_rubric(
        {key: rubric[key] for key in ("task_items", "personalization_items")},
        [slot["dimension_id"] for slot in slots],
    )
    notes = strings(rubric["teaching_notes"], "teaching_notes", minimum=0)
    check_user_text(spec, notes)
    require(len(notes) == len(teaching_slots(spec)),
            "teaching_notes must match the learning preferences in order")
    return dict(session_id=spec["session_id"], prompt=prompt, rubric=dict(criteria, teaching_notes=notes))


def editor_prompt(level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint.b4_prompts import L2_EDIT_B4_SESSION

        return L2_EDIT_B4_SESSION
    return EDIT_B4_SESSION


async def edit_b4_session(client, spec: SessionSpec, record: SessionRecord, findings, *,
                          previous_review=None, max_validation_retries=3):
    snapshot = deepcopy(record)
    sid = spec["session_id"]
    require(snapshot["session_id"] == sid, "session_id mismatch")
    context = {key: spec[key] for key in (
        "session_id", "phase", "session_kind", "workflow_name", "deliverable", "query", "materials",
        "inactive_slots",
    ) if key in spec}
    context["active_slots"] = effective_preferences(spec)
    targets = {row["target"] for row in findings if "target" in row}
    review = dict(spec=context, record=snapshot, authorized_targets=sorted(targets), findings=findings)
    if previous_review:
        review["previous_review"] = previous_review
    markdown = "## Session and review\n" + json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False)

    def validate(value):
        if reason := unresolved(value):
            return dict(unresolved=reason, unified_diff="")
        fields(value, {"record", "summary"}, "B4 edit")
        require(is_text(value["summary"]), "editor summary is required")
        changes = value["record"]
        require(isinstance(changes, dict), "record must be an object")
        candidate = changes.copy()
        for section in ("prompt", "rubric"):
            replacements = changes.get(section, {})
            require(isinstance(replacements, dict), f"record.{section} must be an object")
            candidate[section] = snapshot[section] | replacements
        updated = validate_session_record(spec, candidate)
        unauthorized = []
        prompt = snapshot["prompt"]
        for field, original in prompt.items():
            if field in targets or updated["prompt"][field] == original:
                continue
            if field == "on_demand_facts":
                facts = updated["prompt"][field]
                if len(facts) == len(original) and all(
                    fact == facts[i - 1] or f"on_demand_facts/{i}" in targets
                    for i, fact in enumerate(original, 1)
                ):
                    continue
            unauthorized.append(f"prompt.{field}")
        before, after = snapshot["rubric"], updated["rubric"]
        if spec.get("level") == 2:
            for slot, old, new in zip(teaching_slots(spec), before["teaching_notes"], after["teaching_notes"], strict=True):
                target = f"teaching_note/{slot['dimension_id']}"
                if new != old and target not in targets:
                    unauthorized.append(target)
        elif "teaching_notes" not in targets and after["teaching_notes"] != before["teaching_notes"]:
            unauthorized.append("rubric.teaching_notes")
        tasks, revised = before["task_items"], after["task_items"]
        if "task_items" not in targets:
            adding = "add_task_item" in targets
            if (adding and len(revised) <= len(tasks)) or (not adding and len(revised) != len(tasks)):
                unauthorized.append("rubric.task_items" + (" (add_task_item requires an append)" if adding else ""))
            elif tasks != revised and not adding and not any(f"T{i}" in targets for i in range(1, len(tasks) + 1)):
                unauthorized.append("rubric.task_items")
            for i, old in enumerate(tasks, 1):
                if f"T{i}" not in targets and (i > len(revised) or old != revised[i - 1]):
                    unauthorized.append(f"T{i}")
        prefs = before["personalization_items"]
        if after["personalization_items"] != prefs and "personalization_items" not in targets:
            dim_ids = {item["dimension_id"] for item in prefs} & {t.removeprefix("P_") for t in targets}
            if not dim_ids:
                unauthorized.append("rubric.personalization_items")
            for old, new in zip(prefs, after["personalization_items"], strict=True):
                did = old["dimension_id"]
                if did not in dim_ids and new != old:
                    unauthorized.append(f"P_{did}")
        require(not unauthorized, "unauthorized edit to " + ", ".join(unauthorized)
                + ". Omit unchanged fields and preserve untargeted list entries outside authorized_targets. "
                "If that creates a conflict, return unresolved and identify the missing targets.")
        diff = compute_unified_field_diffs(snapshot, updated)
        require(diff, "unchanged record requires an unresolved reason")
        return dict(record=updated, summary=value["summary"], unified_diff=diff)

    return await ask_checked(
        client, f"b4-{sid}-edit", editor_prompt(spec.get("level", 1)), markdown, validate, max_validation_retries,
    )
