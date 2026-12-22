import json

from benchmark.data import require

from .b4_calibration_prompts import COMPETING_PREFERENCES
from .common import ask_checked, fields, is_text
from .contracts import CalibrationEvidence


def focused_reply_input(target, specs, records):
    learning = sorted(
        (spec for spec in specs if spec["phase"] == "learning"
         and spec["workflow_id"] == target["workflow_id"]
         and (target["phase"] == "terminal" or spec["workflow_step"] < target["workflow_step"])),
        key=lambda spec: spec["workflow_step"],
    )
    history = []
    for spec in learning:
        record = records[spec["session_id"]]
        if "teaching_notes" in record["rubric"]:
            notes = list(record["rubric"]["teaching_notes"])
        else:
            notes = [slot["teaching_note"] for slot in spec["active_slots"] if slot["teaching_note"]]
        history.append(dict(initial_prompt=record["prompt"]["initial_prompt"], teaching_notes=notes))
    return dict(
        related_learning=history, identity_facts=list(target["identity_facts"]),
        initial_prompt=records[target["session_id"]]["prompt"]["initial_prompt"],
    )


def rule_input(spec, record, *, superseded=False):
    preferences = []
    for slot in spec["active_slots"]:
        prefer = slot["prefer"]
        if superseded and slot.get("superseded_prefer") is not None:
            prefer = slot["superseded_prefer"]
        preferences.append(dict(scope=slot["scope"], prefer=prefer))
    return dict(initial_prompt=record["prompt"]["initial_prompt"], active_preferences=preferences)


def competing_input(spec, record):
    decisions = [
        dict(dimension_id=slot["dimension_id"], scope=slot["scope"], prefer=slot["prefer"],
             superseded_prefer=slot.get("superseded_prefer"))
        for slot in spec["active_slots"]
    ]
    return dict(initial_prompt=record["prompt"]["initial_prompt"], decisions=decisions)


async def competing_preferences(client, label, inputs, max_validation_retries):
    decisions = inputs["decisions"]

    def validate(value):
        fields(value, {"alternatives"}, "competing preferences")
        rows = value["alternatives"]
        require(isinstance(rows, list) and len(rows) == len(decisions), "expected one alternative per decision")
        preferences = []
        for row, slot in zip(rows, decisions, strict=True):
            fields(row, {"dimension_id", "prefer"}, "alternative")
            did = slot["dimension_id"]
            require(row["dimension_id"] == did and is_text(row["prefer"]), f"expected alternative for {did}")
            prefer = row["prefer"].strip()
            require(prefer not in (slot["prefer"], slot["superseded_prefer"]), f"{did}: repeated preference")
            preferences.append(dict(scope=slot["scope"], prefer=prefer))
        return preferences

    return await ask_checked(
        client, label, COMPETING_PREFERENCES, json.dumps(inputs, ensure_ascii=False), validate, max_validation_retries,
    )


def swapped_grading_inputs(spec, record, alternatives):
    facts = list(spec["identity_facts"])
    items = []
    for slot, alternative in zip(spec["active_slots"], alternatives, strict=True):
        rule = alternative["prefer"]
        facts.append(f"{slot['scope'].strip().rstrip('.')}: {rule}")
        items.append(dict(dimension_id=slot["dimension_id"], requirement=rule))
    rubric = dict(task_items=[], personalization_items=items, teaching_notes=[])
    return dict(spec, active_facts=facts), dict(record, rubric=rubric)


def superseded_item(spec):
    replaced = [slot for slot in spec["active_slots"] if slot.get("superseded_prefer") is not None]
    require(len(replaced) <= 1, "at most one superseded preference per workflow")
    return f"P_{replaced[0]['dimension_id']}" if replaced else None


def contrast_failures(spec, evidence) -> dict[str, list[str]]:
    replaced = superseded_item(spec)
    failures = {}
    for name in ("positive", "negative", "superseded", "swapped_positive", "swapped_negative"):
        if name == "superseded" and replaced is None:
            continue
        if name.startswith("swapped_"):
            checks = evidence["swapped"][name.removeprefix("swapped_") + "_checks"]
        else:
            checks = evidence[name]["item_checks"]
        for iid, check in checks.items():
            expect_fail = (name in ("negative", "swapped_positive") and iid.startswith("P_")
                           or name == "superseded" and iid == replaced)
            if check["status"] != ("fail" if expect_fail else "pass"):
                failures.setdefault(name, []).append(iid)
    return failures


def calibration_failures(spec, evidence: CalibrationEvidence) -> dict[str, list[str]]:
    failures = contrast_failures(spec, evidence)
    missed = [iid for iid, check in evidence["focused"]["item_checks"].items() if check["status"] != "pass"]
    if missed:
        failures["focused"] = missed
    return failures
