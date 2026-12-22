import json

from .audit_io import block, validate_decision
from .b4_session_io import workflow_reference
from .contracts import ActiveSlot


def validate_session_audit(value, record, *, level=1):
    targets = {
        "initial_prompt", "task_goal", "on_demand_facts", "task_items", "add_task_item",
        "personalization_items",
        *(f"on_demand_facts/{i}" for i in range(1, len(record["prompt"]["on_demand_facts"]) + 1)),
        *(f"T{i}" for i in range(1, len(record["rubric"]["task_items"]) + 1)),
        *(f"P_{item['dimension_id']}" for item in record["rubric"]["personalization_items"]),
    }
    if level == 2:
        if record["rubric"]["teaching_notes"]:
            targets.update(f"teaching_note/{item['dimension_id']}" for item in record["rubric"]["personalization_items"])
    else:
        targets.add("teaching_notes")
    return validate_decision(value, targets)


def public_brief(spec):
    return (
        f"- Draft Request:\n{block(spec['query'])}\n- Materials Specification:\n{block(spec['materials'])}"
        f"\n\n{workflow_reference(spec)}"
    )


def card_edit_instructions(findings):
    return "\n\n".join(
        f"### [{row['target']}]\nBring the opening into agreement with the approved public brief."
        + ("\nPassage:\n" + block(excerpt) if (excerpt := row["public_edit"].get("excerpt")) else "")
        for row in findings
    )


def effective_preferences(spec):
    return [
        {key: slot[key] for key in ActiveSlot.__annotations__ if key != "teaching_note" and key in slot}
        for slot in spec["active_slots"]
    ]


def previous_review(current, history):
    if not history:
        return None
    return dict(verdict=history[-1]["verdict"],
                **{key: current[key] for key in ("unified_diff", "summary", "unresolved") if key in current})


def build_audit_markdown(spec, pending, rounds):
    sections = [
        f"## Approved Brief\n- Phase and step: {spec['phase']} {spec['workflow_step']}\n{public_brief(spec)}",
        "## Effective preferences\n" + json.dumps(effective_preferences(spec), ensure_ascii=False, indent=2),
        "## Inactive scopes\n" + json.dumps(spec["inactive_slots"], ensure_ascii=False),
        "## Current record\n" + json.dumps(pending["candidate"], ensure_ascii=False, indent=2),
    ]
    if prior := previous_review(pending, rounds):
        sections.append("## Prior audit rounds\n" + json.dumps(prior["verdict"], ensure_ascii=False))
        sections.append("## Actual unified_diff\n" + block(prior["unified_diff"]))
        for key in ("summary", "unresolved"):
            if key in prior:
                sections.append(f"## Editor {key}\n" + block(prior[key]))
    return "\n\n".join(sections)
