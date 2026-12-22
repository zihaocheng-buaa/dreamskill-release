"""Readable learning documents for the model. Keep domain objects and stored records typed."""

from collections.abc import Mapping
from typing import Any

import yaml

from dreamskill.contracts.conversation import LearningBatch


class _Notes(yaml.SafeDumper):
    """Keep quoted material and Markdown on their original lines."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _text(dumper: _Notes, value: str):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Notes.add_representer(str, _text)


def fields(record: Mapping[str, Any]) -> str:
    """Label related facts together. Indent embedded user text under its source."""
    return yaml.dump(
        dict(record), Dumper=_Notes, allow_unicode=True, sort_keys=False,
        default_flow_style=False, width=2**31 - 1,
    ).rstrip("\n")


def _session(session: dict[str, Any]) -> str:
    if "events" in session:
        return fields({"Session": session["session_id"], "Events in order": session["events"]})
    turns = []
    for message in session["messages"]:
        label = f"{message['role'].title()} [{message['message_id']}]"
        turn = {label: message["content"]}
        if "selected_skills" in message:
            loaded = message["selected_skills"]
            turn["Loaded skills"] = ("Unknown" if loaded is None else loaded or "None")
        turns.append(turn)
    return fields({"Session": session["session_id"], "Dialogue": turns})


_TITLES = {
    "task_input": "Conversation",
    "sessions": "Current sessions",
    "user_evidence": "User evidence IDs",
    "feedback": "User feedback",
    "task_results": "Task results",
    "skill_catalog": "Skill catalog",
    "skills": "Existing skills",
    "episodes": "Earlier interactions",
    "decision": "Learning decision",
    "prior_skill": "Current skill",
    "history": "Skill history",
    "edits": "Proposed edits",
    "active_skills": "Active skills",
    "previous_draft": "Previous draft",
    "diagnostic_feedback": "Revision notes",
}


def _section(key: str, data: Any) -> str:
    if key == "user_evidence":
        # The exact user words already occur under these IDs in sessions and feedback.
        return fields({"Citable IDs": list(data)})
    if key == "task_input":
        return fields({"Dialogue": [{m["role"].title(): m["content"]} for m in data]})
    if isinstance(data, list):
        if key == "sessions":
            return "\n\n".join(_session(s) for s in data) or "(none)"
        return "\n\n".join(fields(item) for item in data) or "(none)"
    if isinstance(data, dict):
        return fields(data) if data else "(none)"
    return fields({"Text": data})


def format_material(payload: Mapping[str, Any], *, batch: LearningBatch | None = None) -> str:
    """Separate evidence, decisions and skill records without nesting a serialized request."""
    # A draft may show only the second session. Keep its original S2 label through review.
    ids = ([s.session_id for s in batch.sessions] if batch is not None
           else [s["session_id"] for s in payload.get("sessions", [])])
    labels = {sid: f"S{i}" for i, sid in enumerate(ids, 1)}
    sections = []
    for key, value in payload.items():
        if key in {"sessions", "feedback", "task_results"} and labels:
            value = [dict(item, session_id=labels[item["session_id"]]) for item in value]
        title = _TITLES.get(key, key.replace("_", " ").capitalize())
        sections.append(f"# {title}\n{_section(key, value)}")
    return "\n\n".join(sections)
