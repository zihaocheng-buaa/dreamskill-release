"""Ordered public learning events with batch-stable references."""

from collections import Counter
from typing import Any

from dreamskill.contracts.conversation import LearningBatch
from dreamskill.contracts.decision import session_reference_ids


def public_sessions(
    batch: LearningBatch, *, session_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep utterance and feedback IDs consistent with archived evidence."""
    references = session_reference_ids(batch)
    tool_refs = Counter(
        ref for session in batch.sessions for message in session.messages
        for tool in message.tool_activity or [] for ref in (tool.call_ref, tool.result_ref) if ref
    )
    reserved = set(references.values()) | tool_refs.keys()

    def event_ref(ref: str | None, role: str, index: int) -> str:
        if ref and tool_refs[ref] == 1 and ref not in references.values():
            return ref
        ref = f"s{position}:{role}:{index}"
        while ref in reserved:
            ref = "_" + ref
        return ref

    sessions = []
    for position, session in enumerate(batch.sessions, 1):
        sid = session.session_id
        if session_ids is not None and sid not in session_ids:
            continue
        events = []
        tool_index = 0
        for message in session.messages:
            if message.role == "assistant":
                events.append({"role": "selection", **message.model_dump(
                    mode="json", include={"candidate_skills", "selected_skills"},
                )})
                for tool in message.tool_activity or []:
                    tool_index += 1
                    events.append({
                        "role": "tool_call", "ref": event_ref(tool.call_ref, "tool_call", tool_index),
                        "call_id": tool.call_id, "name": tool.name, "arguments": tool.arguments,
                    })
                    events.append({
                        "role": "tool_result", "ref": event_ref(tool.result_ref, "tool_result", tool_index),
                        "call_id": tool.call_id, "name": tool.name, "content": tool.output, "is_error": tool.is_error,
                    })
            events.append({
                "role": message.role, "ref": references[sid, message.role, message.message_id],
                "content": message.content,
            })
        results = (item for item in batch.task_results or [] if item.session_id == sid)
        for index, item in enumerate(results, 1):
            events.append({
                "role": "task_result", "ref": event_ref(None, "task_result", index), "content": item.content,
            })
        for item in batch.feedback or []:
            if item.session_id == sid:
                events.append({
                    "role": "feedback", "ref": references[sid, "feedback", item.feedback_id], "content": item.content,
                })
        sessions.append({"session_id": sid, "events": events})
    return sessions
