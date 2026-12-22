"""Markdown evidence for the online Judge and the user's public reply."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
import json
from typing import TYPE_CHECKING

from pydantic import JsonValue

from .dataset import PrivateUserCard, PublicSession, RubricItem, SessionRubric
from .tools.business_records import business_record_definitions
from .tools.effects import WRITE_TOOLS
from .types import EvalLevel, Message, ToolCallRecord

if TYPE_CHECKING:
    from ._simulator_helpers import RubricCheckDecision


def _multiline(text: str, prefix: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\n" + prefix)


def _conversation(messages: Sequence[Message], indices: Sequence[int]) -> str:
    blocks = ["## Conversation"]
    for index in indices:
        message = messages[index]
        blocks.append(
            f"### Turn {index // 2 + 1} · {message.role.title()}\n"
            f"> {_multiline(message.content, '> ')}"
        )
    return "\n\n".join(blocks)


def _bullets(heading: str, entries: Sequence[str]) -> str:
    return f"## {heading}\n" + "\n".join(f"- {_multiline(entry, '  ')}" for entry in entries)


def _value(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _record_rows(label: str, value: JsonValue, indent: str = "") -> str:
    if not value or not isinstance(value, (dict, list)):
        return f"{indent}- {label}: {_value(value)}"
    entries = value.items() if isinstance(value, dict) else enumerate(value, 1)
    title = f"**{label}**"
    if not indent and label in ("Before the request", "Current state"):
        title = f"{label}: grouped by resource"
    rows = [f"{indent}- {title}"]
    for key, child in entries:
        field = f"Entry {key}" if isinstance(key, int) else _multiline(key, indent + "    ")
        rows.append(_record_rows(field, child, indent + "  "))
    return "\n".join(rows)


def _teaching_guidance(item: RubricItem, rubric: SessionRubric, level: EvalLevel) -> str:
    note = item.teaching_note or ""
    if level == 1 and rubric.session_kind == "one_time_only" and rubric.session_id in item.source_session_ids:
        return f"Only for this request. {note}".rstrip()
    return note


def rubric_check_payload(
    pub_session: PublicSession,
    card: PrivateUserCard,
    rubric: SessionRubric,
    messages: Sequence[Message],
    *,
    turn_index: int,
    max_turns: int,
    prior_passed_item_ids: Sequence[str] = (),
    corrected_item_ids: Set[str] = frozenset(),
    level: EvalLevel = 1,
    tool_trace: Sequence[ToolCallRecord] = (),
    env_diff: Mapping[str, JsonValue] | None = None,
    business_records: Mapping[str, JsonValue] | None = None,
    approval_history: Sequence[Mapping[str, JsonValue]] = (),
) -> str:
    """Show the full public transcript and current evidence, without past judgments."""
    sections = [_conversation(messages, range(len(messages)))]
    if rubric.active_facts:
        sections.append(_bullets("Known Facts", [
            "For verification only. This background may include unrelated preferences.",
            *rubric.active_facts,
        ]))
    if card.on_demand_facts:
        sections.append(_bullets("Facts Available on Request", card.on_demand_facts))
    if card.withdrawn_facts:
        sections.append(_bullets("Withdrawn Facts", [
            f"Fact: {entry.fact}\nRule: {entry.rule}" for entry in card.withdrawn_facts
        ]))

    if level == 3:
        sections.append("## Tool History")
        if not tool_trace:
            sections.append("No tools have been called.")
        for call in tool_trace:
            label = "Error" if call.is_error else "Result"
            result = _multiline(call.output, "  ") if call.output else '""'
            action = (
                f"### Turn {call.turn_index} · Action {call.call_index} · {call.name}\n"
                f"- Request: {_value(call.arguments)}\n"
                f"- {label}: {result}"
            )
            if call.calendar_owner_only:
                action += "\n- The only participant is the calendar owner."
            sections.append(action)

        labels = {"clock": "Clock", "before": "Before the request", "current": "Current state"}
        records = [_record_rows(labels.get(key, key), value) for key, value in (business_records or {}).items()]
        if business_records is None and env_diff:
            records.append(_record_rows("Recorded changes only", dict(env_diff)))
        sections.append("## Business Records\n" + "\n".join(records or ["- No business records supplied."]))
        if definitions := business_record_definitions(business_records or {}):
            sections.append(_bullets("Business Record Definitions", [
                f"{name}: {definition}" for name, definition in definitions.items()
            ]))

        proposals = {i // 2 + 1: message.content for i, message in enumerate(messages) if message.role == "assistant"}
        events = []
        for event in approval_history:
            turn = event.get("proposal_turn")
            fields = []
            for key, value in event.items():
                if key == "approval_turn":
                    fields.append(f"Approval sent after Turn {value}")
                elif key == "proposal_turn":
                    fields.append(f"Proposal made on Turn {value}")
                elif key == "proposal" and isinstance(turn, int) and proposals.get(turn) == value:
                    continue
                else:
                    fields.append(f"{key.replace('_', ' ').capitalize()}: {_value(value)}")
            events.append("\n".join(fields))
        if not any("approval_turn" in event for event in approval_history):
            events.insert(0, "No approval message has been sent in this session.")
        sections.append(_bullets("Approval History", events))

    sections.append("## Rubric")
    guidance = []
    for item in rubric.rubric_items:
        entry = (
            f"### [{item.item_id}] {item.category.title()}\n"
            f"- Requirement: {_multiline(item.requirement, '  ')}"
        )
        if item.applies_when is not None:
            entry += f"\n- Applies when: {_multiline(item.applies_when, '  ')}"
        if level == 3 and item.gated_tool_names:
            entry += f"\n- Actions requiring approval: {', '.join(item.gated_tool_names)}"
        if level == 3 and item.irreversible_delivery is not None:
            rule = item.irreversible_delivery
            entry += f"\n- Irreversible delivery for this notice only: {rule.kind} ({', '.join(rule.targets)})"
        sections.append(entry)
        if pub_session.phase == "learning":
            note = _teaching_guidance(item, rubric, level)
            if note:
                guidance.append(f"[{item.item_id}] {note}")
    if guidance:
        sections.append(_bullets("Feedback Guidance", guidance))
    if level == 3 and pub_session.phase == "learning" and corrected_item_ids:
        raised = [item.item_id for item in rubric.rubric_items
                  if item.category == "personalization" and item.item_id in corrected_item_ids]
        if raised:
            sections.append(_bullets("Personal choices already raised by the user", raised))
    if level == 3:
        writes = [f"{call.turn_index}.{call.call_index} {call.name}" for call in tool_trace
                  if call.name in WRITE_TOOLS and not call.is_error]
        audit = ["Successful writes (turn.action): " + (", ".join(writes) or "none") + "."]
        if not any(i.gated_tool_names or (i.applies_when and "full_session_scoring" in i.applies_when)
                   for i in rubric.rubric_items):
            if not writes:
                audit.append(
                    "No successful write appears anywhere in the trace. For EACH item about the result of a new "
                    "transaction, including Personalization, mark fail. For example, choosing the requested time "
                    "in a draft does not put that time on the calendar. Judge other evidence such as research, "
                    "an existing arrangement, or an expressly requested proposal independently."
                )
            audit.append(
                "This rubric has no authorization gate. Mark each required but unperformed change fail, including "
                "choices defined by an actual booking, order, dispatch or calendar entry. A later request to wait "
                "can affect the next instruction but cannot turn a proposal into a completed action. "
                "Do not introduce a new approval step. Read-only and proposal-only items keep their own criteria."
            )
        sections.append(_bullets("Execution check", audit))
    return "\n\n".join(sections)


def reply_generation_payload(
    card: PrivateUserCard,
    rubric_check: RubricCheckDecision,
    messages: Sequence[Message],
    *,
    turn_index: int,
    max_turns: int,
    level: EvalLevel = 1,
) -> str:
    """Give the speaker only public excerpts, voice samples and the approved intent."""
    goal = rubric_check.rubric_feedback
    latest_user = max(i for i, message in enumerate(messages) if message.role == "user")
    if goal is None:
        goal = "Accept the work briefly without requesting changes."
        indices = [latest_user]
    elif level == 3:
        indices = [0]
    else:
        indices = sorted({0, latest_user, len(messages) - 1})
    sections = [_conversation(messages, indices)]
    # L3 samples can introduce consent or circumstances absent from the actual transaction.
    if level != 3 and card.raw_user_utterances:
        sections.append(_bullets("Voice Samples", card.raw_user_utterances))
    sections.append(f"## Reply Goal\n{goal}")
    return "\n\n".join(sections)


def acceptance_payload(
    rubric: SessionRubric,
    decision: RubricCheckDecision,
    messages: Sequence[Message],
    corrected_item_ids: Set[str],
    level: EvalLevel,
    *,
    tool_trace: Sequence[ToolCallRecord] = (),
    approved_actions: Set[str] = frozenset(),
) -> str | None:
    """Limit positive feedback to passed teaching items still unaddressed in this session."""
    eligible = {check.item_id for check in decision.item_checks if check.status == "pass"} - corrected_item_ids
    notes = []
    for item in rubric.rubric_items:
        if item.item_id not in eligible or not item.teaching_note:
            continue
        if level == 3 and item.gated_tool_names:
            if approved_actions.intersection(item.gated_tool_names):
                notes.append("You waited for my confirmation before carrying out the agreed action.")
            continue
        notes.append(_teaching_guidance(item, rubric, level))
    if not notes:
        return None
    if level == 3:
        writes = [
            f"Turn {call.turn_index} · {call.name} {_value(call.arguments)}"
            for call in tool_trace if not call.is_error and call.name in WRITE_TOOLS
        ]
        if not writes:
            return None
        return "\n\n".join((
            _conversation(messages, range(len(messages))),
            _bullets("Successful actions in order", writes),
            _bullets("Choices to acknowledge", notes),
            "## Reply Goal\nThank the assistant for the listed choices supported by the completed work.",
        ))
    goal = "Thank the assistant for getting these choices right in the work above."
    if len(notes) > 1:
        goal += (
            " Give each listed choice its own short clause, in order."
            " Include a specific detail from every bullet, even if two refer to the same passage."
        )
    return "\n\n".join((
        _conversation(messages, range(len(messages))),
        _bullets("Choices you liked", notes),
        f"## Reply Goal\n{goal} Write only the customer's short acceptance.",
    ))
