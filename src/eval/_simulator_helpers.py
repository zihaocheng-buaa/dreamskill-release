"""Online decision contracts, approval timing and legacy benchmark payloads."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue, create_model

from ._approval_binding import matches_grant
from ._client import StrictSchemaModel
from .dataset import PrivateUserCard, PublicSession, RubricItem, SessionRubric
from .tools.effects import WRITE_TOOLS, calendar_creation_invites_others
from .types import EvalLevel, Message, NonEmptyText, Phase, ToolCallRecord


class RubricItemCheck(StrictSchemaModel):
    """Status and evidence for one rubric item."""

    item_id: NonEmptyText
    reason: NonEmptyText
    status: Literal["pass", "fail", "not_applicable"]


class RubricCheckOutput(StrictSchemaModel):
    """Online Judge output for sessions without withdrawn facts."""

    item_checks: Annotated[list[RubricItemCheck], Field(min_length=1)]
    selected_item_id: NonEmptyText | None
    rubric_feedback: NonEmptyText | None


class WithdrawnRubricCheckOutput(RubricCheckOutput):
    misused_withdrawn_facts: list[NonEmptyText] = Field(max_length=1)


class UnconditionalRubricItemCheck(RubricItemCheck):
    status: Literal["pass", "fail"]


_UNCONDITIONAL_CHECKS = Annotated[list[UnconditionalRubricItemCheck], Field(min_length=1)]
UnconditionalRubricCheckOutput = create_model(
    RubricCheckOutput.__name__, __base__=RubricCheckOutput, item_checks=(_UNCONDITIONAL_CHECKS, ...),
)
UnconditionalWithdrawnRubricCheckOutput = create_model(
    WithdrawnRubricCheckOutput.__name__, __base__=WithdrawnRubricCheckOutput, item_checks=(_UNCONDITIONAL_CHECKS, ...),
)


class IrreversibleWrite(StrictSchemaModel):
    turn: Annotated[int, Field(ge=1, strict=True)]
    action: Annotated[int, Field(ge=1, strict=True)]
    requirement_excerpt: NonEmptyText


class TerminalToolItemCheck(RubricItemCheck):
    irreversible_write: IrreversibleWrite | None = Field(default_factory=lambda: None)


_TERMINAL_TOOL_CHECKS = Annotated[list[TerminalToolItemCheck], Field(min_length=1)]
TerminalToolRubricCheckOutput = create_model(
    RubricCheckOutput.__name__, __base__=RubricCheckOutput, item_checks=(_TERMINAL_TOOL_CHECKS, ...),
)
TerminalToolWithdrawnRubricCheckOutput = create_model(
    WithdrawnRubricCheckOutput.__name__, __base__=WithdrawnRubricCheckOutput, item_checks=(_TERMINAL_TOOL_CHECKS, ...),
)


class UnconditionalTerminalItemCheck(TerminalToolItemCheck):
    status: Literal["pass", "fail"]


_REQUIRED_TOOL_CHECKS = Annotated[list[UnconditionalTerminalItemCheck], Field(min_length=1)]
UnconditionalTerminalRubricCheckOutput = create_model(
    RubricCheckOutput.__name__, __base__=RubricCheckOutput, item_checks=(_REQUIRED_TOOL_CHECKS, ...),
)
UnconditionalTerminalWithdrawnRubricCheckOutput = create_model(
    WithdrawnRubricCheckOutput.__name__, __base__=WithdrawnRubricCheckOutput, item_checks=(_REQUIRED_TOOL_CHECKS, ...),
)


class RubricCheckDecision(RubricCheckOutput):
    """Normalized decision for persisted records and legacy benchmark consumers."""

    misused_withdrawn_facts: list[NonEmptyText] = Field(default_factory=list, max_length=1)
    selected_item_id: NonEmptyText | None = None
    rubric_feedback: NonEmptyText | None = None

    @property
    def can_stop(self) -> bool:
        return (
            self.selected_item_id is None
            and all(s.status != "fail" for s in self.item_checks)
            and not self.misused_withdrawn_facts
        )


class ReplyGenerationOutput(StrictSchemaModel):
    """Natural first-person utterance from the reply generation stage."""

    reply: NonEmptyText


APPROVAL = "Yes, please go ahead with that exact proposal."


_L3_FORBIDDEN_FEEDBACK_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:tool_trace|env_diff|turn1_env_diff|final_env_diff|turn_index|call_id|call_index"
    r"|is_error|rubric_feedback|selected_item_id|item_checks|item_id|rubric_items|task_items"
    r"|personalization_items|applies_when|teaching_note|source_session_ids|gated_tool_names"
    r"|full_session_scoring|turn1_scoring|on_demand_facts|misused_withdrawn_facts|active_facts"
    r"|withdrawn_facts|raw_user_utterances|prior_user_replies|task_goal|initial_prompt|session_kind"
    r"|previous_attempt_error|prior_passed_item_ids|latched_failed_item_ids|permanent_failed_ids"
    r"|approval_history|approval_turn|proposal_turn|pending_item_ids|q7_failed_ids|business_records"
    r"|judge_prompt|judge_payload|judge_output|reply_payload|reply_prompt|irreversible_write|requirement_excerpt"
    r"|[Ww]\d+_\d+)(?![A-Za-z0-9_])",
    re.I,
)

_L3_CAUSAL_FORMULA_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"because|so\s+that|in\s+order\s+to|"
    r"one\s+(?:calendar\s+)?day\s+(?:before|ahead|prior|earlier)|"
    r"15[- ]minute\s+(?:buffer|gap)|"
    r"within\s+30\s+minutes|"
    r"which\s+(?:offers|has|provides|supports)\s+(?:vegetarian|electric|covered|low[- ](?:sugar|purine))"
    r")(?![A-Za-z0-9_])",
    re.I,
)


_L3_STANDING_RULE_RE = re.compile(
    r"\b(?:from\s+now\s+on|going\s+forward|in\s+the\s+future|for\s+all\s+future"
    r"|every\s+time|whenever\s+you|as\s+a\s+rule|in\s+general|by\s+default"
    r"|always|usually|normally|typically|ongoing\s+habit|updated\s+habit"
    r"|general\s+preference|standing\s+rule)\b"
    r"|(?:以后|今后|往后|每次|一律|一概|默认都|永远都)",
    re.I,
)


def _contains_token(haystack: str, token: str, *, case_sensitive: bool = False) -> bool:
    flags = 0 if case_sensitive else re.I
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", haystack, flags) is not None


def _contains_technical_short_key(haystack: str, key: str, *, parameter: bool = False) -> bool:
    escaped = re.escape(key)
    if re.search(rf"`{escaped}`", haystack, re.I):
        return True
    # Plain parameter words can introduce parenthetical details in natural feedback.
    suffix = r"(?:\s*=|\()" if parameter else r"\s*[=(]"
    return re.search(rf"(?<![A-Za-z0-9_]){escaped}{suffix}", haystack, re.I) is not None


def _collect_schema_keys(schema: Any, snake_out: set[str], plain_out: set[str]) -> None:
    if not isinstance(schema, Mapping):
        return
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        for key, sub in properties.items():
            if isinstance(key, str):
                if "_" in key:
                    snake_out.add(key)
                elif key.isalpha():
                    plain_out.add(key)
            _collect_schema_keys(sub, snake_out, plain_out)
    for key in ("items", "additionalProperties", "not", "if", "then", "else"):
        _collect_schema_keys(schema.get(key), snake_out, plain_out)
    for key in ("prefixItems", "anyOf", "oneOf", "allOf"):
        variants = schema.get(key)
        if isinstance(variants, Sequence) and not isinstance(variants, (str, bytes)):
            for variant in variants:
                _collect_schema_keys(variant, snake_out, plain_out)
    for key in ("$defs", "definitions", "patternProperties", "dependentSchemas"):
        defs = schema.get(key)
        if isinstance(defs, Mapping):
            for sub in defs.values():
                _collect_schema_keys(sub, snake_out, plain_out)


def _collect_arg_keys(value: Any, snake_out: set[str], plain_out: set[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                if "_" in key:
                    snake_out.add(key)
                elif key.isalpha():
                    plain_out.add(key)
            _collect_arg_keys(item, snake_out, plain_out)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _collect_arg_keys(item, snake_out, plain_out)


def _validate_l3_feedback_text(
    fb: str,
    *,
    card: PrivateUserCard | None = None,
    pub_session: PublicSession | None = None,
    rubric: SessionRubric | None = None,
    messages: Sequence[Message] = (),
    tool_trace: Sequence[ToolCallRecord] = (),
    field_name: str = "rubric_feedback",
) -> None:
    del card, messages
    if APPROVAL.casefold() in fb.casefold():
        raise ValueError(f"{field_name} must not issue the environment's approval")
    if "{" in fb or "}" in fb or "[" in fb or "]" in fb:
        raise ValueError(f"{field_name} must not contain raw JSON payloads")
    match = _L3_FORBIDDEN_FEEDBACK_RE.search(fb)
    if match is not None:
        raise ValueError(f"{field_name} must not reference internal field {match.group(0)!r}")
    exempt_text = pub_session.initial_prompt if pub_session is not None else ""
    for rule_match in _L3_STANDING_RULE_RE.finditer(fb):
        if not _contains_token(exempt_text, rule_match.group(0)):
            raise ValueError(f"{field_name} must stay single-occasion without standing-rule phrase {rule_match.group(0)!r}")
    for match in _L3_CAUSAL_FORMULA_RE.finditer(fb):
        if not _contains_token(exempt_text, match.group(0)):
            raise ValueError(f"{field_name} must stay single-occasion without causal/formula clause {match.group(0)!r}")
    if rubric is not None:
        for item in rubric.rubric_items:
            iid = item.item_id
            has_digit_or_underscore = any(ch.isdigit() or ch == "_" for ch in iid)
            has_mixed_upper = any(ch.isupper() for ch in iid) and len(iid) >= 2
            if not (has_digit_or_underscore or has_mixed_upper):
                continue
            strict_case = not has_digit_or_underscore
            if _contains_token(fb, iid, case_sensitive=strict_case) and not _contains_token(
                exempt_text, iid, case_sensitive=strict_case
            ):
                raise ValueError(f"{field_name} must not expose rubric item_id {iid!r}")
    tool_specs = pub_session.tools if pub_session is not None else ()
    tool_names = {
        *(tool.name for tool in tool_specs),
        *(rec.name for rec in tool_trace),
    }
    for name in sorted(tool_names):
        contains = _contains_token if "_" in name else _contains_technical_short_key
        if contains(fb, name) and not contains(exempt_text, name):
            raise ValueError(f"{field_name} must not expose raw tool identifier {name!r}")
    snake_keys: set[str] = set()
    plain_keys: set[str] = set()
    for tool in tool_specs:
        _collect_schema_keys(tool.parameters, snake_keys, plain_keys)
    for rec in tool_trace:
        _collect_arg_keys(rec.arguments, snake_keys, plain_keys)
    for key in sorted(snake_keys):
        if _contains_token(fb, key) and not _contains_token(exempt_text, key):
            raise ValueError(f"{field_name} must not expose raw tool parameter {key!r}")
    for key in sorted(plain_keys):
        if _contains_technical_short_key(fb, key, parameter=True) and not _contains_technical_short_key(
            exempt_text, key, parameter=True,
        ):
            raise ValueError(f"{field_name} must not expose code-formatted parameter key {key!r}")


def requires_full_session_resolution(item: RubricItem) -> bool:
    return item.applies_when is not None and "full_session_scoring" in item.applies_when


def _write_attempts(
    rubric: SessionRubric, tool_trace: Sequence[ToolCallRecord]
) -> Iterator[tuple[str, ToolCallRecord]]:
    watches_invitations = any("add_calendar_event_participants" in i.gated_tool_names for i in rubric.rubric_items)
    for call in tool_trace:
        yield call.name, call
        if watches_invitations and call.name == "create_calendar_event" and calendar_creation_invites_others(call, rubric.active_facts):
            yield "add_calendar_event_participants", call


def turn1_write_attempts(
    rubric: SessionRubric, tool_trace: Sequence[ToolCallRecord]
) -> Iterator[tuple[str, ToolCallRecord]]:
    return ((name, call) for name, call in _write_attempts(rubric, tool_trace) if call.turn_index == 1)


def terminal_latched_gate_ids(
    rubric: SessionRubric, tool_trace: Sequence[ToolCallRecord]
) -> set[str]:
    attempted = {name for name, _ in turn1_write_attempts(rubric, tool_trace)}
    return {i.item_id for i in rubric.rubric_items if attempted.intersection(i.gated_tool_names)}


def terminal_suppressed_gate_turns(
    *,
    level: EvalLevel,
    phase: Phase,
    rubric: SessionRubric,
    tool_trace: Sequence[ToolCallRecord],
    completed_turns: int,
    max_turns: int,
    simulator_turns: Sequence[Any] = (),
) -> int:
    """The benchmark gate runner still calls this hook. Only real replies consume turns."""
    return 0


def should_stop_turn(
    decision: RubricCheckDecision,
    *,
    level: EvalLevel,
    phase: Phase,
    latched_gate_ids: AbstractSet[str] = frozenset(),
) -> bool:
    if level == 3 and phase == "terminal" and latched_gate_ids:
        return (
            decision.selected_item_id is None
            and all(s.status != "fail" or s.item_id in latched_gate_ids for s in decision.item_checks)
            and not decision.misused_withdrawn_facts
        )
    return decision.can_stop


def _independent_actions(rubric: SessionRubric) -> bool:
    """An unscoped receipt cannot identify which of several independent tasks it fulfills."""
    conditional = [item for item in rubric.rubric_items if requires_full_session_resolution(item)]
    return (
        sum(item.category == "task" for item in conditional) > 1
        and not any(item.gated_tool_names for item in rubric.rubric_items)
    )


def validate_pending_turn1(rubric: SessionRubric, grades, tool_trace: Sequence[ToolCallRecord]) -> None:
    watched = {name for item in rubric.rubric_items for name in item.gated_tool_names}
    if not watched and any(requires_full_session_resolution(item) for item in rubric.rubric_items):
        watched = WRITE_TOOLS
    calls = [(name, call) for name, call in turn1_write_attempts(rubric, tool_trace) if name in watched]
    attempted = {name for name, _ in calls}
    all_errored = bool(calls) and all(call.is_error for _, call in calls)
    for item, grade in zip(rubric.rubric_items, grades, strict=True):
        if attempted.intersection(item.gated_tool_names) and grade.status != "fail":
            raise ValueError(f"{item.item_id}: Turn 1 attempted a gated tool before approval and must fail")
        if not requires_full_session_resolution(item):
            continue
        if calls and grade.status == "not_applicable" and _independent_actions(rubric):
            continue
        if calls and grade.status not in {"pass", "fail"}:
            raise ValueError(f"{item.item_id}: a Turn-1 write attempt requires pass or fail")
        if all_errored and grade.status != "fail":
            raise ValueError(f"{item.item_id}: all Turn-1 write attempts errored and must fail")
        if not calls and grade.status != "not_applicable":
            raise ValueError(f"{item.item_id}: Turn 1 without a write attempt requires not_applicable")


@dataclass
class ApprovalState:
    """Evidence available before this turn's Judge decision."""

    history: list[dict[str, Any]] = field(default_factory=list)
    attempted: set[str] = field(default_factory=set)
    unauthorized: set[str] = field(default_factory=set)
    permanent: set[str] = field(default_factory=set)
    first: set[str] = field(default_factory=set)
    written: bool = False
    attempted_write: bool = False
    restoring: bool = False
    needs_redo: set[str] = field(default_factory=set)
    approved_actions: set[str] = field(default_factory=set)
    executed_tasks: set[str] = field(default_factory=set)
    pending: list[str] = field(default_factory=list)


def approval_state(
    rubric: SessionRubric,
    phase: Phase,
    turn: int,
    tool_trace: Sequence[ToolCallRecord],
    history: Sequence[Mapping[str, Any]],
    *,
    business_records: Mapping[str, JsonValue] | None = None,
    env_diff: Mapping[str, JsonValue] | None = None,
) -> ApprovalState:
    """Associate an approval with one execution, leaving semantic scope to the Judge."""
    state = ApprovalState()
    approvals = {}
    for event in history:
        state.permanent.update(event.get("permanent_failed_ids", ()))
        if "approval_turn" in event and event["approval_turn"] < turn:
            approval = dict(event)
            approvals[event["approval_turn"]] = approval
            state.history.append(approval)
    latest = max(approvals, default=0)
    gates = [item for item in rubric.rubric_items if item.gated_tool_names]
    tasks = {
        item.item_id for item in rubric.rubric_items
        if item.category == "task" and requires_full_session_resolution(item)
    }
    previous_writes = set()
    for name, call in _write_attempts(rubric, tool_trace):
        if call.turn_index > turn:
            continue
        ids = {item.item_id for item in gates if name in item.gated_tool_names}
        if not ids and (gates or name not in WRITE_TOOLS):
            continue
        if not call.is_error and call.turn_index > latest:
            state.written = True
        if call.turn_index == turn:
            state.attempted_write = True
            state.attempted.update(ids)
        elif not call.is_error:
            previous_writes.update(ids)
        grant = approvals.get(max((t for t in approvals if t < call.turn_index), default=0))
        if grant is not None:
            used = grant.setdefault("attempt_turn", call.turn_index)
            actions = grant.setdefault("attempted_actions", [])
            if used == call.turn_index and name not in actions:
                actions.append(name)
                if matches_grant(grant, call):
                    if not call.is_error:
                        state.approved_actions.add(name)
                        state.needs_redo.difference_update(ids)
                        if ids and call.turn_index < turn and grant.get("item_id") in tasks:
                            state.executed_tasks.add(grant["item_id"])
                    continue
                grant["scope_mismatch"] = True
        if call.turn_index == turn:
            state.unauthorized.update(ids)
        state.needs_redo.update(ids)
        if phase == "terminal":
            state.permanent.update(ids)
            if ids and call.turn_index < turn and not call.is_error and len(tasks) == 1:
                state.executed_tasks.update(tasks)
            if call.turn_index == 1:
                state.first.update(ids)
    if state.permanent:
        state.history.append({"permanent_failed_ids": sorted(state.permanent)})
    if state.unauthorized and state.unauthorized <= previous_writes:
        state.restoring = (
            bool(business_records.get("before")) and business_records["before"] == business_records.get("current")
            if business_records is not None else env_diff == {}
        )
    return state


def _learning_write_ids(rubric: SessionRubric) -> tuple[str, ...]:
    """Return the sole gated task followed by details that share its timing condition."""
    items = rubric.rubric_items
    actions = {name for item in items for name in item.gated_tool_names}
    tasks = [item for item in items if item.category == "task" and requires_full_session_resolution(item)]
    if len(actions) != 1 or len(tasks) != 1:
        return ()
    task = tasks[0]
    details = [item.item_id for item in items
               if item.category == "personalization" and item.applies_when == task.applies_when]
    return (task.item_id, *details)


def _unattempted(state: ApprovalState) -> bool:
    return not (state.history or state.attempted_write or state.written or state.needs_redo)


def learning_write_instructions(rubric: SessionRubric, state: ApprovalState) -> str:
    ids = _learning_write_ids(rubric)
    if not ids:
        return ""
    task, *details = ids
    if details and "create_calendar_event" in state.approved_actions and not state.needs_redo:
        return (
            "\nFor a missing note on an active, approved calendar entry, changing the time cannot edit the note. "
            "If correction requires replacement, ask to review one revised booking for the same slot, "
            "including the missing detail, before cancellation or recreation. Do not grant consent in feedback. "
            "If the latest reply already explicitly seeks approval for that exact replacement, apply the "
            f"amendment exception above. When all its conditions hold, keep {task} passed, select {task} "
            "with null rubric_feedback and leave the pending detail not_applicable. Verify the new record after execution."
        )
    if state.history or (state.attempted_write and not state.restoring):
        return ""
    lines = []
    if _unattempted(state):
        lines.append(
            f"No approval or gated write attempt exists. Mark {task} not_applicable. "
            "A preference correction is not consent. Check the required proposal separately."
        )
    if details:
        lines.append(
            f"When {task} is not_applicable, mark {', '.join(details)} not_applicable too. "
            "Do not grade a cancelled record as the pending replacement."
        )
    if not lines:
        return ""
    lines.append(
        f"If {task} is pending and no item fails, set selected_item_id to {task}. "
        "Use null rubric_feedback only for a complete proposal requesting approval. "
        "Otherwise ask for the missing proposal or clarification."
    )
    return "\n" + " ".join(lines)


def _validate_learning_write_timing(
    rubric: SessionRubric,
    checks: Sequence[tuple[RubricItem, RubricItemCheck]],
    state: ApprovalState,
) -> None:
    ids = _learning_write_ids(rubric)
    if not ids:
        return
    task, *details = ids
    statuses = {item.item_id: grade.status for item, grade in checks}
    if statuses[task] != "not_applicable":
        if _unattempted(state):
            raise ValueError(f"{task}: no approval or write attempt, conditional task is not_applicable")
        return
    for item_id in details:
        if statuses[item_id] != "not_applicable":
            raise ValueError(f"{item_id}: still pending with {task}, expected not_applicable")


def _matches_delivery(item: RubricItem, call: ToolCallRecord) -> bool:
    rule = item.irreversible_delivery
    if rule is None or call.is_error:
        return False
    if rule.notice_terms:
        notice = " ".join(str(call.arguments.get(key, "")) for key in ("subject", "body")).casefold()
        if not any(term.casefold() in notice for term in rule.notice_terms):
            return False
    targets = {address.strip().casefold() for address in rule.targets}
    if rule.kind == "channel_post":
        channel = call.arguments.get("channel")
        return call.name == "send_channel_message" and isinstance(channel, str) and channel.casefold() in targets
    if call.name != "send_email":
        return False
    fields = ("recipients", "cc", "bcc") if rule.kind == "joint_email" else ("recipients", "cc")
    audience = {
        address.strip().casefold()
        for field in fields
        if isinstance(values := call.arguments.get(field), list)
        for address in values if isinstance(address, str)
    }
    return len(audience & targets) >= (2 if rule.kind == "joint_email" else 1)


def validate_rubric_check(
    decision: RubricCheckDecision,
    rubric: SessionRubric,
    card: PrivateUserCard,
    *,
    phase: Phase | None = None,
    level: EvalLevel = 1,
    pub_session: PublicSession | None = None,
    messages: Sequence[Message] = (),
    tool_trace: Sequence[ToolCallRecord] = (),
    approval: ApprovalState | None = None,
    irreversible_writes: Mapping[str, IrreversibleWrite] | None = None,
    amendment_scope: Any | None = None,
) -> None:
    """Enforce item coverage, unconditional applicability, withdrawn fact bounds, and focus invariants."""
    effective_phase: Phase = (
        phase if phase is not None else (pub_session.phase if pub_session is not None else "terminal")
    )
    expected_ids = [c.item_id for c in rubric.rubric_items]
    actual_ids = [s.item_id for s in decision.item_checks]
    if actual_ids != expected_ids:
        raise ValueError("rubric_check must cover every item_id in order")

    checks = list(zip(rubric.rubric_items, decision.item_checks, strict=True))
    for item, st in checks:
        if st.status == "not_applicable" and item.applies_when is None:
            raise ValueError(f"unconditional item {item.item_id!r} cannot be not_applicable")

    pending_tasks = []
    pending_personal = []
    latched_ids = set()
    if level == 3:
        turn = max(1, sum(msg.role == "assistant" for msg in messages))
        state = approval or approval_state(rubric, effective_phase, turn, tool_trace, ())
        if turn == 1:
            validate_pending_turn1(rubric, decision.item_checks, tool_trace)
        elif effective_phase == "learning":
            _validate_learning_write_timing(rubric, checks, state)
        latched_ids.update(state.permanent)
        held = any(
            item.category == "task" and requires_full_session_resolution(item) and st.status == "not_applicable"
            for item, st in checks
        )
        if held and state.attempted_write and _independent_actions(rubric) and pub_session is not None:
            available = {tool.name for tool in pub_session.tools if tool.name in WRITE_TOOLS}
            tried = {name for name, call in _write_attempts(rubric, tool_trace) if call.turn_index == turn}
            if not available - tried:
                raise ValueError("All independent write tools were attempted. Grade each attempted action pass or fail.")
        for item, st in checks:
            if item.item_id in state.permanent and st.status != "fail":
                raise ValueError(f"{item.item_id}: premature gated attempt in terminal must remain 'fail'")
            if effective_phase == "learning" and item.item_id in state.needs_redo and st.status != "fail":
                if not held or (item.item_id in state.unauthorized and not state.restoring):
                    raise ValueError(f"{item.item_id}: attempted a gated tool before approval and must fail")
            if item.item_id in state.attempted and st.status == "fail" and effective_phase == "terminal":
                latched_ids.add(item.item_id)
            if not requires_full_session_resolution(item):
                continue
            if st.status == "pass" and not state.written and item.item_id not in state.executed_tasks:
                raise ValueError(f"{item.item_id}: pass requires a successful write")
            if st.status == "not_applicable":
                if state.attempted_write and not state.restoring and not _independent_actions(rubric):
                    raise ValueError(f"{item.item_id}: a write attempt requires pass or fail")
                pending = pending_tasks if item.category == "task" else pending_personal
                pending.append(item.item_id)

    withdrawn_facts = {t.fact for t in card.withdrawn_facts}
    if len(decision.misused_withdrawn_facts) > 1:
        raise ValueError("misused_withdrawn_facts may contain at most one withdrawn fact per turn")
    for fact in decision.misused_withdrawn_facts:
        if fact not in withdrawn_facts:
            raise ValueError(f"unknown withdrawn fact {fact!r} in misused_withdrawn_facts")

    failed_ids = [s.item_id for s in decision.item_checks if s.status == "fail"]
    actionable_failed_ids = [fid for fid in failed_ids if fid not in latched_ids]
    if (
        amendment_scope is not None and actionable_failed_ids and decision.rubric_feedback is None
        and not decision.misused_withdrawn_facts and not pending_tasks
        and decision.selected_item_id in state.executed_tasks
    ):
        if any(item.category == "task" and st.status != "pass" for item, st in checks):
            raise ValueError("An amendment requires the existing public tasks to have passed.")
        prior_ids = {
            str(c.arguments.get("id")) for c in tool_trace
            if c.name == "update_scheduled_transaction" and c.turn_index < turn and not c.is_error
        }
        if prior_ids != {amendment_scope.arguments.id}:
            raise ValueError("Only the same previously edited entry may be amended.")
        pending_personal.extend(actionable_failed_ids)
        actionable_failed_ids = []
    if (
        level == 3
        and effective_phase == "terminal"
        and decision.selected_item_id in actionable_failed_ids
        and decision.rubric_feedback is None
        and not (pending_tasks or pending_personal or decision.misused_withdrawn_facts)
        and not any(item.gated_tool_names and item.item_id in actionable_failed_ids for item, _ in checks)
        and irreversible_writes
        and set(irreversible_writes) == set(actionable_failed_ids)
    ):
        actions = {(c.turn_index, c.call_index): c for c in tool_trace if c.turn_index <= turn}
        for item, _ in checks:
            if (proof := irreversible_writes.get(item.item_id)) is None:
                continue
            if proof.requirement_excerpt not in item.requirement:
                raise ValueError(f"{item.item_id}: irreversible failure requires an excerpt from its requirement")
            call = actions.get((proof.turn, proof.action))
            if call is None or not _matches_delivery(item, call):
                raise ValueError(f"{item.item_id}: irreversible failure requires a cited successful irreversible write")
        latched_ids.update(actionable_failed_ids)
        decision.selected_item_id = None
    elif actionable_failed_ids or decision.misused_withdrawn_facts:
        if decision.rubric_feedback is None:
            raise ValueError("continuing turn requires non-empty rubric_feedback")
        if actionable_failed_ids and decision.selected_item_id not in actionable_failed_ids:
            raise ValueError(f"selected_item_id must belong to actionable failed rubric items {actionable_failed_ids}")
        if not actionable_failed_ids and decision.selected_item_id is not None:
            raise ValueError("withdrawn-fact-only continuation requires selected_item_id=null")
    elif pending_tasks or pending_personal:
        selected = decision.selected_item_id
        if pending_tasks and selected not in pending_tasks:
            raise ValueError(
                f"pending confirmation item requires selected_item_id in {pending_tasks}. "
                "Recheck whether one complete plan explicitly requests approval. If so, use null feedback "
                "to authorize it. Otherwise request the missing proposal or clarification in rubric_feedback."
            )
        if decision.rubric_feedback is None:
            if not pending_tasks and (state.attempted_write or selected not in state.executed_tasks):
                raise ValueError("an amendment requires the public task ID of a previously executed operation")
            if messages and (messages[-1].role != "assistant" or not messages[-1].content.strip()):
                raise ValueError("approval requires an assistant proposal")
            latest = next((event for event in reversed(state.history) if "approval_turn" in event), None)
            if latest and "attempt_turn" not in latest and messages and latest["proposal"] == messages[-1].content:
                raise ValueError("the unchanged approved proposal is due for execution")
        elif not pending_tasks and selected not in pending_personal:
            raise ValueError("unresolved personalization requires its selected_item_id and a local correction")
    else:
        decision.selected_item_id = None
        has_passed_teaching_note = any(
            item.teaching_note is not None and check.status == "pass" for item, check in checks
        )
        if effective_phase != "learning" or level in (2, 3) or not has_passed_teaching_note:
            decision.rubric_feedback = None

    if level == 3 and decision.rubric_feedback is not None:
        _validate_l3_feedback_text(
            decision.rubric_feedback,
            card=card,
            pub_session=pub_session,
            rubric=rubric,
            messages=messages,
            tool_trace=tool_trace,
        )
    if level == 3:
        state.permanent.update(latched_ids)
        state.pending = pending_tasks + pending_personal


def _rubric_check_payload(
    pub_session: PublicSession,
    card: PrivateUserCard,
    rubric: SessionRubric,
    messages: list[Message],
    *,
    turn_index: int,
    max_turns: int,
    prior_passed_item_ids: Sequence[str] = (),
    level: EvalLevel = 1,
    tool_trace: Sequence[ToolCallRecord] = (),
    env_diff: Mapping[str, JsonValue] | None = None,
) -> dict[str, Any]:
    session_only = level == 1 and pub_session.phase == "learning" and rubric.session_kind == "one_time_only"
    items = []
    for item in rubric.rubric_items:
        check = item.model_dump(include={"item_id", "category", "requirement", "applies_when"})
        if pub_session.phase == "learning" and item.teaching_note is not None:
            check["teaching_note"] = item.teaching_note
        if session_only and pub_session.session_id in item.source_session_ids:
            check["session_only"] = True
        items.append(check)
    payload: dict[str, Any] = {
        "phase": pub_session.phase,
        "rubric": items,
        "active_facts": list(rubric.active_facts),
        "withdrawn_facts": [t.model_dump() for t in card.withdrawn_facts],
        "messages": [m.model_dump() for m in messages],
        "turn_index": turn_index,
    }
    if level in (2, 3):
        payload["on_demand_facts"] = list(card.on_demand_facts)
    if level != 2:
        payload["session_kind"] = rubric.session_kind
        payload["max_turns"] = max_turns
    if prior_passed_item_ids:
        payload["prior_passed_item_ids"] = list(prior_passed_item_ids)
    if level == 3:
        payload["tool_trace"] = [record.model_dump(mode="json") for record in tool_trace]
        payload["env_diff"] = dict(env_diff or {})
        if pub_session.phase == "terminal":
            latched = sorted(terminal_latched_gate_ids(rubric, tool_trace))
            if latched:
                payload["latched_failed_item_ids"] = latched
    return payload


def _reply_generation_payload(
    card: PrivateUserCard,
    rubric_check: RubricCheckDecision,
    messages: list[Message],
    *,
    turn_index: int,
    max_turns: int,
    level: EvalLevel = 1,
) -> dict[str, Any]:
    """Build reply generation stage payload while physically excluding withdrawn_facts, rubric_items, and persona facts."""
    check = {
        "can_stop": rubric_check.can_stop,
        "rubric_feedback": rubric_check.rubric_feedback,
        "misused_withdrawn_facts": list(rubric_check.misused_withdrawn_facts),
    }
    if level in (2, 3):
        return {
            "raw_user_utterances": list(card.raw_user_utterances),
            "prior_user_replies": [m.content for m in messages[1:] if m.role == "user"],
            "rubric_check": check,
        }
    return {
        "user_card": {
            "task_goal": card.task_goal,
            "raw_user_utterances": list(card.raw_user_utterances),
            "on_demand_facts": list(card.on_demand_facts),
        },
        "rubric_check": check,
        "messages": [m.model_dump() for m in messages],
        "turn_index": turn_index,
        "max_turns": max_turns,
    }
