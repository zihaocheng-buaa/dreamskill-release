"""Score models, validation, and offline Judge payload helpers."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from ._client import StrictSchemaModel
from .dataset import RubricItem, SessionRubric
from .recorder import SessionRecord
from .tools.business_records import business_record_definitions
from .types import (
    EvalConfigError,
    EvalLevel,
    Message,
    NonEmptyText,
    Phase,
    SessionKind,
    SessionOutcome,
    SliceScoreStatus,
    StopReason,
    StrictModel,
    TokenUsage,
    UserId,
)


class RubricItemGrade(StrictSchemaModel):
    """One reported rubric item judgment, with the evidence before its status."""

    item_id: NonEmptyText
    reason: NonEmptyText
    status: Literal["pass", "fail", "not_applicable", "unscorable"]


class SessionJudgeOutput(StrictSchemaModel):
    grades: Annotated[list[RubricItemGrade], Field(min_length=1)]


class SessionScoreRecord(StrictModel):
    """Persisted offline score record for one completed session."""

    user_id: UserId
    session_id: NonEmptyText
    phase: Phase
    session_kind: SessionKind
    turns: Annotated[int, Field(ge=0)]
    max_turns: Annotated[int, Field(ge=1)]
    stop_reason: StopReason
    outcome: SessionOutcome
    unscorable_reason: str | None = None
    turn1_score_status: SliceScoreStatus
    final_score_status: SliceScoreStatus
    turn1_unscorable_reason: str | None = None
    final_unscorable_reason: str | None = None
    turn1_error: str | None = None
    final_error: str | None = None
    turn1_passed_items: Annotated[int, Field(ge=0)] | None = None
    turn1_applicable_items: Annotated[int, Field(ge=1)] | None = None
    turn1_all_passed: bool | None = None
    penalized_turns: Annotated[int, Field(ge=1)] | None = None
    q7_failed_ids: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    rubric_items: Annotated[list[RubricItem], Field(min_length=1)]
    active_facts: list[NonEmptyText] = Field(default_factory=list)
    turn1_grades: list[RubricItemGrade] | None = None
    grades: list[RubricItemGrade] | None = None
    judge_usage: TokenUsage = Field(default_factory=TokenUsage)
    turn1_judge_usage: TokenUsage = Field(default_factory=TokenUsage)
    final_judge_usage: TokenUsage = Field(default_factory=TokenUsage)
    attempts: Annotated[int, Field(ge=0)] = 0
    attempt_errors: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def _valid_score_invariants(self) -> Self:
        if self.turn1_score_status == "scored":
            if (
                self.turn1_passed_items is None
                or self.turn1_applicable_items is None
                or self.turn1_all_passed is None
            ):
                raise ValueError("turn1_score_status=='scored' requires non-null turn1 counts")
            if self.turn1_passed_items > self.turn1_applicable_items:
                raise ValueError("turn1_passed_items cannot exceed turn1_applicable_items")
            if self.turn1_all_passed and self.turn1_passed_items != self.turn1_applicable_items:
                raise ValueError("turn1_all_passed requires every applicable item to pass")
        elif (
            self.turn1_passed_items is not None
            or self.turn1_applicable_items is not None
            or self.turn1_all_passed is not None
        ):
            raise ValueError("turn1_score_status=='unscorable' requires null turn1 counts")

        if self.outcome == "unscorable":
            if self.penalized_turns is not None:
                raise ValueError("unscorable session must have penalized_turns=None")
        elif self.penalized_turns is None:
            raise ValueError("scored session must have non-null penalized_turns")
        return self


def validate_session_grades(output: SessionJudgeOutput, rubric: SessionRubric) -> None:
    """Enforce exact item_id order coverage and unconditional applicability."""
    expected_ids = [c.item_id for c in rubric.rubric_items]
    actual_ids = [g.item_id for g in output.grades]
    if actual_ids != expected_ids:
        raise ValueError("grades must cover every item_id in order")
    for item, grade in zip(rubric.rubric_items, output.grades, strict=True):
        if grade.status == "not_applicable" and item.applies_when is None:
            raise ValueError(f"unconditional item {item.item_id!r} cannot be not_applicable")


def _judge_transcript(messages: list[Message]) -> list[Message]:
    """Slice public messages up to the last assistant reply, stripping any trailing user confirmation."""
    last_assistant_idx = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=-1)
    if last_assistant_idx < 1:
        raise ValueError("judged session must contain at least one assistant reply")
    return messages[: last_assistant_idx + 1]


def _judge_payload(
    session: SessionRecord,
    rubric: SessionRubric,
    transcript: list[Message],
    *,
    evaluation_scope: Literal["turn1_scoring", "full_session_scoring"],
    level: EvalLevel = 1,
) -> dict[str, Any]:
    private_fields = {"teaching_note", "mode", "gated_tool_names"}
    if level == 3:
        private_fields.add("source_session_ids")
    payload = {
        "session_id": session.session_id,
        "phase": session.phase,
        "session_kind": session.session_kind,
        "evaluation_scope": evaluation_scope,
        "transcript": [m.model_dump() for m in transcript],
        "rubric": [c.model_dump(exclude=private_fields) for c in rubric.rubric_items],
        "active_facts": list(rubric.active_facts),
    }
    if level == 3:
        if evaluation_scope == "turn1_scoring":
            trace = [record for record in session.tool_trace if record.turn_index == 1]
            diff = session.turn1_env_diff
            turn = 1
        else:
            trace = session.tool_trace
            diff = session.final_env_diff
            turn = session.turns - session.virtual_turns
        if diff is None:
            raise EvalConfigError(
                f"Level 3 session {session.session_id!r} missing required env_diff for {evaluation_scope}"
            )
        payload["tool_trace"] = [record.model_dump(mode="json") for record in trace]
        payload["env_diff"] = diff
        evidence_turn = max(turn, max((call.turn_index for call in trace), default=0))
        approvals = [record.approval for record in session.simulator_turns if record.turn < evidence_turn and record.approval]
        if approvals:
            payload["approval_history"] = approvals
        if evidence_turn == turn:
            records = next((record.business_records for record in session.simulator_turns if record.turn == turn), None)
            if records:
                payload["business_records"] = records
                if definitions := business_record_definitions(records):
                    payload["business_record_definitions"] = definitions
    return payload
