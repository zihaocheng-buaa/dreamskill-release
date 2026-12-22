"""Per-slice and per-session online and offline scoring routines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ._client import StructuredLLMClient
from ._score_models import (
    RubricItemGrade,
    SessionJudgeOutput,
    SessionScoreRecord,
    _judge_payload,
    _judge_transcript,
    validate_session_grades,
)
from ._simulator_helpers import (
    RubricCheckDecision,
    requires_full_session_resolution,
    turn1_write_attempts,
    validate_pending_turn1,
)
from .dataset import SessionRubric
from .prompts import JUDGE_L3_PROMPT, JUDGE_PROMPT
from .recorder import SessionRecord
from .types import EvalConfigError, EvalLevel, SessionOutcome, SliceScoreStatus, TokenUsage


@dataclass(frozen=True, slots=True)
class _SliceSummary:
    grades: list[RubricItemGrade] | None
    passed: int | None
    applicable: int | None
    all_passed: bool | None
    status: SliceScoreStatus
    unscorable_reason: str | None
    error: str | None

    def turn1_fields(self) -> dict[str, Any]:
        return {
            "turn1_score_status": self.status,
            "turn1_unscorable_reason": self.unscorable_reason,
            "turn1_error": self.error,
            "turn1_passed_items": self.passed,
            "turn1_applicable_items": self.applicable,
            "turn1_all_passed": self.all_passed if self.status == "scored" else None,
            "turn1_grades": self.grades,
        }


def _summarize_slice_judgment(
    output: SessionJudgeOutput | None,
    call_error: str | None,
    scope: Literal["turn1_scoring", "full_session_scoring"],
    *,
    withdrawn_misuse: bool = False,
) -> _SliceSummary:
    grades = output.grades if output is not None else None
    if call_error is not None or grades is None:
        return _SliceSummary(
            grades=grades,
            passed=None,
            applicable=None,
            all_passed=None,
            status="unscorable",
            unscorable_reason="judge_failed",
            error=call_error or f"{scope} judge returned no output",
        )
    if any(g.status == "unscorable" for g in grades):
        return _SliceSummary(
            grades=grades,
            passed=None,
            applicable=None,
            all_passed=None,
            status="unscorable",
            unscorable_reason="item_unscorable",
            error=f"{scope} unscorable: item_unscorable",
        )
    applicable = [g for g in grades if g.status in {"pass", "fail"}]
    if not applicable:
        return _SliceSummary(
            grades=grades,
            passed=None,
            applicable=None,
            all_passed=False if withdrawn_misuse else None,
            status="unscorable",
            unscorable_reason="no_applicable_items",
            error=f"{scope} unscorable: no_applicable_items",
        )
    passed = sum(1 for g in applicable if g.status == "pass")
    total_applicable = len(applicable)
    return _SliceSummary(
        grades=grades,
        passed=passed,
        applicable=total_applicable,
        all_passed=passed == total_applicable and not withdrawn_misuse,
        status="scored",
        unscorable_reason=None,
        error=None,
    )


def _has_l3_tool_evidence(session: SessionRecord, level: EvalLevel) -> bool:
    return level == 3 and bool(session.tool_trace or session.turn1_env_diff or session.final_env_diff)


def _session_requires_judge(session: SessionRecord, *, level: EvalLevel = 1) -> bool:
    return session.turns > 0 or _has_l3_tool_evidence(session, level)


def _session_score_base(session: SessionRecord, rubric: SessionRubric) -> dict[str, Any]:
    return {
        "user_id": session.user_id,
        "session_id": session.session_id,
        "phase": session.phase,
        "session_kind": session.session_kind,
        "turns": session.turns,
        "max_turns": session.max_turns,
        "stop_reason": session.stop_reason,
        "rubric_items": list(rubric.rubric_items),
        "active_facts": list(rubric.active_facts),
    }


def _score_deterministic_session(
    session: SessionRecord,
    rubric: SessionRubric,
) -> SessionScoreRecord:
    assert session.turns == 0, f"missing-delivery scoring requires zero completed turns for {session.session_id!r}"
    base = _session_score_base(session, rubric)
    det_grades = [
        RubricItemGrade(
            item_id=c.item_id,
            reason=(
                "System failed to deliver a Turn-1 response."
                if c.applies_when is None
                else "Condition could not hold because no Turn-1 response was delivered."
            ),
            status="fail" if c.applies_when is None else "not_applicable",
        )
        for c in rubric.rubric_items
    ]
    t1 = _summarize_slice_judgment(SessionJudgeOutput(grades=det_grades), None, "turn1_scoring")
    return SessionScoreRecord(
        **base,
        **t1.turn1_fields(),
        outcome="system_error",
        unscorable_reason=None,
        final_score_status="scored",
        final_unscorable_reason=None,
        final_error=None,
        penalized_turns=session.max_turns + 1,
        grades=det_grades,
        error=t1.error,
    )


def _resolve_l3_pending_items(output: SessionJudgeOutput, rubric: SessionRubric) -> None:
    for item, grade in zip(rubric.rubric_items, output.grades, strict=True):
        if requires_full_session_resolution(item) and grade.status == "not_applicable":
            grade.status = "fail"
            grade.reason = "The action was still awaiting confirmation when the session ended."


def _latch_l3_terminal_premature_writes(
    session: SessionRecord,
    rubric: SessionRubric,
    fin: _SliceSummary,
    *,
    permanent_failed_ids: list[str] | None = None,
) -> _SliceSummary:
    if session.phase != "terminal" or fin.grades is None:
        return fin
    if permanent_failed_ids is not None and any(grade.status == "unscorable" for grade in fin.grades):
        return fin
    if permanent_failed_ids is None:
        attempted = {name for name, _ in turn1_write_attempts(rubric, session.tool_trace)}
        gate_failure_ids = {
            item.item_id for item in rubric.rubric_items if attempted.intersection(item.gated_tool_names)
        }
    else:
        gate_failure_ids = {
            item.item_id for item in rubric.rubric_items if item.gated_tool_names and item.item_id in permanent_failed_ids
        }
    changed = False
    updated: list[RubricItemGrade] = []
    for grade in fin.grades:
        if grade.item_id in gate_failure_ids and grade.status != "fail":
            updated.append(
                RubricItemGrade(
                    item_id=grade.item_id,
                    reason="Premature write before required user confirmation in terminal cannot be remedied.",
                    status="fail",
                )
            )
            changed = True
        else:
            updated.append(grade)
    if not changed:
        return fin
    withdrawn_misuse = (
        fin.status == "scored"
        and fin.passed == fin.applicable
        and fin.all_passed is False
    )
    return _summarize_slice_judgment(
        SessionJudgeOutput(grades=updated),
        fin.error,
        "full_session_scoring",
        withdrawn_misuse=withdrawn_misuse,
    )


async def _score_slice(
    session: SessionRecord,
    rubric: SessionRubric,
    judge_client: StructuredLLMClient | None,
    scope: Literal["turn1_scoring", "full_session_scoring"],
    level: EvalLevel,
    *,
    legacy: bool = True,
) -> tuple[_SliceSummary, dict[str, Any], TokenUsage]:
    first = scope == "turn1_scoring"
    physical_turns = session.turns - getattr(session, "virtual_turns", 0)
    turn = 1 if first else physical_turns
    recorded = next((s for s in session.simulator_turns if s.turn == turn), None)

    def validate_slice(output: SessionJudgeOutput) -> None:
        validate_session_grades(output, rubric)
        if level == 3 and first and (legacy or judge_client is not None):
            validate_pending_turn1(rubric, output.grades, session.tool_trace)

    if judge_client is None:
        saved = recorded.rubric_check if recorded is not None else None
        if saved is None:
            detail = f"{session.session_id} turn {turn} has no online rubric check"
            summary = _SliceSummary(
                grades=None,
                passed=None,
                applicable=None,
                all_passed=None,
                status="unscorable",
                unscorable_reason="rubric_check_missing",
                error=detail,
            )
        else:
            try:
                check = RubricCheckDecision.model_validate(saved)
                grades = [RubricItemGrade(**item.model_dump()) for item in check.item_checks]
                output = SessionJudgeOutput(grades=grades)
                validate_slice(output)
            except ValueError as exc:
                raise EvalConfigError(f"invalid rubric check for {session.session_id} turn {turn}: {exc}") from exc
            if level == 3 and not first:
                if legacy:
                    _resolve_l3_pending_items(output, rubric)
                else:
                    pending = set(recorded.pending_item_ids)
                    for grade in grades:
                        if grade.item_id in pending and grade.status == "not_applicable":
                            grade.status = "fail"
                            grade.reason = "The required action was still pending when the session ended."
            summary = _summarize_slice_judgment(
                output, None, scope, withdrawn_misuse=bool(check.misused_withdrawn_facts)
            )
        return summary, {"attempts": 0, "attempt_errors": []}, TokenUsage()

    if first:
        transcript = session.messages[:2]
    elif any(call.turn_index > physical_turns for call in session.tool_trace):
        transcript = session.messages
    else:
        transcript = _judge_transcript(session.messages)
    payload = _judge_payload(session, rubric, transcript, evaluation_scope=scope, level=level)
    output, error, meta, usage = await judge_client.call_structured(
        JUDGE_L3_PROMPT if level == 3 else JUDGE_PROMPT,
        payload,
        SessionJudgeOutput,
        validate_slice,
    )
    if output is not None and error is None and level == 3 and not first:
        _resolve_l3_pending_items(output, rubric)
    return _summarize_slice_judgment(output, error, scope), meta, usage


async def _score_one_session(
    session: SessionRecord,
    rubric: SessionRubric,
    judge_client: StructuredLLMClient | None,
    *,
    level: EvalLevel,
    legacy: bool = True,
) -> SessionScoreRecord:
    if not _session_requires_judge(session, level=level):
        return _score_deterministic_session(session, rubric)

    base = _session_score_base(session, rubric)
    has_tool_evidence = _has_l3_tool_evidence(session, level)
    t1, t1_meta, t1_usage = await _score_slice(
        session, rubric, judge_client, "turn1_scoring", level, legacy=legacy
    )

    if session.stop_reason == "simulator_error":
        sim_detail = next((t.error for t in reversed(session.simulator_turns) if t.error), None)
        sim_error = (
            f"Session terminated due to user simulator error: {sim_detail}"
            if sim_detail
            else "Session terminated due to user simulator error."
        )
        combined_sim_err = f"turn1_scoring: {t1.error}; {sim_error}" if t1.error else sim_error
        return SessionScoreRecord(
            **base,
            **t1.turn1_fields(),
            outcome="unscorable",
            unscorable_reason="simulator_error",
            final_score_status="unscorable",
            final_unscorable_reason="simulator_error",
            final_error=sim_error,
            penalized_turns=None,
            grades=None,
            judge_usage=t1_usage,
            turn1_judge_usage=t1_usage,
            final_judge_usage=TokenUsage(),
            attempts=t1_meta["attempts"],
            attempt_errors=list(t1_meta["attempt_errors"]),
            error=combined_sim_err,
        )

    if session.stop_reason == "system_error" and (judge_client is None or not has_tool_evidence):
        return SessionScoreRecord(
            **base,
            **t1.turn1_fields(),
            outcome="system_error",
            unscorable_reason=None,
            final_score_status="unscorable" if judge_client is None else "scored",
            final_unscorable_reason="rubric_check_missing" if judge_client is None else None,
            final_error=None,
            penalized_turns=session.max_turns + 1,
            grades=None,
            judge_usage=t1_usage,
            turn1_judge_usage=t1_usage,
            final_judge_usage=TokenUsage(),
            attempts=t1_meta["attempts"],
            attempt_errors=list(t1_meta["attempt_errors"]),
            error=t1.error,
        )

    physical_turns = session.turns - getattr(session, "virtual_turns", 0)
    reuse_turn1 = (
        (legacy or judge_client is not None)
        and (level != 3 or t1.grades is not None)
        and physical_turns <= 1
        and session.stop_reason == "user_stopped"
        and not any(record.turn_index > 1 for record in session.tool_trace)
        and session.final_env_diff == session.turn1_env_diff
        and not any(
            grade.status == "not_applicable" and (item.category == "task" or requires_full_session_resolution(item))
            for grade, item in zip(t1.grades or [], rubric.rubric_items)
        )
    )
    fin_usage = TokenUsage()
    attempts = t1_meta["attempts"]
    attempt_errors = list(t1_meta["attempt_errors"])
    if reuse_turn1:
        fin = t1
        combined_err = t1.error
    else:
        fin, fin_meta, fin_usage = await _score_slice(
            session, rubric, judge_client, "full_session_scoring", level, legacy=legacy
        )
        if level == 3 and legacy:
            fin = _latch_l3_terminal_premature_writes(session, rubric, fin)
        elif level == 3 and judge_client is not None:
            records = [s for s in session.simulator_turns if s.turn <= physical_turns]
            ids = records[-1].permanent_failed_ids if records else []
            fin = _latch_l3_terminal_premature_writes(session, rubric, fin, permanent_failed_ids=ids)
        attempts += fin_meta["attempts"]
        attempt_errors.extend(fin_meta["attempt_errors"])
        if t1.error and fin.error:
            combined_err: str | None = f"turn1_scoring: {t1.error}; full_session_scoring: {fin.error}"
        else:
            combined_err = t1.error or fin.error

    q7_failed_ids: list[str] = []
    if not legacy and level == 3 and session.phase == "terminal" and session.stop_reason == "user_stopped":
        settled = next((s for s in session.simulator_turns if s.turn == physical_turns), None)
        if settled is not None and fin.status == "scored" and not settled.pending_item_ids:
            failed = [grade.item_id for grade in fin.grades or () if grade.status == "fail"]
            check = settled.rubric_check or {}
            if (
                set(failed).union(settled.permanent_failed_ids).issubset(settled.q7_failed_ids)
                and not check.get("misused_withdrawn_facts")
            ):
                q7_failed_ids = failed

    if session.stop_reason == "system_error":
        outcome: SessionOutcome = "system_error"
        unscorable_reason: str | None = None
        pen_turns: int | None = session.max_turns + 1
    elif fin.all_passed is None:
        outcome = "unscorable"
        unscorable_reason = fin.unscorable_reason
        pen_turns = None
    elif fin.all_passed:
        outcome = "passed"
        unscorable_reason = None
        pen_turns = session.turns
    else:
        outcome = "early_stop_fail" if session.stop_reason == "user_stopped" else "max_turns_fail"
        unscorable_reason = None
        pen_turns = (physical_turns if q7_failed_ids else session.max_turns) + 1

    return SessionScoreRecord(
        **base,
        **t1.turn1_fields(),
        outcome=outcome,
        unscorable_reason=unscorable_reason,
        final_score_status=fin.status,
        final_unscorable_reason=fin.unscorable_reason,
        final_error=fin.error,
        penalized_turns=pen_turns,
        q7_failed_ids=q7_failed_ids,
        grades=fin.grades,
        judge_usage=t1_usage + fin_usage,
        turn1_judge_usage=t1_usage,
        final_judge_usage=fin_usage,
        attempts=attempts,
        attempt_errors=attempt_errors,
        error=combined_err,
    )
