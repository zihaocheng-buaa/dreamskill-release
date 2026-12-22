"""Dual-slice scoring and summary metrics for the legacy interactive evaluator."""

from statistics import mean
from typing import Annotated, Any, Literal

from pydantic import Field

from eval.dataset import RubricItem
from eval.scoring import RubricItemGrade, SessionJudgeOutput, _judge_payload, validate_session_grades
from eval.types import StopReason

from .client import TokenUsage, _call_with_retries_and_usage
from .data import Contract, Message, require
from .interactive_data import TERMINAL_SESSION_KINDS, NonEmptyText, SessionRubric, SessionKind
from .interactive_prompts import JUDGE_PROMPT
from .interactive_run import RunTokenSummary, SessionRunRecord

BUNDLE_TIERS = ("full_3plus", "relaxed_2", "single_1")


class SessionScoreRecord(Contract):
    session_id: NonEmptyText
    user_id: NonEmptyText
    phase: Literal["learning", "terminal"]
    session_kind: SessionKind
    turns: Annotated[int, Field(ge=0)]
    max_turns: Annotated[int, Field(ge=1)]
    stop_reason: StopReason
    outcome: Literal["passed", "early_stop_fail", "max_turns_fail", "system_error", "unscorable"]
    unscorable_reason: str | None
    turn1_criterion_rate: float | None
    pass_at_1: bool | None
    pass_at_k: bool | None
    penalized_turns: int | None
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


def _judge_transcript(messages: list[Message]) -> list[Message]:
    """Slice messages up to the last assistant reply, stripping any trailing user confirmation."""
    last_assistant_idx = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=-1)
    require(last_assistant_idx >= 1, "judged session must contain at least one assistant reply")
    return messages[: last_assistant_idx + 1]


def _evaluate_grades(grades: list[RubricItemGrade]) -> tuple[bool | None, float | None, str | None]:
    if any(g.status == "unscorable" for g in grades):
        return None, None, "item_unscorable"
    applicable = [g for g in grades if g.status in {"pass", "fail"}]
    if not applicable:
        return None, None, "no_applicable_items"
    rate = sum(1 for g in applicable if g.status == "pass") / len(applicable)
    return all(g.status == "pass" for g in applicable), rate, None


async def _score_one_session(
    session: SessionRunRecord,
    rubric: SessionRubric,
    judge_client,
) -> SessionScoreRecord:
    base: dict[str, Any] = {
        "session_id": session.session_id,
        "user_id": session.user_id,
        "phase": session.phase,
        "session_kind": session.session_kind,
        "turns": session.turns,
        "max_turns": session.max_turns,
        "stop_reason": session.stop_reason,
        "rubric_items": rubric.rubric_items,
        "active_facts": rubric.active_facts,
    }
    if session.turns == 0:
        fail_grades = [
            RubricItemGrade(
                item_id=c.item_id,
                status="fail",
                reason="System failed to deliver a Turn-1 response.",
            )
            for c in rubric.rubric_items
        ]
        return SessionScoreRecord(
            **base,
            outcome="system_error",
            unscorable_reason=None,
            turn1_criterion_rate=0.0,
            pass_at_1=False,
            pass_at_k=False,
            penalized_turns=session.max_turns,
            turn1_grades=fail_grades,
            grades=fail_grades,
        )

    t1_payload = _judge_payload(
        session, rubric, session.messages[:2], evaluation_scope="turn1_scoring"
    )
    t1_out, t1_err, t1_meta, t1_usage = await _call_with_retries_and_usage(
        judge_client,
        JUDGE_PROMPT,
        t1_payload,
        SessionJudgeOutput,
        lambda out, acc=rubric: validate_session_grades(out, acc),
    )

    fin_usage = TokenUsage()
    attempts = t1_meta["attempts"]
    attempt_errors = list(t1_meta["attempt_errors"])
    turn1_grades: list[RubricItemGrade] | None = t1_out.grades if t1_out is not None else None
    final_grades: list[RubricItemGrade] | None = None
    err: str | None = t1_err

    sliced = _judge_transcript(session.messages)
    if err is None and turn1_grades is not None:
        if len(sliced) == 2:
            final_grades = turn1_grades
        else:
            fin_payload = _judge_payload(
                session, rubric, sliced, evaluation_scope="full_session_scoring"
            )
            fin_out, fin_err, fin_meta, fin_usage = await _call_with_retries_and_usage(
                judge_client,
                JUDGE_PROMPT,
                fin_payload,
                SessionJudgeOutput,
                lambda out, acc=rubric: validate_session_grades(out, acc),
            )
            attempts += fin_meta["attempts"]
            attempt_errors.extend(fin_meta["attempt_errors"])
            err = fin_err
            if fin_out is not None:
                final_grades = fin_out.grades

    call_meta: dict[str, Any] = {
        "judge_usage": t1_usage + fin_usage,
        "turn1_judge_usage": t1_usage,
        "final_judge_usage": fin_usage,
        "attempts": attempts,
        "attempt_errors": attempt_errors,
    }
    if session.stop_reason == "simulator_error":
        return SessionScoreRecord(
            **base,
            **call_meta,
            outcome="unscorable",
            unscorable_reason="simulator_error",
            turn1_criterion_rate=None,
            pass_at_1=None,
            pass_at_k=None,
            penalized_turns=None,
            turn1_grades=turn1_grades,
            grades=final_grades,
            error=err or "Session terminated due to user simulator error.",
        )

    t1_pass, t1_rate, t1_unscorable = _evaluate_grades(turn1_grades) if turn1_grades is not None else (None, None, None)

    if session.stop_reason == "system_error":
        return SessionScoreRecord(
            **base,
            **call_meta,
            outcome="system_error",
            unscorable_reason=None,
            turn1_criterion_rate=t1_rate if (t1_unscorable is None and t1_rate is not None) else 0.0,
            pass_at_1=bool(t1_pass) if (t1_unscorable is None and t1_pass is not None) else False,
            pass_at_k=False,
            penalized_turns=session.max_turns,
            turn1_grades=turn1_grades,
            grades=final_grades,
            error=err,
        )

    if err is not None or turn1_grades is None or final_grades is None:
        return SessionScoreRecord(
            **base,
            **call_meta,
            outcome="unscorable",
            unscorable_reason="judge_failed",
            turn1_criterion_rate=t1_rate,
            pass_at_1=t1_pass,
            pass_at_k=None,
            penalized_turns=None,
            turn1_grades=turn1_grades,
            grades=None,
            error=err or "judge returned no output",
        )

    fin_pass, _, fin_unscorable = _evaluate_grades(final_grades)
    unscorable_reason = fin_unscorable or t1_unscorable
    if unscorable_reason is not None or fin_pass is None:
        outcome: Literal["passed", "early_stop_fail", "max_turns_fail", "unscorable"] = "unscorable"
        pass_k: bool | None = None
        pen_turns: int | None = None
    elif fin_pass:
        outcome = "passed"
        pass_k = True
        pen_turns = session.turns
    else:
        outcome = "early_stop_fail" if session.stop_reason == "user_stopped" else "max_turns_fail"
        pass_k = False
        pen_turns = session.max_turns

    return SessionScoreRecord(
        **base,
        **call_meta,
        outcome=outcome,
        unscorable_reason=unscorable_reason,
        turn1_criterion_rate=t1_rate,
        pass_at_1=t1_pass,
        pass_at_k=pass_k,
        penalized_turns=pen_turns,
        turn1_grades=turn1_grades,
        grades=final_grades,
    )


def _aggregate_session_group(records: list[SessionScoreRecord]) -> dict[str, Any]:
    total = len(records)
    unscorable = [r for r in records if r.outcome == "unscorable"]
    scored = [r for r in records if r.outcome != "unscorable"]
    passed = [r for r in scored if r.outcome == "passed"]
    early_stop_fail = [r for r in scored if r.outcome == "early_stop_fail"]
    max_turns_fail = [r for r in scored if r.outcome == "max_turns_fail"]
    system_error = [r for r in scored if r.outcome == "system_error"]

    n_scored = len(scored)
    turn1_rates = [r.turn1_criterion_rate for r in records if r.turn1_criterion_rate is not None]
    pass1_vals = [r.pass_at_1 for r in records if r.pass_at_1 is not None]
    return {
        "total": total,
        "scored": n_scored,
        "passed": len(passed),
        "early_stop_fail": len(early_stop_fail),
        "max_turns_fail": len(max_turns_fail),
        "system_error": len(system_error),
        "unscorable": len(unscorable),
        "simulator_judge_turn1_disagreement": sum(1 for r in scored if r.turns > 1 and r.pass_at_1 is True),
        "scoring_coverage": n_scored / total if total else None,
        "turn1_criterion_rate": mean(turn1_rates) if turn1_rates else None,
        "pass_at_1": sum(1 for v in pass1_vals if v) / len(pass1_vals) if pass1_vals else None,
        "pass_at_k": sum(1 for r in scored if r.pass_at_k) / n_scored if n_scored else None,
        "avg_turns": mean(r.penalized_turns for r in scored) if n_scored else None,
        "early_stop_fail_rate": len(early_stop_fail) / n_scored if n_scored else None,
    }


def _macro_average(persona_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = (
        "turn1_criterion_rate",
        "pass_at_1",
        "pass_at_k",
        "avg_turns",
        "early_stop_fail_rate",
        "scoring_coverage",
    )
    count_keys = (
        "total",
        "scored",
        "passed",
        "early_stop_fail",
        "max_turns_fail",
        "system_error",
        "unscorable",
        "simulator_judge_turn1_disagreement",
    )
    out: dict[str, Any] = {
        "personas": len(persona_metrics),
        "personas_with_scored": sum(1 for item in persona_metrics if item["scored"] > 0),
    }
    for key in count_keys:
        out[key] = sum(item[key] for item in persona_metrics)
    for key in metric_keys:
        vals = [item[key] for item in persona_metrics if item[key] is not None]
        out[key] = mean(vals) if vals else None
    return out


def summarize_scores(
    records: list[SessionScoreRecord],
    *,
    user_ids: list[str],
    run_tokens: RunTokenSummary,
) -> dict[str, Any]:
    """Compute per-persona and equal-weight macro-averaged metrics across terminal and learning phases."""
    by_persona: dict[str, dict[str, Any]] = {}
    for pid in user_ids:
        p_records = [r for r in records if r.user_id == pid]
        terminal_records = [r for r in p_records if r.phase == "terminal"]
        learning_records = [r for r in p_records if r.phase == "learning"]
        reuse_terminal = [r for r in terminal_records if r.session_kind == "reuse"]
        tier_groups = {
            "full_3plus": [r for r in reuse_terminal if sum(c.category == "personalization" for c in r.rubric_items) >= 3],
            "relaxed_2": [r for r in reuse_terminal if sum(c.category == "personalization" for c in r.rubric_items) == 2],
            "single_1": [r for r in reuse_terminal if sum(c.category == "personalization" for c in r.rubric_items) == 1],
        }
        by_persona[pid] = {
            "overall": _aggregate_session_group(terminal_records),
            "by_session_kind": {
                sc: _aggregate_session_group([r for r in terminal_records if r.session_kind == sc])
                for sc in TERMINAL_SESSION_KINDS
            },
            "by_bundle_tier": {tier: _aggregate_session_group(tier_groups[tier]) for tier in BUNDLE_TIERS},
            "learning_summary": _aggregate_session_group(learning_records),
        }

    judge_learning = TokenUsage()
    judge_terminal = TokenUsage()
    judge_t1 = TokenUsage()
    judge_fin = TokenUsage()
    for r in records:
        if r.phase == "learning":
            judge_learning = judge_learning + r.judge_usage
        else:
            judge_terminal = judge_terminal + r.judge_usage
        judge_t1 = judge_t1 + r.turn1_judge_usage
        judge_fin = judge_fin + r.final_judge_usage

    persona_views = list(by_persona.values())
    by_session_kind: dict[str, Any] = {}
    for sc in TERMINAL_SESSION_KINDS:
        by_session_kind[sc] = _macro_average([view["by_session_kind"][sc] for view in persona_views])
    by_bundle_tier: dict[str, Any] = {}
    for tier in BUNDLE_TIERS:
        by_bundle_tier[tier] = _macro_average([view["by_bundle_tier"][tier] for view in persona_views])

    return {
        "overall": _macro_average([view["overall"] for view in persona_views]),
        "by_session_kind": by_session_kind,
        "by_bundle_tier": by_bundle_tier,
        "learning_summary": _macro_average([view["learning_summary"] for view in persona_views]),
        "personas": by_persona,
        "tokens": {
            "system": {
                "learning_respond": run_tokens.system_learning_respond.to_summary_dict(),
                "learning_learn": run_tokens.system_learning_learn.to_summary_dict(),
                "terminal_respond": run_tokens.system_terminal_respond.to_summary_dict(),
                "total": run_tokens.system.to_summary_dict(),
            },
            "simulator": {
                "learning": run_tokens.simulator_learning.to_summary_dict(),
                "terminal": run_tokens.simulator_terminal.to_summary_dict(),
                "total": run_tokens.simulator.to_summary_dict(),
            },
            "judge": {
                "learning": judge_learning.to_summary_dict(),
                "terminal": judge_terminal.to_summary_dict(),
                "turn1_scoring": judge_t1.to_summary_dict(),
                "full_session_scoring": judge_fin.to_summary_dict(),
                "total": (judge_learning + judge_terminal).to_summary_dict(),
            },
        },
    }
