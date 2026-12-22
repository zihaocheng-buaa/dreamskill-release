"""Aggregate scored sessions into the persisted evaluation report."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Sequence

from .dataset import RubricItem
from .recorder import RUN_FORMAT_V4, IncompleteSessionRecord, RunManifest, SessionRecord, write_json
from .types import EvalReport, ModelConfig, PhaseMetrics, RoleUsageReport, ScoreStatus, TokenUsage, UsageSummary, UserReport

if TYPE_CHECKING:
    from .scoring import RubricItemGrade, SessionScoreRecord


def _count_by_category(
    rubric_items: Sequence[RubricItem],
    grades: Sequence[RubricItemGrade],
) -> tuple[int, int, int, int]:
    task_passed = 0
    task_applicable = 0
    pers_passed = 0
    pers_applicable = 0
    for item, grade in zip(rubric_items, grades, strict=True):
        if grade.status not in {"pass", "fail"}:
            continue
        if item.category == "task":
            task_applicable += 1
            task_passed += int(grade.status == "pass")
        else:
            pers_applicable += 1
            pers_passed += int(grade.status == "pass")
    return task_passed, task_applicable, pers_passed, pers_applicable


def _aggregate_phase(records: list[SessionScoreRecord], *, planned: int) -> PhaseMetrics:
    completed = len(records)
    unexecuted = max(planned - completed, 0)
    unscorable = [r for r in records if r.outcome == "unscorable"]
    scored = [r for r in records if r.outcome != "unscorable"]
    passed = [r for r in scored if r.outcome == "passed"]
    early_stop_fail = [r for r in scored if r.outcome == "early_stop_fail"]
    max_turns_fail = [r for r in scored if r.outcome == "max_turns_fail"]
    system_error = [r for r in scored if r.outcome == "system_error"]

    t1_scored = [r for r in records if r.turn1_score_status == "scored"]
    n_scored = len(scored)
    n_turn1 = len(t1_scored)
    t1_passed = 0
    t1_applicable = 0
    t1_all_sat = 0
    t1_task_passed = 0
    t1_task_applicable = 0
    t1_pers_scored = 0
    t1_pers_passed = 0
    t1_pers_applicable = 0
    t1_pers_all_passed = 0
    for r in t1_scored:
        assert (
            r.turn1_passed_items is not None
            and r.turn1_applicable_items is not None
            and r.turn1_all_passed is not None
            and r.turn1_grades is not None
        )
        t1_passed += r.turn1_passed_items
        t1_applicable += r.turn1_applicable_items
        if r.turn1_all_passed:
            t1_all_sat += 1
        tp, ta, pp, pa = _count_by_category(r.rubric_items, r.turn1_grades)
        t1_task_passed += tp
        t1_task_applicable += ta
        t1_pers_passed += pp
        t1_pers_applicable += pa
        if pa > 0:
            t1_pers_scored += 1
            t1_pers_all_passed += int(pp == pa)

    fin_scored = [r for r in records if r.final_score_status == "scored" and r.grades is not None]
    fin_task_passed = 0
    fin_task_applicable = 0
    fin_pers_passed = 0
    fin_pers_applicable = 0
    for r in fin_scored:
        tp, ta, pp, pa = _count_by_category(r.rubric_items, r.grades)
        fin_task_passed += tp
        fin_task_applicable += ta
        fin_pers_passed += pp
        fin_pers_applicable += pa

    penalized_values: list[int] = []
    for r in scored:
        assert r.penalized_turns is not None
        penalized_values.append(r.penalized_turns)

    return PhaseMetrics(
        planned=planned,
        completed=completed,
        unexecuted=unexecuted,
        scored=n_scored,
        turn1_scored=n_turn1,
        turn1_passed_items=t1_passed,
        turn1_applicable_items=t1_applicable,
        turn1_all_passed=t1_all_sat,
        passed=len(passed),
        early_stop_fail=len(early_stop_fail),
        max_turns_fail=len(max_turns_fail),
        system_error=len(system_error),
        unscorable=len(unscorable),
        turn1_micro_rate=(t1_passed / t1_applicable) if t1_applicable > 0 else None,
        turn1_macro_rate=(t1_all_sat / n_turn1) if n_turn1 > 0 else None,
        avg_turns=mean(penalized_values) if n_scored > 0 else None,
        turn1_task_passed_items=t1_task_passed,
        turn1_task_applicable_items=t1_task_applicable,
        turn1_task_micro_rate=(t1_task_passed / t1_task_applicable) if t1_task_applicable > 0 else None,
        turn1_personalization_scored=t1_pers_scored,
        turn1_personalization_passed_items=t1_pers_passed,
        turn1_personalization_applicable_items=t1_pers_applicable,
        turn1_personalization_all_passed=t1_pers_all_passed,
        turn1_personalization_micro_rate=(t1_pers_passed / t1_pers_applicable) if t1_pers_applicable > 0 else None,
        turn1_personalization_macro_rate=(t1_pers_all_passed / t1_pers_scored) if t1_pers_scored > 0 else None,
        final_task_passed_items=fin_task_passed,
        final_task_applicable_items=fin_task_applicable,
        final_task_micro_rate=(fin_task_passed / fin_task_applicable) if fin_task_applicable > 0 else None,
        final_personalization_passed_items=fin_pers_passed,
        final_personalization_applicable_items=fin_pers_applicable,
        final_personalization_micro_rate=(fin_pers_passed / fin_pers_applicable) if fin_pers_applicable > 0 else None,
    )


def _build_role_usage(
    sessions: list[SessionRecord],
    score_records: list[SessionScoreRecord],
    incomplete_sessions: Sequence[IncompleteSessionRecord] = (),
) -> RoleUsageReport:
    sys_learning = TokenUsage()
    sys_terminal = TokenUsage()
    sim_learning = TokenUsage()
    sim_terminal = TokenUsage()
    for item in (*sessions, *incomplete_sessions):
        if item.phase == "learning":
            sys_learning = sys_learning + item.system_usage
            sim_learning = sim_learning + item.simulator_usage
        else:
            sys_terminal = sys_terminal + item.system_usage
            sim_terminal = sim_terminal + item.simulator_usage

    judge_learning = TokenUsage()
    judge_terminal = TokenUsage()
    judge_t1 = TokenUsage()
    judge_fin = TokenUsage()
    for rec in score_records:
        if rec.phase == "learning":
            judge_learning = judge_learning + rec.judge_usage
        else:
            judge_terminal = judge_terminal + rec.judge_usage
        judge_t1 = judge_t1 + rec.turn1_judge_usage
        judge_fin = judge_fin + rec.final_judge_usage

    unknown_internal = UsageSummary(
        status="unknown",
        calls=0,
        missing_usage_calls=0,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
    )
    return RoleUsageReport(
        system_learning_respond=sys_learning.to_summary(),
        system_learning_internal=unknown_internal,
        system_terminal_respond=sys_terminal.to_summary(),
        system_respond_total=(sys_learning + sys_terminal).to_summary(),
        simulator_learning=sim_learning.to_summary(),
        simulator_terminal=sim_terminal.to_summary(),
        simulator_total=(sim_learning + sim_terminal).to_summary(),
        judge_learning=judge_learning.to_summary(),
        judge_terminal=judge_terminal.to_summary(),
        judge_turn1_scoring=judge_t1.to_summary(),
        judge_full_session_scoring=judge_fin.to_summary(),
        judge_total=(judge_learning + judge_terminal).to_summary(),
    )


def _build_and_save_report(
    *,
    manifest: RunManifest,
    all_sessions: list[SessionRecord],
    score_records: list[SessionScoreRecord],
    judge_config: ModelConfig | None,
    run_dir: Path,
    report_dir: Path,
    dataset_dir: Path,
) -> EvalReport:
    users_report: dict[str, UserReport] = {}
    for uid in manifest.user_ids:
        user_plan = manifest.plan[uid]
        u_scores = [r for r in score_records if r.user_id == uid]
        u_terminal = [r for r in u_scores if r.phase == "terminal"]
        u_learning = [r for r in u_scores if r.phase == "learning"]

        planned_learning_count = len(user_plan.learning_session_ids)
        planned_terminal_count = len(user_plan.terminal_session_ids)

        users_report[uid] = UserReport(
            user_id=uid,
            planned_learning=planned_learning_count,
            completed_learning=len(u_learning),
            planned_terminal=planned_terminal_count,
            completed_terminal=len(u_terminal),
            terminal=_aggregate_phase(u_terminal, planned=planned_terminal_count),
            learning=_aggregate_phase(u_learning, planned=planned_learning_count),
        )

    terminal = _aggregate_phase(
        [r for r in score_records if r.phase == "terminal"],
        planned=manifest.planned_terminal_sessions,
    )
    learning = _aggregate_phase(
        [r for r in score_records if r.phase == "learning"],
        planned=manifest.planned_learning_sessions,
    )

    has_score_errors = any(
        r.outcome == "unscorable"
        or r.turn1_score_status != "scored"
        or r.final_score_status != "scored"
        or r.turn1_error is not None
        or r.final_error is not None
        or r.error is not None
        for r in score_records
    )
    score_status: ScoreStatus = "completed_with_errors" if has_score_errors else "completed"

    report_path = report_dir / "report.json"
    report = EvalReport(
        format_version="eval-report-v4" if manifest.format_version == RUN_FORMAT_V4 else "eval-report-v3",
        level=manifest.level,
        dataset_dir=str(dataset_dir),
        system_name=manifest.system_name,
        user_ids=tuple(manifest.user_ids),
        max_turns=manifest.max_turns,
        run_status=manifest.run_status,
        score_status=score_status,
        planned_learning_sessions=manifest.planned_learning_sessions,
        completed_learning_sessions=manifest.completed_learning_sessions,
        planned_terminal_sessions=manifest.planned_terminal_sessions,
        completed_terminal_sessions=manifest.completed_terminal_sessions,
        terminal=terminal,
        learning=learning,
        users=users_report,
        usage=_build_role_usage(all_sessions, score_records, manifest.incomplete_sessions),
        judge_calls=sum(r.judge_usage.calls for r in score_records),
        judge_config=judge_config,
        run_dir=str(run_dir),
        report_dir=str(report_dir),
        report_path=str(report_path),
        error=manifest.error,
    )
    write_json(report_path, report.model_dump(mode="json"))
    return report
