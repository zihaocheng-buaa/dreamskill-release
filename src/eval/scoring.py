"""Report first and final rubric checks or independently grade the two transcript slices."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ._client import StructuredLLMClient
from ._score_models import (
    RubricItemGrade,
    SessionJudgeOutput,
    SessionScoreRecord,
    _judge_payload,
    _judge_transcript,
    validate_session_grades,
)
from ._score_session import (
    _SliceSummary,
    _has_l3_tool_evidence,
    _resolve_l3_pending_items,
    _score_deterministic_session,
    _score_one_session,
    _score_slice,
    _session_requires_judge,
    _session_score_base,
    _summarize_slice_judgment,
)
from .dataset import (
    SessionRubric,
    load_rubrics_for_users,
    selection_sha256,
    validate_rubrics_for_sessions,
)
from .recorder import (
    RUN_FORMAT_V3,
    SessionRecord,
    load_saved_run,
    safe_filename_component,
    write_json,
)
from .scoring_report import _build_and_save_report
from .types import EvalConfigError, EvalReport, ModelConfig

__all__ = [
    "RubricItemGrade",
    "SessionJudgeOutput",
    "SessionScoreRecord",
    "_SliceSummary",
    "_has_l3_tool_evidence",
    "_judge_payload",
    "_judge_transcript",
    "_resolve_l3_pending_items",
    "_score_deterministic_session",
    "_score_one_session",
    "_score_slice",
    "_session_requires_judge",
    "_session_score_base",
    "_summarize_slice_judgment",
    "score_run",
    "validate_session_grades",
]


async def score_run(
    run_dir: Path | str,
    report_dir: Path | str,
    judge_config: ModelConfig | None = None,
    *,
    dataset_dir: Path | str | None = None,
) -> EvalReport:
    """Rebuild a sealed run's report from its recorded scoring choice; a Judge override opts into re-grading."""
    resolved_run = Path(run_dir).resolve()
    resolved_report = Path(report_dir).resolve()
    if resolved_report.exists() or resolved_report.is_symlink():
        raise EvalConfigError(f"report_dir already exists; choose a new directory: {resolved_report}")
    trajectories_dir = resolved_run / "trajectories"
    if resolved_report == trajectories_dir or resolved_report.is_relative_to(trajectories_dir):
        raise EvalConfigError(
            f"report_dir ({resolved_report}) must not be inside run trajectories ({trajectories_dir})"
        )

    manifest, sessions_by_user = load_saved_run(resolved_run)
    legacy = manifest.format_version == RUN_FORMAT_V3

    effective_judge = manifest.judge_config if judge_config is None else judge_config
    if effective_judge is not None and not isinstance(effective_judge, ModelConfig):
        raise EvalConfigError("score_run expects a ModelConfig instance or None for judge_config")

    resolved_dataset = (
        Path(dataset_dir).resolve() if dataset_dir is not None else Path(manifest.dataset_dir).resolve()
    )
    if resolved_report == resolved_dataset or resolved_report.is_relative_to(resolved_dataset):
        raise EvalConfigError(
            f"report_dir ({resolved_report}) must not be inside dataset_dir ({resolved_dataset}); "
            "choose a separate directory outside the dataset"
        )
    rubrics_by_user = load_rubrics_for_users(
        resolved_dataset,
        level=manifest.level,
        user_ids=manifest.user_ids,
    )

    all_sessions: list[SessionRecord] = []
    target_pairs: list[tuple[SessionRecord, SessionRubric]] = []
    for uid in manifest.user_ids:
        user_plan = manifest.plan[uid]
        full_rubrics = rubrics_by_user[uid]
        user_rubrics = full_rubrics
        if user_plan.selection_sha256 is not None:
            planned_ids = {session.session_id for session in user_plan.sessions}
            user_rubrics = {sid: rubric for sid, rubric in full_rubrics.items() if sid in planned_ids}
        try:
            validate_rubrics_for_sessions(
                user_plan.sessions,
                user_rubrics,
                level=manifest.level,
            )
        except ValueError as exc:
            raise EvalConfigError(
                f"rubric validation failed for planned sessions of user {uid!r}: {exc}"
            ) from exc
        if user_plan.selection_sha256 is not None:
            order = [(s.phase, s.session_id) for s in user_plan.sessions]
            if selection_sha256(manifest.level, uid, order, full_rubrics) != user_plan.selection_sha256:
                raise EvalConfigError(f"sealed selection or rubric version mismatch for user {uid!r}")
        for session in sessions_by_user[uid]:
            if manifest.level == 3 and (session.turn1_env_diff is None or session.final_env_diff is None):
                raise EvalConfigError(
                    f"Level 3 session {session.session_id!r} missing required turn1_env_diff or final_env_diff"
                )
            all_sessions.append(session)
            target_pairs.append((session, user_rubrics[session.session_id]))

    score_results: list[SessionScoreRecord | None] = [None] * len(target_pairs)

    def _create_report_dir() -> None:
        try:
            resolved_report.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            if resolved_report.exists() or resolved_report.is_symlink():
                raise EvalConfigError(
                    f"report_dir already exists; choose a new directory: {resolved_report}"
                ) from exc
            raise EvalConfigError(
                f"cannot create report_dir because a parent path is not a directory: {resolved_report}"
            ) from exc
        except NotADirectoryError as exc:
            raise EvalConfigError(
                f"cannot create report_dir because a parent path is not a directory: {resolved_report}"
            ) from exc

    def _write_score_record(idx: int, row: SessionScoreRecord) -> None:
        score_path = (
            resolved_report
            / "scores"
            / f"{idx:04d}_{safe_filename_component(row.session_id)}.json"
        )
        write_json(score_path, row.model_dump(mode="json"))
        score_results[idx] = row

    if effective_judge is not None and any(_session_requires_judge(s, level=manifest.level) for s, _ in target_pairs):
        jobs = iter(enumerate(target_pairs))
        async with StructuredLLMClient(effective_judge) as judge_client:
            recorded_judge_config = effective_judge.model_copy(update={"base_url": judge_client.base_url})
            _create_report_dir()

            async def _worker() -> None:
                for idx, (session, rubric) in jobs:
                    row = await _score_one_session(session, rubric, judge_client, level=manifest.level, legacy=legacy)
                    _write_score_record(idx, row)

            worker_count = min(effective_judge.concurrency, len(target_pairs))
            workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
            try:
                await asyncio.gather(*workers)
            finally:
                for task in workers:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
    else:
        recorded_judge_config = effective_judge
        rows = [
            await _score_one_session(session, rubric, None, level=manifest.level, legacy=legacy)
            for session, rubric in target_pairs
        ]
        _create_report_dir()
        for idx, row in enumerate(rows):
            _write_score_record(idx, row)

    completed_scores = [row for row in score_results if row is not None]
    return _build_and_save_report(
        manifest=manifest,
        all_sessions=all_sessions,
        score_records=completed_scores,
        judge_config=recorded_judge_config,
        run_dir=resolved_run,
        report_dir=resolved_report,
        dataset_dir=resolved_dataset,
    )
