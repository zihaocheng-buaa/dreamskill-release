"""Strict eval archive loader and executed-session inspection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.dataset import read_json
from eval.recorder import (
    SUPPORTED_RUN_FORMATS,
    IncompleteSessionRecord,
    RunManifest,
    SessionRecord,
    UserTrajectoryRecord,
    load_saved_run,
)
from eval.scoring import SessionScoreRecord
from eval.types import EvalConfigError, EvalReport

from .dataset_loader import LoadedDataset, open_dataset
from .method_artifacts import (
    read_dreamskill_snapshot,
    read_method_learning_update,
    read_method_turn_artifact,
    resolve_user_state_dir,
)
from .models import RunSessionSummary, RunSummary, RunUserSummary, ViewerError
from .paths import PathGuard

__all__ = [
    "LoadedRun",
    "build_run_summary",
    "list_run_session_statuses",
    "open_run",
    "read_dreamskill_snapshot",
    "read_method_learning_update",
    "read_method_turn_artifact",
    "resolve_user_state_dir",
]


@dataclass(frozen=True)
class LoadedRun:
    """Validated read-only eval archive with optional dataset and method metadata."""

    path: Path
    manifest: RunManifest
    sessions: dict[tuple[str, str], SessionRecord]
    incomplete_sessions: dict[tuple[str, str], IncompleteSessionRecord]
    scores: dict[tuple[str, str], SessionScoreRecord]
    report: EvalReport | None
    dataset: LoadedDataset | None
    dataset_warning: str | None
    method_summary: dict[str, Any] | None
    method_trajectories: dict[str, dict[str, Any]]


_MISSING = object()


def _read_optional_json(guard: PathGuard, path: Path, *, label: str) -> Any:
    if not path.exists() and not path.is_symlink():
        return _MISSING
    resolved = guard.resolve(path, must_exist=True)
    if not resolved.is_file():
        raise ViewerError("corrupted_artifact", f"Expected file for {label}: {resolved}", status_code=400)
    try:
        return read_json(resolved)
    except EvalConfigError as exc:
        raise ViewerError("corrupted_artifact", f"Corrupted {label} ({resolved}): {exc}", status_code=400) from exc


def _load_report_and_scores(
    guard: PathGuard,
    run_dir: Path,
) -> tuple[EvalReport | None, dict[tuple[str, str], SessionScoreRecord]]:
    report_dir = run_dir / "report"
    report: EvalReport | None = None
    scores: dict[tuple[str, str], SessionScoreRecord] = {}
    if not report_dir.exists() and not report_dir.is_symlink():
        return report, scores
    resolved_report_dir = guard.resolve_dir(report_dir)

    raw_report = _read_optional_json(guard, resolved_report_dir / "report.json", label="report.json")
    if raw_report is not _MISSING:
        if not isinstance(raw_report, dict):
            raise ViewerError("corrupted_artifact", f"report.json must be a JSON object: {resolved_report_dir / 'report.json'}", status_code=400)
        try:
            report = EvalReport.model_validate(raw_report)
        except ValidationError as exc:
            raise ViewerError("corrupted_artifact", f"Invalid report.json ({resolved_report_dir / 'report.json'}): {exc}", status_code=400) from exc

    scores_dir = resolved_report_dir / "scores"
    if scores_dir.exists() or scores_dir.is_symlink():
        resolved_scores = guard.resolve_dir(scores_dir)
        seen_paths: dict[tuple[str, str], Path] = {}
        for score_file in sorted(resolved_scores.rglob("*.json")):
            raw_score = _read_optional_json(guard, score_file, label=f"score file {score_file.name}")
            if not isinstance(raw_score, dict):
                raise ViewerError("corrupted_artifact", f"Score file must be a JSON object: {score_file}", status_code=400)
            try:
                rec = SessionScoreRecord.model_validate(raw_score)
            except ValidationError as exc:
                raise ViewerError("corrupted_artifact", f"Invalid score file ({score_file}): {exc}", status_code=400) from exc
            key = (rec.user_id, rec.session_id)
            if key in seen_paths:
                raise ViewerError(
                    "corrupted_artifact",
                    f"Duplicate score file for {key}: {score_file} conflicts with {seen_paths[key]}",
                    status_code=400,
                )
            seen_paths[key] = score_file
            scores[key] = rec
    return report, scores


def _load_method_metadata(
    guard: PathGuard,
    run_dir: Path,
    user_ids: list[str],
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    method_dir = run_dir / "method"
    if not method_dir.exists() and not method_dir.is_symlink():
        return None, {}
    resolved_method = guard.resolve_dir(method_dir)
    raw_summary = _read_optional_json(guard, resolved_method / "summary.json", label="method/summary.json")
    summary: dict[str, Any] | None = None
    if raw_summary is not _MISSING:
        if not isinstance(raw_summary, dict):
            raise ViewerError("corrupted_artifact", f"method/summary.json must be a JSON object: {resolved_method / 'summary.json'}", status_code=400)
        summary = raw_summary
    trajectories: dict[str, dict[str, Any]] = {}
    for uid in user_ids:
        traj_path = resolved_method / "users" / uid / "trajectory.json"
        raw_traj = _read_optional_json(guard, traj_path, label=f"method trajectory for {uid}")
        if raw_traj is not _MISSING:
            if not isinstance(raw_traj, dict):
                raise ViewerError("corrupted_artifact", f"trajectory.json must be a JSON object: {traj_path}", status_code=400)
            trajectories[uid] = raw_traj
    return summary, trajectories


def _load_unsealed_sessions(
    guard: PathGuard,
    run_dir: Path,
    manifest: RunManifest,
) -> dict[tuple[str, str], SessionRecord]:
    sessions: dict[tuple[str, str], SessionRecord] = {}
    for uid in manifest.user_ids:
        user_dir = run_dir / manifest.plan[uid].directory
        if not user_dir.exists() and not user_dir.is_symlink():
            continue
        resolved_user = guard.resolve_dir(user_dir)
        if not resolved_user.is_relative_to(run_dir):
            raise ViewerError("invalid_run", f"Trajectory directory escapes run root for {uid!r}.", status_code=400)
        user_json = _read_optional_json(guard, resolved_user / "user.json", label=f"trajectories/{uid}/user.json")
        if user_json is _MISSING:
            continue
        try:
            user_rec = UserTrajectoryRecord.model_validate(user_json)
        except ValidationError as exc:
            raise ViewerError("corrupted_artifact", f"Invalid user.json for {uid}: {exc}", status_code=400) from exc
        for rel_file in user_rec.session_files:
            sess_path = resolved_user / rel_file
            resolved_sess = guard.resolve(sess_path, must_exist=True)
            if not resolved_sess.is_relative_to(resolved_user):
                raise ViewerError("invalid_run", f"Session path escapes trajectory directory: {rel_file}", status_code=400)
            raw_sess = _read_optional_json(guard, resolved_sess, label=f"session record {rel_file}")
            if raw_sess is _MISSING:
                raise ViewerError("corrupted_artifact", f"Missing session record referenced by user.json: {resolved_sess}", status_code=400)
            try:
                rec = SessionRecord.model_validate(raw_sess)
            except ValidationError as exc:
                raise ViewerError("corrupted_artifact", f"Invalid session record ({resolved_sess}): {exc}", status_code=400) from exc
            sessions[(rec.user_id, rec.session_id)] = rec
    return sessions


def list_run_session_statuses(guard: PathGuard, run_dir: Path, user_id: str) -> dict[str, str]:
    """Return executed session statuses ('completed' or 'incomplete') for one archived user."""
    try:
        resolved = guard.resolve_dir(run_dir)
        manifest_path = guard.resolve(resolved / "run.json", must_exist=True)
        raw_manifest = read_json(manifest_path)
    except (ViewerError, EvalConfigError):
        return {}
    if not isinstance(raw_manifest, dict) or raw_manifest.get("format_version") not in SUPPORTED_RUN_FORMATS:
        return {}
    try:
        manifest = RunManifest.model_validate(raw_manifest)
    except ValidationError:
        return {}
    plan_entry = manifest.plan.get(user_id)
    if plan_entry is None:
        return {}

    statuses: dict[str, str] = {}
    for inc in manifest.incomplete_sessions:
        if inc.user_id == user_id:
            statuses[inc.session_id] = "incomplete"

    user_dir = resolved / plan_entry.directory
    if user_dir.exists() or user_dir.is_symlink():
        try:
            resolved_user = guard.resolve_dir(user_dir)
            if not resolved_user.is_relative_to(resolved):
                return {}
            user_json = _read_optional_json(guard, resolved_user / "user.json", label="user.json")
            if user_json is _MISSING:
                return statuses
            user_rec = UserTrajectoryRecord.model_validate(user_json)
            for rel_file in user_rec.session_files:
                resolved_sess = guard.resolve(resolved_user / rel_file, must_exist=True)
                if not resolved_sess.is_relative_to(resolved_user):
                    return {}
                raw_sess = read_json(resolved_sess)
                rec = SessionRecord.model_validate(raw_sess)
                if rec.user_id == user_id:
                    statuses[rec.session_id] = "completed"
        except (ViewerError, EvalConfigError, ValidationError):
            return {}
    return statuses


def _bind_dataset(
    guard: PathGuard,
    manifest: RunManifest,
    *,
    dataset_path: str | Path | None,
    preset_levels: Mapping[Path, int] | None,
) -> tuple[LoadedDataset | None, str | None]:
    target = dataset_path if dataset_path is not None else manifest.dataset_dir
    try:
        loaded = open_dataset(guard, target, level=manifest.level, preset_levels=preset_levels)
    except ViewerError as exc:
        if dataset_path is not None:
            raise
        return None, f"未能自动关联数据集（{target}）：{exc.message}"
    return loaded, None


def open_run(
    guard: PathGuard,
    path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    preset_levels: Mapping[Path, int] | None = None,
) -> LoadedRun:
    """Load an eval-run-v3 or eval-run-v4 directory."""
    resolved = guard.resolve_dir(path)
    guard.assert_tree_within_bounds(resolved, ("run.json", "trajectories", "report"))
    manifest_path = resolved / "run.json"
    if not manifest_path.is_file():
        raise ViewerError("missing_manifest", f"Missing run.json in {resolved}", status_code=400)
    try:
        raw_manifest = read_json(manifest_path)
    except EvalConfigError as exc:
        raise ViewerError("invalid_run", str(exc), status_code=400) from exc
    if not isinstance(raw_manifest, dict):
        raise ViewerError("invalid_run", f"run.json must be a JSON object: {manifest_path}", status_code=400)

    version = raw_manifest.get("format_version")
    if version not in SUPPORTED_RUN_FORMATS:
        raise ViewerError(
            "unsupported_format_version",
            f"Unsupported run format {version!r}; this viewer supports 'eval-run-v3' and 'eval-run-v4'.",
            status_code=400,
            details={"format_version": version},
        )

    try:
        manifest = RunManifest.model_validate(raw_manifest)
    except ValidationError as exc:
        raise ViewerError("invalid_run", f"Invalid {version} manifest: {exc}", status_code=400) from exc

    sessions: dict[tuple[str, str], SessionRecord] = {}
    if manifest.run_status != "running" and manifest.closed_at is not None:
        try:
            manifest, sessions_by_user = load_saved_run(resolved)
        except EvalConfigError as exc:
            raise ViewerError("invalid_run", str(exc), status_code=400) from exc
        for user_sessions in sessions_by_user.values():
            for rec in user_sessions:
                sessions[(rec.user_id, rec.session_id)] = rec
    else:
        sessions = _load_unsealed_sessions(guard, resolved, manifest)

    incomplete = {(rec.user_id, rec.session_id): rec for rec in manifest.incomplete_sessions}
    report, scores = _load_report_and_scores(guard, resolved)
    method_summary, method_trajectories = _load_method_metadata(guard, resolved, list(manifest.user_ids))
    dataset, dataset_warning = _bind_dataset(
        guard,
        manifest,
        dataset_path=dataset_path,
        preset_levels=preset_levels,
    )
    return LoadedRun(
        path=resolved,
        manifest=manifest,
        sessions=sessions,
        incomplete_sessions=incomplete,
        scores=scores,
        report=report,
        dataset=dataset,
        dataset_warning=dataset_warning,
        method_summary=method_summary,
        method_trajectories=method_trajectories,
    )


def _judge_mode(loaded: LoadedRun) -> str:
    if loaded.report is None and not loaded.scores:
        return "unscored"
    judge_cfg = loaded.report.judge_config if loaded.report is not None else loaded.manifest.judge_config
    return "independent_judge" if judge_cfg is not None else "online_checks"


def build_run_summary(loaded: LoadedRun, *, run_id: str) -> RunSummary:
    manifest = loaded.manifest
    users: list[RunUserSummary] = []
    for uid in manifest.user_ids:
        plan_entry = manifest.plan[uid]
        traj = loaded.method_trajectories.get(uid) or {}
        learn_by_sid = {
            item["session_id"]: item
            for item in traj.get("learning_records", [])
            if isinstance(item, dict) and item.get("session_id")
        }
        sess_summaries: list[RunSessionSummary] = []
        completed_learn = 0
        completed_term = 0
        for planned in plan_entry.sessions:
            key = (uid, planned.session_id)
            rec = loaded.sessions.get(key)
            inc = loaded.incomplete_sessions.get(key)
            score = loaded.scores.get(key)
            learn_rec = learn_by_sid.get(planned.session_id)
            has_learn_update = bool(learn_rec and learn_rec.get("published"))
            if rec is not None:
                if rec.phase == "learning":
                    completed_learn += 1
                else:
                    completed_term += 1
                sess_summaries.append(
                    RunSessionSummary(
                        session_id=rec.session_id,
                        phase=rec.phase,
                        session_kind=rec.session_kind,
                        status="completed",
                        turns=rec.turns,
                        max_turns=rec.max_turns,
                        stop_reason=rec.stop_reason,
                        outcome=score.outcome if score is not None else None,
                        tool_call_count=len(rec.tool_trace),
                        has_learning_update=has_learn_update,
                    )
                )
            elif inc is not None:
                sess_summaries.append(
                    RunSessionSummary(
                        session_id=inc.session_id,
                        phase=inc.phase,
                        session_kind=inc.session_kind or planned.session_kind,
                        status="incomplete",
                        turns=inc.completed_turns,
                        max_turns=manifest.max_turns,
                        stop_reason=inc.status,
                        outcome=None,
                        tool_call_count=len(inc.tool_trace),
                        has_learning_update=has_learn_update,
                    )
                )
            else:
                sess_summaries.append(
                    RunSessionSummary(
                        session_id=planned.session_id,
                        phase=planned.phase,
                        session_kind=planned.session_kind,
                        status="unexecuted",
                        turns=0,
                        max_turns=manifest.max_turns,
                        stop_reason=None,
                        outcome=None,
                        tool_call_count=0,
                        has_learning_update=False,
                    )
                )
        users.append(
            RunUserSummary(
                user_id=uid,
                planned_learning=len(plan_entry.learning_session_ids),
                completed_learning=completed_learn,
                planned_terminal=len(plan_entry.terminal_session_ids),
                completed_terminal=completed_term,
                frozen=traj.get("frozen") if isinstance(traj.get("frozen"), bool) else None,
                state_uncertain=bool(traj.get("state_uncertain", False)),
                sessions=sess_summaries,
            )
        )
    return RunSummary(
        run_id=run_id,
        path=str(loaded.path),
        format_version=manifest.format_version,
        level=manifest.level,
        system_name=manifest.system_name,
        run_status=manifest.run_status,
        dataset_dir=manifest.dataset_dir,
        dataset_bound=loaded.dataset is not None,
        dataset_source_path=str(loaded.dataset.path) if loaded.dataset is not None else None,
        dataset_warning=loaded.dataset_warning,
        max_turns=manifest.max_turns,
        has_method=loaded.method_summary is not None or bool(loaded.method_trajectories),
        has_report=loaded.report is not None or bool(loaded.scores),
        judge_mode=_judge_mode(loaded),
        started_at=manifest.started_at,
        closed_at=manifest.closed_at,
        error=manifest.error,
        users=users,
    )
