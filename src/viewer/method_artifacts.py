"""Read-only method-specific PA artifact readers inside PathGuard boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from dreamskill import DataError, LearnRun, UseRun, read_run
from dreamskill.storage.library import DEFAULT_LIBRARY_ID, load_library
from eval.dataset import read_json
from eval.types import EvalConfigError

from .models import ViewerError
from .paths import PathGuard

if TYPE_CHECKING:
    from .run_loader import LoadedRun


def _read_strict_json(guard: PathGuard, path: Path, *, label: str) -> Any:
    resolved = guard.resolve(path, must_exist=True)
    if not resolved.is_file():
        raise ViewerError("corrupted_artifact", f"Expected file for {label}: {resolved}", status_code=400)
    try:
        return read_json(resolved)
    except EvalConfigError as exc:
        raise ViewerError("corrupted_artifact", f"Corrupted {label} ({resolved}): {exc}", status_code=400) from exc


def resolve_user_state_dir(loaded: LoadedRun, user_id: str, guard: PathGuard) -> Path | None:
    traj = loaded.method_trajectories.get(user_id) or {}
    candidates = [loaded.path / "method" / "users" / user_id / "state"]
    if isinstance(traj.get("state_dir"), str):
        candidates.insert(0, Path(traj["state_dir"]))
    for cand in candidates:
        try:
            resolved = guard.resolve_dir(cand)
        except ViewerError:
            continue
        return resolved
    return None


def read_dreamskill_snapshot(
    state_dir: Path | None,
    snapshot_id: str | None,
    guard: PathGuard,
) -> dict[str, Any] | None:
    if state_dir is None or not snapshot_id:
        return None
    libraries_dir = state_dir / "libraries"
    try:
        resolved_lib = guard.resolve_dir(libraries_dir)
        guard.assert_tree_within_bounds(resolved_lib)
    except ViewerError:
        return None
    try:
        lib_state = load_library(resolved_lib, DEFAULT_LIBRARY_ID, snapshot_id=snapshot_id)
    except DataError as exc:
        return {"snapshot_id": snapshot_id, "artifact_status": "corrupted", "artifact_error": str(exc)}
    return {
        "snapshot_id": lib_state.snapshot.snapshot_id,
        "parent_snapshot_id": lib_state.snapshot.parent_snapshot_id,
        "source_run_id": lib_state.snapshot.source_run_id,
        "skill_count": len(lib_state.skills),
        "skills": [
            {
                "skill_id": s.skill_id,
                "version": s.version,
                "name": s.name,
                "description": s.description,
                "content": s.content,
            }
            for s in lib_state.skills
        ],
    }


def read_method_turn_artifact(
    loaded: LoadedRun,
    user_id: str,
    native_run_dir: str | None,
    snapshot_version: str | None,
    guard: PathGuard,
) -> dict[str, Any]:
    """Read safe method-specific per-turn PA internals inside PathGuard."""
    method_name = loaded.manifest.system_name or (loaded.method_summary or {}).get("system_name")
    state_dir = resolve_user_state_dir(loaded, user_id, guard)
    info: dict[str, Any] = {"method": method_name or "unspecified"}
    if snapshot_version:
        info["snapshot_id"] = snapshot_version

    snap = read_dreamskill_snapshot(state_dir, snapshot_version, guard)
    if snap is not None:
        info.update(snap)

    if not native_run_dir:
        return info

    try:
        run_path = guard.resolve_dir(native_run_dir)
        guard.assert_tree_within_bounds(run_path)
    except ViewerError as exc:
        info["artifact_status"] = "blocked_or_missing"
        info["artifact_error"] = exc.message
        return info

    run_json = run_path / "run.json"
    if run_json.exists() or run_json.is_symlink():
        try:
            guard.resolve(run_json, must_exist=True)
            native = read_run(run_path)
            if isinstance(native, UseRun):
                info["use_run_id"] = native.run_id
                info["use_status"] = native.status
                if native.selection is not None:
                    info["selection"] = native.selection.model_dump(mode="json")
                if native.error is not None:
                    info["error"] = native.error.model_dump(mode="json")
                return info
            info["artifact_status"] = "corrupted"
            info["artifact_error"] = f"Expected UseRun in {run_json}, got {type(native).__name__}"
            return info
        except (ViewerError, DataError) as exc:
            info["artifact_status"] = "corrupted"
            info["artifact_error"] = f"{run_json}: {exc}"
            return info

    resp_path = run_path / "respond.json"
    if resp_path.exists() or resp_path.is_symlink():
        try:
            respond_json = _read_strict_json(guard, resp_path, label="respond.json")
        except ViewerError as exc:
            info["artifact_status"] = "corrupted"
            info["artifact_error"] = exc.message
            return info
        if not isinstance(respond_json, dict):
            info["artifact_status"] = "corrupted"
            info["artifact_error"] = f"respond.json must be a JSON object: {resp_path}"
            return info
        for key in ("query", "retrieved_sessions", "retrieved_hits", "status", "error", "selected_skills"):
            if key in respond_json:
                info[key] = respond_json[key]
        if "selected_skills" not in info and "retrieved_sessions" not in info and "retrieved_hits" not in info:
            info["selection_note"] = "未记录本轮细粒度技能选择"
        return info

    info["artifact_status"] = "unrecorded"
    return info


def read_method_learning_update(
    loaded: LoadedRun,
    user_id: str,
    session_id: str,
    guard: PathGuard,
) -> dict[str, Any] | None:
    """Read post-session learning decisions, adopted items, and snapshot diff for one learning session."""
    traj = loaded.method_trajectories.get(user_id) or {}
    records = traj.get("learning_records")
    if not isinstance(records, list):
        return None
    rec = next((r for r in records if isinstance(r, dict) and r.get("session_id") == session_id), None)
    if rec is None:
        return None

    before_ver = rec.get("before_snapshot_version")
    after_ver = rec.get("after_snapshot_version")
    state_dir = resolve_user_state_dir(loaded, user_id, guard)
    before_snap = read_dreamskill_snapshot(state_dir, before_ver, guard)
    after_snap = read_dreamskill_snapshot(state_dir, after_ver, guard)

    payload: dict[str, Any] = {
        "session_id": session_id,
        "status": rec.get("status"),
        "published": rec.get("published"),
        "usable": rec.get("usable"),
        "before_snapshot_id": before_ver,
        "after_snapshot_id": after_ver,
        "error": rec.get("error"),
    }
    snap_errors: list[str] = []
    if before_snap and before_snap.get("artifact_status") == "corrupted":
        snap_errors.append(f"before_snapshot ({before_ver}): {before_snap.get('artifact_error')}")
    if after_snap and after_snap.get("artifact_status") == "corrupted":
        snap_errors.append(f"after_snapshot ({after_ver}): {after_snap.get('artifact_error')}")
    if snap_errors:
        payload["artifact_status"] = "corrupted"
        payload["artifact_error"] = "; ".join(snap_errors)
        payload["diff_unavailable"] = True
    elif before_snap and "skills" in before_snap and after_snap and "skills" in after_snap:
        before_map = {s["skill_id"]: s["version"] for s in before_snap["skills"]}
        after_map = {s["skill_id"]: s["version"] for s in after_snap["skills"]}
        payload["added_skills"] = sorted(set(after_map) - set(before_map))
        payload["removed_skills"] = sorted(set(before_map) - set(after_map))
        payload["updated_skills"] = sorted(
            sid for sid in (set(before_map) & set(after_map)) if before_map[sid] != after_map[sid]
        )
        payload["after_skills"] = after_snap["skills"]

    native_dir = rec.get("native_run_dir")
    if isinstance(native_dir, str):
        try:
            resolved_dir = guard.resolve_dir(native_dir)
            guard.assert_tree_within_bounds(resolved_dir)
        except ViewerError as exc:
            payload["artifact_status"] = "blocked_or_missing"
            payload["artifact_error"] = exc.message
            return payload
        run_json = resolved_dir / "run.json"
        if run_json.exists() or run_json.is_symlink():
            try:
                guard.resolve(run_json, must_exist=True)
                learn_run = read_run(resolved_dir)
                if isinstance(learn_run, LearnRun):
                    payload["learn_run_id"] = learn_run.run_id
                    payload["decisions"] = [d.model_dump(mode="json") for d in learn_run.decisions]
                    payload["items"] = [item.model_dump(mode="json") for item in learn_run.items]
                    return payload
                payload["artifact_status"] = "corrupted"
                payload["artifact_error"] = f"Expected LearnRun in {run_json}, got {type(learn_run).__name__}"
                return payload
            except (ViewerError, DataError) as exc:
                payload["artifact_status"] = "corrupted"
                payload["artifact_error"] = f"{run_json}: {exc}"
                return payload
        learn_path = resolved_dir / "learn.json"
        if learn_path.exists() or learn_path.is_symlink():
            try:
                learn_json = _read_strict_json(guard, learn_path, label="learn.json")
            except ViewerError as exc:
                payload["artifact_status"] = "corrupted"
                payload["artifact_error"] = exc.message
                return payload
            if not isinstance(learn_json, dict):
                payload["artifact_status"] = "corrupted"
                payload["artifact_error"] = f"learn.json must be a JSON object: {learn_path}"
                return payload
            for key in (
                "updated_skills",
                "extraction_reference",
                "mined_tasks",
                "accepted",
                "gate_action",
                "applied_edits",
                "rejected_edits",
                "unmatched_edits",
            ):
                if key in learn_json:
                    payload[key] = learn_json[key]
    return payload
