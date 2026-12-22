"""Persist confirmed session boundaries, leaving interrupted attempts intact."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from uuid import uuid4

from eval.dataset import loads_strict, read_json
from eval.recorder import write_json

from . import recovery
from .selection import TOOL_ENVS_DIR, _INPUTS


def input_digest(root, cases):
    """Cover public data, simulator cards, rubrics and tool state for the scheduled users."""
    digest = sha256()
    for case in cases:
        parts = (*_INPUTS, TOOL_ENVS_DIR) if case.level == 3 else _INPUTS
        for part in parts:
            path = root / f"L{case.level}" / part / f"{case.user_id}.json"
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest() if path.exists() else b"absent")
    return digest.hexdigest()


@contextmanager
def exclusive_run(root):
    """Release ownership even on process death."""
    import fcntl

    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another process is running this experiment") from None
        yield


def resume_rows(root, manifest):
    """Validate the original scope before replacing any manifest or journal."""
    old = read_json(root / "run.json")
    if manifest.get("auto_recover") and not old.get("auto_recover"):
        raise ValueError("automatic recovery requires an original run with auto_recover enabled")
    for field in ("format_version", "run_id", "first", "input_sha256", "versions", "effective_models", "plan"):
        before, after = old.get(field), manifest[field]
        if field == "plan":
            before, after = [dict(v, concurrency=None, output_dir=None) for v in (before, after)]
        if before != after:
            raise ValueError(f"cannot resume with different {field}")
    if (old["inspection"] is None) != (manifest["inspection"] is None):
        raise ValueError("resume requires the original after_first inspection policy")
    manifest["started_at"] = old["started_at"]
    for row, previous in zip(manifest["trajectories"], old["trajectories"], strict=True):
        if any(row[key] != previous[key] for key in ("method", "level", "user_id", "repeat")):
            raise ValueError("cannot resume a different trajectory order")
        if previous["status"] == "completed":
            directory = root / previous["directory"]
            if not (directory / "environment/report/report.json").is_file() or previous["completed"] != row["unexecuted"]:
                raise ValueError("incomplete archive for completed trajectory")
            row.update(previous)
            continue
        if manifest.get("auto_recover") and not recovery.after_exit(root, previous, row):
            continue
        new_attempt(root, row, previous)


def new_attempt(root, row, previous):
    attempts = list(previous.get("attempts", []))
    if (root / previous["directory"]).is_dir():
        attempts.append({k: v for k, v in previous.items() if k != "attempts"})
    row["attempts"] = attempts
    row["directory"] = row["directory"].split("-")[0] + "-" + uuid4().hex


def paired_checkpoint(log):
    """Locate a completed Full run. Only the learning prefix may be imported."""
    source = log.row.get("learning_source")
    if not source:
        return None
    directory = log.root / source["directory"]
    if source.get("frozen_prefix"):
        data = read_json(directory / "frozen.json")
        expected = log.row["unexecuted"][:log.row["reused_learning"]]
    else:
        data = read_json(directory / "checkpoint.json")
        expected = log.row["unexecuted"]
    if (
        data["pending"] or data["completed"] != expected
        or data["workspace"] != source["workspace"]
        or data["version"] != data["frozen_version"] or data["version"] != source["version"]
    ):
        raise ValueError("inconsistent frozen learning source for paired Test")
    return directory, data


def previous_checkpoint(log):
    for attempt in reversed(log.row.get("attempts", [])):
        directory = log.root / attempt["directory"]
        path = directory / "checkpoint.json"
        if path.exists():
            data = read_json(path)
            if data["completed"] != log.row["unexecuted"][:len(data["completed"])]:
                raise ValueError("checkpoint is not a prefix of the planned sessions")
            return directory, data
    return None


def initialize_calls(log):
    """Keep all recorded calls, even for work discarded at rollback."""
    for name in ("calls.jsonl", "model_io.jsonl"):
        _restore_attempts(log, name)


def _restore_attempts(log, name):
    target = log.directory / name
    temp = target.with_suffix(".tmp")
    with temp.open("xb") as out:
        temp.chmod(0o600)
        for attempt in reversed(log.row.get("attempts", [])):
            path = log.root / attempt["directory"] / target.name
            if path.exists():
                with path.open("rb") as source:
                    for line in source:
                        if line.endswith(b"\n"):
                            out.write(line)
                break
    temp.replace(target)


def calls(log):
    with (log.directory / "calls.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield loads_strict(line)


_JOURNALS = ("events", "decisions", "versions")


def restore_journals(log, directory, data):
    """Discard initialization of the temporary empty learner, then append to confirmed evidence."""
    for name in _JOURNALS:
        path = directory / f"{name}.jsonl"
        size = data["offsets"][name]
        with path.open("rb") as stream:
            prefix = stream.read(size)
        if len(prefix) != size:
            raise ValueError("truncated checkpoint journal")
        (log.directory / path.name).write_bytes(prefix)


def save_checkpoint(trajectory):
    learner = trajectory.learner
    log = trajectory.log
    if not (hasattr(learner, "checkpoint") and hasattr(learner, "restore")):
        if log.auto_recover:
            write_json(log.directory / "no-checkpoint.json", {"completed": log.row["completed"]})
        return
    log.stage = "checkpoint"
    write_json(log.directory / "checkpoint.json", {
        "person_ref": trajectory.resources.person_ref, "version": trajectory.version,
        "pending": trajectory.pending, "state": learner.checkpoint(),
        "environment": trajectory.env.run_dir.name,
        "offsets": {name: (log.directory / f"{name}.jsonl").stat().st_size for name in _JOURNALS},
        **{key: log.row[key] for key in ("completed", "initial_version", "frozen_version", "workspace")},
    })
