"""Bound automatic recovery to known transient failures and confirmed session boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval.dataset import read_json
from eval.recorder import utc_timestamp

RESTART_DELAYS = (5, 10, 15)
_STAGES = {"respond", "learn_turn", "learn_session", "step"}


def pending(directory: Path) -> bool:
    return any(directory.glob("pending-*.json"))


def _latest_checkpoint(root, row):
    for attempt in (row, *reversed(row.get("attempts", []))):
        path = root / attempt["directory"] / "checkpoint.json"
        if path.is_file():
            return path
    return None


def pause(row, reason):
    row["status"] = "failed"
    row["recovery"] = {**row.get("recovery", {}), "status": "paused", "reason": reason, "at": utc_timestamp()}


def _schedule(row, fingerprint):
    previous = row.get("recovery", {})
    boundary = len(row["completed"])
    same = previous.get("confirmed") == boundary
    count = previous.get("count", 0) if same else 0
    if count >= len(RESTART_DELAYS):
        pause(row, "session_limit")
        return False
    if same and fingerprint == previous.get("failure"):
        pause(row, "repeated_failure")
        return False
    row["recovery"] = {
        "status": "retrying", "confirmed": boundary, "count": count + 1,
        "failure": fingerprint, "at": utc_timestamp(),
    }
    return True


def retry_session(log) -> bool:
    """Only failures attributed to the active turn may trigger a fresh session."""
    row, call = log.row, log.latest
    if pending(log.directory):
        pause(row, "outcome_unknown")
        return False
    if row["status"] == "completed":
        if "recovery" in row:
            row["recovery"].update(status="recovered", at=utc_timestamp())
        return False
    if len(row["errors"]) != 1 or not call or call["status"] != "failed":
        pause(row, "review_required")
        return False
    error, code = row["errors"][0], call["status_code"]
    if (
        error["stage"] not in _STAGES or not error["session_id"]
        or (error["session_id"], error["turn"]) != (call["session_id"], call["turn"])
        or (error["stage"] == "step") != (call["bucket"] == "environment")
        or error["type"] not in {"ModelCallError", "UseRunError", "LearningRunError", "ProtocolError", "APIStatusError"}
        or (error["type"] == "ProtocolError" and error.get("reason") != "simulator_error")
    ):
        pause(row, "review_required")
        return False
    rejected = code in (408, 409, 429) or (code is not None and 500 <= code <= 599)
    unsent = not call["sent"] and call["error"] in {
        "APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "TimeoutError", "PoolTimeout",
    }
    if not (rejected or unsent):
        pause(row, "permanent_error")
        return False
    if row["completed"] and _latest_checkpoint(log.root, row) is None:
        pause(row, "missing_checkpoint")
        return False
    return _schedule(row, [error["stage"], error["turn"], call["role"], code or call["error"]])


def after_exit(root: Path, previous: dict[str, Any], fresh: dict[str, Any]) -> bool:
    """Preserve paused rows, including a worker killed before a call could be accounted for."""
    directory = root / previous["directory"]
    if not directory.exists():
        return True
    if previous["status"] == "failed" and previous.get("recovery", {}).get("status") != "retrying":
        fresh.update(previous)
        return False
    path = _latest_checkpoint(root, previous)
    if path is not None:
        saved = read_json(path)
        completed = saved["completed"]
        if completed != fresh["unexecuted"][:len(completed)]:
            raise ValueError("checkpoint is not a prefix of the planned sessions")
        previous["completed"] = completed
        previous["unexecuted"] = fresh["unexecuted"][len(completed):]
    reason = None
    if pending(directory):
        reason = "outcome_unknown"
    elif (previous["completed"] and path is None) or (directory / "no-checkpoint.json").exists():
        reason = "missing_checkpoint"
    elif (directory / "failures.jsonl").exists() and (directory / "failures.jsonl").stat().st_size:
        if previous.get("recovery", {}).get("status") != "retrying" and previous["status"] != "cancelled":
            reason = "unsealed_failure"
    if reason:
        pause(previous, reason)
    elif previous["status"] != "cancelled" and previous["status"] != "failed":
        _schedule(previous, ["worker_exit"])
    if previous.get("recovery", {}).get("status") == "paused":
        fresh.update(previous)
        return False
    if "recovery" in previous:
        fresh["recovery"] = previous["recovery"].copy()
        fresh["recovery"]["status"] = "resuming"
    return True
