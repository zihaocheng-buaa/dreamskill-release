"""Persistence and loading of run plans, user trajectories, and session interaction records."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue, ValidationError, model_validator

from .dataset import UserTaskBundle, read_json
from .types import (
    EvalConfigError,
    Message,
    ModelConfig,
    NonEmptyText,
    Phase,
    RunConfig,
    RunLevel,
    RunStatus,
    SessionKind,
    StrictModel,
    StopReason,
    TokenUsage,
    ToolCallRecord,
    UserId,
)

RUN_FORMAT_V3 = "eval-run-v3"
RUN_FORMAT_V4 = "eval-run-v4"
SUPPORTED_RUN_FORMATS = (RUN_FORMAT_V3, RUN_FORMAT_V4)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def redact_secret(text: str, secret: str | None = None) -> str:
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text


def redact_secrets(text: str, secrets: Sequence[str | None]) -> str:
    redacted = text
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            os.chmod(tmp_path, 0o600)
            handle.write(text)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write_text(path, text)


def safe_filename_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "session"


class PlannedSessionMeta(StrictModel):
    session_id: NonEmptyText
    phase: Phase
    session_kind: SessionKind


class UserPlanEntry(StrictModel):
    user_id: UserId
    learning_session_ids: list[NonEmptyText]
    terminal_session_ids: list[NonEmptyText]
    selection_sha256: str | None = Field(
        default=None, pattern="^[0-9a-f]{64}$", exclude_if=lambda value: value is None,
    )
    sessions: list[PlannedSessionMeta]
    directory: NonEmptyText
    completed_learning_sessions: Annotated[int, Field(ge=0)] | None = None
    completed_terminal_sessions: Annotated[int, Field(ge=0)] | None = None


class AssistantReplyRecord(StrictModel):
    turn: Annotated[int, Field(ge=1)]
    status: Literal["completed", "failed"]
    content: str | None = None
    error: str | None = None
    usage: TokenUsage
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimulatorTurnRecord(StrictModel):
    turn: Annotated[int, Field(ge=1)]
    status: Literal["succeeded", "failed"]
    rubric_check: dict[str, Any] | None = None
    reply_generation: dict[str, Any] | None = None
    reply_skipped: bool = False
    usage: TokenUsage
    attempts: Annotated[int, Field(ge=0)]
    attempt_errors: list[str] = Field(default_factory=list)
    error: str | None = None
    judge_prompt: str | None = Field(default=None, exclude_if=lambda value: value is None)
    judge_payload: str | None = Field(default=None, exclude_if=lambda value: value is None)
    judge_output: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)
    reply_prompt: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reply_payload: str | None = Field(default=None, exclude_if=lambda value: value is None)
    approval: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)
    permanent_failed_ids: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    q7_failed_ids: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    pending_item_ids: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    business_records: dict[str, JsonValue] = Field(default_factory=dict, exclude_if=lambda value: not value)


class IncompleteSessionRecord(StrictModel):
    """Persisted public transcript, replies, status, reason, and usage of an incomplete session (excluded from completed/scored)."""

    user_id: UserId
    session_id: NonEmptyText
    phase: Phase
    session_kind: SessionKind | None = None
    completed_turns: Annotated[int, Field(ge=0)]
    status: Literal["interrupted", "failed", "persistence_failed"] = "interrupted"
    reason: str | None = None
    messages: list[Message] = Field(default_factory=list)
    assistant_replies: list[AssistantReplyRecord] = Field(default_factory=list)
    simulator_turns: list[SimulatorTurnRecord] = Field(default_factory=list)
    system_usage: TokenUsage
    simulator_usage: TokenUsage
    tool_trace: list[ToolCallRecord] = Field(default_factory=list, exclude_if=lambda value: not value)
    turn1_env_diff: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)
    final_env_diff: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)


class SessionRecord(StrictModel):
    """Persisted record of one completed session interaction."""

    user_id: UserId
    session_id: NonEmptyText
    phase: Phase
    session_kind: SessionKind
    max_turns: Annotated[int, Field(ge=1)]
    turns: Annotated[int, Field(ge=0)]
    virtual_turns: Annotated[int, Field(ge=0, le=1)] = Field(
        default=0, exclude_if=lambda value: not value
    )
    stop_reason: StopReason
    messages: list[Message]
    assistant_replies: list[AssistantReplyRecord]
    simulator_turns: list[SimulatorTurnRecord]
    system_usage: TokenUsage
    simulator_usage: TokenUsage
    tool_trace: list[ToolCallRecord] = Field(default_factory=list, exclude_if=lambda value: not value)
    turn1_env_diff: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)
    final_env_diff: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _validate_transcript_structure(self) -> "SessionRecord":
        if not self.messages or self.messages[0].role != "user":
            raise ValueError("SessionRecord.messages must start with a user message")
        for prev, curr in zip(self.messages, self.messages[1:]):
            if prev.role == curr.role:
                raise ValueError("SessionRecord.messages must alternate between user and assistant roles")
        assistant_count = sum(1 for msg in self.messages if msg.role == "assistant")
        if self.virtual_turns and (self.phase != "terminal" or assistant_count < 1):
            raise ValueError("SessionRecord.virtual_turns requires a terminal session with at least one completed turn")
        if assistant_count + self.virtual_turns != self.turns:
            raise ValueError(
                f"SessionRecord.turns ({self.turns}) disagrees with assistant message count ({assistant_count})"
                + (f" plus virtual_turns ({self.virtual_turns})" if self.virtual_turns else "")
            )
        if self.turns > self.max_turns:
            raise ValueError(f"SessionRecord.turns ({self.turns}) cannot exceed max_turns ({self.max_turns})")
        if (self.turn1_env_diff is None) != (self.final_env_diff is None):
            raise ValueError("SessionRecord must include both turn1_env_diff and final_env_diff or neither")
        if self.tool_trace and self.turn1_env_diff is None:
            raise ValueError("SessionRecord with tool_trace requires turn1_env_diff and final_env_diff")
        return self


class UserTrajectoryRecord(StrictModel):
    """Persisted per-user progress and session file index."""

    user_id: UserId
    planned_learning_sessions: Annotated[int, Field(ge=0)]
    planned_terminal_sessions: Annotated[int, Field(ge=1)]
    completed_learning_sessions: Annotated[int, Field(ge=0)]
    completed_terminal_sessions: Annotated[int, Field(ge=0)]
    session_files: list[NonEmptyText]


class RunManifest(StrictModel):
    """Top-level persisted run plan and lifecycle status in run.json."""

    format_version: Literal["eval-run-v3", "eval-run-v4"] = RUN_FORMAT_V4
    level: RunLevel
    dataset_dir: NonEmptyText
    system_name: str | None
    max_turns: Annotated[int, Field(ge=1)]
    user_ids: list[UserId]
    planned_learning_sessions: Annotated[int, Field(ge=0)]
    planned_terminal_sessions: Annotated[int, Field(ge=1)]
    completed_learning_sessions: Annotated[int, Field(ge=0)] = 0
    completed_terminal_sessions: Annotated[int, Field(ge=0)] = 0
    run_status: RunStatus = "running"
    simulator_config: ModelConfig
    rubric_check_config: ModelConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    judge_config: ModelConfig | None
    plan: dict[str, UserPlanEntry]
    incomplete_sessions: list[IncompleteSessionRecord] = Field(default_factory=list)
    started_at: NonEmptyText
    closed_at: str | None = None
    error: str | None = None


def validate_output_dir(output_dir: Path, *, dataset_dir: Path) -> Path:
    """Resolve and verify output_dir is outside dataset_dir and does not already exist."""
    out_dir = Path(output_dir).resolve()
    resolved_dataset = Path(dataset_dir).resolve()
    if out_dir == resolved_dataset or out_dir.is_relative_to(resolved_dataset):
        raise EvalConfigError(
            f"output_dir ({out_dir}) must not be inside dataset_dir ({resolved_dataset}); "
            "choose a separate directory outside the dataset"
        )
    if out_dir.exists() or out_dir.is_symlink():
        raise EvalConfigError(f"output_dir already exists; choose a new directory: {out_dir}")
    return out_dir


def initialize_run_dir(config: RunConfig, bundles: list[UserTaskBundle]) -> tuple[Path, RunManifest]:
    """Create a fresh output_dir and persist the validated run plan into run.json."""
    out_dir = validate_output_dir(config.output_dir, dataset_dir=config.dataset_dir)

    plan: dict[str, UserPlanEntry] = {}
    planned_learning = 0
    planned_terminal = 0
    for bundle in bundles:
        learning_ids = [s.session_id for s in bundle.public.learning_sessions]
        terminal_ids = [s.session_id for s in bundle.public.terminal_sessions]
        planned_learning += len(learning_ids)
        planned_terminal += len(terminal_ids)
        plan[bundle.user_id] = UserPlanEntry(
            user_id=bundle.user_id,
            learning_session_ids=learning_ids,
            terminal_session_ids=terminal_ids,
            selection_sha256=bundle.selection_sha256,
            sessions=[
                PlannedSessionMeta(
                    session_id=s.session_id,
                    phase=s.phase,
                    session_kind=bundle.rubrics[s.session_id].session_kind,
                )
                for s in bundle.public.all_sessions()
            ],
            directory=f"trajectories/{bundle.user_id}",
        )

    manifest = RunManifest(
        level=config.level,
        dataset_dir=str(Path(config.dataset_dir).resolve()),
        system_name=config.system_name,
        max_turns=config.max_turns,
        user_ids=[b.user_id for b in bundles],
        planned_learning_sessions=planned_learning,
        planned_terminal_sessions=planned_terminal,
        run_status="running",
        simulator_config=config.simulator,
        rubric_check_config=config.rubric_check,
        judge_config=config.judge,
        plan=plan,
        started_at=utc_timestamp(),
    )

    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        if out_dir.exists() or out_dir.is_symlink():
            raise EvalConfigError(f"output_dir already exists; choose a new directory: {out_dir}") from exc
        raise EvalConfigError(f"cannot create output_dir because a parent path is not a directory: {out_dir}") from exc
    except NotADirectoryError as exc:
        raise EvalConfigError(f"cannot create output_dir because a parent path is not a directory: {out_dir}") from exc

    try:
        write_json(out_dir / "run.json", manifest.model_dump(mode="json"))
    except BaseException:
        try:
            out_dir.rmdir()
        except OSError:
            pass
        raise
    return out_dir, manifest


def save_session_record(
    run_dir: Path,
    user_plan: UserPlanEntry,
    session_index: int,
    record: SessionRecord,
    session_files: list[str],
    *,
    completed_learning: int,
    completed_terminal: int,
) -> str:
    """Persist one completed SessionRecord and update the user's trajectory index."""
    user_dir = run_dir / user_plan.directory
    rel_session = f"sessions/{session_index:04d}_{safe_filename_component(record.session_id)}.json"
    session_path = user_dir / rel_session
    write_json(session_path, record.model_dump(mode="json"))

    updated_files = [*session_files, rel_session]
    user_record = UserTrajectoryRecord(
        user_id=user_plan.user_id,
        planned_learning_sessions=len(user_plan.learning_session_ids),
        planned_terminal_sessions=len(user_plan.terminal_session_ids),
        completed_learning_sessions=completed_learning,
        completed_terminal_sessions=completed_terminal,
        session_files=updated_files,
    )
    try:
        write_json(user_dir / "user.json", user_record.model_dump(mode="json"))
    except BaseException:
        session_path.unlink(missing_ok=True)
        raise
    return rel_session


def save_manifest(run_dir: Path, manifest: RunManifest) -> None:
    write_json(run_dir / "run.json", manifest.model_dump(mode="json"))


def load_saved_run(
    run_dir: Path,
) -> tuple[RunManifest, dict[str, list[SessionRecord]]]:
    """Read a sealed persisted run manifest and all saved SessionRecords from disk."""
    root = Path(run_dir).resolve()
    manifest_path = root / "run.json"
    if not manifest_path.is_file():
        raise EvalConfigError(f"missing run.json in {root}")
    raw_manifest = read_json(manifest_path)
    if not isinstance(raw_manifest, dict):
        raise EvalConfigError(f"invalid run.json in {root}: expected a JSON object")
    if raw_manifest.get("kind") == "interactive_run":
        raise EvalConfigError(
            f"legacy run directory {root} (kind='interactive_run') is not supported by eval.score_run; "
            "re-score legacy runs with the matching version of `benchmark.interactive_evaluate score`"
        )
    fmt = raw_manifest.get("format_version")
    if fmt in ("eval-run-v1", "eval-run-v2"):
        raise EvalConfigError(f"legacy {fmt} manifest in {root}; eval.score_run requires eval-run-v3 or eval-run-v4")
    if fmt not in SUPPORTED_RUN_FORMATS:
        raise EvalConfigError(f"unsupported run format_version: {fmt!r} in {root}")
    try:
        manifest = RunManifest.model_validate(raw_manifest)
    except ValidationError as exc:
        raise EvalConfigError(f"invalid run.json in {root}: {exc}") from exc
    if manifest.run_status == "running" or manifest.closed_at is None:
        raise EvalConfigError(
            f"cannot score unsealed run {root} (run_status={manifest.run_status!r}); close the run first"
        )

    if len(manifest.user_ids) != len(set(manifest.user_ids)):
        raise EvalConfigError("duplicate user_ids in run.json")
    if set(manifest.plan) != set(manifest.user_ids):
        raise EvalConfigError(f"run.json plan keys {sorted(manifest.plan)} do not match user_ids {manifest.user_ids}")
    planned_learning = sum(len(manifest.plan[uid].learning_session_ids) for uid in manifest.user_ids)
    planned_terminal = sum(len(manifest.plan[uid].terminal_session_ids) for uid in manifest.user_ids)
    if (
        planned_learning != manifest.planned_learning_sessions
        or planned_terminal != manifest.planned_terminal_sessions
    ):
        raise EvalConfigError(
            f"run.json planned session totals ({manifest.planned_learning_sessions} learning, "
            f"{manifest.planned_terminal_sessions} terminal) disagree with per-user plan "
            f"({planned_learning} learning, {planned_terminal} terminal)"
        )

    sessions_by_user: dict[str, list[SessionRecord]] = {}
    planned_by_user: dict[str, dict[str, PlannedSessionMeta]] = {}
    total_loaded_learning = 0
    total_loaded_terminal = 0

    for uid in manifest.user_ids:
        user_plan = manifest.plan[uid]
        if user_plan.user_id != uid:
            raise EvalConfigError(f"run.json plan entry for {uid!r} has mismatched user_id {user_plan.user_id!r}")
        learning_ids = [m.session_id for m in user_plan.sessions if m.phase == "learning"]
        terminal_ids = [m.session_id for m in user_plan.sessions if m.phase == "terminal"]
        planned_map = {m.session_id: m for m in user_plan.sessions}
        if (
            len(planned_map) != len(user_plan.sessions)
            or learning_ids != user_plan.learning_session_ids
            or terminal_ids != user_plan.terminal_session_ids
        ):
            raise EvalConfigError(
                f"run.json plan sessions for user {uid!r} disagree with learning_session_ids/terminal_session_ids"
            )
        planned_by_user[uid] = planned_map

        user_dir = (root / user_plan.directory).resolve()
        if not user_dir.is_relative_to(root):
            raise EvalConfigError(f"trajectory directory for user {uid!r} escapes run_dir: {user_plan.directory!r}")
        user_meta_path = user_dir / "user.json"

        expected_u_learning = user_plan.completed_learning_sessions
        expected_u_terminal = user_plan.completed_terminal_sessions
        if not user_meta_path.is_file():
            if (expected_u_learning is not None and expected_u_learning > 0) or (
                expected_u_terminal is not None and expected_u_terminal > 0
            ):
                raise EvalConfigError(
                    f"missing {user_plan.directory}/user.json for user {uid!r}: "
                    f"manifest records {expected_u_learning} learning and {expected_u_terminal} terminal completed sessions"
                )
            sessions_dir = user_dir / "sessions"
            if sessions_dir.is_dir() and any(sessions_dir.glob("*.json")):
                raise EvalConfigError(
                    f"missing {user_plan.directory}/user.json for user {uid!r} while session files exist in {sessions_dir}"
                )
            sessions_by_user[uid] = []
            continue

        try:
            user_meta = UserTrajectoryRecord.model_validate(read_json(user_meta_path))
        except ValidationError as exc:
            raise EvalConfigError(f"invalid {user_plan.directory}/user.json: {exc}") from exc
        if user_meta.user_id != uid:
            raise EvalConfigError(f"{user_plan.directory}/user.json user_id {user_meta.user_id!r} differs from {uid!r}")
        if user_meta.planned_learning_sessions != len(user_plan.learning_session_ids) or (
            user_meta.planned_terminal_sessions != len(user_plan.terminal_session_ids)
        ):
            raise EvalConfigError(f"{user_plan.directory}/user.json planned session counts disagree with run.json")

        sessions: list[SessionRecord] = []
        seen_sids: set[str] = set()
        for rel in user_meta.session_files:
            session_path = (user_dir / rel).resolve()
            if not session_path.is_relative_to(user_dir):
                raise EvalConfigError(f"session file {rel!r} escapes trajectory directory for user {uid!r}")
            if not session_path.is_file():
                raise EvalConfigError(f"missing session record {user_plan.directory}/{rel} for user {uid!r}")
            try:
                rec = SessionRecord.model_validate(read_json(session_path))
            except ValidationError as exc:
                raise EvalConfigError(f"invalid session record {user_plan.directory}/{rel}: {exc}") from exc
            if fmt == RUN_FORMAT_V4 and rec.virtual_turns:
                raise EvalConfigError(f"invalid eval-run-v4 session record {user_plan.directory}/{rel}: virtual turns are not supported")
            if rec.user_id != uid:
                raise EvalConfigError(
                    f"session record {user_plan.directory}/{rel} user_id {rec.user_id!r} differs from {uid!r}"
                )
            if rec.max_turns != manifest.max_turns:
                raise EvalConfigError(
                    f"session record {user_plan.directory}/{rel} max_turns ({rec.max_turns}) "
                    f"disagrees with run.json max_turns ({manifest.max_turns})"
                )
            planned_meta = planned_map.get(rec.session_id)
            if planned_meta is None:
                raise EvalConfigError(f"session {rec.session_id!r} in {user_plan.directory}/{rel} is not in run.json plan")
            if rec.phase != planned_meta.phase or rec.session_kind != planned_meta.session_kind:
                raise EvalConfigError(
                    f"session {rec.session_id!r} metadata disagrees with run.json plan"
                )
            if rec.session_id in seen_sids:
                raise EvalConfigError(f"duplicate session {rec.session_id!r} in {user_plan.directory}/user.json")
            seen_sids.add(rec.session_id)
            sessions.append(rec)

        loaded_u_learning = sum(1 for s in sessions if s.phase == "learning")
        loaded_u_terminal = sum(1 for s in sessions if s.phase == "terminal")
        if (
            loaded_u_learning != user_meta.completed_learning_sessions
            or loaded_u_terminal != user_meta.completed_terminal_sessions
        ):
            raise EvalConfigError(
                f"{user_plan.directory}/user.json completed counts "
                f"({user_meta.completed_learning_sessions} learning, {user_meta.completed_terminal_sessions} terminal) "
                f"disagree with loaded sessions ({loaded_u_learning} learning, {loaded_u_terminal} terminal)"
            )
        if expected_u_learning is not None and loaded_u_learning != expected_u_learning:
            raise EvalConfigError(
                f"user {uid!r} loaded {loaded_u_learning} learning sessions but manifest records {expected_u_learning}"
            )
        if expected_u_terminal is not None and loaded_u_terminal != expected_u_terminal:
            raise EvalConfigError(
                f"user {uid!r} loaded {loaded_u_terminal} terminal sessions but manifest records {expected_u_terminal}"
            )

        total_loaded_learning += loaded_u_learning
        total_loaded_terminal += loaded_u_terminal
        sessions_by_user[uid] = sessions

    if (
        total_loaded_learning != manifest.completed_learning_sessions
        or total_loaded_terminal != manifest.completed_terminal_sessions
    ):
        raise EvalConfigError(
            f"run.json records {manifest.completed_learning_sessions} learning and "
            f"{manifest.completed_terminal_sessions} terminal completed sessions, "
            f"but trajectory user.json indices yielded {total_loaded_learning} learning and "
            f"{total_loaded_terminal} terminal sessions"
        )
    if manifest.run_status in {"completed", "completed_with_errors"} and (
        total_loaded_learning != manifest.planned_learning_sessions
        or total_loaded_terminal != manifest.planned_terminal_sessions
    ):
        raise EvalConfigError(
            f"run_status={manifest.run_status!r} requires all planned sessions "
            f"({manifest.planned_learning_sessions} learning, {manifest.planned_terminal_sessions} terminal), "
            f"but found {total_loaded_learning} learning and {total_loaded_terminal} terminal"
        )

    seen_incomplete: set[tuple[str, str]] = set()
    for inc in manifest.incomplete_sessions:
        if inc.user_id not in planned_by_user:
            raise EvalConfigError(f"incomplete_sessions references unknown user {inc.user_id!r}")
        planned_meta = planned_by_user[inc.user_id].get(inc.session_id)
        if planned_meta is None or planned_meta.phase != inc.phase or (
            inc.session_kind is not None and planned_meta.session_kind != inc.session_kind
        ):
            raise EvalConfigError(
                f"incomplete_sessions entry ({inc.user_id!r}, {inc.session_id!r}) disagrees with run.json plan"
            )
        key = (inc.user_id, inc.session_id)
        if key in seen_incomplete:
            raise EvalConfigError(f"duplicate incomplete_sessions entry for {key!r}")
        seen_incomplete.add(key)
        if any(s.session_id == inc.session_id for s in sessions_by_user[inc.user_id]):
            raise EvalConfigError(
                f"session {inc.session_id!r} for user {inc.user_id!r} appears in both completed sessions and incomplete_sessions"
            )

    return manifest, sessions_by_user
