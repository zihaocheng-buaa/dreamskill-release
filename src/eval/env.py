"""Stateful evaluation environment for conversations and Level 3 tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from ._tool_session import MalformedToolCall, ToolSession, _redact_business_value, _secret_patterns
from .dataset import SessionRubric, PrivateUserCard, PublicSession, UserTaskBundle, load_selected_dataset, read_json
from .recorder import (
    AssistantReplyRecord,
    IncompleteSessionRecord,
    RunManifest,
    SessionRecord,
    SimulatorTurnRecord,
    initialize_run_dir,
    redact_secrets,
    safe_filename_component,
    save_manifest,
    save_session_record,
    utc_timestamp,
    validate_output_dir,
)
from .scoring import score_run
from .simulator import SimulatorStepOutcome, UserSimulator
from .types import (
    AssistantReply,
    EvalConfigError,
    EvalOrderError,
    EvalReport,
    EvalStateError,
    EvalTurnError,
    Message,
    Phase,
    RunConfig,
    RunStatus,
    SessionEnd,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolOutput,
    TurnInput,
)


@dataclass
class _UserProgress:
    user_id: str
    learning_cursor: int = 0
    terminal_cursor: int = 0
    completed_learning: int = 0
    completed_terminal: int = 0
    session_files: list[str] = field(default_factory=list)


@dataclass
class _ActiveSession:
    user_id: str
    pub_session: PublicSession
    card: PrivateUserCard
    rubric: SessionRubric
    messages: list[Message]
    pending_turn: TurnInput | None
    tools: ToolSession | None = None
    assistant_replies: list[AssistantReplyRecord] = field(default_factory=list)
    simulator_turns: list[SimulatorTurnRecord] = field(default_factory=list)
    system_usage: TokenUsage = field(default_factory=TokenUsage)
    simulator_usage: TokenUsage = field(default_factory=TokenUsage)
    completed_turns: int = 0
    pending_stop_reason: StopReason | None = None
    persistence_error: str | None = None


class EvalEnv:
    """Stateful multi-turn interactive evaluation environment."""

    def __init__(
        self,
        *,
        config: RunConfig,
        run_dir: Path,
        manifest: RunManifest,
        bundles: dict[str, UserTaskBundle],
        simulator: UserSimulator,
        secrets: Sequence[str] = (),
    ) -> None:
        self._config = config
        self._run_dir = run_dir
        self._manifest = manifest
        self._bundles = bundles
        self._simulator = simulator
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)
        self._patterns = _secret_patterns(self._secrets)
        self._user_order: tuple[str, ...] = tuple(manifest.user_ids)
        self._started_users: set[str] = set()
        self._progress: dict[str, _UserProgress] = {
            uid: _UserProgress(user_id=uid) for uid in self._user_order
        }
        self._current_user_id: str | None = None
        self._active_session: _ActiveSession | None = None
        self._has_session_errors: bool = False
        self._step_idle = asyncio.Event()
        self._step_idle.set()
        self._close_task: asyncio.Task[EvalReport] | None = None
        self._close_error: str | None = None
        self._manifest_write_failed: bool = False

    @classmethod
    async def init(cls, config: RunConfig) -> "EvalEnv":
        """Validate config, credentials, evaluation level, and selected users; register the run plan."""
        if not isinstance(config, RunConfig):
            raise EvalConfigError("EvalEnv.init expects a RunConfig instance")

        secrets = []
        models = {}
        for role in ("simulator", "rubric_check", "judge"):
            settings = getattr(config, role)
            if settings is not None:
                base_url, api_key = settings.resolve_endpoint()
                models[role] = settings.model_copy(update={"base_url": base_url})
                secrets.append(api_key)
        resolved_config = config.model_copy(update=models)
        validate_output_dir(resolved_config.output_dir, dataset_dir=resolved_config.dataset_dir)

        bundles = load_selected_dataset(
            resolved_config.dataset_dir,
            level=resolved_config.level,
            user_ids=resolved_config.user_ids,
            terminal_session_ids=resolved_config.terminal_session_ids,
        )
        simulator = UserSimulator(
            resolved_config.simulator, level=resolved_config.level, rubric_check=resolved_config.rubric_check,
        )
        try:
            run_dir, manifest = initialize_run_dir(resolved_config, bundles)
        except BaseException:
            await simulator.aclose()
            raise
        return cls(
            config=resolved_config,
            run_dir=run_dir,
            manifest=manifest,
            bundles={bundle.user_id: bundle for bundle in bundles},
            simulator=simulator,
            secrets=secrets,
        )

    @property
    def user_ids(self) -> tuple[str, ...]:
        """Ordered user IDs registered for this run."""
        return self._user_order

    @property
    def run_dir(self) -> Path:
        """Resolved directory where run trajectories and report artifacts are stored."""
        return self._run_dir

    @property
    def max_tool_calls_per_turn(self) -> int:
        return self._config.max_tool_calls_per_turn

    def _require_open(self) -> None:
        if self._close_task is not None:
            raise EvalStateError("EvalEnv instance is already closed")

    def _current_user_has_pending_sessions(self) -> bool:
        if self._current_user_id is None:
            return False
        if self._active_session is not None:
            return True
        bundle = self._bundles[self._current_user_id]
        prog = self._progress[self._current_user_id]
        return (
            prog.completed_learning < len(bundle.public.learning_sessions)
            or prog.completed_terminal < len(bundle.public.terminal_sessions)
        )

    async def reset(self, user_id: str) -> None:
        """Start one selected user's trajectory on this EvalEnv instance."""
        self._require_open()
        if not isinstance(user_id, str) or user_id not in self._bundles:
            raise EvalOrderError(
                f"user_id {user_id!r} is not in this run's selected users: {list(self._user_order)}"
            )
        if user_id in self._started_users:
            raise EvalOrderError(f"reset() has already been called for user_id {user_id!r}")
        if self._current_user_has_pending_sessions():
            raise EvalOrderError(
                f"cannot switch to user {user_id!r} while current user {self._current_user_id!r} "
                "still has unfinished sessions"
            )
        self._started_users.add(user_id)
        self._current_user_id = user_id

    def restore_sessions(self, source: Path, completed: Sequence[str]) -> None:
        """Import a confirmed prefix after reset without generating any new turns."""
        self._require_open()
        uid = self._current_user_id
        if uid is None or self._active_session is not None or self._progress[uid].session_files:
            raise EvalOrderError("restore requires a newly reset user")
        prog = self._progress[uid]
        public = self._bundles[uid].public
        sessions = (*public.learning_sessions, *public.terminal_sessions)
        plan = self._manifest.plan[uid]
        for index, sid in enumerate(completed):
            filename = f"{index:04d}_{safe_filename_component(sid)}.json"
            record = SessionRecord.model_validate(read_json(source / plan.directory / "sessions" / filename))
            if (index >= len(sessions) or sid != sessions[index].session_id or record.session_id != sid
                    or record.user_id != uid or record.phase != sessions[index].phase
                    or record.max_turns != self._config.max_turns
                    or record.stop_reason in {"system_error", "simulator_error"}):
                raise EvalOrderError("checkpoint does not match scheduled sessions")
            learning = prog.completed_learning + int(record.phase == "learning")
            terminal = prog.completed_terminal + int(record.phase == "terminal")
            path = save_session_record(
                self._run_dir, plan, index, record, prog.session_files,
                completed_learning=learning, completed_terminal=terminal,
            )
            prog.session_files.append(path)
            prog.learning_cursor = prog.completed_learning = learning
            prog.terminal_cursor = prog.completed_terminal = terminal

    async def next_session(self, *, phase: Phase) -> TurnInput | None:
        """Open the next planned learning or terminal session for the active user, or return None if exhausted."""
        self._require_open()
        if phase not in ("learning", "terminal"):
            raise EvalOrderError(f"phase must be 'learning' or 'terminal', got {phase!r}")
        if self._current_user_id is None:
            raise EvalOrderError("reset(user_id) must be called before next_session()")
        if self._active_session is not None:
            raise EvalOrderError(
                f"cannot start a new session while {self._active_session.pub_session.session_id!r} is still active"
            )

        uid = self._current_user_id
        bundle = self._bundles[uid]
        prog = self._progress[uid]

        if phase == "learning":
            if prog.learning_cursor >= len(bundle.public.learning_sessions):
                return None
            pub_session = bundle.public.learning_sessions[prog.learning_cursor]
        else:
            if prog.completed_learning < len(bundle.public.learning_sessions):
                raise EvalOrderError(
                    f"cannot start terminal phase for user {uid!r} while learning sessions remain unfinished"
                )
            if prog.terminal_cursor >= len(bundle.public.terminal_sessions):
                return None
            pub_session = bundle.public.terminal_sessions[prog.terminal_cursor]

        initial_msg = Message(
            message_id=f"{pub_session.session_id}:u0",
            role="user",
            content=pub_session.initial_prompt,
        )
        turn_input = TurnInput(
            user_id=uid,
            session_id=pub_session.session_id,
            phase=pub_session.phase,
            turn=1,
            max_turns=self._config.max_turns,
            messages=(initial_msg,),
            tools=tuple(pub_session.tools),
        )
        self._active_session = _ActiveSession(
            user_id=uid,
            pub_session=pub_session,
            card=bundle.user_cards[pub_session.session_id],
            rubric=bundle.rubrics[pub_session.session_id],
            messages=[initial_msg],
            pending_turn=turn_input,
            tools=(
                ToolSession(pub_session, bundle.tool_envs.get(pub_session.session_id))
                if self._config.level == 3 else None
            ),
        )
        if phase == "learning":
            prog.learning_cursor += 1
        else:
            prog.terminal_cursor += 1
        return turn_input

    async def call_tool(self, turn: TurnInput, call: ToolCall | MalformedToolCall) -> ToolOutput:
        """Count a Level 3 action and execute it only when its arguments were decoded."""
        self._require_open()
        if self._config.level != 3:
            raise EvalOrderError("tool calls require level=3")
        if not isinstance(turn, TurnInput) or not isinstance(call, (ToolCall, MalformedToolCall)):
            raise EvalTurnError("tool execution requires a TurnInput and a tool call")
        active = self._active_session
        if active is None:
            raise EvalOrderError("no active session for tool execution")
        if not self._step_idle.is_set() or turn is not active.pending_turn:
            raise EvalTurnError("tool execution requires the original pending TurnInput")
        tools = active.tools
        assert tools is not None
        if tools.turn_calls >= self.max_tool_calls_per_turn:
            raise EvalTurnError(f"max_tool_calls_per_turn ({self.max_tool_calls_per_turn}) exceeded")
        return tools.call(turn.turn, call)

    def _finish_active_session(self, stop_reason: StopReason) -> SessionEnd:
        active = self._active_session
        assert active is not None
        uid = active.user_id
        prog = self._progress[uid]
        pub_session = active.pub_session
        session_index = len(prog.session_files)

        next_completed_learning = prog.completed_learning + (1 if pub_session.phase == "learning" else 0)
        next_completed_terminal = prog.completed_terminal + (1 if pub_session.phase == "terminal" else 0)
        record = SessionRecord(
            user_id=uid,
            session_id=pub_session.session_id,
            phase=pub_session.phase,
            session_kind=active.rubric.session_kind,
            max_turns=self._config.max_turns,
            turns=active.completed_turns,
            stop_reason=stop_reason,
            messages=list(active.messages),
            assistant_replies=list(active.assistant_replies),
            simulator_turns=list(active.simulator_turns),
            system_usage=active.system_usage,
            simulator_usage=active.simulator_usage,
            **(active.tools.archive(self._secrets) if active.tools is not None else {}),
        )
        try:
            rel_path = save_session_record(
                self._run_dir,
                self._manifest.plan[uid],
                session_index,
                record,
                prog.session_files,
                completed_learning=next_completed_learning,
                completed_terminal=next_completed_terminal,
            )
        except BaseException as exc:
            active.pending_turn = None
            active.pending_stop_reason = stop_reason
            active.persistence_error = f"{type(exc).__name__}: {exc}"
            raise

        prog.completed_learning = next_completed_learning
        prog.completed_terminal = next_completed_terminal
        prog.session_files.append(rel_path)
        if stop_reason in {"system_error", "simulator_error"}:
            self._has_session_errors = True

        transcript = tuple(active.messages)
        self._active_session = None
        return SessionEnd(
            user_id=uid,
            session_id=pub_session.session_id,
            phase=pub_session.phase,
            turns=active.completed_turns,
            max_turns=self._config.max_turns,
            stop_reason=stop_reason,
            public_transcript=transcript,
            tool_trace=tuple(active.tools.trace) if active.tools is not None else (),
        )

    async def step(self, turn: TurnInput, reply: AssistantReply) -> TurnInput | SessionEnd:
        """Submit the assistant's reply for the active TurnInput and advance the simulated user."""
        self._require_open()
        active = self._active_session
        if active is None:
            raise EvalTurnError("no active session turn to accept a reply")
        if not isinstance(turn, TurnInput):
            raise EvalTurnError("turn must be a TurnInput instance")
        if not isinstance(reply, AssistantReply):
            raise EvalTurnError("reply must be an AssistantReply instance")
        if active.pending_turn is None or not self._step_idle.is_set():
            if active.persistence_error is not None:
                raise EvalTurnError(
                    f"session {active.pub_session.session_id!r} failed to persist and cannot accept more replies"
                )
            raise EvalTurnError(
                f"turn submission for session {active.pub_session.session_id!r} is already in progress"
            )
        if turn is not active.pending_turn:
            raise EvalTurnError(
                "expected the original TurnInput from this EvalEnv for "
                f"({active.pending_turn.session_id}, turn={active.pending_turn.turn}), "
                f"received a different object ({turn.session_id}, turn={turn.turn})"
            )

        turn_index = turn.turn
        recorded_usage = reply.usage if reply.usage is not None else TokenUsage.unknown(calls=1)
        reply_record = AssistantReplyRecord(
            turn=turn_index,
            status=reply.status,
            content=self._redact(reply.content) if reply.content is not None else None,
            error=self._redact(reply.error) if reply.error is not None else None,
            usage=recorded_usage,
            metadata=_redact_business_value(reply.metadata, self._patterns),
        )
        if active.tools is not None:
            active.tools.finish_turn(turn_index)

        if reply.status == "failed" or reply_record.content is None:
            active.pending_turn = None
            active.system_usage = active.system_usage + recorded_usage
            active.assistant_replies.append(reply_record)
            return self._finish_active_session("system_error")

        assistant_msg = Message(
            message_id=f"{active.pub_session.session_id}:a{turn_index - 1}",
            role="assistant",
            content=reply_record.content,
        )
        active.pending_turn = None
        active.system_usage = active.system_usage + recorded_usage
        active.assistant_replies.append(reply_record)
        active.completed_turns = turn_index
        active.messages.append(assistant_msg)
        snapshot_messages = list(active.messages)
        history = [record.approval for record in active.simulator_turns if record.approval is not None]
        if active.simulator_turns and active.simulator_turns[-1].permanent_failed_ids:
            history.append({"permanent_failed_ids": active.simulator_turns[-1].permanent_failed_ids})
        interrupted_outcome: SimulatorStepOutcome | None = None

        def _capture_interrupted(interrupted: SimulatorStepOutcome) -> None:
            nonlocal interrupted_outcome
            interrupted_outcome = interrupted

        self._step_idle.clear()
        try:
            outcome = await self._simulator.react(
                pub_session=active.pub_session,
                card=active.card,
                rubric=active.rubric,
                messages=snapshot_messages,
                turn_index=turn_index,
                max_turns=self._config.max_turns,
                corrected_item_ids={
                    record.rubric_check["selected_item_id"]
                    for record in active.simulator_turns
                    if record.reply_generation and record.rubric_check and record.rubric_check.get("selected_item_id")
                },
                on_interrupted=_capture_interrupted,
                tool_trace=active.tools.redacted_trace(self._secrets) if active.tools is not None else (),
                business_records=(
                    active.tools.redacted_business_records(self._secrets) if active.tools is not None else None
                ),
                approval_history=history,
                secrets=self._patterns,
            )
        except BaseException:
            if interrupted_outcome is not None:
                active.simulator_turns.append(interrupted_outcome.turn_record)
                active.simulator_usage = active.simulator_usage + interrupted_outcome.usage
            self._finish_active_session("simulator_error")
            raise
        else:
            active.simulator_turns.append(outcome.turn_record)
            active.simulator_usage = active.simulator_usage + outcome.usage

            if outcome.followup_message is not None:
                active.messages.append(outcome.followup_message)

            if outcome.stop_reason is not None:
                return self._finish_active_session(outcome.stop_reason)

            next_turn = TurnInput(
                user_id=active.user_id,
                session_id=active.pub_session.session_id,
                phase=active.pub_session.phase,
                turn=turn_index + 1,
                max_turns=self._config.max_turns,
                messages=tuple(active.messages),
                tools=tuple(active.pub_session.tools),
            )
            active.pending_turn = next_turn
            return next_turn
        finally:
            self._step_idle.set()

    def _redact(self, text: str) -> str:
        return redact_secrets(text, self._patterns)

    def _normalize_close_error(self, error: str | None) -> str | None:
        if error is None:
            return None
        if not isinstance(error, str) or not error.strip():
            raise EvalConfigError("close(error=...) requires a non-empty error string")
        return self._redact(error.strip())

    def _seal_manifest(self, active: _ActiveSession | None, *, clean_error: str | None) -> RunManifest:
        incomplete_sessions = list(self._manifest.incomplete_sessions)
        if active is not None:
            if active.tools is not None and active.tools.turn_calls:
                active.tools.capture_diff()
            if active.persistence_error is not None:
                inc_status: Literal["interrupted", "failed", "persistence_failed"] = "persistence_failed"
                inc_reason = self._redact(
                    f"Failed to persist session ({active.pending_stop_reason}): {active.persistence_error}"
                )
            elif clean_error is not None:
                inc_status = "failed"
                inc_reason = clean_error
            else:
                inc_status = "interrupted"
                inc_reason = (
                    f"closed before assistant reply on turn {active.pending_turn.turn}"
                    if active.pending_turn is not None
                    else "closed before session completed"
                )
            incomplete_sessions.append(
                IncompleteSessionRecord(
                    user_id=active.user_id,
                    session_id=active.pub_session.session_id,
                    phase=active.pub_session.phase,
                    session_kind=active.rubric.session_kind,
                    completed_turns=active.completed_turns,
                    status=inc_status,
                    reason=inc_reason,
                    messages=list(active.messages),
                    assistant_replies=list(active.assistant_replies),
                    simulator_turns=list(active.simulator_turns),
                    system_usage=active.system_usage,
                    simulator_usage=active.simulator_usage,
                    **(active.tools.archive(self._secrets) if active.tools is not None else {}),
                )
            )
        updated_plan = {
            uid: entry.model_copy(
                update={
                    "completed_learning_sessions": self._progress[uid].completed_learning,
                    "completed_terminal_sessions": self._progress[uid].completed_terminal,
                }
            )
            for uid, entry in self._manifest.plan.items()
        }
        completed_learning = sum(p.completed_learning for p in self._progress.values())
        completed_terminal = sum(p.completed_terminal for p in self._progress.values())
        if clean_error is not None:
            run_status: RunStatus = "failed"
        elif (
            completed_learning < self._manifest.planned_learning_sessions
            or completed_terminal < self._manifest.planned_terminal_sessions
        ):
            run_status = "partial"
        elif self._has_session_errors:
            run_status = "completed_with_errors"
        else:
            run_status = "completed"
        return self._manifest.model_copy(
            update={
                "completed_learning_sessions": completed_learning,
                "completed_terminal_sessions": completed_terminal,
                "run_status": run_status,
                "plan": updated_plan,
                "incomplete_sessions": incomplete_sessions,
                "closed_at": utc_timestamp(),
                "error": clean_error,
            }
        )

    def _save_sealed_manifest(self) -> None:
        try:
            save_manifest(self._run_dir, self._manifest)
        except OSError:
            self._manifest_write_failed = True
            raise
        self._manifest_write_failed = False

    async def _score_sealed_run(self) -> EvalReport:
        return await score_run(
            self._run_dir,
            self._run_dir / "report",
            self._config.judge,
        )

    async def _persist_manifest_and_score(self) -> EvalReport:
        self._save_sealed_manifest()
        return await self._score_sealed_run()

    async def _close_once(self, clean_error: str | None) -> EvalReport:
        try:
            await self._step_idle.wait()
            active = self._active_session
            self._active_session = None
            self._manifest = self._seal_manifest(active, clean_error=clean_error)
            self._save_sealed_manifest()
        finally:
            try:
                await self._simulator.aclose()
            except BaseException:
                self._manifest_write_failed = False
                raise
        return await self._score_sealed_run()

    async def close(self, *, error: str | None = None) -> EvalReport:
        """Seal the run and report online checks, or use the explicitly configured Judge."""
        clean_error = self._normalize_close_error(error)
        if self._close_task is None:
            self._close_error = clean_error
            self._close_task = asyncio.create_task(self._close_once(clean_error))
        else:
            if clean_error is not None and clean_error != self._close_error:
                raise EvalStateError("EvalEnv instance is already closed with a different reason")
            if self._close_task.done() and self._manifest_write_failed:
                if not self._close_task.cancelled():
                    self._close_task.exception()
                self._manifest_write_failed = False
                self._close_task = asyncio.create_task(self._persist_manifest_and_score())
        return await asyncio.shield(self._close_task)
