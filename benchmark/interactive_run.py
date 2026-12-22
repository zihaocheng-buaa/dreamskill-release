"""Session and trajectory execution for the legacy interactive evaluator."""

import sys
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator
from tqdm.auto import tqdm

from eval.simulator import (
    ReplyGenerationOutput, RubricCheckDecision, _reply_generation_payload,
    _rubric_check_payload, validate_rubric_check as _validate_rubric_check,
)
from eval.prompts import L2_REPLY_GENERATION_PROMPT, L2_RUBRIC_CHECK_PROMPT
from eval.types import StopReason

from dreamskill import UseRunError

from .client import TokenUsage, _call_with_retries_and_usage
from .data import Contract, Message, require, write_json
from .interactive_data import BenchmarkLevel, NonEmptyText, SessionRubric, PrivateUserCard, PublicSession, PublicTrajectory, SessionKind
from .interactive_prompts import RUBRIC_CHECK_PROMPT, REPLY_GENERATION_PROMPT
from .interactive_systems import InteractiveSystem, LearnRecord, RespondFailure, TurnReply
from .systems import Snapshot, archive_io_failure, run_error_message


def _log_progress(message: str) -> None:
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr)


class UserAgentTurnRecord(Contract):
    turn: Annotated[int, Field(ge=1)]
    status: Literal["succeeded", "failed"]
    rubric_check: RubricCheckDecision | None
    reply_generation: ReplyGenerationOutput | None
    reply_skipped: bool = False
    usage: TokenUsage
    attempts: Annotated[int, Field(ge=0)]
    attempt_errors: list[str] = Field(default_factory=list)
    error: str | None = None


class SessionRunRecord(Contract):
    session_id: NonEmptyText
    user_id: NonEmptyText
    phase: Literal["learning", "terminal"]
    session_kind: SessionKind
    max_turns: Annotated[int, Field(ge=1)]
    turns: Annotated[int, Field(ge=0)]
    stop_reason: StopReason
    messages: list[Message]
    turn_replies: list[TurnReply]
    user_agent_turns: list[UserAgentTurnRecord]
    learn_record: LearnRecord | None
    snapshot_before: Snapshot
    snapshot_after: Snapshot | None
    respond_usage: TokenUsage
    learn_usage: TokenUsage
    simulator_usage: TokenUsage
    state_error: str | None = Field(default=None, exclude_if=lambda value: value is None)


class RunTokenSummary(Contract):
    system_learning_respond: TokenUsage = Field(default_factory=TokenUsage)
    system_learning_learn: TokenUsage = Field(default_factory=TokenUsage)
    system_terminal_respond: TokenUsage = Field(default_factory=TokenUsage)
    system: TokenUsage = Field(default_factory=TokenUsage)
    simulator_learning: TokenUsage = Field(default_factory=TokenUsage)
    simulator_terminal: TokenUsage = Field(default_factory=TokenUsage)
    simulator: TokenUsage = Field(default_factory=TokenUsage)


class TrajectoryRunReport(Contract):
    user_id: NonEmptyText
    directory: NonEmptyText
    status: Literal["completed", "completed_with_errors"]
    learning_sessions: Annotated[int, Field(ge=0)]
    terminal_sessions: Annotated[int, Field(ge=1)]
    system_errors: Annotated[int, Field(ge=0)]
    simulator_errors: Annotated[int, Field(ge=0)]
    initial_snapshot_version: NonEmptyText
    frozen_snapshot_version: NonEmptyText | None
    tokens: RunTokenSummary
    elapsed_seconds: float
    sessions: list[SessionRunRecord]
    stop_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def stopped_before_freeze(self):
        if self.frozen_snapshot_version is None:
            last = self.sessions[-1] if self.sessions else None
            publication = last.learn_record.publication if last and last.learn_record else None
            require(self.status == "completed_with_errors" and last is not None
                    and (last.state_error is not None or (publication is not None and publication.state_error is not None))
                    and all(s.phase == "learning" for s in self.sessions),
                    "a trajectory without a frozen snapshot must end with a state error")
        return self


class LoadedInteractiveRun(Contract):
    level: BenchmarkLevel
    run_dir: NonEmptyText
    dataset_dir: NonEmptyText
    system: NonEmptyText
    max_turns: Annotated[int, Field(ge=1)]
    status: Literal["completed", "completed_with_errors"]
    tokens: RunTokenSummary
    trajectories: list[TrajectoryRunReport]


async def _run_session(
    pub_session: PublicSession,
    card: PrivateUserCard,
    rubric: SessionRubric,
    *,
    user_id: str,
    system: InteractiveSystem,
    user_client,
    snapshot_before: Snapshot,
    max_turns: int,
    level: BenchmarkLevel = 1,
    session_path: Path | None = None,
    session_label: str = "",
) -> SessionRunRecord:
    session_id = pub_session.session_id
    phase = pub_session.phase
    prefix = session_label or f"p={user_id} {session_id}"
    started = time.monotonic()
    _log_progress(f"[{prefix} {phase}/{rubric.session_kind}] start")

    messages: list[Message] = [
        Message(message_id=f"{session_id}:u0", role="user", content=pub_session.initial_prompt)
    ]
    turn_replies: list[TurnReply] = []
    user_agent_turns: list[UserAgentTurnRecord] = []
    respond_usage = TokenUsage()
    simulator_usage = TokenUsage()
    prior_passed_ids: list[str] = []
    turns = 0
    stop_reason: StopReason = "max_turns_reached"
    snapshot_after = snapshot_before
    archive_failed = False
    state_error = None

    for next_turn in range(1, max_turns + 1):
        t_resp = time.monotonic()
        try:
            raw_reply = await system.respond(session_id, list(messages))
        except UseRunError as exc:
            failure = getattr(system, "last_respond_failure", None)
            if (not archive_io_failure(exc) or not isinstance(failure, RespondFailure)
                    or failure.session_id != session_id or failure.snapshot_before is None):
                raise
            archive_failed = True
            snapshot_after = failure.snapshot_after
            state_error = failure.state_error
            if failure.snapshot_before != snapshot_before:
                state_error = state_error or "use began on a different snapshot than expected by the runner"
            reply = TurnReply(
                session_id=session_id, response=None, status="failed", snapshot=failure.snapshot_before,
                usage=failure.usage, native_run_dir=failure.native_run_dir,
                native_snapshot_id=exc.snapshot_id, error=run_error_message(exc),
            )
        else:
            reply = raw_reply if isinstance(raw_reply, TurnReply) else TurnReply.model_validate(raw_reply)
        turn_replies.append(reply)
        respond_usage = respond_usage + reply.usage
        _log_progress(
            f"[{prefix} t{next_turn}/{max_turns}] respond {reply.status} "
            f"({time.monotonic() - t_resp:.1f}s, tok={reply.usage.total_tokens})"
        )
        if reply.status != "completed" or reply.response is None:
            stop_reason = "system_error"
            break

        turns = next_turn
        messages.append(Message(message_id=f"{session_id}:a{turns - 1}", role="assistant", content=reply.response))

        check_payload = _rubric_check_payload(
            pub_session, card, rubric, messages, turn_index=turns, max_turns=max_turns,
            level=level, prior_passed_item_ids=prior_passed_ids,
        )
        rubric_check, check_err, check_meta, check_usage = await _call_with_retries_and_usage(
            user_client,
            L2_RUBRIC_CHECK_PROMPT if level == 2 else RUBRIC_CHECK_PROMPT,
            check_payload,
            RubricCheckDecision,
            lambda out: _validate_rubric_check(out, rubric, card, phase=pub_session.phase, level=level),
            inject_validation_error=True,
        )
        simulator_usage = simulator_usage + check_usage
        if check_err is not None or rubric_check is None:
            user_agent_turns.append(
                UserAgentTurnRecord(
                    turn=turns,
                    status="failed",
                    rubric_check=None,
                    reply_generation=None,
                    usage=check_usage,
                    attempts=check_meta["attempts"],
                    attempt_errors=check_meta["attempt_errors"],
                    error=check_err or "rubric_check returned no decision",
                )
            )
            stop_reason = "simulator_error"
            break

        prior_passed_ids = [item.item_id for item in rubric_check.item_checks if item.status == "pass"]
        if (rubric_check.can_stop and phase == "terminal") or (not rubric_check.can_stop and turns >= max_turns):
            user_agent_turns.append(
                UserAgentTurnRecord(
                    turn=turns,
                    status="succeeded",
                    rubric_check=rubric_check,
                    reply_generation=None,
                    reply_skipped=True,
                    usage=check_usage,
                    attempts=check_meta["attempts"],
                    attempt_errors=check_meta["attempt_errors"],
                )
            )
            stop_reason = "user_stopped" if rubric_check.can_stop else "max_turns_reached"
            break

        reply_payload = _reply_generation_payload(card, rubric_check, messages, turn_index=turns, max_turns=max_turns, level=level)
        reply_generation, reply_err, reply_meta, reply_usage = await _call_with_retries_and_usage(
            user_client, L2_REPLY_GENERATION_PROMPT if level == 2 else REPLY_GENERATION_PROMPT, reply_payload, ReplyGenerationOutput
        )
        simulator_usage = simulator_usage + reply_usage
        if reply_err is not None or reply_generation is None:
            user_agent_turns.append(
                UserAgentTurnRecord(
                    turn=turns,
                    status="failed",
                    rubric_check=rubric_check,
                    reply_generation=None,
                    usage=check_usage + reply_usage,
                    attempts=check_meta["attempts"] + reply_meta["attempts"],
                    attempt_errors=[*check_meta["attempt_errors"], *reply_meta["attempt_errors"]],
                    error=reply_err or "reply_generation returned no reply",
                )
            )
            stop_reason = "simulator_error"
            break

        messages.append(Message(message_id=f"{session_id}:u{turns}", role="user", content=reply_generation.reply))
        user_agent_turns.append(
            UserAgentTurnRecord(
                turn=turns,
                status="succeeded",
                rubric_check=rubric_check,
                reply_generation=reply_generation,
                usage=check_usage + reply_usage,
                attempts=check_meta["attempts"] + reply_meta["attempts"],
                attempt_errors=[*check_meta["attempt_errors"], *reply_meta["attempt_errors"]],
            )
        )
        if rubric_check.can_stop:
            stop_reason = "user_stopped"
            break

    record = SessionRunRecord(
        session_id=session_id,
        user_id=user_id,
        phase=phase,
        session_kind=rubric.session_kind,
        max_turns=max_turns,
        turns=turns,
        stop_reason=stop_reason,
        messages=messages,
        turn_replies=turn_replies,
        user_agent_turns=user_agent_turns,
        learn_record=None,
        snapshot_before=snapshot_before,
        snapshot_after=snapshot_after,
        respond_usage=respond_usage,
        learn_usage=TokenUsage(),
        simulator_usage=simulator_usage,
        state_error=state_error,
    )
    if session_path is not None:
        write_json(session_path, record.model_dump(mode="json"))

    if phase != "learning" or archive_failed:
        _log_progress(f"[{prefix}] done ({time.monotonic() - started:.1f}s, turns={turns}, term={stop_reason})")
        return record

    raw_learn = await system.learn_session(session_id, list(messages))
    learn_record = raw_learn if isinstance(raw_learn, LearnRecord) else LearnRecord.model_validate(raw_learn)
    record = record.model_copy(
        update={
            "learn_record": learn_record,
            "snapshot_after": learn_record.after,
            "learn_usage": learn_record.usage,
        }
    )
    if session_path is not None:
        write_json(session_path, record.model_dump(mode="json"))
    changed = learn_record.after != snapshot_before if learn_record.after is not None else None
    _log_progress(f"[{prefix}] learn {learn_record.status} (changed={changed}, tok={learn_record.usage.total_tokens})")
    return record


def _sum_run_tokens(sessions: list[SessionRunRecord]) -> RunTokenSummary:
    s_l_resp, s_l_learn, s_t_resp = TokenUsage(), TokenUsage(), TokenUsage()
    sim_l, sim_t = TokenUsage(), TokenUsage()
    for s in sessions:
        if s.phase == "learning":
            s_l_resp = s_l_resp + s.respond_usage
            s_l_learn = s_l_learn + s.learn_usage
            sim_l = sim_l + s.simulator_usage
        else:
            s_t_resp = s_t_resp + s.respond_usage
            sim_t = sim_t + s.simulator_usage
    return RunTokenSummary(
        system_learning_respond=s_l_resp,
        system_learning_learn=s_l_learn,
        system_terminal_respond=s_t_resp,
        system=s_l_resp + s_l_learn + s_t_resp,
        simulator_learning=sim_l,
        simulator_terminal=sim_t,
        simulator=sim_l + sim_t,
    )


def _combine_run_tokens(items: list[RunTokenSummary]) -> RunTokenSummary:
    total = RunTokenSummary()
    for it in items:
        total = RunTokenSummary(
            system_learning_respond=total.system_learning_respond + it.system_learning_respond,
            system_learning_learn=total.system_learning_learn + it.system_learning_learn,
            system_terminal_respond=total.system_terminal_respond + it.system_terminal_respond,
            system=total.system + it.system,
            simulator_learning=total.simulator_learning + it.simulator_learning,
            simulator_terminal=total.simulator_terminal + it.simulator_terminal,
            simulator=total.simulator + it.simulator,
        )
    return total


async def _run_trajectory(
    public: PublicTrajectory,
    user_cards: dict[str, PrivateUserCard],
    rubrics: dict[str, SessionRubric],
    *,
    traj_dir: Path,
    relative_dir: str,
    system: InteractiveSystem,
    user_client,
    max_turns: int,
    level: BenchmarkLevel = 1,
) -> TrajectoryRunReport:
    traj_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    session_files: list[str] = []
    sessions: list[SessionRunRecord] = []

    raw_initial = await system.start_trajectory(public.user_id, traj_dir / "system")
    current_snapshot = raw_initial if isinstance(raw_initial, Snapshot) else Snapshot.model_validate(raw_initial)
    write_json(traj_dir / "initial_snapshot.json", current_snapshot.model_dump(mode="json"))

    total_sessions = len(public.learning_sessions) + len(public.terminal_sessions)
    idx = 0
    state_error = None
    for pub_session in public.learning_sessions:
        rel = f"sessions/{idx:04d}.json"
        rec = await _run_session(
            pub_session,
            user_cards[pub_session.session_id],
            rubrics[pub_session.session_id],
            user_id=public.user_id,
            system=system,
            user_client=user_client,
            snapshot_before=current_snapshot,
            max_turns=max_turns,
            level=level,
            session_path=traj_dir / rel,
            session_label=f"p={public.user_id} {idx + 1}/{total_sessions} {pub_session.session_id}",
        )
        session_files.append(rel)
        sessions.append(rec)
        idx += 1
        state_error = rec.state_error
        if rec.learn_record is not None and rec.learn_record.publication is not None:
            state_error = rec.learn_record.publication.state_error
        if state_error:
            _log_progress(f"p={public.user_id} stopped: {state_error}")
            break
        assert rec.snapshot_after is not None
        current_snapshot = rec.snapshot_after

    frozen_snapshot = None
    if state_error is None:
        raw_frozen = await system.freeze()
        frozen_snapshot = raw_frozen if isinstance(raw_frozen, Snapshot) else Snapshot.model_validate(raw_frozen)
        write_json(traj_dir / "frozen_snapshot.json", frozen_snapshot.model_dump(mode="json"))

        for pub_session in public.terminal_sessions:
            rel = f"sessions/{idx:04d}.json"
            rec = await _run_session(
                pub_session,
                user_cards[pub_session.session_id],
                rubrics[pub_session.session_id],
                user_id=public.user_id,
                system=system,
                user_client=user_client,
                snapshot_before=frozen_snapshot,
                max_turns=max_turns,
                level=level,
                session_path=traj_dir / rel,
                session_label=f"p={public.user_id} {idx + 1}/{total_sessions} {pub_session.session_id}",
            )
            session_files.append(rel)
            sessions.append(rec)
            idx += 1
            if rec.state_error:
                state_error = rec.state_error
                _log_progress(f"p={public.user_id} stopped: {state_error}")
                break

    system_errors = sum(
        (s.stop_reason == "system_error")
        or (s.learn_record is not None and (
            s.learn_record.status in {"failed", "completed_with_errors"}
            or (s.learn_record.publication is not None and s.learn_record.publication.state_error is not None)
        ))
        for s in sessions
    )
    simulator_errors = sum(s.stop_reason == "simulator_error" for s in sessions)
    tokens = _sum_run_tokens(sessions)
    status: Literal["completed", "completed_with_errors"] = (
        "completed_with_errors" if (system_errors or simulator_errors) else "completed"
    )
    elapsed = round(time.monotonic() - started, 2)

    report = TrajectoryRunReport(
        user_id=public.user_id,
        directory=relative_dir,
        status=status,
        learning_sessions=len(public.learning_sessions),
        terminal_sessions=len(public.terminal_sessions),
        system_errors=system_errors,
        simulator_errors=simulator_errors,
        initial_snapshot_version=sessions[0].snapshot_before.version if sessions else current_snapshot.version,
        frozen_snapshot_version=frozen_snapshot.version if frozen_snapshot is not None else None,
        tokens=tokens,
        elapsed_seconds=elapsed,
        sessions=sessions,
        stop_reason=state_error,
    )
    write_json(
        traj_dir / "run.json",
        {
            **report.model_dump(mode="json", exclude={"sessions"}),
            "max_turns": max_turns,
            "session_files": session_files,
        },
    )
    return report
