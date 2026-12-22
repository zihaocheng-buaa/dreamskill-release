"""Run one user's learning sessions, freeze their state and evaluate their terminal sessions."""

from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Callable

from benchmark._tool_chat import sanitize_tool_trace
from benchmark.interactive_systems import InteractiveSystem, LearnRecord
from benchmark.systems import Snapshot
from eval import EvalEnv, SessionEnd, TokenUsage as EvalTokenUsage
from examples._method_sessions import (
    LearningErrorRecovery, LearningStateCheck, MethodRunStatus, _build_usage_summaries, _redact,
    _run_session_turns, to_benchmark_messages, to_eval_token_usage,
)


async def run_user_trajectory(
    env: EvalEnv, system: InteractiveSystem, user_id: str, method_dir: Path,
    verifier: Callable[[LearnRecord, Snapshot], LearningStateCheck],
    recover_learn_error: Callable[[InteractiveSystem, Path, str, BaseException], LearningErrorRecovery | None] | None,
    secrets: tuple[str, ...], write_json: Callable,
):
    user_dir = method_dir / "users" / user_id
    state_dir = user_dir / "state"
    user_dir.mkdir(parents=True, exist_ok=True)

    events: list[dict[str, Any]] = []
    learning_sessions: list[dict[str, Any]] = []
    learning_records: list[dict[str, Any]] = []
    terminal_sessions: list[dict[str, Any]] = []
    user_learn_respond = EvalTokenUsage()
    user_learn_internal = EvalTokenUsage()
    user_term_respond = EvalTokenUsage()
    initial_snapshot: Snapshot | None = None
    current_snapshot: Snapshot | None = None
    frozen_snapshot: Snapshot | None = None
    user_state_uncertain = False
    user_uncertain_reason: str | None = None
    user_had_error = False

    def _record_abort(stage: str, session_id: str | None, reason: str) -> None:
        nonlocal user_state_uncertain, user_uncertain_reason
        user_state_uncertain = True
        user_uncertain_reason = reason
        events.append(
            {
                "event": "aborted_uncertain_state",
                "stage": stage,
                "session_id": session_id,
                "reason": reason,
            }
        )

    def _record_learning_outcome(
        *,
        session_end: SessionEnd,
        status: str,
        usable: bool,
        published: bool | None,
        before_version: str,
        after_version: str | None,
        native_run_dir: str | None,
        usage: EvalTokenUsage,
        error: str | None,
        details: dict[str, Any],
    ) -> None:
        common = {
            "session_id": session_end.session_id,
            "status": status,
            "usable": usable,
            "published": published,
            "before_snapshot_version": before_version,
            "after_snapshot_version": after_version,
            "native_run_dir": native_run_dir,
        }
        learning_records.append(
            {
                **common,
                "transcript_message_ids": [m.message_id for m in session_end.public_transcript],
                "transcript_length": len(session_end.public_transcript),
                "usage": usage.to_summary().model_dump(mode="json"),
                "error": error,
                "details": dict(details),
            }
        )
        events.append({"event": "learn_session", **common})

    await env.reset(user_id)
    try:
        initial_snapshot = await system.start_trajectory(user_id, state_dir)
    except Exception as exc:
        _record_abort(
            "start_trajectory",
            None,
            _redact(f"start_trajectory failed: {type(exc).__name__}: {exc}", secrets)
            or f"start_trajectory failed: {type(exc).__name__}",
        )
    else:
        current_snapshot = initial_snapshot
        write_json(
            user_dir / "initial_snapshot.json",
            initial_snapshot.model_dump(mode="json"),
            secrets=secrets,
        )
        events.append(
            {
                "event": "reset",
                "user_id": user_id,
                "initial_snapshot_version": initial_snapshot.version,
                "initial_snapshot_format": initial_snapshot.format,
            }
        )

    while not user_state_uncertain:
        turn = await env.next_session(phase="learning")
        if turn is None:
            events.append({"event": "learning_exhausted"})
            break

        events.append(
            {
                "event": "learning_session_start",
                "session_id": turn.session_id,
                "initial_message_ids": [m.message_id for m in turn.messages],
            }
        )
        session_end, session_evidence, resp_usage, had_turn_fail, integrity_error = await _run_session_turns(
            env,
            system,
            turn,
            expected_snapshot=current_snapshot,
            secrets=secrets,
        )
        user_learn_respond = user_learn_respond + resp_usage
        learning_sessions.append(session_evidence)
        if had_turn_fail:
            user_had_error = True

        if integrity_error is not None or session_end is None:
            _record_abort(
                "learning_respond",
                turn.session_id,
                integrity_error or "learning session ended with state integrity error",
            )
            break

        events.append(
            {
                "event": "learning_session_end",
                "session_id": session_end.session_id,
                "turns": session_end.turns,
                "stop_reason": session_end.stop_reason,
                "transcript_length": len(session_end.public_transcript),
            }
        )
        if session_end.stop_reason == "system_error":
            user_had_error = True

        assert current_snapshot is not None
        transcript_msgs = to_benchmark_messages(session_end.public_transcript)
        try:
            learn_options = {}
            if session_end.tool_trace and any(
                parameter.kind == Parameter.VAR_KEYWORD
                or (parameter.name == "tool_trace" and parameter.kind in (
                    Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD,
                ))
                for parameter in signature(system.learn_session).parameters.values()
            ):
                learn_options["tool_trace"] = sanitize_tool_trace(
                    [record.model_dump(mode="json") for record in session_end.tool_trace],
                    secrets,
                )
            learn_record = await system.learn_session(session_end.session_id, transcript_msgs, **learn_options)
        except Exception as exc:
            recovery = (
                recover_learn_error(system, state_dir, session_end.session_id, exc)
                if recover_learn_error is not None
                else None
            )
            recovered_usage = (
                recovery.usage
                if (recovery is not None and recovery.usage is not None)
                else EvalTokenUsage.unknown(calls=1)
            )
            user_learn_internal = user_learn_internal + recovered_usage
            raw_reason = (
                recovery.reason
                if (recovery is not None and recovery.reason)
                else f"learn_session raised {type(exc).__name__}: {exc}"
            )
            reason = _redact(raw_reason, secrets) or "learn_session raised an exception"
            _record_learning_outcome(
                session_end=session_end,
                status="failed",
                usable=False,
                published=recovery.published if recovery is not None else None,
                before_version=current_snapshot.version,
                after_version=None,
                native_run_dir=recovery.native_run_dir if recovery is not None else None,
                usage=recovered_usage,
                error=reason,
                details=recovery.details if recovery is not None else {},
            )
            _record_abort("learn_session", session_end.session_id, reason)
            break

        learn_usage = to_eval_token_usage(learn_record.usage)
        user_learn_internal = user_learn_internal + learn_usage
        check = verifier(learn_record, current_snapshot)
        redacted_error = _redact(check.reason or learn_record.error, secrets)

        _record_learning_outcome(
            session_end=session_end,
            status=learn_record.status,
            usable=check.usable,
            published=check.published,
            before_version=learn_record.before.version,
            after_version=learn_record.after.version if learn_record.after is not None else None,
            native_run_dir=learn_record.native_run_dir,
            usage=learn_usage,
            error=redacted_error,
            details=check.details,
        )

        if not check.usable:
            _record_abort(
                "learn_session",
                session_end.session_id,
                redacted_error or "learning outcome uncertain",
            )
            break

        if learn_record.status in {"failed", "completed_with_errors"}:
            user_had_error = True
        assert learn_record.after is not None
        current_snapshot = learn_record.after

    if not user_state_uncertain:
        assert current_snapshot is not None
        try:
            candidate_frozen = await system.freeze()
        except Exception as exc:
            _record_abort(
                "freeze",
                None,
                _redact(f"freeze failed: {type(exc).__name__}: {exc}", secrets)
                or f"freeze failed: {type(exc).__name__}",
            )
        else:
            if candidate_frozen != current_snapshot:
                _record_abort(
                    "freeze",
                    None,
                    f"frozen snapshot ({candidate_frozen.version!r}) differs from last verified "
                    f"post-learning snapshot ({current_snapshot.version!r})",
                )
            else:
                frozen_snapshot = candidate_frozen
                write_json(
                    user_dir / "frozen_snapshot.json",
                    frozen_snapshot.model_dump(mode="json"),
                    secrets=secrets,
                )
                events.append(
                    {
                        "event": "freeze",
                        "frozen_snapshot_version": frozen_snapshot.version,
                        "frozen_snapshot_format": frozen_snapshot.format,
                    }
                )

    while not user_state_uncertain:
        turn = await env.next_session(phase="terminal")
        if turn is None:
            break

        events.append(
            {
                "event": "terminal_session_start",
                "session_id": turn.session_id,
                "initial_message_ids": [m.message_id for m in turn.messages],
                "initial_message_count": len(turn.messages),
            }
        )
        session_end, session_evidence, resp_usage, had_turn_fail, integrity_error = await _run_session_turns(
            env,
            system,
            turn,
            expected_snapshot=frozen_snapshot,
            secrets=secrets,
        )
        user_term_respond = user_term_respond + resp_usage
        terminal_sessions.append(session_evidence)
        if had_turn_fail:
            user_had_error = True

        if integrity_error is not None or session_end is None:
            _record_abort(
                "terminal_respond",
                turn.session_id,
                integrity_error or "terminal session detected state drift",
            )
            break

        events.append(
            {
                "event": "terminal_session_end",
                "session_id": session_end.session_id,
                "turns": session_end.turns,
                "stop_reason": session_end.stop_reason,
                "snapshot_versions": session_evidence["snapshot_versions"],
                "native_run_dirs": session_evidence["native_run_dirs"],
            }
        )
        if session_end.stop_reason == "system_error":
            user_had_error = True

    user_usage = _build_usage_summaries(
        learning_respond=user_learn_respond,
        learning_internal=user_learn_internal,
        terminal_respond=user_term_respond,
    )
    user_status: MethodRunStatus = (
        "aborted_uncertain_state"
        if user_state_uncertain
        else ("completed_with_errors" if user_had_error else "completed")
    )
    trajectory_path = user_dir / "trajectory.json"
    user_record: dict[str, Any] = {
        "user_id": user_id,
        "status": user_status,
        "state_dir": str(state_dir),
        "initial_snapshot_version": initial_snapshot.version if initial_snapshot is not None else None,
        "frozen": frozen_snapshot is not None,
        "frozen_snapshot_version": frozen_snapshot.version if frozen_snapshot is not None else None,
        "state_uncertain": user_state_uncertain,
        "state_uncertain_reason": user_uncertain_reason,
        "events": events,
        "learning_sessions": learning_sessions,
        "learning_records": learning_records,
        "terminal_sessions": terminal_sessions,
        "usage": {k: v.model_dump(mode="json") for k, v in user_usage.items()},
    }
    write_json(trajectory_path, user_record, secrets=secrets)

    summary = {
        "status": user_status,
        "initial_snapshot_version": user_record["initial_snapshot_version"],
        "frozen": user_record["frozen"],
        "frozen_snapshot_version": user_record["frozen_snapshot_version"],
        "state_uncertain": user_state_uncertain,
        "state_uncertain_reason": user_uncertain_reason,
        "trajectory_path": str(trajectory_path),
        "usage": user_record["usage"],
    }

    return summary, user_learn_respond, user_learn_internal, user_term_respond
