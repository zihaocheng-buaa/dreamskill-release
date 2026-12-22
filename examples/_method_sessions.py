"""Session execution, state checks and usage accounting for method runners."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Literal, Sequence

from benchmark.data import Message as BenchmarkMessage
from benchmark.interactive_systems import InteractiveSystem, LearnRecord, RespondFailure, TokenUsage as BenchmarkTokenUsage, TurnReply
from benchmark.systems import Snapshot
from dreamskill import DataError, ToolExecutor, UseToolCall, UseToolOutput
from dreamskill.runtime import ModelCallError
from dreamskill.storage.runs import redact
from eval import (
    AssistantReply, EvalEnv, EvalError, EvalReport, Message as EvalMessage, RunConfig,
    SessionEnd, TokenUsage as EvalTokenUsage, ToolCall, TurnInput, UsageSummary,
)

MethodRunStatus = Literal["completed", "completed_with_errors", "aborted_uncertain_state"]


@dataclass(frozen=True)
class LearningStateCheck:
    """Result of verifying whether a method's post-learning state is known and safe to use."""

    usable: bool
    reason: str | None = None
    published: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LearningErrorRecovery:
    """Best-effort evidence recovered after `learn_session` raises an exception."""

    usage: EvalTokenUsage | None = None
    native_run_dir: str | None = None
    published: bool | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodRunResult:
    """Combined EvalEnv report and method-side lifecycle/usage records."""

    report: EvalReport
    method_dir: Path
    summary_path: Path
    method_status: MethodRunStatus
    aborted_user_id: str | None
    abort_reason: str | None
    usage: dict[str, UsageSummary]
    users: dict[str, dict[str, Any]]


def to_benchmark_messages(messages: Sequence[EvalMessage]) -> list[BenchmarkMessage]:
    """Convert public `eval.Message` records into `benchmark.data.Message` records."""
    return [
        BenchmarkMessage(message_id=m.message_id, role=m.role, content=m.content)
        for m in messages
    ]


def to_eval_token_usage(usage: BenchmarkTokenUsage | EvalTokenUsage | None) -> EvalTokenUsage:
    """Convert method-side token accounting into `eval.TokenUsage` without fabricating zeros."""
    if usage is None:
        return EvalTokenUsage.unknown(calls=1)
    if isinstance(usage, EvalTokenUsage):
        return usage
    return EvalTokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        calls=usage.calls,
        missing_usage_calls=usage.missing_usage_calls,
    )


def default_verify_learning(
    record: LearnRecord,
    previous_snapshot: Snapshot,
) -> LearningStateCheck:
    """Conservative default check: stop on failed learning unless a method proves state intact."""
    if record.after is None:
        return LearningStateCheck(usable=False, reason=record.error or "formal snapshot could not be read")
    if record.status in {"completed", "skipped", "completed_with_errors"}:
        return LearningStateCheck(
            usable=True,
            reason=record.error,
            published=record.after.version != previous_snapshot.version,
        )
    detail = (record.error or "").strip() or "learning failed without verified post-failure state"
    if record.after != previous_snapshot:
        reason = f"learning failed and personal state changed (before={previous_snapshot.version}, after={record.after.version}): {detail}"
    else:
        reason = f"learning failed and resulting personal state cannot be verified intact: {detail}"
    return LearningStateCheck(usable=False, reason=reason, published=None)


def _collect_secrets(run_config: RunConfig, secret_env_vars: Sequence[str]) -> tuple[str, ...]:
    env_names = {
        run_config.simulator.api_key_env,
        *secret_env_vars,
    }
    if run_config.judge is not None:
        env_names.add(run_config.judge.api_key_env)
    secrets: list[str] = []
    for name in sorted(env_names):
        val = os.environ.get(name, "")
        if val and val.strip():
            secrets.append(val)
    return tuple(secrets)


def _redact(text: str | None, secrets: tuple[str, ...]) -> str | None:
    return None if text is None else redact(text, secrets)


def _reply_from_turn_reply(turn_reply: TurnReply, *, secrets: tuple[str, ...]) -> AssistantReply:
    usage = to_eval_token_usage(turn_reply.usage)
    metadata: dict[str, Any] = {
        "snapshot_version": turn_reply.snapshot.version,
        "snapshot_format": turn_reply.snapshot.format,
        "native_run_dir": turn_reply.native_run_dir,
    }
    if turn_reply.status == "completed":
        return AssistantReply(
            content=turn_reply.response,
            status="completed",
            usage=usage,
            metadata=metadata,
        )
    assert turn_reply.error is not None
    return AssistantReply.failed(error=redact(turn_reply.error, secrets), usage=usage, metadata=metadata)


def _aborted_session_evidence(
    first_turn: TurnInput,
    *,
    snapshot_versions: list[str],
    native_run_dirs: list[str | None],
    turn_statuses: list[str],
    turn_errors: list[str | None],
    respond_usage: EvalTokenUsage,
    reason: str,
) -> dict[str, Any]:
    return {
        "session_id": first_turn.session_id,
        "phase": first_turn.phase,
        "initial_message_ids": [m.message_id for m in first_turn.messages],
        "turns": sum(1 for status in turn_statuses if status == "completed"),
        "stop_reason": None,
        "snapshot_versions": snapshot_versions,
        "native_run_dirs": native_run_dirs,
        "turn_statuses": turn_statuses,
        "turn_errors": turn_errors,
        "respond_usage": respond_usage.to_summary().model_dump(mode="json"),
        "state_integrity_error": reason,
    }


def _verify_intact_snapshot(
    system: InteractiveSystem,
    expected_snapshot: Snapshot | None,
    *,
    session_id: str,
    turn: int,
    phase: str,
    base_reason: str,
    secrets: tuple[str, ...],
) -> tuple[Snapshot | None, str | None]:
    """Verify personal state matches expected_snapshot after a respond() exception."""
    if expected_snapshot is None:
        return None, f"{base_reason}; expected snapshot unavailable for verification"
    snapshot_fn = getattr(system, "snapshot", None)
    if not callable(snapshot_fn):
        return None, f"{base_reason}; personal state could not be verified (system exposes no snapshot())"
    try:
        observed = snapshot_fn()
    except Exception as snap_exc:
        snap_err = redact(f"{type(snap_exc).__name__}: {snap_exc}", secrets)
        return None, f"{base_reason}; personal state verification failed ({snap_err})"
    if not isinstance(observed, Snapshot):
        return (
            None,
            f"{base_reason}; personal state verification returned unexpected type {type(observed).__name__}",
        )
    if observed != expected_snapshot:
        state_label = "frozen state" if phase == "terminal" else "personal state"
        return (
            None,
            f"{state_label} drifted during session {session_id!r} turn {turn}: "
            f"expected {expected_snapshot.version!r}, observed {observed.version!r} ({base_reason})",
        )
    return observed, None


def _bind_tool_executor(env: EvalEnv, turn: TurnInput) -> ToolExecutor:
    async def call_tool(call: UseToolCall) -> UseToolOutput:
        output = await env.call_tool(turn, ToolCall(
            call_id=call.call_id, name=call.name, arguments=call.arguments,
        ))
        return UseToolOutput(
            call_id=output.call_id, name=output.name, content=output.content, is_error=output.is_error,
        )

    return call_tool


async def _run_session_turns(
    env: EvalEnv,
    system: InteractiveSystem,
    first_turn: TurnInput,
    *,
    expected_snapshot: Snapshot | None,
    secrets: tuple[str, ...],
) -> tuple[SessionEnd | None, dict[str, Any], EvalTokenUsage, bool, str | None]:
    """Drive one active EvalEnv session turn by turn, returning evidence and any state-integrity error."""
    current: TurnInput | SessionEnd = first_turn
    respond_usage = EvalTokenUsage()
    snapshot_versions: list[str] = []
    native_run_dirs: list[str | None] = []
    turn_statuses: list[str] = []
    turn_errors: list[str | None] = []
    had_turn_failure = False

    def _abort(reason: str) -> tuple[None, dict[str, Any], EvalTokenUsage, bool, str]:
        evidence = _aborted_session_evidence(
            first_turn,
            snapshot_versions=snapshot_versions,
            native_run_dirs=native_run_dirs,
            turn_statuses=turn_statuses,
            turn_errors=turn_errors,
            respond_usage=respond_usage,
            reason=reason,
        )
        return None, evidence, respond_usage, True, reason

    while isinstance(current, TurnInput):
        try:
            messages = to_benchmark_messages(current.messages)
            if current.tools:
                turn_reply = await system.respond(
                    current.session_id, messages,
                    tools=[tool.to_openai_tool() for tool in current.tools],
                    call_tool=_bind_tool_executor(env, current),
                    max_tool_calls=env.max_tool_calls_per_turn,
                )
            else:
                turn_reply = await system.respond(current.session_id, messages)
        except EvalError as exc:
            raw_failure = getattr(system, "last_respond_failure", None)
            if (
                isinstance(raw_failure, RespondFailure)
                and raw_failure.session_id == current.session_id
                and raw_failure.usage.calls > 0
            ):
                failed_usage = to_eval_token_usage(raw_failure.usage)
                reason = redact(f"{type(exc).__name__}: {exc}", secrets) or type(exc).__name__
                try:
                    await env.step(
                        current,
                        AssistantReply.failed(
                            error=reason,
                            usage=failed_usage,
                            metadata={"native_run_dir": raw_failure.native_run_dir},
                        ),
                    )
                except BaseException as step_exc:
                    exc.add_note(redact(f"EvalEnv failed-reply reporting step() failed: {step_exc}", secrets))
            raise
        except Exception as exc:
            reason = redact(f"{type(exc).__name__}: {exc}", secrets) or type(exc).__name__
            raw_failure = getattr(system, "last_respond_failure", None)
            failure = (
                raw_failure
                if isinstance(raw_failure, RespondFailure) and raw_failure.session_id == current.session_id
                else None
            )
            failed_usage = (
                to_eval_token_usage(failure.usage)
                if failure is not None
                else EvalTokenUsage.unknown(calls=1)
            )
            failed_run_dir = failure.native_run_dir if failure is not None else None
            respond_usage = respond_usage + failed_usage
            native_run_dirs.append(failed_run_dir)
            turn_statuses.append("failed")
            turn_errors.append(reason)
            had_turn_failure = True

            is_local_io_or_data_error = isinstance(exc, OSError) or (
                isinstance(exc, DataError) and not isinstance(exc, ModelCallError)
            )
            if is_local_io_or_data_error or (failure is not None and failure.state_intact is False):
                return _abort(reason)

            verified_snapshot, verify_error = _verify_intact_snapshot(
                system,
                expected_snapshot,
                session_id=current.session_id,
                turn=current.turn,
                phase=current.phase,
                base_reason=reason,
                secrets=secrets,
            )
            if verify_error is not None or verified_snapshot is None:
                return _abort(verify_error or reason)

            snapshot_versions.append(verified_snapshot.version)
            reply = AssistantReply.failed(
                error=reason,
                usage=failed_usage,
                metadata={
                    "snapshot_version": verified_snapshot.version,
                    "snapshot_format": verified_snapshot.format,
                    "native_run_dir": failed_run_dir,
                },
            )
            current = await env.step(current, reply)
            continue

        turn_usage = to_eval_token_usage(turn_reply.usage)
        respond_usage = respond_usage + turn_usage
        snapshot_versions.append(turn_reply.snapshot.version)
        native_run_dirs.append(turn_reply.native_run_dir)
        turn_statuses.append(turn_reply.status)
        turn_errors.append(_redact(turn_reply.error, secrets))

        if expected_snapshot is not None and turn_reply.snapshot != expected_snapshot:
            state_label = "frozen state" if current.phase == "terminal" else "personal state"
            return _abort(
                f"{state_label} drifted during session {current.session_id!r} turn {current.turn}: "
                f"expected {expected_snapshot.version!r}, observed {turn_reply.snapshot.version!r}"
            )

        if turn_reply.status != "completed":
            had_turn_failure = True

        reply = _reply_from_turn_reply(turn_reply, secrets=secrets)
        current = await env.step(current, reply)

    evidence = {
        "session_id": current.session_id,
        "phase": current.phase,
        "initial_message_ids": [m.message_id for m in first_turn.messages],
        "transcript_message_ids": [m.message_id for m in current.public_transcript],
        "transcript_length": len(current.public_transcript),
        "turns": current.turns,
        "tool_call_count": len(current.tool_trace),
        "max_turns": current.max_turns,
        "stop_reason": current.stop_reason,
        "snapshot_versions": snapshot_versions,
        "native_run_dirs": native_run_dirs,
        "turn_statuses": turn_statuses,
        "turn_errors": turn_errors,
        "respond_usage": respond_usage.to_summary().model_dump(mode="json"),
    }
    return current, evidence, respond_usage, had_turn_failure, None


def _build_usage_summaries(
    *,
    learning_respond: EvalTokenUsage,
    learning_internal: EvalTokenUsage,
    terminal_respond: EvalTokenUsage,
) -> dict[str, UsageSummary]:
    respond_total = learning_respond + terminal_respond
    system_total = respond_total + learning_internal
    return {
        "system_learning_respond": learning_respond.to_summary(),
        "system_learning_internal": learning_internal.to_summary(),
        "system_terminal_respond": terminal_respond.to_summary(),
        "system_respond_total": respond_total.to_summary(),
        "system_total": system_total.to_summary(),
    }
