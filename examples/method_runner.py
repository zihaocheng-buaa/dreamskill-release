"""Reusable EvalEnv runner helpers for official method examples.

This module intentionally lives outside `src/eval/` and contains no method
registry. Each official baseline script (`examples/run_dreamskill.py`,
`examples/run_autoskill.py`, and `examples/run_skillopt.py`) constructs its own
`InteractiveSystem` instance via `system_factory` and delegates the shared
`EvalEnv` lifecycle (reset -> learning -> learn_session -> freeze -> isolated
terminals -> close) to `run_interactive_method`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from benchmark.interactive_systems import InteractiveSystem, LearnRecord
from benchmark.systems import Snapshot
from dreamskill import AppConfig, load_config
from dreamskill.storage.runs import redact, write_json
from eval import EvalConfigError, EvalEnv, ModelConfig, RunConfig, TokenUsage as EvalTokenUsage
from examples._method_sessions import (
    LearningErrorRecovery, LearningStateCheck, MethodRunResult, MethodRunStatus,
    _build_usage_summaries, _collect_secrets, default_verify_learning, to_benchmark_messages, to_eval_token_usage,
)
from examples._method_trajectory import run_user_trajectory

REASONING_EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high")


async def run_interactive_method(
    run_config: RunConfig,
    *,
    system_factory: Callable[[], InteractiveSystem],
    verify_learning: Callable[[LearnRecord, Snapshot], LearningStateCheck] | None = None,
    recover_learn_error: Callable[
        [InteractiveSystem, Path, str, BaseException], LearningErrorRecovery | None
    ] | None = None,
    secret_env_vars: Sequence[str] = (),
) -> MethodRunResult:
    """Run one `InteractiveSystem` through `EvalEnv`'s five public async methods.

    Each user receives a fresh `system_factory()` instance and isolated working
    directory under `<output_dir>/method/users/<user_id>/state`. Learning
    sessions submit their complete `SessionEnd.public_transcript` and any
    observed tool calls to `system.learn_session(...)`. Once `next_session(phase="learning")` returns
    `None`, `system.freeze()` is called once before opening any terminal
    session. If learning or freezing leaves the personal state uncertain, the
    runner stops immediately without using that state, records the reason and
    available usage, and closes `EvalEnv` (sealing the run as `partial`).
    """
    secrets = _collect_secrets(run_config, secret_env_vars)
    verifier = verify_learning or default_verify_learning

    first_system = system_factory()
    env = await EvalEnv.init(run_config)
    close_started = False
    try:
        method_dir = env.run_dir / "method"
        method_dir.mkdir(parents=True, exist_ok=True)

        total_learning_respond = EvalTokenUsage()
        total_learning_internal = EvalTokenUsage()
        total_terminal_respond = EvalTokenUsage()
        users_summary: dict[str, dict[str, Any]] = {}
        had_nonfatal_error = False
        aborted_user_id: str | None = None
        abort_reason: str | None = None

        for user_index, user_id in enumerate(env.user_ids):
            system = first_system if user_index == 0 else system_factory()
            summary, learning_respond, learning_internal, terminal_respond = await run_user_trajectory(
                env, system, user_id, method_dir, verifier, recover_learn_error, secrets, write_json,
            )
            users_summary[user_id] = summary
            total_learning_respond += learning_respond
            total_learning_internal += learning_internal
            total_terminal_respond += terminal_respond
            if summary["status"] == "completed_with_errors":
                had_nonfatal_error = True
            if summary["state_uncertain"]:
                aborted_user_id = user_id
                abort_reason = summary["state_uncertain_reason"]
                break

        close_started = True
        report = await env.close()

        if aborted_user_id is not None:
            method_status: MethodRunStatus = "aborted_uncertain_state"
        elif had_nonfatal_error:
            method_status = "completed_with_errors"
        else:
            method_status = "completed"

        method_usage = _build_usage_summaries(
            learning_respond=total_learning_respond,
            learning_internal=total_learning_internal,
            terminal_respond=total_terminal_respond,
        )
        summary_path = method_dir / "summary.json"
        summary_payload: dict[str, Any] = {
            "format_version": "eval-method-run-v2",
            "system_name": report.system_name,
            "level": report.level,
            "dataset_dir": report.dataset_dir,
            "user_ids": list(report.user_ids),
            "max_turns": report.max_turns,
            "run_status": report.run_status,
            "score_status": report.score_status,
            "method_status": method_status,
            "aborted_user_id": aborted_user_id,
            "abort_reason": abort_reason,
            "planned_learning_sessions": report.planned_learning_sessions,
            "completed_learning_sessions": report.completed_learning_sessions,
            "planned_terminal_sessions": report.planned_terminal_sessions,
            "completed_terminal_sessions": report.completed_terminal_sessions,
            "terminal": report.terminal.model_dump(mode="json"),
            "learning": report.learning.model_dump(mode="json"),
            "usage": {
                "method": {k: v.model_dump(mode="json") for k, v in method_usage.items()},
                "eval_report": report.usage.model_dump(mode="json"),
            },
            "users": users_summary,
            "run_dir": report.run_dir,
            "report_path": report.report_path,
            "method_dir": str(method_dir),
        }
        write_json(summary_path, summary_payload, secrets=secrets)

        return MethodRunResult(
            report=report,
            method_dir=method_dir,
            summary_path=summary_path,
            method_status=method_status,
            aborted_user_id=aborted_user_id,
            abort_reason=abort_reason,
            usage=method_usage,
            users=users_summary,
        )
    except BaseException as exc:
        if not close_started:
            close_started = True
            try:
                await env.close()
            except BaseException as close_exc:
                exc.add_note(
                    redact(
                        f"EvalEnv.close() during cleanup also raised {type(close_exc).__name__}: {close_exc}",
                        secrets,
                    )
                )
        raise


def add_common_eval_args(
    parser: argparse.ArgumentParser,
    *,
    default_system_config: Path | None = None,
) -> argparse.ArgumentParser:
    """Attach standard EvalEnv + method configuration CLI flags shared by baseline examples."""
    parser.add_argument("--dataset", type=Path, required=True, help="Path to a versioned evaluation dataset directory.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory outside --dataset for EvalEnv records, report, and method artifacts.",
    )
    parser.add_argument(
        "--system-config",
        type=Path,
        default=default_system_config or (REPO_ROOT / "config.yaml"),
        help="Path to DreamSkill-format YAML config for the method (default: config.yaml).",
    )
    parser.add_argument(
        "--user",
        dest="users",
        action="append",
        default=None,
        help="User ID to evaluate (repeatable or comma-separated; omit to evaluate all users in dataset).",
    )
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1, help="Evaluation level (default: 1).")
    parser.add_argument("--max-turns", type=int, default=None, help="Maximum assistant turns K per session.")
    parser.add_argument("--model", default=None, help="Override base assistant model name from --system-config.")
    parser.add_argument("--user-model", default=None, help="Simulated user model name (defaults to resolved --model).")
    parser.add_argument(
        "--judge-model", default=None,
        help="Opt into independent scoring with this model. By default the report uses online rubric checks.",
    )
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL for method, simulator, and judge.")
    parser.add_argument("--api-key-env", default=None, help="Override API key environment variable name.")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORT_CHOICES, default=None)
    parser.add_argument("--user-reasoning-effort", choices=REASONING_EFFORT_CHOICES, default=None)
    parser.add_argument("--judge-reasoning-effort", choices=REASONING_EFFORT_CHOICES, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=120.0, help="Simulator and judge request timeout in seconds.")
    parser.add_argument(
        "--system-timeout-seconds",
        type=float,
        default=None,
        help="Override timeout_seconds for method roles.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        choices=range(4),
        default=None,
        help="Override max retries (0..3) for simulator, judge, and method roles.",
    )
    parser.add_argument(
        "--max-repair-attempts",
        type=int,
        default=None,
        help="Override method-side max_repair_attempts from --system-config.",
    )
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable SSE streaming for method, simulator, and judge (default: follow --system-config).",
    )
    return parser


def build_configs_from_args(
    args: argparse.Namespace,
    *,
    system_name: str,
) -> tuple[RunConfig, AppConfig]:
    """Load `AppConfig`, apply explicit CLI overrides, and construct the matching `RunConfig`."""
    app_config = load_config(args.system_config)
    overrides = {
        "model": args.model,
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
        "reasoning_effort": args.reasoning_effort,
        "timeout_seconds": args.system_timeout_seconds,
        "max_retries": args.max_retries,
        "stream": args.stream,
        "max_repair_attempts": args.max_repair_attempts,
    }
    explicit = {key: value for key, value in overrides.items() if value is not None}
    if explicit:
        raw = app_config.model_dump(exclude_unset=True)
        roles = raw.setdefault("roles", {})
        for role in type(app_config.roles).model_fields:
            roles.setdefault(role, {}).update(explicit)
        app_config = AppConfig.model_validate(raw)

    defaults = app_config.defaults
    default_eval_model = args.model if args.model is not None else defaults.model
    user_model = args.user_model if args.user_model is not None else default_eval_model
    if user_model is None:
        raise EvalConfigError("provide --user-model when --model and defaults.model are absent")
    effective_base_url = args.base_url if args.base_url is not None else defaults.base_url
    effective_api_key_env = args.api_key_env if args.api_key_env is not None else defaults.api_key_env or "OPENAI_API_KEY"
    effective_retries = args.max_retries if args.max_retries is not None else 2
    effective_stream = args.stream if args.stream is not None else bool(defaults.stream)

    user_ids: list[str] | None = None
    if args.users:
        user_ids = [uid.strip() for raw in args.users for uid in raw.split(",") if uid.strip()]

    sim_config = ModelConfig(
        model=user_model,
        base_url=effective_base_url,
        api_key_env=effective_api_key_env,
        reasoning_effort=args.user_reasoning_effort,
        timeout_seconds=args.timeout_seconds,
        max_retries=effective_retries,
        stream=effective_stream,
    )
    judge_config = None
    if args.judge_model is not None:
        judge_config = ModelConfig(
            model=args.judge_model, base_url=effective_base_url, api_key_env=effective_api_key_env,
            reasoning_effort=args.judge_reasoning_effort, timeout_seconds=args.timeout_seconds,
            max_retries=effective_retries, concurrency=args.judge_concurrency, stream=effective_stream,
        )
    run_config = RunConfig(
        dataset_dir=args.dataset,
        level=args.level,
        user_ids=user_ids,
        **({"max_turns": args.max_turns} if args.max_turns is not None else {}),
        simulator=sim_config,
        judge=judge_config,
        output_dir=args.output,
        system_name=system_name,
    )
    return run_config, app_config


def format_cli_summary(result: MethodRunResult) -> dict[str, Any]:
    """Build concise stdout JSON summary for baseline example CLIs."""
    report = result.report
    return {
        "system_name": report.system_name,
        "level": report.level,
        "user_ids": list(report.user_ids),
        "run_status": report.run_status,
        "score_status": report.score_status,
        "method_status": result.method_status,
        "aborted_user_id": result.aborted_user_id,
        "abort_reason": result.abort_reason,
        "planned_learning_sessions": report.planned_learning_sessions,
        "completed_learning_sessions": report.completed_learning_sessions,
        "planned_terminal_sessions": report.planned_terminal_sessions,
        "completed_terminal_sessions": report.completed_terminal_sessions,
        "terminal": report.terminal.model_dump(mode="json"),
        "learning": report.learning.model_dump(mode="json"),
        "usage": {
            "method": {k: v.model_dump(mode="json") for k, v in result.usage.items()},
            "eval_report": report.usage.model_dump(mode="json"),
        },
        "report_path": report.report_path,
        "method_summary_path": str(result.summary_path),
    }


def exit_code_for_result(result: MethodRunResult) -> int:
    """Return 0 only when EvalEnv run, offline scoring, and method lifecycle all completed cleanly."""
    return (
        0
        if (
            result.report.run_status == "completed"
            and result.report.score_status == "completed"
            and result.method_status == "completed"
        )
        else 1
    )
