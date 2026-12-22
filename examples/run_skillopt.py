"""Package-external SkillOpt baseline runner using only the public `eval` API.

Example:
    SKILLOPT_REPO=/path/to/SkillOpt \\
    python examples/run_skillopt.py \\
      --dataset /path/to/dataset \\
      --output workspace/eval-runs/skillopt-590 \\
      --system-config config.yaml \\
      --user 590
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.method_runner import (  # noqa: E402
    LearningErrorRecovery,
    LearningStateCheck,
    MethodRunResult,
    add_common_eval_args,
    build_configs_from_args,
    default_verify_learning,
    exit_code_for_result,
    format_cli_summary,
    run_interactive_method,
    to_eval_token_usage,
)

from benchmark.interactive_external import SkillOptLearnFailure, SkillOptSystem  # noqa: E402
from benchmark.interactive_systems import InteractiveSystem, LearnRecord  # noqa: E402
from benchmark.systems import Snapshot  # noqa: E402
from dreamskill.config import AppConfig, DataError  # noqa: E402
from eval import EvalConfigError, RunConfig, TokenUsage as EvalTokenUsage  # noqa: E402


def _validate_skillopt_params(*, edit_budget: int, recall_k: int) -> None:
    if isinstance(edit_budget, bool) or not isinstance(edit_budget, int) or edit_budget < 1:
        raise ValueError("edit_budget must be an integer >= 1")
    if isinstance(recall_k, bool) or not isinstance(recall_k, int) or recall_k < 0:
        raise ValueError("recall_k must be an integer >= 0")


def _recover_skillopt_learn_error(
    system: InteractiveSystem,
    _state_dir: Path,
    session_id: str,
    exc: BaseException,
) -> LearningErrorRecovery:
    """Recover in-memory SkillOpt run_dir and usage captured when learn_session raised."""
    failure = getattr(system, "last_learn_failure", None)
    if isinstance(failure, SkillOptLearnFailure) and failure.session_id == session_id:
        return LearningErrorRecovery(
            usage=to_eval_token_usage(failure.usage),
            native_run_dir=failure.native_run_dir,
            published=None,
            reason=f"SkillOpt learning failed with uncertain state ({failure.error})",
        )
    return LearningErrorRecovery(
        usage=EvalTokenUsage.unknown(calls=1),
        native_run_dir=None,
        published=None,
        reason=f"SkillOpt learning failed with uncertain state ({type(exc).__name__}: {exc})",
    )


def verify_skillopt_learning(
    record: LearnRecord,
    previous_snapshot: Snapshot,
) -> LearningStateCheck:
    if record.status in {"completed", "skipped"}:
        return default_verify_learning(record, previous_snapshot)

    reason = record.error or f"SkillOpt learning {record.status}"
    if record.before != previous_snapshot or record.after != previous_snapshot:
        return LearningStateCheck(
            usable=False,
            reason=f"{reason}\nSkillOpt personal state changed during learning.",
        )
    if record.status == "completed_with_errors":
        return LearningStateCheck(usable=True, published=False, reason=reason)

    if record.native_run_dir is None:
        return LearningStateCheck(usable=False, reason=f"{reason}\nMissing native learning record.")
    path = Path(record.native_run_dir) / "learn.json"
    try:
        native = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return LearningStateCheck(
            usable=False,
            reason=f"{reason}\nCannot read {path} ({type(exc).__name__}: {exc})",
        )
    if not isinstance(native, dict):
        return LearningStateCheck(usable=False, reason=f"{reason}\nExpected an object in {path}.")

    details = {
        "learn_status": native.get("status"),
        "accepted": native.get("accepted"),
        "gate_action": native.get("gate_action"),
        "snapshot_before": native.get("snapshot_before"),
        "snapshot_after": native.get("snapshot_after"),
    }
    if (
        details["gate_action"] == "miner_parse_failed"
        and details["accepted"] is False
        and details["learn_status"] == "failed"
        and details["snapshot_before"] == details["snapshot_after"] == previous_snapshot.version
    ):
        return LearningStateCheck(usable=True, published=False, reason=reason, details=details)
    return LearningStateCheck(usable=False, reason=reason, details=details)


async def run_skillopt(
    run_config: RunConfig,
    app_config: AppConfig,
    *,
    repo_path: Path | None = None,
    edit_budget: int = 4,
    recall_k: int = 2,
) -> MethodRunResult:
    """Run SkillOpt-Sleep end-to-end through `EvalEnv`'s five public async methods."""
    _validate_skillopt_params(edit_budget=edit_budget, recall_k=recall_k)
    secret_vars = (app_config.resolve_role("responder").api_key_env,)
    return await run_interactive_method(
        run_config,
        system_factory=lambda: SkillOptSystem(
            app_config,
            repo_path=repo_path,
            edit_budget=edit_budget,
            recall_k=recall_k,
        ),
        verify_learning=verify_skillopt_learning,
        recover_learn_error=_recover_skillopt_learn_error,
        secret_env_vars=secret_vars,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SkillOpt-Sleep baseline via the public `eval` package."
    )
    add_common_eval_args(parser)
    parser.add_argument(
        "--skillopt-repo",
        type=Path,
        default=None,
        help="Path to external SkillOpt repository (default: SKILLOPT_REPO env var or sibling SkillOpt checkout).",
    )
    parser.add_argument(
        "--edit-budget",
        type=int,
        default=4,
        help="Maximum bounded edits proposed per SkillOpt consolidation target (default: 4).",
    )
    parser.add_argument(
        "--recall-k",
        type=int,
        default=2,
        help="Maximum similar historical tasks recalled into SkillOpt training pool (default: 2).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configured_api_key_env: str | None = None
    try:
        run_config, app_config = build_configs_from_args(args, system_name="skillopt")
        configured_api_key_env = app_config.resolve_role("responder").api_key_env
        result = asyncio.run(
            run_skillopt(
                run_config,
                app_config,
                repo_path=args.skillopt_repo,
                edit_budget=args.edit_budget,
                recall_k=args.recall_k,
            )
        )
    except (DataError, EvalConfigError, ValueError, OSError) as exc:
        err_msg = str(exc)
        for env_name in filter(None, (args.api_key_env, configured_api_key_env, "OPENAI_API_KEY")):
            secret = os.environ.get(env_name, "")
            if secret and secret.strip():
                err_msg = err_msg.replace(secret, "[REDACTED]")
        print(json.dumps({"status": "failed", "error": err_msg}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(format_cli_summary(result), ensure_ascii=False))
    return exit_code_for_result(result)


if __name__ == "__main__":
    raise SystemExit(main())
