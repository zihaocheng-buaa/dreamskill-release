"""DreamSkill baseline runner using the public `eval` and `dreamskill` packages.

Sync the repository environment first (`uv sync --locked` or `uv pip install .`), then run:
    uv run --locked python examples/run_dreamskill.py \\
      --dataset /path/to/dataset \\
      --output /path/to/eval-runs/dreamskill-590 \\
      --system-config /path/to/DreamSkill/config.yaml \\
      --user 590
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from examples.method_runner import (  # noqa: E402
    LearningErrorRecovery,
    LearningStateCheck,
    MethodRunResult,
    add_common_eval_args,
    build_configs_from_args,
    exit_code_for_result,
    format_cli_summary,
    run_interactive_method,
    to_eval_token_usage,
)

from benchmark.interactive_systems import (  # noqa: E402
    DreamSkillSystem,
    InteractiveSystem,
    LearnFailure,
    LearnRecord,
)
from benchmark.systems import Snapshot  # noqa: E402
from dreamskill import AppConfig, DataError  # noqa: E402
from eval import EvalConfigError, RunConfig  # noqa: E402


def verify_dreamskill_learning(
    record: LearnRecord,
    previous_snapshot: Snapshot,
) -> LearningStateCheck:
    """Verify the adapter's native publication facts against the runner's last verified snapshot."""
    publication = record.publication
    if publication is None:
        return LearningStateCheck(usable=False, reason="DreamSkill learning publication state is unknown")

    details = {
        "stage": publication.stage,
        "run_status": record.status,
        "final_snapshot_id": publication.final_snapshot_id,
    }
    state_error = publication.state_error
    if record.before != previous_snapshot:
        state_error = (
            f"initial snapshot {record.before.version!r} differs from expected {previous_snapshot.version!r}"
        )
    if state_error:
        published = "unknown" if publication.published is None else repr(publication.published)
        reason = f"DreamSkill learning state could not be verified (published={published}): {state_error}"
        if record.error:
            reason += f"; {record.error}"
        return LearningStateCheck(False, reason, publication.published, details)
    return LearningStateCheck(True, record.error, publication.published, details)


def _recover_dreamskill_learn_error(
    system: InteractiveSystem,
    _state_dir: Path,
    session_id: str,
    exc: BaseException,
) -> LearningErrorRecovery | None:
    failure = getattr(system, "last_learn_failure", None)
    if not isinstance(failure, LearnFailure) or failure.session_id != session_id:
        return None
    return LearningErrorRecovery(
        usage=to_eval_token_usage(failure.usage),
        native_run_dir=failure.native_run_dir,
        reason=f"DreamSkill learning failed (published=unknown): {exc}",
    )


async def run_dreamskill(run_config: RunConfig, app_config: AppConfig) -> MethodRunResult:
    """Run DreamSkill end-to-end through `EvalEnv`'s five public async methods."""
    return await run_interactive_method(
        run_config,
        system_factory=lambda: DreamSkillSystem(app_config, level=run_config.level),
        verify_learning=verify_dreamskill_learning,
        recover_learn_error=_recover_dreamskill_learn_error,
        secret_env_vars=app_config.configured_api_key_envs(),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the DreamSkill baseline via the public `eval` package."
    )
    add_common_eval_args(parser)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configured_api_key_envs: tuple[str, ...] = ()
    try:
        run_config, app_config = build_configs_from_args(args, system_name="dreamskill")
        configured_api_key_envs = app_config.configured_api_key_envs()
        result = asyncio.run(run_dreamskill(run_config, app_config))
    except (DataError, EvalConfigError, ValueError, OSError) as exc:
        err_msg = str(exc)
        for env_name in filter(None, (args.api_key_env, *configured_api_key_envs, "OPENAI_API_KEY")):
            secret = os.environ.get(env_name, "")
            if secret and secret.strip():
                err_msg = err_msg.replace(secret, "[REDACTED]")
        print(json.dumps({"status": "failed", "error": err_msg}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(format_cli_summary(result), ensure_ascii=False))
    return exit_code_for_result(result)


if __name__ == "__main__":
    raise SystemExit(main())
