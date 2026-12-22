"""Package-external AutoSkill baseline runner using only the public `eval` API.

Example:
    python examples/run_autoskill.py \\
      --dataset /path/to/dataset \\
      --output workspace/eval-runs/autoskill-590 \\
      --system-config config.yaml \\
      --autoskill-repo /path/to/AutoSkill \\
      --user 590
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.method_runner import (  # noqa: E402
    MethodRunResult,
    add_common_eval_args,
    build_configs_from_args,
    exit_code_for_result,
    format_cli_summary,
    run_interactive_method,
)

from benchmark.interactive_external import AutoSkillSystem  # noqa: E402
from dreamskill.config import AppConfig, DataError  # noqa: E402
from eval import EvalConfigError, RunConfig  # noqa: E402


def _validate_autoskill_params(*, bm25_weight: float, top_k: int, min_score: float) -> None:
    if isinstance(bm25_weight, bool) or not math.isfinite(bm25_weight) or not (0.0 <= bm25_weight <= 1.0):
        raise ValueError("bm25_weight must be a finite number in [0.0, 1.0]")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be an integer >= 1")
    if isinstance(min_score, bool) or not math.isfinite(min_score) or min_score < 0.0:
        raise ValueError("min_score must be a finite number >= 0.0")


async def run_autoskill(
    run_config: RunConfig,
    app_config: AppConfig,
    *,
    repo_path: Path | None = None,
    bm25_weight: float = 0.5,
    top_k: int = 5,
    min_score: float = 0.4,
) -> MethodRunResult:
    """Run AutoSkill end-to-end through `EvalEnv`'s five public async methods."""
    _validate_autoskill_params(bm25_weight=bm25_weight, top_k=top_k, min_score=min_score)
    secret_vars = (app_config.resolve_role("responder").api_key_env,)
    return await run_interactive_method(
        run_config,
        system_factory=lambda: AutoSkillSystem(
            app_config,
            repo_path=repo_path,
            bm25_weight=bm25_weight,
            top_k=top_k,
            min_score=min_score,
        ),
        secret_env_vars=secret_vars,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the AutoSkill baseline via the public `eval` package."
    )
    add_common_eval_args(parser)
    parser.add_argument(
        "--autoskill-repo",
        type=Path,
        default=None,
        help="Path to external AutoSkill repository (default: AUTOSKILL_REPO env var or default AutoSkill checkout).",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=0.5,
        help="Hybrid BM25 weight in [0.0, 1.0] for AutoSkill local retrieval (default: 0.5).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of user skills retrieved per turn (default: 5).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.4,
        help="Minimum hybrid retrieval score threshold for injecting user skills (default: 0.4).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configured_api_key_env: str | None = None
    try:
        run_config, app_config = build_configs_from_args(args, system_name="autoskill")
        configured_api_key_env = app_config.resolve_role("responder").api_key_env
        result = asyncio.run(
            run_autoskill(
                run_config,
                app_config,
                repo_path=args.autoskill_repo,
                bm25_weight=args.bm25_weight,
                top_k=args.top_k,
                min_score=args.min_score,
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
