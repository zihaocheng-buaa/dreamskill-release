"""Package-external MemoryRAG (BM25 session retrieval) baseline runner using only the public `eval` API.

Example:
    python examples/run_memory_rag.py \\
      --dataset benchmark/reports/personamem-unseen10-l1-v2-20261124/dataset \\
      --output workspace/eval-runs/memory-rag-265 \\
      --system-config config.yaml \\
      --user 265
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
    sys.path.insert(0, str(_REPO_ROOT))

from examples.method_runner import (  # noqa: E402
    MethodRunResult,
    add_common_eval_args,
    build_configs_from_args,
    exit_code_for_result,
    format_cli_summary,
    run_interactive_method,
)

from benchmark.memory_rag import MemoryRAGSystem  # noqa: E402
from dreamskill import AppConfig, DataError  # noqa: E402
from eval import EvalConfigError, RunConfig  # noqa: E402


async def run_memory_rag(
    run_config: RunConfig,
    app_config: AppConfig,
    *,
    top_k: int = 5,
) -> MethodRunResult:
    """Run MemoryRAGSystem end-to-end through `EvalEnv`'s five public async methods."""
    secret_vars = (app_config.resolve_role("responder").api_key_env,)
    return await run_interactive_method(
        run_config,
        system_factory=lambda: MemoryRAGSystem(app_config, top_k=top_k),
        secret_env_vars=secret_vars,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the BM25 MemoryRAG session-retrieval baseline via the public `eval` package."
    )
    add_common_eval_args(parser)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of prior sessions retrieved per turn via Okapi BM25 (default: 5).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configured_api_key_env: str | None = None
    try:
        run_config, app_config = build_configs_from_args(args, system_name="memory_rag")
        configured_api_key_env = app_config.resolve_role("responder").api_key_env
        result = asyncio.run(
            run_memory_rag(
                run_config,
                app_config,
                top_k=args.top_k,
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
