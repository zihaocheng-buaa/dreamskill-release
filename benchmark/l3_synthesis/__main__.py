"""Command line entry point for Level 3 synthesis."""

import argparse
import asyncio
import sys
from pathlib import Path

from . import batch

_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def _persona_tokens(values: list[str]) -> list[str]:
    return [token for value in values for token in value.replace(",", " ").split()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize an interactive L3 tool dataset.")
    parser.add_argument("--backend", choices=("agentdojo", "vitabench", "all"), default="all")
    parser.add_argument("--agentdojo-repo", type=Path)
    parser.add_argument("--vitabench-repo", type=Path)
    parser.add_argument("--raw-personas-dir", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--personas", nargs="+")
    group.add_argument("--sample", type=int)
    group.add_argument("--all", dest="select_all", action="store_true")
    parser.add_argument("--exclude", nargs="+", default=())
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", choices=_EFFORTS, default="high")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--persona-concurrency", type=int, default=4)
    parser.add_argument("--session-concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-validation-retries", type=int, default=2)
    parser.add_argument("--blind-probe-model")
    parser.add_argument("--blind-probe-effort", choices=_EFFORTS, default="low")
    parser.add_argument("--max-probe-tool-calls", type=int, default=20)
    parser.add_argument("--skip-blind-probe", action="store_true", help="Compile intermediate artifacts without publishing.")
    parser.add_argument("--allow-exhausted-probes", dest="strict_blind_probe", action="store_false",
                        help="Keep sessions that failed the blind probe for inspection.")
    parser.add_argument("--retry-exhausted-probes", action="store_true")
    parser.add_argument("--stop-after", choices=("stage1", "stage2"))
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--overwrite", dest="overwrite_output", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = vars(parser.parse_args(argv))
    if args["personas"] is not None:
        args["personas"] = _persona_tokens(args["personas"])
    args["exclude"] = _persona_tokens(args["exclude"])
    try:
        config = batch.BatchConfig(**args)
        report = asyncio.run(batch.synthesize_batch(config))
    except batch.ConfigError as exc:
        parser.error(str(exc))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(config.run_dir / "batch_report.json")
    for item in report.personas:
        if item.error is not None:
            print(f"{item.user_id} {item.error}", file=sys.stderr)
    if report.error is not None:
        print(report.error, file=sys.stderr)
    if report.stopped_after is not None:
        return int(report.error is not None or any(item.status != "completed" for item in report.personas))
    return int(not report.published)


if __name__ == "__main__":
    sys.exit(main())
