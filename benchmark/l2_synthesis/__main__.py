import argparse
import asyncio
import sys
from pathlib import Path

from . import batch


def _parse_int_tokens(values):
    if values is None:
        return None
    items = []
    for raw in values:
        for token in raw.split(","):
            token = token.strip()
            if not token:
                raise batch.ConfigError("empty persona id")
            try:
                items.append(int(token))
            except ValueError as exc:
                raise batch.ConfigError(f"invalid persona id: {token!r}") from exc
    return items


def _parser():
    parser = argparse.ArgumentParser(description="Synthesize a Level 2 interactive dataset from raw personas.")
    parser.add_argument("--raw-personas-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--personas", nargs="+")
    group.add_argument("--sample", type=int)
    group.add_argument("--all", dest="select_all", action="store_true")
    parser.add_argument("--exclude", nargs="+", default=())
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high"), default="high")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--persona-concurrency", type=int, default=4)
    parser.add_argument("--session-concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-validation-retries", type=int, default=2)
    parser.add_argument("--blind-probe-model")
    parser.add_argument("--blind-probe-effort", choices=("none", "minimal", "low", "medium", "high"), default="low")
    parser.add_argument("--skip-blind-probe", action="store_true")
    parser.add_argument("--strict-blind-probe", action="store_true")
    parser.add_argument("--retry-exhausted-probes", action="store_true")
    parser.add_argument("--stop-after", choices=("stage1", "stage2"))
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--overwrite", dest="overwrite_output", action="store_true")
    return parser


def main(argv=None):
    parser = _parser()
    try:
        parsed = vars(parser.parse_args(argv))
        parsed["personas"] = _parse_int_tokens(parsed["personas"])
        parsed["exclude"] = tuple(_parse_int_tokens(parsed["exclude"]) or ())
        config = batch.BatchConfig(**parsed)
        report = asyncio.run(batch.synthesize_batch(config))
    except batch.ConfigError as exc:
        parser.error(str(exc))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(config.run_dir / "batch_report.json")
    if report.stopped_after is not None:
        completed = all(item.status == "completed" for item in report.personas)
        return 0 if completed and report.error is None else 1
    return 0 if report.published else 1


if __name__ == "__main__":
    sys.exit(main())
