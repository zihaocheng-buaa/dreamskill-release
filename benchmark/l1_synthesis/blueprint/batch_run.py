import asyncio
from pathlib import Path

from eval.dataset import load_selected_dataset
from eval.types import EvalConfigError
from pydantic import ValidationError

from benchmark.data import write_json

from .api_metrics import snapshot_metrics_offsets, summarize_api_metrics
from .common import InsufficientSource, QualityFailure, gather_limited, user_id_for


STATUSES = ("published", "completed", "insufficient_source", "quality_failed", "technical_failed")


async def run_batch(args, selected, run_persona, *, level=1):
    errors = {}
    full = not args.stop_after and not args.sessions
    diagnostic = "verify_noskill" if level == 3 else "verify_turn1"

    async def run(pid):
        output = args.run_dir / "personas" / str(pid)
        paths = [output / "api_metrics.jsonl", output / "b2_probe/api_metrics.jsonl"]
        row = dict(pid=pid, workflows=None, dimensions=None,
                   learning_sessions=None, terminal_sessions=None)
        if full and getattr(args, diagnostic):
            row[diagnostic] = []
            directory = "noskill" if level == 3 else "turn1"
            paths.append(args.run_dir / directory / user_id_for(pid) / "api_metrics.jsonl")
        try:
            offsets = snapshot_metrics_offsets(paths)
            try:
                await run_persona(pid, row)
            finally:
                row["api_usage"] = summarize_api_metrics([("auto", p) for p in paths], offsets)
            row["status"] = "published" if full else "completed"
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError) and asyncio.current_task().cancelling():
                raise
            if "user_id" in row and diagnostic in row:
                row.update(status="published")
                row[f"{diagnostic}_error"] = str(exc)
                row[f"{diagnostic}_error_type"] = type(exc).__name__
                errors[pid] = exc
                return row
            if isinstance(exc, InsufficientSource):
                status = "insufficient_source"
            elif isinstance(exc, (QualityFailure, EvalConfigError, ValidationError)):
                status = "quality_failed"
            else:
                status = "technical_failed"
            row.update(status=status, error=str(exc), error_type=type(exc).__name__)
            errors[pid] = exc
        return row

    rows = await gather_limited(selected, run, args.persona_concurrency, prefer_technical=True)
    published = [row["user_id"] for row in rows if row["status"] == "published"]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    summary = dict(config=config, counts={s: sum(r["status"] == s for r in rows) for s in STATUSES},
                   published_user_ids=published, personas=rows,
                   completed=[r for r in rows if r["status"] in ("published", "completed")])
    if published:
        try:
            dataset = args.dataset_dir if level == 3 else args.run_dir / "dataset"
            bundles = load_selected_dataset(dataset, level=level, user_ids=published)
            if len(bundles) != len(published):
                raise ValueError("validated dataset count differs from published user count")
        except Exception as exc:
            summary.update(error=str(exc), error_type=type(exc).__name__)
            errors[None] = exc
    write_json(args.run_dir / "batch_summary.json", summary)
    return summary, errors


def blueprint_counts(row, blueprint):
    row.update(workflows=len(blueprint["b2"]), dimensions=len(blueprint["dimension_ledger"]),
               learning_sessions=len(blueprint["learning_sessions"]), terminal_sessions=len(blueprint["terminal_sessions"]))
