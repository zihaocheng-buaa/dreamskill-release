import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from benchmark.data import read_json, require
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.source import discover_personas, load, read_raw_persona

from .audit_changes import check_workflow_approvals
from .b2_probe import _resolve_probe_client
from .b4_publish import (
    candidate_client, checkpoint_digests, digest, publication_inputs, publish_verified, recover_install, verified_result,
)
from .b4_repair_bundle import inspect_persona_anomalies
from .b4_sessions import prepare_session_specs
from .batch_options import EFFORTS, add_request_options, positive_int, positive_seconds


def _parser():
    parser = argparse.ArgumentParser(description="Publish a statically approved B4 candidate or inspect an existing first-round report.")
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--noskill-dir", type=Path)
    parser.add_argument("--persona", type=int, required=True)
    parser.add_argument("--out-run-dir", type=Path)
    parser.add_argument("--raw-personas-dir", type=Path)
    parser.add_argument("--dry-run-prefilter", action="store_true")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model")
    add_request_options(parser)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="high")
    parser.add_argument("--concurrency", type=positive_int, default=16)
    parser.add_argument("--timeout-seconds", type=positive_seconds, default=300.0)
    parser.add_argument("--no-json-mode", action="store_true")
    return parser


def _publication_source(run_dir, pid):
    summary = run_dir / "batch_summary.json"
    if summary.exists():
        batch = read_json(summary)
        if batch["config"]["stop_after"] == "b4_static":
            rows = [row for row in batch["completed"] if row["pid"] == pid]
            require(len(rows) == 1, f"p{pid}: no completed static candidate")
            return Path(rows[0]["checkpoint_dir"]), rows[0]
    source = run_dir / "personas" / str(pid)
    return source, read_json(source / "verified_publish.json")["inputs"]


async def _run_cli(args):
    pid = args.persona
    recover_install(args.source_run_dir / "personas" / str(pid), args.source_run_dir / "dataset")
    if args.dry_run_prefilter:
        require(args.noskill_dir is not None, "--dry-run-prefilter requires --noskill-dir")
        return inspect_persona_anomalies(args.source_run_dir, args.noskill_dir, pid)
    require(args.out_run_dir and args.raw_personas_dir, "publication requires --out-run-dir and --raw-personas-dir")
    require(args.out_run_dir.resolve() != args.source_run_dir.resolve(), "out_run_dir must differ from source_run_dir")
    live, dataset = args.out_run_dir / "personas" / str(pid), args.out_run_dir / "dataset"
    recover_install(live, dataset)
    source, approval = _publication_source(args.source_run_dir, pid)
    blueprint = read_json(source / "blueprint.json")
    persona = read_raw_persona(pid, discover_personas(args.raw_personas_dir)[pid])
    raw = load(pid, persona)
    if args.env_file.exists():
        load_dotenv(args.env_file, override=True)
    args.model = args.model or os.environ["OPENAI_MODEL"]
    shared = dict(max_tokens=args.max_tokens, stream=not args.no_stream)
    async with Client(
        live, args.concurrency, base_url=args.base_url, api_key=os.environ[args.api_key_env], model=args.model,
        reasoning_effort=args.reasoning_effort, timeout_seconds=args.timeout_seconds,
        use_response_format=not args.no_json_mode, **shared,
    ) as client:
        inputs = publication_inputs(persona, client, args)
        if "reviewed_seed_digest" in approval:
            require(approval["raw_persona_digest"] == inputs["raw_persona_digest"],
                    f"p{pid}: raw persona differs from independently reviewed source")
            inputs["reviewed_seed_digest"] = approval["reviewed_seed_digest"]
        inputs["source"] = digest(checkpoint_digests(source))
        if result := verified_result(live, dataset, pid, inputs):
            return dict(result, resumed=True)
        prober = _resolve_probe_client(client, client, None)
        check_workflow_approvals(source, raw, blueprint, prober, reviewed_digest=inputs.get("reviewed_seed_digest"))
        candidate = candidate_client(client, inputs, source=source)
        specs = prepare_session_specs(raw, blueprint)
        records = {}
        for spec in specs:
            sid = spec["session_id"]
            saved = read_json(candidate.output / "sessions" / f"{sid}.json")
            records[sid] = {k: saved[k] for k in ("session_id", "prompt", "rubric")}
        return publish_verified(candidate.output, live, dataset, raw, blueprint, specs, records, inputs, prober)


def main(argv=None):
    args = _parser().parse_args(argv)
    result = asyncio.run(_run_cli(args))
    if args.noskill_dir and not args.dry_run_prefilter:
        try:
            result["turn1_report"] = inspect_persona_anomalies(args.source_run_dir, args.noskill_dir, args.persona)
        except Exception as exc:
            result.update(verify_turn1_error=str(exc), verify_turn1_error_type=type(exc).__name__)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int("verify_turn1_error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
