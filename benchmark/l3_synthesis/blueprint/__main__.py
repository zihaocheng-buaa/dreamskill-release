"""Generate L3 datasets with optional read-only tool interaction diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

from dotenv import load_dotenv

from benchmark.l1_synthesis.blueprint.batch_options import (
    EFFORTS,
    nonnegative_int,
    positive_int,
    positive_seconds,
)
from benchmark.l1_synthesis.blueprint.batch_run import run_batch
from benchmark.l1_synthesis.client import Client
from benchmark.l3_synthesis.blueprint.b1_b2 import SEED_SETS, discover_l3_personas, select_l3_personas
from benchmark.l3_synthesis.blueprint.env import bind_tool_checkouts
from benchmark.l3_synthesis.blueprint.pipeline import report_noskill, run_l3_persona
from eval.types import ModelConfig

PROBE_EFFORTS = ("none", "minimal", "low", "medium", "high")


class StringIDs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        ids = [part.strip() for token in values for part in token.split(",") if part.strip()]
        if not ids:
            parser.error(f"{option_string} requires non-empty persona IDs")
        setattr(namespace, self.dest, ids)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Level 3 blueprint synthesis and static tool verification.",
    )
    parser.add_argument("--backend", choices=("agentdojo", "vitabench", "all"), default="all")
    parser.add_argument("--seed-set", choices=SEED_SETS, default="original",
                        help="Choose original or expanded for development, study for 50 users, or reserve for 10 additional users.")
    parser.add_argument("--raw-personas-dir", type=Path, default=None)
    parser.add_argument("--agentdojo-repo", type=Path, default=None)
    parser.add_argument("--vitabench-repo", type=Path, default=None)

    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--personas", nargs="+", action=StringIDs)
    selection.add_argument("--sample", type=positive_int)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--exclude", nargs="+", action=StringIDs, default=[])
    parser.add_argument("--seed", type=int, default=20261210)

    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")

    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="high")
    parser.add_argument("--audit-model", default=None)
    parser.add_argument("--audit-effort", choices=EFFORTS, default="high")
    parser.add_argument("--probe-model", default=None)
    parser.add_argument("--probe-effort", choices=PROBE_EFFORTS, default="low")
    parser.add_argument("--simulator-model", default=None)
    parser.add_argument("--simulator-effort", choices=PROBE_EFFORTS, default="low")

    parser.add_argument("--concurrency", type=positive_int, default=32)
    parser.add_argument("--persona-concurrency", type=positive_int, default=5)
    parser.add_argument("--session-concurrency", type=positive_int, default=16)
    parser.add_argument("--timeout-seconds", type=positive_seconds, default=300.0)
    parser.add_argument("--request-deadline-seconds", type=positive_seconds, default=None)
    parser.add_argument("--max-tokens", type=positive_int, default=None)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--max-validation-retries", type=nonnegative_int, default=3)
    parser.add_argument("--stop-after", choices=("b2", "b3", "b4_static"))
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--verify-noskill", action="store_true",
                        help="Evaluate the published data with tool interactions, without modifying the dataset.")
    return parser


async def _execute(args: argparse.Namespace, selected: list[str], personas: dict[str, dict]) -> tuple[dict, dict]:
    args.dataset_dir = args.dataset_dir or args.run_dir / "dataset"
    repos = dict(agentdojo_repo=args.agentdojo_repo, vitabench_repo=args.vitabench_repo)
    if args.stop_after == "b2":
        async def inventory(pid, row):
            output = SimpleNamespace(output=args.run_dir / "personas" / pid)
            row.update(await run_l3_persona(output, None, personas[pid], dataset_dir=args.dataset_dir,
                                            stop_after="b2", **repos))

        return await run_batch(args, selected, inventory, level=3)

    args.model = args.model or os.environ["OPENAI_MODEL"]
    args.audit_model = args.audit_model or args.model
    args.base_url = args.base_url or os.environ["OPENAI_BASE_URL"]
    args.session_concurrency = min(args.session_concurrency, args.concurrency)
    shared = dict(max_tokens=args.max_tokens, stream=not args.no_stream, use_response_format=not args.no_json_mode,
                  request_deadline_seconds=args.request_deadline_seconds)

    def model_config(model, effort):
        return ModelConfig(model=model or args.model, base_url=args.base_url, api_key_env=args.api_key_env,
                           reasoning_effort=effort, timeout_seconds=args.timeout_seconds, stream=not args.no_stream)

    async with Client(args.run_dir, args.concurrency, base_url=args.base_url, api_key=os.environ[args.api_key_env],
                      model=args.model, reasoning_effort=args.reasoning_effort,
                      timeout_seconds=args.timeout_seconds, **shared) as root:
        def derive(output, model, effort):
            return Client(output, model=model, reasoning_effort=effort, api=root.api, limit=root.limit, **shared)

        async def run(pid, row):
            live = args.run_dir / "personas" / pid
            client = derive(live, args.model, args.reasoning_effort)
            audit_client = derive(live, args.audit_model, args.audit_effort)
            options = dict(session_concurrency=args.session_concurrency,
                           max_validation_retries=args.max_validation_retries, **repos)
            row.update(await run_l3_persona(
                client, audit_client, personas[pid], dataset_dir=args.dataset_dir, stop_after=args.stop_after,
                session_ids=set(args.sessions) if args.sessions else None, **options,
            ))
            if args.verify_noskill:
                auditor = derive(args.run_dir / "noskill" / pid, args.audit_model, args.audit_effort)
                row["verify_noskill"] = [await report_noskill(
                    auditor, live, personas[pid], model_config(args.probe_model, args.probe_effort),
                    model_config(args.simulator_model, args.simulator_effort), **options,
                )]

        return await run_batch(args, selected, run, level=3)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sessions and (args.stop_after or not args.personas or len(args.personas) != 1):
        parser.error("--sessions requires one explicit persona and cannot be combined with --stop-after")
    if args.verify_noskill and (args.sessions or args.stop_after):
        parser.error("--verify-noskill requires a full publish run")
    if args.env_file and args.env_file.exists():
        load_dotenv(args.env_file, override=True)
    bound = bind_tool_checkouts(
        backend=args.backend,
        agentdojo_repo=args.agentdojo_repo,
        vitabench_repo=args.vitabench_repo,
    )
    args.agentdojo_repo = bound.get("agentdojo")
    args.vitabench_repo = bound.get("vitabench")
    personas = discover_l3_personas(
        backend=args.backend,
        seed_set=args.seed_set,
        agentdojo_repo=args.agentdojo_repo,
        vitabench_repo=args.vitabench_repo,
        raw_personas_dir=args.raw_personas_dir,
    )
    try:
        selected = select_l3_personas(
            list(personas),
            personas=args.personas,
            sample=args.sample,
            select_all=args.all,
            exclude=args.exclude,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report, errors = asyncio.run(_execute(args, selected, personas))
    if argv is not None and len(selected) == 1 and errors:
        raise next(iter(errors.values()))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
