import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from benchmark.data import read_json
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.source import discover_personas, load, read_raw_persona, select_personas

from .audit_changes import check_workflow_approvals
from .b1_domains import run_b1
from .b2_final import run_b2_all, run_b2_workflow
from .b2_probe import _resolve_probe_client
from .b3_timeline import run_b3_learning, run_b3_workflow
from .b4_flow import audit_sessions
from .b4_publish import candidate_client, digest, publication_inputs, publish_verified, recover_install, verified_result
from .b4_verify_turn1 import report_turn1
from .batch_options import EFFORTS, PersonaIDs, add_request_options, positive_int, positive_seconds, validate_options
from .batch_run import blueprint_counts, run_batch
from .common import InsufficientSource, gather_approved_workflows, is_persona_id, user_id_for
from .pipeline import run_blueprint
from .reviewed_seeds import load_reviewed_seeds, save_reviewed_seeds


def _parser(level=1):
    parser = argparse.ArgumentParser(description=f"Run L{level} top-down blueprint and dataset synthesis.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-personas-dir", type=Path)
    if level == 2:
        source.add_argument("--unified-sources-dir", type=Path)
    ids = {} if level == 2 else {"action": PersonaIDs}
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--personas", nargs="+", **ids)
    selection.add_argument("--sample", type=positive_int)
    if level == 2:
        selection.add_argument("--sample-rich", type=positive_int,
                               help="Prefer new domains and recurring activities in unified source histories")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--exclude", nargs="+", default=[], **ids)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reviewed-seeds-dir", type=Path,
                        help="Use approved <persona ID>.json files for B1 and B2, keeping normal B3/B4 review")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model")
    add_request_options(parser)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="high")
    parser.add_argument("--concurrency", type=positive_int, default=16)
    parser.add_argument("--timeout-seconds", type=positive_seconds, default=300.0)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--stop-after", choices=("b1", "b2", "b3_learning", "b3", "b4_static"))
    parser.add_argument("--workflows", nargs="+")
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--request-deadline-seconds", type=positive_seconds)
    parser.add_argument("--persona-concurrency", type=positive_int, default=4)
    parser.add_argument("--session-concurrency", type=positive_int)
    parser.add_argument("--verify-turn1", action="store_true")
    parser.add_argument("--verify-model")
    parser.add_argument("--verify-effort", choices=("low",), default="low")
    parser.add_argument("--verify-judge-model")
    parser.add_argument("--verify-judge-effort", choices=EFFORTS, default="high")
    return parser


async def _run_draft(client, audit_client, b1, raw, args, options, reviewed):
    level = options["level"]
    if args.stop_after == "b3_learning" and not args.workflows:
        blueprint = client.output / "blueprint.json"
        if blueprint.exists():
            learning = read_json(blueprint)
            check_workflow_approvals(client.output, raw, learning, _resolve_probe_client(client, audit_client, None),
                                     level=level, reviewed_digest=digest(reviewed) if reviewed else None)
            b2 = learning["b2"]
        else:
            b2 = list(reviewed["b2"].values()) if reviewed else await run_b2_all(
                client, b1, audit_client=audit_client, **options)
            learning = await run_b3_learning(client, raw["pid"], b1, b2, **options)
        ledger = learning["dimension_ledger"]
        return dict(workflows=len(b2), dimensions=len(ledger), learning_sessions=len(learning["learning_sessions"]),
                    replaced_dimensions=sum(d["replaced_in"] is not None for d in ledger.values()))

    workflows = [w for w in b1["workflows"] if not args.workflows or w["workflow_id"] in args.workflows]
    if args.workflows and set(args.workflows) != {w["workflow_id"] for w in workflows}:
        raise ValueError(f"unknown workflow selection: {args.workflows}")

    async def run_one(workflow):
        retries = args.max_validation_retries
        b2 = reviewed["b2"][workflow["workflow_id"]] if reviewed else await run_b2_workflow(
            client, b1, workflow, audit_client=audit_client, max_validation_retries=retries, level=level)
        result = dict(workflow_id=workflow["workflow_id"], dimensions=len(b2["dimensions"]))
        if args.stop_after == "b2":
            return dict(result, queries=len(b2["queries"]))
        learning = await run_b3_workflow(client, b1, workflow, b2, max_validation_retries=retries, level=level)
        return dict(result, sessions=len(learning["sessions"]))

    rows = await gather_approved_workflows(workflows, run_one, args.session_concurrency)
    counts = dict(workflows=len(rows), dimensions=sum(r["dimensions"] for r in rows))
    if args.stop_after == "b2":
        return dict(counts, b2_results=rows)
    return dict(counts, b3_workflow_results=rows, learning_sessions=sum(r["sessions"] for r in rows))


async def _run_persona(args, pid, source, client, audit_client, row, *, level=1):
    raw = source if level == 2 and args.unified_sources_dir else load(pid, source)
    if not raw["sessions"] or not raw["utterance_pool"]:
        raise InsufficientSource(f"{user_id_for(pid)}: no usable source sessions or utterances")
    options = dict(session_concurrency=args.session_concurrency, max_validation_retries=args.max_validation_retries, level=level)
    live = client.output
    dataset = args.run_dir / "dataset"
    inputs = publication_inputs(source, client, args, level=level)
    reviewed = None
    if args.reviewed_seeds_dir:
        reviewed = load_reviewed_seeds(args.reviewed_seeds_dir / f"{pid}.json", raw, level=level)
        inputs["reviewed_seed_digest"] = digest(reviewed)
    if not args.stop_after and not args.sessions:
        published = verified_result(live, dataset, pid, inputs)
        if published:
            row.update(published, resumed=True)
            return
    client = candidate_client(client, inputs)
    row["checkpoint_dir"] = str(client.output.resolve())
    if reviewed:
        save_reviewed_seeds(client.output, reviewed)
        row["seed_reviewer"] = reviewed["review"]["reviewer"]
        row["reviewed_seed_digest"] = inputs["reviewed_seed_digest"]
        row["raw_persona_digest"] = inputs["raw_persona_digest"]
    if args.stop_after in ("b1", "b2", "b3_learning"):
        b1 = reviewed["b1"] if reviewed else await run_b1(client, raw, **options)
        row["workflows"] = len(b1["workflows"])
        if args.stop_after != "b1":
            row.update(await _run_draft(client, audit_client, b1, raw, args, options, reviewed))
        return
    blueprint = await run_blueprint(client, raw, audit_client=audit_client, reviewed=reviewed, **options)
    blueprint_counts(row, blueprint)
    if args.stop_after == "b3":
        return
    specs, records = await audit_sessions(
        client, raw, blueprint, session_ids=set(args.sessions) if args.sessions else None,
        audit_client=audit_client, **options,
    )
    if args.sessions or args.stop_after == "b4_static":
        row["expanded_sessions"] = [r["session_id"] for r in records]
        return
    row.update(publish_verified(
        client.output, live, dataset, raw, blueprint, specs, {r["session_id"]: r for r in records},
        inputs, _resolve_probe_client(client, audit_client, None),
    ))


async def _run(args, selected, files, *, level=1):
    args.model = args.model or os.environ["OPENAI_MODEL"]
    args.verify_model = args.verify_model or args.model
    args.verify_judge_model = args.verify_judge_model or args.model
    args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")
    shared = dict(max_tokens=args.max_tokens, stream=not args.no_stream,
                  request_deadline_seconds=args.request_deadline_seconds)
    root_dir = args.run_dir / "personas" / str(selected[0]) if len(selected) == 1 else args.run_dir
    async with Client(root_dir, args.concurrency, base_url=args.base_url, api_key=os.environ[args.api_key_env],
                      model=args.model, reasoning_effort=args.reasoning_effort, timeout_seconds=args.timeout_seconds,
                      use_response_format=not args.no_json_mode, **shared) as root:
        def derive(output, model, effort, json_mode):
            return Client(output, model=model, reasoning_effort=effort, use_response_format=json_mode,
                          api=root.api, limit=root.limit, **shared)

        async def run(pid, row):
            output = args.run_dir / "personas" / str(pid)
            recover_install(output, args.run_dir / "dataset")
            source = files[pid] if level == 2 and args.unified_sources_dir else read_raw_persona(pid, files[pid])
            client = root
            if root_dir != output:
                client = derive(output, args.model, args.reasoning_effort, not args.no_json_mode)
            audit = client
            if args.stop_after != "b1" and EFFORTS.index(args.reasoning_effort) < EFFORTS.index("high"):
                audit = derive(output, args.model, "high", not args.no_json_mode)
            await _run_persona(args, pid, source, client, audit, row, level=level)
            if args.verify_turn1:
                row["verify_turn1"] = [await report_turn1(args, pid, derive, level=level)]

        return await run_batch(args, selected, run, level=level)


def main(argv=None, *, level=1):
    parser = _parser(level)
    args = parser.parse_args(argv)
    if level == 2:
        if args.sample_rich and not args.unified_sources_dir:
            parser.error("--sample-rich requires --unified-sources-dir")
        for name in ("personas", "exclude"):
            values = getattr(args, name)
            if values:
                parts = [part.strip() for token in values for part in token.split(",")]
                try:
                    ids = parts if args.unified_sources_dir else list(map(int, parts))
                except ValueError:
                    parser.error(f"--{name} requires integer persona IDs with --raw-personas-dir")
                if not all(map(is_persona_id, ids)):
                    parser.error(f"invalid --{name} ID for the selected source")
                setattr(args, name, ids)
    validate_options(parser, args)
    if args.env_file and args.env_file.exists():
        load_dotenv(args.env_file, override=True)
    try:
        if level == 2 and args.unified_sources_dir:
            from benchmark.l2_synthesis.blueprint.source import discover_unified_sources

            files = discover_unified_sources(args.unified_sources_dir, sample_rich=args.sample_rich,
                                             exclude=args.exclude, seed=args.seed)
        else:
            files = discover_personas(args.raw_personas_dir)
        if level == 2 and args.sample_rich:
            selected = list(files)
        else:
            selected = select_personas(files, personas=args.personas, sample=args.sample, select_all=args.all,
                                       exclude=args.exclude, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    summary, errors = asyncio.run(_run(args, selected, files, level=level))
    if argv is not None and len(selected) == 1 and errors:
        raise next(iter(errors.values()))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
