import argparse
import asyncio
from fcntl import LOCK_EX, LOCK_NB, flock
import json
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from benchmark.data import require, write_json
from benchmark.l1_synthesis.client import Client

from .b4_repair_bundle import (
    TURN1_BUNDLE_FORMAT,
    load_persona_source,
    load_session_evidence,
    snapshot_metrics_offsets,
    summarize_api_metrics,
)
from .b4_evidence import zero_memory_probe
from .b4_grading import summarize_turn1_scores
from .batch_options import EFFORTS, add_request_options, positive_seconds
from .common import gather_limited, user_id_for


async def run_parallel_noskill_turn1(
    noskill_client,
    judge_client,
    *,
    source_run_dir: Path,
    pid: int | str,
    out_dir: Path,
    concurrency: int = 16,
    max_validation_retries: int = 3,
    session_ids: set[str] | None = None,
    dataset_dir: Path | None = None,
    level: int = 1,
) -> dict:
    uid = user_id_for(pid)
    if level == 2:
        from benchmark.l2_synthesis.blueprint.verify_evidence import l2_probe, learning_diagnostics

    dataset_dir = dataset_dir or source_run_dir / "dataset"
    persona_dir, blueprint, dataset, persona_specs = load_persona_source(source_run_dir, pid, dataset_dir, level=level)
    all_specs = list(enumerate(persona_specs))
    if session_ids is not None:
        known_ids = {sid for _, spec in all_specs for sid in (spec["session_id"], spec["public_session_id"])}
        require(session_ids <= known_ids, f"unknown sessions: {sorted(session_ids - known_ids)}")
    selected = [(idx, spec) for idx, spec in all_specs if session_ids is None
                or spec["session_id"] in session_ids or spec["public_session_id"] in session_ids]
    require(bool(selected), f"no matching sessions for {sorted(session_ids or ())}")
    specs = [spec for _, spec in selected]

    records, binding = load_session_evidence(persona_dir, dataset, persona_specs, specs, bind_source=True,
                                             require_published=level == 2 or session_ids is None)

    metrics_paths = list(dict.fromkeys(
        (getattr(api, "output", out_dir) / "api_metrics.jsonl").resolve()
        for api in (noskill_client, judge_client)
    ))
    run_id = uuid4().hex

    async def run_one(item: tuple[int, dict]):
        idx, spec = item
        sid, pub_sid = spec["session_id"], spec["public_session_id"]
        prompt_text = records[sid]["prompt"]["initial_prompt"]
        cache = out_dir / "cache" / pub_sid
        if level == 2:
            reply, attempts, rubric_items, decision = await l2_probe(
                noskill_client, judge_client, spec, records[sid], cache, max_validation_retries,
            )
            checks_map = {item["item_id"]: item for item in decision["item_checks"]}
        else:
            probe, attempts = await zero_memory_probe(
                noskill_client, judge_client, spec, records[sid], cache,
                max_validation_retries=max_validation_retries,
            )
            reply, rubric_items, checks_map = probe["reply"], probe["rubric_items"], probe["item_checks"]
            decision = {"item_checks": [checks_map[entry["item_id"]] for entry in rubric_items]}
        write_json(out_dir / "trajectories" / uid / "sessions" / f"{idx:04d}_{pub_sid}.json", dict(
            run_id=run_id, user_id=uid, session_id=pub_sid, phase=spec["phase"], session_kind=spec["session_kind"],
            max_turns=1, stop_reason="max_turns",
            messages=[{"role": "user", "content": prompt_text}],
            assistant_replies=[{"content": reply, "metadata": {"attempts": attempts}}],
            simulator_turns=[{"turn": 1, "rubric_check": decision}],
        ))
        write_json(out_dir / "report" / "scores" / f"{idx:04d}_{pub_sid}.json", dict(
            run_id=run_id, user_id=uid, session_id=pub_sid, phase=spec["phase"], session_kind=spec["session_kind"],
            rubric_items=rubric_items, active_facts=spec["active_facts"],
        ))
        return sid, checks_map

    manifest = dict(
        format_version=TURN1_BUNDLE_FORMAT, run_id=run_id, system_name="noskill", level=level, max_turns=1,
        dataset_dir=str(dataset_dir.resolve()), user_ids=[uid],
        session_ids=[spec["public_session_id"] for spec in specs],
        source_binding=binding, full_persona=session_ids is None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "run.json"
    summary_path = out_dir / "turn1_summary.json"
    with (out_dir / ".turn1.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        write_json(run_path, dict(manifest, run_status="running"))
        try:
            summary_path.unlink(missing_ok=True)
            start_offsets = snapshot_metrics_offsets(metrics_paths)
            checks_by_sid = dict(await gather_limited(selected, run_one, concurrency, prefer_technical=True))
            all_dim_ids = [dim["dimension_id"] for wf in blueprint["b2"] for dim in wf["dimensions"]]
            scores = summarize_turn1_scores(specs, checks_by_sid, all_dim_ids)
            failed_tasks = {
                sid: [check for iid, check in checks.items() if iid.startswith("T") and check["status"] == "fail"]
                for sid, checks in checks_by_sid.items()
            }
            usage = summarize_api_metrics([("auto", path) for path in metrics_paths], start_offsets)
            summary = dict(run_id=run_id, pid=pid, user_id=uid, sessions=len(specs), scores=scores, token_usage=usage,
                           failed_task_items={sid: rows for sid, rows in failed_tasks.items() if rows})
            if level == 2 and session_ids is None:
                summary.update(learning_diagnostics(blueprint, specs, checks_by_sid))
            write_json(summary_path, summary)
            write_json(run_path, dict(
                manifest, run_status="completed",
                completed_learning_sessions=sum(s["phase"] == "learning" for s in specs),
                completed_terminal_sessions=sum(s["phase"] == "terminal" for s in specs),
            ))
        except BaseException as exc:
            try:
                write_json(run_path, dict(manifest, run_status="failed"))
            except OSError as write_error:
                exc.add_note(f"Could not mark NoSkill run as failed: {write_error}")
            raise
        return summary


def _parser():
    parser = argparse.ArgumentParser(description="Concurrent zero-history NoSkill Turn-1 blind probe.")
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--persona", type=int, required=True)
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model")
    add_request_options(parser)
    parser.add_argument("--judge-model")
    parser.add_argument("--reasoning-effort", choices=("low",), default="low")
    parser.add_argument("--judge-effort", choices=EFFORTS, default="high")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-deadline-seconds", type=positive_seconds)
    parser.add_argument("--timeout-seconds", type=positive_seconds, default=300.0)
    return parser


async def _run_cli(args):
    if args.env_file and args.env_file.exists():
        load_dotenv(args.env_file, override=True)
    model = args.model or os.environ["OPENAI_MODEL"]
    judge_model = args.judge_model or model
    key = os.environ[args.api_key_env]
    request_options = dict(max_tokens=args.max_tokens, stream=not args.no_stream)
    async with Client(
        args.out_dir / "noskill_client", args.concurrency, base_url=args.base_url, api_key=key, model=model,
        reasoning_effort=args.reasoning_effort, timeout_seconds=args.timeout_seconds, **request_options,
        use_response_format=False, request_deadline_seconds=args.request_deadline_seconds,
    ) as ns_client, Client(
        args.out_dir / "judge_client", api=ns_client.api, limit=ns_client.limit, model=judge_model,
        request_deadline_seconds=args.request_deadline_seconds,
        reasoning_effort=args.judge_effort, timeout_seconds=args.timeout_seconds, **request_options,
    ) as jg_client:
        summary = await run_parallel_noskill_turn1(
            ns_client, jg_client, source_run_dir=args.source_run_dir, pid=args.persona, out_dir=args.out_dir,
            concurrency=args.concurrency, max_validation_retries=args.max_validation_retries,
            session_ids=set(args.sessions) if args.sessions else None,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv=None):
    asyncio.run(_run_cli(_parser().parse_args(argv)))


if __name__ == "__main__":
    main()
