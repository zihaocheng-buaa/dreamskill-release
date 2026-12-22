"""Replay the frozen December workflows. By default run two representative live B3 workflows.

schedule regenerates learning only on the frozen stable workflows. full_materials regenerates
terminals on frozen learning with full sources and with their first 240 characters.
replace generates a paired learning control without the earlier rule.
unified_audit holds both outlines fixed, using historical inputs or a saved pair from --outlines-from.
"""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.api_metrics import summarize_api_metrics
from benchmark.l1_synthesis.blueprint.b3_audit import review_workflow
from benchmark.l1_synthesis.blueprint.b3_audit_history import edits_used
from benchmark.l1_synthesis.blueprint.b3_inputs import build_terminal_markdown_input, raw_outlines
from benchmark.l1_synthesis.blueprint.b3_terminal import (
    compile_terminal_blueprints, run_b3_terminal_workflow, validate_workflow_terminal,
)
from benchmark.l1_synthesis.blueprint.b3_timeline import (
    compile_learning_timeline, run_b3_workflow, validate_workflow_timeline,
)
from benchmark.l1_synthesis.blueprint.common import QualityFailure, gather_limited, normalized
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_replay import load_historical_b3_outlines, load_historical_blueprint


HISTORY = ("l1-tier3-holdout-2p-20261209", "l1-e2e-diverse-2p-20261209")
EVOLUTION = "l1-forward-only-20261211/t88-b4-smoke-v2"


def progression(learning, count):
    introduced = set()
    combined = early = mixed = replaced = 0
    for row in learning["sessions"]:
        states = [s["state"] for s in row["dimensions"]]
        introduced.update(s["index"] for s in row["dimensions"] if s["state"] == "introduce")
        combined += states.count("introduce") > 1
        early += "reuse" in states and len(introduced) < count
        mixed += "reuse" in states and ("introduce" in states or "replace" in states)
        replaced += states.count("replace")
    return dict(sessions=len(learning["sessions"]), double_introductions=combined, early_reuses=early,
                mixed_reuses=mixed, replacements=replaced,
                null_materials=sum(row["materials"] is None for row in learning["sessions"]))


def frozen(workspace, groups):
    for group in groups:
        for path in sorted((workspace / group / "personas").glob("*/blueprint.json")):
            bp = load_historical_blueprint(path.parent)
            for b2 in bp["b2"]:
                wid = b2["workflow_id"]
                workflow = next(w for w in bp["b1"]["workflows"] if w["workflow_id"] == wid)
                b1 = dict(bp["b1"], workflows=[workflow])
                outlines = load_historical_b3_outlines(path.parent, wid)
                yield dict(folder=path.parent, pid=bp["pid"], b1=b1, b2=b2, outlines=outlines,
                           name=f"p{bp['pid']}/{wid}")


def replay(case):
    b1, b2 = case["b1"], case["b2"]
    learning, terminal = case["outlines"]
    sizes = [len(r["materials"]) for r in learning["sessions"] if r["materials"] is not None]
    markdown = build_terminal_markdown_input(b1, b1["workflows"][0], b2, learning)
    require(all(row["materials"] is None or row["materials"] in markdown for row in learning["sessions"]),
            "learning material truncated")
    result = dict(path=str(case["folder"]), dimensions=len(b2["dimensions"]), materials=len(sizes),
                  long_materials=sum(size > 240 for size in sizes), terminal_sessions=len(terminal["sessions"]),
                  learning=progression(learning, len(b2["dimensions"])))
    wid = b2["workflow_id"]
    earlier = [dim["earlier_prefer"] for dim in b2["dimensions"]]
    try:
        validate_workflow_timeline(raw_outlines(learning, wid), len(earlier), earlier)
    except ValueError as exc:
        return dict(result, learning_valid=False, valid=False, error=str(exc))
    used = {normalized(row["query"]) for row in learning["sessions"]}
    try:
        validate_workflow_terminal(raw_outlines(terminal, wid), len(earlier), used)
    except ValueError as exc:
        return dict(result, learning_valid=True, valid=False, error=str(exc))
    return dict(result, learning_valid=True, valid=True)


async def live(client, out, case, factor):
    folder = out / case["name"]
    wid = case["b2"]["workflow_id"]
    b1, b2, pid = case["b1"], case["b2"], case["pid"]
    workflow, = b1["workflows"]
    learning, terminal = case["outlines"]
    for filename, frozen_input in [(f"b2_{wid}.json", b2), ("b1_workflows.json", b1)]:
        path = folder / filename
        if path.exists():
            require(read_json(path) == frozen_input, f"changed ablation input: {path}")
        else:
            write_json(path, frozen_input)

    def endpoint(directory):
        async def request(label, messages, **kwargs):
            path = directory / "requests" / f"{label}.json"
            attempt = 1
            while path.exists():
                attempt += 1
                path = path.with_name(f"{label}-attempt-{attempt}.json")
            packet = dict(messages=messages, options=kwargs)
            write_json(path, packet)
            response = await client.ask_messages(f"p{pid}-{label}", messages, **kwargs)
            write_json(path, dict(packet, response=response))
            return response

        return SimpleNamespace(output=directory, ask_messages=request)

    api = endpoint(folder)
    count = len(b2["dimensions"])
    metrics = dict(dimensions=count, source=str(case["folder"]))
    if factor not in ("full_materials", "unified_audit"):
        learning = await run_b3_workflow(api, b1, workflow, b2)
    if factor == "replace":
        stable = dict(b2, dimensions=[dict(dim, earlier_prefer=None) for dim in b2["dimensions"]])
        control = endpoint(folder / "control")
        write_json(control.output / f"b2_{wid}.json", stable)
        paired = await run_b3_workflow(control, b1, workflow, stable)
        metrics["control"] = progression(paired, count)
    metrics["generated"] = progression(learning, count)
    if factor in ("schedule", "replace"):
        return metrics
    if factor != "unified_audit":
        terminal = await run_b3_terminal_workflow(api, b1, workflow, b2, learning)
    if factor == "full_materials":
        truncated = dict(learning, sessions=[
            dict(row, materials=row["materials"][:240] if row["materials"] is not None else None)
            for row in learning["sessions"]
        ])
        control = endpoint(folder / "control")
        write_json(control.output / f"b3_{wid}.json", truncated)
        paired = await run_b3_terminal_workflow(control, b1, workflow, b2, truncated)
        write_json(folder / f"b3_{wid}.json", learning)
        return dict(metrics, terminal_sessions=len(terminal["sessions"]),
                    control=dict(materials_limit=240, terminal_sessions=len(paired["sessions"])),
                    truncated_sources=sum(a != b for a, b in zip(learning["sessions"], truncated["sessions"], strict=True)))
    _, learning, terminal = await review_workflow(
        api, b1, workflow, b2, audit_client=api, outlines=(learning, terminal) if factor == "unified_audit" else None,
        session_concurrency=128, max_validation_retries=3,
    )
    compiled = compile_learning_timeline(pid, b1, [b2], [learning])
    tests = compile_terminal_blueprints(pid, b1, [b2], compiled, [terminal])
    write_json(folder / "b3_learning.json", dict(pid=pid, **compiled))
    write_json(folder / "blueprint.json", dict(pid=pid, b1=b1, b2=[b2], terminal_sessions=tests, **compiled))
    audit = read_json(folder / f"b3_{wid}_audit.json")
    reviews = audit["session_reviews"]
    metrics.update(generated=progression(audit["rounds"][0]["candidate"]["learning"], count),
                   approved=progression(learning, count), terminal_sessions=len(tests),
                   required_replacements=sum(dim["earlier_prefer"] is not None for dim in b2["dimensions"]),
                   global_verdicts=len(audit["rounds"]), global_edits=edits_used(audit["rounds"]),
                   session_verdicts=sum(len(history) for history in reviews.values()),
                   session_edits={key: edits_used(reviews[identity])
                                  for key, identity in audit["rounds"][-1]["session_ids"].items()})
    return metrics


async def run(args):
    workspace = args.env_file.parent / "workspace"
    load_dotenv(args.env_file, override=True)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    summary = out / "summary.json"
    require(summary.exists() or all(p.name == "factors" for p in out.iterdir()), "unexpected ablation output")
    stable = list(frozen(workspace, HISTORY))
    require(len(stable) == 11, "expected the eleven approved historical workflows")
    evolution = next(case for case in frozen(workspace, [EVOLUTION])
                     if any(dim["earlier_prefer"] is not None for dim in case["b2"]["dimensions"]))
    selected = [next(case for case in stable if len(case["b2"]["dimensions"]) >= 3), evolution]
    if args.factor in ("schedule", "full_materials"):
        selected = stable
    elif args.factor == "replace":
        selected = [evolution]
    elif args.factor == "unified_audit":
        selected = [*stable, evolution]
    if args.workflows:
        available = {case["name"]: case for case in selected}
        require(set(args.workflows) <= available.keys(), "unknown workflow for this factor")
        selected = [case for case in selected if case["name"] in args.workflows]
    if args.outlines_from:
        require(args.factor == "unified_audit", "saved outlines require unified_audit")
        for case in selected:
            wid = case["b2"]["workflow_id"]
            folder = args.outlines_from / case["name"]
            require(read_json(folder / f"b2_{wid}.json") == case["b2"], f"changed B2 at {folder}")
            case.update(folder=folder, outlines=(read_json(folder / f"b3_{wid}.json"),
                                                read_json(folder / f"b3_terminal_{wid}.json")))
    results = dict(model=args.model, factor=args.factor, reasoning_effort="high", stream=False, max_tokens=65536,
                   workflows=[case["name"] for case in selected], outlines_from=str(args.outlines_from or ""),
                   replay={case["name"]: replay(case) for case in [*stable, evolution]}, live={}, resume_new_calls=0)
    if summary.exists():
        previous = read_json(summary)
        for key in ("factor", "model", "reasoning_effort", "stream", "max_tokens", "workflows"):
            require(previous[key] == results[key], f"changed ablation setting: {key}")
        require(previous.get("outlines_from", "") == results["outlines_from"], "changed ablation input directory")
        errors = {name: record for name, record in previous["live"].items() if "error" in record}
        results["interruptions"] = previous.get("interruptions", []) + ([errors] if errors else [])
    write_json(summary, results)
    try:
        async with Client(out, model=args.model, concurrency=128, reasoning_effort="high", timeout_seconds=720,
                          max_tokens=65536, stream=False) as client:
            async def evaluate(api, case):
                try:
                    return await live(api, out, case, args.factor)
                except QualityFailure as exc:
                    return exc

            async def review(case):
                name = case["name"]
                if args.factor == "unified_audit" and not results["replay"][name]["valid"]:
                    results["live"][name] = dict(rejected_input=results["replay"][name]["error"])
                    return
                resume_calls = 0

                async def count_resume_call(*params, **kwargs):
                    nonlocal resume_calls
                    resume_calls += 1
                    return await client.ask_messages(*params, **kwargs)

                print(f"Starting {name}", flush=True)
                try:
                    completed = await evaluate(client, case)
                    resumed = await evaluate(SimpleNamespace(ask_messages=count_resume_call), case)
                    require(resume_calls == 0, f"{name}: {resume_calls} new requests on resume")
                    if isinstance(completed, QualityFailure):
                        require(isinstance(resumed, QualityFailure) and resumed.args == completed.args,
                                "exhausted edit budget changed on resume")
                        raise completed
                    require(resumed == completed, "ablation resume mismatch")
                    results["live"][name] = completed
                except Exception as exc:
                    results["live"][name] = dict(error=str(exc), type=type(exc).__name__)
                    raise
                finally:
                    results["resume_new_calls"] += resume_calls
                    write_json(summary, results)
                print(f"Completed {name}", flush=True)

            await gather_limited(selected, review, 128)
    finally:
        results["metrics"] = summarize_api_metrics([("B3", out / "api_metrics.jsonl")])
        write_json(summary, results)
    print(json.dumps(results["live"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--factor", choices=["schedule", "replace", "full_materials", "unified_audit"])
    parser.add_argument("--workflows", nargs="+", help="Frozen workflow names to include in this factor")
    parser.add_argument("--outlines-from", type=Path, help="Review previously captured outlines under this directory")
    asyncio.run(run(parser.parse_args()))
