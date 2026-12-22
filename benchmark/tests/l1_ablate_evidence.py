import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.api_metrics import snapshot_metrics_offsets, summarize_api_metrics
from benchmark.l1_synthesis.blueprint.b4_calibration import calibration_failures, superseded_item
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import (
    CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT, CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT,
    CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT, FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT,
)
from benchmark.l1_synthesis.blueprint.b4_evidence import collect_evidence
from benchmark.l1_synthesis.blueprint.b4_grading import summarize_turn1_scores
from benchmark.l1_synthesis.blueprint.contracts import is_text
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_replay import load_historical_session_bundle


SAMPLES = (
    ("l1-tier3-holdout-2p-20261209/personas/300", None),
    ("l1-forward-only-20261211/t88-b4-smoke-v2/personas/299", {"T02", "T08", "T12"}),
)


class RecordingClient(Client):
    async def _complete(self, request):
        path = self.output / "requests" / f"{uuid4().hex}.json"
        write_json(path, dict(request=request))
        content, finish, usage = await super()._complete(request)
        write_json(path, dict(request=request, content=content, finish_reason=finish))
        return content, finish, usage


def _frozen_inputs(source, selected):
    blueprint = read_json(source / "blueprint.json")
    rows = [*blueprint["learning_sessions"], *blueprint["terminal_sessions"]]
    bundles = [load_historical_session_bundle(source, row["session_id"]) for row in rows]
    specs = [bundle["spec"] for bundle in bundles]
    records = {bundle["spec"]["session_id"]: bundle["record"] for bundle in bundles}
    terminals = [s for s in specs if s["phase"] == "terminal"]
    if selected is None:
        require(len(specs) == 25 and len(terminals) == 9, "unexpected frozen session counts")
    else:
        require(selected <= {s["session_id"] for s in terminals if superseded_item(s)},
                "selected terminal lacks a frozen replacement")
    return specs, records


def _answer_requests(directory):
    requests = {}
    systems = {
        NOSKILL_TURN1_SYSTEM_PROMPT: "zero_memory", FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT: "focused",
        CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT: "positive", CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT: "negative",
        CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT: "superseded",
    }
    for path in directory.glob("*.json"):
        row = read_json(path)
        if row.get("finish_reason") != "stop" or not is_text(row.get("content")):
            continue
        request = row["request"]
        messages = request["messages"]
        name = systems.get(messages[0]["content"])
        if name is None:
            continue
        require([m["role"] for m in messages] == ["system", "user"], "unexpected answer history")
        text = messages[1]["content"]
        if name == "zero_memory":
            require(request["reasoning_effort"] == "low", "blind probe effort changed")
            inputs = dict(initial_prompt=text)
        else:
            inputs = json.loads(text)
        key = name, inputs["initial_prompt"]
        require(key not in requests, f"{name}: repeated successful answer request")
        requests[key] = dict(inputs=inputs, reply=row["content"])
    return requests


def _summary(specs, records, evidence, directory, previous):
    requests = _answer_requests(directory / "requests")
    checks, terminals, focused, replaced = {}, {}, {}, {}
    unexpected_focus = []
    directions = []
    selected = [spec for spec in specs if spec["session_id"] in evidence]
    for spec in selected:
        sid = spec["session_id"]
        prompt = records[sid]["prompt"]["initial_prompt"]
        result = evidence[sid]
        probes = dict(zero_memory=result) if spec["phase"] == "learning" else result
        checks[sid] = probes["zero_memory"]["item_checks"]
        for name in ("zero_memory", "focused", "positive", "negative", "superseded"):
            if probes.get(name) is not None:
                require(requests[name, prompt] == dict(inputs=probes[name]["inputs"], reply=probes[name]["reply"]),
                        f"{sid} {name}: request and evidence differ")
        if spec["phase"] == "learning":
            continue
        expected = dict(identity_facts=spec["identity_facts"], initial_prompt=prompt, related_learning=[
            dict(initial_prompt=records[s["session_id"]]["prompt"]["initial_prompt"],
                 teaching_notes=records[s["session_id"]]["rubric"]["teaching_notes"])
            for s in specs if s["phase"] == "learning" and s["workflow_id"] == spec["workflow_id"]
        ])
        if requests["focused", prompt]["inputs"] != expected:
            unexpected_focus.append(sid)
        focused[sid] = result["focused"]["item_checks"]
        failures = calibration_failures(spec, result)
        terminals[sid] = dict(single_preference=len(spec["active_slots"]) == 1, failures=failures)
        for slot in spec["active_slots"]:
            iid = f"P_{slot['dimension_id']}"
            forward = all(iid not in failures.get(name, ()) for name in ("positive", "negative"))
            reverse = all(iid not in failures.get(name, ()) for name in ("swapped_positive", "swapped_negative"))
            directions.append((forward, reverse))
        if target := superseded_item(spec):
            old = result["superseded"]
            rules = [dict(scope=s["scope"], prefer=s["superseded_prefer"] or s["prefer"])
                     for s in spec["active_slots"]]
            require(old["inputs"] == dict(initial_prompt=prompt, active_preferences=rules),
                    f"{sid}: contrast changed other preferences")
            changed = [i for i, (a, b) in enumerate(zip(result["positive"]["inputs"]["active_preferences"], rules,
                                                        strict=True)) if a != b]
            require(len(changed) == 1 and f"P_{spec['active_slots'][changed[0]]['dimension_id']}" == target,
                    f"{sid}: wrong replacement target")
            replaced[sid] = dict(target=target, failed_items=[iid for iid, c in old["item_checks"].items()
                                                            if c["status"] == "fail"],
                                 passed="superseded" not in failures)

    dimensions = sorted({slot["dimension_id"] for s in selected for slot in s["active_slots"]})
    blind_scores = summarize_turn1_scores(selected, checks, dimensions)
    focus_scores = summarize_turn1_scores([s for s in selected if s["phase"] == "terminal"], focused, dimensions)
    return dict(
        zero_memory=len(checks), terminal_calibrations=len(terminals), singleton_terminals=sum(
            row["single_preference"] for row in terminals.values()),
        focused_input_leaks=len(unexpected_focus), unexpected_focus=unexpected_focus,
        successful_answers=len(requests), reused_answers=sum(previous.get(k) == v for k, v in requests.items()),
        personalization_directions=dict(
            applicable=len(directions), forward=sum(a for a, _ in directions), reversed=sum(b for _, b in directions),
            both=sum(a and b for a, b in directions),
        ),
        terminals=terminals, superseded=replaced,
        zero_memory_task=blind_scores["task"]["overall"], zero_memory_personalization=blind_scores["personalization"]["overall"],
        focused_personalization=focus_scores["personalization"]["overall"],
        passed_sessions={name: sum(name not in row["failures"] for row in terminals.values())
                         for name in ("focused", "positive", "negative", "swapped_positive", "swapped_negative")},
    )


async def main(args):
    load_dotenv(args.env_file, override=True)
    cases = {}
    for path, selected in SAMPLES:
        source = args.env_file.parent / "workspace" / path
        specs, records = _frozen_inputs(source, selected)
        cases[f"p{source.name}"] = (specs, records, selected)
    metrics = [(uid, args.out / uid / "api_metrics.jsonl") for uid in cases]
    offsets = snapshot_metrics_offsets([path for _, path in metrics])

    async def run(uid):
        specs, records, selected = cases[uid]
        directory = args.out / uid
        previous = _answer_requests(directory / "requests")
        write_json(directory / "frozen.json", dict(specs=specs, records=records))
        async with RecordingClient(directory, model=args.model, reasoning_effort="high", stream=False,
                                   max_tokens=65536, timeout_seconds=360) as client:
            evidence = await collect_evidence(
                client, client, client, specs=specs, records=records, session_ids=selected, out_dir=directory,
                session_concurrency=32,
            )
        require(evidence.keys() == (records.keys() if selected is None else selected), "incomplete session coverage")
        return _summary(specs, records, evidence, directory, previous)

    summaries = await asyncio.gather(*(run(uid) for uid in cases))
    summary = dict(model=args.model, **dict(zip(cases, summaries, strict=True)),
                   invocation=summarize_api_metrics(metrics, offsets), cumulative=summarize_api_metrics(metrics))
    write_json(args.out / "runs" / f"{uuid4().hex}.json", summary)
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    require(not any(s["unexpected_focus"] for s in summaries), "unexpected focused inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
