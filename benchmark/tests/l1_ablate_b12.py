import argparse
import asyncio
import json
from pathlib import Path
from shutil import copyfile

from dotenv import load_dotenv

from benchmark.data import read_json, require, write_json, write_text
from benchmark.l1_synthesis.blueprint.api_metrics import summarize_api_metrics
from benchmark.l1_synthesis.blueprint.b2_final import _enrich, _validate_final, run_b2_workflow
from benchmark.l1_synthesis.blueprint.b2_probe import _resolve_probe_client, probe_key
from benchmark.l1_synthesis.blueprint.common import is_text
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, validate_b2_workflow
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.client import Client


class RecordedClient(Client):
    async def ask_messages(self, label, messages, **options):
        result = await super().ask_messages(label, messages, **options)
        write_json(self.output / "calls" / f"{label}.json", dict(messages=messages, result=result))
        return result


class FrozenReplies:
    def __init__(self, prober, row):
        self.prober = prober
        self.model, self.effort, self.max_tokens = prober.model, prober.effort, prober.max_tokens
        self.api = prober.api
        self.replies = {q["query"]: answer for q, answer in zip(
            row["candidate"]["queries"], row["probe_replies"], strict=True,
        )}
        require(all(map(is_text, self.replies.values())), "missing historical reply")

    async def ask_text(self, label, system_prompt, user_text, *, cache):
        require(system_prompt == NOSKILL_TURN1_SYSTEM_PROMPT, "incorrect probe prompt")
        if user_text in self.replies:
            return self.replies[user_text]
        return await self.prober.ask_text(label, system_prompt, user_text, cache=cache)


def workflow_metrics(receipt, result):
    rounds = receipt["rounds"]
    seen = set()
    drops = set()
    hits = contradictions = contradictory_dimensions = queries = 0
    for row in rounds:
        audit = row["audit"]
        findings = audit["dimension_findings"]
        contradictory_dimensions += sum(f["status"] == "pass" and bool(f["hit_queries"]) for f in findings)
        if audit["decision"] == "pass":
            contradictions += int(audit["revision_instructions"] is not None or not audit["coherence_ok"]
                                  or bool(audit["query_findings"]) or
                                  any(f["status"] != "pass" or f["hit_queries"] for f in findings))
        drops.update(p["earlier_prefer"] for p, f in zip(row["candidate"]["preferences"], findings, strict=True)
                     if f["earlier_status"] == "drop")
        for item, reply in zip(row["candidate"]["queries"], row["probe_replies"], strict=True):
            require(is_text(reply), "empty blind reply")
            key = probe_key(item["query"])
            queries += 1
            hits += int(key in seen)
            seen.add(key)
    return dict(
        approved=result is not None, edits=receipt["edits_used"], reviews=len(rounds),
        contradictory_passes=contradictions, contradictory_dimension_passes=contradictory_dimensions,
        approved_earlier=sum(
            d["earlier_prefer"] is not None for d in result["dimensions"]
        ) if result else 0, dropped_earlier=len(drops), cleared_at_approval=int("cleared_earlier_prefer" in receipt),
        initial_preferences=len(rounds[0]["candidate"]["preferences"]),
        approved_preferences=len(result["dimensions"]) if result else 0,
        probe_queries=queries, probe_cache_hits=hits,
    )


async def run_case(source, out, model, *, replay):
    b1 = read_json(source / "b1_workflows.json")
    dest = out / f"p{b1['pid']}"
    dest.mkdir(exist_ok=True)
    copyfile(source / "b1_workflows.json", dest / "b1_workflows.json")
    async with RecordedClient(dest, model=model, reasoning_effort="high", stream=False, max_tokens=65536,
                              timeout_seconds=360) as client:
        async def run(workflow):
            wid = workflow["workflow_id"]
            audit_file = f"b2_{wid}_audit.json"
            candidate_file = f"b2_{wid}.json"
            options = {}
            historical = read_json(source / audit_file)
            write_json(dest / "historical" / audit_file, historical)
            copyfile(source / candidate_file, dest / "historical" / candidate_file)
            frozen = historical["rounds"][0]
            if replay:
                if not (dest / candidate_file).exists():
                    options["previous"] = _enrich(_validate_final(frozen["candidate"], wid), wid)
                options["probe_client"] = FrozenReplies(_resolve_probe_client(client, None, None), frozen)
            result = None
            failure = None
            try:
                result = await run_b2_workflow(client, b1, workflow, **options)
            except QualityFailure as exc:
                failure = str(exc)
            receipt = read_json(dest / audit_file)
            if result is not None:
                require(validate_b2_workflow(read_json(dest / candidate_file)) == result, "approval mismatch")
            else:
                write_json(dest / "rejected" / candidate_file, receipt["rounds"][-1]["candidate"])
            if replay:
                for key in ("candidate", "probe_replies"):
                    require(receipt["rounds"][0][key] == frozen[key], f"changed frozen {key}")
            metrics = workflow_metrics(receipt, result)
            metrics.update(workflow_id=wid, failure=failure, frozen_replies=len(frozen["probe_replies"]) if replay else 0,
                           historical_preferences=len(read_json(source / candidate_file)["dimensions"]),
                           historical_reviews=len(historical["rounds"]))
            if replay:
                for name, first in (("historical", frozen), ("replay", receipt["rounds"][0])):
                    findings = first["audit"]["dimension_findings"]
                    metrics[f"{name}_initial_hits"] = [f["hit_queries"] for f in findings]
                    metrics[f"{name}_initial_earlier"] = [f["earlier_status"] for f in findings]
            print(dest.name, wid, json.dumps(metrics), flush=True)
            return metrics

        results = await asyncio.gather(*(run(w) for w in b1["workflows"]), return_exceptions=True)
        for row in results:
            if isinstance(row, BaseException):
                raise row
        return dict(source=str(source), mode="replay" if replay else "generate", workflows=results)


async def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    workspace = args.env_file.parent / "workspace"
    load_dotenv(args.env_file, override=True)
    generation = workspace / "l1-tier3-holdout-2p-20261209"
    published, = read_json(generation / "batch_summary.json")["published_user_ids"]
    replay, = (workspace / "l1-forward-only-20261211/t89-restored-standards").glob("*/personas/*/b1_workflows.json")
    summary = dict(model=args.model)
    try:
        cases = await asyncio.gather(
            run_case(generation / "personas" / published.removeprefix("p"), out, args.model, replay=False),
            run_case(replay.parent, out, args.model, replay=True),
            return_exceptions=True,
        )
        summary["cases"] = [case for case in cases if isinstance(case, dict)]
        for case in cases:
            if isinstance(case, BaseException):
                raise case
        rows = [workflow for case in cases for workflow in case["workflows"]]
        summary.update(workflows=len(rows), **{key: sum(r[key] for r in rows) for key in (
            "approved", "contradictory_passes", "contradictory_dimension_passes",
            "approved_earlier", "dropped_earlier", "cleared_at_approval",
            "edits", "reviews", "probe_queries", "probe_cache_hits", "frozen_replies",
            "initial_preferences", "approved_preferences",
        )})
        require(not summary["contradictory_passes"], "contradictory approval")
        require(not summary["contradictory_dimension_passes"], "dimension passed with hit queries")
        require(summary["edits"] > 0, "no edits exercised")
    except BaseException as exc:
        summary["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        paths = sorted(out.glob("p*/**/api_metrics.jsonl"))
        write_text(out / "api_metrics.jsonl", "".join(p.read_text(encoding="utf-8") for p in paths))
        summary["usage"] = summarize_api_metrics([("b2", out / "api_metrics.jsonl")])
        write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("cases", "usage")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
