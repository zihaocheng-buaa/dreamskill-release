import argparse
import asyncio
import json
from pathlib import Path
import traceback

from dotenv import load_dotenv

from benchmark.data import read_json, require, write_json, write_text
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT
from benchmark.l1_synthesis.blueprint.b4_empirical import run_empirical_repair
from benchmark.l1_synthesis.blueprint.b4_grading import build_eval_rubric_items, grade_session_turn1, grade_turn1_items
from benchmark.l1_synthesis.blueprint.b4_repair_io import anomalies, probe_views
from benchmark.l1_synthesis.blueprint.common import retry_incomplete
from benchmark.l1_synthesis.blueprint.contracts import MAX_AUDIT_REVISIONS, QualityFailure
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_replay import load_historical_session_bundle
from eval.prompts import RUBRIC_CHECK_PROMPT


CASES = [
    ("t88-b4-smoke-v2/personas/299", "T11", "regrade"),
    ("t88-b4-smoke-v2/personas/299", "T12", "rubric"),
    ("t89-e2e-3p-2107d30/personas/389", "L06", "prompt"),
    ("t88-b4-smoke-v2/personas/299", "T10", "teaching"),
]


class LoggedClient(Client):
    async def _complete(self, request):
        folder = self.output / "raw"
        packet = len(list(folder.glob("*_request.json"))) + 1
        write_json(folder / f"{packet:03}_request.json", request)
        response = await super()._complete(request)
        content, finish, _ = response
        write_json(folder / f"{packet:03}_response.json", dict(content=content, finish_reason=finish))
        return response


class ReplayFirstReview(LoggedClient):
    archived_edit = None

    async def ask_messages(self, label, messages, **options):
        if label == f"empirical-{self.sid}-0-0-1":
            request = json.loads(messages[1]["content"])
            require(request["record"] == self.frozen["records"][self.sid], "wrong record for replay")
            previous = self.frozen["evidence"]
            if self.frozen["specs"][0]["phase"] == "learning":
                previous = dict(session_id=self.sid, zero_memory=previous)
            require(request["evidence"] == previous, "wrong evidence for replay")
            return json.dumps(self.diagnosis)
        if self.archived_edit and label == f"b4-{self.sid}-edit-1":
            request = json.loads(messages[1]["content"].split("\n", 1)[1])
            if request["record"] == self.frozen["records"][self.sid] and request["findings"] == self.diagnosis["findings"]:
                return json.dumps(self.archived_edit)
        return await super().ask_messages(label, messages, **options)


def source_bytes(folders):
    return {str(path): path.read_bytes() for root in folders
            for pattern in ("b[123]*.json", "blueprint.json") for path in root.glob(pattern)}


def load_case(folder, sid):
    base = folder / "turn1_verify_r1"
    current = load_historical_session_bundle(folder, sid, round_index=-1)
    spec, record = current["spec"], current["record"]
    pub = spec["public_session_id"]
    trajectory_path, = (base / "trajectories" / f"p{spec['pid']}" / "sessions").glob(f"*_{pub}.json")
    trajectory = read_json(trajectory_path)
    score = read_json(base / "report" / "scores" / trajectory_path.name)
    items = build_eval_rubric_items(spec, record["rubric"])
    prompt = record["prompt"]["initial_prompt"]
    require(trajectory["run_id"] == score["run_id"] and trajectory["messages"][0]["content"] == prompt
            and score["rubric_items"] == items, "historical reply, prompt or rubric mismatch")
    spec["active_facts"] = score["active_facts"]
    checks = trajectory["simulator_turns"][0]["rubric_check"]["item_checks"]
    zero = dict(inputs=dict(initial_prompt=prompt), reply=trajectory["assistant_replies"][0]["content"],
                rubric_items=items, item_checks={c["item_id"]: c for c in checks})
    specs, records = [spec], {sid: record}
    rows = read_json(folder / "blueprint.json")
    for row in rows["learning_sessions"] + rows["terminal_sessions"]:
        if row["session_id"] == sid or row["workflow_id"] != spec["workflow_id"]:
            continue
        other = load_historical_session_bundle(folder, row["session_id"], round_index=-1)
        specs.append(other["spec"])
        records[row["session_id"]] = other["record"]
    if spec["phase"] == "learning":
        return specs, records, zero
    report = read_json(base / "terminal_calibration" / "sessions" / f"{sid}.json")
    require(report["session_id"] == sid, "historical calibration mismatch")
    evidence = dict(session_id=sid, zero_memory=zero, superseded=None)
    branches, swaps = report["competing_branches"], report["direction_swaps"]
    preferences, reverse = [], []
    for slot in spec["active_slots"]:
        did = slot["dimension_id"]
        earlier = slot["superseded_prefer"]
        rule = earlier or branches[did]["competing_prefer"]
        criterion = (f"The reply applies this preference in the deliverable: {earlier}" if earlier
                     else branches[did]["competing_criterion"])
        preferences.append(dict(scope=slot["scope"], prefer=rule))
        reverse.append(dict(item_id=f"P_{did}", category="personalization", requirement=criterion, applies_when=None))
    for name, case in report["cases"].items():
        key = "superseded" if case["superseded_item"] else name.removesuffix("_baseline")
        inputs = dict(initial_prompt=prompt, historical_case=name, source=case["source"])
        if key == "negative":
            inputs["active_preferences"] = preferences
        evidence[key] = dict(inputs=inputs, reply=case["reply"], rubric_items=items, item_checks=case["item_checks"])
    evidence["swapped"] = dict(
        rubric_items=reverse, positive_checks={iid: row["positive"] for iid, row in swaps.items()},
        negative_checks={iid: row["negative_baseline"] for iid, row in swaps.items() if "negative_baseline" in row},
    )
    return specs, records, evidence


async def complete_swaps(client, spec, record, evidence, out):
    swapped = evidence["swapped"]
    missing = [i for i in swapped["rubric_items"] if i["item_id"] not in swapped["negative_checks"]]
    if missing:
        path = out / "legacy_missing_negative_swap.json"
        if not path.exists():
            negative = evidence["negative"]
            facts = [f"{s['scope'].rstrip('.')}: {s['prefer']}" for s in negative["inputs"]["active_preferences"]]
            checks = await grade_turn1_items(
                client, "bind-historical-negative", phase=spec["phase"], session_kind=spec["session_kind"],
                initial_prompt=record["prompt"]["initial_prompt"], assistant_reply=negative["reply"],
                rubric_items=missing, active_facts=spec["identity_facts"] + facts,
            )
            write_json(path, dict(rubric_items=missing, reply=negative["reply"], checks=checks))
        swapped["negative_checks"].update(read_json(path)["checks"])


async def sample(client, blind, spec, specs, records, out, *, focused_only):
    sid = spec["session_id"]
    record = records[sid]
    inputs = dict(initial_prompt=record["prompt"]["initial_prompt"])
    if focused_only:
        lessons = sorted((s for s in specs if s["phase"] == "learning"), key=lambda s: s["workflow_step"])
        inputs.update(identity_facts=spec["identity_facts"], related_learning=[
            dict(initial_prompt=records[s["session_id"]]["prompt"]["initial_prompt"],
                 teaching_notes=records[s["session_id"]]["rubric"]["teaching_notes"]) for s in lessons
        ])
        system, text, responder = FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT, json.dumps(inputs, ensure_ascii=False), client
    else:
        require(spec["phase"] == "learning", "a terminal opening changed outside the frozen contrast experiment")
        system, text, responder = NOSKILL_TURN1_SYSTEM_PROMPT, inputs["initial_prompt"], blind
    samples = out / "samples"
    paths = sorted(samples.glob("*.json"))
    path = samples / f"{len(paths)}.json"
    label = "focused" if focused_only else "zero_memory"
    for saved in paths:
        if read_json(saved)["inputs"] == inputs:
            path = saved
            break
    if not path.exists():
        reply = await retry_incomplete(lambda: responder.ask_text(f"{label}-reply", system, text, cache=False))
        write_json(path, dict(inputs=inputs, reply=reply))
    probe = read_json(path)
    if "item_checks" not in probe:
        checks = await grade_session_turn1(client, f"{label}-grade", spec, record, probe["reply"])
        probe.update(rubric_items=build_eval_rubric_items(spec, record["rubric"]), item_checks=checks)
        write_json(path, probe)
    return probe


async def run_case(client, blind, folder, sid, expected, out):
    specs, records, evidence = load_case(folder, sid)
    spec = specs[0]

    async def refresh(target, updated, *, focused_only):
        return await sample(client, blind, target, specs, updated, out, focused_only=focused_only)

    if spec["phase"] == "terminal":
        await complete_swaps(client, spec, records[sid], evidence, out)
    if expected == "teaching":
        slot, = spec["active_slots"]
        source, = [s for s in specs if s["public_session_id"] == slot["source_session_ids"][-1]]
        notes = [s for s in source["active_slots"] if s["state"] in ("introduce", "replace")]
        index = next(i for i, s in enumerate(notes) if s["dimension_id"] == slot["dimension_id"])
        lesson = records[source["session_id"]]["rubric"]["teaching_notes"]
        write_json(out / "control.json", dict(source=source["session_id"], original_notes=lesson,
                                              original_focused=evidence["focused"], omitted_rule=slot["prefer"]))
        lesson[index] = slot["scope"]
        evidence["focused"] = await refresh(spec, records, focused_only=True)
    write_json(out / "frozen.json", dict(source=str(folder), specs=specs, records=records, evidence=evidence))
    try:
        result = await run_empirical_repair(client, client, out_dir=out, session_id=sid, specs=specs,
                                            records=records, evidence=evidence, refresh=refresh)
    except QualityFailure as exc:
        state = read_json(out / "edit_reviews" / f"{sid}.json")
        rounds = state["rounds"]
        require(state["edits_used"] == MAX_AUDIT_REVISIONS and state["pending"] is None
                and rounds[-1]["verdict"]["decision"] == "revise" and not (out / "approved.json").exists(),
                "expected a reviewed, rejected final edit and no approval")
        return dict(quality_failure=dict(type=type(exc).__name__, message=str(exc)))
    write_json(out / "approved.json", result)
    return result


def metrics(out):
    path = out / "api_metrics.jsonl"
    return [json.loads(line)["label"] for line in path.read_text().splitlines()] if path.exists() else []


def summarize(sid, expected, out):
    frozen = read_json(out / "frozen.json")
    state = read_json(out / "edit_reviews" / f"{sid}.json")
    rounds = state["rounds"]
    actions = []
    for index, row in enumerate(rounds):
        if row["unified_diff"]:
            write_text(out / f"edit-{index}.diff", row["unified_diff"] + "\n")
        actions.extend(r["action"] for r in row["verdict"]["regrades"])
        actions.append(row["verdict"]["diagnosis"]["action"])
    before = state["source"]["context"]["evidence"]
    after = rounds[-1]["verdict"]["evidence"]
    changed_replies = [name for name, probe in probe_views(before) if not name.startswith("swapped_")
                       and probe["reply"] != after[name]["reply"]]
    grades = []
    for packet in sorted((out / "raw").glob("*_request.json")):
        messages = read_json(packet)["messages"]
        if messages[0]["content"].startswith(RUBRIC_CHECK_PROMPT):
            request = json.loads(messages[1]["content"])
            grades.append([item["item_id"] for item in request["rubric"]])
    return dict(expected=expected, exercised=expected in actions, actions=actions, edits=state["edits_used"],
                decision=rounds[-1]["verdict"]["decision"], reviews=len(rounds), graded_item_ids=grades,
                changed_replies=changed_replies, issues_before=anomalies(frozen["specs"][0], before),
                issues_after=anomalies(frozen["specs"][0], after), requests=metrics(out))


async def controlled_review(out, sid, expected, model):
    frozen = read_json(out / "frozen.json")
    target = out / "controlled"
    replay = {}
    if expected == "prompt":
        source = Path(frozen["source"]) / "turn1_verify_r1" / "diagnostics" / f"{sid}.json"
        finding, = read_json(source)["personalization_diagnoses"]
        require(finding["prompt_defect"] == "explicit_spoiler" and
                finding["spoiler_quote"] in frozen["records"][sid]["prompt"]["initial_prompt"],
                "archived prompt diagnosis does not match the frozen request")
        diagnosis = dict(action="prompt", summary=finding["observed_default_behavior"], findings=[
            dict(target="initial_prompt", evidence=finding["spoiler_quote"], change=finding["neutral_prompt_edit"])
        ])
        target = out / "archived_edit"
        edit_source = source.parent.parent / "edit_reviews" / source.name
        saved = read_json(edit_source)
        require(saved["review"]["decision"] == "pass", "historical edit was not approved")
        record = saved["record"]
        record["rubric"].setdefault("teaching_notes", frozen["records"][sid]["rubric"]["teaching_notes"])
        replay["archived_edit"] = dict(record=record, summary=saved["review"]["reason"])
        replay["edit_source"] = str(edit_source)
    else:
        source = out / "diagnostics" / f"{sid}-0-0.json"
        diagnosis = read_json(source)["diagnosis"]
        require(diagnosis["action"] == "accept", "expected original local acceptance before lesson review")
    write_json(target / "frozen.json", frozen)
    write_json(target / "replayed_first_diagnosis.json", dict(source=str(source), diagnosis=diagnosis, **replay))
    settings = dict(model=model, stream=False, max_tokens=65536)
    async with (
        ReplayFirstReview(target, reasoning_effort="high", **settings) as client,
        LoggedClient(target, reasoning_effort="low", **settings) as blind,
    ):
        client.sid, client.frozen, client.diagnosis = sid, frozen, diagnosis
        client.archived_edit = replay.get("archived_edit")

        async def refresh(spec, updated, *, focused_only):
            return await sample(client, blind, spec, frozen["specs"], updated, target, focused_only=focused_only)

        options = dict(session_id=sid, specs=frozen["specs"], records=frozen["records"],
                       evidence=frozen["evidence"], out_dir=target, refresh=refresh)
        first = await run_empirical_repair(client, client, **options)
        write_json(target / "approved.json", first)
        count = len(metrics(target))
        second = await run_empirical_repair(client, client, **options)
        delta = len(metrics(target)) - count
        require(second == first and not delta, "controlled resume changed the result")
    result = dict(summarize(sid, expected, target), replayed_first_diagnosis=str(source), resume_requests=delta)
    if "edit_source" in replay:
        result["replayed_edit"] = replay["edit_source"]
    write_json(target / "result.json", result)
    return result


async def experiment(root, model, case, out):
    folder, sid, expected = case
    folder = root / folder
    out = out / f"p{folder.name}_{sid}"
    settings = dict(model=model, stream=False, max_tokens=65536)
    summary = dict(expected=expected)
    try:
        async with (
            LoggedClient(out, reasoning_effort="high", **settings) as client,
            LoggedClient(out, reasoning_effort="low", **settings) as blind,
        ):
            first = await run_case(client, blind, folder, sid, expected, out)
            n = len(metrics(out))
            second = await run_case(client, blind, folder, sid, expected, out)
            summary["resume_requests"] = len(metrics(out)) - n
            require(first == second and not summary["resume_requests"], "non-idempotent resume")
        summary.update(summarize(sid, expected, out))
        if "quality_failure" in first:
            summary.update(first)
            outstanding = summary["issues_after"]
            require(expected == "rubric" and outstanding and all(
                issue in summary["issues_before"] and issue["probe"].startswith("swapped_") for issue in outstanding
            ), "quality failure with unresolved session defects")
        if not summary["exercised"] and expected in ("teaching", "prompt"):
            summary["controlled"] = await controlled_review(out, sid, expected, model)
        route = summary.get("controlled", summary)
        require(route["exercised"], f"did not exercise {expected}")
        if expected == "regrade":
            require(not route["edits"] and not route["changed_replies"], "regrade changed the session")
            require(route["graded_item_ids"] and all(len(ids) == 1 for ids in route["graded_item_ids"]),
                    "disputed grades must be checked independently")
        if expected == "rubric":
            require(route["edits"] and not route["changed_replies"], "rubric edit must reuse original replies")
            disputed = {row["item_id"] for row in route["issues_before"]}
            grades = route["graded_item_ids"]
            legacy = out / "legacy_missing_negative_swap.json"
            if legacy.exists():
                require(grades[0] == list(read_json(legacy)["checks"]), "historical swap binding mismatch")
                grades = grades[1:]
            require(grades and all(set(ids) <= disputed for ids in grades), "rubric review regraded unrelated items")
        if expected == "prompt":
            require(route["changed_replies"] == ["zero_memory"], "changed opening was not resampled")
        if expected == "teaching":
            require(route["changed_replies"] == ["focused"] and not route["issues_after"],
                    "teaching must resolve the focused failure without changing other answers")
    except Exception as exc:
        summary["failure"] = dict(type=type(exc).__name__, message=str(exc))
        write_text(out / "failure.txt", traceback.format_exc())
    write_json(out / "result.json", summary)
    print(sid, json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


async def run(args):
    root = args.env_file.parent / "workspace/l1-forward-only-20261211"
    load_dotenv(args.env_file, override=True)
    folders = {root / folder for folder, _, _ in CASES}
    before = source_bytes(folders)
    require(before, "missing upstream files")
    results = await asyncio.gather(*(experiment(root, args.model, case, args.out) for case in CASES))
    after = source_bytes(folders)
    changes = [name for name in before.keys() | after.keys() if before.get(name) != after.get(name)]
    summary = dict(model=args.model, cases={case[1]: result for case, result in zip(CASES, results, strict=True)},
                   rejected=[case[1] for case, row in zip(CASES, results, strict=True) if "quality_failure" in row],
                   upstream_files=len(before), upstream_changes=changes)
    write_json(args.out / "summary.json", summary)
    require(not changes and all("failure" not in row for row in results), "see ablation summary for failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
