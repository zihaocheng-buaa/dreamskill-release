import json
from functools import partial

from benchmark.data import read_json, require, write_json

from .b4_audit_io import effective_preferences
from .b4_grading import build_eval_rubric_items, regrade_changed_items
from .b4_repair_io import anomalies, probe_views, teaching_sources, validate_session_diagnosis
from .b4_repair_prompts import DIAGNOSE_SESSION, VERIFY_LESSON
from .common import ask_checked


async def _rescore(judge_client, spec, record, probe, *, path, targets, retries):
    if path.exists():
        return read_json(path)
    checks = await regrade_changed_items(
        judge_client, path.stem, spec, record, probe["reply"], previous_items=probe["rubric_items"],
        previous_checks=probe["item_checks"], target_item_ids=targets, max_validation_retries=retries,
    )
    write_json(path, checks)
    return checks


async def update_rubric_scores(judge_client, spec, record, evidence, prefix, retries):
    items = build_eval_rubric_items(spec, record["rubric"])
    if items == evidence["zero_memory"]["rubric_items"]:
        return
    for name, probe in probe_views(evidence):
        if name.startswith("swapped_"):
            continue
        checks = await _rescore(judge_client, spec, record, probe, path=prefix.with_name(f"{prefix.name}-{name}.json"),
                                targets=[], retries=retries)
        probe.update(rubric_items=items, item_checks=checks)


async def _recheck_one(judge_client, spec, record, evidence, name, iid, path, retries):
    probe = dict(probe_views(evidence))[name]
    if name.startswith("swapped_"):
        criteria = {row["item_id"]: row["requirement"] for row in probe["rubric_items"]}
        items, facts = [], list(spec["identity_facts"])
        alternatives = evidence["negative"]["inputs"]["active_preferences"]
        for slot, alternative in zip(spec["active_slots"], alternatives, strict=True):
            did = slot["dimension_id"]
            items.append(dict(dimension_id=did, requirement=criteria[f"P_{did}"]))
            facts.append(f"{slot['scope'].strip().rstrip('.')}: {alternative['prefer']}")
        spec = dict(spec, active_facts=facts)
        record = dict(record, rubric=dict(task_items=[], personalization_items=items, teaching_notes=[]))
    checks = await _rescore(judge_client, spec, record, probe, path=path, targets=[iid], retries=retries)
    if name.startswith("swapped_"):
        evidence["swapped"][name.removeprefix("swapped_") + "_checks"] = checks
    else:
        evidence[name]["item_checks"] = checks
    return checks[iid]


def _review_material(spec, records, learning, sources, history, pending):
    previous = []
    for row in history:
        verdict = row["verdict"]
        previous.append(dict(diagnosis=verdict["diagnosis"], regrades=verdict["regrades"],
                             unified_diff=row["unified_diff"], editor=row.get("summary") or row.get("unresolved")))
    review = dict(previous=previous, unified_diff=pending["unified_diff"],
                  editor=pending.get("summary") or pending.get("unresolved"))
    source_ids = {source["session_id"] for source in sources.values()}
    if history and history[-1]["verdict"]["diagnosis"]["action"] == "teaching":
        source_ids.add(history[-1]["verdict"]["diagnosis"]["session_id"])
    review["learning_sources"] = [
        dict(session_id=source["session_id"], query=source.get("query"), materials=source.get("materials"),
             record=records[source["session_id"]])
        for source in learning if source["session_id"] in source_ids
    ]
    brief = {k: spec[k] for k in ("session_id", "phase", "session_kind", "query", "materials",
                                  "inactive_slots") if k in spec}
    brief["active_slots"] = effective_preferences(spec)
    review.update(spec=brief, record=records[spec["session_id"]], eligible_sources=sources)
    return review


async def _diagnose(client, path, prompt, material, validate, retries):
    if path.exists():
        saved = read_json(path)
        require(saved["input"] == material, "diagnostic evidence changed during resume")
        return validate(saved["diagnosis"])
    diagnosis = await ask_checked(client, f"empirical-{path.stem}", prompt,
                                  json.dumps(material, ensure_ascii=False), validate, retries)
    write_json(path, dict(input=material, diagnosis=diagnosis))
    return diagnosis


def _grade_inputs(evidence):
    return {(name, item["item_id"]): (probe["reply"], item)
            for name, probe in probe_views(evidence) for item in probe["rubric_items"]}


def _previous_rechecks(history, evidence):
    current = _grade_inputs(evidence)
    rechecked = set()
    for row in history:
        verdict = row["verdict"]
        previous = _grade_inputs(verdict["evidence"])
        for regrade in verdict["regrades"]:
            key = regrade["probe"], regrade["item_id"]
            if previous[key] == current.get(key):
                rechecked.add(key)
    return rechecked


async def review_round(judge_client, *, spec, learning, pending, history, evidence, out_dir, retries):
    sid = spec["session_id"]
    records = pending["candidate"]
    regrades = []
    rechecked = _previous_rechecks(history, evidence)
    while True:
        issues = anomalies(spec, evidence)
        if not issues and not ("summary" in pending or "unresolved" in pending or pending["unified_diff"]):
            diagnosis = dict(action="accept", summary="All observed checks match their expected direction.")
            break
        sources = teaching_sources(spec, evidence, learning)
        material = _review_material(spec, records, learning, sources, history, pending)
        material.update(issues=issues, regrades=regrades, evidence=evidence)
        validate = partial(validate_session_diagnosis, evidence=evidence, sources=sources, issues=issues,
                           rechecked=rechecked)
        label = f"{sid}-{len(history)}-{len(regrades)}"
        path = out_dir / "diagnostics" / f"{label}.json"
        diagnosis = await _diagnose(judge_client, path, DIAGNOSE_SESSION, material, validate, retries)
        if sources and diagnosis["action"] in ("accept", "teaching"):
            choices = []
            for slot in spec["active_slots"]:
                did = slot["dimension_id"]
                if did not in sources:
                    continue
                source = sources[did]
                record = records[source["session_id"]]
                choices.append(dict(dimension_id=did, session_id=source["session_id"],
                                    scope=slot["scope"], prefer=slot["prefer"],
                                    lesson=dict(initial_prompt=record["prompt"]["initial_prompt"],
                                                note=record["rubric"]["teaching_notes"][source["note_index"]])))
            observed = dict(choices=choices, initial_prompt=records[sid]["prompt"]["initial_prompt"])
            for name in ("focused", "positive"):
                observed[name] = {key: evidence[name][key] for key in ("reply", "item_checks")}

            def verify(value):
                require(validate(value)["action"] in ("teaching", "accept"), "expected a teaching verdict")
                return value

            lesson = await _diagnose(judge_client, path.with_stem(f"{label}-lesson"), VERIFY_LESSON,
                                     observed, verify, retries)
            if diagnosis["action"] == lesson["action"] == "accept" and diagnosis["summary"] != lesson["summary"]:
                diagnosis = dict(diagnosis, summary=f"{diagnosis['summary']}\n{lesson['summary']}")
            else:
                diagnosis = lesson
        if diagnosis["action"] != "regrade":
            break
        name, iid = diagnosis["probe"], diagnosis["item_id"]
        original = dict(probe_views(evidence))[name]["item_checks"][iid]
        revised = await _recheck_one(judge_client, spec, records[sid], evidence, name, iid,
                                     out_dir / "scores" / f"{label}-regrade.json", retries)
        regrades.append(dict(diagnosis, original=original, revised=revised))
        rechecked.add((name, iid))
    return dict(decision="pass" if diagnosis["action"] == "accept" else "revise", diagnosis=diagnosis,
                regrades=regrades, evidence=evidence)
