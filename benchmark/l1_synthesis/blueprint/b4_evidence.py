from copy import copy
from hashlib import sha256
import json
from pathlib import Path

from benchmark.data import read_json, require, write_json
from eval.prompts import RUBRIC_CHECK_PROMPT

from .b4_calibration import (
    competing_input, competing_preferences, focused_reply_input, rule_input, superseded_item, swapped_grading_inputs,
)
from .b4_calibration_prompts import (
    CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT, CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT,
    CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT, COMPETING_PREFERENCES, FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT,
)
from .b4_grading import build_eval_rubric_items, regrade_changed_items
from .common import gather_limited, is_text, retry_incomplete
from .contracts import CalibrationEvidence, ProbeEvidence, SessionRecord, SessionSpec, SwappedCheck
from .probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT


def _checkpoint(directory, name, client, system, inputs):
    request = dict(model=client.model, effort=client.effort, max_tokens=client.max_tokens, system=system, inputs=inputs)
    digest = sha256(json.dumps(request, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return directory / f"{name}-{digest}.json"


async def _grade(judge, label, directory, name, spec, record, reply, targets, retries):
    prompt = record["prompt"]["initial_prompt"]
    context = dict(phase=spec["phase"], session_kind=spec["session_kind"], initial_prompt=prompt,
                   reply=reply, active_facts=spec["active_facts"])
    path = _checkpoint(directory, name + "-grade", judge, RUBRIC_CHECK_PROMPT, context)
    previous = read_json(path) if path.exists() else dict(rubric_items=[], item_checks={})
    items = build_eval_rubric_items(spec, record["rubric"])
    checks = await regrade_changed_items(
        judge, label, spec, record, reply, previous_items=previous["rubric_items"],
        previous_checks=previous["item_checks"], target_item_ids=targets, max_validation_retries=retries,
    )
    result = dict(rubric_items=items, item_checks=checks)
    if previous != result:
        write_json(path, result)
    return result


async def probe_reply(client, *, directory, name, label, system, inputs, retries):
    text = inputs["initial_prompt"] if name == "zero_memory" else json.dumps(inputs, ensure_ascii=False)
    path = _checkpoint(directory, name, client, system, text)
    attempts = 0

    async def ask():
        nonlocal attempts
        attempts += 1
        return await client.ask_text(f"{label}-reply", system, text, cache=False)

    if path.exists():
        reply = read_json(path)["reply"]
        require(is_text(reply), f"{label}: empty saved reply")
    else:
        reply = await retry_incomplete(ask, max_validation_retries=retries, label=label)
        write_json(path, dict(inputs=inputs, reply=reply))
    return reply, attempts


async def _probe(client, judge, *, spec, record, directory, name, label, system, inputs, targets, retries):
    reply, attempts = await probe_reply(
        client, directory=directory, name=name, label=label, system=system, inputs=inputs, retries=retries,
    )
    grade = await _grade(judge, f"{label}-grade", directory, name, spec, record, reply, targets, retries)
    return ProbeEvidence(inputs=inputs, reply=reply, **grade), attempts


async def zero_memory_probe(noskill, judge, spec, record, directory, *, targets=(), max_validation_retries=3):
    if noskill.effort != "low":
        noskill = copy(noskill)
        noskill.effort = "low"
    return await _probe(
        noskill, judge, spec=spec, record=record, directory=directory, name="zero_memory",
        label=f"noskill-t1-{spec['session_id']}", system=NOSKILL_TURN1_SYSTEM_PROMPT,
        inputs=dict(initial_prompt=record["prompt"]["initial_prompt"]), targets=targets, retries=max_validation_retries,
    )


async def focused_probe(client, judge, spec, specs, records, directory, *, targets=(), max_validation_retries=3):
    sid = spec["session_id"]
    evidence, _ = await _probe(
        client, judge, spec=spec, record=records[sid], directory=directory, name="focused",
        label=f"repair-{sid}-focused", system=FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT,
        inputs=focused_reply_input(spec, specs, records), targets=targets, retries=max_validation_retries,
    )
    return evidence


async def run_contrasts(client, judge, spec, record, directory, *, regrade, max_validation_retries):
    label = f"repair-{spec['session_id']}-calibration"
    replaced = superseded_item(spec)
    inputs = competing_input(spec, record)
    path = _checkpoint(directory, "alternatives", client, COMPETING_PREFERENCES, inputs)
    if path.exists():
        alternatives = read_json(path)["alternatives"]
    else:
        alternatives = await competing_preferences(client, f"{label}-alternatives", inputs, max_validation_retries)
        write_json(path, dict(inputs=inputs, alternatives=alternatives))

    async def answer(name, system, payload):
        probe, _ = await _probe(
            client, judge, spec=spec, record=record, directory=directory, name=name, label=f"{label}-{name}",
            system=system, inputs=payload, targets=regrade.get(name, ()), retries=max_validation_retries,
        )
        return probe

    positive = await answer("positive", CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT, rule_input(spec, record))
    negative = await answer("negative", CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT, dict(
        initial_prompt=inputs["initial_prompt"], active_preferences=alternatives,
    ))
    superseded = None
    if replaced:
        superseded = await answer("superseded", CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT,
                                  rule_input(spec, record, superseded=True))

    reverse_spec, reverse_record = swapped_grading_inputs(spec, record, alternatives)

    async def swap(name, probe):
        key = f"swapped_{name}"
        return await _grade(
            judge, f"{label}-{key}", directory, key, reverse_spec, reverse_record, probe["reply"],
            regrade.get(key, ()), max_validation_retries,
        )

    pos = await swap("positive", positive)
    neg = await swap("negative", negative)
    swapped = SwappedCheck(rubric_items=pos["rubric_items"], positive_checks=pos["item_checks"],
                           negative_checks=neg["item_checks"])
    return dict(positive=positive, negative=negative, swapped=swapped, superseded=superseded)


async def run_session_evidence(
    noskill_client, client, judge_client, spec: SessionSpec, records: dict[str, SessionRecord], *,
    specs: list[SessionSpec], out_dir: Path, focused_only=False, regrade: dict[str, set[str]] | None = None,
    max_validation_retries: int = 3,
) -> ProbeEvidence | CalibrationEvidence:
    """Use a dedicated evidence directory. Regrade maps probe names to misread item IDs.

    Bind the clients, specs and out_dir for the empirical repair refresh callback.
    After a teaching edit, focused_only returns just the new focused probe.
    """
    sid = spec["session_id"]
    record = records[sid]
    directory = out_dir / "cache" / spec["public_session_id"]
    regrade = regrade or {}
    if focused_only:
        require(spec["phase"] == "terminal" and regrade.keys() <= {"focused"}, "expected a focused terminal refresh")
        return await focused_probe(
            client, judge_client, spec, specs, records, directory, targets=regrade.get("focused", ()),
            max_validation_retries=max_validation_retries,
        )
    names = {"zero_memory"}
    if spec["phase"] == "terminal":
        names.update(("focused", "positive", "negative", "swapped_positive", "swapped_negative"))
        if superseded_item(spec):
            names.add("superseded")
    require(regrade.keys() <= names, f"{sid}: unknown regrade probe")
    zero, _ = await zero_memory_probe(
        noskill_client, judge_client, spec, record, directory, targets=regrade.get("zero_memory", ()),
        max_validation_retries=max_validation_retries,
    )
    evidence = zero
    if spec["phase"] == "terminal":
        focused = await focused_probe(
            client, judge_client, spec, specs, records, directory, targets=regrade.get("focused", ()),
            max_validation_retries=max_validation_retries,
        )
        contrasts = await run_contrasts(
            client, judge_client, spec, record, directory, regrade=regrade,
            max_validation_retries=max_validation_retries,
        )
        evidence = CalibrationEvidence(session_id=sid, zero_memory=zero, focused=focused, **contrasts)
    write_json(out_dir / "sessions" / f"{sid}.json", evidence)
    return evidence


async def collect_evidence(
    noskill_client, client, judge_client, *, specs, records, out_dir, session_ids=None,
    session_concurrency=16, max_validation_retries=3,
):
    selected = [s for s in specs if session_ids is None or s["session_id"] in session_ids]
    require(selected and (session_ids is None or session_ids == {s["session_id"] for s in selected}),
            "empty or unknown evidence selection")

    async def run(spec):
        evidence = await run_session_evidence(
            noskill_client, client, judge_client, spec=spec, specs=specs, records=records,
            out_dir=out_dir, max_validation_retries=max_validation_retries,
        )
        return spec["session_id"], evidence

    return dict(await gather_limited(selected, run, session_concurrency))
