"""First-turn measurements identify opportunities for local feedback, not observed corrections."""

import json

from eval._client import structured_system_prompt
from eval.prompts import L2_RUBRIC_CHECK_PROMPT
from eval.simulator import RubricCheckDecision, _rubric_check_payload, validate_rubric_check
from eval.types import Message

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b4_evidence import _checkpoint, probe_reply
from benchmark.l1_synthesis.blueprint.b4_publish import session_dataset_rows
from benchmark.l1_synthesis.blueprint.common import checked_messages
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT


_RUBRIC_PROMPT = structured_system_prompt(
    L2_RUBRIC_CHECK_PROMPT, {"json_schema": {"schema": RubricCheckDecision.model_json_schema()}},
)


async def l2_probe(noskill, judge, spec, record, directory, retries):
    public, card, rubric = session_dataset_rows(spec, record)
    label = f"noskill-t1-{spec['session_id']}"
    reply, attempts = await probe_reply(
        noskill, directory=directory, name="zero_memory", label=label, system=NOSKILL_TURN1_SYSTEM_PROMPT,
        inputs=dict(initial_prompt=public.initial_prompt), retries=retries,
    )
    messages = [
        Message(message_id=f"{public.session_id}:u0", role="user", content=public.initial_prompt),
        Message(message_id=f"{public.session_id}:a0", role="assistant", content=reply),
    ]
    payload = _rubric_check_payload(public, card, rubric, messages, turn_index=1, max_turns=1, level=2)

    def validate(value):
        decision = RubricCheckDecision.model_validate(value)
        validate_rubric_check(decision, rubric, card, phase=public.phase, level=2, pub_session=public, messages=messages)
        return decision.model_dump()

    path = _checkpoint(directory, "l2-grade", judge, _RUBRIC_PROMPT, payload)
    if path.exists():
        decision = validate(read_json(path))
    else:
        wire = [
            {"role": "system", "content": _RUBRIC_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        decision = await checked_messages(judge, f"{label}-grade", wire, validate, retries, grading=True)
        write_json(path, decision)
    return reply, attempts, payload["rubric"], decision


def independent_sources(blueprint):
    """Map each rule to its introduction and material-disjoint reuse opportunities."""
    learning = {s["session_id"]: s for s in blueprint["learning_sessions"]}
    candidates = {}
    for did, dimension in blueprint["dimension_ledger"].items():
        intro = learning[dimension["introduced_in"]]
        ancestry = set(intro["material_ancestors"])
        candidates[did] = [intro["public_session_id"], *(
            learning[sid]["public_session_id"] for sid in dimension["reused_in"]
            if ancestry.isdisjoint(learning[sid]["material_ancestors"])
        )]
    return candidates


def learning_diagnostics(blueprint, specs, checks_by_sid):
    coverage = {d["dimension_id"]: dict(workflow_id=wf["workflow_id"], multi_preference=len(wf["dimensions"]) >= 2,
                                       learning=[], terminal=[])
                for wf in blueprint["b2"] for d in wf["dimensions"]}
    checks, task_failures = {}, {}
    for spec in specs:
        sid = spec["public_session_id"]
        for slot in spec["inactive_slots"]:
            coverage[slot["dimension_id"]][spec["phase"]].append(sid)
        if spec["phase"] == "learning":
            checks[sid] = checks_by_sid[spec["session_id"]]
            task_failures[sid] = [c for key, c in checks[sid].items() if key.startswith("T") and c["status"] == "fail"]

    opportunities, minimal, missing = {}, {}, {}
    independent = independent_sources(blueprint)
    for did, candidates in independent.items():
        intro = candidates[0]
        missed = [sid for sid in candidates if not task_failures[sid] and checks[sid][f"P_{did}"]["status"] == "fail"]
        opportunities[did] = missed
        if intro in missed and len(missed) >= 2:
            minimal[did] = missed[:2]
        else:
            missing[did] = dict(
                failed_task_items={sid: task_failures[sid] for sid in candidates if task_failures[sid]},
                blind_hit_sessions=[sid for sid in candidates if checks[sid][f"P_{did}"]["status"] == "pass"],
            )
    support = dict(independent_source_sids=independent, task_passed_missed_sids=opportunities,
                   minimal_evidence_sids=minimal, missing_dimensions=list(missing), missing_details=missing)
    return dict(inactive_scope_coverage=coverage, support_0_of_2=support)
