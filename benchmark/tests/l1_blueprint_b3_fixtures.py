import asyncio
from copy import deepcopy

from benchmark.l1_synthesis.blueprint import run_b1
from benchmark.l1_synthesis.blueprint.b3_audit import review_workflow
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.contracts import compile_dimension_states, validate_b2_workflow
from benchmark.l1_synthesis.blueprint.prompts import CLUSTER_WORKFLOWS, EXTRACT_SEEDS
from benchmark.tests.l1_blueprint_fixtures import B3_PASS, OfflineClient, _b1, _cluster, _seed, _terminal, _timeline
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l1_blueprint_replay import make_spec97_b2_workflow, make_spec97_b3_outlines


def frozen_b2(wid="W1", *, replace=True):
    raw = make_spec97_b2_workflow(replace=replace)
    dimensions = [dict(dim, dimension_id=f"{wid}_{i}", index=i) for i, dim in enumerate(raw["preferences"], 1)]
    return validate_b2_workflow(dict(workflow_id=wid, dimensions=dimensions, queries=raw["queries"]))


def review(client, *, retries=0, outlines=None, **kwargs):
    b1 = _b1()
    return asyncio.run(review_workflow(
        client, b1, b1["workflows"][0], frozen_b2(), audit_client=client,
        max_validation_retries=retries, outlines=outlines, **kwargs,
    ))


def audit_client(path, *, plans=(B3_PASS,), sessions=None, global_edits=(), local_edits=(), outlines=None):
    learning, terminal = outlines or make_spec97_b3_outlines()
    return OfflineRepairClient(path, {
        WORKFLOW_TIMELINE: [learning], WORKFLOW_TERMINAL: [terminal],
        AUDIT_B3_WORKFLOW: plans, AUDIT_B3_SESSION: sessions or (lambda *_: B3_PASS),
        EDIT_B3_OUTLINES: global_edits, EDIT_B3_SESSION: local_edits,
    })


def plan_edit(learning, terminal, phase, step, **values):
    updated = deepcopy(dict(learning=learning, terminal=terminal, summary="Update the request."))
    updated[phase]["sessions"][step - 1].update(values)
    return updated


def session_edit(row, **values):
    return {**dict(query=row["query"], materials=row["materials"], summary="Repair."), **values}


def frozen_b4_inputs(path, raw, final_spec):
    """Reconstruct the pre-migration B4 fixture without invoking a B3 author."""
    b1 = asyncio.run(run_b1(OfflineClient(path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]}), raw))
    learning, terminal = _timeline()["sessions"], _terminal()["sessions"]
    dimensions = [dict(dim, dimension_id=f"W1_{i}") for i, dim in enumerate(final_spec["preferences"], 1)]
    b2 = dict(workflow_id="W1", dimensions=dimensions, queries=final_spec["queries"])
    earlier = learning[0]["dimensions"][0]["earlier_prefer"]
    defs = [dict(dim, index=i, earlier_prefer=earlier if i == 1 else None) for i, dim in enumerate(dimensions, 1)]

    def rows(items, prefix):
        for step, row in enumerate(items, 1):
            sid = f"{prefix}{step:02d}"
            dims = [dict(index=d["index"], state=d["state"]) for d in row["dimensions"]]
            teaches = any(d["state"] in {"introduce", "replace"} for d in dims)
            yield dict(row, dimensions=dims, session_id=sid, public_session_id=f"p{raw['pid']}_{sid}",
                       workflow_id="W1", workflow_step=step, session_kind="teach_or_evolve" if teaches else "reuse")

    bp = compile_dimension_states([dict(b2, dimensions=defs)], list(rows(learning, "L")), list(rows(terminal, "T")))
    for row, old in zip(bp["learning_sessions"] + bp["terminal_sessions"], learning + terminal, strict=True):
        for slot, source in zip(row["dimensions"], old["dimensions"], strict=True):
            slot.update(source)
    return dict(bp, b1=b1, b2=[dict(b2, dimensions=defs)], pid=raw["pid"])
