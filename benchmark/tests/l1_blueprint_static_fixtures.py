import asyncio

from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_flow import audit_sessions
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.contracts import compile_dimension_states
from benchmark.tests.l1_blueprint_fixtures import B4_PASS
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, _card, _rubric
from benchmark.tests.l1_blueprint_replay import make_spec97_b2_workflow, make_spec97_b3_outlines


def static_blueprint(workflow_count=1):
    raw = dict(pid=7, profile=dict(identity=dict(name="Lee")))
    b1 = dict(profile=raw["profile"], workflows=[])
    b2, learning, terminal = [], [], []
    for i in range(1, workflow_count + 1):
        wid = f"W{i}"
        b1["workflows"].append(dict(workflow_id=wid, name="Venues", deliverable="Advice", session_refs=[]))
        workflow = make_spec97_b2_workflow()
        dimensions = [dict(row, index=n, dimension_id=f"{wid}_{n}")
                      for n, row in enumerate(workflow["preferences"], 1)]
        b2.append(dict(workflow_id=wid, dimensions=dimensions, queries=workflow["queries"]))
        before, after = make_spec97_b3_outlines()
        for phase, target, rows in (("L", learning, before), ("T", terminal, after)):
            for step, row in enumerate(rows["sessions"], 1):
                sid = f"{phase}{len(target) + 1:02d}"
                changed = any(s["state"] in ("introduce", "replace") for s in row["dimensions"])
                target.append(dict(row, session_id=sid, public_session_id=f"p7_{sid}", workflow_id=wid,
                                   query=f"{wid} {row['query']}", workflow_step=step,
                                   session_kind="teach_or_evolve" if changed else "reuse"))
    return raw, dict(pid=raw["pid"], b1=b1, b2=b2, **compile_dimension_states(b2, learning, terminal))


def static_client(output, raw, bp, **responses):
    specs = {s["session_id"]: s for s in prepare_session_specs(raw, bp)}
    return OfflineRepairClient(output, {
        SESSION_PROMPT: lambda label, _: _card(specs[label.split("-")[1]]["query"]),
        SESSION_RUBRIC: lambda label, _: _rubric(
            [s["dimension_id"] for s in specs[label.split("-")[1]]["active_slots"]]),
        AUDIT_B4_SESSION: responses.get("judge", lambda *_: B4_PASS),
        EDIT_B4_SESSION: responses.get("editor", []),
    })


def audit(client, raw, bp, selection=None):
    return asyncio.run(audit_sessions(client, raw, bp, audit_client=client, session_concurrency=16,
                                      max_validation_retries=0, session_ids=selection))
