import asyncio
from copy import deepcopy

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b2_final import _enrich
from benchmark.l1_synthesis.blueprint.b3_audit import review_workflow
from benchmark.l1_synthesis.blueprint.pipeline import compile_blueprint
from benchmark.l2_synthesis.blueprint import prompts
from benchmark.tests.l1_blueprint_fixtures import B3_PASS, _b1, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l2_blueprint_fixtures import final, terminals, timeline


def test_implicit_edits_merge_back_into_the_plan_without_exposing_other_choices(tmp_path):
    b1 = _b1(seed=False)
    b1["materials_by_ref"] = {"work/0": ["Original lease quote"], "noise": ["Irrelevant private text"]}
    workflow, = b1["workflows"]
    b2 = _enrich(final(2), "W1")
    draft = timeline(2)
    draft["sessions"][0]["materials"] = "Rates: 70 on Monday and 95 on Wednesday."
    end = terminals(2)
    local = _revise(_judge_finding("query", "The booking date is missing.", "Name the booking date."))
    edit = dict(query="Choose a hall for Wednesday.", materials=draft["sessions"][0]["materials"], summary="Added date.")

    def judge(label, _):
        if label.startswith("b3-W1-learning-1-audit-1-"):
            return local
        return B3_PASS

    client = OfflineRepairClient(tmp_path, {
        prompts.WORKFLOW_TIMELINE: [draft], prompts.WORKFLOW_TERMINAL: [end],
        prompts.AUDIT_B3_WORKFLOW: [B3_PASS, B3_PASS], prompts.AUDIT_B3_SESSION: judge,
        prompts.EDIT_B3_SESSION: [dict(edit, query="Use P_W1_1 for Wednesday."), edit],
    })

    def reviewed():
        return asyncio.run(review_workflow(client, b1, workflow, b2, level=2, audit_client=client,
                                           max_validation_retries=1))

    approved = reviewed()
    assert approved[1]["sessions"][0]["query"] == edit["query"]
    assert all("Irrelevant private text" not in md for _, _, md in client.calls)
    for label, system, md in client.calls:
        assert "Earlier Prefer" not in system
        if system in (prompts.WORKFLOW_TERMINAL, prompts.WORKFLOW_TIMELINE):
            assert "Original lease quote" in md
        else:
            assert "Original lease quote" not in md
        if system == prompts.WORKFLOW_TERMINAL:
            assert draft["sessions"][0]["materials"] in md
        if label.startswith("b3-W1-learning-1-"):
            assert "Private decision 2" not in md and "Gallery selection" not in md
            assert "Private decision 1" in md
            assert "superseded_prefer" not in md
    retry = [md for _, system, md in client.calls if system == prompts.EDIT_B3_SESSION][-1]
    assert "private dimension IDs" in retry
    _, system, last = client.calls[-1]
    assert system == prompts.AUDIT_B3_WORKFLOW and edit["query"] in last and "Merged session reviews" in last
    receipt = read_json(tmp_path / "b3_W1_audit.json")
    assert receipt["status"] == "passed" and len(receipt["rounds"]) == 2
    assert receipt["session_reviews"]["learning/1"][-1]["audit"] == B3_PASS
    client.calls.clear()
    assert reviewed() == approved and not client.calls


def test_dependency_edit_requires_independent_learning_support_after_revision(tmp_path):
    b1 = _b1(seed=False)
    b2 = _enrich(final(), "W1")
    suggested = _revise(_judge_finding("learning/3/uses", "The venue refers to the hall.", "Correct the source."))
    result = dict(learning=timeline(), terminal=terminals(), summary="Specify the hall as source.")
    result["learning"]["sessions"][2]["uses"] = [1]
    invalid = deepcopy(result)
    invalid["learning"]["sessions"][1]["uses"] = [1]
    client = OfflineRepairClient(tmp_path, {
        prompts.WORKFLOW_TIMELINE: [timeline()], prompts.WORKFLOW_TERMINAL: [terminals()],
        prompts.AUDIT_B3_WORKFLOW: [suggested, B3_PASS], prompts.EDIT_B3_OUTLINES: [invalid, result],
        prompts.AUDIT_B3_SESSION: lambda *_: B3_PASS,
    })
    work = asyncio.run(review_workflow(client, b1, b1["workflows"][0], b2, level=2, audit_client=client,
                                       max_validation_retries=1))
    retried = [md for _, system, md in client.calls if system == prompts.EDIT_B3_OUTLINES][-1]
    assert "disjoint from introduction" in retried
    approved = compile_blueprint("u_curator", b1, [work], level=2)
    last = approved["learning_sessions"][-1]
    assert last["uses"] == ["L01"]
    assert last["material_ancestors"] == ["u_curator_L01", "u_curator_L03"]
    for test in approved["terminal_sessions"]:
        assert test["dimensions"][0]["source_session_ids"] == ["u_curator_L01", "u_curator_L02", "u_curator_L03"]
