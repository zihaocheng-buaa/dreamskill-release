import asyncio
from copy import deepcopy
import json

import pytest
from eval.dataset import load_selected_dataset

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b2_final import B2RevisionRequired, _enrich
from benchmark.l1_synthesis.blueprint.b3_inputs import enrich_outlines
from benchmark.l1_synthesis.blueprint.b4_noskill_t1 import run_parallel_noskill_turn1
from benchmark.l1_synthesis.blueprint.b4_publish import assemble_user_dataset
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.common import QualityFailure, UnverifiedAudit, gather_limited
from benchmark.l1_synthesis.blueprint.pipeline import compile_blueprint
from benchmark.l2_synthesis.blueprint import b2_prompts as b2, prompts as b3
from benchmark.l2_synthesis.blueprint.subset import export_self_contained_l2_subset
from benchmark.l2_synthesis.blueprint.verify_evidence import learning_diagnostics
from benchmark.tests.l1_blueprint_fixtures import _b1, _b2_audit, _source
from benchmark.tests.l2_blueprint_fixtures import (
    L2Gateway, command, final, outline, run_cli, serve, synthesis_args, terminals, timeline,
)


def test_turn1_support_requires_intro_and_independent_reuse():
    learning = timeline()
    learning["sessions"][2]["uses"] = [1]
    work = [(_enrich(final(), "W1"), enrich_outlines(learning, "W1"), enrich_outlines(terminals(), "W1"))]
    blueprint = compile_blueprint(7, _b1(seed=False), work, level=2)
    specs = prepare_session_specs(_source(), blueprint, level=2)
    intro, reuse, _ = blueprint["learning_sessions"]
    checks = {s["session_id"]: dict(
        T1=dict(item_id="T1", status="pass", reason="Complete."),
        P_W1_1=dict(item_id="P_W1_1", status="fail", reason="Chose the default."),
    ) for s in specs}
    evidence = learning_diagnostics(blueprint, specs, checks)["support_0_of_2"]
    assert evidence["minimal_evidence_sids"] == {"W1_1": ["p7_L01", "p7_L02"]}
    assert evidence["independent_source_sids"] == {"W1_1": [intro["public_session_id"], reuse["public_session_id"]]}
    for hit in (intro, reuse):
        case = deepcopy(checks)
        case[hit["session_id"]]["P_W1_1"]["status"] = "pass"
        support = learning_diagnostics(blueprint, specs, case)["support_0_of_2"]
        assert support["missing_dimensions"] == ["W1_1"] and support["minimal_evidence_sids"] == {}
        assert support["missing_details"]["W1_1"] == {"failed_task_items": {}, "blind_hit_sessions": [hit["public_session_id"]]}
        assert hit["public_session_id"] not in support["task_passed_missed_sids"]["W1_1"]


def test_turn1_probes_run_in_parallel_with_limit(tmp_path):
    with serve(L2Gateway()) as url:
        run_cli(tmp_path, url)

    async def verify():
        started = asyncio.Event()
        pending = set()
        peak = 0

        class Writer:
            model, effort, max_tokens = "writer", "low", None

            async def ask_text(self, label, system, text, *, cache):
                nonlocal peak
                assert text.endswith("selection")
                pending.add(label)
                peak = max(peak, len(pending))
                if len(pending) == 2:
                    started.set()
                await asyncio.wait_for(started.wait(), timeout=2)
                pending.remove(label)
                return "I recommend the gallery."

        class Judge:
            model, effort, max_tokens = "judge", "high", None

            async def ask_messages(self, label, messages, **options):
                data = json.loads(messages[1]["content"])
                checks = [dict(item_id=item["item_id"], reason="Checked the draft.",
                               status="pass" if item["category"] == "task" else "fail") for item in data["rubric"]]
                return json.dumps(dict(item_checks=checks, misused_withdrawn_facts=[],
                                       selected_item_id="P_W1_1", rubric_feedback="Choose the studio."))

        out = tmp_path / "measure"
        args = dict(source_run_dir=tmp_path, pid=7, out_dir=out, concurrency=2, max_validation_retries=0, level=2)
        report = await run_parallel_noskill_turn1(Writer(), Judge(), **args)
        assert peak == 2 and report["sessions"] == 5
        assert report["support_0_of_2"]["minimal_evidence_sids"] == {"W1_1": ["p7_L01", "p7_L02"]}
        cache, = (out / "cache/p7_L01").glob("l2-grade-*.json")
        invalid = read_json(cache)
        invalid["item_checks"].pop(0)
        write_json(cache, invalid)
        with pytest.raises(ValueError, match="cover every item_id in order"):
            await run_parallel_noskill_turn1(Writer(), Judge(), **args)
        assert read_json(out / "run.json")["run_status"] == "failed"

    asyncio.run(verify())


def test_partial_measurement_also_requires_the_published_l2_prompt(tmp_path):
    with serve(L2Gateway()) as url:
        run_cli(tmp_path, url)
    path = tmp_path / "dataset/public/p7.json"
    public = read_json(path)
    public["learning_sessions"][0]["initial_prompt"] = "Select a different venue."
    write_json(path, public)
    with pytest.raises(ValueError, match="B4 session prompt or user card differs"):
        asyncio.run(run_parallel_noskill_turn1(
            None, None, source_run_dir=tmp_path, pid=7, out_dir=tmp_path / "measure", session_ids={"L01"}, level=2,
        ))


def dense_dataset(path, pid=7, *, learning=None):
    b1 = _b1(seed=False)
    if learning is None:
        states = [["introduce"], ["reuse", "introduce"], ["reuse", "reuse"], ["reuse", "reuse"], ["reuse", "reuse"]]
        learning = dict(sessions=[outline(f"Project {i}", active, []) for i, active in enumerate(states)])
    end = dict(sessions=[outline("Final project", ["reuse", "reuse"])])
    work = [(_enrich(final(2), "W1"), enrich_outlines(learning, "W1"), enrich_outlines(end, "W1"))]
    blueprint = compile_blueprint(pid, b1, work, level=2)
    specs = prepare_session_specs(dict(_source(), pid=pid), blueprint, level=2)
    records = []
    for s in specs:
        items = [dict(dimension_id=d["dimension_id"], requirement=d["prefer"]) for d in s["active_slots"]]
        notes = ["Choose the gallery.", "Move the rental quote to the subject line."] if s["phase"] == "learning" else []
        records.append(dict(session_id=s["session_id"], prompt=dict(initial_prompt=s["query"], task_goal="Choose.", on_demand_facts=[]),
                            rubric=dict(task_items=[dict(requirement="Deliver a choice.")], personalization_items=items,
                                        teaching_notes=notes[:len(items)])))
    assemble_user_dataset(pid, specs, records, path, level=2)
    write_json(path.parent / "personas" / str(pid) / "blueprint.json", blueprint)
    return blueprint, specs


def test_five_sessions_retain_each_terminal_items_audited_evidence(tmp_path):
    dataset = tmp_path / "dataset"
    dense_dataset(dataset)
    original, = load_selected_dataset(dataset, level=2)
    sid = "p7_T01"
    sources = {i.item_id: i.source_session_ids for i in original.rubrics[sid].rubric_items if i.category == "personalization"}
    assert len({sid}.union(*sources.values())) == 6
    evidence = {"W1_1": ["p7_L01", "p7_L03"], "W1_2": ["p7_L02", "p7_L04"]}
    out = export_self_contained_l2_subset(dataset, tmp_path / "five", minimal_evidence={"p7": evidence})
    slice_, = load_selected_dataset(out, level=2)
    chosen = {s.session_id for s in slice_.public.learning_sessions}
    assert chosen == {"p7_L01", "p7_L02", "p7_L03", "p7_L04"} and len(slice_.public.terminal_sessions) == 1
    for item in slice_.rubrics[sid].rubric_items[1:]:
        assert item.source_session_ids == [s for s in sources[item.item_id] if s in chosen]
        assert chosen.issuperset(evidence[item.item_id[2:]])
    larger = deepcopy(evidence)
    larger["W1_1"].append("p7_L05")
    with pytest.raises(ValueError, match="minimal anti-confounded evidence"):
        export_self_contained_l2_subset(dataset, tmp_path / "too_small", minimal_evidence={"p7": larger})
    out = export_self_contained_l2_subset(dataset, tmp_path / "six", target_sessions=6, minimal_evidence={})
    full, = load_selected_dataset(out, level=2)
    assert original.rubrics == full.rubrics


def test_subset_uses_shared_independent_reuse_without_blind_measurement(tmp_path):
    dataset = tmp_path / "dataset"
    dense_dataset(dataset, learning=dict(sessions=[
        outline("First draft", ["introduce"], []),
        outline("Second draft", ["not_applicable", "introduce"], []),
        outline("Amend the first", ["reuse", "reuse"], [1]),
        outline("Amend the second", ["reuse", "reuse"], [2]),
        outline("New brief", ["reuse", "reuse"], []),
    ]))
    original, = load_selected_dataset(dataset, level=2)
    out = export_self_contained_l2_subset(dataset, tmp_path / "four", target_sessions=4)
    bundle, = load_selected_dataset(out, level=2)
    assert [s.session_id for s in bundle.public.learning_sessions] == ["p7_L01", "p7_L02", "p7_L05"]
    assert bundle.rubrics["p7_T01"].rubric_items[-1].source_session_ids == ["p7_L02", "p7_L05"]
    reloaded, = load_selected_dataset(dataset, level=2)
    assert reloaded == original


def test_scope_coverage_reports_phase_and_omits_future_dimensions():
    learning = dict(sessions=[
        outline("First draft", ["introduce"], []),
        outline("Second draft", ["reuse", "introduce"], []),
        outline("Third draft", ["reuse", "not_applicable", "introduce"], []),
        outline("New brief", ["reuse", "reuse", "reuse"], []),
    ])
    end = dict(sessions=[outline("Contract", ["reuse", "not_applicable", "reuse"]),
                         outline("Final project", ["reuse", "reuse", "reuse"])])
    work = [(_enrich(final(3), "W1"), enrich_outlines(learning, "W1"), enrich_outlines(end, "W1"))]
    blueprint = compile_blueprint(7, _b1(seed=False), work, level=2)
    specs = prepare_session_specs(_source(), blueprint, level=2)
    checks = {s["session_id"]: {"T1": dict(status="pass"),
                                **{f"P_{d['dimension_id']}": dict(status="fail") for d in s["active_slots"]}} for s in specs}
    coverage = learning_diagnostics(blueprint, specs, checks)["inactive_scope_coverage"]
    assert coverage["W1_2"] == dict(workflow_id="W1", multi_preference=True, learning=["p7_L03"], terminal=["p7_T01"])


def test_projected_learning_reuse_needs_its_earlier_source(tmp_path):
    dataset = tmp_path / "dataset"
    dense_dataset(dataset)
    path = dataset / "private/rubrics/p7.json"
    rubric_file = read_json(path)
    rubric_file["rubrics"][-1]["rubric_items"].pop()
    write_json(path, rubric_file)
    evidence = {"p7": {"W1_1": ["p7_L01", "p7_L03"]}}
    with pytest.raises(ValueError, match="minimal anti-confounded evidence"):
        export_self_contained_l2_subset(dataset, tmp_path / "three", target_sessions=3, minimal_evidence=evidence)
    out = export_self_contained_l2_subset(dataset, tmp_path / "four", target_sessions=4, minimal_evidence=evidence)
    bundle, = load_selected_dataset(out, level=2)
    assert [s.session_id for s in bundle.public.learning_sessions] == ["p7_L01", "p7_L02", "p7_L03"]
    assert bundle.rubrics["p7_L03"].rubric_items[-1].source_session_ids == ["p7_L02"]


@pytest.mark.parametrize("failure", [QualityFailure("L01: unresolved"), B2RevisionRequired("W1", "revise")])
def test_gather_limited_prefers_unverified_fault_over_threshold_failures(failure):
    technical = UnverifiedAudit("L02: unavailable")
    for ordered in ((failure, technical), (technical, failure)):
        async def fail(exc):
            raise exc

        with pytest.raises(UnverifiedAudit) as caught:
            asyncio.run(gather_limited(ordered, fail, 2))
        assert caught.value is technical


def test_b2_and_b3_rejections_preserve_audit_diagnostics(tmp_path):
    class TwoWorkflowRejectGateway(L2Gateway):
        def response(self, payload):
            wire = payload["messages"]
            system, md = wire[0]["content"], wire[-1]["content"]
            if system.startswith(b2.CLUSTER_WORKFLOWS):
                return dict(workflows=[
                    dict(name="Venue sourcing", deliverable="Recommendation", typical_matters=["Bookings"], sessions=["S01", "S02"]),
                    dict(name="Shift scheduling", deliverable="Schedule", typical_matters=["Rosters"], sessions=["S03", "S04"]),
                ])
            if system.startswith(b2.AUDIT_B2_WORKFLOW) and "- Name: Venue sourcing" in md:
                return _b2_audit(1, drop_last=True)
            if system.startswith((b2.EDIT_B2_WORKFLOW, b3.EDIT_B3_OUTLINES)):
                return dict(unresolved="Conflicting public constraint.")
            if system.startswith(b3.AUDIT_B3_WORKFLOW):
                return dict(decision="revise", findings=[dict(
                    target="learning/1/query", evidence="Biased query wording", change="Neutralize the opening brief.")])
            return super().response(payload)

    raw = tmp_path / "raw"
    write_json(raw / "raw_data_example_persona7.json", {"7": dict(name="Curator", conversations={"work": [
        dict(conversations=[dict(role="user", content=f"Task {i} request.")]) for i in range(1, 5)
    ]})})
    with serve(TwoWorkflowRejectGateway()) as url:
        command(synthesis_args(raw, tmp_path, "7", unified=False), url, expect_failure=True)
    row = read_json(tmp_path / "batch_summary.json")["personas"][0]
    assert row["status"] == "quality_failed" and not (tmp_path / "dataset").exists()
    attempt, = (tmp_path / "candidates/7").iterdir()
    b2_report = read_json(attempt / "b2_W1_audit.json")
    b3_report = read_json(attempt / "b3_W2_audit.json")
    assert b2_report["rounds"][-1]["audit"]["revision_instructions"] == _b2_audit(1, drop_last=True)["revision_instructions"]
    assert b3_report["rounds"][-1]["audit"]["findings"][0]["evidence"] == "Biased query wording"
