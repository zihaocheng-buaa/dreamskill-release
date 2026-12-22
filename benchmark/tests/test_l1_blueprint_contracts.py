import asyncio
from copy import deepcopy

import pytest

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.audit_io import MAX_AUDIT_REVISIONS, validate_decision
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.b4_verify import review_inputs
from benchmark.l1_synthesis.blueprint.contracts import (
    AUDIT_CATEGORIES,
    QualityFailure,
    UnverifiedAudit,
    compile_dimension_states,
    compute_unified_field_diffs,
    effective_slot,
    identity_facts,
    run_audit,
    validate_b2_dimensions,
    validate_b2_workflow,
    validate_b3_slot,
)
from benchmark.tests.l1_blueprint_replay import (
    load_historical_b2,
    load_historical_b3_outlines,
    load_historical_blueprint,
    load_historical_session_bundle,
    make_spec97_b2_workflow,
    make_spec97_b3_outlines,
)


PASS = dict(decision="pass", findings=[])
REVISE = dict(decision="revise", findings=[dict(target="text", evidence="Ambiguous.", change="Specify recipient.")])


def validate_record(record):
    require(isinstance(record, dict) and isinstance(record.get("text"), str), "expected text")
    return record


def audit(path, judge, edit, *, category="b4_static", context=None, text="original"):
    return asyncio.run(run_audit(
        path, category=category, subject_id="item", draft=dict(session_id="item", text=text),
        judge=judge, edit=edit, validate_candidate=validate_record,
        validate_verdict=lambda verdict: validate_decision(verdict, {"text"}), context=context,
    ))


@pytest.mark.parametrize("category", ("b2_workflow", "b3_workflow", "b3_session", "b4_static", "b4_empirical"))
@pytest.mark.parametrize("final", ["pass", "revise"])
def test_third_edit_is_audited_once_after_interruption(tmp_path, category, final):
    path = tmp_path / f"{category}.json"
    events = []

    async def edit(current, history):
        assert history == read_json(path)["rounds"][:-1]
        before, verdict = current["candidate"], current["verdict"]
        events.append("edit")
        assert verdict == REVISE
        index = events.count("edit")
        if index == 2:
            return dict(unresolved="The source does not name another recipient.")
        before["text"] = f"edit {index}"
        return dict(record=before, summary="Specify audience.", unified_diff="untrusted")

    async def judge(pending, history):
        saved = read_json(path)
        assert saved["pending"] == pending and saved["edits_used"] == max(0, len(history) - 1)
        if len(history) == 3:
            assert pending["candidate"]["text"] == "edit 3"
            if "interrupted" not in events:
                events.append("interrupted")
                raise TimeoutError("interrupted after third edit")
        events.append("judge")
        return PASS if len(history) == 3 and final == "pass" else REVISE

    assert MAX_AUDIT_REVISIONS == 3
    assert AUDIT_CATEGORIES == ("b2_workflow", "b3_workflow", "b3_session", "b4_static", "b4_empirical")
    with pytest.raises(TimeoutError):
        audit(path, judge, edit, category=category)
    interrupted = read_json(path)
    assert interrupted["edits_used"] == 2
    assert interrupted["rounds"][0]["candidate"]["text"] == "original"
    assert interrupted["rounds"][2]["unresolved"] and interrupted["rounds"][2]["unified_diff"] == ""
    diff = interrupted["pending"]["unified_diff"]
    assert '-"edit 1"' in diff and '+"edit 3"' in diff and "untrusted" not in diff
    for _ in range(2):
        if final == "pass":
            assert audit(path, judge, edit, category=category)["rounds"][-1]["verdict"] == PASS
        else:
            with pytest.raises(QualityFailure, match="after 3 edits"):
                audit(path, judge, edit, category=category)
    assert events == ["judge", "edit", "judge", "edit", "judge", "edit", "interrupted", "judge"]
    finished = read_json(path)
    assert finished["edits_used"] == 3 and finished["pending"] is None
    assert len(finished["rounds"]) == 4


@pytest.mark.parametrize("category", ["b3_workflow", "b3_session"])
def test_recheck_keeps_prior_edits_across_changed_inputs(tmp_path, category):
    path = tmp_path / "audit.json"

    async def edit(current, history):
        candidate = current["candidate"]
        return dict(record=dict(candidate, text=candidate["text"] + "!"), summary="Repair.")

    async def judge(pending, rounds):
        return PASS if "summary" in pending else REVISE

    for index in range(1, 4):
        saved = audit(path, judge, edit, category=category, context=dict(upstream=index), text=f"draft {index}")
        assert saved["edits_used"] == index and len(saved["rounds"]) == 2 * index
    with pytest.raises(QualityFailure):
        audit(path, judge, edit, category=category, context=dict(upstream=4), text="merged")
    assert read_json(path)["rounds"][-1]["candidate"]["text"] == "merged"


def test_context_only_recheck_keeps_approved_edit_and_budget(tmp_path):
    path = tmp_path / "audit.json"

    async def edit(current, history):
        candidate = current["candidate"]
        return dict(record=dict(candidate, text="fixed"), summary="Specify the recipient.")

    async def judge(pending, rounds):
        if len(rounds) >= 2:
            assert pending == dict(candidate=rounds[-1]["candidate"], unified_diff="")
            assert pending["candidate"]["text"] == "fixed"
            checkpoint = read_json(path)
            assert checkpoint["pending"] == pending and checkpoint["source"]["context"] == "new"
            assert checkpoint["edits_used"] == 1
        return PASS if rounds else REVISE

    audit(path, judge, edit, category="b3_session", context="old")
    saved = audit(path, judge, edit, category="b3_session", context="new")
    assert saved["source"]["draft"]["text"] == "original"
    assert [r["candidate"]["text"] for r in saved["rounds"]] == ["original", "fixed", "fixed"]
    assert saved["edits_used"] == 1


@pytest.mark.parametrize("bad", [
    dict(record=dict(text="wrong ID", session_id="other"), summary="Identity edit"),
    dict(record=dict(text=42, session_id="item"), summary="Bad schema"),
    dict(record=dict(text="original", session_id="item"), summary="No-op"),
    dict(unresolved=" "),
])
def test_invalid_edits_do_not_spend_budget(tmp_path, bad):
    async def judge(*_):
        return REVISE

    async def edit(*_):
        return bad

    path = tmp_path / "audit.json"
    with pytest.raises(UnverifiedAudit):
        audit(path, judge, edit)
    state = read_json(path)
    assert state["edits_used"] == 0 and state["pending"] is None and len(state["rounds"]) == 1


def test_invalid_verdict_keeps_pending_candidate_and_rejects_stale_draft(tmp_path):
    path = tmp_path / "review.json"
    decisions = iter([REVISE, dict(decision="pass", findings=REVISE["findings"]), PASS])

    async def judge(*_):
        return next(decisions)

    async def edit(current, history):
        candidate = current["candidate"]
        return dict(record=dict(candidate, text="final"), summary="Reworded.")

    with pytest.raises(UnverifiedAudit):
        audit(path, judge, edit)
    assert read_json(path)["pending"]["candidate"]["text"] == "final"
    assert read_json(path)["edits_used"] == 0
    with pytest.raises(ValueError, match="unfinished"):
        audit(path, judge, edit, text="new draft")
    assert audit(path, judge, edit)["edits_used"] == 1
    with pytest.raises(ValueError, match="subject mismatch"):
        audit(path, judge, edit, category="b4_empirical")


def test_unified_diff_distinguishes_null_missing_and_unchanged_content():
    old = dict(z=None, a=["α", "β"], nested=dict(b=1, a=2))
    new = dict(a=["α", "γ"], nested=dict(a=2, b=1))
    assert compute_unified_field_diffs(old, new) == (
        '--- a/a\n+++ b/a\n@@ -1,4 +1,4 @@\n [\n   "α",\n-  "β"\n+  "γ"\n ]\n'
        '--- a/z\n+++ b/z\n@@ -1 +0,0 @@\n-null'
    )
    assert compute_unified_field_diffs(new, new) == ""


def workflow():
    return dict(workflow_id="W1", dimensions=[
        dict(dimension_id="W1_1", index=1, scope="Comparing vendors", prefer="Select one.", earlier_prefer="Offer two."),
        dict(dimension_id="W1_2", index=2, scope="Writing to clients", prefer="Start with dates.", earlier_prefer=None),
    ], queries=[dict(query="Compare bids.", triggered_preferences=[dict(index=1, reason="There are several bids.")])])


def sessions():
    def row(sid, state, stable):
        return dict(session_id=sid, public_session_id=f"u_{sid}", workflow_id="W1", workflow_step=int(sid[1:]),
                    session_kind="reuse" if state == stable == "reuse" else "teach_or_evolve",
                    query=f"Compare bids for {sid}.", materials=None,
                    dimensions=[dict(index=1, state=state), dict(index=2, state=stable)])

    return [row("L1", "introduce", "not_applicable"), row("L2", "reuse", "introduce"),
            row("L3", "replace", "reuse"), row("L4", "reuse", "reuse")], [row("T1", "reuse", "reuse")]


def test_current_and_superseded_rules_and_teaching_sources():
    result = compile_dimension_states([workflow()], *sessions())
    ledger = result["dimension_ledger"]
    assert ledger["W1_1"]["introduced_in"] == "L1" and ledger["W1_1"]["replaced_in"] == "L3"
    rows = result["learning_sessions"] + result["terminal_sessions"]
    slots = [effective_slot(row["dimensions"][0], ledger) for row in rows]
    assert [s["prefer"] for s in slots] == ["Offer two."] * 2 + ["Select one."] * 3
    assert [s["superseded_prefer"] for s in slots] == [None, None] + ["Offer two."] * 3
    assert [s["source_session_ids"] for s in slots] == [["u_L1"]] * 2 + [["u_L1", "u_L3"]] * 3
    assert [bool(s["teaching_note"]) for s in slots] == [True, False, True, False, False]
    assert effective_slot(rows[1]["dimensions"][1], ledger)["prefer"] == "Start with dates."
    assert identity_facts(dict(profile=dict(identity=dict(name=" Lee "), career="Private"))) == ["User's name: Lee"]
    assert identity_facts(dict(profile={})) == []


@pytest.mark.parametrize("replace", [True, False])
def test_spec97_builders_supply_model_fields_and_compilable_timelines(replace):
    raw = make_spec97_b2_workflow(replace=replace)
    dims = []
    for i, pref in enumerate(raw["preferences"], 1):
        assert pref.keys() == {"scope", "prefer", "earlier_prefer"}
        dims.append(dict(pref, dimension_id=f"W1_{i}", index=i))
    wf = validate_b2_workflow(dict(workflow_id="W1", dimensions=dims, queries=raw["queries"]))
    learning, terminal = make_spec97_b3_outlines(replace=replace)

    def rows(outline, prefix):
        for i, row in enumerate(outline["sessions"], 1):
            assert row.keys() == {"query", "materials", "dimensions"}
            yield dict(row, workflow_id="W1", session_id=f"{prefix}{i}", public_session_id=f"u_{prefix}{i}")

    compiled = compile_dimension_states([wf], rows(learning, "L"), rows(terminal, "T"))
    assert compiled["dimension_ledger"]["W1_1"]["replaced_in"] == ("L3" if replace else None)
    assert [d["state"] for d in compiled["terminal_sessions"][0]["dimensions"]] == ["reuse", "reuse"]


@pytest.mark.parametrize("change", [dict(index=True), dict(index=0), dict(earlier_prefer="Another rule."),
                                     dict(dimension_id="W2_2"), dict(scope=None)])
def test_invalid_dimension_contract(change):
    dims = workflow()["dimensions"]
    dims[1].update(change)
    with pytest.raises(ValueError):
        validate_b2_dimensions("W1", dims)


@pytest.mark.parametrize("ref", [dict(index=True, reason="Why"), dict(index=3, reason="Why"),
                                 dict(index=2, reason=""), dict(index=1, reason="Duplicate")])
def test_b2_rejects_invalid_query_references(ref):
    wf = workflow()
    wf["queries"][0]["triggered_preferences"].append(ref)
    with pytest.raises(ValueError, match="query reference"):
        validate_b2_workflow(wf)


@pytest.mark.parametrize("change", [dict(reason="spoiler"), dict(earlier_prefer=None), dict(index=False),
                                     dict(state="introduce"), dict(state="replace")])
def test_terminal_slots_accept_only_minimal_reuse_or_inactive(change):
    slot = dict(index=1, state="reuse")
    slot.update(change)
    with pytest.raises(ValueError):
        validate_b3_slot(slot, 2, terminal=True)


def test_replace_cannot_skip_old_rule_reuse():
    learning, terminal = sessions()
    learning[1]["dimensions"][0]["state"] = "not_applicable"
    with pytest.raises(ValueError, match="prior reuse"):
        compile_dimension_states([workflow()], learning, terminal)


@pytest.mark.parametrize("legacy_b2", [True, False])
def test_historical_artifacts_have_no_new_approval(tmp_path, legacy_b2):
    wf = workflow()
    rows = compile_dimension_states([wf], *sessions())
    for row in rows["learning_sessions"] + rows["terminal_sessions"]:
        for entry in row["dimensions"]:
            entry["reason"] = "legacy example"
    rows["learning_sessions"][0]["dimensions"][0]["earlier_prefer"] = "Offer two."
    for dim in wf["dimensions"]:
        del dim["index"]
        if legacy_b2:
            del dim["earlier_prefer"]
    b1 = dict(profile=dict(identity=dict(name="Lee")), workflows=[dict(
        workflow_id="W1", name="Vendors", deliverable="Comparison", session_refs=[],
    )])
    source = dict(pid=1, b1=b1, b2=[wf], **rows)
    write_json(tmp_path / "blueprint.json", source)
    original = deepcopy(source)
    record = dict(
        session_id="T1", prompt=dict(initial_prompt="Compare bids.", task_goal="Review offers.", on_demand_facts=[]),
        rubric=dict(task_items=[dict(requirement="Compare prices.")], personalization_items=[
            dict(dimension_id=d["dimension_id"], requirement=d["prefer"]) for d in wf["dimensions"]
        ]),
    )
    write_json(tmp_path / "sessions/T1.json", record)
    write_json(tmp_path / "sessions/T1_audit.json", dict(status="passed", rounds=[dict(record=record)]))
    assert load_historical_b2(tmp_path, "W1") == workflow()
    learning, terminal = load_historical_b3_outlines(tmp_path, "W1")
    for outline in (learning, terminal):
        assert all(set(d) == {"dimension_id", "index", "state"} for row in outline["sessions"] for d in row["dimensions"])
    normalized = load_historical_blueprint(tmp_path)
    assert normalized["dimension_ledger"]["W1_1"]["earlier_prefer"] == "Offer two."
    bundle = load_historical_session_bundle(tmp_path, "T1")
    assert bundle == load_historical_session_bundle(tmp_path, "T1", round_index=0)
    assert bundle["approval"] is None and bundle["record"]["rubric"]["teaching_notes"] == []
    assert all("reason" not in slot for slot in bundle["spec"]["active_slots"])
    specs = prepare_session_specs(dict(pid=1, profile=b1["profile"]), normalized)
    assert specs[-1]["active_slots"] == bundle["spec"]["active_slots"]
    assert specs[1]["active_slots"][0]["prefer"] == "Offer two."
    assert specs[2]["active_slots"][0]["superseded_prefer"] == "Offer two."
    assert len(review_inputs(specs[-1], specs)["spec"]["active_slots"][0]["source_session_ids"]) == 2
    assert read_json(tmp_path / "blueprint.json") == original
