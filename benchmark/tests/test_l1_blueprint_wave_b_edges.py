import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import b4_audit, b4_flow, b4_sessions
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import load_persona_source, load_session_evidence
from benchmark.l1_synthesis.blueprint.b4_sessions import approved_session_round, run_b4_persona
from benchmark.l1_synthesis.blueprint.b4_verify import review_inputs
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l1_blueprint_static_fixtures import audit, static_blueprint, static_client


def test_changed_learning_does_not_renew_terminal_edit_budget(tmp_path):
    raw, bp = static_blueprint()
    request = _revise(_judge_finding("T1"))
    revisions = 0

    def judge(label, _):
        return request if "-T01-" in label and revisions < 3 else B4_PASS

    def editor(label, md):
        nonlocal revisions
        revisions += 1
        candidate = json.loads(md.partition("\n")[2])["record"]
        candidate["rubric"]["task_items"][0]["requirement"] = f"Verify event fact {revisions}."
        return dict(record=candidate, summary="Corrected the public check.")

    client = static_client(tmp_path, raw, bp, judge=judge, editor=editor)
    _, records = audit(client, raw, bp)
    path = tmp_path / "sessions/T01_audit.json"
    assert read_json(path)["edits_used"] == 3
    assert audit(OfflineRepairClient(tmp_path), raw, bp)[1] == records
    bp["learning_sessions"][-1]["query"] += " I have new dates."
    changed = static_client(tmp_path, raw, bp, judge=lambda label, _: request if "-T01-" in label else B4_PASS)
    audit(changed, raw, bp, {"L04"})
    assert not any("-T01-" in label for label, _, _ in changed.calls)
    assert read_json(path)["edits_used"] == 3
    current = deepcopy(records[-1])
    current["prompt"]["task_goal"] = "I need to choose a venue for our event."
    spec = b4_sessions.prepare_session_specs(raw, bp)[-1]
    write_json(tmp_path / "sessions/T01.json", b4_sessions.session_candidate_checkpoint(spec, current))
    with pytest.raises(QualityFailure, match="after 3 edits"):
        audit(changed, raw, bp, {"T01"})
    assert [system for label, system, _ in changed.calls if "-T01-" in label] == [AUDIT_B4_SESSION]
    state = read_json(path)
    assert state["edits_used"] == 3 and state["rounds"][-1]["candidate"]["prompt"] == current["prompt"]
    assert approved_session_round(state, records[-1]) is None
    assert "I have new dates." not in changed.calls[-1][2]


def test_changed_learning_rubric_without_opening_change_does_not_recheck_terminals(tmp_path):
    raw, bp = static_blueprint()
    audit(static_client(tmp_path, raw, bp), raw, bp)
    path = tmp_path / "sessions/L04.json"
    changed = read_json(path)
    changed["rubric"]["task_items"][0]["requirement"] = "Correctly identifies the location."
    write_json(path, changed)
    client = OfflineRepairClient(tmp_path, {AUDIT_B4_SESSION: [B4_PASS]})
    audit(client, raw, bp)
    assert len(client.calls) == 1 and "-L04-" in client.calls[0][0]
    assert "Correctly identifies" in client.calls[0][2]


@pytest.mark.parametrize("interrupted", [False, True])
def test_selected_terminal_leaves_learning_and_sibling_approval_untouched(tmp_path, interrupted):
    raw, bp = static_blueprint()
    bp["terminal_sessions"].append(dict(bp["terminal_sessions"][0], session_id="T02", public_session_id="p7_T02",
                                         workflow_step=2, query="Which venue should host the reunion?"))
    audit(static_client(tmp_path, raw, bp), raw, bp)
    directory = tmp_path / "sessions"
    bp["learning_sessions"][3]["query"] += " Check the revised venue list."
    bp["terminal_sessions"][0]["query"] += " Include the fee."
    sibling = (directory / "T02_audit.json").read_bytes()
    learning = (directory / "L04_audit.json").read_bytes()
    if interrupted:
        client = static_client(tmp_path, raw, bp, judge=[{}])
        with pytest.raises(UnverifiedAudit, match="T01"):
            audit(client, raw, bp, {"T01"})
        assert read_json(directory / "T01_audit.json")["pending"]
    client = static_client(tmp_path, raw, bp)
    _, records = audit(client, raw, bp, {"T01"})
    assert [record["session_id"] for record in records] == ["T01"]
    assert [label.split("-")[1] for label, system, _ in client.calls if system == AUDIT_B4_SESSION] == ["T01"]
    assert (directory / "T02_audit.json").read_bytes() == sibling
    assert (directory / "L04_audit.json").read_bytes() == learning
    audit(OfflineRepairClient(tmp_path), raw, bp, {"T01"})


@pytest.mark.parametrize("change", ["note", "material", "reuse_material"])
def test_learning_changes_leave_static_terminal_approval_intact(tmp_path, change):
    raw, bp = static_blueprint()
    folder = tmp_path / "personas/7"
    asyncio.run(run_b4_persona(static_client(folder, raw, bp), raw, bp, dataset_dir=tmp_path / "dataset"))
    sid = "L04" if change == "reuse_material" else "L01"
    path = folder / "sessions" / f"{sid}.json"
    receipt = folder / "sessions/T01_audit.json"
    previous = receipt.read_bytes()
    if change == "note":
        record = read_json(path)
        record["rubric"]["teaching_notes"] = ["Choose the venue with the shortest journey."]
        write_json(path, record)
    else:
        bp["learning_sessions"][int(sid[1:]) - 1]["materials"] += " Prices include tax."
    write_json(folder / "blueprint.json", bp)
    audit(static_client(folder, raw, bp), raw, bp, {sid})
    _, _, dataset, specs = load_persona_source(tmp_path, 7)
    terminal = specs[-1]
    saved = read_json(receipt)
    assert receipt.read_bytes() == previous
    assert saved["inputs"] == review_inputs(terminal, specs)
    load_session_evidence(folder, dataset, specs, [terminal], bind_source=True)
    assert "teaching" not in saved["source"]["context"]
    audit(OfflineRepairClient(folder), raw, bp, {sid})


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("selection", [None, {"T01"}])
def test_passed_terminal_recovers_interrupted_candidate_write(tmp_path, monkeypatch, missing, selection):
    raw, bp = static_blueprint()
    audit(static_client(tmp_path, raw, bp), raw, bp)
    bp["terminal_sessions"][0]["query"] += " Check the revised venue list."
    path = tmp_path / "sessions/T01.json"
    receipt = path.with_name("T01_audit.json")

    def interrupt(target, value):
        if target == path:
            if missing:
                path.unlink()
            raise RuntimeError("before candidate write")
        write_json(target, value)

    def edit(_, md):
        record = json.loads(md.partition("\n")[2])["record"]
        record["rubric"]["task_items"][0]["requirement"] = "Identifies the selected venue."
        return dict(record=record, summary="Clarified the venue requirement.")

    client = static_client(tmp_path, raw, bp, judge=[_revise(_judge_finding("T1")), B4_PASS], editor=edit)
    with monkeypatch.context() as patch:
        patch.setattr(b4_flow, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="before candidate write"):
            audit(client, raw, bp, {"T01"})
    approved = read_json(receipt)
    assert approved["status"] == "passed" and approved["rounds"][-1]["candidate"] != approved["source"]["draft"]
    resumed = OfflineRepairClient(tmp_path)
    audit(resumed, raw, bp, selection)
    assert not resumed.calls and read_json(receipt) == approved
    assert approved_session_round(approved, read_json(path)) == approved["rounds"][-1]
    audit(resumed, raw, bp)
    assert not resumed.calls


def test_stale_system_prompt_triggers_review_of_existing_approved_record(tmp_path, monkeypatch):
    raw, bp = static_blueprint()
    original = audit(static_client(tmp_path, raw, bp), raw, bp, {"L01"})
    monkeypatch.setattr(b4_audit, "AUDIT_B4_SESSION", AUDIT_B4_SESSION + "\nCheck transfer.")
    client = OfflineRepairClient(tmp_path, {b4_audit.AUDIT_B4_SESSION: [B4_PASS]})
    assert audit(client, raw, bp, {"L01"}) == original
    assert len(client.calls) == 1
    state = read_json(tmp_path / "sessions/L01_audit.json")
    assert state["source"]["context"]["audit_prompt_digest"] == b4_audit.b4_audit_prompt_digest()
    assert len(state["rounds"]) == 2 and state["edits_used"] == 0


def test_published_session_evidence_matches_approved_candidate_and_rejects_stale_copy(tmp_path):
    raw, bp = static_blueprint()
    folder = tmp_path / "personas/7"
    client = static_client(folder, raw, bp)
    write_json(folder / "blueprint.json", bp)
    asyncio.run(run_b4_persona(client, raw, bp, dataset_dir=tmp_path / "dataset"))
    _, _, dataset, specs = load_persona_source(tmp_path, 7)
    records, _ = load_session_evidence(folder, dataset, specs, specs, bind_source=True)
    for sid, record in records.items():
        receipt = read_json(folder / "sessions" / f"{sid}_audit.json")
        assert approved_session_round(receipt, record)["candidate"] == record
        assert receipt["status"] == "passed" and receipt["audit_prompt_digest"] == b4_audit.b4_audit_prompt_digest()
    receipt_path = folder / "sessions/T01_audit.json"
    receipt = read_json(receipt_path)
    write_json(receipt_path, dict(receipt, audit_prompt_digest="outdated"))
    with pytest.raises(ValueError, match="B4 audit prompt digest is stale"):
        load_session_evidence(folder, dataset, specs, [specs[-1]], bind_source=True)
    receipt["rounds"][-1]["candidate"]["prompt"]["initial_prompt"] = "Stale copy."
    write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match="B4 audit is stale"):
        load_session_evidence(folder, dataset, specs, [specs[-1]], bind_source=True)


def test_invalid_edit_does_not_spend_a_round_or_lose_initial_verdict(tmp_path):
    raw, bp = static_blueprint()
    client = static_client(tmp_path, raw, bp, judge=[_revise(_judge_finding("task_goal"))],
                           editor=[dict(unresolved="")])
    with pytest.raises(UnverifiedAudit):
        audit(client, raw, bp, {"L01"})
    interrupted = read_json(tmp_path / "sessions/L01_audit.json")
    assert "status" not in interrupted and interrupted["audit_prompt_digest"] == b4_audit.b4_audit_prompt_digest()
    assert interrupted["edits_used"] == 0 and len(interrupted["rounds"]) == 1
    client = OfflineRepairClient(tmp_path, {
        EDIT_B4_SESSION: [dict(unresolved="The goal already expresses the requested deliverable.")],
        AUDIT_B4_SESSION: [B4_PASS],
    })
    audit(client, raw, bp, {"L01"})
    assert [system for _, system, _ in client.calls] == [EDIT_B4_SESSION, AUDIT_B4_SESSION]
    assert read_json(tmp_path / "sessions/L01_audit.json")["edits_used"] == 1


def test_unverified_and_quality_failure_in_one_batch_keep_all_evidence(tmp_path):
    raw, bp = static_blueprint()

    def judge(label, _):
        if "-L01-" in label:
            return _revise(_judge_finding("task_goal"))
        if "-L02-" in label:
            return {"decision": "invalid"}
        return B4_PASS

    client = static_client(tmp_path, raw, bp, judge=judge,
                           editor=lambda *_: dict(unresolved="The proposed goal would bias the reply."))
    with pytest.raises(UnverifiedAudit, match="L02"):
        audit(client, raw, bp)
    directory = tmp_path / "sessions"
    assert read_json(directory / "L01_audit.json")["edits_used"] == 3
    assert read_json(directory / "L02_audit.json")["pending"] is not None
    assert read_json(directory / "L03_audit.json")["rounds"][-1]["verdict"] == B4_PASS
    assert not (directory / "T01_audit.json").exists()


def test_unrelated_rule_change_keeps_public_input_and_regenerates_only_affected_rubrics(tmp_path):
    raw, bp = static_blueprint(2)
    audit(static_client(tmp_path, raw, bp), raw, bp)
    updated = deepcopy(bp)
    updated["b2"][0]["dimensions"][0]["prefer"] = "Choose the lowest cost."
    updated["dimension_ledger"]["W1_1"]["prefer"] = "Choose the lowest cost."
    client = static_client(tmp_path, raw, updated)
    audit(client, raw, updated)
    assert all(system != b4_sessions.SESSION_PROMPT for _, system, _ in client.calls)
    assert [label.split("-")[1] for label, system, _ in client.calls if system == b4_sessions.SESSION_RUBRIC] == [
        "L03", "L04", "T01",
    ]
    assert all("W2_1" not in md for _, _, md in client.calls)


def test_editor_can_target_current_fact_and_task_and_add_missing_obligation(tmp_path):
    raw, bp = static_blueprint()
    draft = asyncio.run(b4_sessions.run_b4_session(static_client(tmp_path, raw, bp),
                                                   b4_sessions.prepare_session_specs(raw, bp)[0]))
    fixed = deepcopy(draft)
    fixed["prompt"]["on_demand_facts"][0] = "The booking is not confirmed yet."
    fixed["rubric"]["task_items"][0]["requirement"] = "Compares the available studios."
    fixed["rubric"]["task_items"].append(dict(requirement="Explains the recommendation."))
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(*[_judge_finding(t) for t in ("on_demand_facts/1", "T1", "add_task_item")]),
                           B4_PASS],
        EDIT_B4_SESSION: [dict(record=fixed, summary="Corrected the fact and task coverage.")],
    })
    assert audit(client, raw, bp, {"L01"})[1] == [fixed]
    assert "a/prompt" in client.calls[-1][2] and "a/rubric" in client.calls[-1][2]
