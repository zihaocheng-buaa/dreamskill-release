import asyncio
from copy import deepcopy
import json
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import load_persona_source, load_session_evidence
from benchmark.l1_synthesis.blueprint.b4_sessions import (
    matches_frozen_session_checkpoint, prepare_session_specs, run_b4_selected_sessions, run_b4_session,
    session_candidate_checkpoint,
)
from benchmark.l1_synthesis.blueprint.b4_verify import review_inputs
from benchmark.l1_synthesis.blueprint.contracts import ActiveSlot, QualityFailure, UnverifiedAudit
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, _card
from benchmark.tests.l1_blueprint_static_fixtures import audit, static_blueprint, static_client


@pytest.mark.parametrize("legacy", [False, True])
def test_blind_card_and_effective_rubric_inputs(tmp_path, legacy):
    raw, bp = static_blueprint()
    dim = bp["b2"][0]["dimensions"][0]
    old, new = dim["earlier_prefer"], dim["prefer"]
    if legacy:
        bp["learning_sessions"][0]["dimensions"][0]["earlier_prefer"] = dim.pop("earlier_prefer")
        for item in bp["dimension_ledger"].values():
            item.pop("earlier_prefer")
    for row in bp["learning_sessions"] + bp["terminal_sessions"]:
        row["dimensions"][0]["reason"] = "Always choose the first example."
    specs = prepare_session_specs(raw, bp)
    client = static_client(tmp_path, raw, bp)
    client.responses[SESSION_PROMPT] = lambda *_: _card("Finalized request.")
    for i, spec in enumerate(specs):
        slot = spec["active_slots"][0]
        assert set(slot) == set(ActiveSlot.__annotations__)
        assert slot["prefer"] == (old if i < 2 else new)
        assert slot["superseded_prefer"] == (None if i < 2 else old)
        assert spec["identity_facts"] == ["User's name: Lee"]
        assert ("User's name: Lee" in spec["active_facts"])
        record = asyncio.run(run_b4_session(client, spec))
        assert record["rubric"]["teaching_notes"] == [
            s["teaching_note"] for s in spec["active_slots"] if s["teaching_note"]
        ]
        (_, card, public), (_, author, private) = client.calls[-2:]
        assert card == SESSION_PROMPT and author == SESSION_RUBRIC
        assert slot["scope"] in public and new not in public and old not in public
        assert "prefer" not in public.casefold()
        assert "Target Deliverable" not in public
        assert public.index(spec["query"]) < public.index("## Workflow reference for response medium only")
        assert spec["query"] in private and spec["materials"] not in private
        assert "Materials Specification" not in private and "Draft Request (task scope only)" in private
        assert "Always choose" not in public + private + json.dumps(review_inputs(spec, specs))
        assert "Expected Application" not in private and "reason" not in private
        assert record["prompt"]["initial_prompt"] in private and spec["session_kind"] in private
        assert f"Prefer: {slot['prefer']}" in private
        assert (f"Superseded Earlier Rule (must score fail if followed instead of Prefer): {old}" in private) == (i >= 2)
        if i < 2:
            assert new not in private


def test_replay_uses_only_frozen_opening_and_generates_a_new_rubric(tmp_path):
    raw, bp = static_blueprint()
    spec = prepare_session_specs(raw, bp)[-1]
    client = static_client(tmp_path, raw, bp)
    draft = asyncio.run(run_b4_session(client, spec))
    seed = session_candidate_checkpoint(spec, draft)
    del seed["rubric"]
    another = static_client(tmp_path / "replay", raw, bp)
    replay = asyncio.run(run_b4_session(another, spec, previous=seed))
    assert replay["prompt"] == draft["prompt"]
    assert [system for _, system, _ in another.calls] == [SESSION_RUBRIC]


def test_parallel_batches_keep_static_reviews_local_to_each_session(tmp_path):
    raw, bp = static_blueprint(2)
    client = static_client(tmp_path, raw, bp)
    started, finished = set(), set()
    both = asyncio.Event()
    terminals, together = set(), asyncio.Event()
    request = client.ask_messages

    async def observe(label, messages, **kwargs):
        sid = label.split("-")[1]
        if "-audit-" in label and sid.startswith("L"):
            started.add(sid)
            if len(started) == len(bp["learning_sessions"]):
                both.set()
            await asyncio.wait_for(both.wait(), timeout=3)
            finished.add(sid)
        if sid.startswith("T"):
            assert len(finished) == len(bp["learning_sessions"])
            if "-audit-" in label:
                terminals.add(sid)
                if terminals == {"T01", "T02"}:
                    together.set()
                await asyncio.wait_for(together.wait(), timeout=3)
        return await request(label, messages, **kwargs)

    client.ask_messages = observe
    specs, records = audit(client, raw, bp)
    assert together.is_set()
    first, second = [md for label, system, md in sorted(client.calls)
                     if system == AUDIT_B4_SESSION and "-T" in label]
    for md in (first, second):
        assert md.index("- Draft Request:") < md.index("## Workflow reference for response medium only")
    for spec, record in zip(specs, records, strict=True):
        if spec["phase"] == "learning":
            text = record["prompt"]["initial_prompt"]
            assert text not in first and text not in second
            assert spec["materials"] not in first and spec["materials"] not in second
    client.calls.clear()
    assert audit(client, raw, bp) == (specs, records) and not client.calls
    spec = next(s for s in specs if s["session_id"] == "L04")
    assert spec["session_kind"] == "reuse"
    changed = deepcopy(records[3])
    changed["prompt"]["initial_prompt"] += " Full revised event details. " + "X" * 360 + " End of brief."
    write_json(tmp_path / "sessions/L04.json", session_candidate_checkpoint(spec, changed))
    client.ask_messages = request
    assert audit(client, raw, bp, {"p7_L04"})[1] == [changed]
    assert [(label.split("-")[1], system) for label, system, _ in client.calls] == [
        ("L04", AUDIT_B4_SESSION),
    ]
    assert json.dumps(changed["prompt"]["initial_prompt"]) in client.calls[-1][2]
    client.calls.clear()
    audit(client, raw, bp)
    assert not client.calls


@pytest.mark.parametrize("passed", [True, False])
def test_crash_after_third_edit_resumes_only_pending_judge_and_never_resets(tmp_path, passed):
    raw, bp = static_blueprint()
    revise = _revise(_judge_finding("T1"))

    def judge(label, md):
        if "-audit-4-" in label:
            raise RuntimeError("interrupted before verdict")
        return revise

    def editor(label, md):
        record = json.loads(md.split("\n", 1)[1])["record"]
        record["rubric"]["task_items"][0]["requirement"] += " Updated."
        return dict(record=record, summary="Clarified task.")

    client = static_client(tmp_path, raw, bp, judge=judge, editor=editor)
    with pytest.raises(RuntimeError, match="interrupted"):
        audit(client, raw, bp, {"L01"})
    path = tmp_path / "sessions/L01_audit.json"
    interrupted = read_json(path)
    assert interrupted["edits_used"] == 2 and interrupted["pending"]["summary"] == "Clarified task."
    assert [sys for _, sys, _ in client.calls].count(EDIT_B4_SESSION) == 3
    resumed = OfflineRepairClient(tmp_path, {AUDIT_B4_SESSION: [B4_PASS if passed else revise]})
    if passed:
        assert audit(resumed, raw, bp, {"L01"})[1] == [interrupted["pending"]["candidate"]]
    else:
        with pytest.raises(QualityFailure, match="after 3 edits"):
            audit(resumed, raw, bp, {"L01"})
    assert len(resumed.calls) == 1 and interrupted["pending"]["unified_diff"] in resumed.calls[0][2]
    assert read_json(path)["edits_used"] == 3 and read_json(path)["pending"] is None
    if passed:
        audit(resumed, raw, bp, {"L01"})
    else:
        with pytest.raises(QualityFailure):
            audit(resumed, raw, bp, {"L01"})
    assert len(resumed.calls) == 1


def test_new_audit_template_rechecks_approval_without_a_fourth_edit(tmp_path, monkeypatch):
    from benchmark.l1_synthesis.blueprint import b4_audit

    raw, bp = static_blueprint()
    revise = _revise(_judge_finding("T1"))
    client = static_client(tmp_path, raw, bp, judge=[revise] * 3 + [B4_PASS],
                           editor=lambda *_: dict(unresolved="Existing requirement is in the request."))
    audit(client, raw, bp, {"L01"})
    revised = AUDIT_B4_SESSION + "\nCheck for a missing task requirement."
    monkeypatch.setattr(b4_audit, "AUDIT_B4_SESSION", revised)
    resumed = OfflineRepairClient(tmp_path, {revised: [revise]})
    with pytest.raises(QualityFailure, match="after 3 edits"):
        audit(resumed, raw, bp, {"L01"})
    assert [system for _, system, _ in resumed.calls] == [revised]
    state = read_json(tmp_path / "sessions/L01_audit.json")
    assert state["edits_used"] == 3 and len(state["rounds"]) == 5


def test_technical_interruption_blocks_terminal_and_keeps_other_learning_approvals(tmp_path):
    raw, bp = static_blueprint()
    client = static_client(tmp_path, raw, bp, judge=lambda label, _: {} if "L02" in label else B4_PASS)
    with pytest.raises(UnverifiedAudit):
        audit(client, raw, bp)
    assert not list((tmp_path / "sessions").glob("T*"))
    client = static_client(tmp_path, raw, bp)
    audit(client, raw, bp)
    assert [label.split("-")[1] for label, sys, _ in client.calls if sys == AUDIT_B4_SESSION] == ["L02", "T01"]


def test_frozen_published_checkpoint_digests():
    source = Path.home() / "Documents/ChatGPT/DreamSkill/workspace/b4-dataset-v2-2p-20261205"
    if not source.is_dir():
        pytest.skip("historical published run unavailable")
    for path in sorted((source / "personas").glob("*/blueprint.json")):
        folder, _, dataset, specs = load_persona_source(source, read_json(path)["pid"])
        records, _ = load_session_evidence(folder, dataset, specs, specs, bind_source=True)
        assert len(records) == len(specs) > 0
        spec = specs[0]
        saved = read_json(folder / "sessions" / f"{spec['session_id']}.json")
        assert matches_frozen_session_checkpoint(spec, saved)
        assert not matches_frozen_session_checkpoint(spec, dict(saved, rubric_digest="stale"))


@pytest.mark.parametrize("sibling_state", ["passed", "interrupted", "failed"])
def test_selected_session_isolates_sibling_terminal_even_when_an_opening_changes(tmp_path, sibling_state):
    raw, bp = static_blueprint()
    bp["terminal_sessions"].append(dict(bp["terminal_sessions"][0], session_id="T02", public_session_id="p7_T02",
                                         workflow_step=2, query="Choose a venue for the evening fundraiser."))
    both = asyncio.Event()
    started = set()
    client = static_client(tmp_path, raw, bp)
    ask = client.ask_messages

    async def observe(label, messages, **kwargs):
        if "-T" in label and "-audit-" in label:
            started.add(label.split("-")[1])
            if started == {"T01", "T02"}:
                both.set()
            await asyncio.wait_for(both.wait(), timeout=3)
        return await ask(label, messages, **kwargs)

    client.ask_messages = observe
    audit(client, raw, bp)
    assert both.is_set()
    sibling = tmp_path / "sessions/T02_audit.json"
    if sibling_state != "passed":
        bp["terminal_sessions"][1]["query"] += " Include pricing."
        malformed = sibling_state == "interrupted"
        responses = [{}] if malformed else [_revise(_judge_finding("T1"))] * 4
        invalid = static_client(tmp_path, raw, bp, judge=responses,
                                editor=lambda *_: dict(unresolved="This is already checked."))
        with pytest.raises(UnverifiedAudit if malformed else QualityFailure):
            audit(invalid, raw, bp, {"T02"})
    saved = sibling.read_bytes()
    client = static_client(tmp_path, raw, bp)
    for sid in ("T01", "L04"):
        record, = asyncio.run(run_b4_selected_sessions(client, raw, bp, {sid}))
        assert record["session_id"] == sid and not client.calls
        assert sibling.read_bytes() == saved
    path = tmp_path / "sessions/L04.json"
    changed = read_json(path)
    changed["prompt"]["initial_prompt"] += " Parking is available."
    write_json(path, changed)
    asyncio.run(run_b4_selected_sessions(client, raw, bp, {"L04"}))
    assert [(label.split("-")[1], system) for label, system, _ in client.calls] == [
        ("L04", SESSION_RUBRIC), ("L04", AUDIT_B4_SESSION),
    ]
    assert sibling.read_bytes() == saved


def test_selected_learning_resume_only_rechecks_the_interrupted_session(tmp_path):
    raw, bp = static_blueprint(2)
    audit(static_client(tmp_path, raw, bp), raw, bp)
    for index in (3, 7):
        bp["learning_sessions"][index]["query"] += " Include the revised venue list."
    selected = {"L04", "L08"}
    terminal = tmp_path / "sessions/T01_audit.json"
    original = terminal.read_bytes()
    client = static_client(tmp_path, raw, bp, judge=lambda label, _: {} if "-L08-" in label else B4_PASS)
    with pytest.raises(UnverifiedAudit):
        audit(client, raw, bp, selected)
    directory = tmp_path / "sessions"
    assert read_json(directory / "L04_audit.json")["status"] == "passed"
    assert terminal.read_bytes() == original
    resumed = static_client(tmp_path, raw, bp)
    audit(resumed, raw, bp, selected)
    assert [label.split("-")[1] for label, _, _ in resumed.calls] == ["L08"]
    assert terminal.read_bytes() == original
    audit(OfflineRepairClient(tmp_path), raw, bp, selected)


def test_interrupted_terminal_recheck_only_resumes_for_that_terminal(tmp_path):
    raw, bp = static_blueprint()
    audit(static_client(tmp_path, raw, bp), raw, bp)
    bp["terminal_sessions"][0]["query"] += " Include the revised venue list."
    client = static_client(tmp_path, raw, bp, judge=lambda label, _: {} if "-T01-" in label else B4_PASS)
    with pytest.raises(UnverifiedAudit):
        audit(client, raw, bp, {"T01"})
    path = tmp_path / "sessions/T01_audit.json"
    interrupted = read_json(path)
    assert interrupted["pending"] is not None
    opening = read_json(tmp_path / "sessions/L04.json")["prompt"]["initial_prompt"]
    assert opening not in json.dumps(interrupted["source"]["context"])
    audit(OfflineRepairClient(tmp_path), raw, bp, {"L04"})
    assert read_json(path) == interrupted
    resumed = OfflineRepairClient(tmp_path, {AUDIT_B4_SESSION: [B4_PASS]})
    audit(resumed, raw, bp, {"T01"})
    assert [label for label, _, _ in resumed.calls] == ["b4-T01-audit-2-1"]
    approved = read_json(path)
    assert approved["pending"] is None and approved["status"] == "passed"
    assert approved["rounds"][-1]["candidate"] == interrupted["pending"]["candidate"]
    audit(OfflineRepairClient(tmp_path), raw, bp, {"T01"})
