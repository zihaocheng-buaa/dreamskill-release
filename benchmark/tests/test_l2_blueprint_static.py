import asyncio

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b4_flow import audit_sessions
from benchmark.l1_synthesis.blueprint.b4_sessions import run_b4_session
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l2_synthesis.blueprint.b4_prompts import (
    L2_AUDIT_B4_SESSION, L2_EDIT_B4_SESSION, L2_SESSION_PROMPT, L2_SESSION_RUBRIC_LEARNING,
    L2_SESSION_RUBRIC_TERMINAL,
)
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, _source
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l2_blueprint_fixtures import materialize


def _responses(records):
    by_sid = {record["session_id"]: record for record in records}

    def prompt(label, _):
        return by_sid[label.split("-")[1]]["prompt"]

    def rubric(label, _):
        draft = by_sid[label.split("-")[1]]["rubric"]
        items = draft["personalization_items"]
        if notes := draft["teaching_notes"]:
            items = [dict(item, teaching_note=note) for item, note in zip(items, notes, strict=True)]
        return dict(task_items=draft["task_items"], personalization_items=items)

    return {L2_SESSION_PROMPT: prompt, L2_SESSION_RUBRIC_LEARNING: rubric, L2_SESSION_RUBRIC_TERMINAL: rubric,
            L2_AUDIT_B4_SESSION: lambda *_: B4_PASS}


def test_local_feedback_stays_private_on_introduction_reuse_and_terminal(tmp_path):
    blueprint, _, records = materialize(2)
    raw = dict(_source(), voice_turn1_only_exclusion=True)
    private = raw["sessions"]["work/0"][0]["content"]
    raw["utterance_pool"].append(dict(ref=None, text=private))
    blueprint["b1"]["workflows"][0]["preferences"] = [dict(evidence=[dict(ref="work/0", turn=1)])]
    client = OfflineRepairClient(tmp_path, _responses(records))

    def run():
        return asyncio.run(audit_sessions(client, raw, blueprint, level=2, audit_client=client,
                                          session_concurrency=8, max_validation_retries=0))

    specs, approved = run()
    assert approved == records
    for spec, record in zip(specs, records, strict=True):
        assert spec["active_facts"] == [] and private not in spec["voice_samples"]
        notes = [slot["teaching_note"] for slot in spec["active_slots"]]
        if spec["phase"] == "learning":
            assert notes == record["rubric"]["teaching_notes"] and all(notes)
        else:
            assert all(note is None for note in notes)
            assert all(len(slot["source_session_ids"]) >= 2 for slot in spec["active_slots"])
    for label, system, payload in client.calls:
        assert private not in payload and "Ongoing habit" not in payload
        if system == L2_SESSION_PROMPT:
            assert "Private decision" not in payload and "Maple Hall" not in payload and "W1_" not in payload
        if label.startswith("b4-L01"):
            assert "Private decision 2" not in payload
        if label.startswith("b4-T"):
            assert "Maple Hall" not in payload
    client.calls.clear()
    assert run() == (specs, approved)
    assert not client.calls


@pytest.mark.parametrize("field", ["initial_prompt", "teaching_note"])
def test_private_identifier_cannot_escape_through_a_card_or_correction(tmp_path, field):
    _, specs, records = materialize(2)
    record = records[2]
    if field == "initial_prompt":
        record["prompt"][field] = "Please consider W1_1 for the booking."
    else:
        record["rubric"]["teaching_notes"][0] = "请使用P_W1_1。"
    client = OfflineRepairClient(tmp_path, _responses(records))
    with pytest.raises(UnverifiedAudit, match="private dimension IDs"):
        asyncio.run(run_b4_session(client, specs[2], max_validation_retries=0))
    assert not (tmp_path / "sessions/L03.json").exists()


@pytest.mark.parametrize("learning", [True, False])
def test_misplaced_or_missing_local_note_is_not_a_valid_rubric(tmp_path, learning):
    _, specs, records = materialize(2)
    spec = specs[2] if learning else specs[-1]
    responses = _responses(records)
    prompt = L2_SESSION_RUBRIC_LEARNING if learning else L2_SESSION_RUBRIC_TERMINAL
    draft = responses[prompt](f"b4-{spec['session_id']}", "")
    if learning:
        del draft["personalization_items"][0]["teaching_note"]
    else:
        draft["personalization_items"][0]["teaching_note"] = "Move the booking to East Gallery."
    responses[prompt] = [draft]
    client = OfflineRepairClient(tmp_path, responses)
    with pytest.raises(UnverifiedAudit):
        asyncio.run(run_b4_session(client, spec, max_validation_retries=0))
    assert not (tmp_path / "sessions" / f"{spec['session_id']}.json").exists()


def test_review_of_one_reused_choice_cannot_rewrite_a_second_lesson(tmp_path):
    blueprint, _, records = materialize(2)
    first, second = records[2]["rubric"]["teaching_notes"]
    revised = "Recommend East Gallery for the studio booking."
    finding = dict(target="teaching_note/W1_1", evidence=f"{first} names a different venue.",
                   change="Use the current booking.")
    responses = _responses(records)
    responses[L2_AUDIT_B4_SESSION] = [dict(decision="revise", findings=[finding]), B4_PASS]
    responses[L2_EDIT_B4_SESSION] = [
        dict(record=dict(session_id="L03", rubric=dict(teaching_notes=[revised, note])), summary="Fix the venue.")
        for note in ("Remove the quote.", second)
    ]
    client = OfflineRepairClient(tmp_path, responses)
    _, approved = asyncio.run(audit_sessions(client, _source(), blueprint, level=2, audit_client=client,
                                              session_ids={"L03"}, session_concurrency=1, max_validation_retries=1))
    assert approved[0]["rubric"]["teaching_notes"] == [revised, second]
    error, = (tmp_path / "validation_errors").glob("*.json")
    assert "unauthorized edit to teaching_note/W1_2" in read_json(error)["error"]
    receipt = read_json(tmp_path / "sessions/L03_audit.json")
    assert receipt["edits_used"] == 1 and receipt["rounds"][-1]["verdict"] == B4_PASS
