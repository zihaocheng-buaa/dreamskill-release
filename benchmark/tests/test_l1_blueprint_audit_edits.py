import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b4_audit import review_session
from benchmark.l1_synthesis.blueprint.b4_audit_io import validate_session_audit
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit, compute_unified_field_diffs
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, DIRECTIVE, DRAFT, _judge_finding, _revise, _session
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient


@pytest.fixture
def session():
    spec, record = _session()
    spec.update(session_kind="reuse")
    spec["active_slots"][0].update(superseded_prefer=None, teaching_note=None)
    record["rubric"]["teaching_notes"] = []
    return spec, record


def test_one_editor_updates_opening_card_and_private_rubric_then_judge_sees_actual_diff(tmp_path, session):
    spec, record = session
    reviewed = deepcopy(record)
    reviewed["prompt"]["initial_prompt"] = record["prompt"]["initial_prompt"].removesuffix(DIRECTIVE)
    reviewed["prompt"]["task_goal"] = "I need a post for the club newsletter."
    reviewed["rubric"]["personalization_items"][0]["requirement"] = (
        "In the newsletter post, generalize the coach's identity and medical details.")
    public = _judge_finding("initial_prompt", "The final instruction discloses the handling choice.",
                            f"Remove '{DIRECTIVE}'. Keep the coach, injury, six-foot climb and venue facts. "
                            "Do not hint at how much to disclose.")
    finding = _revise(public, _judge_finding("task_goal"), _judge_finding("P_W1_1"))
    summary = "Removed a directive, aligned the goal and grounded the privacy choice."
    judge = OfflineRepairClient(tmp_path, {AUDIT_B4_SESSION: [finding, B4_PASS]})
    editor = OfflineRepairClient(tmp_path, {EDIT_B4_SESSION: [dict(record=reviewed, summary=summary)]})
    approved = asyncio.run(review_session(editor, spec, record, audit_client=judge))
    assert approved == reviewed and record["prompt"]["initial_prompt"].endswith(DIRECTIVE)
    assert DRAFT in approved["prompt"]["initial_prompt"]
    (_, system, md), = editor.calls
    request = json.loads(md.partition("\n")[2])
    assert system == EDIT_B4_SESSION and request["record"] == record
    assert request["findings"] == finding["findings"]
    assert "reason" not in request["spec"]["active_slots"][0]
    assert all("The finished post will be shared" not in text for _, _, text in judge.calls)
    diff = compute_unified_field_diffs(record, reviewed)
    last = judge.calls[-1][2]
    assert diff in last and summary in last and json.dumps(reviewed, ensure_ascii=False, indent=2) in last
    assert json.dumps(finding, ensure_ascii=False) in last
    state = read_json(tmp_path / "sessions/T14_audit.json")
    assert state["edits_used"] == 1 and state["rounds"][-1]["unified_diff"] == diff


@pytest.mark.parametrize("target", [
    "initial_prompt", "task_goal", "on_demand_facts", "on_demand_facts/1", "task_items",
    "add_task_item", "T1", "personalization_items", "P_W1_1", "teaching_notes",
])
def test_judge_can_request_local_fields(session, target):
    _, record = session
    record["prompt"]["on_demand_facts"] = ["I have been with this club for a year."]
    finding = _revise(_judge_finding(target))
    assert validate_session_audit(finding, record) == finding


@pytest.mark.parametrize("target", [
    "outline/query", "outline/materials", "outline/dimensions/W1_1", "T0", "T2",
    "P_W1_2", "W1_1", "on_demand_facts/1", "session_id",
])
def test_invalid_or_upstream_target_never_reaches_editor(tmp_path, session, target):
    client = OfflineRepairClient(tmp_path, {AUDIT_B4_SESSION: [_revise(_judge_finding(target))]})
    with pytest.raises(UnverifiedAudit, match="unknown target"):
        asyncio.run(review_session(client, *session, audit_client=client, max_validation_retries=0))
    state = read_json(tmp_path / "sessions/T14_audit.json")
    assert state["pending"]["candidate"] == session[1] and state["edits_used"] == 0
    assert len(client.calls) == 1


@pytest.mark.parametrize("field", ["task_items", "personalization_items"])
def test_invalid_removal_uses_technical_retry_and_preserves_authorized_scope(tmp_path, session, field):
    spec, record = session
    broken = deepcopy(record)
    broken["rubric"][field].clear()
    updated = deepcopy(record)
    updated["rubric"][field][0]["requirement"] += " Use equivalent wording."
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(_judge_finding(field)), B4_PASS],
        EDIT_B4_SESSION: [dict(record=broken, summary="Removed it."), dict(record=updated, summary="Clarified it.")],
    })
    assert asyncio.run(review_session(client, spec, record, audit_client=client)) == updated
    assert "## Validation Feedback" in client.calls[2][2]
    state = read_json(tmp_path / "sessions/T14_audit.json")
    assert state["edits_used"] == 1 and len(state["rounds"]) == 2


def test_recheck_can_find_independent_defect_and_uses_current_task_indices(tmp_path, session):
    spec, record = session
    record["rubric"]["task_items"].append(dict(requirement="Returns an unnecessarily exact word count."))
    record["prompt"]["on_demand_facts"] = ["Obsolete.", "Other fact."]
    first = deepcopy(record)
    first["rubric"]["task_items"].pop()
    first["prompt"]["on_demand_facts"].pop(0)
    final = deepcopy(first)
    final["prompt"]["on_demand_facts"].clear()
    final["rubric"]["personalization_items"][0]["requirement"] = "Generalizes personal details in the post."
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [
            _revise(_judge_finding("task_items"), _judge_finding("on_demand_facts")),
            _revise(_judge_finding("T2"), _judge_finding("on_demand_facts/2")),
            _revise(_judge_finding("P_W1_1"), _judge_finding("on_demand_facts")),
            B4_PASS,
        ],
        EDIT_B4_SESSION: [dict(record=first, summary="Removed duplicates."), dict(record=final, summary="Clarified.")],
    })
    assert asyncio.run(review_session(client, spec, record, audit_client=client, max_validation_retries=1)) == final
    assert "unknown target 'T2'" in client.calls[3][2]
    first_review, second_review = [json.loads(md.partition("\n")[2]) for _, system, md in client.calls
                                   if system == EDIT_B4_SESSION]
    assert "previous_review" not in first_review
    previous = second_review["previous_review"]
    assert previous["verdict"]["findings"] == first_review["findings"]
    assert previous["summary"] == "Removed duplicates."
    assert previous["unified_diff"] == compute_unified_field_diffs(record, first)
    assert second_review["authorized_targets"] == ["P_W1_1", "on_demand_facts"]
    assert "Removed duplicates." not in client.calls[-1][2] and "Clarified." in client.calls[-1][2]
    assert read_json(tmp_path / "sessions/T14_audit.json")["edits_used"] == 2


def test_editor_cannot_change_card_on_personal_finding(tmp_path, session):
    spec, record = session
    bad = deepcopy(record)
    bad["prompt"]["initial_prompt"] += " Remove all identifying facts."
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(_judge_finding("P_W1_1"))],
        EDIT_B4_SESSION: [dict(record=bad, summary="Changed the public request.")],
    })
    with pytest.raises(UnverifiedAudit, match="unauthorized edit to prompt.initial_prompt"):
        asyncio.run(review_session(client, spec, record, audit_client=client, max_validation_retries=0))
    state = read_json(tmp_path / "sessions/T14_audit.json")
    assert state["rounds"][0]["candidate"] == record and state["edits_used"] == 0
