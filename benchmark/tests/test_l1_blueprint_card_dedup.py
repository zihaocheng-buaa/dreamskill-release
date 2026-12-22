import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b4_audit import review_session
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient


REQUEST = "The crew starts at nine. Which loading slot should I book for the morning delivery?"
SCHEDULE_LINE = "07:30 — Bay A, uncovered"
SOURCE = f"Dispatch schedule:\n{SCHEDULE_LINE}\n08:00 — Bay B, covered"
SUMMARY = f"Quick recap: {SCHEDULE_LINE}; the covered bay is free at 08:00."


@pytest.fixture
def session():
    spec = dict(
        session_id="T14", phase="terminal", session_kind="reuse", workflow_step=4,
        workflow_name="Plan inbound deliveries", deliverable="Loading slot recommendation",
        query=REQUEST, materials=SOURCE, voice_samples=[], inactive_slots=[],
        active_slots=[dict(dimension_id="W1_1", state="reuse", scope="Booking viable delivery slots.",
                           prefer="Choose the covered bay.", source_session_ids=["L01"],
                           superseded_prefer=None, teaching_note=None)],
    )
    record = dict(
        session_id="T14", prompt=dict(initial_prompt=f"{REQUEST}\n{SUMMARY}\n\n{SOURCE}",
                                     task_goal="I need to choose a loading slot before nine.", on_demand_facts=[]),
        rubric=dict(task_items=[dict(requirement="Recommends an available slot before nine.")],
                    personalization_items=[dict(dimension_id="W1_1", requirement="Chooses covered Bay B.")],
                    teaching_notes=[]),
    )
    return spec, record


def test_remove_recap_without_removing_identical_schedule_line(tmp_path, session):
    spec, record = session
    finding = _judge_finding(
        "initial_prompt", "The recap repeats the schedule entries.",
        f"Delete '{SUMMARY}'. Retain {SOURCE} and both slots. Do not favor either slot.",
    )
    updated = deepcopy(record)
    updated["prompt"]["initial_prompt"] = f"{REQUEST}\n\n{SOURCE}"
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(finding), B4_PASS],
        EDIT_B4_SESSION: [dict(record=updated, summary="Deleted only the recap.")],
    })
    approved = asyncio.run(review_session(client, spec, record, audit_client=client))
    assert approved["prompt"]["initial_prompt"].count(SCHEDULE_LINE) == 1
    assert SOURCE in approved["prompt"]["initial_prompt"]
    assert json.loads(client.calls[1][2].partition("\n")[2])["findings"] == [finding]
    assert "Deleted only the recap." in client.calls[-1][2]
    assert "Quick recap:" in client.calls[-1][2].split("## Actual unified_diff")[1]


@pytest.mark.parametrize("skewed", [
    f"Dispatch schedule:\n{SCHEDULE_LINE}",
    "Dispatch schedule:\n08:00 — Bay B, covered (recommended)\n07:30 — Bay A, uncovered",
    "Dispatch schedule:\n07:30 — Bay A, unavailable\n08:00 — Bay B, covered",
])
def test_judge_rechecks_for_removed_or_skewed_competitors_even_when_editor_claims_success(tmp_path, session, skewed):
    spec, record = session
    record["prompt"]["initial_prompt"] += "\nChoose a covered bay."
    bad, fixed = deepcopy(record), deepcopy(record)
    bad["prompt"]["initial_prompt"] = f"{REQUEST}\n\n{skewed}"
    fixed["prompt"]["initial_prompt"] = f"{REQUEST}\n\n{SOURCE}"
    first = _revise(_judge_finding("initial_prompt", "Explicit selection.",
                                  f"Remove 'Choose a covered bay.' and the recap. Keep {SOURCE} without advice."))
    second = _revise(_judge_finding("initial_prompt", "The revised schedule is biased.",
                                   f"Restore {SOURCE} in the original order. Avoid adding recommendations."))

    def judge(label, md):
        if "audit-1-" in label:
            return first
        current = json.loads(md.split("## Current record\n")[1].split("\n\n## Prior audit rounds")[0])
        if "audit-2-" in label:
            assert current == bad
            assert "Both choices preserved." in md and "Choose a covered bay." in md
            assert json.dumps(skewed, ensure_ascii=False)[1:-1] in md.split("## Actual unified_diff")[1]
            return second
        assert current == fixed and "The revised schedule is biased." in md
        return B4_PASS

    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: judge,
        EDIT_B4_SESSION: [dict(record=bad, summary="Both choices preserved."),
                          dict(record=fixed, summary="Restored the complete schedule.")],
    })
    assert asyncio.run(review_session(client, spec, record, audit_client=client)) == fixed
    audit = read_json(tmp_path / "sessions/T14_audit.json")
    assert audit["edits_used"] == 2
    assert [r["verdict"]["decision"] for r in audit["rounds"]] == ["revise", "revise", "pass"]


def test_objection_can_redirect_card_correction_without_changing_the_source(tmp_path, session):
    spec, record = session
    record["prompt"]["task_goal"] = "I need to book a covered bay."
    fixed = deepcopy(record)
    fixed["prompt"]["task_goal"] = "I need a loading slot before nine."
    conflict = "Removing the roof information from the schedule would hide a viable alternative."
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(_judge_finding("initial_prompt")), _revise(_judge_finding("task_goal")), B4_PASS],
        EDIT_B4_SESSION: [dict(unresolved=conflict), dict(record=fixed, summary="Removed goal bias.")],
    })
    assert asyncio.run(review_session(client, spec, record, audit_client=client)) == fixed
    assert conflict in client.calls[2][2]
    audit = read_json(tmp_path / "sessions/T14_audit.json")
    assert audit["edits_used"] == 2
    objection = audit["rounds"][1]
    assert objection["candidate"] == record and objection["unified_diff"] == ""
    assert objection["unresolved"] == conflict
