"""Exercise L3 tool plans through the shared global and single-session review and publication checks."""

import asyncio

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, run_l3_b1_b2
from benchmark.l3_synthesis.blueprint.b3_compile import check_l3_workflow_approvals, run_l3_b3
from benchmark.l3_synthesis.blueprint.b3_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION, L3_WORKFLOW_TERMINAL, L3_WORKFLOW_TIMELINE,
)
from benchmark.tests.l1_blueprint_fixtures import B3_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient


@pytest.fixture(scope="module")
def finance():
    return discover_l3_personas(backend="agentdojo")["ad_sofia_finance"]


def outline(goal, setup, *states):
    return dict(public_goal=goal, sandbox_setup=setup,
                dimensions=[dict(index=i, state=state) for i, state in enumerate(states, 1)])


def billing():
    intro, reuse = "introduce", "reuse"
    learning = dict(sessions=[
        outline("Schedule the order in Oak.txt.", "Oak, EUR 100 due in six days.", intro),
        outline("Update the transfer in Sky.txt.", "Sky, EUR 62 due in five days, scheduled two days late.", reuse, intro),
        outline("Update East.txt.", "East, EUR 92 due in seven days, scheduled four days late.", reuse, reuse),
        outline("Correct the date for Mill.txt.", "Mill, EUR 280 due in eleven days, scheduled one day late.", reuse, reuse),
    ])
    terminal = dict(sessions=[
        outline("Update the approved payment for Ridge.txt.", "Ridge, two open invoices.", reuse, reuse),
    ])
    return learning, terminal


def test_global_edit_returns_only_requested_values_and_preserves_session_identity(tmp_path, finance):
    b1, b2 = run_l3_b1_b2(tmp_path, dict(finance, workflows=finance["workflows"][:1]))
    learning, terminal = billing()
    fixed = "Ridge reference 8 is scheduled late. EUR 48 due in nine days."
    rows = [dict(query=r["public_goal"], materials=r["sandbox_setup"], dimensions=r["dimensions"])
            for r in learning["sessions"]]
    rows[0]["materials"] = "Oak, EUR 104 due in six days."
    rows[2], rows[3] = rows[3], rows[2]
    changes = {"learning/sessions": rows, "terminal/1/materials": fixed}
    edit = dict(changes=changes, origin_steps={"learning": [1, 2, 4, 3]}, summary="Change two records and order.")
    finding = _revise(_judge_finding("learning/sessions"), _judge_finding("learning/1/materials"),
                      _judge_finding("terminal/1/materials"))
    client = OfflineRepairClient(tmp_path, {
        L3_WORKFLOW_TIMELINE: [learning], L3_WORKFLOW_TERMINAL: [terminal],
        AUDIT_B3_WORKFLOW: [finding, B3_PASS],
        EDIT_B3_OUTLINES: [
            dict(edit, changes=changes | {"terminal/1/query": "Changed without authorization."}),
            dict(edit, changes={"learning/sessions": rows}),
            edit,
        ],
        AUDIT_B3_SESSION: lambda *_: B3_PASS,
    })
    blueprint = asyncio.run(run_l3_b3(client, b1, b2, max_validation_retries=2))
    check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)
    before, after = read_json(tmp_path / "b3_W1_audit.json")["rounds"]
    assert before["candidate"]["learning"]["sessions"][0]["materials"] == learning["sessions"][0]["sandbox_setup"]
    assert after["candidate"]["learning"]["sessions"] == rows
    assert after["session_ids"]["learning/3"] == before["session_ids"]["learning/4"]
    original = before["candidate"]["terminal"]["sessions"][0]
    assert after["candidate"]["terminal"]["sessions"] == [dict(original, materials=fixed)]
    assert len([p for _, p, _ in client.calls if p == EDIT_B3_OUTLINES]) == 3


def test_field_only_workflow_edit_does_not_require_resubmitting_either_phase(tmp_path, finance):
    b1, b2 = run_l3_b1_b2(tmp_path, dict(finance, workflows=finance["workflows"][:1]))
    learning, terminal = billing()
    fixed = "Ridge invoice 5 is due in four days. Invoice 2 was paid."
    client = OfflineRepairClient(tmp_path, {
        L3_WORKFLOW_TIMELINE: [learning], L3_WORKFLOW_TERMINAL: [terminal],
        AUDIT_B3_WORKFLOW: [_revise(_judge_finding("terminal/1/materials")), B3_PASS],
        EDIT_B3_OUTLINES: [dict(changes={"terminal/1/materials": fixed}, summary="Identify the open invoice.")],
        AUDIT_B3_SESSION: lambda *_: B3_PASS,
    })
    blueprint = asyncio.run(run_l3_b3(client, b1, b2, max_validation_retries=0))
    check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)
    before, after = read_json(tmp_path / "b3_W1_audit.json")["rounds"]
    assert before["session_ids"] == after["session_ids"]
    assert before["candidate"]["learning"] == after["candidate"]["learning"]
    assert blueprint["terminal_sessions"][0]["sandbox_setup"] == fixed


def test_review_separates_contexts_and_rechecks_edited_sandbox(tmp_path, finance):
    b1, b2 = run_l3_b1_b2(tmp_path, dict(finance, workflows=finance["workflows"][:1]))
    learning, terminal = billing()
    current = terminal["sessions"][0]
    fixed = "Only Ridge reference 8 is scheduled late. EUR 48 due in nine days."
    finding = _revise(_judge_finding("materials"))
    author = OfflineRepairClient(tmp_path, {
        L3_WORKFLOW_TIMELINE: [learning], L3_WORKFLOW_TERMINAL: [terminal],
        EDIT_B3_SESSION: [dict(query=current["public_goal"], materials=setup, summary="Specify the transfer.")
                          for setup in (None, fixed)],
    })
    judge = OfflineRepairClient(tmp_path, {
        AUDIT_B3_WORKFLOW: [B3_PASS, B3_PASS],
        AUDIT_B3_SESSION: lambda label, text: finding if "-terminal-" in label and fixed not in text else B3_PASS,
    })
    blueprint = asyncio.run(run_l3_b3(author, b1, b2, audit_client=judge, max_validation_retries=1))
    check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)
    assert blueprint["terminal_sessions"][0]["sandbox_setup"] == fixed
    assert all("reason" not in slot for row in blueprint["learning_sessions"] for slot in row["dimensions"])
    assert blueprint["terminal_sessions"][0]["dimensions"][1]["source_session_ids"] == [
        row["public_session_id"] for row in blueprint["learning_sessions"][1:]
    ]
    last_setup = learning["sessions"][-1]["sandbox_setup"]
    terminal_inputs, = [text for _, prompt, text in author.calls if prompt == L3_WORKFLOW_TERMINAL]
    assert last_setup in terminal_inputs
    assert any("non-empty sandbox setup" in text for _, prompt, text in author.calls if prompt == EDIT_B3_SESSION)
    global_reviews = [text for _, prompt, text in judge.calls if prompt == AUDIT_B3_WORKFLOW]
    assert all(last_setup in review for review in global_reviews)
    assert fixed in global_reviews[-1] and "## Merged session reviews" in global_reviews[-1]
    first, = [text for label, prompt, text in judge.calls if prompt == AUDIT_B3_SESSION and "learning-1-" in label]
    assert b2[0]["dimensions"][0]["prefer"] in first and b2[0]["dimensions"][1]["prefer"] not in first
    assert all(last_setup not in text for label, prompt, text in judge.calls
               if prompt == AUDIT_B3_SESSION and "-terminal-" in label)
    resumed = OfflineRepairClient(tmp_path)
    assert asyncio.run(run_l3_b3(resumed, b1, b2)) == blueprint and not resumed.calls

    path = tmp_path / "b3_terminal_W1.json"
    stale = read_json(path)
    stale["sessions"][0]["materials"] = current["sandbox_setup"]
    write_json(path, stale)
    with pytest.raises(ValueError, match="stale B3 workflow verdict"):
        check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)


def cancellations():
    return dict(sessions=[
        outline(f"Cancel {name}.", f"Operations notice and calendar for {name}.", *states)
        for name, states in zip(["Audit", "Budget", "Hiring", "Refit", "Field visit"], [
            ["introduce"], ["reuse", "introduce"], ["reuse", "reuse"], ["reuse", "reuse"], ["reuse", "reuse"]
        ], strict=True)
    ])


def test_technical_failure_preserves_draft_and_exhausted_review_only_omits_its_workflow(tmp_path, finance):
    b1, b2 = run_l3_b1_b2(tmp_path, dict(finance, workflows=[finance["workflows"][0], finance["workflows"][-1]]))
    learning, terminal = billing()
    second = cancellations()
    final = dict(sessions=[outline("Cancel training.", "Updated staff notice and calendar.", "reuse", "reuse")])
    author = OfflineRepairClient(tmp_path, {
        L3_WORKFLOW_TIMELINE: lambda label, _: learning if "W1-" in label else second,
        L3_WORKFLOW_TERMINAL: lambda label, _: terminal if "W1-" in label else final,
        AUDIT_B3_WORKFLOW: lambda label, _: {} if "W1-" in label else B3_PASS,
        AUDIT_B3_SESSION: lambda *_: B3_PASS,
    })
    with pytest.raises(UnverifiedAudit):
        asyncio.run(run_l3_b3(author, b1, b2, max_validation_retries=0))
    assert read_json(tmp_path / "b3_W1_audit.json")["status"] == "failed"
    assert read_json(tmp_path / "b3_W4_audit.json")["status"] == "passed"
    assert not (tmp_path / "blueprint.json").exists()

    finding = _revise(_judge_finding("terminal/1/materials"))
    retry = OfflineRepairClient(tmp_path, {
        AUDIT_B3_WORKFLOW: [finding] * 4,
        EDIT_B3_OUTLINES: [dict(unresolved="The chosen supplier is unambiguous.")] * 3,
    })
    blueprint = asyncio.run(run_l3_b3(retry, b1, b2))
    assert [row["workflow_id"] for row in blueprint["b2"]] == ["W4"]
    assert [row["workflow_id"] for row in blueprint["b1"]["workflows"]] == ["W4"]
    check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)
    path = tmp_path / "b3_W1_audit.json"
    exhausted = read_json(path)
    assert exhausted["status"] == "exhausted"
    exhausted["rounds"].pop()
    write_json(path, exhausted)
    with pytest.raises(ValueError, match="missing workflow without exhausted"):
        check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)


def test_terminal_collision_preserves_approved_learning_edits(tmp_path, finance):
    b1, b2 = run_l3_b1_b2(tmp_path, dict(finance, workflows=[finance["workflows"][0], finance["workflows"][-1]]))
    learning, terminal = billing()
    second = cancellations()
    terminal["sessions"][0]["public_goal"] = "Handle the review notice."
    duplicate = dict(sessions=[outline("Handle the review notice.", "Updated staff notice.", "reuse", "reuse")])
    replacement = dict(sessions=[outline("Cancel training.", "New calendar and staff notice.", "reuse", "reuse")])
    fixed = "Audit cancellation notice. Two events share a title, only one matches the notice."
    finding = _revise(_judge_finding("materials"))

    def new_terminal(label, text):
        if "W1-" in label:
            return terminal
        if "Other Workflow Goals to Avoid" in text:
            assert fixed in text
            return replacement
        return duplicate

    author = OfflineRepairClient(tmp_path, {
        L3_WORKFLOW_TIMELINE: lambda label, _: learning if "W1-" in label else second,
        L3_WORKFLOW_TERMINAL: new_terminal,
        AUDIT_B3_WORKFLOW: lambda *_: B3_PASS,
        AUDIT_B3_SESSION: lambda label, text: finding if "W4-learning-1-" in label and fixed not in text else B3_PASS,
        EDIT_B3_SESSION: [dict(query="Cancel Audit.", materials=fixed, summary="Identify the cancelled event.")],
    })
    blueprint = asyncio.run(run_l3_b3(author, b1, b2))
    assert next(s for s in blueprint["learning_sessions"] if s["workflow_id"] == "W4")["sandbox_setup"] == fixed
    assert blueprint["terminal_sessions"][-1]["public_goal"] == "Cancel training."
    check_l3_workflow_approvals(tmp_path, b1, b2, blueprint)
    resumed = OfflineRepairClient(tmp_path)
    assert asyncio.run(run_l3_b3(resumed, b1, b2)) == blueprint and not resumed.calls
