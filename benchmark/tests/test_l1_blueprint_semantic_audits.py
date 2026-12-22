import asyncio
from collections import Counter
from copy import deepcopy

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import run_b2_workflow
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b3_audit_history import edits_used
from benchmark.l1_synthesis.blueprint.b3_terminal import run_b3_terminal_workflow
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit, compute_unified_field_diffs
from benchmark.l1_synthesis.blueprint.prompts import AUDIT_B2_WORKFLOW, WORKFLOW_FINAL
from benchmark.tests.l1_blueprint_fixtures import (
    B3_PASS, _b1, _b2_audit, _final, _judge_finding, _revise,
)
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l1_blueprint_replay import make_spec97_b3_outlines
from benchmark.tests.l1_blueprint_b3_fixtures import audit_client, frozen_b2, plan_edit, review, session_edit


def test_b2_missing_or_stale_approval_does_not_admit_workflow(tmp_path):
    path = tmp_path / "run"
    b1 = _b1()
    wf = b1["workflows"][0]
    client = OfflineRepairClient(path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit()]})
    original = asyncio.run(run_b2_workflow(client, b1, wf))
    saved = path / "b2_W1_audit.json"
    assert read_json(saved)["audit_passed"]
    saved.unlink()
    failed = _b2_audit()
    failed.update(decision="revise", coherence_ok=False, revision_instructions="Use independent decisions.")
    client = OfflineRepairClient(path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [failed]})
    with pytest.raises(ValueError, match="still requires revision"):
        asyncio.run(run_b2_workflow(client, b1, wf, max_audit_revisions=0))
    assert not read_json(saved)["audit_passed"]
    write_json(saved, dict(rounds=[dict(candidate=dict(_final(), queries=[]), audit=_b2_audit())], audit_passed=True))
    client = OfflineRepairClient(path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [dict(decision="pass")]})
    with pytest.raises(UnverifiedAudit, match="B2 audit unverified"):
        asyncio.run(run_b2_workflow(client, b1, wf, max_validation_retries=0))
    assert read_json(path / "b2_W1.json") == original
    assert [prompt for _, prompt, _ in client.calls] == [WORKFLOW_FINAL, AUDIT_B2_WORKFLOW]


def test_global_repair_precedes_session_judges_and_binds_the_real_diff(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    changed = plan_edit(learning, terminal, "learning", 1, query="Which space suits the rehearsal?")
    changed["terminal"]["sessions"][0]["materials"] = "Hotel, Park and Pier quotes."
    incorrect = deepcopy(changed)
    incorrect["learning"]["sessions"][1]["query"] = "An unrelated change."
    finding = _revise(_judge_finding("learning/1/query"), _judge_finding("terminal/1/materials"))
    client = audit_client(tmp_path, plans=[finding, B3_PASS], global_edits=[incorrect, changed])
    b2, before_test, tests = review(client, retries=1)
    assert before_test["sessions"][0]["query"] == "Which space suits the rehearsal?"
    assert tests["sessions"][0]["materials"] == "Hotel, Park and Pier quotes."
    calls = [prompt for _, prompt, _ in client.calls]
    assert calls[2:] == [AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_OUTLINES,
                         AUDIT_B3_WORKFLOW, *[AUDIT_B3_SESSION] * 5]
    assert "untargeted change to learning/2/query" in client.calls[4][2]
    assert learning["sessions"][1]["query"] in client.calls[4][2].partition("## Validation Feedback")[2]
    assert b2 == frozen_b2() and b2["dimensions"][0]["earlier_prefer"] in client.calls[3][2]
    diff = compute_unified_field_diffs(dict(learning=learning, terminal=terminal),
                                       dict(learning=changed["learning"], terminal=changed["terminal"]))
    assert diff in client.calls[5][2] and changed["summary"] in client.calls[5][2]
    assert changed["learning"]["sessions"][0]["query"] in client.calls[6][2]
    assert "An unrelated change." not in client.calls[5][2]
    assert edits_used(read_json(tmp_path / "b3_W1_audit.json")["rounds"]) == 1


def test_session_audit_and_editor_use_the_effective_rule_and_full_evidence(tmp_path):
    learning, _ = make_spec97_b3_outlines()
    original = learning["sessions"][1]
    revised = session_edit(original, materials="Complete prices and fit-out times.")
    finding = _judge_finding("materials", "Missing the competing quotes.", "Keep all prices and setup times.")
    client = audit_client(
        tmp_path, plans=[B3_PASS, B3_PASS],
        sessions=lambda label, _: _revise(finding) if "-learning-2-audit-1-" in label else B3_PASS,
        local_edits=[revised],
    )
    b2, result, _ = review(client)
    assert result["sessions"][1]["materials"] == revised["materials"]
    old = b2["dimensions"][0]["earlier_prefer"]
    final = b2["dimensions"][0]["prefer"]
    before, after = [md for label, p, md in client.calls if "-learning-2-" in label and p == AUDIT_B3_SESSION]
    assert old in before and final not in before and "learning/1" not in before
    assert revised["materials"] in after and original["materials"] in after and "unified_diff" in after
    editor, = [md for _, p, md in client.calls if p == EDIT_B3_SESSION]
    assert finding["evidence"] in editor and finding["change"] in editor and old in editor
    for prompt in (editor, before, after):
        assert original["query"] in prompt and final not in prompt
        assert all(row["query"] not in prompt for row in learning["sessions"] if row != original)
        assert "terminal/1" not in prompt and "source_steps" not in prompt and "source_session_ids" not in prompt
        assert not any(q["query"] in prompt for q in b2["queries"])
    for label, prompt, md in client.calls:
        if prompt == AUDIT_B3_SESSION and any(step in label for step in ("learning-3", "learning-4", "terminal-1")):
            assert final in md and old in md and "superseded_prefer" in md
    merged = [md for _, p, md in client.calls if p == AUDIT_B3_WORKFLOW][-1]
    assert finding["change"] in merged and revised["materials"] in merged


@pytest.mark.parametrize("level", ["workflow", "session"])
def test_preferences_are_frozen_and_never_referred_back(tmp_path, level):
    rejected = _revise(_judge_finding("preferences/W1_1"))
    client = audit_client(tmp_path, plans=[rejected] if level == "workflow" else [B3_PASS],
                          sessions=lambda *_: rejected)
    with pytest.raises(UnverifiedAudit, match="unknown target"):
        review(client, preference_feedback="Rewrite the preference.", force_rebuild=True)
    assert all(not label.startswith("b2") for label, _, _ in client.calls)
    assert read_json(tmp_path / "b3_W1_audit.json")["status"] == "failed"


def test_new_global_finding_after_merged_edits_does_not_need_attribution(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    local = session_edit(learning["sessions"][3], query="A revised photo studio comparison.")
    edited = plan_edit(learning, terminal, "terminal", 1, query="Recommend an auction venue for the board.")
    edited["learning"]["sessions"][3]["query"] = local["query"]
    client = audit_client(
        tmp_path, plans=[B3_PASS, _revise(_judge_finding("terminal/1/query")), B3_PASS],
        sessions=lambda label, _: _revise(_judge_finding("query")) if "-learning-4-audit-1-" in label else B3_PASS,
        local_edits=[local], global_edits=[edited],
    )
    _, revised, tests = review(client)
    assert revised["sessions"][3]["query"] == local["query"]
    assert tests["sessions"][0]["query"] == edited["terminal"]["sessions"][0]["query"]
    calls = Counter(label.split("-audit")[0] for label, p, _ in client.calls if p == AUDIT_B3_SESSION)
    assert calls == Counter({"b3-W1-learning-1": 1, "b3-W1-learning-2": 1, "b3-W1-learning-3": 1,
                             "b3-W1-learning-4": 2, "b3-W1-terminal-1": 2})
    assert sum(p == EDIT_B3_SESSION for _, p, _ in client.calls) == 1
    assert sum(p == EDIT_B3_OUTLINES for _, p, _ in client.calls) == 1


def test_global_repair_rechecks_only_the_changed_session(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    extra = dict(learning["sessions"][3], query="A separate production space.")
    learning["sessions"].append(extra)
    cited = session_edit(extra, materials="Confirmed Friday location costs.")
    revised = plan_edit(learning, terminal, "learning", 4, query="Move the shoot to Thursday.")
    revised["learning"]["sessions"][4]["materials"] = cited["materials"]
    client = audit_client(
        tmp_path, outlines=(learning, terminal), plans=[B3_PASS, _revise(_judge_finding("learning/4/query")), B3_PASS],
        sessions=lambda label, _: _revise(_judge_finding("materials")) if "-learning-5-audit-1-" in label else B3_PASS,
        local_edits=[cited], global_edits=[revised],
    )
    review(client)
    sessions = [(label, md) for label, p, md in client.calls if p == AUDIT_B3_SESSION]
    assert len(sessions) == 8
    assert [label for label, md in sessions if "Move the shoot to Thursday." in md] == ["b3-W1-learning-4-audit-2-1"]
    assert sum("-learning-5-" in label for label, _ in sessions) == 2
    assert sum("-terminal-" in label for label, _ in sessions) == 1


def test_parallel_edits_reserve_queries_before_merging(tmp_path):
    _, terminal = make_spec97_b3_outlines()
    original = terminal["sessions"][0]
    terminal["sessions"].append(dict(original, query="Choose a reception venue."))
    collision = "Which location would work for the auction?"
    correction = "Choose between the reception spaces."

    def edit(label, md):
        return session_edit(original, query=correction if "Validation Feedback" in md else collision)

    client = audit_client(
        tmp_path, outlines=(make_spec97_b3_outlines()[0], terminal), plans=[B3_PASS, B3_PASS],
        sessions=lambda label, _: _revise(_judge_finding("query")) if "-terminal-" in label and "-audit-1-" in label
        else B3_PASS, local_edits=edit,
    )
    _, _, result = review(client, retries=1)
    assert {row["query"] for row in result["sessions"]} == {collision, correction}
    saved = read_json(tmp_path / "b3_W1_audit.json")
    assert all(edits_used(saved["session_reviews"][f"terminal/{i}"]) == 1 for i in (1, 2))


def test_global_reorder_invalidates_changed_teaching_context(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    third = learning["sessions"][2]
    second_reuse = dict(learning["sessions"][1], query="Which space for our music day?",
                        dimensions=[dict(index=1, state="reuse"), dict(index=2, state="reuse")])
    learning["sessions"].insert(2, second_reuse)
    trigger = session_edit(terminal["sessions"][0], query="Review the auction bids.")
    new = plan_edit(learning, terminal, "terminal", 1, query=trigger["query"])
    new["learning"]["sessions"][2:4] = [third, second_reuse]
    client = audit_client(
        tmp_path, outlines=(learning, terminal), plans=[B3_PASS, _revise(_judge_finding("learning/sessions")), B3_PASS],
        sessions=lambda label, _: _revise(_judge_finding("query")) if "-terminal-1-audit-1-" in label else B3_PASS,
        local_edits=[trigger], global_edits=[new],
    )
    _, result, _ = review(client)
    assert result["sessions"][2]["dimensions"][0]["state"] == "replace"
    audits = read_json(tmp_path / "b3_W1_audit.json")["session_reviews"]
    assert [len(audits[f"learning/{step}"]) for step in range(1, 6)] == [1, 1, 2, 1, 1]
    assert len(audits["terminal/1"]) == 2
    rule = frozen_b2()["dimensions"][0]
    moved = [md for _, prompt, md in client.calls if prompt == AUDIT_B3_SESSION and second_reuse["query"] in md]
    assert rule["prefer"] not in moved[0] and rule["prefer"] in moved[1]


@pytest.mark.parametrize("withdraw", [True, False])
def test_session_objection_follows_the_latest_verdict(tmp_path, withdraw):
    _, terminal = make_spec97_b3_outlines()
    original = terminal["sessions"][0]
    objection = dict(unresolved="The question already requests a recommendation. The quotes lack a booking deadline.")
    local = session_edit(original, materials="Complete vendor quotes.")
    decisions = iter([_revise(_judge_finding("query")), B3_PASS if withdraw else
                      _revise(_judge_finding("materials")), B3_PASS])
    client = audit_client(
        tmp_path, plans=[B3_PASS] * (1 if withdraw else 2), local_edits=[objection, local],
        sessions=lambda label, _: next(decisions) if "-terminal-" in label else B3_PASS,
    )
    _, _, result = review(client)
    expected = original if withdraw else local
    assert result["sessions"][0]["materials"] == expected["materials"]
    saved = read_json(tmp_path / "b3_W1_audit.json")
    assert len(saved["rounds"]) == (1 if withdraw else 2)
    assert edits_used(saved["session_reviews"]["terminal/1"]) == (1 if withdraw else 2)
    if not withdraw:
        second = [md for _, prompt, md in client.calls if prompt == EDIT_B3_SESSION][1]
        assert objection["unresolved"] in second and "## Requested Edits\n\n### [materials]" in second
        assert saved["rounds"][-1]["unified_diff"]
        assert saved["rounds"][-1]["session_changes"]["terminal/1"][-1]["audit"] == B3_PASS


@pytest.mark.parametrize("resume", [False, True])
def test_edited_queries_release_original_and_intermediate_text(tmp_path, resume):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    terminal["sessions"].extend([dict(first, query="Compare two lecture halls."),
                                 dict(first, query="Compare the reception rooms.")])
    temporary = "Which space suits a fundraiser?"
    edits = [session_edit(first, query=q) for q in
             (temporary, "Which venue suits our conference?", temporary, first["query"])]
    finding = _revise(_judge_finding("query"))
    answers = iter([finding, finding, B3_PASS, finding, B3_PASS, finding, B3_PASS])

    def judge(label, md):
        if resume and "-terminal-2-audit-1-" in label:
            return {}
        return next(answers) if "-terminal-" in label else B3_PASS

    client = audit_client(tmp_path, outlines=(learning, terminal), plans=[B3_PASS, B3_PASS],
                          sessions=judge, local_edits=edits)
    if resume:
        with pytest.raises(UnverifiedAudit):
            review(client, session_concurrency=1)
        resume = False
    _, _, result = review(client, session_concurrency=1)
    assert {row["query"] for row in result["sessions"]} == {edits[1]["query"], temporary, first["query"]}
    assert sum(p == EDIT_B3_SESSION for _, p, _ in client.calls) == 4


def test_excluded_queries_reuse_valid_checkpoint_and_regenerate_only_on_collision(tmp_path):
    b1 = _b1()
    b2, learning, terminal = review(audit_client(tmp_path), extra_used_queries={"A separate request."})
    cached = OfflineRepairClient(tmp_path)
    excluded = {" A SEPARATE   request. "}
    assert review(cached, extra_used_queries=excluded) == (b2, learning, terminal)
    assert asyncio.run(run_b3_terminal_workflow(
        cached, b1, b1["workflows"][0], b2, learning, extra_used_queries=excluded,
    )) == terminal
    assert not cached.calls
    collision = {terminal["sessions"][0]["query"].upper()}
    changed = make_spec97_b3_outlines()
    changed[1]["sessions"][0]["query"] = "Find an alternative venue for our benefit."
    refresh = audit_client(tmp_path, outlines=changed)
    result = review(refresh, outlines=(learning, terminal), extra_used_queries=collision)
    assert result[2]["sessions"][0]["query"] == changed[1]["sessions"][0]["query"]
    assert [p for _, p, _ in refresh.calls] == [WORKFLOW_TERMINAL, AUDIT_B3_WORKFLOW, AUDIT_B3_SESSION]
    assert review(cached, outlines=(learning, terminal), extra_used_queries=collision) == result
    assert not cached.calls


@pytest.mark.parametrize("invalid", [dict(B3_PASS, source_steps=[1]), _revise(_judge_finding("dimensions"))])
def test_session_judge_has_no_source_list_or_referral_target(tmp_path, invalid):
    def judge(label, md):
        if "-learning-3-" not in label:
            return B3_PASS
        return B3_PASS if "Validation Feedback" in md else invalid

    client = audit_client(tmp_path, sessions=judge)
    review(client, retries=1)
    history = read_json(tmp_path / "b3_W1_audit.json")["session_reviews"]["learning/3"]
    assert len(history) == 1 and "source_steps" not in history[0] and edits_used(history) == 0
    assert sum(p == AUDIT_B3_WORKFLOW for _, p, _ in client.calls) == 1
    assert not any(p in (EDIT_B3_SESSION, EDIT_B3_OUTLINES) for _, p, _ in client.calls)


def test_single_session_sees_only_current_rules_and_inactive_scopes(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    learning["sessions"][3]["dimensions"][1]["state"] = "not_applicable"
    client = audit_client(tmp_path, outlines=(learning, terminal))
    b2, _, _ = review(client)
    first, _, _, fourth, test = [md for _, p, md in client.calls if p == AUDIT_B3_SESSION]
    dim = b2["dimensions"][1]
    assert dim["scope"] not in first and dim["prefer"] not in first
    assert dim["scope"] in fourth and dim["prefer"] not in fourth and "not_applicable" in fourth
    assert dim["prefer"] in test and all(row["query"] not in test for row in learning["sessions"])
    global_input, = [md for _, p, md in client.calls if p == AUDIT_B3_WORKFLOW]
    assert "learning/2 W1_1: Earlier Prefer" in global_input and "learning/3 W1_1: Prefer" in global_input
    assert "terminal/1 W1_1: Prefer" in global_input
    assert all(q["query"] not in global_input for q in b2["queries"])


def test_global_field_edit_releases_old_query_without_transferring_its_budget(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    second = dict(first, query="Pick our alumni dinner venue.", materials="Two bids for the dinner.")
    terminal["sessions"].append(second)
    initial = session_edit(first, query="Prepare a comparison of the auction sites.")
    edited = plan_edit(learning, terminal, "terminal", 1, query="Which auction site should we book?")
    edited["terminal"]["sessions"][1]["query"] = first["query"]
    final = session_edit(second, query=initial["query"])
    client = audit_client(
        tmp_path, outlines=(learning, terminal), local_edits=[initial, final],
        sessions=lambda label, _: _revise(_judge_finding("query"))
        if "-terminal-1-audit-1-" in label or "-terminal-2-audit-2-" in label else B3_PASS,
        plans=[B3_PASS, _revise(_judge_finding("terminal/1/query"), _judge_finding("terminal/2/query")),
               B3_PASS, B3_PASS], global_edits=[edited],
    )
    _, _, result = review(client)
    assert result["sessions"][1]["query"] == initial["query"]
    saved = read_json(tmp_path / "b3_W1_audit.json")
    assert saved["rounds"][-2]["candidate"]["terminal"]["sessions"][1]["query"] == first["query"]
    assert saved["rounds"][0]["session_ids"] == saved["rounds"][-1]["session_ids"]
    assert edits_used(saved["session_reviews"]["terminal/1"]) == 1
    assert edits_used(saved["session_reviews"]["terminal/2"]) == 1


def test_excluded_query_resume_keeps_both_approved_phases_after_regeneration(tmp_path):
    _, original_learning, original_terminal = review(audit_client(tmp_path))
    initial = original_learning, original_terminal
    conflict = {original_terminal["sessions"][0]["query"]}
    learning, regenerated = make_spec97_b3_outlines()
    regenerated["sessions"][0]["query"] = "Suggest a location for the annual dinner."
    repaired = plan_edit(learning, regenerated, "learning", 1, query="Find a rehearsal space.")
    repaired["terminal"]["sessions"][0]["query"] = "Choose the dinner venue from these offers."
    client = audit_client(tmp_path, outlines=(learning, regenerated), global_edits=[repaired],
                          plans=[_revise(_judge_finding("learning/1/query"), _judge_finding("terminal/1/query")), B3_PASS])
    approved = review(client, outlines=initial, extra_used_queries=conflict)
    assert client.calls[0][1] == WORKFLOW_TERMINAL
    assert regenerated["sessions"][0]["query"] in client.calls[1][2]
    assert approved[1]["sessions"][0]["query"] == repaired["learning"]["sessions"][0]["query"]
    assert approved[2]["sessions"][0]["query"] == repaired["terminal"]["sessions"][0]["query"]
    cached = OfflineRepairClient(tmp_path)
    assert review(cached, outlines=initial, extra_used_queries=conflict) == approved
    assert review(cached, outlines=approved[1:], extra_used_queries=conflict) == approved
    assert not cached.calls


def test_reentered_outlines_cannot_swap_learning_and_terminal_requests(tmp_path):
    _, learning, terminal = review(audit_client(tmp_path))
    earlier, last = learning["sessions"][3], terminal["sessions"][0]
    for field in ("query", "materials"):
        earlier[field], last[field] = last[field], earlier[field]
    cached = OfflineRepairClient(tmp_path)
    with pytest.raises(ValueError, match="cannot move a query across phases"):
        review(cached, outlines=(learning, terminal))
    assert not cached.calls


def test_regenerated_terminal_can_return_to_original_draft_after_collision(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    edited = plan_edit(learning, terminal, "terminal", 1, query="A conflicting approved request")
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("terminal/1/query")), B3_PASS], global_edits=[edited])
    _, first_learning, approved = review(client)
    collision = {approved["sessions"][0]["query"]}
    refresh = audit_client(tmp_path, outlines=(learning, terminal))
    args = dict(outlines=(first_learning, approved), extra_used_queries=collision)
    result = review(refresh, **args)
    assert result[2]["sessions"][0]["query"] == terminal["sessions"][0]["query"]
    state = read_json(tmp_path / "b3_W1_audit.json")
    assert state["status"] == "passed" and state["source_round"] == 2
    assert state["rounds"][0]["candidate"] == state["rounds"][-1]["candidate"]
    assert [p for _, p, _ in refresh.calls] == [WORKFLOW_TERMINAL, AUDIT_B3_WORKFLOW, AUDIT_B3_SESSION]
    cached = OfflineRepairClient(tmp_path)
    assert review(cached, **args) == result and not cached.calls
