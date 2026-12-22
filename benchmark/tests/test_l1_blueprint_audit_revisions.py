import asyncio
import json

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit
from benchmark.l1_synthesis.blueprint import (
    run_b4_persona,
    run_b4_selected_sessions,
    validate_workflow_terminal,
)
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION,
    AUDIT_B3_WORKFLOW,
    EDIT_B3_OUTLINES,
    EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.b3_audit_history import edits_used
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.tests.l1_blueprint_replay import make_spec97_b3_outlines
from benchmark.tests.l1_blueprint_b3_fixtures import audit_client, frozen_b4_inputs, plan_edit, review, session_edit
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l1_blueprint_fixtures import A, _final, _source
from benchmark.tests.l1_blueprint_fixtures import (
    B3_PASS,
    B4_PASS,
    _judge_finding,
    _prime_frozen_session,
    _revise,
)


def test_b4_legacy_candidate_is_audited_and_public_private_patches_stay_isolated(tmp_path):
    raw = _source()
    blueprint = frozen_b4_inputs(tmp_path, raw, _final())
    specs = {s["session_id"]: s for s in prepare_session_specs(raw, blueprint)}
    for learn in blueprint["learning_sessions"]:
        _prime_frozen_session(tmp_path, learn, spec=specs[learn["session_id"]])
    outline = blueprint["terminal_sessions"][0]
    artifact = "Draft excerpt\n```\n| Venue | Rate |\r\n| Atrium | 200 |\r\n```"
    opening = f"Please compare the two venues. Keep the names intact.\n\n{artifact}"
    prompt = dict(initial_prompt=opening, task_goal="I need a venue recommendation.",
                  on_demand_facts=["First optional note.", "Second optional note."])
    saved = _prime_frozen_session(tmp_path, outline, prompt=prompt, spec=specs[outline["session_id"]])
    findings = [
        _judge_finding("initial_prompt", change="Remove ' Keep the names intact.' and keep the venue quote table intact."),
        _judge_finding("on_demand_facts", change="Drop the first optional note and keep the second optional note."),
        _judge_finding(f"P_{A}", evidence="This private criterion evaluates the opposite rule."),
        _judge_finding("T1", change="Score the comparison of both venue options on the supplied evidence."),
        _judge_finding("add_task_item", change="Score selection of a suitable venue."),
    ]
    edited_record = dict(
        session_id=outline["session_id"],
        prompt=dict(
            initial_prompt=f"Please compare the two venues.\n\n{artifact}",
            task_goal=prompt["task_goal"],
            on_demand_facts=["Second optional note."],
        ),
        rubric=dict(
            task_items=[
                dict(requirement="Compares both venue options using the supplied evidence."),
                *saved["rubric"]["task_items"][1:],
                dict(requirement="Recommends a suitable venue."),
            ],
            personalization_items=[
                dict(dimension_id=A, requirement="Recommends the lower-risk setup."),
                saved["rubric"]["personalization_items"][1],
            ],
            teaching_notes=[],
        ),
    )
    client = OfflineRepairClient(tmp_path, {
        AUDIT_B4_SESSION: [_revise(*findings), B4_PASS],
        EDIT_B4_SESSION: [dict(record=edited_record, summary="Removed directive and updated criteria.")],
    })
    result, = asyncio.run(run_b4_selected_sessions(client, raw, blueprint, {"p7_T01"}))
    assert [p for _, p, _ in client.calls[-3:]] == [AUDIT_B4_SESSION, EDIT_B4_SESSION, AUDIT_B4_SESSION]
    editor_input = client.calls[-2][2]
    lesson_query = blueprint["learning_sessions"][0]["query"]
    assert all(lesson_query not in md for _, p, md in client.calls if p == AUDIT_B4_SESSION)
    assert "teaching_notes" in client.calls[-3][2]
    assert lesson_query not in editor_input
    assert json.loads(editor_input.split("\n", 1)[1])["record"]["prompt"]["initial_prompt"] == opening
    assert _final()["preferences"][0]["prefer"] in editor_input
    assert result["prompt"]["initial_prompt"].endswith(artifact)
    assert result["prompt"]["on_demand_facts"] == ["Second optional note."]
    assert result["rubric"]["task_items"] == [
        dict(requirement="Compares both venue options using the supplied evidence."),
        *saved["rubric"]["task_items"][1:],
        dict(requirement="Recommends a suitable venue."),
    ]
    assert result["rubric"]["personalization_items"][1] == saved["rubric"]["personalization_items"][1]
    approved = read_json(tmp_path / "sessions/T01_audit.json")
    assert approved["status"] == "passed"
    stale_dir = tmp_path / "stale"
    for item in [*blueprint["learning_sessions"], outline]:
        _prime_frozen_session(stale_dir, item, spec=specs[item["session_id"]])
    stale = OfflineRepairClient(stale_dir, {AUDIT_B4_SESSION: [dict(decision="pass", findings=[findings[0]])]})
    with pytest.raises(UnverifiedAudit, match="findings disagree"):
        asyncio.run(run_b4_selected_sessions(stale, raw, blueprint, {"T01"}, max_validation_retries=0))


@pytest.mark.parametrize("invalid, error", [
    (dict(decision="verify", findings=[]), "findings disagree"),
    (dict(decision="pass", findings=[], checks=[]), "expected fields decision, findings"),
    (dict(decision="pass", findings=[], reply_error="PA failed."), "expected fields decision, findings"),
    (dict(decision="pass", findings=[], grade_corrections=[]), "expected fields decision, findings"),
])
def test_b4_rejects_verify_and_legacy_probe_fields(tmp_path, invalid, error):
    raw = _source()
    path = tmp_path / "run"
    blueprint = frozen_b4_inputs(path, raw, _final())
    specs = {s["session_id"]: s for s in prepare_session_specs(raw, blueprint)}
    for outline in [*blueprint["learning_sessions"], *blueprint["terminal_sessions"]]:
        _prime_frozen_session(path, outline, spec=specs[outline["session_id"]])
    client = OfflineRepairClient(path, {AUDIT_B4_SESSION: lambda *_: invalid}, text=lambda *_: "Should never run.")
    dataset = tmp_path / "dataset"
    with pytest.raises(UnverifiedAudit, match=error):
        asyncio.run(run_b4_persona(client, raw, blueprint, dataset_dir=dataset, session_concurrency=1,
                                   max_validation_retries=0))
    assert client.text_calls == []
    assert not dataset.exists()


def test_unresolved_global_edit_returns_original_draft_to_judge(tmp_path):
    conflict = "The proposed change removes the only competing option."
    learning, terminal = make_spec97_b3_outlines()
    updated = plan_edit(learning, terminal, "terminal", 1, materials="All competing room quotes.")
    client = audit_client(
        tmp_path, plans=[_revise(_judge_finding("terminal/1/query")),
                         _revise(_judge_finding("terminal/1/materials")), B3_PASS],
        global_edits=[dict(unresolved=conflict), updated],
    )
    _, _, tests = review(client)
    assert tests["sessions"][0]["materials"] == "All competing room quotes."
    original, retried, approved = read_json(tmp_path / "b3_W1_audit.json")["rounds"]
    assert retried["unresolved"] == conflict and retried["unified_diff"] == ""
    assert original["candidate"] == retried["candidate"]
    assert original["candidate"]["learning"] == approved["candidate"]["learning"]
    audits = [md for _, prompt, md in client.calls if prompt == AUDIT_B3_WORKFLOW]
    assert conflict in audits[1] and "terminal/1/query" in audits[1]
    second = [md for _, prompt, md in client.calls if prompt == EDIT_B3_OUTLINES][1]
    assert conflict in second and "terminal/1/materials" in second and "terminal/1/query" in second
    prompts = [p for _, p, _ in client.calls]
    assert prompts.count(WORKFLOW_TIMELINE) == prompts.count(WORKFLOW_TERMINAL) == 1


def test_session_repairs_its_scenario_before_global_review(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    row = terminal["sessions"][0]
    correction = session_edit(row, query="Recommend a concert venue to Jo.",
                              materials="Bids close Friday. A is nearby. B has a tested stage.")
    missing = _revise(_judge_finding("query", "The hall has already been booked.", "Ask for a new booking."),
                      _judge_finding("materials", "Only one hall is available.", "Supply two viable bids."))
    revised = _revise(_judge_finding("materials", "A lacks a setup estimate.", "Add the setup time."))
    final = dict(correction, materials=correction["materials"] + " A needs 40 minutes for setup.")
    decisions = iter([missing, revised, B3_PASS])
    client = audit_client(
        tmp_path, plans=[B3_PASS, B3_PASS],
        sessions=lambda label, _: next(decisions) if "-terminal-1-" in label else B3_PASS,
        local_edits=[correction, final],
    )
    _, _, result = review(client)
    assert result["sessions"][0]["materials"] == final["materials"]
    calls = [(p, md) for label, p, md in client.calls if "-terminal-1-" in label or p == AUDIT_B3_WORKFLOW]
    assert [p for p, _ in calls] == [AUDIT_B3_WORKFLOW, AUDIT_B3_SESSION, EDIT_B3_SESSION, AUDIT_B3_SESSION,
                                    EDIT_B3_SESSION, AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW]
    assert "## unified_diff" in calls[4][1] and "Supply two viable bids." in calls[4][1]
    assert correction["query"] in calls[4][1] and "Add the setup time." in calls[4][1]
    assert learning["sessions"][0]["query"] not in calls[4][1]
    assert final["materials"] in calls[-1][1]
    receipt = read_json(tmp_path / "b3_W1_audit.json")
    assert edits_used(receipt["rounds"]) == 0
    assert edits_used(receipt["session_reviews"]["terminal/1"]) == 2
    assert receipt["rounds"][-1]["session_changes"]["terminal/1"][-1]["audit"] == B3_PASS


@pytest.mark.parametrize("invalid", [
    {"source_steps": [2]}, {"source_steps": [1, 1]}, {"source_steps": [True]},
    {"materials": "Unrequested rewrite"}, {"summary": ""}, {"query": ""},
    {"query": None}, {"query": "  WHICH STUDIO should we use FOR the reading? "},
    {"dimensions": []}, {"unified_diff": "invented"},
])
def test_invalid_local_edit_retries_without_a_budget_charge(tmp_path, invalid):
    learning, _ = make_spec97_b3_outlines()
    row = learning["sessions"][1]
    valid = session_edit(row, query="Jo needs a panel venue.")
    client = audit_client(
        tmp_path, plans=[B3_PASS, B3_PASS],
        sessions=lambda label, _: _revise(_judge_finding("query")) if "-learning-2-audit-1-" in label else B3_PASS,
        local_edits=[{**valid, **invalid}, valid],
    )
    _, revised, _ = review(client, retries=1)
    assert revised["sessions"][1]["query"] == valid["query"]
    assert len([p for _, p, _ in client.calls if p == EDIT_B3_SESSION]) == 2
    history = read_json(tmp_path / "b3_W1_audit.json")["session_reviews"]["learning/2"]
    assert edits_used(history) == 1 and "source_steps" not in history[-1]


@pytest.mark.parametrize("defect", ["no_op", "membership", "replace", "scope", "query", "phase"])
def test_global_edit_validates_whole_plan_and_rejects_unauthorized_changes(tmp_path, defect):
    learning, terminal = make_spec97_b3_outlines()
    changed = plan_edit(learning, terminal, "learning", 2)
    if defect == "membership":
        changed["learning"]["sessions"][1]["dimensions"].pop()
    elif defect == "replace":
        changed["learning"]["sessions"][2]["dimensions"][0]["state"] = "reuse"
    elif defect == "scope":
        changed["learning"]["sessions"][1]["dimensions"][0]["scope"] = "A new scope"
    elif defect == "query":
        changed["learning"]["sessions"][1]["query"] = terminal["sessions"][0]["query"].upper()
    elif defect == "phase":
        changed["terminal"]["sessions"][0]["query"] += " More facts."
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("learning/sessions"))], global_edits=[changed])
    with pytest.raises(UnverifiedAudit):
        review(client)
    assert not any(p == AUDIT_B3_SESSION for _, p, _ in client.calls)
    assert edits_used(read_json(tmp_path / "b3_W1_audit.json")["rounds"]) == 0


def test_initial_and_merged_judges_share_global_budget(tmp_path):
    _, terminal = make_spec97_b3_outlines()
    local = session_edit(terminal["sessions"][0], query="Please recommend a hall for the auction.")
    objection = dict(unresolved="The proposed change excludes competing bids.")
    revise = _revise(_judge_finding("terminal/1/materials"))
    client = audit_client(
        tmp_path, plans=[revise, revise, B3_PASS, revise, revise],
        sessions=lambda label, _: _revise(_judge_finding("query")) if "-terminal-1-audit-1-" in label else B3_PASS,
        local_edits=[local], global_edits=[objection] * 3,
    )
    with pytest.raises(QualityFailure, match="after 3 edits"):
        review(client)
    saved = read_json(tmp_path / "b3_W1_audit.json")
    assert len(saved["rounds"]) == 5 and edits_used(saved["rounds"]) == 3
    assert edits_used(saved["session_reviews"]["terminal/1"]) == 1
    assert sum(p == EDIT_B3_OUTLINES for _, p, _ in client.calls) == 3


def test_all_b3_editors_and_judges_keep_private_choices_out_of_public_fields():
    for prompt in (AUDIT_B3_WORKFLOW, AUDIT_B3_SESSION, EDIT_B3_SESSION, EDIT_B3_OUTLINES):
        assert [line for line in prompt.splitlines() if line.startswith("# ")] == [
            "# Task", "# Instruction", "# Output Schema", "# Important Notes",
        ]
        assert "opposite preference" in prompt
        assert "Writable Addresses" not in prompt and "caused_by" not in prompt and "preferences/" not in prompt
        assert '"reason"' not in prompt and '"earlier_prefer"' not in prompt


def _terminal_plan_for_bundles(count, active_sets):
    return dict(sessions=[
        dict(
            query=f"Please prepare the recommendation for proposal {step}.",
            materials=None,
            dimensions=[
                dict(index=index, state="reuse" if index in active else "not_applicable")
                for index in range(1, count + 1)
            ],
        )
        for step, active in enumerate(active_sets, 1)
    ])


def test_b3_terminal_rejects_repeated_singleton():
    plan = _terminal_plan_for_bundles(2, [{1, 2}, {1}, {1}])
    with pytest.raises(ValueError, match=r"must not repeat the same single-preference active set \{1\}"):
        validate_workflow_terminal(plan, 2, set())


@pytest.mark.parametrize("count,active_sets", [
    pytest.param(1, [{1}, {1}], id="single-preference-workflow"),
    pytest.param(2, [{1, 2}, {1}, {2}], id="distinct-singletons"),
    pytest.param(3, [{1, 2, 3}, {1, 2, 3}], id="repeated-full-bundle"),
    pytest.param(4, [{1, 2, 3}, {2, 3, 4}], id="overlapping-bundles"),
])
def test_b3_terminal_accepts_valid_bundles(count, active_sets):
    plan = _terminal_plan_for_bundles(count, active_sets)
    assert validate_workflow_terminal(plan, count, set()) == plan


@pytest.mark.parametrize("origins", [{}, {"terminal": [1]}, {"learning": [1, 2, 3, 4], "terminal": [1]}])
def test_field_repair_accepts_redundant_identity_origins(tmp_path, origins):
    learning, terminal = make_spec97_b3_outlines()
    edit = plan_edit(learning, terminal, "terminal", 1, query="Please pick a venue.")
    edit["origin_steps"] = origins
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("terminal/1/query")), B3_PASS], global_edits=[edit])
    _, _, result = review(client)
    assert result["sessions"][0]["query"] == "Please pick a venue."
    assert sum(p == EDIT_B3_OUTLINES for _, p, _ in client.calls) == 1


@pytest.mark.parametrize("steps", [[2, 1, 3, 4], [1, 2, 3], [1, 2, 3, None], [True, 2, 3, 4]])
def test_field_repair_explains_unauthorized_origin_change(tmp_path, steps):
    edit = plan_edit(*make_spec97_b3_outlines(), "terminal", 1, query="Please pick a venue.")
    edit["origin_steps"] = {"learning": steps}
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("terminal/1/query"))], global_edits=[edit])
    with pytest.raises(UnverifiedAudit, match="delete origin_steps.learning.*learning/sessions"):
        review(client)


@pytest.mark.parametrize("steps", [[1, 3, None], [1, 1, None], [1, 4, None], [1, 2, None], [True, 3, None]])
def test_composition_change_accepts_only_the_actual_retained_origins(tmp_path, steps):
    learning, terminal = make_spec97_b3_outlines()
    row = terminal["sessions"][0]
    terminal["sessions"].extend([dict(row, query="Second request"), dict(row, query="Third request")])
    edit = plan_edit(learning, terminal, "terminal", 1)
    edit["terminal"]["sessions"].pop(1)
    edit["terminal"]["sessions"].append(dict(row, query="New request"))
    edit["origin_steps"] = {"learning": [1, 2, 3, 4], "terminal": steps}
    client = audit_client(tmp_path, outlines=(learning, terminal),
                          plans=[_revise(_judge_finding("terminal/sessions")), B3_PASS], global_edits=[edit])
    if type(steps[0]) is not int or steps != [1, 3, None]:
        with pytest.raises(UnverifiedAudit):
            review(client)
        return
    review(client)
    ids = read_json(tmp_path / "b3_W1_audit.json")["rounds"][-1]["session_ids"]
    assert ids["terminal/1"] == "terminal/1" and ids["terminal/2"] == "terminal/3"
    assert ids["terminal/3"] not in {"terminal/1", "terminal/2", "terminal/3"}


def test_global_rewrite_before_local_reviews_needs_no_identity_guess(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    row = terminal["sessions"][0]
    terminal["sessions"].extend([dict(row, query="Second request"), dict(row, query="Third request")])
    edit = plan_edit(learning, terminal, "terminal", 1, query="New opening")
    edit["terminal"]["sessions"][1]["query"] = "New follow-up"
    client = audit_client(tmp_path, outlines=(learning, terminal),
                          plans=[_revise(_judge_finding("terminal/sessions")), B3_PASS], global_edits=[edit])
    _, _, result = review(client)
    assert [s["query"] for s in result["sessions"]] == ["New opening", "New follow-up", "Third request"]
    state = read_json(tmp_path / "b3_W1_audit.json")
    ids = state["rounds"][-1]["session_ids"]
    assert ids["terminal/3"] == "terminal/3"
    assert len(set(ids.values())) == len(ids) == len(state["session_reviews"])
    for i, session in enumerate(result["sessions"], 1):
        reviewed = state["session_reviews"][ids[f"terminal/{i}"]]
        assert reviewed[-1]["candidate"]["query"] == session["query"] and reviewed[-1]["audit"] == B3_PASS


@pytest.mark.parametrize("nested", [[2, 1], [1, 1], [2], [2, 3]])
def test_terminal_origins_in_the_phase_use_the_same_checks(tmp_path, nested):
    learning, terminal = make_spec97_b3_outlines()
    terminal["sessions"].append(dict(terminal["sessions"][0], query="Second request"))
    edit = plan_edit(learning, terminal, "terminal", 1, query="New opening")
    edit["terminal"]["sessions"][1]["query"] = "New follow-up"
    edit["terminal"]["origin_steps"] = nested
    client = audit_client(tmp_path, outlines=(learning, terminal),
                          plans=[_revise(_judge_finding("terminal/sessions")), B3_PASS], global_edits=[edit])
    if nested != [2, 1]:
        with pytest.raises(UnverifiedAudit):
            review(client)
        return
    review(client)
    last = read_json(tmp_path / "b3_W1_audit.json")["rounds"][-1]
    assert last["session_ids"]["terminal/1"] == "terminal/2"
    assert last["session_ids"]["terminal/2"] == "terminal/1"
    assert set(last["candidate"]["terminal"]) == {"sessions"}


def test_ambiguous_global_rewrite_after_local_edit_requires_explicit_origins(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    terminal["sessions"].append(dict(first, query="Second request"))
    edit = plan_edit(learning, terminal, "terminal", 1, query="New opening")
    edit["terminal"]["sessions"][1]["query"] = "New follow-up"
    local = session_edit(first, query="Locally changed")
    revise = _revise(_judge_finding("terminal/sessions"))
    decisions = iter([_revise(_judge_finding("query")), B3_PASS, B3_PASS])
    client = audit_client(tmp_path, outlines=(learning, terminal), plans=[B3_PASS, revise, B3_PASS],
                          sessions=lambda label, _: next(decisions) if "-terminal-1-" in label else B3_PASS,
                          local_edits=[local], global_edits=[edit, dict(edit, origin_steps={"terminal": [2, 1]})])
    review(client, retries=1)
    requests = [md for _, prompt, md in client.calls if prompt == EDIT_B3_OUTLINES]
    assert len(requests) == 2 and "origin_steps" in requests[-1].partition("## Validation Feedback")[2]
    state = read_json(tmp_path / "b3_W1_audit.json")
    assert state["rounds"][-1]["session_ids"]["terminal/2"] == "terminal/1"
    assert edits_used(state["session_reviews"]["terminal/1"]) == 1


@pytest.mark.parametrize("mode", ["delete_then_restore", "null_rewrite", "omit_origins"])
def test_deleted_or_rewritten_terminal_cannot_gain_another_edit(tmp_path, mode):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    terminal["sessions"].append(dict(first, query="Keep this second request"))
    local = [session_edit(first, query=f"Revised request {i}") for i in range(3)]
    deleted = plan_edit(learning, terminal, "terminal", 1)
    deleted["terminal"]["sessions"].pop(0)
    deleted["origin_steps"] = {"terminal": [2]}
    restored = plan_edit(learning, terminal, "terminal", 1, query="Replacement request")
    restored["terminal"]["sessions"].reverse()
    if mode == "delete_then_restore":
        restored["terminal"]["sessions"][1]["query"] = local[-1]["query"].upper()
        restored["origin_steps"] = {"terminal": [1, None]}
        edits = [deleted, restored]
    else:
        if mode == "null_rewrite":
            restored["origin_steps"] = {"terminal": [2, None]}
        edits = [restored]
    findings = _revise(_judge_finding("query"))
    decisions = iter([findings, findings, findings, B3_PASS, findings])

    def judge(label, md):
        if "-terminal-" in label and "Keep this second request" not in md:
            return next(decisions)
        return B3_PASS

    revise = _revise(_judge_finding("terminal/sessions"))
    client = audit_client(tmp_path, outlines=(learning, terminal), plans=[B3_PASS, *([revise] * len(edits)), B3_PASS],
                          sessions=judge, local_edits=local, global_edits=edits)
    with pytest.raises(QualityFailure, match="terminal-2: still requires revision after 3 edits"):
        review(client)
    state = read_json(tmp_path / "b3_W1_audit.json")
    assert state["rounds"][-1]["session_ids"]["terminal/2"] == "terminal/1"
    assert edits_used(state["session_reviews"]["terminal/1"]) == 3
    assert sum(p == EDIT_B3_SESSION for _, p, _ in client.calls) == 3
    cached = OfflineRepairClient(tmp_path)
    with pytest.raises(QualityFailure, match="after 3 edits"):
        review(cached)
    assert not cached.calls


@pytest.mark.parametrize("local", [False, True])
def test_retired_query_cannot_cross_phases_in_a_later_round(tmp_path, local):
    learning, terminal = make_spec97_b3_outlines()
    retired = terminal["sessions"][0]["query"].upper()
    first = plan_edit(learning, terminal, "terminal", 1, query="New terminal request")
    second = plan_edit(first["learning"], first["terminal"], "learning", 4, query=retired)
    initial = _revise(_judge_finding("terminal/1/query"))
    if local:
        client = audit_client(tmp_path, plans=[initial, B3_PASS], global_edits=[first],
                              sessions=lambda label, _: _revise(_judge_finding("query"))
                              if "-learning-4-" in label else B3_PASS,
                              local_edits=[session_edit(learning["sessions"][3], query=retired)])
    else:
        client = audit_client(tmp_path, plans=[initial, _revise(_judge_finding("learning/4/query"))],
                              global_edits=[first, second])
    with pytest.raises(UnverifiedAudit, match="cannot move a query across phases"):
        review(client)


def test_deleted_terminal_restored_by_local_edit_recovers_its_history(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    original = terminal["sessions"][0]
    other = dict(original, query="An independent request")
    terminal["sessions"].append(other)
    deleted = plan_edit(learning, terminal, "terminal", 1)
    deleted["terminal"]["sessions"].pop(0)
    remaining = deleted["terminal"]["sessions"][0]
    remaining["materials"] = "Two revised bids with the new closing date."
    local = [session_edit(original, query="First update"), session_edit(remaining, query="FIRST UPDATE")]
    revise = _revise(_judge_finding("query"))
    verdicts = iter([revise, B3_PASS, B3_PASS, revise, B3_PASS])
    client = audit_client(tmp_path, outlines=(learning, terminal), local_edits=local, global_edits=[deleted],
                          plans=[B3_PASS, _revise(_judge_finding("terminal/sessions")), B3_PASS, B3_PASS],
                          sessions=lambda label, _: next(verdicts, B3_PASS) if "-terminal-" in label else B3_PASS)
    review(client, session_concurrency=1)
    rounds = read_json(tmp_path / "b3_W1_audit.json")["rounds"]
    assert rounds[-2]["session_ids"]["terminal/1"] == "terminal/2"
    assert rounds[-1]["session_ids"]["terminal/1"] == "terminal/1"
