import asyncio
from copy import deepcopy

import pytest

from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint import (
    build_terminal_markdown_input,
    build_timeline_markdown_input,
    compile_learning_timeline,
    compile_terminal_blueprints,
    run_b1,
    run_b3_learning,
    run_b3_terminal_workflow,
    run_b3_workflow,
    run_b4_persona,
    validate_session_prompt,
    validate_session_rubric,
    validate_workflow_terminal,
    validate_workflow_timeline,
)
from benchmark.l1_synthesis.blueprint import common
from benchmark.l1_synthesis.blueprint.b3_audit import review_workflow
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.prompts import CLUSTER_WORKFLOWS, EXTRACT_SEEDS
from benchmark.l1_synthesis.source import load
from benchmark.tests.l1_blueprint_b3_fixtures import frozen_b2, frozen_b4_inputs
from benchmark.tests.l1_blueprint_fixtures import (
    A, B, OfflineClient, _cluster, _final, _seed, _source, _terminal, _workflow,
)
from benchmark.tests.l1_blueprint_replay import make_spec97_b3_outlines
from eval.dataset import load_selected_dataset


def terminal_plan():
    plan = _terminal()
    for row in plan["sessions"]:
        row["dimensions"] = [dict(index=d["index"], state=d["state"]) for d in row["dimensions"]]
    return plan


@pytest.mark.parametrize(("change", "error"), [
    (lambda v: v["sessions"][0].update(materials=""), "non-empty string or null"),
    (lambda v: v["sessions"][0].update(dimensions={"W1_1": dict(index=1, state="introduce")}),
     r"expected non-empty dimensions list of \{index, state\} objects"),
    (lambda v: v["sessions"][0]["dimensions"].append(
        dict(index=2, state="not_applicable")
    ), "before it is introduced"),
    (lambda v: v["sessions"][1]["dimensions"].pop(0), "missing already-introduced"),
    (lambda v: v["sessions"][1]["dimensions"][0].update(state="replace"), "reused before replace"),
    (lambda v: v["sessions"].append(dict(
        query="Another replacement.", materials=None,
        dimensions=[dict(index=1, state="replace"), dict(index=2, state="reuse")],
    )), "already replaced"),
    (lambda v: [slot.update(state="not_applicable") for slot in v["sessions"][2]["dimensions"]],
     "at least one preference must be introduced, reused, or replaced"),
    (lambda v: (
        v["sessions"][0]["dimensions"].append(dict(index=2, state="introduce")),
        v["sessions"][1]["dimensions"][1].update(state="reuse"),
    ), "at least two distinct sessions"),
])
def test_b3_rejects_invalid_workflow_timeline_transitions(change, error):
    value, _ = make_spec97_b3_outlines()
    change(value)
    with pytest.raises(ValueError, match=error):
        validate_workflow_timeline(value, 2, ["old", None])


@pytest.mark.parametrize(("change", "error"), [
    (lambda v: v["sessions"][0].update(query="I need to pick between two neighborhood halls for our autumn art walk."),
     "repeats a learning session"),
    (lambda v: v["sessions"][0].update(dimensions={
        "W1_1": dict(index=1, state="reuse"),
        "W1_2": dict(index=2, state="reuse"),
    }), r"expected all 2 preferences in dimensions list of \{index, state\} objects \(got dict\)"),
    (lambda v: v["sessions"][0]["dimensions"].pop(1), "expected all 2 preferences"),
    (lambda v: v["sessions"][0]["dimensions"][0].update(state="introduce"), "invalid B3 state"),
    (lambda v: v["sessions"][1]["dimensions"][0].update(state="not_applicable"),
     "at least one preference must have state 'reuse'"),
    (lambda v: v["sessions"][0]["dimensions"][1].update(state="not_applicable"),
     "exercise every preference as reuse"),
    (lambda v: (
        v["sessions"][0]["dimensions"][1].update(state="not_applicable"),
        v["sessions"][1]["dimensions"][0].update(state="not_applicable"),
        v["sessions"][1]["dimensions"][1].update(state="reuse"),
    ), "multi-preference bundle"),
])
def test_b3_rejects_invalid_workflow_terminals(change, error):
    value = terminal_plan()
    change(value)
    used = {"i need to pick between two neighborhood halls for our autumn art walk."}
    with pytest.raises(ValueError, match=error):
        validate_workflow_terminal(value, 2, used)


def test_b3_terminal_enforces_multi_preference_bundles_and_high_density_peak():
    plan = terminal_plan()
    full, narrower = plan["sessions"]
    full["dimensions"].append(dict(index=3, state="not_applicable"))
    narrower["query"] = "Can you prepare the sign-off note for the Conservatory before the Friday hold expires?"
    narrower["dimensions"][0].update(state="not_applicable")
    narrower["dimensions"][1].update(state="not_applicable")
    narrower["dimensions"].append(dict(index=3, state="reuse"))

    with pytest.raises(ValueError, match="multi-preference bundle"):
        validate_workflow_terminal(plan, 3, set())

    narrower["dimensions"][1].update(state="reuse")
    assert validate_workflow_terminal(plan, 3, set()) == plan

    full["dimensions"].append(dict(index=4, state="not_applicable"))
    narrower["dimensions"][1].update(state="not_applicable")
    narrower["dimensions"].append(dict(index=4, state="reuse"))
    with pytest.raises(ValueError, match="at least 3 preferences"):
        validate_workflow_terminal(plan, 4, set())

    narrower["dimensions"][1].update(state="reuse")
    assert validate_workflow_terminal(plan, 4, set()) == plan


def test_b3_interleaves_across_workflows_and_tracks_replaced_sources(tmp_path):
    b1 = dict(profile=_source()["profile"], workflows=[
        dict(_workflow(), workflow_id=wid) for wid in ("W1", "W2", "W3")
    ])
    b2_list = [frozen_b2(wf["workflow_id"]) for wf in b1["workflows"]]
    timelines = []
    for wf in b1["workflows"]:
        learning, _ = make_spec97_b3_outlines()
        for row in learning["sessions"]:
            row["query"] += f" ({wf['workflow_id']})"
        timelines.append(learning)
    client = OfflineClient(tmp_path, {WORKFLOW_TIMELINE: timelines})
    compiled = asyncio.run(run_b3_learning(client, 7, b1, b2_list))
    sessions = compiled["learning_sessions"]
    assert len(sessions) == 12
    assert [s["workflow_id"] for s in sessions[:3]] == ["W1", "W2", "W3"]
    for wid in ("W1", "W2", "W3"):
        assert [s["workflow_step"] for s in sessions if s["workflow_id"] == wid] == [1, 2, 3, 4]
    ledger_a = compiled["dimension_ledger"][A]
    ledger_b = compiled["dimension_ledger"][B]
    assert ledger_a["introduced_in"] == "L01" and ledger_a["replaced_in"] == "L07"
    assert ledger_a["source_session_ids"] == ["p7_L01", "p7_L07"]
    assert ledger_b["introduced_in"] == "L04" and ledger_b["replaced_in"] is None
    assert ledger_b["source_session_ids"] == ["p7_L04"]
    assert asyncio.run(run_b3_learning(OfflineClient(tmp_path), 7, b1, b2_list)) == compiled


def test_learning_and_terminal_compilation_and_end_to_end_checkpoints(tmp_path):
    learning, _ = make_spec97_b3_outlines()
    synth = OfflineClient(tmp_path, {
        CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()],
        WORKFLOW_TIMELINE: [learning], WORKFLOW_TERMINAL: [terminal_plan()],
        AUDIT_B3_WORKFLOW: [dict(decision="pass", findings=[])],
        AUDIT_B3_SESSION: [dict(decision="pass", findings=[])] * 6,
    })
    raw = _source()
    b1 = asyncio.run(run_b1(synth, raw))
    workflow = b1["workflows"][0]
    b2, wf_tl, wf_term = asyncio.run(review_workflow(
        synth, b1, workflow, frozen_b2(), audit_client=synth, max_validation_retries=0,
    ))
    compiled = compile_learning_timeline(7, b1, [b2], [wf_tl])
    tests = compile_terminal_blueprints(7, b1, [b2], compiled, [wf_term])
    assert tests[0]["public_session_id"] == "p7_T01"
    assert compiled["learning_sessions"][0].keys() == tests[0].keys()
    assert [d["source_session_ids"] for d in tests[0]["dimensions"]] == [["p7_L01", "p7_L03"], ["p7_L02"]]
    assert [d["source_session_ids"] for d in tests[1]["dimensions"]] == [["p7_L01", "p7_L03"], []]
    timeline_input = next(md for prompt, md in synth.calls if prompt == WORKFLOW_TIMELINE)
    terminal_input = next(md for prompt, md in synth.calls if prompt == WORKFLOW_TERMINAL)
    for md in (timeline_input, terminal_input):
        assert "### Typical matters\n- Pop-up display" in md
        assert "## Reference Trigger Combinations\n- Pattern 1: active preferences 1, 2" in md
        assert "## Example Queries" not in md and b2["queries"][0]["query"] not in md
    assert "## Prior Learning Sessions\n### [S1]\n- Query: Which studio" in terminal_input
    assert "- Materials: A is cheapest" in terminal_input and "- Materials: None" not in terminal_input
    assert "{" not in terminal_input and "}" not in terminal_input
    reviewer = OfflineClient(tmp_path)
    assert asyncio.run(run_b3_workflow(reviewer, b1, workflow, b2)) == wf_tl
    assert asyncio.run(run_b3_terminal_workflow(reviewer, b1, workflow, b2, wf_tl)) == wf_term
    assert build_timeline_markdown_input(b1, workflow, b2) == timeline_input
    assert build_terminal_markdown_input(b1, workflow, b2, wf_tl) == terminal_input

    single_session = dict(workflows=[dict(_cluster()["workflows"][0], sessions=["S02"])])
    with pytest.raises(UnverifiedAudit, match="expected at least 2"):
        asyncio.run(run_b1(OfflineClient(tmp_path / "bad", {CLUSTER_WORKFLOWS: [single_session]}),
                           raw, max_validation_retries=0))

    many_sessions = load(7, dict(
        occupation={"current_role": "Exhibition producer"},
        conversations={"work": [dict(conversations=[dict(role="user", content=f"Task {i}.")]) for i in range(12)]},
    ))
    too_many = dict(workflows=[
        dict(_workflow(), name=f"Workflow {i}", sessions=[f"S{2 * i - 1:02d}", f"S{2 * i:02d}"])
        for i in range(1, 7)
    ])
    with pytest.raises(UnverifiedAudit, match="expected 1 to 5 workflows"):
        asyncio.run(run_b1(OfflineClient(tmp_path / "too_many", {CLUSTER_WORKFLOWS: [too_many]}),
                           many_sessions, max_validation_retries=0))


def test_b4_validation_rejects_bad_prompts_and_rubrics():
    with pytest.raises(ValueError, match="copied a voice sample verbatim"):
        validate_session_prompt(
            dict(initial_prompt="I usually check setup risk first.", task_goal="Pick a venue.", on_demand_facts=[]),
            ["I usually check setup risk first."],
        )
    with pytest.raises(ValueError, match="duplicate on_demand_fact"):
        validate_session_prompt(
            dict(initial_prompt="Pick a hall.", task_goal="Pick a hall.", on_demand_facts=["Budget is $5k.", "budget is $5k."]),
            [],
        )
    with pytest.raises(ValueError, match="expected dimension_id 'W1_2'"):
        validate_session_rubric(
            dict(task_items=[dict(requirement="Recommends a hall.")],
                 personalization_items=[dict(dimension_id="W1_1", requirement="Picks Annex.")]),
            ["W1_2"],
        )
    with pytest.raises(ValueError, match="duplicate requirement across rubric items"):
        validate_session_rubric(
            dict(task_items=[dict(requirement="Recommends Annex.")],
                 personalization_items=[dict(dimension_id="W1_1", requirement="recommends annex.")]),
            ["W1_1"],
        )
    bullets = list(common.profile_bullets({"children": [{"age": 9, "gender": "Male"}]}, "Family"))
    assert bullets == ["- Children age: 9", "- Children gender: Male"]


def test_b4_compiles_sessions_into_eval_validated_dataset_and_reloads_checkpoints(tmp_path):
    raw = _source()
    raw["profile"]["identity"]["name"] = "Elena"
    final_spec = _final()
    final_spec["preferences"][1]["scope"] = "When preparing a supplier recommendation for internal review"
    synth = OfflineClient(tmp_path / "run", {
        SESSION_PROMPT: [
            dict(
                initial_prompt=f"Session {idx} opening message with full inline materials.",
                task_goal=f"Complete deliverable for session {idx}.",
                on_demand_facts=[f"I can confirm logistics for session {idx}."],
            )
            for idx in range(1, 8)
        ],
        SESSION_RUBRIC: [
            dict(
                task_items=[dict(requirement="Delivers the requested venue recommendation accurately.")],
                personalization_items=[dict(dimension_id=A, requirement="Selects lowest-cost neighborhood hall.")],
            ),
            dict(
                task_items=[dict(requirement="Delivers ops gallery recommendation.")],
                personalization_items=[
                    dict(dimension_id=A, requirement="Selects lowest-cost downtown gallery."),
                    dict(dimension_id=B, requirement="Includes quote table and booking confirmation draft."),
                ],
            ),
            dict(
                task_items=[dict(requirement="Drafts ceramic studio sign-off note.")],
                personalization_items=[dict(dimension_id=B, requirement="Includes quote summary and booking draft.")],
            ),
            dict(
                task_items=[dict(requirement="Compares riverfront warehouse and annex hall.")],
                personalization_items=[dict(dimension_id=A, requirement="Recommends annex hall alone for permanent AV.")],
            ),
            dict(
                task_items=[dict(requirement="Delivers facilities classroom sign-off.")],
                personalization_items=[
                    dict(dimension_id=A, requirement="Recommends Annex alone for permanent floor mounts."),
                    dict(dimension_id=B, requirement="Includes Annex/Atrium quote table and confirmation draft."),
                ],
            ),
            dict(
                task_items=[dict(requirement="Advises between Conservatory and Courtyard Tent.")],
                personalization_items=[dict(dimension_id=A, requirement="Recommends Conservatory alone for built-in sound.")],
            ),
            dict(
                task_items=[dict(requirement="Updated L01 task check after blueprint edit.")],
                personalization_items=[dict(dimension_id=A, requirement="Updated L01 lowest-cost check.")],
            ),
        ],
    })
    auditor = OfflineClient(tmp_path / "run", {
        AUDIT_B4_SESSION: [dict(decision="pass", findings=[])] * 18,
    })
    blueprint = frozen_b4_inputs(synth.output, raw, final_spec)
    dataset_dir = tmp_path / "dataset"
    summary = asyncio.run(run_b4_persona(
        synth, raw, blueprint, dataset_dir=dataset_dir, session_concurrency=4, audit_client=auditor,
    ))
    assert summary["user_id"] == "p7" and summary["total_rubric_items"] == 14

    for prompt, md in synth.calls:
        assert prompt in {SESSION_PROMPT, SESSION_RUBRIC}
        assert "{" not in md and "}" not in md
        if prompt == SESSION_PROMPT:
            assert "lowest-cost venue" not in md
            assert "side-by-side quote comparison table" not in md
            assert "lowest setup failure risk" not in md

    bundles = load_selected_dataset(dataset_dir, level=1, user_ids=["p7"])
    bundle = bundles[0]
    assert len(bundle.public.learning_sessions) == 4 and len(bundle.public.terminal_sessions) == 2
    assert bundle.user_cards["p7_L01"].raw_user_utterances == ["Please compare the new venues.", "How do I freeze soup?"]
    l01_p = [i for i in bundle.rubrics["p7_L01"].rubric_items if i.category == "personalization"][0]
    l02_p2 = [i for i in bundle.rubrics["p7_L02"].rubric_items if i.item_id == f"P_{B}"][0]
    l04_p = [i for i in bundle.rubrics["p7_L04"].rubric_items if i.category == "personalization"][0]
    t01_p = [i for i in bundle.rubrics["p7_T01"].rubric_items if i.category == "personalization"]
    assert l01_p.teaching_note == (
        "Ongoing habit for choosing among candidate venues: Commit to the lowest-cost venue among feasible options"
    )
    assert l02_p2.teaching_note.startswith("Ongoing habit when preparing a supplier recommendation")
    assert "for when" not in l02_p2.teaching_note
    assert l04_p.teaching_note.startswith("Updated habit for choosing among candidate venues")
    assert all(i.teaching_note is None for i in t01_p)
    assert [i.source_session_ids for i in t01_p] == [["p7_L01", "p7_L04"], ["p7_L02"]]
    assert "User's name: Elena" in bundle.rubrics["p7_T01"].active_facts

    dataset_dir_2 = tmp_path / "dataset_reload"
    reload_summary = asyncio.run(run_b4_persona(
        OfflineClient(tmp_path / "run"), raw, blueprint, dataset_dir=dataset_dir_2, audit_client=auditor,
    ))
    assert reload_summary == summary

    modified_bp = deepcopy(blueprint)
    modified_bp["learning_sessions"][0]["query"] = "Modified L01 query triggering cache invalidation."
    dataset_dir_3 = tmp_path / "dataset_invalidated"
    asyncio.run(run_b4_persona(synth, raw, modified_bp, dataset_dir=dataset_dir_3, audit_client=auditor))
    bundles_3 = load_selected_dataset(dataset_dir_3, level=1, user_ids=["p7"])
    assert bundles_3[0].public.learning_sessions[0].initial_prompt.startswith("Session 7 opening")
