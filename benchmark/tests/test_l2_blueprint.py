import asyncio
from copy import deepcopy
import json

import pytest
from eval.dataset import load_selected_dataset

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b2_final import _enrich
from benchmark.l1_synthesis.blueprint.b3_audit_io import check_plan_edit, session_ids
from benchmark.l1_synthesis.blueprint.b3_inputs import enrich_outlines
from benchmark.l1_synthesis.blueprint.b3_terminal import validate_workflow_terminal
from benchmark.l1_synthesis.blueprint.b3_timeline import validate_workflow_timeline
from benchmark.l1_synthesis.blueprint.b4_audit import review_session
from benchmark.l1_synthesis.blueprint.b4_publish import assemble_user_dataset
from benchmark.l1_synthesis.blueprint.pipeline import compile_blueprint
from benchmark.l2_synthesis.blueprint import prompts
from benchmark.l2_synthesis.blueprint.b4_prompts import L2_AUDIT_B4_SESSION, L2_EDIT_B4_SESSION
from benchmark.l2_synthesis.blueprint.policy import material_ancestors
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, OfflineClient, _b1, _judge_finding, _revise
from benchmark.tests.l2_blueprint_fixtures import final, materialize, outline, terminals, timeline


@pytest.mark.parametrize("uses", [[True], [0], [2], [1, 1], None, "1"])
def test_material_sources_are_distinct_strictly_earlier_integers(uses):
    with pytest.raises(ValueError, match="strictly earlier"):
        material_ancestors([dict(uses=[]), dict(uses=uses)])


def test_transitive_material_overlap_and_three_state_contract():
    value = timeline()
    value["sessions"][1]["uses"] = [1]
    assert material_ancestors(value["sessions"])[3] == {1, 2, 3}
    with pytest.raises(ValueError, match="disjoint"):
        validate_workflow_timeline(value, 1, level=2)
    for change in (dict(state="replace"), dict(earlier_prefer=None), dict(reason="Do this next time.")):
        value = timeline()
        value["sessions"][2]["dimensions"][0].update(change)
        with pytest.raises(ValueError, match="replace|fields"):
            validate_workflow_timeline(value, 1, level=2)
    with pytest.raises(ValueError, match="earlier"):
        validate_workflow_timeline(timeline(), 1, ["A previous practice"], level=2)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7])
def test_phase_density_and_progressive_introduction(count):
    learn = [outline("Opening 1", ["introduce"], [])]
    for i in range(2, count + 1):
        learn.append(outline(f"Opening {i}", ["reuse"] * (i - 1) + ["introduce"], []))
    learn.append(outline("Fresh reuse", ["reuse"] * count, []))
    end = [outline(q, ["reuse"] * count) for q in ("Research brief", "Service brief")]
    validate_workflow_timeline(dict(sessions=learn), count, level=2)
    validate_workflow_terminal(dict(sessions=end), count, set(), level=2)
    if count == 1:
        with pytest.raises(ValueError, match="two distinct"):
            validate_workflow_terminal(dict(sessions=end[:1]), 1, set(), level=2)
        with pytest.raises(ValueError, match="reuse"):
            validate_workflow_timeline(dict(sessions=learn[:1]), 1, level=2)
    else:
        singleton = ["reuse"] + ["not_applicable"] * (count - 1)
        with pytest.raises(ValueError, match="singleton"):
            validate_workflow_timeline(dict(sessions=learn + [outline("Lextra", singleton, [])]), count, level=2)
        with pytest.raises(ValueError, match="single-preference"):
            repeated = [outline(q, singleton) for q in ("T1", "T2")]
            validate_workflow_terminal(dict(sessions=end + repeated), count, set(), level=2)
    if count >= 4:
        pairs = [["reuse" if j in (i, (i + 1) % count) else "not_applicable" for j in range(count)] for i in range(count)]
        with pytest.raises(ValueError, match="density"):
            validate_workflow_terminal(dict(sessions=[outline(str(i), p) for i, p in enumerate(pairs)]), count, set(), level=2)


def test_density_requires_every_dimension_and_limits_introductions():
    states = [["introduce"], ["reuse", "introduce"], ["reuse", "reuse", "introduce", "introduce", "introduce"],
              ["reuse"] * 5]
    with pytest.raises(ValueError, match="at most two"):
        validate_workflow_timeline(dict(sessions=[outline(str(i), p, []) for i, p in enumerate(states)]), 5, level=2)
    states = [["introduce"], ["reuse", "introduce"], ["not_applicable", "reuse", "introduce"],
              ["reuse", "not_applicable", "not_applicable", "introduce"], ["not_applicable"] * 3 + ["reuse"],
              ["reuse", "not_applicable", "reuse", "not_applicable"]]
    with pytest.raises(ValueError, match="high-density"):
        validate_workflow_timeline(dict(sessions=[outline(str(i), p, []) for i, p in enumerate(states)]), 4, level=2)


def test_edit_remaps_retained_uses_and_rejects_orphaned_sources():
    plan = dict(learning=timeline(), terminal=terminals())
    previous = dict(candidate=plan, session_ids=session_ids(None, plan, 1))
    b2 = _enrich(final(), "W1")

    def reorder(order):
        after = deepcopy(plan)
        rows = after["learning"]["sessions"]
        after["learning"]["sessions"] = [rows[i - 1] if isinstance(i, int) else i for i in order]
        return check_plan_edit(dict(after, summary="Reorder the learning sessions."), previous,
                               {"learning/sessions"}, b2, set(), 2, level=2)

    added = outline("New independent campus", ["reuse"], [])
    revised = reorder([1, added, 2, 3])
    assert revised["candidate"]["learning"]["sessions"][-1]["uses"] == [3]
    assert revised["session_ids"]["learning/4"] == "learning/3"
    for order in ([1, 3], [1, 3, 2]):
        with pytest.raises(ValueError, match="deleted or later"):
            reorder(order)
    updated = deepcopy(plan)
    updated["learning"]["sessions"][2]["uses"] = []
    change = dict(updated, summary="Use a fresh public source for the last venue.")
    with pytest.raises(ValueError, match="uses"):
        check_plan_edit(change, previous, {"learning/3/query"}, b2, set(), 2, level=2)
    revised = check_plan_edit(change, previous, {"learning/3/uses"}, b2, set(), 2, level=2)
    assert revised["candidate"] == updated and '"uses"' in revised["unified_diff"]


def test_interleaving_maps_local_steps_to_global_session_ids():
    b1 = _b1(seed=False)
    b1["workflows"].append(dict(b1["workflows"][0], workflow_id="W2"))
    work = []
    for wid in ("W1", "W2"):
        learn, end = timeline(), terminals()
        for row in [*learn["sessions"], *end["sessions"]]:
            row["query"] += wid
        work.append((_enrich(final(), wid), enrich_outlines(learn, wid), enrich_outlines(end, wid)))
    compiled = compile_blueprint(7, b1, work, level=2)
    row = compiled["learning_sessions"][5]
    assert row["uses"] == ["L04"] and row["material_ancestors"] == ["p7_L04", "p7_L06"]
    assert row["dimensions"][0]["source_session_ids"] == ["p7_L02", "p7_L04"]
    for session in compiled["terminal_sessions"]:
        expected = [1, 3, 5] if session["workflow_id"] == "W1" else [2, 4, 6]
        assert session["dimensions"][0]["source_session_ids"] == [f"p7_L{i:02}" for i in expected]


def test_only_requested_reuse_note_changes_and_round_trips_through_level_two(tmp_path):
    _, specs, records = materialize(count=2)
    spec, original = specs[1], records[1]
    assert [slot["state"] for slot in spec["active_slots"]] == ["reuse", "introduce"]
    revised = "Put East Gallery in the recommendation."
    sibling = original["rubric"]["teaching_notes"][1]
    target = "teaching_note/W1_1"
    finding = _judge_finding(target, "The gallery is booked, not the hall.", "Name East Gallery.")

    def edit(notes):
        return dict(record=dict(session_id="L02", rubric=dict(teaching_notes=notes)), summary="Name the gallery.")

    client = OfflineClient(tmp_path, {
        L2_AUDIT_B4_SESSION: [_revise(finding), B4_PASS],
        L2_EDIT_B4_SESSION: [edit([revised, "Drop the quote."]), edit([revised, sibling])],
    })
    records[1] = asyncio.run(review_session(client, spec, original, audit_client=client, max_validation_retries=1))
    assert records[1] == dict(original, rubric=dict(original["rubric"], teaching_notes=[revised, sibling]))
    first, retry = [text for system, text in client.calls if system == L2_EDIT_B4_SESSION]
    assert json.loads(first.split("\n", 1)[1])["authorized_targets"] == [target]
    assert "unauthorized edit to teaching_note/W1_2" in retry
    receipt = read_json(tmp_path / "sessions/L02_audit.json")
    assert receipt["edits_used"] == 1 and receipt["rounds"][-1]["candidate"] == records[1]
    dataset = tmp_path / "dataset"
    assemble_user_dataset(7, specs, records, dataset, level=2)
    bundle, = load_selected_dataset(dataset, level=2)
    p1, p2 = bundle.rubrics["p7_L02"].rubric_items[1:]
    assert (p1.teaching_note, p2.teaching_note) == (revised, sibling)
    assert p1.source_session_ids == ["p7_L01"] and p2.source_session_ids == ["p7_L02"]
    assert all(item.teaching_note is None for item in bundle.rubrics["p7_T01"].rubric_items)
    assert bundle.rubrics["p7_T01"].active_facts == []


def test_static_review_preserves_public_deadline_while_removing_disclosed_choice(tmp_path):
    _, specs, records = materialize()
    spec, original = specs[0], records[0]
    request = "Please recommend a venue for the exhibit. We need a reply by Friday."
    spec["query"] = request
    original["prompt"]["initial_prompt"] = request + " Pick East Gallery."
    original["rubric"]["task_items"] = [dict(requirement="Recommend one venue."), dict(requirement="Mention Friday.")]
    issue = _judge_finding("initial_prompt", "The last sentence specifies the choice.", "Keep both venues open.")
    prompt = dict(initial_prompt=request)
    unauthorized = dict(session_id="L01", prompt=prompt, rubric=dict(task_items=original["rubric"]["task_items"][:1]))
    client = OfflineClient(tmp_path, {
        L2_AUDIT_B4_SESSION: [_revise(issue), B4_PASS],
        L2_EDIT_B4_SESSION: [dict(record=unauthorized, summary="Removed the explicit choice and deadline check."),
                             dict(record=dict(session_id="L01", prompt=prompt), summary="Removed only the choice.")],
    })
    revised = asyncio.run(review_session(client, spec, original, audit_client=client, max_validation_retries=1))
    assert revised["prompt"] == dict(original["prompt"], **prompt)
    assert revised["rubric"] == original["rubric"]
    assert "unauthorized edit to rubric.task_items" in client.calls[-2][1]
    review = client.calls[-1][1]
    assert request in review and issue["evidence"] in review and "Pick East Gallery." in review


@pytest.mark.parametrize("text", ["absent", "marker marker"])
def test_inherited_prompt_anchors_must_match_once(text):
    with pytest.raises(ValueError, match="exactly one"):
        prompts._split_once(text, "marker")
    with pytest.raises(ValueError, match="exactly one"):
        prompts._sub(text, "marker", "changed")
