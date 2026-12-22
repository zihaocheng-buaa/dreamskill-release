import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_empirical import pending_empirical_reviews, run_empirical_repair
from benchmark.l1_synthesis.blueprint.b4_grading import build_eval_rubric_items
from benchmark.l1_synthesis.blueprint.b4_repair_io import teaching_sources
from benchmark.l1_synthesis.blueprint.b4_repair_prompts import DIAGNOSE_SESSION, VERIFY_LESSON
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.client import validation_attempt
from eval.prompts import RUBRIC_CHECK_PROMPT


def session(sid, phase, *, step=1):
    teaching = phase == "learning" and step == 1
    slots = [dict(dimension_id=did, state="introduce" if teaching else "reuse",
                  scope=scope, prefer=rule, superseded_prefer=None, source_session_ids=["p_L1"],
                  teaching_note=rule if teaching else None) for did, scope, rule in (
                      ("travel", "Choosing a venue", "Pick the shortest trip."),
                      ("close", "Sending an invitation", "End with a yes/no question."),
                  )]
    spec = dict(session_id=sid, public_session_id=f"p_{sid}", workflow_id="W", workflow_step=step, phase=phase,
                session_kind="teach_or_evolve" if teaching else "reuse", active_slots=slots,
                identity_facts=["User's name: Lee"], active_facts=[s["prefer"] for s in slots])
    rubric = dict(task_items=[dict(requirement="Invite the team to a venue.")],
                  personalization_items=[dict(dimension_id=s["dimension_id"], requirement=s["prefer"]) for s in slots],
                  teaching_notes=["For venues, travel matters.", "End with a yes/no question."] if teaching else [])
    record = dict(session_id=sid, prompt=dict(initial_prompt=f"{sid} team invite. Pier: 5 min, Park: 20 min.",
                                             task_goal="I need an invitation.", on_demand_facts=[]), rubric=rubric)
    return spec, record


def calibration(spec, records):
    sid = spec["session_id"]
    items = build_eval_rubric_items(spec, records[sid]["rubric"])
    opening = records[sid]["prompt"]["initial_prompt"]
    prefs = [dict(scope=s["scope"], prefer=rule) for s, rule in
             zip(spec["active_slots"], ("Pick the longer journey.", "End with an open invitation."), strict=True)]
    reverse = [dict(item, requirement=rule["prefer"]) for item, rule in zip(items[1:], prefs, strict=True)]

    def grades(criteria, success):
        return {i["item_id"]: dict(item_id=i["item_id"], reason="Recorded reason.",
                                    status="pass" if success or i["category"] == "task" else "fail")
                for i in criteria}

    def probe(name, success, **context):
        return dict(inputs=dict(initial_prompt=opening, **context), reply=f"Frozen {name} reply.",
                    rubric_items=deepcopy(items), item_checks=grades(items, success))

    history = [dict(initial_prompt=records[key]["prompt"]["initial_prompt"],
                    teaching_notes=records[key]["rubric"]["teaching_notes"]) for key in ("L1", "L2")]
    return dict(session_id=sid, zero_memory=probe("blind", False), positive=probe("positive", True),
                negative=probe("negative", False, active_preferences=prefs), superseded=None,
                focused=probe("focused", True, related_learning=history, identity_facts=spec["identity_facts"]),
                swapped=dict(rubric_items=reverse, positive_checks=grades(reverse, False),
                             negative_checks=grades(reverse, True)))


@pytest.fixture
def case(tmp_path):
    specs, records = zip(session("L1", "learning"), session("L2", "learning", step=2),
                         session("T1", "terminal"), session("T2", "terminal", step=2), strict=True)
    mapping = {r["session_id"]: r for r in records}
    evidence = calibration(specs[2], mapping)
    evidence["focused"]["item_checks"]["P_travel"]["status"] = "fail"
    return dict(out_dir=tmp_path, session_id="T1", specs=list(specs), records=mapping,
                evidence=evidence, refresh=None, max_validation_retries=0)


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []
        self.attempts = []

    async def ask_messages(self, label, messages, **options):
        self.requests.append(deepcopy(messages))
        self.attempts.append(validation_attempt.get())
        return json.dumps(next(self.steps))


def run(case, model):
    return asyncio.run(run_empirical_repair(model, model, **case))


def teach():
    return dict(action="teaching", session_id="L1", dimension_id="travel", summary="Missing decision.",
                gap="The note mentions travel but gives no direction.", findings=[
                    dict(target="teaching_notes", evidence="Only travel matters.",
                         change="Specify the choice between feasible venues in the travel note.")
                ])


ACCEPT = dict(action="accept", summary="The corrected session now distinguishes both choices.")


@pytest.mark.parametrize("focused,positive,allowed", [
    ("pass", "pass", False), ("pass", "fail", False), ("fail", "fail", False), ("fail", "pass", True),
])
def test_same_dimension_pair_required(case, focused, positive, allowed):
    evidence = case["evidence"]
    evidence["focused"]["item_checks"]["P_travel"]["status"] = focused
    evidence["positive"]["item_checks"]["P_travel"]["status"] = positive
    spec = case["specs"][2]
    sources = teaching_sources(spec, evidence, case["specs"][:2])
    assert sources == ({"travel": dict(session_id="L1", note_index=0)} if allowed else {})
    if not allowed:
        evidence["zero_memory"]["item_checks"]["T1"]["status"] = "fail"
        with pytest.raises(UnverifiedAudit, match="same focused-fail"):
            run(case, Script(teach()))


@pytest.mark.parametrize("invalid", ["sibling", "wrong_source", "wrong_workflow", "superseded", "empty_gap"])
def test_reject_unverified_or_cross_dimension_teaching(case, invalid):
    proposal = teach()
    if invalid == "sibling":
        proposal["dimension_id"] = "close"
    elif invalid == "wrong_source":
        proposal["session_id"] = "L2"
    elif invalid == "wrong_workflow":
        case["specs"][0]["workflow_id"] = "other"
        case["evidence"]["focused"]["inputs"]["related_learning"].pop(0)
    elif invalid == "superseded":
        case["specs"][2]["active_slots"][0]["source_session_ids"].append("p_L2")
    else:
        proposal["gap"] = ""
    model = Script(proposal)
    with pytest.raises(UnverifiedAudit):
        run(case, model)
    assert len(model.requests) == 1


def test_positive_failure_forces_local_review(case):
    case["evidence"]["positive"]["item_checks"]["P_travel"]["status"] = "fail"
    with pytest.raises(UnverifiedAudit, match="positive preference failure"):
        run(case, Script(ACCEPT))


@pytest.mark.parametrize("field", ["teaching_notes", "initial_prompt"])
def test_teaching_only_refreshes_focused_and_invalidates_dependents_across_resume(case, tmp_path, field):
    specs, records = case["specs"], case["records"]
    previous = deepcopy(records)
    sibling = dict(case, session_id="T2", evidence=calibration(specs[3], records))
    assert not run(sibling, Script())["changed_records"]
    proposal = teach()
    source = deepcopy(records["L1"])
    if field == "teaching_notes":
        source["rubric"]["teaching_notes"][0] = "Choose the shortest trip for a venue."
    else:
        proposal["findings"][0].update(target=field, change="Restore the venue travel times.")
        source["prompt"][field] += " Train times are measured from the office."
    model = Script(proposal, proposal, dict(record=source, summary="Clarified the learning context."), ACCEPT)
    refreshed = []

    async def refresh(spec, updated, *, focused_only):
        assert focused_only and updated["L1"] == source and updated["T1"] == previous["T1"]
        refreshed.append(spec["session_id"])
        return dict(calibration(spec, updated)["focused"], reply="The nearer venue. Can you join?")

    case["refresh"] = refresh
    result = run(case, model)
    assert result["changed_records"] == {"L1": source}
    assert records == previous and refreshed == ["T1"]
    assert result["edits_used"] == 1 and result["review_required"] == ["L1", "L2", "T2"]
    assert result["evidence"]["focused"]["item_checks"]["P_travel"]["status"] == "pass"
    for name in ("positive", "negative", "zero_memory", "swapped"):
        assert result["evidence"][name] == case["evidence"][name]
    assert model.requests[1][0]["content"].startswith(VERIFY_LESSON)
    assert model.requests[2][0]["content"].startswith(EDIT_B4_SESSION)
    assert model.requests[3][0]["content"].startswith(DIAGNOSE_SESSION)
    assert "a/L1" in json.loads(model.requests[3][1]["content"])["unified_diff"]
    assert run(case, Script()) == result and refreshed == ["T1"]
    applied = records | result["changed_records"]
    assert pending_empirical_reviews(tmp_path, specs, applied) == ["L1", "L2", "T2"]
    assert read_json(tmp_path / "edit_reviews/T1.json")["edits_used"] == 1
    run(dict(sibling, records=applied, evidence=calibration(specs[3], applied)), Script(ACCEPT))
    assert "T2" not in pending_empirical_reviews(tmp_path, specs, applied)


def test_lesson_acceptance_keeps_the_other_probe_diagnosis(case, tmp_path):
    case["evidence"]["zero_memory"]["item_checks"]["P_travel"]["status"] = "pass"
    review = dict(action="accept", summary="The public travel times support a coincidental blind hit.")
    lesson = dict(action="accept", summary="The focused answer ignored a clear standing choice.")
    model = Script(review, lesson)
    result = run(case, model)
    assert not result["changed_records"]
    saved = read_json(tmp_path / "edit_reviews/T1.json")
    summary = saved["rounds"][-1]["verdict"]["diagnosis"]["summary"]
    assert review["summary"] in summary and lesson["summary"] in summary
    assert run(case, Script()) == result


def test_lesson_verifier_can_decline_direct_teaching_proposal(case):
    model = Script(teach(), ACCEPT)
    result = run(case, model)
    assert model.requests[1][0]["content"].startswith(VERIFY_LESSON)
    assert not result["changed_records"] and result["edits_used"] == 0


@pytest.mark.parametrize("legacy", [None, "older lesson verifier"])
def test_approval_depends_on_lesson_verifier(case, tmp_path, legacy):
    run(case, Script(ACCEPT, ACCEPT))
    path = tmp_path / "edit_reviews/T1.json"
    checkpoint = read_json(path)
    context = checkpoint["source"]["context"]
    if legacy is None:
        context.pop("verify_lesson", None)
    else:
        context["verify_lesson"] = legacy
    write_json(path, checkpoint)
    assert "T1" in pending_empirical_reviews(tmp_path, case["specs"], case["records"])
    model = Script(ACCEPT, ACCEPT)
    result = run(case, model)
    assert model.requests[1][0]["content"].startswith(VERIFY_LESSON)
    assert read_json(path)["source"]["context"]["verify_lesson"] == VERIFY_LESSON
    assert run(case, Script()) == result


def wrong_note(case):
    source = deepcopy(case["records"]["L1"])
    source["rubric"]["teaching_notes"][1] = "Also changed a sibling."
    return dict(record=source, summary="Changed the wrong note.")


@pytest.mark.parametrize("invalid", [False, True])
def test_reject_sibling_teaching_note_change_with_shared_retry_limit(case, tmp_path, invalid):
    case["max_validation_retries"] = 1
    model = Script(teach(), teach(), {} if invalid else wrong_note(case), wrong_note(case))
    with pytest.raises(UnverifiedAudit, match="unrelated teaching"):
        run(case, model)
    assert len(model.requests) == 4
    assert read_json(tmp_path / "edit_reviews/T1.json")["edits_used"] == 0


def test_retry_bad_lesson_edit_preserves_other_notes_and_costs_one_edit(case):
    case["max_validation_retries"] = 1
    source = deepcopy(case["records"]["L1"])
    source["rubric"]["teaching_notes"][0] = "Choose the nearest venue."
    model = Script(teach(), teach(), wrong_note(case), dict(record=source, summary="Travel only."), ACCEPT)

    async def refresh(spec, updated, *, focused_only):
        assert focused_only and updated["L1"] == source
        return calibration(spec, updated)["focused"]

    case["refresh"] = refresh
    result = run(case, model)
    assert result["edits_used"] == 1 and result["changed_records"] == {"L1": source}
    assert model.requests[3][0]["content"].startswith(EDIT_B4_SESSION)
    assert model.attempts == [0, 0, 0, 1, 0]
    feedback = model.requests[3][1]["content"]
    assert "teaching_notes[1]" in feedback and "teaching_notes[0]" in feedback
    assert run(case, Script()) == result


def test_direction_dispute_uses_competing_criterion_only(case):
    evidence = case["evidence"]
    evidence["focused"]["item_checks"]["P_travel"]["status"] = "pass"
    evidence["swapped"]["positive_checks"]["P_close"]["status"] = "pass"
    model = Script(dict(action="regrade", probe="swapped_positive", item_id="P_close",
                        summary="The question is not open ended."),
                   dict(item_checks=[dict(item_id="P_close", status="fail", reason="Yes/no only.")]))
    result = run(case, model)
    assert not result["changed_records"] and result["edits_used"] == 0
    request = json.loads(model.requests[1][1]["content"])
    assert request["messages"][-1]["content"] == evidence["positive"]["reply"]
    assert request["rubric"] == evidence["swapped"]["rubric_items"][1:]
    assert all("yes/no" not in f for f in request["active_facts"])
    assert result["evidence"]["positive"] == evidence["positive"]
    assert result["evidence"]["swapped"]["positive_checks"]["P_close"]["status"] == "fail"


def test_rubric_regrades_each_original_reply_without_resetting_swapped_or_siblings(case):
    case["evidence"]["positive"]["item_checks"]["P_travel"]["status"] = "fail"
    current = deepcopy(case["records"]["T1"])
    current["rubric"]["personalization_items"][0]["requirement"] = "Choose the shortest trip."
    decision = dict(action="rubric", summary="Wrong restriction.", findings=[
        dict(target="P_travel", evidence="Observed tie.", change="Accept any closest venue.")
    ])
    grades = [dict(item_checks=[dict(item_id="P_travel", status=status, reason="Compared distances.")])
              for status in ("fail", "pass", "pass", "fail")]
    model = Script(decision, dict(record=current, summary="Clarified ties."), *grades, ACCEPT)
    result = run(case, model)
    payloads = [json.loads(messages[1]["content"]) for messages in model.requests
                if messages[0]["content"].startswith(RUBRIC_CHECK_PROMPT)]
    assert [p["messages"][-1]["content"] for p in payloads] == [
        case["evidence"][name]["reply"] for name in ("zero_memory", "focused", "positive", "negative")
    ]
    assert all([i["item_id"] for i in p["rubric"]] == ["P_travel"] for p in payloads)
    assert result["evidence"]["swapped"] == case["evidence"]["swapped"]
    assert result["evidence"]["positive"]["item_checks"]["P_close"] == (
        case["evidence"]["positive"]["item_checks"]["P_close"]
    )


def test_stale_learning_and_wrong_session_cannot_authorize_teaching(case):
    case["evidence"]["focused"]["inputs"]["related_learning"][0]["initial_prompt"] = "Different lesson."
    with pytest.raises(ValueError, match="stale focused"):
        run(case, Script())
    case["evidence"]["session_id"] = "T2"
    with pytest.raises(ValueError, match="session mismatch"):
        run(case, Script())


def test_acceptance_requires_verifying_the_actual_lesson_not_the_intended_note(case):
    source = deepcopy(case["records"]["L1"])
    source["rubric"]["teaching_notes"][0] = "For venues choose the shortest trip."
    model = Script(ACCEPT, teach(), dict(record=source, summary="Supplied the missing direction."), ACCEPT)

    async def refresh(spec, updated, *, focused_only):
        assert focused_only
        return calibration(spec, updated)["focused"]

    case["refresh"] = refresh
    result = run(case, model)
    assert result["changed_records"] == {"L1": source}
    packet = json.loads(model.requests[1][1]["content"])
    choice, = packet["choices"]
    assert choice["lesson"] == dict(initial_prompt=source["prompt"]["initial_prompt"],
                                    note="For venues, travel matters.")
    assert choice["prefer"] == "Pick the shortest trip."
    assert packet["positive"]["reply"] == case["evidence"]["positive"]["reply"]
    assert packet["focused"]["reply"] == case["evidence"]["focused"]["reply"]


def test_sufficient_lesson_does_not_authorize_an_edit_just_because_of_scores(case):
    case["records"]["L1"]["rubric"]["teaching_notes"][0] = "Pick the shortest trip."
    case["evidence"]["focused"]["inputs"]["related_learning"][0]["teaching_notes"][0] = "Pick the shortest trip."
    verdict = dict(action="accept", summary="The source explicitly asks for the shortest trip.")
    result = run(case, Script(ACCEPT, verdict))
    assert not result["changed_records"] and not result["review_required"]
    assert result["edits_used"] == 0


def test_terminal_prompt_change_collects_a_new_calibration_once(case):
    old = case["records"]["T1"]
    revised = deepcopy(old)
    revised["prompt"]["initial_prompt"] += " Both venues have space available."
    decision = dict(action="prompt", summary="Missing availability.", findings=[
        dict(target="initial_prompt", evidence="No availability.", change="Restore both availability facts.")
    ])
    model = Script(decision, dict(record=revised, summary="Added availability."), ACCEPT)
    calls = []

    async def refresh(spec, updated, *, focused_only):
        assert not focused_only
        calls.append(spec["session_id"])
        fresh = calibration(spec, updated)
        for name in ("zero_memory", "focused", "positive", "negative"):
            fresh[name]["reply"] = f"New {name} reply."
        return fresh

    case["refresh"] = refresh
    result = run(case, model)
    assert run(case, Script()) == result and calls == ["T1"]
    assert list(result["changed_records"]) == ["T1"]
    for name in ("zero_memory", "focused", "positive", "negative"):
        assert result["evidence"][name]["inputs"]["initial_prompt"] == revised["prompt"]["initial_prompt"]
        assert result["evidence"][name]["reply"] == f"New {name} reply."
