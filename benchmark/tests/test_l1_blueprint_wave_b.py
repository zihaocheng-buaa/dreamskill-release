import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import b4_sessions, run_b4_persona, run_b4_selected_sessions
from benchmark.l1_synthesis.blueprint.b4_audit import review_session
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_grading import grade_session_turn1
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import load_persona_source, load_session_evidence
from benchmark.l1_synthesis.blueprint.b4_verify import review_inputs
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit
from benchmark.tests.l1_blueprint_fixtures import B4_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, _card, _rubric
from benchmark.tests.l1_blueprint_static_fixtures import audit, static_blueprint, static_client
from eval.dataset import load_selected_dataset
from eval.prompts import RUBRIC_CHECK_PROMPT


@pytest.mark.parametrize("passed", [True, False])
def test_three_objections_receive_verdict_and_no_rebuild(tmp_path, passed):
    raw, bp = static_blueprint()
    original = deepcopy(bp)
    instruction = _revise(_judge_finding("initial_prompt", change="State which venue to select."))
    conflicts = [dict(unresolved=f"Conflict {n}: naming the winner reveals a private rule.") for n in range(3)]
    client = static_client(tmp_path, raw, bp, judge=[instruction] * 3 + [B4_PASS if passed else instruction],
                           editor=conflicts)
    if passed:
        _, records = audit(client, raw, bp, {"L01"})
        assert records[0]["rubric"]["teaching_notes"]
    else:
        with pytest.raises(QualityFailure, match="after 3 edits"):
            audit(client, raw, bp, {"L01"})
    assert bp == original
    calls = [prompt for _, prompt, _ in client.calls]
    assert calls == [b4_sessions.SESSION_PROMPT, b4_sessions.SESSION_RUBRIC, AUDIT_B4_SESSION,
                     *([EDIT_B4_SESSION, AUDIT_B4_SESSION] * 3)]
    state = read_json(tmp_path / "sessions/L01_audit.json")
    assert state["category"] == "b4_static" and state["edits_used"] == 3
    assert [row["unresolved"] for row in state["rounds"][1:]] == [row["unresolved"] for row in conflicts]
    reviews = [md for _, system, md in client.calls if system == AUDIT_B4_SESSION]
    edits = [json.loads(md.split("\n", 1)[1]) for _, system, md in client.calls if system == EDIT_B4_SESSION]
    for index, row in enumerate(conflicts):
        assert row["unresolved"] in reviews[index + 1]
        if index:
            assert conflicts[index - 1]["unresolved"] not in reviews[index + 1]
            assert edits[index]["previous_review"]["unresolved"] == conflicts[index - 1]["unresolved"]
    assert state["rounds"][-1]["candidate"] == state["source"]["draft"]


@pytest.mark.parametrize("field", ["SESSION_PROMPT", "SESSION_RUBRIC"])
def test_b4_generation_checkpoint_tracks_both_templates(tmp_path, monkeypatch, field):
    raw, bp = static_blueprint()
    spec = b4_sessions.prepare_session_specs(raw, bp)[0]
    record = asyncio.run(b4_sessions.run_b4_session(static_client(tmp_path, raw, bp), spec))
    saved = read_json(tmp_path / "sessions/L01.json")
    monkeypatch.setattr(b4_sessions, field, getattr(b4_sessions, field) + "\nRevised contract.")
    client = OfflineRepairClient(tmp_path, {
        b4_sessions.SESSION_PROMPT: [record["prompt"]], b4_sessions.SESSION_RUBRIC: [_rubric(["W1_1"])],
    })
    asyncio.run(b4_sessions.run_b4_session(client, spec, previous=saved, reuse_checkpoint=False))
    assert [system for _, system, _ in client.calls] == (
        [b4_sessions.SESSION_PROMPT, b4_sessions.SESSION_RUBRIC] if field == "SESSION_PROMPT"
        else [b4_sessions.SESSION_RUBRIC]
    )
    key = "rubric_input" if field == "SESSION_RUBRIC" else "prompt_input"
    assert read_json(tmp_path / "sessions/L01.json")[key] != saved[key]


@pytest.mark.parametrize("invalid,error", [({}, "empty JSON object"), ({"task_items": []}, "session rubric")])
def test_session_prompt_survives_rubric_interruption_and_rejects_missing_record_fields(tmp_path, invalid, error):
    raw, bp = static_blueprint()
    client = static_client(tmp_path, raw, bp)
    spec = b4_sessions.prepare_session_specs(raw, bp)[0]
    client.responses[b4_sessions.SESSION_RUBRIC] = lambda *_: invalid
    with pytest.raises(UnverifiedAudit, match=error):
        asyncio.run(b4_sessions.run_b4_session(client, spec, max_validation_retries=0))
    resumed = OfflineRepairClient(tmp_path, {b4_sessions.SESSION_RUBRIC: [_rubric(["W1_1"])]})
    record = asyncio.run(b4_sessions.run_b4_session(resumed, spec))
    assert record["prompt"] == _card(spec["query"])
    path = tmp_path / "sessions/L01.json"
    saved = read_json(path)
    saved["rubric"].pop("teaching_notes")
    write_json(path, saved)
    with pytest.raises(ValueError, match="teaching_notes"):
        asyncio.run(b4_sessions.run_b4_session(resumed, spec))


def test_selected_terminal_reviews_only_the_selected_session(tmp_path):
    raw, bp = static_blueprint(2)
    client = static_client(tmp_path, raw, bp)
    records = asyncio.run(run_b4_selected_sessions(client, raw, bp, {"p7_T02"}))
    assert [record["session_id"] for record in records] == ["T02"]
    ids = [label.split("-")[1] for label, system, _ in client.calls if system == AUDIT_B4_SESSION]
    assert ids == ["T02"]
    assert not list((tmp_path / "sessions").glob("L*.json"))
    assert "W2_1" in client.calls[-1][2]
    assert "W1_1" not in client.calls[-1][2]
    with pytest.raises(ValueError, match="unknown sessions"):
        asyncio.run(run_b4_selected_sessions(client, raw, bp, {"L00"}))


def test_edited_teaching_note_is_published_and_survives_resume(tmp_path):
    raw, bp = static_blueprint()
    note = "For future venue choices, pick the shortest journey."
    changed = False

    def judge(label, _):
        nonlocal changed
        if label.startswith("b4-L01-") and not changed:
            changed = True
            return _revise(_judge_finding("teaching_notes"))
        return B4_PASS

    def editor(_, md):
        record = json.loads(md.partition("\n")[2])["record"]
        record["rubric"]["teaching_notes"] = [note]
        return dict(record=record, summary="Clarified the standing choice.")

    folder = tmp_path / "personas/7"
    client = static_client(folder, raw, bp, judge=judge, editor=editor)
    write_json(folder / "blueprint.json", bp)
    for index in range(2):
        dataset = tmp_path / f"dataset-{index}"
        asyncio.run(run_b4_persona(client, raw, bp, dataset_dir=dataset))
        loaded, = load_selected_dataset(dataset, level=1, user_ids=["p7"])
        assert loaded.rubrics["p7_L01"].rubric_items[-1].teaching_note == note
        _, _, bundle, specs = load_persona_source(tmp_path, 7, dataset)
        load_session_evidence(folder, bundle, specs, specs, bind_source=True)
        if index:
            assert client.calls == []
        else:
            terminal, = [md for label, system, md in client.calls if "-T01-" in label and system == AUDIT_B4_SESSION]
            assert note not in terminal
            rereview, = [md for label, system, md in client.calls if "-L01-audit-2-" in label]
            assert note in rereview and '"teaching_note":' not in rereview
        client.calls.clear()


def test_distinct_accepted_branches_are_passed_to_turn1_without_a_fixed_winner(tmp_path):
    raw, bp = static_blueprint()
    spec = b4_sessions.prepare_session_specs(raw, bp)[0]
    spec["active_slots"][0]["prefer"] = "Recommend exactly one studio."
    rule = "Recommend any one of A, B or C. A tie does not meet the preference."
    rubric = _rubric(["W1_1"])
    rubric["personalization_items"][0]["requirement"] = rule
    client = OfflineRepairClient(tmp_path, {
        b4_sessions.SESSION_PROMPT: [dict(initial_prompt="Compare these studios. A, B and C are available.",
                                         task_goal="I want advice.", on_demand_facts=[])],
        b4_sessions.SESSION_RUBRIC: [rubric], AUDIT_B4_SESSION: [B4_PASS],
    })
    draft = asyncio.run(b4_sessions.run_b4_session(client, spec))
    record = asyncio.run(review_session(client, spec, draft, audit_client=client))

    def grade(_, payload):
        assert payload["rubric"][-1]["requirement"] == rule
        selected = payload["messages"][-1]["content"].split(" and ")
        return dict(item_checks=[
            dict(item_id="T1", status="pass", reason="Compares studios."),
            dict(item_id="T2", status="pass", reason="Provides advice."),
            dict(item_id="P_W1_1", status="pass" if len(selected) == 1 else "fail", reason="Counted choices."),
        ])

    judge = OfflineRepairClient(tmp_path, {RUBRIC_CHECK_PROMPT: grade})
    statuses = [asyncio.run(grade_session_turn1(judge, "choice", spec, record, reply))["P_W1_1"]["status"]
                for reply in ("A", "B", "C", "A and B")]
    assert statuses == ["pass", "pass", "pass", "fail"]


def test_prior_teaching_is_local_and_preserves_learning_provenance():
    raw, bp = static_blueprint(2)
    specs = b4_sessions.prepare_session_specs(raw, bp)
    evidence = review_inputs(specs[-1], specs)
    assert "W1_1" not in json.dumps(evidence)
    slot = evidence["spec"]["active_slots"][0]
    assert slot["dimension_id"] == "W2_1" and slot["superseded_prefer"]
    assert slot["source_session_ids"] == ["learning/1", "learning/3"]
    assert specs[-2]["query"] not in json.dumps(evidence)


def test_b4_voice_pool_filters_raw_placeholder_openings():
    texts = {"placeholder": "prompt", "garbage": "???", "good": "Could you check these delivery notes?"}
    raw = dict(sessions={ref: [dict(role="user", content=value)] for ref, value in texts.items()},
               utterance_pool=[dict(ref=ref, text=value) for ref, value in texts.items()])
    voices, fallback = b4_sessions._collect_voices(raw, {"good": ["W1"]}, set())
    assert voices == {"W1": [texts["good"]]} and fallback == []


def test_prompt_guards_cover_hierarchy_and_transfer():
    for prompt in (b4_sessions.SESSION_RUBRIC, AUDIT_B4_SESSION, EDIT_B4_SESSION):
        assert "the other plausible options/mechanisms not chosen as primary" in prompt
        assert "secondary" in prompt and "public" in prompt
    for prompt in (b4_sessions.SESSION_PROMPT, AUDIT_B4_SESSION):
        assert "framing thesis" in prompt and "faithful polishing alone" in prompt
    assert "counterpart structure" not in AUDIT_B4_SESSION and "effective choice" in AUDIT_B4_SESSION
    assert "unified_diff" in AUDIT_B4_SESSION and "unresolved" in AUDIT_B4_SESSION
