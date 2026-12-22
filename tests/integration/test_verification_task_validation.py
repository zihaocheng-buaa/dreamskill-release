"""Validate independent review, question, per-item grade, and diagnosis deliveries."""

import asyncio
import json

import pytest

from dreamskill import DataError, LibraryState, SkillVersion
from dreamskill.runtime import ModelRuntime
from dreamskill.storage.runs import read_call
from dreamskill.verification import verify_round
from tests.integration.learning_cases import diagnosis, grade, review, selection, task
from tests.integration.verification_cases import TrialService, config_with_urls, run_round, trial_inputs
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server


@pytest.mark.parametrize("bad_review", [
    {}, {"issues": None, "no_learning_reason": None}, {"issues": ["   "], "no_learning_reason": None},
])
def test_invalid_review_never_means_no_defects(tmp_path, monkeypatch, bad_review):
    monkeypatch.setenv("VERIFY_KEY", "local-incomplete-review")
    service = TrialService(SkillReview=[bad_review])
    with local_openai_server(service) as (url, requests):
        record, archive, _ = run_round(tmp_path, config_with_urls(tmp_path, url, max_repair_attempts=0))
    assert record.review is None and not record.passed and record.revision_feedback is None
    assert len(requests) == 1 and record.error.call_id == record.review_call_id
    call = read_call(archive.run_dir / "calls" / f"{record.review_call_id}.json")
    assert call.status == "failed" and call.attempts[0].error is not None


def test_no_supported_learning_stops_before_trial_or_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-no-learning")
    reason = "The extra detail originates entirely in the assistant's suggestion."
    service = TrialService(SkillReview=[review() | {"no_learning_reason": reason}])
    with local_openai_server(service) as (url, requests):
        record, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url))
    assert record.reason == reason and not record.passed and record.error is None
    assert len(requests) == 1 and record.task is None and record.revision_feedback is None


@pytest.mark.parametrize("problem", [
    {"request": "   "}, {"request": None}, {"selection_expected": "false"},
    {"task_checks": []}, {"preference_checks": []}, {"untested": [" "]},
    {"request": "  public_request:    REPORT ON UPTIME. "},
    {"limitation": "The requested action is unobservable."},
    {"request": None, "selection_expected": None, "limitation": "No visible result."},
])
def test_repair_unusable_question_before_selection(tmp_path, monkeypatch, problem):
    monkeypatch.setenv("VERIFY_KEY", "local-repair-task")
    fresh = task("Explain the weekly retention figures.") | {"untested": ["Unrelated chart formatting."]}
    service = TrialService(ValidationTaskOutput=[task() | problem, fresh])
    with local_openai_server(service) as (url, _):
        record, archive, usage = run_round(tmp_path, config_with_urls(tmp_path, url))
    assert record.passed and record.task.model_dump() == fresh
    assert usage.calls == 6
    call = read_call(archive.run_dir / "calls" / f"{record.task_generation_call_id}.json")
    assert [a.status for a in call.attempts] == ["failed", "succeeded"]
    assert call.attempts[0].error.kind == "invalid_output" and call.attempts[1].repair_feedback
    selector, = service.payloads["SelectionReview"]
    assert selector["task_input"] == [{"role": "user", "content": fresh["request"]}]
    assert "Unrelated chart" not in json.dumps(selector)
    assert "Unrelated chart" not in json.dumps(service.payloads["JudgeOutput"])


@pytest.mark.parametrize("problem", ["duplicate", "wrong_order", "omission", "unknown", "boolean", "nonbinary", "reason"])
def test_grader_repairs_exactly_ordered_criterion_coverage(tmp_path, monkeypatch, problem):
    monkeypatch.setenv("VERIFY_KEY", "local-grade-repair")
    bad = grade()
    rows = bad["criterion_results"]
    if problem == "duplicate":
        rows.append(rows[-1])
    elif problem == "wrong_order":
        rows.reverse()
    elif problem == "omission":
        rows.pop()
    elif problem == "unknown":
        rows[1]["criterion_id"] = "P2"
    elif problem == "boolean":
        rows[0]["score"] = True
    elif problem == "nonbinary":
        rows[1]["score"] = 2
    else:
        rows[1]["reason"] = ""
    service = TrialService(JudgeOutput=[bad, grade()])
    with local_openai_server(service) as (url, _):
        record, archive, _ = run_round(tmp_path, config_with_urls(tmp_path, url))
    assert record.passed and record.diagnosis is None
    trial, = record.trials
    assert trial.judge.model_dump() == grade()
    call = read_call(archive.run_dir / "calls" / f"{trial.judge_call_id}.json")
    assert [a.status for a in call.attempts] == ["failed", "succeeded"]
    assert call.attempts[0].error.kind == "invalid_output" and call.attempts[1].repair_feedback


@pytest.mark.parametrize(("scores", "expected"), [([1, 1], True), ([0, None], False), ([None, 1], None)])
def test_nullable_checks_preserve_the_other_observations(tmp_path, monkeypatch, scores, expected):
    monkeypatch.setenv("VERIFY_KEY", "local-nullable")
    guide = task() | {
        "task_checks": ["Instructions for a handoff.", "Compute the mean."],
        "preference_checks": ["Retain reusable detail.", "Record the source dates."],
    }
    rows = [
        {"criterion_id": criterion, "score": score, "reason": "Observed." if score is not None else "Log missing."}
        for criterion, score in zip(["T1", "T2", "P1", "P2"], [0, None, *scores], strict=True)
    ]
    service = TrialService(ValidationTaskOutput=[guide], JudgeOutput=[{"criterion_results": rows}])
    with local_openai_server(service) as (url, _):
        record, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url))
    trial, = record.trials
    assert trial.judge.model_dump()["criterion_results"] == rows
    assert trial.preference_passed is expected
    assert (record.diagnosis is not None) == (expected is False)
    assert record.passed == (expected is not None)
    assert record.error is None
    if expected is None:
        assert "lacked evidence" in record.reason


def test_diagnosis_cannot_both_approve_and_request_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-diagnosis")
    inconsistent = diagnosis() | {"revision_feedback": "Please revise."}
    service = TrialService(SelectionReview=[selection([])], TrialDiagnosis=[inconsistent])
    with local_openai_server(service) as (url, _):
        record, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url, max_repair_attempts=0))
    assert not record.passed and record.revision_feedback is None and record.diagnosis is None
    assert record.error.call_id == record.diagnosis_call_id


def test_diagnosis_distinguishes_absent_from_skipped_catalog_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-retrieval")
    service = TrialService(
        ValidationTaskOutput=[task("Analyze shipments.")], SelectionReview=[selection([])],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url)
        inputs, candidate, library = trial_inputs(tmp_path, config)
        skills = library.skills + [
            SkillVersion(
                skill_id=f"other-{i}", version="v1", name=f"Shipping {i}",
                description="Analyze shipments.", content="## Shipments\n- UNSELECTED_CONTENT",
            )
            for i in range(30)
        ]
        snapshot = library.snapshot.model_copy(update={"skills": {s.skill_id: s.version for s in skills}})
        expanded = LibraryState(snapshot=snapshot, skills=skills)

        async def run():
            async with ModelRuntime(config) as runtime:
                return await verify_round(inputs, candidate, expanded, runtime, config.verification)

        result = asyncio.run(run())

    trial, = result.trials
    assert trial.selection.retrieval.mode == "bm25_top30" and trial.selection_matched is False
    assert candidate.skill.skill_id not in [row.skill_id for row in trial.selection.retrieval.candidates]
    observed = service.payloads["SelectionReview"][0]["skill_catalog"]
    assert len(observed) == 30 and candidate.skill.name not in [row["name"] for row in observed]
    diagnosis_payload, = service.payloads["TrialDiagnosis"]
    assert diagnosis_payload["trials"][0]["skill_catalog"] == observed
    assert diagnosis_payload["trials"][0]["loaded_skills"] == []
    assert "UNSELECTED_CONTENT" not in json.dumps(diagnosis_payload)


def test_candidate_must_be_the_pinned_version_for_this_decision(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-candidate")
    with local_openai_server(TrialService()) as (url, requests):
        config = config_with_urls(tmp_path, url)
        inputs, candidate, library = trial_inputs(tmp_path, config)

        async def run():
            async with ModelRuntime(config) as runtime:
                for update in (
                    {"decision_id": "other"},
                    {"parent_version": "other"},
                    {"skill": candidate.skill.model_copy(update={"content": "Unpinned body."})},
                ):
                    with pytest.raises(DataError):
                        await verify_round(inputs, candidate.model_copy(update=update), library, runtime, config.verification)

        asyncio.run(run())
    assert requests == []


def test_structured_tool_mode_uses_object_outputs_for_every_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-tools")
    values = {
        **TrialService().defaults,
        "SelectionReview": selection([]),
    }
    names = []

    def handler(request):
        model = request.body["model"]
        if model == "model-responder":
            return JsonResponse(chat_completion(values["text"], model=model))
        tool, = request.body["tools"]
        function = tool["function"]
        name = function["name"]
        names.append(name)
        assert function["parameters"]["type"] == "object"
        return JsonResponse(chat_completion(
            None, model=model, finish_reason="tool_calls", tool_calls=[{
                "id": f"call-{name}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(values[name])},
            }],
        ))

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url)
        defaults = config.defaults.model_copy(update={"output_mode": "tool"})
        record, _, _ = run_round(tmp_path, config.model_copy(update={"defaults": defaults}))
    assert record.passed and record.diagnosis.candidate_sound
    assert names == ["SkillReview", "ValidationTaskOutput", "SelectionReview", "JudgeOutput", "TrialDiagnosis"]
