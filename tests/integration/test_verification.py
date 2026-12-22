"""Test behavioral trials through the production selection, response, grading and archive paths."""

import json
import threading

import pytest

from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import diagnosis, grade, selection, task
from tests.integration.verification_cases import TrialService, config_with_urls, run_round
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def test_three_independent_selections_and_blind_grades_reach_diagnosis(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-verification")
    request = "Prepare a supervisor report about the outage from Monday through Tuesday."
    guide = task(request) | {
        "task_checks": ["TASK_ONLY: cover both days."],
        "preference_checks": ["PREFERENCE_ONLY: lead with metrics."],
        "untested": ["UNTESTED: monthly charts."],
    }
    missed = grade()
    missed["criterion_results"][1].update(score=0, reason="MISSING_ACTION: no key metric.")
    service = TrialService(
        ValidationTaskOutput=[guide],
        SelectionReview=[selection(["reports"]), selection([]), selection(["notes", "reports"])],
        text=["FIRST: both days.", "SECOND: 99.9% uptime.", "THIRD: 99.9% uptime with owners."],
        JudgeOutput=[missed, grade(), grade()],
    )
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url, concurrency=1, repeats=3)
        record, archive, usage = run_round(tmp_path, config)

    assert record.error is None and record.passed and record.revision_feedback is None
    assert record.review.issues == [] and record.task.model_dump() == guide
    assert record.diagnosis.candidate_sound
    assert [trial.repeat_index for trial in record.trials] == [0, 1, 2]
    assert [trial.selected_target for trial in record.trials] == [True, False, True]
    assert [trial.selection_matched for trial in record.trials] == [True, False, True]
    assert [trial.preference_passed for trial in record.trials] == [False, True, True]
    assert record.trials[0].judge.model_dump() == missed
    assert record.trials[1].selection.status == "no_applicable"
    assert record.trials[2].selection.skills[0] == record.candidate.skill
    assert [(s.skill_id, s.version) for s in record.trials[2].selection.skills] == [
        ("reports", "candidate-1"), ("notes", "v1"),
    ]
    calls = archive.run_dir / "calls"
    assert usage.calls == len(requests) == len(list(calls.glob("*.json"))) == 12
    assert usage.total_tokens == usage.calls * 30
    for trial in record.trials:
        assert [(row.skill_id, row.version) for row in trial.selection.retrieval.candidates] == [
            ("reports", "candidate-1"), ("notes", "v1"),
        ]
        for action, call_id in (
            ("select", trial.selection.call_id),
            ("respond", trial.respond_call_id),
            ("judge", trial.judge_call_id),
        ):
            call = read_call(calls / f"{call_id}.json")
            assert call.status == "succeeded" and call.action == action
            assert call.repeat_index == trial.repeat_index and call.round_number == record.round_number
            if action == "respond":
                assert call.attempts[-1].response_text == trial.response
            if action == "judge":
                assert call.attempts[-1].parsed_output == trial.judge.model_dump()

    payloads = service.payloads
    review, = payloads["SkillReview"]
    question, = payloads["ValidationTaskOutput"]
    assert set(review) - set(question) == {"candidate", "diff"}
    assert review["diff"] == record.candidate.change_summary
    assert review["candidate"]["content"] == record.candidate.skill.content
    assert question == {k: review[k] for k in question}
    assert "CANDIDATE_ONLY" not in json.dumps(question) and "DIFF_ONLY" not in json.dumps(question)
    assert "UNRELATED_SESSION" not in json.dumps(payloads)
    for marker in ("PRIOR_RULE", "OLD_CHOICE", "PUBLIC_REQUEST", "PUBLIC_REPLY", "PUBLIC_FEEDBACK", "PUBLIC_RESULT"):
        assert marker in json.dumps(question)

    for payload in payloads["SelectionReview"]:
        assert set(payload) == {"task_input", "skill_catalog"}
        assert payload["task_input"] == [{"role": "user", "content": request}]
        assert payload["skill_catalog"][0] == {
            "skill_id": "reports", "name": "Weekly Reports", "description": "Use for supervisor status reports.",
            "headings": ["Executive briefing"],
        }
        assert "CANDIDATE_ONLY" not in json.dumps(payload)
    answers = payloads["text"]
    assert [[s["name"] for s in payload["skills"]] for payload in answers] == [
        ["Weekly Reports"], [], ["Weekly Reports", "Meeting Notes"],
    ]
    for payload in answers:
        assert set(payload) == {"messages", "skills"}
        assert payload["messages"] == [{"role": "user", "content": request}]
    for forbidden in ("PREFERENCE_ONLY", "TASK_ONLY", "PUBLIC_FEEDBACK", "OLD_CHOICE", "UNTESTED", "FIRST:"):
        assert forbidden not in json.dumps([answers, payloads["SelectionReview"]])
    for trial, payload in zip(record.trials, payloads["JudgeOutput"], strict=True):
        assert payload == {
            "request": request, "response": trial.response,
            "task_checks": [{"criterion_id": "T1", "criterion": guide["task_checks"][0]}],
            "preference_checks": [{"criterion_id": "P1", "criterion": guide["preference_checks"][0]}],
        }

    diagnosis_payload, = payloads["TrialDiagnosis"]
    assert "PROVIDER_REASONING" not in json.dumps(diagnosis_payload)
    assert diagnosis_payload["candidate"] == review["candidate"]
    assert diagnosis_payload["history"] == review["history"]
    for i, attempt in enumerate(diagnosis_payload["trials"]):
        assert attempt["skill_catalog"] == payloads["SelectionReview"][i]["skill_catalog"]
        assert attempt["loaded_skills"] == answers[i]["skills"]
        assert attempt["criterion_results"] == record.trials[i].judge.model_dump()["criterion_results"]
        assert attempt["response"] == record.trials[i].response


@pytest.mark.parametrize(("expected", "selected", "needs_diagnosis"), [
    (True, True, False), (None, True, False), (None, False, False),
    (False, False, False), (False, True, True), (True, False, True),
])
def test_selection_expectation_is_independent_of_task_quality(tmp_path, monkeypatch, expected, selected, needs_diagnosis):
    monkeypatch.setenv("VERIFY_KEY", "local-expectation")
    output = grade()
    output["criterion_results"][0].update(score=0, reason="Incorrect task total.")
    service = TrialService(
        ValidationTaskOutput=[task() | {"selection_expected": expected}],
        SelectionReview=[selection(["reports"] if selected else [])],
        JudgeOutput=[output],
    )
    with local_openai_server(service) as (url, _):
        result, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url))
    assert result.passed and result.error is None
    assert result.trials[0].preference_passed
    assert result.trials[0].judge.criterion_results[0].score == 0
    assert result.trials[0].selected_target == selected
    assert result.trials[0].selection_matched == (None if expected is None else expected == selected)
    assert (result.diagnosis is not None) == needs_diagnosis


@pytest.mark.parametrize(("failures", "sound"), [(1, False), (3, True), (3, False)])
def test_attempt_counts_do_not_decide_adoption(tmp_path, monkeypatch, failures, sound):
    monkeypatch.setenv("VERIFY_KEY", "local-trials")
    failed_grade = grade()
    failed_grade["criterion_results"][1].update(score=0, reason="The takeaway is absent.")
    feedback = None if sound else "The user requires a metric. The draft makes the metric optional."
    verdict = diagnosis() | {"candidate_sound": sound, "revision_feedback": feedback}
    service = TrialService(JudgeOutput=[failed_grade] * failures, TrialDiagnosis=[verdict])
    with local_openai_server(service) as (url, _):
        result, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url, repeats=3, concurrency=3))
    assert result.error is None and result.passed == sound
    assert result.revision_feedback == feedback
    assert len(service.payloads["TrialDiagnosis"]) == 1
    assert sum(t.preference_passed is False for t in result.trials) == failures


def test_concurrency_bound_applies_from_selection_through_grading(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-concurrency")
    service = TrialService()
    lock = threading.Lock()
    active = peak = selections = answers = 0
    both_started = threading.Event()
    last_graded = threading.Event()
    completion_order = []

    def handler(request):
        nonlocal active, peak, selections, answers
        model = request.body["model"]
        if model == "model-selector":
            with lock:
                active += 1
                selections += 1
                peak = max(peak, active)
                if selections == 2:
                    both_started.set()
            assert both_started.wait(5)
        if model == "model-responder":
            with lock:
                answers += 1
                return JsonResponse(chat_completion(f"answer-{answers}", model=model))
        if model == "model-judge":
            answer = model_input(request.body)["response"]
            if answer == "answer-1":
                assert last_graded.wait(5)
            with lock:
                completion_order.append(answer)
                active -= 1
                if answer == "answer-3":
                    last_graded.set()
        return service(request)

    with local_openai_server(handler) as (url, _):
        result, _, _ = run_round(tmp_path, config_with_urls(tmp_path, url, concurrency=2, repeats=3))
    assert result.passed and result.diagnosis is None
    assert peak == 2 and active == 0
    assert completion_order == ["answer-2", "answer-3", "answer-1"]
    assert [trial.repeat_index for trial in result.trials] == [0, 1, 2]
    assert sorted(trial.response for trial in result.trials) == sorted(completion_order)
