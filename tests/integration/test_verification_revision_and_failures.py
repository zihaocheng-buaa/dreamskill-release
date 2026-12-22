"""One blind revision, recoverable incomplete trials and fatal interruptions over loopback HTTP."""

import asyncio
import errno
import json
import os
from pathlib import Path
import threading

import httpx
import pytest

from dreamskill import learn, read_library, read_run
from dreamskill.runtime import CallArchiveError, ModelRuntime
from dreamskill.storage.runs import RunArchive, read_call
from dreamskill.verification import verify_round
from tests.integration.learning_cases import (
    CONVERSATION, LearningService, create, diagnosis, draft, edit, grade, review, selection, task,
)
from tests.integration.verification_cases import TrialService, config_with_urls, run_round, seed_library, trial_inputs
from tests.runtime.local_openai import JsonResponse, SseResponse, local_openai_server, sse_chunk


def test_revision_gets_only_user_grounded_feedback_and_the_previous_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-revision")
    service = LearningService(create("reports"), create("briefings"))
    initial_request = "TRIAL_QUESTION: Draft a quarterly report."
    feedback = "The description limits reports to executive meetings. The user gave no such limit."
    fresh_request = "Write an incident digest for the operations director."
    first_guide = task(initial_request) | {"preference_checks": ["PRIVATE_CRITERION: short takeaway."]}
    revisions = TrialService(
        CandidateDraft=[
            draft() | {"description": "Use at executive meetings only."},
            draft(),
            draft() | {"description": "Use for all reports."},
        ],
        ValidationTaskOutput=[first_guide, task("   TRIAL_question:  draft a quarterly REPORT. "), task(fresh_request)],
        SelectionReview=[selection([]), selection(["reports"]), selection(["briefings"])],
        TrialDiagnosis=[{
            "diagnosis": "TRIAL_DIAGNOSIS: The catalog entry excluded our materials.",
            "candidate_sound": False, "revision_feedback": feedback,
        }],
    )

    def handler(request):
        kind = request.body.get("response_format", {}).get("json_schema", {}).get("name", "text")
        if kind in {"DecisionOutput", "SingleEditAudit", "WithdrawalAudit"}:
            return service(request)
        return revisions(request)

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url)
        result = asyncio.run(learn(config, conversations=CONVERSATION))

    assert result.status == "completed" and result.published and result.adopted_count == 2
    assert result.usage.calls == len(requests) and result.usage.total_tokens == len(requests) * 30
    assert read_run(result.run_dir) == result
    assert not read_library(config, snapshot_id=result.initial_snapshot_id).skills
    published = read_library(config)
    assert published.snapshot.source_run_id == result.run_id
    first, second = result.items
    rejected, accepted = first.rounds
    assert len(second.rounds) == 1 and second.rounds[0].passed
    assert not rejected.passed and rejected.revision_feedback == feedback
    assert rejected.trials[0].selection_matched is False and rejected.trials[0].preference_passed
    assert accepted.passed and accepted.candidate.skill.version == first.final_version
    assert accepted.task.request == fresh_request
    assert published.snapshot.history["reports"][0].evidence_refs == ["m0"]
    assert published.snapshot.history["reports"][0].reason == create()["reason"]
    assert "TRIAL_" not in published.snapshot.model_dump_json()

    payloads = revisions.payloads
    original, sibling, revised = payloads["CandidateDraft"]
    assert original["decision"]["name"] == "reports" and sibling["decision"]["name"] == "briefings"
    assert revised == original | {
        "previous_draft": {
            "description": rejected.candidate.skill.description, "content": rejected.candidate.skill.content,
        },
        "diagnostic_feedback": feedback,
    }
    assert original["sessions"][0]["messages"][0]["content"] == CONVERSATION["messages"][0]["content"]
    for forbidden in ("TRIAL_", "PRIVATE_CRITERION", "ANSWER:", "The response delivers", "PROVIDER_REASONING"):
        assert forbidden not in json.dumps(revised)
    assert payloads["SkillReview"][0] == original | {
        "candidate": {"name": "reports", **revised["previous_draft"]},
    }
    assert "diff" not in payloads["SkillReview"][1]
    assert payloads["ValidationTaskOutput"] == [
        original, original | {"previous_request": initial_request},
        original | {"previous_request": initial_request}, sibling,
    ]
    second_task = read_call(result.run_dir / "calls" / f"{accepted.task_generation_call_id}.json")
    assert len(second_task.attempts) == 2 and "repeats" in second_task.attempts[0].error.message
    assert [row["name"] for row in payloads["SelectionReview"][0]["skill_catalog"]] == ["reports"]


@pytest.mark.parametrize("corrected", [True, False])
def test_review_restarts_before_trials_and_a_second_defect_keeps_the_original(tmp_path, monkeypatch, corrected):
    monkeypatch.setenv("VERIFY_KEY", "local-review")
    service = LearningService(edit("Weekly Reports"))
    issues = ["The existing takeaway disappeared without a request.", "The draft added an unsupported number."]
    failed_review = review() | {"issues": issues}
    deliveries = TrialService(
        CandidateDraft=[
            draft() | {"content": "## Summary\n- Always lead with exactly three figures."},
            draft(),
        ],
        SkillReview=[failed_review, review() if corrected else failed_review],
    )

    def handler(request):
        kind = request.body.get("response_format", {}).get("json_schema", {}).get("name", "text")
        return service(request) if kind in {"DecisionOutput", "SingleEditAudit", "WithdrawalAudit"} else deliveries(request)

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url)
        initial = seed_library(tmp_path, config)
        result = asyncio.run(learn(config, conversations=CONVERSATION, library_id="work"))

    item, = result.items
    first, second = item.rounds
    assert first.review.issues == issues and not first.passed and first.error is None
    assert not first.trials and first.task is None and first.task_generation_call_id is None
    assert first.diagnosis is None
    original, revision = deliveries.payloads["CandidateDraft"]
    assert revision["diagnostic_feedback"].splitlines() == issues
    assert original["prior_skill"] == revision["prior_skill"]
    for candidate_round, payload in zip(item.rounds, deliveries.payloads["SkillReview"], strict=True):
        assert payload == original | {
            "candidate": candidate_round.candidate.skill.model_dump(include={"name", "description", "content"}),
            "diff": candidate_round.candidate.change_summary,
        }
        assert "-PRIOR_RULE" in payload["diff"]
    assert result.published == corrected and second.passed == corrected
    assert item.status == ("adopted" if corrected else "kept")
    if corrected:
        assert deliveries.payloads["ValidationTaskOutput"] == [original]
    else:
        assert not deliveries.payloads["ValidationTaskOutput"]
        assert read_library(config, library_id="work") == initial
    assert read_run(result.run_dir) == result


@pytest.mark.parametrize("failure_case", [
    "review_failed", "task_generation_failed", "insufficient_tasks", "selection_failed",
    "execution_failed", "judge_failed", "invalid_score", "unscorable", "all_failed",
    "diagnosis_failed", "inconclusive_diagnosis",
])
def test_incomplete_verification_preserves_valid_samples(tmp_path, monkeypatch, failure_case):
    monkeypatch.setenv("VERIFY_KEY", "local-failures")
    unavailable = JsonResponse(body={"error": {"message": "Service unavailable."}}, status=400)
    unknown = grade()
    unknown["criterion_results"][1].update(score=None, reason="Action not observed.")
    replies = {
        "review_failed": {"SkillReview": [unavailable]},
        "task_generation_failed": {"ValidationTaskOutput": [unavailable]},
        "insufficient_tasks": {"ValidationTaskOutput": [{
            "request": None, "selection_expected": None, "task_checks": [], "preference_checks": [],
            "untested": ["Physical handoff."], "limitation": "Needs a physical device.",
        }]},
        "selection_failed": {"SelectionReview": [selection(["Unknown"])]},
        "execution_failed": {"text": [None]},
        "judge_failed": {"JudgeOutput": [unavailable]},
        "invalid_score": {"JudgeOutput": [{"criterion_results": grade()["criterion_results"][:1]}]},
        "unscorable": {"JudgeOutput": [unknown]},
        "all_failed": {"text": [unavailable] * 3},
        "diagnosis_failed": {"SelectionReview": [selection([])], "TrialDiagnosis": [unavailable]},
        "inconclusive_diagnosis": {
            "SelectionReview": [selection([])],
            "TrialDiagnosis": [diagnosis() | {"diagnosis": "Ambiguous conflict.", "candidate_sound": False}],
        },
    }
    service = TrialService(**replies[failure_case])
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, concurrency=1, repeats=3, max_repair_attempts=0)
        record, archive, _ = run_round(tmp_path, config)

    assert not record.passed and record.revision_feedback is None
    if failure_case in {"insufficient_tasks", "inconclusive_diagnosis", "unscorable"}:
        assert record.error is None
        if failure_case == "insufficient_tasks":
            assert not record.trials and record.reason == record.task.limitation == "Needs a physical device."
        elif failure_case == "inconclusive_diagnosis":
            assert record.reason == record.diagnosis.diagnosis == "Ambiguous conflict."
            assert all(t.status == "scored" for t in record.trials)
        else:
            assert record.trials[0].status == "unscorable" and record.trials[0].preference_passed is None
            assert record.trials[0].judge.model_dump() == unknown
            assert all(t.status == "scored" and t.preference_passed for t in record.trials[1:])
            assert "lacked evidence" in record.reason and record.diagnosis is None
        return
    assert record.error is not None
    source = read_call(archive.run_dir / "calls" / f"{record.error.call_id}.json")
    if failure_case == "review_failed":
        assert record.review is None and not record.trials and record.task is None
        assert source.call_id == record.review_call_id and source.status == "failed"
    elif failure_case == "task_generation_failed":
        assert record.review is not None and not record.trials
        assert source.call_id == record.task_generation_call_id
        assert record.task is None and "Service unavailable" in record.error.message
    elif failure_case == "diagnosis_failed":
        assert source.call_id == record.diagnosis_call_id
        assert all(t.status == "scored" for t in record.trials)
        assert record.diagnosis is None and source.status == "failed"
    else:
        assert len(record.trials) == 3
        assert not service.payloads["TrialDiagnosis"]
        failed = record.trials[0]
        assert failed.preference_passed is None
        if failure_case == "all_failed":
            assert all(t.status == "execution_failed" and t.judge is None for t in record.trials)
            assert not service.payloads["JudgeOutput"]
            return
        assert failed.status == failure_case
        assert all(t.status == "scored" and t.preference_passed for t in record.trials[1:])
        assert record.error == failed.error and failed.error.call_id == source.call_id and source.status == "failed"
        if failure_case == "selection_failed":
            assert failed.selected_target is None and failed.response is None
            assert len(service.payloads["text"]) == 2


def test_schema_error_does_not_hide_a_transport_failure_in_another_trial(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-mixed-errors")
    service = TrialService(JudgeOutput=[
        {"criterion_results": []},
        JsonResponse(body={"error": {"message": "Judge unavailable."}}, status=400),
    ])
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, concurrency=1, repeats=3, max_repair_attempts=0)
        record, _, _ = run_round(tmp_path, config)
    assert not record.passed and record.revision_feedback is None
    assert [trial.status for trial in record.trials] == ["invalid_score", "judge_failed", "scored"]
    assert record.error == record.trials[1].error
    assert "Judge unavailable" in record.error.message


@pytest.mark.parametrize("failure", ["archive", "cancel"])
def test_verify_round_drains_both_active_trials(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("VERIFY_KEY", "local-fatal")
    service = TrialService()
    disconnected = [threading.Event(), threading.Event()]
    release_first = threading.Event()
    indices = iter(range(2))

    def handler(req):
        model = req.body["model"]
        if model != "model-responder":
            return service(req)
        index = next(indices)
        finishes = failure == "archive" and index == 0
        return SseResponse(
            chunks=[
                sse_chunk(model=model, role="assistant", content="partial "),
                sse_chunk(model=model, content="rest"),
                sse_chunk(model=model, finish_reason="stop"),
            ],
            wait_event=release_first if finishes else None,
            client_disconnected=None if finishes else disconnected[index],
        )

    original_replace = os.replace
    archive_error = OSError(errno.ENOSPC, "call archive failed")

    def fail_final_response_archive(src, dst):
        if "-respond-" in Path(dst).name and json.loads(Path(src).read_text())["status"] == "succeeded":
            raise archive_error
        return original_replace(src, dst)

    if failure == "archive":
        monkeypatch.setattr(os, "replace", fail_final_response_archive)

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url, stream=True, concurrency=2, repeats=3)
        inputs, candidate, library = trial_inputs(tmp_path, config)
        archive = RunArchive.create(config.runs_dir, run_id="learn-interrupted")

        async def run():
            both_streaming = asyncio.Event()
            started = set()
            read_bytes = httpx.Response.aiter_bytes

            async def track_partial_bytes(response, *args, **kwargs):
                async for chunk in read_bytes(response, *args, **kwargs):
                    yield chunk
                    if b'"partial "' in chunk:
                        started.add(response)
                        if len(started) == 2:
                            both_streaming.set()

            monkeypatch.setattr(httpx.Response, "aiter_bytes", track_partial_bytes)
            async with ModelRuntime(config, archive=archive) as runtime:
                job = asyncio.create_task(verify_round(inputs, candidate, library, runtime, config.verification))
                try:
                    await asyncio.wait_for(both_streaming.wait(), 5)
                    if failure == "archive":
                        release_first.set()
                        with pytest.raises(CallArchiveError) as exc_info:
                            await asyncio.wait_for(job, 5)
                        assert exc_info.value.__cause__ is archive_error
                        assert exc_info.value.call_record.result == "partial rest"
                    else:
                        job.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(job, 5)
                    interrupted = range(2) if failure == "cancel" else [1]
                    for index in interrupted:
                        assert await asyncio.to_thread(disconnected[index].wait, 5)
                    calls = [read_call(path) for path in (archive.run_dir / "calls").glob("*.json")]
                    cancelled = [c for c in calls if c.action == "respond" and c.status == "cancelled"]
                    assert len(cancelled) == len(interrupted)
                    assert all(call.attempts[-1].response_text == "partial " for call in cancelled)
                finally:
                    release_first.set()
                    if not job.done():
                        job.cancel()
                        await asyncio.gather(job, return_exceptions=True)

        asyncio.run(run())

    assert [req.body["model"] for req in requests].count("model-responder") == 2
    assert not service.payloads["JudgeOutput"]
