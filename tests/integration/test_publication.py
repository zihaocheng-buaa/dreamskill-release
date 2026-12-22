"""Public learn failure and cancellation contracts at the actual publication/archive boundaries."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from dreamskill import (
    AppConfig,
    DataError,
    LearningCancelledError,
    LearningRunError,
    VerificationConfig,
    init,
    learn,
    read_library,
    read_run,
)
from dreamskill.runtime import CallArchiveError, ModelCallError
from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import CONVERSATION, LearningService, create, selection, skip, task
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server


@pytest.mark.parametrize("persistent", [False, True])
def test_failure_after_pointer_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool):
    monkeypatch.setenv("VERIFY_KEY", "sk-local-publication")
    service = LearningService(create("reports"), create("briefings"))
    real_replace = os.replace
    switches = []

    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url)
        initial = init(config)
        pointer = config.libraries_dir / "personal" / "current.json"

        def fail_final_archive(src, dst):
            if Path(dst) == pointer:
                run_dir, = config.runs_dir.iterdir()
                pending = read_run(run_dir)
                assert pending.status == "running" and pending.published is None
                assert pending.final_snapshot_id is None and pending.adopted_count == 2
                switches.append(pending.run_id)
            if switches and Path(dst).name == "run.json":
                attempted_status = json.loads(Path(src).read_text())["status"]
                if attempted_status == "completed" or persistent:
                    raise OSError("final run archive write failed")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_final_archive)
        with pytest.raises(LearningRunError) as caught:
            asyncio.run(learn(config, conversations=CONVERSATION))
        failure = caught.value
        assert len(switches) == 1 and switches[0] == failure.run_id
        assert isinstance(failure.__cause__, OSError)
        assert "final run archive write failed" in failure.archive_error
        assert failure.stage == "publication" and failure.adopted_count == 2
        assert failure.usage.calls == len(requests)
        assert failure.usage.total_tokens == 30 * len(requests)
        assert [d.evidence_refs for d in failure.decisions] == [["m0"], ["m0"]]
        assert [d.operation for d in failure.decisions] == ["create", "create"]
        current = read_library(config)
        assert failure.published is True and failure.final_snapshot_id == current.snapshot.snapshot_id
        assert failure.initial_snapshot_id == initial.snapshot.snapshot_id
        assert current.snapshot.source_run_id == failure.run_id
        assert set(current.snapshot.history) == set(current.snapshot.skills) == {"reports", "briefings"}
        for entries in current.snapshot.history.values():
            entry, = entries
            assert entry.run_id == failure.run_id and entry.evidence_refs == ["m0"]
        saved = read_run(failure.run_dir)
        if persistent:
            assert saved.status == "running" and saved.published is None
            assert "could not save run.json" in failure.archive_error
        else:
            assert saved.status == "failed" and saved.published is True
        assert saved.usage == failure.usage and saved.items == failure.items
        assert len(list((failure.run_dir / "calls").glob("*.json"))) == failure.usage.calls

        monkeypatch.setattr(os, "replace", real_replace)
        service.changes = (skip(),)
        next_run = asyncio.run(learn(config, conversations=CONVERSATION))
        assert next_run.published is False and next_run.final_snapshot_id == failure.final_snapshot_id


@pytest.mark.parametrize("boundary", ["before_switch", "after_switch", "unreadable_after_switch", "after_final_archive"])
def test_cancellation_reconciles_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str):
    monkeypatch.setenv("VERIFY_KEY", "sk-local-cancel")
    service = LearningService(create("reports"))
    real_replace = os.replace

    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url)
        initial = init(config)
        pointer = config.libraries_dir / "personal" / "current.json"
        new_pointer = None
        task = None

        def cancel_at_boundary(src, dst):
            nonlocal new_pointer
            result = real_replace(src, dst)
            path = Path(dst)
            if boundary == "before_switch" and path.name == "current.json" and path.parent.name.startswith(".publication-"):
                task.cancel("before current switch")
            elif path == pointer:
                new_pointer = pointer.read_bytes()
                if boundary == "unreadable_after_switch":
                    pointer.write_text("broken current")
                if boundary in {"after_switch", "unreadable_after_switch"}:
                    task.cancel("after current switch")
            elif boundary == "after_final_archive" and path.name == "run.json":
                if json.loads(path.read_text())["status"] == "completed":
                    task.cancel("after writing completed run")
            return result

        async def cancel_during_learning():
            nonlocal task
            task = asyncio.current_task()
            return await learn(config, conversations=CONVERSATION)

        monkeypatch.setattr(os, "replace", cancel_at_boundary)
        with pytest.raises(LearningCancelledError) as caught:
            asyncio.run(cancel_during_learning())
        cancelled = caught.value
        assert isinstance(cancelled.__cause__, asyncio.CancelledError)
        assert cancelled.stage == "publication" and cancelled.adopted_count == 1
        assert cancelled.usage.calls == len(requests)
        assert cancelled.decisions[0].evidence_refs == ["m0"]
        saved = read_run(cancelled.run_dir)
        assert saved.status == "cancelled" and saved.usage == cancelled.usage
        assert saved.published is cancelled.published and saved.final_snapshot_id == cancelled.final_snapshot_id

        if boundary == "before_switch":
            assert cancelled.published is False
            assert cancelled.final_snapshot_id == initial.snapshot.snapshot_id
        elif boundary in {"after_switch", "after_final_archive"}:
            assert cancelled.published is True
            assert cancelled.final_snapshot_id == read_library(config).snapshot.snapshot_id
        else:
            assert cancelled.published is None and cancelled.final_snapshot_id is None
            assert "Could not verify publication" in str(cancelled.__cause__.__notes__)
            pointer.write_bytes(new_pointer)

        current = read_library(config)
        assert current.snapshot.source_run_id == (cancelled.run_id if new_pointer else None)
        if new_pointer:
            entry, = current.snapshot.history["reports"]
            assert entry.run_id == cancelled.run_id
        else:
            assert current == initial
        monkeypatch.setattr(os, "replace", real_replace)
        service.changes = (skip(),)
        next_run = asyncio.run(learn(config, conversations=CONVERSATION))
        assert next_run.initial_snapshot_id == current.snapshot.snapshot_id


@pytest.mark.parametrize("failure_point", ["decision_http", "decision_archive", "input_archive", "run_dir"])
def test_learn_preserves_partial_failure_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str):
    monkeypatch.setenv("VERIFY_KEY", "sk-local-failure")
    service = LearningService(create("reports"))
    service.decision_fails = failure_point == "decision_http"
    real_replace = os.replace
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url)
        initial = init(config)

        def fail_archive(src, dst):
            if failure_point == "input_archive" and Path(dst).name == "input.json":
                raise OSError("input write failed")
            if failure_point == "decision_archive" and Path(dst).name == "decide.json":
                if json.loads(Path(src).read_text())["status"] == "succeeded":
                    raise OSError("decision call write failed")
            return real_replace(src, dst)

        if failure_point == "run_dir":
            config.runs_dir.write_text("blocks run allocation")
        monkeypatch.setattr(os, "replace", fail_archive)
        with pytest.raises(LearningRunError) as caught:
            asyncio.run(learn(config, conversations=CONVERSATION))

    failure = caught.value
    assert failure.published is False and failure.adopted_count == 0
    assert read_library(config) == initial
    if failure_point == "run_dir":
        assert failure.run_dir is None and failure.details.initial_snapshot_id is None
        assert failure.usage.calls == len(requests) == 0
        assert failure.archive_error is not None
        return

    saved = read_run(failure.run_dir)
    assert saved.status == "failed" and saved.usage == failure.usage
    if failure_point == "input_archive":
        assert failure.stage is None and failure.initial_snapshot_id is None
        assert failure.usage.calls == len(requests) == 0
        return

    assert failure.stage == "decision" and failure.initial_snapshot_id == initial.snapshot.snapshot_id
    assert failure.final_snapshot_id == failure.initial_snapshot_id
    assert failure.usage.calls == len(requests) == 1
    assert failure.details.error.call_id == "decide"
    if failure_point == "decision_http":
        assert isinstance(failure.__cause__, ModelCallError)
        assert failure.recognized_requirements is None and failure.decisions == []
        assert read_call(failure.run_dir / "calls" / "decide.json").status == "failed"
    else:
        assert isinstance(failure.__cause__, CallArchiveError)
        assert failure.__cause__.call_record.status == "succeeded"
        assert failure.__cause__.call_record.usage == failure.usage
        assert failure.decisions[0].evidence_refs == ["m0"]
        assert saved.decisions == failure.decisions and len(failure.decisions) == 1


@pytest.mark.parametrize("outcome", ["candidate_defect", "incomplete"])
def test_no_publication_or_revision_after_terminal_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str):
    monkeypatch.setenv("VERIFY_KEY", "sk-local-no-update")
    service = LearningService(create("reports"))
    if outcome == "incomplete":
        service.failed_tasks.add("reports")

    def handler(request):
        kind = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if kind == "SelectionReview":
            return JsonResponse(chat_completion(selection([]), model=request.body["model"]))
        if kind == "TrialDiagnosis":
            output = {
                "diagnosis": "The description limits the scope to executive reports.",
                "candidate_sound": False,
                "revision_feedback": "Include quarterly reports in the description.",
            }
            return JsonResponse(chat_completion(output, model=request.body["model"]))
        return service(request)

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url)
        if outcome == "candidate_defect":
            config = config.model_copy(update={"verification": VerificationConfig(max_candidate_rounds=1)})
        initial = init(config)
        pointer = config.libraries_dir / "personal" / "current.json"
        old_pointer_inode = pointer.stat().st_ino
        result = asyncio.run(learn(config, conversations=CONVERSATION))
    assert result.published is False and result.final_snapshot_id == initial.snapshot.snapshot_id
    assert pointer.stat().st_ino == old_pointer_inode and read_library(config) == initial
    item, = result.items
    round_record, = item.rounds
    assert round_record.round_number == 1
    if outcome == "incomplete":
        assert result.status == "completed_with_errors" and item.status == "failed"
        assert round_record.task is None and round_record.error.call_id == round_record.task_generation_call_id
        assert round_record.trials == [] and round_record.diagnosis is None
    else:
        assert result.status == "completed" and item.status == "kept" and not round_record.passed
        assert len(round_record.trials) == 3
        assert all(t.selection_matched is False and t.preference_passed for t in round_record.trials)
        assert round_record.diagnosis.candidate_sound is False
        assert round_record.revision_feedback == round_record.diagnosis.revision_feedback


def test_invalid_input_and_config_fail_before_allocating_a_run(tmp_path: Path):
    config = AppConfig(workspace=tmp_path)
    with pytest.raises(DataError, match="at least one conversation") as invalid:
        asyncio.run(learn(config, conversations=[]))
    assert type(invalid.value) is DataError
    with pytest.raises(DataError, match="learner") as invalid:
        asyncio.run(learn(config, conversations=CONVERSATION))
    assert type(invalid.value) is DataError
    assert not config.runs_dir.exists() and not config.libraries_dir.exists()


@pytest.mark.parametrize("failure_point", ["second_validation_call", "publication_checkpoint"])
def test_failure_before_publication_keeps_settled_items_and_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str,
):
    monkeypatch.setenv("VERIFY_KEY", "sk-local-before-publication")
    service = LearningService(create("reports"), create("briefings"))
    real_replace = os.replace

    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url)
        initial = init(config)
        pointer = config.libraries_dir / "personal" / "current.json"

        def fail_archive(src, dst):
            path = Path(dst)
            assert path != pointer
            if failure_point == "second_validation_call" and path.parent.name == "calls":
                call = json.loads(Path(src).read_text())
                if (call["action"] == "generate_validation_tasks" and call["decision_id"] == "d1"
                        and call["status"] == "succeeded"):
                    raise OSError("validation call archive unavailable")
            if failure_point == "publication_checkpoint" and path.name == "run.json":
                writing = json.loads(Path(src).read_text())
                if writing["status"] == "running" and writing["stage"] == "publication":
                    raise OSError("publication checkpoint unavailable")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_archive)
        with pytest.raises(LearningRunError) as caught:
            asyncio.run(learn(config, conversations=CONVERSATION))

    failure = caught.value
    assert failure.published is False and failure.final_snapshot_id == initial.snapshot.snapshot_id
    assert read_library(config) == initial
    assert len(failure.decisions) == 2
    assert failure.usage.calls == len(requests)
    assert read_run(failure.run_dir).items == failure.items
    if failure_point == "second_validation_call":
        assert failure.stage == "verification" and failure.adopted_count == 1
        assert failure.items[0].target_skill_id == "reports"
        completed_call = failure.__cause__.call_record
        assert completed_call.status == "succeeded" and completed_call.decision_id == failure.decisions[1].decision_id
        assert completed_call.usage.calls == 1 and completed_call.result == task()
    else:
        assert failure.stage == "publication" and failure.adopted_count == 2
        assert isinstance(failure.__cause__, OSError)
