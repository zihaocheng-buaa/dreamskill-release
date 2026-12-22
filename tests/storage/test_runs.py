"""Seam and offline live tests for run archiving, secret redaction, interrupted/corrupt archives, and read_run."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dreamskill.contracts.types import ArchivedDecisionRecord as DecisionRecord
from dreamskill import (
    CallAttempt,
    CallRecord,
    Candidate,
    DataError,
    DiagnosticFeedback,
    DiagnosticIssue,
    EffectiveRunConfig,
    InputMessage,
    LearnItem,
    LearnRun,
    MessageRef,
    RecognizedRequirement,
    Requirement,
    ResidualAuditRecord,
    RoleConfig,
    RunFailure,
    SkillSelection,
    SkillVersion,
    TokenUsage,
    UseRun,
    VerificationConfig,
    VerificationRoundRecord,
    VerificationVerdict,
    read_run,
)
from dreamskill.storage.runs import RunArchive, read_call, timestamp


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k}


def _effective_config() -> EffectiveRunConfig:
    return EffectiveRunConfig(
        roles={
            "learner": RoleConfig(
                role="learner",
                base_url="https://api.example.test/v1",
                api_key_env="OPENAI_API_KEY",
                model="model-a",
                stream=True,
                output_mode="native",
            ),
            "skill_selector": RoleConfig(
                role="skill_selector",
                base_url="https://api.example.test/v1",
                api_key_env="OPENAI_API_KEY",
                model="model-a",
                output_mode="native",
            ),
            "responder": RoleConfig(
                role="responder",
                base_url="https://resp.example.test/v1",
                api_key_env="RESP_API_KEY",
                model="model-b",
                temperature=0.2,
                output_mode=None,
            ),
            "response_judge": RoleConfig(
                role="response_judge",
                base_url="https://api.example.test/v1",
                api_key_env="OPENAI_API_KEY",
                model="model-a",
                reasoning_effort="medium",
                output_mode="native",
            ),
        },
        verification=VerificationConfig(concurrency=2, repeats=1, max_candidate_rounds=2),
    )


def _sample_learn_run(
    run_dir: Path,
    *,
    run_id: str = "learn-001",
    status: str = "completed",
    initial_snapshot_id: str | None = "snapshot-init",
    final_snapshot_id: str | None = "snapshot-new",
    published: bool | None = True,
    recognized_requirements: list[RecognizedRequirement] | None = None,
    usage: TokenUsage | None = None,
    error: RunFailure | None = None,
    items: list[LearnItem] | None = None,
    finished_at: str | None = "2026-11-25T10:01:00+00:00",
) -> LearnRun:
    ref = MessageRef(session_id="session-abc", message_id="m0")
    req = Requirement(text="Keep weekly updates concise.", scope="Weekly reports", kind="rule", evidence_refs=[ref])
    if recognized_requirements is None and status in {"completed", "completed_with_errors"}:
        recognized_requirements = [
            RecognizedRequirement(
                text="Keep weekly updates concise.",
                scope="Weekly reports",
                kind="rule",
                evidence_refs=[ref],
            )
        ]
    decision = DecisionRecord(
        decision_id="d0",
        operation="create",
        target_skill_id=None,
        target_skill_version=None,
        skill_topic="Weekly reports",
        requirements=[req],
        context_refs=[ref],
        deferred_requirements=[],
        reason="User stated a reusable preference.",
    )
    if items is None and status == "completed" and published is True:
        items = [
            LearnItem(
                decision_id="d0",
                operation="create",
                target_skill_id="weekly-report",
                initial_version=None,
                final_version="v1",
                status="adopted",
                reason="Passed V1 closed-book verification.",
                rounds=[
                    VerificationRoundRecord(
                        round_number=1,
                        draft_call_id="call-draft-1",
                        candidate=Candidate(
                            decision_id="d0",
                            round_number=1,
                            call_id="call-draft-1",
                            skill=SkillVersion(
                                skill_id="weekly-report",
                                version="v1",
                                name="Weekly Report",
                                description="Use for weekly reports.",
                                content="Keep weekly reports concise.",
                            ),
                            parent_version=None,
                            change_summary="Create weekly report skill.",
                        ),
                        verdict=VerificationVerdict(
                            passed=True,
                            positive_task_id="pos-1",
                            restraint_task_id="res-1",
                            positive_selected_target=True,
                            restraint_selected_target=False,
                            positive_passed=True,
                            restraint_passed=True,
                            reason="All criteria passed.",
                        ),
                    )
                ],
            )
        ]
    return LearnRun(
        run_id=run_id,
        run_dir=run_dir,
        library_id="work",
        batch_id="batch-1",
        stage="publication" if status in {"completed", "completed_with_errors"} else "decision",
        status=status,
        initial_snapshot_id=initial_snapshot_id,
        final_snapshot_id=final_snapshot_id,
        published=published,
        decision_call_id="call-decide" if recognized_requirements is not None else None,
        decisions=[decision] if recognized_requirements is not None else [],
        recognized_requirements=recognized_requirements,
        residual_audit=ResidualAuditRecord(status="skipped_no_withdrawal") if status == "completed" else None,
        items=items or [],
        usage=usage or TokenUsage(calls=2, missing_usage_calls=0, input_tokens=100, output_tokens=50, total_tokens=150),
        error=error,
        effective_config=_effective_config(),
        started_at="2026-11-25T10:00:00+00:00",
        finished_at=finished_at,
    )


def test_archive_redacts_secrets_and_reads_interrupted_and_edge_states(tmp_path):
    runs_dir = tmp_path / "runs"
    secret = "sk-super-secret-value-999"

    arch_int = RunArchive.create(runs_dir, run_id="learn-interrupted", secrets=(secret, "   "))
    arch_int.write_input({"raw_secret_echo": f"Bearer {secret}", "messages": [{"content": "keep spaces"}]})
    interrupted = _sample_learn_run(
        arch_int.run_dir,
        run_id="learn-interrupted",
        status="running",
        initial_snapshot_id="snap-1",
        final_snapshot_id=None,
        published=None,
        recognized_requirements=None,
        usage=TokenUsage(calls=1, missing_usage_calls=1),
        finished_at=None,
    )
    arch_int.write_run(interrupted)
    call_rec = CallRecord(
        call_id="call-1",
        run_id="learn-interrupted",
        kind="learn",
        stage="decision",
        action="decide",
        role="learner",
        effective_config=_effective_config().roles["learner"],
        status="failed",
        started_at=timestamp(),
        finished_at=timestamp(),
        attempts=[
            CallAttempt(
                attempt_number=1,
                http_attempts=1,
                request_messages=[
                    {"role": "system", "content": f"headers: Authorization={secret}"},
                    {"role": "user", "content": "hi", "headers": {"Authorization": "Bearer other-token"}},
                ],
                status="failed",
                usage=TokenUsage(calls=1, missing_usage_calls=1),
                error=RunFailure(kind="timeout", message=f"failed with {secret}", stage="decision", call_id="call-1"),
            )
        ],
        usage=TokenUsage(calls=1, missing_usage_calls=1),
        error=RunFailure(kind="timeout", message=f"failed with {secret}", stage="decision", call_id="call-1"),
    )
    call_path = arch_int.write_call(call_rec)
    input_text = (arch_int.run_dir / "input.json").read_text(encoding="utf-8")
    assert secret not in input_text and "keep spaces" in input_text
    call_text = call_path.read_text(encoding="utf-8")
    assert secret not in call_text and "other-token" not in call_text
    assert read_call(call_path).call_id == "call-1"

    loaded_int = read_run(arch_int.run_dir)
    assert isinstance(loaded_int, LearnRun)
    assert loaded_int.status == "running"
    assert loaded_int.published is None and loaded_int.final_snapshot_id is None
    assert loaded_int.recognized_requirements is None
    assert loaded_int.usage.status == "missing"

    arch_empty = RunArchive.create(runs_dir, run_id="learn-empty-rec")
    empty_rec = _sample_learn_run(
        arch_empty.run_dir,
        run_id="learn-empty-rec",
        status="completed",
        initial_snapshot_id="snap-1",
        final_snapshot_id="snap-1",
        published=False,
        recognized_requirements=[],
        items=[
            LearnItem(
                decision_id="d0",
                operation="skip",
                target_skill_id=None,
                initial_version=None,
                final_version=None,
                status="skipped",
                reason="Nothing reusable.",
            )
        ],
        usage=TokenUsage(),
    )
    arch_empty.write_run(empty_rec)
    loaded_empty = read_run(arch_empty.run_dir)
    assert isinstance(loaded_empty, LearnRun)
    assert loaded_empty.recognized_requirements == []
    assert loaded_empty.published is False and loaded_empty.final_snapshot_id == "snap-1"
    assert loaded_empty.usage.status == "none"
    assert loaded_empty.skipped_count == 1 and loaded_empty.adopted_count == 0

    arch_early = RunArchive.create(runs_dir, run_id="learn-early-fail")
    early_fail = _sample_learn_run(
        arch_early.run_dir,
        run_id="learn-early-fail",
        status="failed",
        initial_snapshot_id=None,
        final_snapshot_id=None,
        published=False,
        recognized_requirements=None,
        usage=TokenUsage(),
        error=RunFailure(kind="storage_error", message="missing library", stage=None),
    )
    arch_early.write_run(early_fail)
    loaded_early = read_run(arch_early.run_dir)
    assert loaded_early.published is False
    assert loaded_early.initial_snapshot_id is None and loaded_early.final_snapshot_id is None


@pytest.mark.parametrize(
    "case_name,raw_text,expected_match",
    [
        ("missing_file", None, "run.json"),
        ("invalid_json", "{not valid json", "run.json"),
        ("duplicate_key", '{"schema_version": 1, "schema_version": 1}', "duplicate JSON key"),
        ("non_object", "[1, 2, 3]", "JSON object"),
        ("unknown_version", '{"schema_version": 2, "kind": "learn"}', "schema_version"),
        ("missing_version", '{"kind": "learn"}', "schema_version"),
        ("unknown_kind", '{"schema_version": 1, "kind": "interactive_run"}', "kind"),
    ],
)
def test_read_run_rejects_missing_corrupt_or_unknown_version_archives(tmp_path, case_name, raw_text, expected_match):
    run_dir = tmp_path / case_name
    run_dir.mkdir()
    if raw_text is not None:
        (run_dir / "run.json").write_text(raw_text, encoding="utf-8")
    with pytest.raises(DataError, match=expected_match) as exc_info:
        read_run(run_dir)
    assert str(run_dir / "run.json") in str(exc_info.value)


def test_read_run_rejects_inconsistent_state_in_run_json(tmp_path):
    arch = RunArchive.create(tmp_path / "runs", run_id="learn-bad-state")
    good = _sample_learn_run(arch.run_dir, run_id="learn-bad-state")
    arch.write_run(good)
    base = json.loads((arch.run_dir / "run.json").read_text(encoding="utf-8"))

    for mutated in [
        {**base, "status": "cancelled", "published": None, "final_snapshot_id": "snapshot-new"},
        {**base, "status": "completed", "published": None, "final_snapshot_id": None},
    ]:
        (arch.run_dir / "run.json").write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(DataError):
            read_run(arch.run_dir)


def test_archive_reads_completed_with_errors_kept_diagnostics_and_use_run_states(tmp_path):
    runs_dir = tmp_path / "runs"
    arch_partial = RunArchive.create(runs_dir, run_id="learn-partial")
    partial_run = _sample_learn_run(
        arch_partial.run_dir,
        run_id="learn-partial",
        status="completed_with_errors",
        initial_snapshot_id="snap-1",
        final_snapshot_id="snap-1",
        published=False,
        items=[
            LearnItem(
                decision_id="d0",
                operation="create",
                target_skill_id="weekly-report",
                initial_version=None,
                final_version=None,
                status="kept",
                reason="V1 missed target selection.",
                rounds=[
                    VerificationRoundRecord(
                        round_number=1,
                        verdict=VerificationVerdict(
                            passed=False,
                            positive_task_id="q-pos",
                            restraint_task_id="q-res",
                            positive_selected_target=False,
                            restraint_selected_target=False,
                            positive_passed=False,
                            restraint_passed=True,
                            diagnostic_feedback=DiagnosticFeedback(
                                issues=[DiagnosticIssue(stage="selection_missed", reason="Trigger too narrow.")]
                            ),
                            reason="Target skill was not selected on q+.",
                        ),
                        diagnostic_feedback=DiagnosticFeedback(
                            issues=[DiagnosticIssue(stage="selection_missed", reason="Trigger too narrow.")]
                        ),
                    )
                ],
            ),
            LearnItem(
                decision_id="d1",
                operation="refine",
                target_skill_id="email",
                initial_version="v1",
                final_version="v1",
                status="failed",
                reason="Model timeout during drafting.",
                error=RunFailure(kind="timeout", message="deadline exceeded", stage="drafting", call_id="c-draft-2"),
            ),
        ],
    )
    arch_partial.write_run(partial_run)
    loaded = read_run(arch_partial.run_dir)
    assert isinstance(loaded, LearnRun)
    assert loaded.status == "completed_with_errors"
    assert loaded.kept_count == 1 and loaded.failed_count == 1 and loaded.adopted_count == 0
    assert loaded.items[0].rounds[0].diagnostic_feedback.issues[0].stage == "selection_missed"

    arch_use = RunArchive.create(runs_dir, run_id="use-lifecycle")
    running_use = UseRun(
        run_id="use-lifecycle",
        run_dir=arch_use.run_dir,
        library_id="work",
        snapshot_id="snap-1",
        status="running",
        input_messages=[InputMessage(role="user", content="Summarize weekly metrics.")],
        effective_config=_effective_config(),
        started_at="2026-11-25T10:00:00+00:00",
        finished_at=None,
    )
    arch_use.write_run(running_use)
    assert read_run(arch_use.run_dir).status == "running"

    sel_err = RunFailure(kind="model_error", message="bad gateway", stage="use", call_id="c-sel")
    failed_sel = UseRun(
        run_id="use-lifecycle",
        run_dir=arch_use.run_dir,
        library_id="work",
        snapshot_id="snap-1",
        status="selection_failed",
        input_messages=[InputMessage(role="user", content="Summarize weekly metrics.")],
        selection=SkillSelection(status="failed", skills=[], reason="Selection call failed.", call_id="c-sel", error=sel_err),
        response=None,
        error=sel_err,
        usage=TokenUsage(calls=1, missing_usage_calls=1),
        effective_config=_effective_config(),
        started_at="2026-11-25T10:00:00+00:00",
        finished_at="2026-11-25T10:00:03+00:00",
    )
    arch_use.write_run(failed_sel)
    loaded_use = read_run(arch_use.run_dir)
    assert isinstance(loaded_use, UseRun) and loaded_use.status == "selection_failed"

    with pytest.raises(DataError):
        RunArchive.create(runs_dir, run_id="use-lifecycle")


def test_read_moved_run_offline(tmp_path):
    """Live verification: move run directory, move calls away, and read main record from credential-free process."""
    runs_dir = tmp_path / "original-ws" / "runs"
    arch = RunArchive.create(runs_dir, run_id="learn-moved-42", secrets=("sk-live-secret",))
    arch.write_input({"batch_id": "batch-1", "conversations": [{"messages": [{"role": "user", "content": "hi"}]}]})
    usage = TokenUsage(calls=2, missing_usage_calls=1, input_tokens=120, output_tokens=45, total_tokens=165)
    run_record = _sample_learn_run(
        arch.run_dir,
        run_id="learn-moved-42",
        status="completed",
        initial_snapshot_id="snapshot-old",
        final_snapshot_id="snapshot-new",
        published=True,
        usage=usage,
    )
    arch.write_run(run_record)
    arch.write_call(
        CallRecord(
            call_id="call-decide",
            run_id="learn-moved-42",
            kind="learn",
            stage="decision",
            action="decide",
            role="learner",
            effective_config=_effective_config().roles["learner"],
            status="succeeded",
            started_at="2026-11-25T10:00:00+00:00",
            finished_at="2026-11-25T10:00:10+00:00",
            attempts=[CallAttempt(attempt_number=1, http_attempts=1, status="succeeded", usage=usage)],
            usage=usage,
        )
    )

    moved_dir = tmp_path / "relocated" / "archived-run"
    moved_dir.parent.mkdir(parents=True)
    shutil.move(str(arch.run_dir), str(moved_dir))
    relocated_calls = tmp_path / "elsewhere-calls"
    shutil.move(str(moved_dir / "calls"), str(relocated_calls))
    assert not (moved_dir / "calls").exists()

    arch_use = RunArchive.create(runs_dir, run_id="use-moved-7")
    use_usage = TokenUsage(calls=2, missing_usage_calls=0, input_tokens=40, output_tokens=20, total_tokens=60)
    arch_use.write_run(
        UseRun(
            run_id="use-moved-7",
            run_dir=arch_use.run_dir,
            library_id="work",
            snapshot_id="snapshot-new",
            status="completed",
            input_messages=[InputMessage(role="user", content="Write weekly summary.")],
            selection=SkillSelection(status="no_applicable", skills=[], reason="No skill applicable."),
            response="Short summary.",
            usage=use_usage,
            effective_config=_effective_config(),
            started_at="2026-11-25T10:02:00+00:00",
            finished_at="2026-11-25T10:02:02+00:00",
        )
    )
    moved_use_dir = tmp_path / "relocated" / "archived-use"
    shutil.move(str(arch_use.run_dir), str(moved_use_dir))

    reader = tmp_path / "offline_reader.py"
    reader.write_text(
        "import json, sys\n"
        "from dreamskill import read_run\n"
        "learn_run = read_run(sys.argv[1])\n"
        "use_run = read_run(sys.argv[2])\n"
        "print(json.dumps({\n"
        "    'learn': {\n"
        "        'kind': learn_run.kind,\n"
        "        'schema_version': learn_run.schema_version,\n"
        "        'run_id': learn_run.run_id,\n"
        "        'run_dir': str(learn_run.run_dir),\n"
        "        'status': learn_run.status,\n"
        "        'published': learn_run.published,\n"
        "        'initial_snapshot_id': learn_run.initial_snapshot_id,\n"
        "        'final_snapshot_id': learn_run.final_snapshot_id,\n"
        "        'recognized_count': len(learn_run.recognized_requirements),\n"
        "        'adopted_count': learn_run.adopted_count,\n"
        "        'usage': learn_run.usage.model_dump(),\n"
        "        'usage_status': learn_run.usage.status,\n"
        "        'responder_temp': learn_run.effective_config.roles['responder'].temperature,\n"
        "    },\n"
        "    'use': {\n"
        "        'kind': use_run.kind,\n"
        "        'run_dir': str(use_run.run_dir),\n"
        "        'status': use_run.status,\n"
        "        'response': use_run.response,\n"
        "        'usage_status': use_run.usage.status,\n"
        "    },\n"
        "}))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(reader), str(moved_dir), str(moved_use_dir)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        env=_clean_env(),
    )
    payload = json.loads(proc.stdout)
    learn_data = payload["learn"]
    assert learn_data["kind"] == "learn" and learn_data["schema_version"] == 1
    assert learn_data["run_id"] == "learn-moved-42"
    assert learn_data["run_dir"] == str(moved_dir.resolve())
    assert learn_data["status"] == "completed" and learn_data["published"] is True
    assert learn_data["initial_snapshot_id"] == "snapshot-old"
    assert learn_data["final_snapshot_id"] == "snapshot-new"
    assert learn_data["recognized_count"] == 1 and learn_data["adopted_count"] == 1
    assert learn_data["usage"] == {
        "calls": 2,
        "missing_usage_calls": 1,
        "input_tokens": 120,
        "output_tokens": 45,
        "total_tokens": 165,
    }
    assert learn_data["usage_status"] == "partial"
    assert learn_data["responder_temp"] == 0.2

    use_data = payload["use"]
    assert use_data == {
        "kind": "use",
        "run_dir": str(moved_use_dir.resolve()),
        "status": "completed",
        "response": "Short summary.",
        "usage_status": "complete",
    }
