"""Regression tests for strict typed archive reads, canonical fields, effective roles, and atomic replacement."""

import json
import os
from pathlib import Path

import pytest

from dreamskill.contracts.types import ArchivedDecisionRecord as DecisionRecord
from dreamskill import (
    CallAttempt,
    CallRecord,
    DataError,
    EffectiveRunConfig,
    InputMessage,
    LearnItem,
    LearnRun,
    MessageRef,
    RankedSkill,
    RecognizedRequirement,
    Requirement,
    ResidualAuditRecord,
    RoleConfig,
    RunFailure,
    SkillSelection,
    TokenUsage,
    UseRun,
    VerificationConfig,
    read_run,
)
from dreamskill.storage.runs import RunArchive, read_call, timestamp


def _effective_config(*, learner_base_url: str = "https://api.example.test/v1") -> EffectiveRunConfig:
    return EffectiveRunConfig(
        roles={
            "learner": RoleConfig(
                role="learner",
                base_url=learner_base_url,
                api_key_env="TEST_API_KEY",
                model="model-test",
                stream=True,
                output_mode="native",
            ),
            "skill_selector": RoleConfig(
                role="skill_selector",
                base_url="https://api.example.test/v1",
                api_key_env="TEST_API_KEY",
                model="model-test",
                output_mode="native",
            ),
            "responder": RoleConfig(
                role="responder",
                base_url="https://resp.example.test/v1",
                api_key_env="RESP_TEST_KEY",
                model="resp-test",
                temperature=0.2,
                output_mode=None,
            ),
            "response_judge": RoleConfig(
                role="response_judge",
                base_url="https://judge.example.test/v1",
                api_key_env="TEST_API_KEY",
                model="judge-test",
                reasoning_effort="medium",
                output_mode="native",
            ),
        },
        verification=VerificationConfig(concurrency=2, repeats=1, max_candidate_rounds=2),
    )


def _sample_learn(run_dir: Path, *, run_id: str = "learn-strict") -> LearnRun:
    ref = MessageRef(session_id="session-test", message_id="m-test")
    req = Requirement(text="Keep test notes brief.", scope="test reports", kind="rule", evidence_refs=[ref])
    rec = RecognizedRequirement(
        text="Keep test notes brief.",
        scope="test reports",
        kind="background_context",
        evidence_refs=[ref],
    )
    decision = DecisionRecord(
        decision_id="d-test",
        operation="refine",
        target_skill_id="skill-test",
        target_skill_version="v1-test",
        skill_topic="test reports",
        requirements=[req],
        context_refs=[ref],
        deferred_requirements=[],
        reason="Updated from test feedback.",
    )
    ranked = [
        RankedSkill(skill_id="skill-test", version="v1-test", rank=1, score=2.5),
        RankedSkill(skill_id="other-test", version="v1", rank=2, score=0.0),
    ]
    return LearnRun(
        run_id=run_id,
        run_dir=run_dir,
        library_id="lib-test",
        batch_id="batch-test",
        stage="publication",
        status="completed",
        initial_snapshot_id="snapshot-test-0",
        final_snapshot_id="snapshot-test-1",
        published=True,
        decision_call_id="call-test-decide",
        decision_recall_mode="catalog_plus_bm25_top10",
        decision_inspected_skill_ids=["skill-test", "other-test"],
        decision_retrieved_skills=ranked,
        decisions=[decision],
        recognized_requirements=[rec],
        residual_audit=ResidualAuditRecord(status="skipped_no_withdrawal"),
        items=[
            LearnItem(
                decision_id="d-test",
                operation="refine",
                target_skill_id="skill-test",
                initial_version="v1-test",
                final_version="v2-test",
                status="adopted",
                reason="Passed test verification.",
            )
        ],
        usage=TokenUsage(calls=2, missing_usage_calls=0, input_tokens=40, output_tokens=20, total_tokens=60),
        error=None,
        effective_config=_effective_config(),
        started_at="2026-11-25T10:00:00+00:00",
        finished_at="2026-11-25T10:01:00+00:00",
    )


def test_legacy_verification_schedule_omits_only_the_enabled_flag(tmp_path):
    original = _sample_learn(tmp_path)
    record = original.model_dump(mode="json")
    schedule = record["effective_config"]["verification"]
    del schedule["enabled"]
    path = tmp_path / "run.json"
    path.write_text(json.dumps(record))
    assert read_run(tmp_path) == original
    assert original.effective_config.verification.enabled is True
    del schedule["repeats"]
    path.write_text(json.dumps(record))
    with pytest.raises(DataError, match="repeats"):
        read_run(tmp_path)


def test_read_run_and_read_call_enforce_strict_types_canonical_fields_and_effective_roles(tmp_path):
    runs_dir = tmp_path / "runs"

    arch_learn = RunArchive.create(runs_dir, run_id="learn-strict")
    arch_learn.write_run(_sample_learn(arch_learn.run_dir, run_id="learn-strict"))
    learn_path = arch_learn.run_dir / "run.json"
    base_learn = json.loads(learn_path.read_text(encoding="utf-8"))

    missing_rec_kind = json.loads(json.dumps(base_learn))
    del missing_rec_kind["recognized_requirements"][0]["kind"]
    missing_req_kind = json.loads(json.dumps(base_learn))
    del missing_req_kind["decisions"][0]["requirements"][0]["kind"]

    for label, mutated in [
        ("missing_usage", {k: v for k, v in base_learn.items() if k != "usage"}),
        ("empty_usage", {**base_learn, "usage": {}}),
        ("partial_usage", {**base_learn, "usage": {"calls": 2}}),
        ("missing_effective_config", {k: v for k, v in base_learn.items() if k != "effective_config"}),
        ("empty_effective_config", {**base_learn, "effective_config": {}}),
        ("empty_roles_on_completed_learn", {**base_learn, "effective_config": {"roles": {}, "verification": None}}),
        (
            "partial_role_config",
            {
                **base_learn,
                "effective_config": {
                    **base_learn["effective_config"],
                    "roles": {
                        **base_learn["effective_config"]["roles"],
                        "learner": {
                            k: v for k, v in base_learn["effective_config"]["roles"]["learner"].items() if k != "stream"
                        },
                    },
                },
            },
        ),
        ("missing_recognized_kind", missing_rec_kind),
        ("missing_decision_requirement_kind", missing_req_kind),
        ("missing_decision_recall_mode_key", {k: v for k, v in base_learn.items() if k != "decision_recall_mode"}),
        ("null_decision_recall_mode_with_rankings", {**base_learn, "decision_recall_mode": None}),
        (
            "null_residual_recall_mode_with_rankings",
            {
                **base_learn,
                "residual_audit": {
                    **base_learn["residual_audit"],
                    "status": "clean",
                    "recall_mode": None,
                    "retrieved_skills": [{"skill_id": "other-test", "version": "v1", "rank": 1, "score": 0.5}],
                },
            },
        ),
        ("coerced_published_string", {**base_learn, "published": "true"}),
        ("coerced_published_int", {**base_learn, "published": 1}),
        ("coerced_usage_calls_string", {**base_learn, "usage": {**base_learn["usage"], "calls": "2"}}),
        ("missing_published_on_running", {k: v for k, v in {**base_learn, "status": "running", "finished_at": None, "final_snapshot_id": None}.items() if k != "published"}),
        ("missing_decisions", {k: v for k, v in base_learn.items() if k != "decisions"}),
        ("missing_decision_retrieved_skills", {k: v for k, v in base_learn.items() if k != "decision_retrieved_skills"}),
        ("missing_items_on_running", {k: v for k, v in {**base_learn, "status": "running", "finished_at": None, "published": None, "final_snapshot_id": None}.items() if k != "items"}),
        ("missing_recognized_on_running", {k: v for k, v in {**base_learn, "status": "running", "finished_at": None, "published": None, "final_snapshot_id": None}.items() if k != "recognized_requirements"}),
    ]:
        learn_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(DataError, match=r"run\.json") as exc_info:
            read_run(arch_learn.run_dir)
        assert exc_info.value, label

    arch_use = RunArchive.create(runs_dir, run_id="use-sole-responder")
    sole_responder_cfg = EffectiveRunConfig(roles={"responder": _effective_config().roles["responder"]})
    completed_use = UseRun(
        run_id="use-sole-responder",
        run_dir=arch_use.run_dir,
        library_id="work",
        snapshot_id="snap-1",
        status="completed",
        input_messages=[InputMessage(role="user", content="Write a summary.")],
        selection=SkillSelection(status="no_applicable", skills=[], reason="Empty library."),
        response="Summary.",
        usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
        effective_config=sole_responder_cfg,
        started_at=timestamp(),
        finished_at=timestamp(),
    )
    use_path = arch_use.write_run(completed_use)
    assert read_run(arch_use.run_dir) == completed_use

    base_use = json.loads(use_path.read_text(encoding="utf-8"))
    selector_only = {"skill_selector": _effective_config().roles["skill_selector"].model_dump(mode="json")}
    for mutated in [
        {**base_use, "effective_config": {"roles": {}, "verification": None}},
        {**base_use, "effective_config": {"roles": selector_only, "verification": None}},
        {k: v for k, v in base_use.items() if k != "usage"},
        {**base_use, "usage": {}},
        {**base_use, "usage": {"calls": 1, "input_tokens": 5}},
        {k: v for k, v in base_use.items() if k != "effective_config"},
        {**base_use, "effective_config": {}},
        {k: v for k, v in base_use.items() if k != "selection"},
        {k: v for k, v in base_use.items() if k != "response"},
    ]:
        use_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(DataError):
            read_run(arch_use.run_dir)

    call_path = arch_use.write_call(
        CallRecord(
            call_id="call-1",
            run_id="use-sole-responder",
            kind="use",
            stage="use",
            action="respond",
            role="responder",
            effective_config=_effective_config().roles["responder"],
            status="succeeded",
            started_at=timestamp(),
            finished_at=timestamp(),
            attempts=[
                CallAttempt(
                    attempt_number=1,
                    http_attempts=1,
                    status="succeeded",
                    usage=TokenUsage(calls=1, missing_usage_calls=1),
                )
            ],
            usage=TokenUsage(calls=1, missing_usage_calls=1),
        )
    )
    base_call = json.loads(call_path.read_text(encoding="utf-8"))
    for mutated in [
        {k: v for k, v in base_call.items() if k != "usage"},
        {**base_call, "usage": {}},
        {**base_call, "attempts": [{k: v for k, v in base_call["attempts"][0].items() if k != "usage"}]},
        {**base_call, "attempts": [{**base_call["attempts"][0], "reasoning_provided": "false"}]},
    ]:
        call_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(DataError):
            read_call(call_path)


def test_read_run_preserves_legitimate_early_failure_running_and_partial_states(tmp_path):
    runs_dir = tmp_path / "runs"
    cfg = _effective_config()
    cases = [
        LearnRun(
            run_id="learn-early-fail",
            run_dir=runs_dir / "learn-early-fail",
            library_id="work",
            batch_id="b0",
            stage=None,
            status="failed",
            initial_snapshot_id=None,
            final_snapshot_id=None,
            published=False,
            recognized_requirements=None,
            usage=TokenUsage(),
            error=RunFailure(kind="storage_error", message="missing library", stage=None),
            effective_config=EffectiveRunConfig(),
            started_at=timestamp(),
            finished_at=timestamp(),
        ),
        LearnRun(
            run_id="learn-partial-running",
            run_dir=runs_dir / "learn-partial-running",
            library_id="work",
            batch_id="b1",
            stage="decision",
            status="running",
            initial_snapshot_id="snap-1",
            final_snapshot_id=None,
            published=None,
            recognized_requirements=None,
            usage=TokenUsage(calls=1, missing_usage_calls=1),
            effective_config=EffectiveRunConfig(roles={"learner": cfg.roles["learner"]}),
            started_at=timestamp(),
            finished_at=None,
        ),
        UseRun(
            run_id="use-early-fail",
            run_dir=runs_dir / "use-early-fail",
            library_id="work",
            snapshot_id=None,
            status="failed",
            input_messages=[InputMessage(role="user", content="Hello")],
            selection=None,
            response=None,
            usage=TokenUsage(),
            error=RunFailure(kind="storage_error", message="missing library", stage="use"),
            effective_config=EffectiveRunConfig(),
            started_at=timestamp(),
            finished_at=timestamp(),
        ),
        UseRun(
            run_id="use-running-initial",
            run_dir=runs_dir / "use-running-initial",
            library_id="work",
            snapshot_id="snap-1",
            status="running",
            input_messages=[InputMessage(role="user", content="Hello")],
            selection=None,
            response=None,
            usage=TokenUsage(),
            effective_config=EffectiveRunConfig(),
            started_at=timestamp(),
            finished_at=None,
        ),
        UseRun(
            run_id="use-selection-failed-partial",
            run_dir=runs_dir / "use-selection-failed-partial",
            library_id="work",
            snapshot_id="snap-1",
            status="selection_failed",
            input_messages=[InputMessage(role="user", content="Hello")],
            selection=SkillSelection(
                status="failed",
                skills=[],
                reason="Selector failed.",
                call_id="c-sel",
                error=RunFailure(kind="timeout", message="timeout", stage="use", call_id="c-sel"),
            ),
            response=None,
            usage=TokenUsage(calls=1, missing_usage_calls=1),
            error=RunFailure(kind="timeout", message="timeout", stage="use", call_id="c-sel"),
            effective_config=EffectiveRunConfig(roles={"skill_selector": cfg.roles["skill_selector"]}),
            started_at=timestamp(),
            finished_at=timestamp(),
        ),
    ]
    for record in cases:
        arch = RunArchive.create(runs_dir, run_id=record.run_id)
        expected = record.model_copy(update={"run_dir": arch.run_dir})
        arch.write_run(expected)
        assert read_run(arch.run_dir) == expected


def test_unsafely_representable_ids_and_failed_replacement_retain_previous_record(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    secret = "sk-live-secret-9876543210"

    with pytest.raises(DataError) as create_exc:
        RunArchive.create(runs_dir, run_id=f"learn-{secret}", secrets=(secret,))
    assert secret not in str(create_exc.value)
    assert not (runs_dir / f"learn-{secret}").exists()

    arch = RunArchive.create(runs_dir, run_id="learn-atomic", secrets=(secret,))
    first = _sample_learn(arch.run_dir, run_id="learn-atomic")
    arch.write_run(first)

    replace_called = False
    real_replace = os.replace

    def spy_replace(src, dst):
        nonlocal replace_called
        replace_called = True
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    bad_snapshot = first.model_copy(update={"final_snapshot_id": f"snapshot-{secret}"})
    bad_host = first.model_copy(
        update={"effective_config": _effective_config(learner_base_url=f"https://{secret}.proxy.example.test/v1")}
    )
    for bad_record in (bad_snapshot, bad_host):
        with pytest.raises(DataError) as exc_info:
            arch.write_run(bad_record)
        assert secret not in str(exc_info.value)
    assert replace_called is False
    assert list(arch.run_dir.glob(".record-*")) == []
    assert read_run(arch.run_dir) == first
    monkeypatch.undo()

    bad_call = CallRecord(
        call_id=f"call-{secret}",
        run_id="learn-atomic",
        kind="learn",
        stage="decision",
        action="decide",
        role="learner",
        effective_config=_effective_config().roles["learner"],
        status="running",
        started_at=timestamp(),
    )
    with pytest.raises(DataError) as call_exc:
        arch.write_call(bad_call)
    assert secret not in str(call_exc.value)
    assert not (arch.run_dir / "calls" / f"call-{secret}.json").exists()

    second = first.model_copy(
        update={
            "final_snapshot_id": "snapshot-test-2",
            "usage": TokenUsage(calls=3, missing_usage_calls=0, input_tokens=50, output_tokens=25, total_tokens=75),
        }
    )

    def fail_replace(src, dst):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        arch.write_run(second)
    assert list(arch.run_dir.glob(".record-*")) == []
    assert read_run(arch.run_dir) == first
    monkeypatch.undo()

    first_call = CallRecord(
        call_id="call-atomic",
        run_id="learn-atomic",
        kind="learn",
        stage="decision",
        action="decide",
        role="learner",
        effective_config=_effective_config().roles["learner"],
        status="running",
        started_at="2026-11-25T10:00:00+00:00",
        finished_at=None,
        attempts=[],
        usage=TokenUsage(),
    )
    call_path = arch.write_call(first_call)
    second_call = first_call.model_copy(
        update={
            "status": "succeeded",
            "finished_at": "2026-11-25T10:00:05+00:00",
            "usage": TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
        }
    )
    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        arch.write_call(second_call)
    assert list((arch.run_dir / "calls").glob(".record-*")) == []
    assert read_call(call_path) == first_call
