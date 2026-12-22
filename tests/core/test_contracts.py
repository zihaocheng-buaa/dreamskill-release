"""Pure domain contract tests: conversation batch normalization, TokenUsage states, and typed errors."""

import asyncio

import pytest

from dreamskill import (
    DataError,
    DecisionRecord,
    DecisionSet,
    EffectiveRunConfig,
    InputMessage,
    LearnErrorDetails,
    LearnRun,
    LearningCancelledError,
    LearningRunError,
    RankedSkill,
    ResidualAuditRecord,
    RoleConfig,
    RunFailure,
    SelectedSkill,
    SkillSelection,
    SkillVersion,
    TokenUsage,
    UseErrorDetails,
    UseRun,
    UseRunError,
    VerificationConfig,
    build_learning_batch,
)
from dreamskill.storage.runs import timestamp


def _effective_config() -> EffectiveRunConfig:
    return EffectiveRunConfig(
        roles={
            "learner": RoleConfig(
                role="learner", base_url="https://api.example.test/v1",
                api_key_env="OPENAI_API_KEY", model="model-a", output_mode="native",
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
        },
        verification=VerificationConfig(concurrency=2, repeats=1, max_candidate_rounds=2),
    )


def test_build_learning_batch_preserves_text_feedback_task_results_and_isolates_caller_containers():
    raw = {
        "conversation_id": "conv-1",
        "messages": [
            {"role": "user", "content": "  Keep spacing verbatim.\n"},
            {"role": "assistant", "content": "Got it."},
        ],
        "feedback": [{"feedback_id": "fb-1", "content": "Prefer bullet points."}],
        "task_results": [{"content": "Saved report.md"}],
    }
    batch = build_learning_batch(raw, batch_id="b1")
    raw["messages"][0]["content"] = "MUTATED"
    raw["feedback"][0]["content"] = "MUTATED"
    raw["task_results"][0]["content"] = "MUTATED"

    assert batch.batch_id == "b1"
    assert batch.sessions[0].messages[0].message_id == "m0"
    assert batch.sessions[0].messages[0].content == "  Keep spacing verbatim.\n"
    assert batch.feedback is not None and batch.feedback[0].content == "Prefer bullet points."
    assert batch.task_results is not None and batch.task_results[0].content == "Saved report.md"

    omitted = build_learning_batch({"messages": [{"role": "user", "content": "hi"}]})
    assert omitted.feedback is None and omitted.task_results is None

    explicit_empty = build_learning_batch(
        {"messages": [{"role": "user", "content": "hi"}], "feedback": [], "task_results": []}
    )
    assert explicit_empty.feedback == [] and explicit_empty.task_results == []

    for invalid in [
        [],
        {"messages": []},
        {"messages": [{"role": "user", "content": "a"}], "unknown": 1},
        {
            "messages": [
                {"message_id": "m0", "role": "user", "content": "a"},
                {"message_id": "m0", "role": "assistant", "content": "b"},
            ]
        },
        {
            "messages": [{"role": "user", "content": "a"}],
            "feedback": [{"feedback_id": "f1", "content": "x"}, {"feedback_id": "f1", "content": "y"}],
        },
        [
            {"conversation_id": "dup", "messages": [{"role": "user", "content": "a"}]},
            {"conversation_id": "dup", "messages": [{"role": "user", "content": "b"}]},
        ],
    ]:
        with pytest.raises(DataError):
            build_learning_batch(invalid)


def test_token_usage_four_states_and_total_derivation():
    none_usage = TokenUsage()
    assert none_usage.status == "none"

    one_with_total = TokenUsage.from_counts(input_tokens=10, output_tokens=20, total_tokens=30)
    one_derived = TokenUsage.from_counts(input_tokens=4, output_tokens=6, total_tokens=None)
    assert one_derived.total_tokens == 10
    complete = one_with_total + one_derived
    assert complete.calls == 2 and complete.missing_usage_calls == 0 and complete.status == "complete"
    assert complete.total_tokens == 40

    one_missing = TokenUsage.from_counts(input_tokens=None, output_tokens=None)
    partial = one_with_total + one_missing
    assert partial.calls == 2 and partial.missing_usage_calls == 1 and partial.status == "partial"

    missing = one_missing + one_missing
    assert missing.calls == 2 and missing.missing_usage_calls == 2 and missing.status == "missing"

    with pytest.raises(ValueError):
        TokenUsage(calls=1, missing_usage_calls=2)


def test_typed_errors_and_use_run_to_conversation_contract(tmp_path):
    learn_details = LearnErrorDetails(
        run_id="learn-err",
        run_dir=None,
        library_id="personal",
        stage="decision",
        initial_snapshot_id="snap-1",
        final_snapshot_id=None,
        published=None,
        usage=TokenUsage(calls=1, missing_usage_calls=1),
        recognized_requirements=None,
        error=RunFailure(kind="model_error", message="gateway 500", stage="decision", call_id="c1"),
        archive_error="disk full",
    )
    err = LearningRunError(learn_details)
    assert isinstance(err, DataError)
    assert err.details == learn_details
    assert err.run_id == "learn-err" and err.run_dir is None and err.published is None and err.archive_error == "disk full"

    cancel = LearningCancelledError(learn_details)
    assert isinstance(cancel, asyncio.CancelledError)
    assert cancel.details == learn_details

    use_details = UseErrorDetails(
        run_id="use-err",
        run_dir=tmp_path / "use-err",
        library_id="work",
        snapshot_id="snap-1",
        error=RunFailure(kind="io_error", message="write failed", stage="use"),
    )
    use_err = UseRunError(use_details)
    assert isinstance(use_err, DataError) and use_err.details == use_details

    ok_use = UseRun(
        run_id="use-ok",
        run_dir=tmp_path / "use-ok",
        library_id="work",
        snapshot_id="snap-1",
        status="completed",
        input_messages=[InputMessage(role="user", content="Write a weekly summary.")],
        selection=SkillSelection(status="no_applicable", skills=[], reason="No skill matched."),
        response="Latency dropped from 120ms to 80ms.",
        usage=TokenUsage(calls=2, missing_usage_calls=0, input_tokens=20, output_tokens=10, total_tokens=30),
        effective_config=_effective_config(),
        started_at=timestamp(),
        finished_at=timestamp(),
    )
    conv = ok_use.to_conversation()
    assert conv.conversation_id == "use-ok"
    assert [m.role for m in conv.messages] == ["user", "assistant"]
    assert conv.messages[-1].content == "Latency dropped from 120ms to 80ms."
    assert [m.selected_skills for m in conv.messages] == [None, []]

    selected_use = UseRun.model_validate({
        **ok_use.model_dump(),
        "input_messages": [
            InputMessage(role="user", content="How did latency change?"),
            InputMessage(role="assistant", content="It improved."),
            *ok_use.input_messages,
        ],
        "selection": SkillSelection(
            status="selected",
            skills=[SkillVersion(
                skill_id="weekly-report", version="v2", name="Reports",
                description="Weekly reports", content="Include the numbers.",
            )],
            reason="Weekly summary requested.",
        ),
    })
    batch = build_learning_batch(selected_use.to_conversation())
    assert [m.selected_skills for m in batch.sessions[0].messages] == [
        None, None, None, [SelectedSkill(skill_id="weekly-report", version="v2", name="Reports")],
    ]

    failed_use = UseRun(
        run_id="use-fail",
        run_dir=tmp_path / "use-fail",
        library_id="work",
        snapshot_id="snap-1",
        status="execution_failed",
        input_messages=[InputMessage(role="user", content="Write a weekly summary.")],
        selection=SkillSelection(status="no_applicable", skills=[], reason="No skill matched."),
        response=None,
        error=RunFailure(kind="timeout", message="timed out", stage="use", call_id="c-resp"),
        usage=TokenUsage(calls=2, missing_usage_calls=1, input_tokens=10, output_tokens=5, total_tokens=15),
        effective_config=_effective_config(),
        started_at=timestamp(),
        finished_at=timestamp(),
    )
    with pytest.raises(ValueError):
        failed_use.to_conversation()


def test_decision_retrieval_scores_use_ranked_skill_contracts(tmp_path):
    decision = DecisionRecord(
        decision_id="d0",
        operation="edit",
        name="Reports",
        target_skill_id="weekly-report",
        target_skill_version="v2",
        requirements=["Use bullet points for weekly reports."],
        evidence_refs=["m0"],
        reason="Reusable preference.",
    )
    ranked = [
        RankedSkill(skill_id="weekly-report", version="v2", rank=1, score=3.25),
        RankedSkill(skill_id="concise-email", version="v1", rank=2, score=0.0),
    ]

    decision_set = DecisionSet(
        call_id="call-decide",
        recall_mode="catalog_plus_bm25_top10",
        inspected_skill_ids=["weekly-report", "concise-email"],
        retrieved_skills=ranked,
        decisions=[decision],
    )
    assert decision_set.retrieved_skills == ranked

    audit = ResidualAuditRecord(
        status="clean",
        call_id="call-audit",
        recall_mode="catalog_plus_bm25_top10",
        inspected_skill_ids=["weekly-report", "concise-email"],
        retrieved_skills=ranked,
    )
    assert audit.retrieved_skills == ranked

    run = LearnRun(
        run_id="learn-ranked",
        run_dir=tmp_path / "learn-ranked",
        library_id="work",
        batch_id="batch-1",
        stage="decision",
        status="running",
        initial_snapshot_id="snap-1",
        final_snapshot_id=None,
        published=None,
        decision_call_id="call-decide",
        decision_recall_mode="catalog_plus_bm25_top10",
        decision_inspected_skill_ids=["weekly-report", "concise-email"],
        decision_retrieved_skills=ranked,
        decisions=[decision],
        residual_audit=audit,
        effective_config=_effective_config(),
        started_at=timestamp(),
    )
    incomplete = run.model_dump()
    del incomplete["effective_config"]["roles"]["learner"]
    with pytest.raises(ValueError, match="decision_call_id requires learner"):
        LearnRun.model_validate(incomplete)
    assert run.decision_retrieved_skills == ranked

    dup_skills = [
        RankedSkill(skill_id="weekly-report", version="v2", rank=1, score=2.0),
        RankedSkill(skill_id="weekly-report", version="v2", rank=2, score=1.0),
    ]
    bad_ranks = [
        RankedSkill(skill_id="weekly-report", version="v2", rank=2, score=2.0),
    ]
    for invalid in (dup_skills, bad_ranks):
        with pytest.raises(ValueError):
            LearnRun(
                run_id="learn-bad-ranked",
                run_dir=tmp_path / "learn-bad-ranked",
                library_id="work",
                batch_id="batch-1",
                status="running",
                decision_retrieved_skills=invalid,
            )
        with pytest.raises(ValueError):
            DecisionSet(
                recall_mode="catalog_plus_bm25_top10",
                retrieved_skills=invalid,
                decisions=[decision],
            )
        with pytest.raises(ValueError):
            ResidualAuditRecord(status="clean", retrieved_skills=invalid)
