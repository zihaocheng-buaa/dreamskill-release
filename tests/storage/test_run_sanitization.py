"""Regression tests for archive secret sanitization, protocol keys, config redaction, and cross-file links."""

import json
from pathlib import Path

from dreamskill.contracts.types import ArchivedDecisionRecord as DecisionRecord
from dreamskill import (
    CallAttempt,
    CallRecord,
    CriterionResult,
    EffectiveRunConfig,
    InputMessage,
    JudgeOutput,
    LearnItem,
    LearnRun,
    LearningCriterion,
    MessageRef,
    RankedSkill,
    RecognizedRequirement,
    Requirement,
    ResidualAuditRecord,
    RetrievalEvidence,
    RoleConfig,
    RunFailure,
    ScenarioTask,
    SkillRef,
    SkillSelection,
    SkillVersion,
    TokenUsage,
    UseRun,
    VerificationConfig,
    VerificationRoundRecord,
    VerificationTrial,
    VerificationVerdict,
    build_learning_batch,
    read_run,
)
from dreamskill.storage.runs import RunArchive, read_call, redact, timestamp


def _effective_config(
    *,
    learner_base_url: str = "https://api.example.test/test-gateway/v1",
    learner_model: str = "model-test",
) -> EffectiveRunConfig:
    return EffectiveRunConfig(
        roles={
            "learner": RoleConfig(
                role="learner",
                base_url=learner_base_url,
                api_key_env="TEST_API_KEY",
                model=learner_model,
                stream=True,
                output_mode="native",
            ),
            "skill_selector": RoleConfig(
                role="skill_selector",
                base_url="https://api.example.test/test-gateway/v1",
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


def test_redact_handles_overlapping_secrets_protocol_keys_and_non_string_auth_headers():
    assert redact("Bearer sk-123456", ("sk-123", "sk-123456")) == "Bearer [REDACTED]"
    assert redact("x-abcdef-y", ("abcd", "cdef")) == "x-[REDACTED]-y"
    assert redact("ababa", ("aba",)) == "[REDACTED]"
    assert redact("my secret", ("secret", "RED")) == "my [REDACTED]"
    assert redact("Bearer sk-pad", ("  sk-pad  ",)) == "Bearer [REDACTED]"

    assert redact({"role": "user", "content": "Keep content brief."}, ("content",)) == {
        "role": "user",
        "content": "Keep [REDACTED] brief.",
    }

    payload = {
        "headers": {
            "Authorization": ["Bearer list-secret-1", "Bearer list-secret-2"],
            "Proxy-Authorization": {"scheme": "Basic", "token": "raw-proxy-cred"},
            "X-API-Key": 987654321,
            "api-key": ("tuple-cred",),
            "Content-Type": "application/json",
        }
    }
    cleaned = redact(payload, ())
    text = json.dumps(cleaned)
    for leaked in ("list-secret-1", "list-secret-2", "raw-proxy-cred", "987654321", "tuple-cred"):
        assert leaked not in text
    assert cleaned["headers"]["Authorization"] == "[REDACTED]"
    assert cleaned["headers"]["Proxy-Authorization"] == "[REDACTED]"
    assert cleaned["headers"]["X-API-Key"] == "[REDACTED]"
    assert cleaned["headers"]["api-key"] == "[REDACTED]"
    assert cleaned["headers"]["Content-Type"] == "application/json"


def test_short_credential_content_preserves_protocol_keys_and_m_content_links(tmp_path):
    runs_dir = tmp_path / "runs"
    arch = RunArchive.create(runs_dir, run_id="learn-content", secrets=("content",))
    batch = build_learning_batch(
        {
            "conversation_id": "conv-content",
            "messages": [{"message_id": "m-content", "role": "user", "content": "Keep content brief."}],
        },
        batch_id="batch-content",
    )
    input_path = arch.write_input(batch)
    input_data = json.loads(input_path.read_text(encoding="utf-8"))
    msg_norm = input_data["sessions"][0]["messages"][0]
    msg_raw = input_data["sessions"][0]["raw_record"]["messages"][0]
    assert msg_norm == {
        "candidate_skills": None, "selected_skills": None, "tool_activity": None,
        "message_id": "m-content", "role": "user", "content": "Keep [REDACTED] brief.",
    }
    assert msg_raw == {"message_id": "m-content", "role": "user", "content": "Keep [REDACTED] brief."}

    dict_arch = RunArchive.create(runs_dir, run_id="learn-content-dict", secrets=("content",))
    dict_input = json.loads(
        dict_arch.write_input(
            {"messages": [{"message_id": "m-content", "role": "user", "content": "Keep content brief."}]}
        ).read_text(encoding="utf-8")
    )
    assert dict_input == {"messages": [{"message_id": "m-content", "role": "user", "content": "Keep [REDACTED] brief."}]}

    sid = batch.sessions[0].session_id
    ref = MessageRef(session_id=sid, message_id="m-content")
    req = Requirement(text="Keep content brief.", scope="content rules", kind="background_context", evidence_refs=[ref])
    rec = RecognizedRequirement(
        text="Keep content brief.", scope="content rules", kind="background_context", evidence_refs=[ref]
    )
    dec = DecisionRecord(
        decision_id="d0",
        operation="create",
        target_skill_id=None,
        skill_topic="content rules",
        requirements=[req],
        context_refs=[ref],
        deferred_requirements=[],
        reason="User prefers concise content.",
    )
    run_rec = LearnRun(
        run_id="learn-content",
        run_dir=arch.run_dir,
        library_id="work",
        batch_id="batch-content",
        stage="publication",
        status="completed",
        initial_snapshot_id="snap-0",
        final_snapshot_id="snap-0",
        published=False,
        decision_call_id="call-1",
        decision_recall_mode="full_library",
        decisions=[dec],
        recognized_requirements=[rec],
        residual_audit=ResidualAuditRecord(status="skipped_no_withdrawal"),
        items=[LearnItem(decision_id="d0", operation="create", status="kept", reason="Kept old content.")],
        usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
        effective_config=_effective_config(),
        started_at=timestamp(),
        finished_at=timestamp(),
    )
    arch.write_run(run_rec)
    loaded = read_run(arch.run_dir)
    assert isinstance(loaded, LearnRun) and loaded.recognized_requirements is not None
    assert loaded.recognized_requirements[0].evidence_refs[0].message_id == "m-content"
    assert loaded.recognized_requirements[0].evidence_refs[0].message_id == msg_norm["message_id"]
    assert loaded.decisions[0].context_refs[0].message_id == "m-content"
    assert loaded.recognized_requirements[0].text == "Keep [REDACTED] brief."

    call_path = arch.write_call(
        CallRecord(
            call_id="call-1",
            run_id="learn-content",
            kind="learn",
            stage="decision",
            action="decide",
            role="learner",
            effective_config=_effective_config().roles["learner"],
            status="succeeded",
            started_at=timestamp(),
            finished_at=timestamp(),
            attempts=[
                CallAttempt(
                    attempt_number=1,
                    http_attempts=1,
                    request_messages=[{"role": "user", "content": "Keep content brief."}],
                    status="succeeded",
                    usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
                )
            ],
            usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
            result={"messages": [{"message_id": "m-content", "content": "Keep content brief."}]},
        )
    )
    loaded_call = read_call(call_path)
    assert loaded_call.attempts[0].request_messages[0] == {"role": "user", "content": "Keep [REDACTED] brief."}
    assert loaded_call.result == {"messages": [{"message_id": "m-content", "content": "Keep [REDACTED] brief."}]}


def test_genuine_credential_sanitized_in_group_id_task_id_input_id_and_config_data(tmp_path):
    runs_dir = tmp_path / "runs"
    secret = "sk-live-secret-9876543210"
    arch = RunArchive.create(runs_dir, run_id="learn-secret", secrets=(secret,))

    batch = build_learning_batch(
        {
            "conversation_id": f"conv-{secret}",
            "messages": [{"message_id": f"m-{secret}", "role": "user", "content": f"Use {secret} token."}],
        },
        batch_id="batch-1",
    )
    input_path = arch.write_input(batch)
    input_text = input_path.read_text(encoding="utf-8")
    assert secret not in input_text
    input_json = json.loads(input_text)
    aliased_msg_id = input_json["sessions"][0]["messages"][0]["message_id"]
    assert aliased_msg_id == input_json["sessions"][0]["raw_record"]["messages"][0]["message_id"]

    sid = batch.sessions[0].session_id
    ref = MessageRef(session_id=sid, message_id=f"m-{secret}")
    req = Requirement(text=f"Rule {secret}", scope="reports", kind="rule", evidence_refs=[ref])
    rec = RecognizedRequirement(text=f"Rule {secret}", scope="reports", kind="rule", evidence_refs=[ref])
    grp_a, grp_b = f"grp-{secret}-a", f"grp-{secret}-b"
    task_id, crit_id = f"task-{secret}", f"crit-{secret}"

    cfg = _effective_config(
        learner_base_url=f"https://proxy.example.test/keys/{secret}/v1",
        learner_model=f"custom/{secret}",
    )
    dec_a = DecisionRecord(
        decision_id="d0",
        operation="refine",
        target_skill_id="skill-a",
        target_skill_version="v1",
        skill_topic="reports",
        requirements=[req],
        context_refs=[ref],
        deferred_requirements=[],
        reason=f"Replace {secret}",
        group_id=grp_a,
        withdrawn_topics=[f"old {secret}"],
    )
    dec_b = DecisionRecord(
        decision_id="d1",
        operation="delete",
        target_skill_id="skill-b",
        target_skill_version="v1",
        skill_topic="legacy",
        requirements=[],
        context_refs=[ref],
        deferred_requirements=[],
        reason="Delete legacy.",
        group_id=grp_b,
        withdrawn_topics=["legacy"],
    )
    task = ScenarioTask(
        task_id=task_id,
        task_role="positive",
        scenario_note=f"Note {secret}",
        input_messages=[InputMessage(role="user", content=f"Prompt {secret}")],
        rubric=[
            LearningCriterion(
                criterion_id=crit_id,
                criterion=f"Check {secret}",
                category="learned_requirement",
                source_refs=[ref],
                requirement_indices=[0],
                critical=True,
                retained_rule=False,
            ),
            LearningCriterion(
                criterion_id="crit-quality",
                criterion="Good quality.",
                category="task_quality",
                source_refs=[],
                requirement_indices=[],
                critical=False,
                retained_rule=False,
            ),
        ],
    )
    rnd = VerificationRoundRecord(
        round_number=1,
        tasks=[task],
        selections={task_id: SkillSelection(status="no_applicable", skills=[], reason="None.")},
        trials=[
            VerificationTrial(
                task_id=task_id,
                repeat_index=0,
                status="scored",
                response=f"Reply {secret}",
                judge=JudgeOutput(
                    status="scored",
                    criterion_results=[CriterionResult(criterion_id=crit_id, score=1, reason="ok")],
                    reason=None,
                ),
            )
        ],
        verdict=VerificationVerdict(
            passed=False,
            positive_task_id=task_id,
            restraint_task_id=None,
            positive_selected_target=False,
            restraint_selected_target=None,
            positive_passed=False,
            restraint_passed=True,
            reason="Missed selection.",
        ),
    )
    run_rec = LearnRun(
        run_id="learn-secret",
        run_dir=arch.run_dir,
        library_id="work",
        batch_id="batch-1",
        stage="publication",
        status="completed",
        initial_snapshot_id="snap-0",
        final_snapshot_id="snap-0",
        published=False,
        decision_call_id="call-1",
        decision_recall_mode="full_library",
        decisions=[dec_a, dec_b],
        recognized_requirements=[rec],
        residual_audit=ResidualAuditRecord(status="clean"),
        items=[
            LearnItem(
                decision_id="d0",
                operation="refine",
                target_skill_id="skill-a",
                group_id=grp_a,
                initial_version="v1",
                final_version="v1",
                status="kept",
                reason="Kept.",
                rounds=[rnd],
            ),
            LearnItem(
                decision_id="d1",
                operation="delete",
                target_skill_id="skill-b",
                group_id=grp_b,
                initial_version="v1",
                final_version="v1",
                status="kept",
                reason="Kept.",
            ),
        ],
        usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
        effective_config=cfg,
        started_at=timestamp(),
        finished_at=timestamp(),
    )
    run_path = arch.write_run(run_rec)
    assert secret not in run_path.read_text(encoding="utf-8")

    call_path = arch.write_call(
        CallRecord(
            call_id="call-1",
            run_id="learn-secret",
            kind="learn",
            stage="verification",
            action="respond",
            role="learner",
            task_id=task_id,
            effective_config=cfg.roles["learner"],
            status="succeeded",
            started_at=timestamp(),
            finished_at=timestamp(),
            attempts=[
                CallAttempt(
                    attempt_number=1,
                    http_attempts=1,
                    parsed_output={"group_id": grp_a, "extra": [{secret: 7}]},
                    status="succeeded",
                    usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
                )
            ],
            usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15),
            result={"group_id": grp_a},
        )
    )
    assert secret not in call_path.read_text(encoding="utf-8")

    loaded = read_run(arch.run_dir)
    loaded_call = read_call(call_path)
    assert isinstance(loaded, LearnRun) and loaded.recognized_requirements is not None
    assert loaded.decisions[0].group_id == loaded.items[0].group_id
    assert loaded.decisions[1].group_id == loaded.items[1].group_id
    assert loaded.decisions[0].group_id != loaded.decisions[1].group_id
    assert loaded_call.result == {"group_id": loaded.decisions[0].group_id}
    parsed_output = loaded_call.attempts[0].parsed_output
    assert parsed_output["group_id"] == loaded.decisions[0].group_id
    assert list(parsed_output["extra"][0].values()) == [7]
    assert secret not in parsed_output["extra"][0]

    loaded_rnd = loaded.items[0].rounds[0]
    aliased_task = loaded_rnd.tasks[0].task_id
    assert aliased_task in loaded_rnd.selections
    assert loaded_rnd.trials[0].task_id == aliased_task
    assert loaded_rnd.verdict is not None and loaded_rnd.verdict.positive_task_id == aliased_task
    assert loaded_call.task_id == aliased_task
    assert loaded_rnd.tasks[0].rubric[0].criterion_id == loaded_rnd.trials[0].judge.criterion_results[0].criterion_id
    assert loaded.recognized_requirements[0].evidence_refs[0].message_id == aliased_msg_id
    assert loaded.effective_config.roles["learner"].base_url == "https://proxy.example.test/keys/[REDACTED]/v1"
    assert loaded_call.effective_config.base_url == "https://proxy.example.test/keys/[REDACTED]/v1"
    assert loaded.effective_config.roles["learner"].model == "custom/[REDACTED]"
    assert loaded_call.effective_config.model == "custom/[REDACTED]"


def test_dummy_credential_test_allows_write_and_read_of_learn_test_and_preserves_ids(tmp_path):
    runs_dir = tmp_path / "runs"
    arch = RunArchive.create(runs_dir, run_id="learn-test", secrets=("test", "test-extended"))
    ref = MessageRef(session_id="session-test", message_id="m-test")
    req = Requirement(text="Keep test notes brief.", scope="test reports", kind="rule", evidence_refs=[ref])
    rec = RecognizedRequirement(text="Keep test notes brief.", scope="test reports", kind="rule", evidence_refs=[ref])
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
    record = LearnRun(
        run_id="learn-test",
        run_dir=arch.run_dir,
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
    arch.write_run(record)

    loaded = read_run(arch.run_dir)
    assert isinstance(loaded, LearnRun) and loaded.recognized_requirements is not None
    assert loaded.run_id == "learn-test"
    assert loaded.library_id == "lib-test"
    assert loaded.batch_id == "batch-test"
    assert loaded.initial_snapshot_id == "snapshot-test-0"
    assert loaded.final_snapshot_id == "snapshot-test-1"
    assert loaded.decision_call_id == "call-test-decide"
    assert loaded.decision_inspected_skill_ids == ["skill-test", "other-test"]
    assert loaded.decision_retrieved_skills == ranked
    assert loaded.effective_config.roles["learner"].base_url == "https://api.example.test/test-gateway/v1"
    assert loaded.effective_config.roles["learner"].api_key_env == "TEST_API_KEY"
    assert loaded.effective_config.roles["learner"].model == "model-test"
    assert loaded.decisions[0].decision_id == "d-test"
    assert loaded.decisions[0].target_skill_id == "skill-test"
    assert loaded.decisions[0].target_skill_version == "v1-test"
    assert loaded.items[0].initial_version == "v1-test"
    assert loaded.items[0].final_version == "v2-test"
    assert loaded.recognized_requirements[0].text == "Keep [REDACTED] notes brief."
    assert loaded.items[0].reason == "Passed [REDACTED] verification."

    call_path = arch.write_call(
        CallRecord(
            call_id="call-test-decide",
            run_id="learn-test",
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
                        {
                            "role": "user",
                            "content": "echo test-extended and test",
                            "headers": {"Authorization": ["Bearer hidden-header"], "X-API-Key": {"raw": "secret"}},
                        }
                    ],
                    status="failed",
                    usage=TokenUsage(calls=1, missing_usage_calls=1),
                    error=RunFailure(kind="timeout", message="gateway test-extended failure", stage="decision", call_id="call-test-decide"),
                )
            ],
            usage=TokenUsage(calls=1, missing_usage_calls=1),
            error=RunFailure(kind="timeout", message="gateway test-extended failure", stage="decision", call_id="call-test-decide"),
        )
    )
    raw_call = call_path.read_text(encoding="utf-8")
    assert "test-extended" not in raw_call and "hidden-header" not in raw_call
    loaded_call = read_call(call_path)
    assert loaded_call.call_id == "call-test-decide"
    assert loaded_call.effective_config.base_url == "https://api.example.test/test-gateway/v1"
    assert loaded_call.effective_config.model == "model-test"
    assert loaded_call.error is not None and loaded_call.error.message == "gateway [REDACTED] failure"

    arch_use = RunArchive.create(runs_dir, run_id="use-test", secrets=("test",))
    arch_use.write_run(
        UseRun(
            run_id="use-test",
            run_dir=arch_use.run_dir,
            library_id="lib-test",
            snapshot_id="snapshot-test-1",
            status="completed",
            input_messages=[InputMessage(role="user", content="Write a test summary.")],
            selection=SkillSelection(
                status="selected",
                skills=[
                    SkillVersion(
                        skill_id="skill-test",
                        version="v2-test",
                        name="Test Skill",
                        description="Use for test summaries.",
                        content="Keep test output short.",
                    )
                ],
                reason="Matched test topic.",
                call_id="call-sel-test",
                retrieval=RetrievalEvidence(
                    protocol="catalog-v1",
                    mode="full_catalog",
                    limit=30,
                    query="Write a test summary.",
                    source=[SkillRef(skill_id="skill-test", version="v2-test")],
                    candidates=[RankedSkill(skill_id="skill-test", version="v2-test", rank=1, score=1.5)],
                ),
            ),
            response="Short test answer.",
            respond_call_id="call-resp-test",
            usage=TokenUsage(calls=2, missing_usage_calls=0, input_tokens=20, output_tokens=10, total_tokens=30),
            effective_config=_effective_config(),
            started_at=timestamp(),
            finished_at=timestamp(),
        )
    )
    loaded_use = read_run(arch_use.run_dir)
    assert isinstance(loaded_use, UseRun) and loaded_use.selection is not None and loaded_use.selection.retrieval is not None
    assert loaded_use.run_id == "use-test"
    assert loaded_use.selection.call_id == "call-sel-test"
    assert loaded_use.selection.skills[0].skill_id == "skill-test"
    assert loaded_use.selection.retrieval.query == "Write a [REDACTED] summary."
    assert loaded_use.response == "Short [REDACTED] answer."
