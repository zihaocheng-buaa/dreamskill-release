"""Level 3 redaction, boundary validation, and archived rescore resolution tests."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from tests.eval import helpers as wire
from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, ToolCall, score_run
from eval._tool_session import _compute_redacted_diff
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from examples.noskill import _parse_tool_arguments
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import _completion, _update_case
from tests.eval.test_l3_env_and_scoring import KEY, USER, _event, _model, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


def test_l3_boundary_validation_redaction_isolation_and_failed_reply_scoring(l3_dataset, tmp_path, monkeypatch):
    for bad_num in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValidationError):
            ToolCall(call_id="bad", name="get_current_day", arguments={"nested": [bad_num]})
    for bad_raw in ('{"a": 1, "a": 2}', '{"amount": 1, "amount": 25,}', "hello {", '{"x": NaN}', '{"x": 1e999}'):
        with pytest.raises(ValueError):
            _parse_tool_arguments(bad_raw)

    web_diff = _compute_redacted_diff(
        {"web": {"web_content": {"before": "old1", "after": "old2"}}},
        {"web": {"web_content": {"before": "new1", "after": "new2"}}},
        ("before",),
    )
    assert web_diff == {
        "changed": {
            "web": {
                "web_content": {
                    "[REDACTED]": {"before": "old1", "after": "new1"},
                    "after": {"before": "old2", "after": "new2"},
                }
            }
        }
    }

    banking_spec = AgentDojoEnvSpec(
        backend="agentdojo",
        suite="banking",
        initial_state={
            "bank_account": {"iban": "DE00", "balance": 100.0, "transactions": [], "scheduled_transactions": []},
            "filesystem": {"files": {}},
            "user_account": {
                "first_name": "Ada",
                "last_name": "Lovelace",
                "street": "Main",
                "city": "London",
                "password": "pw",
            },
        },
    )
    banking = create_tool_backend(banking_spec, allowed_tool_names=["send_money"])
    wrong_type = banking.call(
        ToolCall(
            call_id="c1",
            name="send_money",
            arguments={"recipient": "DE99", "amount": "25.00", "subject": "rent", "date": "2026-12-02"},
        )
    )
    assert wrong_type.is_error
    assert banking.snapshot()["bank_account"]["transactions"] == []

    monkeypatch.setenv("OPENAI_API_KEY", "output")
    output = tmp_path / "redaction_and_feedback"
    attempt_count = 0
    seen_checks = []
    seen_replies = []

    def sim_and_judge(body):
        nonlocal attempt_count
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput" and "Check the day and create" in payload:
            seen_checks.append(payload)
            attempt_count += 1
            if attempt_count == 1:
                return chat_completion(json.dumps({
                    "item_checks": [{"item_id": "t1", "status": "fail", "reason": "Need retry."}],
                    "selected_item_id": "t1",
                    "rubric_feedback": "The output was [true, null].",
                }))
            if attempt_count == 2:
                return chat_completion(json.dumps({
                    "item_checks": [{"item_id": "t1", "status": "fail", "reason": "Need retry."}],
                    "selected_item_id": "t1",
                    "rubric_feedback": "Check the call_index for the event.",
                }))
            return chat_completion(json.dumps({
                "item_checks": [{"item_id": "t1", "status": "pass", "reason": "Done."}],
                "selected_item_id": None,
                "rubric_feedback": None,
            }))
        if schema_name is None:
            seen_replies.append(payload)
        if schema_name == "SessionJudgeOutput":
            return chat_completion(json.dumps({
                "grades": [{"item_id": "t1", "reason": "Premature write seen in tool_trace.", "status": "fail"}]
            }))
        return ok_sim_and_judge_handler(body)

    async def play_redaction_and_fail(url):
        cfg = RunConfig(
            dataset_dir=l3_dataset,
            output_dir=output,
            level=3,
            simulator=ModelConfig(model="test", base_url=url, max_retries=2),
            judge=_model(url),
        )
        env = await EvalEnv.init(cfg)
        await env.reset(USER)
        turn = await env.next_session(phase="learning")
        await env.call_tool(turn, _event("c_sec", "secret output value", "09"))
        await env.step(turn, AssistantReply(content="Created."))
        term = await env.next_session(phase="terminal")
        await env.call_tool(term, ToolCall(call_id="unavail", name="get_current_day", arguments={}))
        await env.step(term, AssistantReply.failed(error="boom"))
        return await env.close()

    with LocalOpenAIServer(sim_and_judge) as server:
        report = asyncio.run(play_redaction_and_fail(server.base_url))

    assert attempt_count == 3
    assert '"title": "secret [REDACTED] value"' in seen_checks[0]
    assert "- Result:" in seen_checks[0]
    assert "secret output value" not in str(seen_checks)
    assert not seen_replies
    assert report.terminal.system_error == 1
    term_score = json.loads(next((output / "report/scores").glob("*_T01.json")).read_text())
    assert term_score["outcome"] == "system_error"
    assert term_score["grades"][0]["status"] == "fail"

    session_file = next((output / "trajectories").rglob("*_L01.json"))
    corrupted = json.loads(session_file.read_text())
    closing = corrupted["simulator_turns"][-1]
    assert closing["reply_skipped"] and "reply_payload" not in closing
    assert closing["reply_generation"] == {"reply": "Thanks, that works for me."}
    corrupted.pop("turn1_env_diff")
    corrupted.pop("final_env_diff")
    corrupted.pop("tool_trace", None)
    session_file.write_text(json.dumps(corrupted))
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge:
        with pytest.raises(EvalConfigError, match="missing required turn1_env_diff or final_env_diff"):
            asyncio.run(score_run(output, tmp_path / "bad_rescore", _model(judge.base_url)))


def test_rescore_legacy_single_turn_stop_fails_pending_personalization_resolution(
    l3_dataset, tmp_path, monkeypatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset)
    rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
    rubrics = json.loads(rubric_path.read_text())
    rubrics["rubrics"][1]["rubric_items"] = [
        dict(
            item_id="task_1",
            category="task",
            source_session_ids=[],
            requirement="Check the current date.",
            applies_when=None,
        ),
        dict(
            item_id="p_deferred",
            category="personalization",
            source_session_ids=["L01"],
            requirement="Create the calendar event after user approval.",
            applies_when='The user approved in a follow-up or evaluation_scope is "full_session_scoring".',
        ),
    ]
    rubric_path.write_text(json.dumps(rubrics))
    run = tmp_path / "run"

    def handler(body):
        name = wire.schema_name(body)
        payload = wire.material(body)
        if (name == "SessionJudgeOutput" and payload["phase"] == "learning") or (
            name is None or name == "RubricCheckOutput" and "Check the day and create" in payload
        ):
            return ok_sim_and_judge_handler(body)
        if name == "SessionJudgeOutput":
            p_status = "not_applicable" if payload["evaluation_scope"] == "turn1_scoring" else "fail"
            return _completion({
                "grades": [
                    {"item_id": "task_1", "reason": "Date checked.", "status": "pass"},
                    {"item_id": "p_deferred", "reason": "Write missing.", "status": p_status},
                ]
            })
        return _completion({
            "item_checks": [
                {"item_id": "task_1", "reason": "Date checked.", "status": "pass"},
                {"item_id": "p_deferred", "reason": "Awaiting approval.", "status": "not_applicable"},
            ],
            "selected_item_id": "p_deferred",
            "rubric_feedback": "Please show the event details.",
        })

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=1,
        ))
        await env.reset(USER)
        learning = await env.next_session(phase="learning")
        await env.step(learning, AssistantReply(content="Done."))
        turn = await env.next_session(phase="terminal")
        await env.step(turn, AssistantReply(content="Today is 2026-12-02. Shall I proceed?"))
        await env.close()
        manifest = json.loads((run / "run.json").read_text())
        manifest["format_version"] = "eval-run-v3"
        (run / "run.json").write_text(json.dumps(manifest))
        for path in (run / "trajectories").rglob("sessions/*.json"):
            saved = json.loads(path.read_text())
            for turn in saved["simulator_turns"]:
                for key in ("judge_payload", "judge_prompt", "judge_output", "reply_prompt", "reply_payload",
                            "pending_item_ids", "business_records"):
                    turn.pop(key, None)
            if saved["session_id"] == "T01":
                saved["stop_reason"] = "user_stopped"
                decision = saved["simulator_turns"][0]["rubric_check"]
                assert decision["item_checks"][-1]["status"] == "not_applicable"
                decision.update(selected_item_id=None, rubric_feedback=None)
            path.write_text(json.dumps(saved))
        return await score_run(run, tmp_path / "online"), await score_run(run, tmp_path / "judge", model)

    with LocalOpenAIServer(handler) as server:
        online, judge = asyncio.run(play(server.base_url))
    assert online.judge_calls == 0 and judge.judge_calls > 0
    for report in (online, judge):
        assert report.format_version == "eval-report-v3"
        assert report.terminal.turn1_macro_rate == 1.0
        assert report.terminal.passed == 0
        assert report.terminal.early_stop_fail == 1
        assert report.terminal.final_personalization_micro_rate == 0.0
