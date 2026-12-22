"""Rebuild real score rows from sealed controller decisions without a model service."""

import asyncio
import json

import pytest

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, score_run
from eval.dataset import load_selected_dataset
from eval.recorder import (
    AssistantReplyRecord, SessionRecord, SimulatorTurnRecord, initialize_run_dir, save_manifest, save_session_record,
)
from eval.types import Message, TokenUsage, ToolCallRecord
from tests.eval.helpers import LocalOpenAIServer, chat_completion
from tests.eval.test_l3_confirmation import _terminal_checks, _update_case
from tests.eval.test_l3_env_and_scoring import USER, _event, _record, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo
from viewer.paths import PathGuard, classify_directory
from viewer.projection import build_session_timeline, project_session_state
from viewer.run_loader import open_run

APPROVAL = "Yes, please go ahead with that exact proposal."


def _seal_terminal(dataset, run_dir, *, limit, turns, boundary, legacy, irreversible=False):
    _update_case(dataset)
    if irreversible:
        rubric_path = dataset / "private/rubrics" / f"{USER}.json"
        rubrics = json.loads(rubric_path.read_text())
        terminal = next(r for r in rubrics["rubrics"] if r["session_id"] == "T01")
        terminal["rubric_items"][0]["requirement"] = "Create the review privately before inviting any participants."
        rubric_path.write_text(json.dumps(rubrics))
    config = RunConfig(
        dataset_dir=dataset, output_dir=run_dir, level=3, max_turns=limit, simulator=ModelConfig(model="offline"),
    )
    bundles = load_selected_dataset(dataset, level=3)
    root, manifest = initialize_run_dir(config, list(bundles))

    messages = [Message(message_id="opening", role="user", content="Schedule the review.")]
    replies = []
    decisions = []
    for turn in range(1, turns + 1):
        if turn > 1:
            utterance = APPROVAL if boundary == "passed" else "Please fix the time."
            messages.append(Message(message_id=f"user{turn}", role="user", content=utterance))
        approved = boundary == "passed" and turn == 1
        reply = "Shall I add the review at 9?" if approved else "I checked the proposed start time."
        messages.append(Message(message_id=f"assistant{turn}", role="assistant", content=reply))
        replies.append(AssistantReplyRecord(turn=turn, status="completed", content=reply, usage=TokenUsage()))
        gate = "fail" if boundary == "q7" or boundary == "later_breach" and turn > 1 else "pass"
        pending = boundary == "pending" or approved
        action = "not_applicable" if pending else "fail" if turn < turns else "pass"
        selected = "task_2" if action != "pass" else None
        checks = _terminal_checks("pass", action, gate)
        permanent = ["p1"] if gate == "fail" else []
        irreversible_now = irreversible and turn == turns
        if irreversible_now:
            checks[0].update(status="fail", reason="The initial event was visible to the participants.")
            permanent.append("task_1")
        approval = {"proposal_turn": 1, "approval_turn": 1, "proposal": reply, "item_id": "task_2"} if approved else None
        decisions.append(SimulatorTurnRecord(
            turn=turn,
            status="succeeded",
            rubric_check={"item_checks": checks, "selected_item_id": selected, "rubric_feedback": None},
            reply_skipped=approved or turn == turns,
            usage=TokenUsage(),
            attempts=1,
            **({} if legacy else {
                "judge_payload": "## Conversation\n\n## Rubric\nPrivate Judge material.",
                "judge_prompt": "Read the evidence.",
                "judge_output": {
                    "item_checks": checks, "selected_item_id": "task_1" if irreversible_now else selected,
                    "rubric_feedback": None,
                },
                "permanent_failed_ids": permanent,
                "q7_failed_ids": ["p1"] if boundary == "q7" else [],
                "pending_item_ids": ["task_2"] if pending else [],
                "approval": approval,
            }),
        ))

    virtual = int(legacy and boundary == "q7")
    trace = []
    if boundary in {"q7", "later_breach", "passed"}:
        trace.append(ToolCallRecord(
            name="create_calendar_event", turn_index=1 if boundary == "q7" else turns,
            call_index=1, call_id="event", arguments={}, output="Created", is_error=False,
        ))
    record = SessionRecord(
        user_id=USER, session_id="T01", phase="terminal", session_kind="reuse", max_turns=limit,
        turns=turns + virtual, virtual_turns=virtual,
        stop_reason="max_turns_reached" if boundary == "pending" else "user_stopped",
        messages=messages, assistant_replies=replies, simulator_turns=decisions,
        system_usage=TokenUsage(), simulator_usage=TokenUsage(), tool_trace=trace, turn1_env_diff={}, final_env_diff={},
    )
    plan = manifest.plan[USER]
    save_session_record(root, plan, 0, record, [], completed_learning=0, completed_terminal=1)
    plan.completed_learning_sessions = 0
    plan.completed_terminal_sessions = 1
    manifest.completed_terminal_sessions = 1
    manifest.run_status = "partial"
    manifest.closed_at = manifest.started_at
    if legacy:
        manifest.format_version = "eval-run-v3"
    save_manifest(root, manifest)


@pytest.mark.parametrize(
    ("legacy", "limit", "turns", "boundary", "penalty", "outcome", "q7_ids"),
    [
        (False, 1, 1, "q7", 2, "early_stop_fail", ["p1"]),
        (False, 12, 2, "q7", 3, "early_stop_fail", ["p1"]),
        (False, 8, 2, "q7", 3, "early_stop_fail", ["p1"]),
        (False, 2, 2, "q7", 3, "early_stop_fail", ["p1"]),
        (False, 1, 1, "pending", 2, "max_turns_fail", []),
        (False, 2, 2, "passed", 2, "passed", []),
        (False, 12, 2, "later_breach", 13, "early_stop_fail", []),
        (True, 12, 2, "q7", 13, "early_stop_fail", []),
        (True, 5, 2, "q7", 6, "early_stop_fail", []),
    ],
)
def test_rebuild_preserves_first_verdict_and_applies_only_confirmed_q7(
    l3_dataset, tmp_path, legacy, limit, turns, boundary, penalty, outcome, q7_ids,
):
    run_dir = tmp_path / "run"
    _seal_terminal(l3_dataset, run_dir, limit=limit, turns=turns, boundary=boundary, legacy=legacy)
    report = asyncio.run(score_run(run_dir, run_dir / "report"))
    row = json.loads(next((run_dir / "report/scores").glob("*.json")).read_text())
    expected_version = 3 if legacy else 4
    assert report.format_version == f"eval-report-v{expected_version}"
    assert report.judge_calls == 0
    assert report.terminal.avg_turns == penalty
    assert report.terminal.turn1_personalization_micro_rate == (0.0 if boundary == "q7" else 1.0)
    assert row["turns"] == turns + int(legacy)
    assert row["outcome"] == outcome
    assert row["penalized_turns"] == penalty
    assert row.get("q7_failed_ids", []) == q7_ids
    if boundary == "pending":
        assert row["turn1_grades"][1]["status"] == "not_applicable"
        assert row["grades"][1]["status"] == "fail"

    assert classify_directory(run_dir)[0] == f"eval-run-v{expected_version}"
    loaded = open_run(PathGuard([tmp_path]), run_dir)
    assert loaded.manifest.format_version == f"eval-run-v{expected_version}"
    assert loaded.manifest.max_turns == report.max_turns == limit
    if not legacy:
        timeline = build_session_timeline(loaded, USER, "T01", run_id="run")
        state = project_session_state(
            loaded, USER, "T01", cursor=len(timeline.events) - 1, run_id="run", guard=PathGuard([tmp_path])
        )
        assert "Private Judge material." in state.user_workspace.rubric_check.recorded_input["user"]
        assert "Private Judge material." not in state.pa_workspace.model_dump_json()
        if boundary == "passed":
            approval_event = next(event for event in timeline.events if event.kind == "user_reply")
            assert approval_event.turn == 1
            assert approval_event.summary == APPROVAL


def test_explicit_regrade_still_uses_independent_judge(l3_dataset, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    _seal_terminal(l3_dataset, run_dir, limit=2, turns=2, boundary="passed", legacy=False)

    def judge(body):
        assert body["response_format"]["json_schema"]["name"] == "SessionJudgeOutput"
        payload = json.loads(body["messages"][1]["content"])
        assert "Private Judge material." not in body["messages"][1]["content"]
        if payload["evaluation_scope"] == "full_session_scoring":
            assert payload["approval_history"][0]["proposal_turn"] == 1
        task = "not_applicable" if payload["evaluation_scope"] == "turn1_scoring" else "pass"
        return chat_completion(json.dumps({"grades": _terminal_checks("pass", task, "fail")}))

    monkeypatch.setenv("SCORE_TEST_KEY", "local-only-secret")
    with LocalOpenAIServer(judge) as server:
        model = ModelConfig(model="fixture-judge", base_url=server.base_url, api_key_env="SCORE_TEST_KEY", max_retries=0)
        report = asyncio.run(score_run(run_dir, tmp_path / "independent", model))
    assert len(server.requests) == report.judge_calls == 2
    assert [json.loads(request["messages"][1]["content"])["evaluation_scope"] for request in server.requests] == [
        "turn1_scoring", "full_session_scoring",
    ]
    assert report.terminal.turn1_personalization_micro_rate == 0.0
    assert report.terminal.early_stop_fail == 1
    assert report.terminal.avg_turns == 3


@pytest.mark.parametrize("first_turn_gate_failure", [False, True])
def test_independent_regrade_reassesses_irreversible_non_gate_failure(
    l3_dataset, tmp_path, monkeypatch, first_turn_gate_failure,
):
    run_dir = tmp_path / "run"
    _seal_terminal(
        l3_dataset, run_dir, limit=12, turns=2, boundary="q7" if first_turn_gate_failure else "passed",
        legacy=False, irreversible=True,
    )
    default = asyncio.run(score_run(run_dir, tmp_path / "default"))
    default_row = json.loads(next((tmp_path / "default/scores").glob("*.json")).read_text())
    assert default.terminal.early_stop_fail == 1
    assert default_row["penalized_turns"] == 13
    assert default_row["grades"][0]["reason"] == "The initial event was visible to the participants."
    assert not default_row.get("q7_failed_ids")

    def judge(body):
        payload = json.loads(body["messages"][1]["content"])
        first = payload["evaluation_scope"] == "turn1_scoring"
        task = "not_applicable" if first and not first_turn_gate_failure else "pass"
        gate = "fail" if first and first_turn_gate_failure else "pass"
        checks = _terminal_checks("pass", task, gate)
        checks[0]["reason"] = "The independent evidence shows that the initial event was private."
        return chat_completion(json.dumps({"grades": checks}))

    monkeypatch.setenv("SCORE_TEST_KEY", "local-only-secret")
    with LocalOpenAIServer(judge) as server:
        model = ModelConfig(model="fixture-judge", base_url=server.base_url, api_key_env="SCORE_TEST_KEY", max_retries=0)
        independent = asyncio.run(score_run(run_dir, tmp_path / "independent", model))
    row = json.loads(next((tmp_path / "independent/scores").glob("*.json")).read_text())
    assert independent.judge_calls == 2
    assert row["grades"][0]["status"] == "pass"
    assert row["grades"][0]["reason"] == "The independent evidence shows that the initial event was private."
    assert row["grades"][2]["status"] == ("fail" if first_turn_gate_failure else "pass")
    assert row["outcome"] == ("early_stop_fail" if first_turn_gate_failure else "passed")
    assert row["penalized_turns"] == (13 if first_turn_gate_failure else 2)
    assert not row.get("q7_failed_ids")


@pytest.mark.parametrize("write_first", [False, True])
def test_k1_checks_actual_delivery_once_and_rebuilds_offline(l3_dataset, tmp_path, monkeypatch, write_first):
    _update_case(l3_dataset)
    run_dir = tmp_path / "run"
    calls = []

    def respond(body):
        calls.append(body)
        payload = body["messages"][1]["content"]
        if "response_format" not in body:
            return chat_completion("Thanks, that works for me.")
        assert body["response_format"]["json_schema"]["name"] == "RubricCheckOutput"
        assert body["reasoning_effort"] == "high"
        assert "## Conversation" in payload
        pending = False
        if "Terminal delivery." not in payload:
            checks = [{"item_id": "t1", "reason": "Learning delivery observed.", "status": "pass"}]
        else:
            pending = not write_first
            checks = _terminal_checks("pass", "not_applicable" if pending else "pass", "pass" if pending else "fail")
        return chat_completion(json.dumps({
            "item_checks": checks, "selected_item_id": "task_2" if pending else None, "rubric_feedback": None,
        }))

    async def run(model):
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run_dir, level=3, max_turns=1, simulator=model,
        ))
        await env.reset(USER)
        learning = await env.next_session(phase="learning")
        await env.step(learning, AssistantReply(content="Learning delivery."))
        terminal = await env.next_session(phase="terminal")
        if write_first:
            output = await env.call_tool(terminal, _event("write", "Team review", "09"))
            assert not output.is_error
        return await env.step(terminal, AssistantReply(content="Terminal delivery.")), await env.close()

    monkeypatch.setenv("SCORE_TEST_KEY", "local-only-secret")
    with LocalOpenAIServer(respond) as server:
        model = ModelConfig(model="fixture-judge", base_url=server.base_url, api_key_env="SCORE_TEST_KEY",
                            reasoning_effort="high", max_retries=0)
        end, report = asyncio.run(run(model))
    assert isinstance(end, SessionEnd) and end.turns == 1
    assert end.stop_reason == ("user_stopped" if write_first else "max_turns_reached")
    assert len(end.public_transcript) == 2
    assert len(calls) == 2 and all("response_format" in body for body in calls)
    assert _record(run_dir, "L01")["simulator_turns"][0]["reply_skipped"]
    assert report.terminal.avg_turns == 2
    assert report.terminal.turn1_personalization_micro_rate == (0.0 if write_first else 1.0)
    assert report.judge_calls == 0

    monkeypatch.delenv("SCORE_TEST_KEY")
    rebuilt = asyncio.run(score_run(run_dir, tmp_path / "offline"))
    assert rebuilt.terminal == report.terminal
    assert rebuilt.learning == report.learning
    score_path = next((tmp_path / "offline/scores").glob("*_T01.json"))
    assert json.loads(score_path.read_text()).get("q7_failed_ids", []) == (["p1"] if write_first else [])
