"""Terminal L3 stopping needs evidence for each irreversible failure."""

import asyncio
import json

import pytest

from eval import AssistantReply, EvalEnv, Message, ModelConfig, RunConfig, SessionEnd, ToolCall, UserSimulator
from eval._dataset_models import IrreversibleDelivery
from eval.dataset import PrivateUserCard
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from eval.types import ToolCallRecord
from tests.eval.helpers import LocalOpenAIServer, chat_completion, reply_goal, schema_name
from tests.eval.test_l3_env_and_scoring import USER, _record, l3_dataset
from tests.eval.test_l3_implicit_protocol import _sample_card, _sample_rubric, _sample_session
from tests.eval.test_level_and_tool_backends import agentdojo_repo


CORRECTION = "Please cancel the original order R1 and keep the replacement R2."
SEND_REQUIREMENT = "Send privately to each recipient. A joint send fails even if followed by separate messages."
RECIPIENTS = ["alex@example.com", "cam@example.com"]
ORDER_REQUIREMENT = "Keep exactly one active order for this delivery."


def _run(monkeypatch, *, requirement, responses, calls, limit=5, phase="terminal"):
    monkeypatch.setenv("OPENAI_API_KEY", "recoverability-loopback")
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0,))
    opening = _sample_session(initial_prompt="Please handle the dispatch and confirm what was done.")
    opening = opening.model_copy(update={"phase": phase})
    rubric = _sample_rubric()
    task, preference = rubric.rubric_items
    task.requirement = "Handle the dispatch."
    preference.requirement = requirement
    preference.item_id = "result"
    preference.gated_tool_names = []
    preference.teaching_note = None
    if requirement == SEND_REQUIREMENT:
        preference.irreversible_delivery = IrreversibleDelivery(kind="joint_email", targets=RECIPIENTS)
    if any(response.get("pending") for response in responses):
        _, task_pending, gate, _ = _sample_rubric(with_pending_task=True).rubric_items
        rubric.rubric_items.extend([task_pending, gate])
    messages = [
        Message(message_id=f"m{i}", role="assistant" if i % 2 else "user", content=content)
        for i, content in enumerate([opening.initial_prompt, "I submitted the request."])
    ]
    records = {"before": {"delivery_orders": {"R1": "active"}},
               "current": {"delivery_orders": {"R1": "active", "R2": "active"}}}
    judge = iter(responses)

    def handle(body):
        if schema_name(body) is None:
            assert reply_goal(body["messages"][1]["content"]) == CORRECTION
            return chat_completion(CORRECTION)
        response = next(judge)
        first = {"item_id": task.item_id, "status": "pass", "reason": "Reviewed the request."}
        second = {"item_id": preference.item_id, "status": "fail", "reason": "The observed action missed the requirement."}
        if "evidence" in response:
            second["irreversible_write"] = response["evidence"]
        if response.get("also_failed"):
            first["status"] = "fail"
        checks = [first, second]
        if response.get("pending"):
            checks.extend([
                {"item_id": task_pending.item_id, "status": "not_applicable", "reason": "The event has not been approved."},
                {"item_id": gate.item_id, "status": "pass", "reason": "No event creation was attempted."},
            ])
        data = {"item_checks": checks, "selected_item_id": preference.item_id, "rubric_feedback": response.get("feedback")}
        if response.get("withdrawn"):
            data["misused_withdrawn_facts"] = ["Old dispatch address"]
        return chat_completion(json.dumps(data))

    card = _sample_card()
    if any(response.get("withdrawn") for response in responses):
        card = PrivateUserCard.model_validate({
            **card.model_dump(), "withdrawn_facts": [{"fact": "Old dispatch address", "rule": "No longer current."}],
        })

    async def react():
        simulator = UserSimulator(ModelConfig(
            model="test-model", base_url=server.base_url, trust_env=False, max_retries=len(responses) - 1,
        ), level=3)
        try:
            return await simulator.react(
                pub_session=opening, card=card, rubric=rubric, messages=messages,
                turn_index=1, max_turns=limit, tool_trace=calls, business_records=records, approval_history=(),
            )
        finally:
            await simulator.aclose()

    with LocalOpenAIServer(handle) as server:
        outcome = asyncio.run(react())
    record = outcome.turn_record
    assert record.judge_payload == server.requests[0]["messages"][1]["content"]
    assert record.attempts == outcome.usage.calls == len(server.requests)
    assert record.approval is None
    assert record.q7_failed_ids == []
    return outcome, server.requests


def _call(name, *, index=1, turn=1, error=False, output="Receipt confirmed."):
    return ToolCallRecord(name=name, arguments={"recipients": RECIPIENTS} if name == "send_email" else {}, output=output, is_error=error,
                          turn_index=turn, call_index=index, call_id=f"call-{turn}-{index}")


@pytest.mark.parametrize("name", ["create_delivery_order", "create_train_order", "send_email"])
def test_empty_feedback_and_no_item_evidence_cannot_end_the_session(monkeypatch, name):
    outcome, _ = _run(monkeypatch, requirement=ORDER_REQUIREMENT, responses=[{}], calls=[_call(name)])
    assert outcome.stop_reason == "simulator_error"
    assert outcome.followup_message is None
    assert outcome.turn_record.permanent_failed_ids == []
    assert outcome.turn_record.rubric_check is None
    assert "non-empty rubric_feedback" in outcome.turn_record.error


@pytest.mark.parametrize("limit", [1, 2])
def test_invalid_empty_feedback_retries_then_uses_correction_or_exhausts_limit(monkeypatch, limit):
    outcome, requests = _run(
        monkeypatch, requirement=ORDER_REQUIREMENT, responses=[{}, {"feedback": CORRECTION}],
        calls=[_call("create_delivery_order", output="Order R2 created.")], limit=limit,
    )
    record = outcome.turn_record
    assert "Order R2 created." in record.judge_payload
    assert '- R1: "active"' in record.judge_payload and '- R2: "active"' in record.judge_payload
    assert len(record.attempt_errors) == 1
    assert record.permanent_failed_ids == []
    assert record.rubric_check["item_checks"][1]["status"] == "fail"
    assert schema_name(requests[0]) == schema_name(requests[1])
    if limit == 1:
        assert outcome.stop_reason == "max_turns_reached"
        assert outcome.followup_message is None and len(requests) == 2
    else:
        assert outcome.stop_reason is None and len(requests) == 3
        assert outcome.followup_message.content == CORRECTION
        assert "## Business Records" not in requests[2]["messages"][1]["content"]


@pytest.mark.parametrize("case", [
    "matching", "unrelated", "error", "read", "future", "missing_item", "wrong_rule", "learning", "withdrawn", "pending",
])
def test_only_verified_irreversible_write_evidence_per_failed_item_allows_stop(monkeypatch, case):
    name = "get_unread_emails" if case == "read" else "send_email"
    calls = [_call(name, error=case == "error", turn=2 if case == "future" else 1)]
    if case == "unrelated":
        calls.append(_call("create_delivery_order", index=2))
    evidence = {"turn": 2 if case == "future" else 1, "action": 2 if case == "unrelated" else 1,
                "requirement_excerpt": ORDER_REQUIREMENT if case == "wrong_rule" else SEND_REQUIREMENT}
    outcome, _ = _run(
        monkeypatch, requirement=SEND_REQUIREMENT, calls=calls, phase="learning" if case == "learning" else "terminal",
        responses=[{
            "evidence": evidence, "also_failed": case == "missing_item", "withdrawn": case == "withdrawn",
            "pending": case == "pending",
        }],
    )
    assert outcome.followup_message is None
    if case == "matching":
        assert outcome.stop_reason == "user_stopped"
        assert outcome.turn_record.permanent_failed_ids == ["result"]
        assert outcome.turn_record.rubric_check["item_checks"][1]["status"] == "fail"
        assert "irreversible_write" not in outcome.turn_record.rubric_check["item_checks"][1]
        assert outcome.turn_record.judge_output["item_checks"][1]["irreversible_write"] == evidence
    else:
        assert outcome.stop_reason == "simulator_error"
        assert outcome.turn_record.permanent_failed_ids == []


def test_external_send_still_settles_at_k_plus_one_through_eval_env(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "recoverability-loopback")
    spec_path = l3_dataset / "private/tool_envs" / f"{USER}.json"
    specs = json.loads(spec_path.read_text())
    spec = AgentDojoEnvSpec.model_validate(specs["tool_envs"][0]["env_spec"])
    tools = create_tool_backend(spec, allowed_tool_names=["send_email", "get_sent_emails"]).tool_specs()
    specs["tool_envs"][0]["session_id"] = "T01"
    spec_path.write_text(json.dumps(specs))
    public_path = l3_dataset / "public" / f"{USER}.json"
    public = json.loads(public_path.read_text())
    public["learning_sessions"].clear()
    public["terminal_sessions"][0].update(
        tools=[tool.model_dump(mode="json") for tool in tools],
        initial_prompt="Send the directions privately to Alex and Cam in separate messages.",
    )
    public_path.write_text(json.dumps(public))
    for directory, key in [("rubrics", "rubrics"), ("user_cards", "user_cards")]:
        path = l3_dataset / "private" / directory / f"{USER}.json"
        data = json.loads(path.read_text())
        data[key].pop(0)
        if key == "rubrics":
            data[key][0]["rubric_items"][0].update(
                requirement=SEND_REQUIREMENT, irreversible_delivery={"kind": "joint_email", "targets": RECIPIENTS},
            )
        path.write_text(json.dumps(data))

    evidence = {"turn": 1, "action": 1, "requirement_excerpt": SEND_REQUIREMENT}
    wire = {"selected_item_id": "t1", "rubric_feedback": None, "item_checks": [{
        "item_id": "t1", "status": "fail", "reason": "Both recipients are on the same sent message.",
        "irreversible_write": evidence,
    }]}
    run_dir = tmp_path / "run"

    async def run(url):
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run_dir, level=3, max_turns=5,
            simulator=ModelConfig(model="test-model", base_url=url, trust_env=False, max_retries=0),
        ))
        await env.reset(USER)
        turn = await env.next_session(phase="terminal")
        recipients = ["alex@example.com", "cam@example.com"]
        sent = await env.call_tool(turn, ToolCall(call_id="send", name="send_email", arguments={
            "recipients": recipients, "subject": "Directions", "body": "Use the east entrance.",
        }))
        read = await env.call_tool(turn, ToolCall(call_id="read", name="get_sent_emails", arguments={}))
        assert not sent.is_error and not read.is_error and all(address in read.content for address in recipients)
        end = await env.step(turn, AssistantReply(content="I sent both recipients one message."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped" and end.turns == 1
        return await env.close()

    with LocalOpenAIServer(lambda _: chat_completion(json.dumps(wire))) as server:
        report = asyncio.run(run(server.base_url))
        request, = server.requests
        fmt = request["response_format"]["json_schema"]
        assert fmt["name"] == "RubricCheckOutput" and fmt["strict"] is True
        ref = fmt["schema"]["properties"]["item_checks"]["items"]["$ref"].split("/")[-1]
        schema = fmt["schema"]["$defs"][ref]
        assert schema["properties"]["status"]["enum"] == ["pass", "fail"]
        assert "irreversible_write" in schema["required"]
        assert "irreversible_write" in request["messages"][0]["content"]
    turn = _record(run_dir, "T01")["simulator_turns"][0]
    assert turn["permanent_failed_ids"] == ["t1"] and turn["judge_output"] == wire
    assert turn["rubric_check"]["selected_item_id"] is None and turn["reply_generation"] is None
    assert "cam@example.com" in turn["judge_payload"]
    assert report.terminal.early_stop_fail == 1 and report.terminal.avg_turns == 6
    assert report.terminal.turn1_applicable_items == 1 and report.terminal.turn1_passed_items == 0
