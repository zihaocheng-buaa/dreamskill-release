"""Regression coverage for the L1/L2 online Judge and text reply wire contract."""

import asyncio
import json

import httpx
import pytest

from dreamskill_eval.models import ModelServices, ModelSettings
from eval import Message
from eval import _completion_transport
from eval.dataset import PrivateUserCard, PublicSession, SessionRubric
from eval.prompts import USER_REPLY_PROMPT, rubric_check_prompt
from eval.simulator import UserSimulator
from tests.eval.helpers import chat_completion


@pytest.mark.parametrize(
    "level,conditional,withdrawn,status,stop",
    [
        (1, False, False, "fail", None),
        (2, False, True, "fail", None),
        (2, False, False, "pass", "user_stopped"),
        (2, False, False, "not_applicable", "simulator_error"),
        (2, True, False, "not_applicable", "simulator_error"),
        (2, True, True, "pass", "user_stopped"),
        (3, False, False, "pass", "user_stopped"),
    ],
)
def test_online_wire_applicability_and_local_reply(monkeypatch, level, conditional, withdrawn, status, stop):
    session = PublicSession(
        session_id="s", phase="terminal",
        initial_prompt="Draft a migration plan with a rollback step for the files.",
    )
    card = PrivateUserCard(
        session_id="s", task_goal=session.initial_prompt, raw_user_utterances=[], on_demand_facts=[],
        withdrawn_facts=[{"fact": "The old share is mounted.", "rule": "Ignore the old share."}] if withdrawn else [],
    )
    items = [{"item_id": "T1", "category": "task", "requirement": "Include file rollback instructions.",
              "applies_when": None, "source_session_ids": []}]
    checks = [{"item_id": "T1", "status": status, "reason": "Checked the rollback instructions."}]
    if conditional:
        items.append({"item_id": "T2", "category": "task", "requirement": "Include an outage estimate.",
                      "applies_when": "The plan requires an outage.", "source_session_ids": []})
        checks.append({"item_id": "T2", "status": "not_applicable", "reason": "No outage is needed."})
    rubric = SessionRubric(session_id="s", session_kind="reuse", rubric_items=items, active_facts=[])
    answer = ("Copy the files and restore the originals if validation fails." if status == "pass"
              else "I suggest dropping the rollback step. Is that okay?")
    messages = [Message(message_id="u", role="user", content=session.initial_prompt),
                Message(message_id="a", role="assistant", content=answer)]
    goal = "Ask for rollback instructions in the written plan."
    reply = "Could you add rollback instructions to the written plan?"
    decision = {"item_checks": checks, "selected_item_id": "T1" if status == "fail" else None,
                "rubric_feedback": goal if status == "fail" else None}
    if withdrawn:
        decision["misused_withdrawn_facts"] = []
    requests = []

    def handle(request):
        assert request.url.host == "mock.invalid"
        body = json.loads(request.content)
        requests.append(body)
        text = json.dumps(decision) if "response_format" in body else reply
        return httpx.Response(200, json=chat_completion(text, model="local-fixture"))

    tracked_client = _completion_transport._TrackedClient

    def mock_client(**kwargs):
        return tracked_client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(_completion_transport, "_TrackedClient", mock_client)
    monkeypatch.setenv("RECOVERY_TEST_KEY", "synthetic-recovery-key")

    async def run():
        config = ModelSettings(model="local-fixture", thinking=False, api_key_env="RECOVERY_TEST_KEY",
                               base_url="http://mock.invalid/v1", trust_env=False, max_retries=0)
        async with ModelServices(config, config, rubric_check_reasoning_effort="high") as services:
            sim = UserSimulator(services.simulator, rubric_check=services.rubric_check, level=level)
            try:
                with services.environment("terminal", session_id="s", turn=1):
                    result = await sim.react(pub_session=session, card=card, rubric=rubric, messages=messages,
                                             turn_index=1, max_turns=2)
                return result, services.records
            finally:
                await sim.aclose()

    result, records = asyncio.run(run())
    assert result.stop_reason == stop
    assert result.usage.calls == len(requests) == (2 if stop is None else 1)
    assert records[0]["role"] == "rubric_check"
    judge = requests[0]
    response_format = judge["response_format"]
    assert response_format["type"] == "json_schema"
    wire = response_format["json_schema"]
    assert wire["strict"] and wire["name"] == ("WithdrawnRubricCheckOutput" if withdrawn else "RubricCheckOutput")
    schema = wire["schema"]
    assert set(schema["required"]) == set(decision)
    item_type = schema["properties"]["item_checks"]["items"]["$ref"].rsplit("/", 1)[-1]
    allowed = schema["$defs"][item_type]["properties"]["status"]["enum"]
    assert allowed == (["pass", "fail", "not_applicable"] if conditional else ["pass", "fail"])
    prompt, material = (entry["content"] for entry in judge["messages"])
    assert ("not_applicable" in prompt) == conditional
    assert ("- Applies when:" in material) == conditional
    assert result.turn_record.judge_prompt == prompt
    if level == 3:
        assert prompt == rubric_check_prompt(3, phase="terminal", has_withdrawn=False, has_conditional_items=False)
    else:
        assert "Every requirement without an Applies when entry still applies" in prompt
        assert "alternatives the item allows" in prompt
        assert "Do not ask the text-only assistant to access files" in prompt
    if stop == "simulator_error":
        assert result.turn_record.rubric_check is None and result.followup_message is None
        assert records[0]["status"] == "failed"
    elif stop == "user_stopped":
        assert result.turn_record.rubric_check["item_checks"] == checks
    else:
        assert result.turn_record.rubric_check["item_checks"] == checks
        assert result.followup_message.content == reply
        assert records[1]["role"] == "reply_generation"
        assert "response_format" not in requests[1]
        reply_prompt, reply_payload = (entry["content"] for entry in requests[1]["messages"])
        assert reply_prompt != USER_REPLY_PROMPT and reply_prompt == result.turn_record.reply_prompt
        assert "Do not adopt the assistant's counterproposal" in reply_prompt
        assert "Do not ask the assistant to access the files" in reply_prompt
        assert answer in reply_payload and reply_payload.endswith(f"## Reply Goal\n{goal}")
        assert "## Rubric" not in reply_payload and "## Withdrawn Facts" not in reply_payload
