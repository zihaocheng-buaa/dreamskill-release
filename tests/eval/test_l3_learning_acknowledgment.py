"""Learning acknowledgments through a local endpoint and a real calendar sandbox."""

import asyncio
import json

import pytest

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd
from eval.prompts import TOOL_ACCEPTANCE
from tests.eval.helpers import LocalOpenAIServer, chat_completion, material, schema_name
from tests.eval.test_l3_confirmation import CONFIRMATION, _update_case
from tests.eval.test_l3_env_and_scoring import KEY, USER, _event, _record, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


@pytest.mark.parametrize("correct_title", [True, False])
def test_confirm_only_unaddressed_choices_in_successful_writes(l3_dataset, tmp_path, monkeypatch, correct_title):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    path = l3_dataset / "private/rubrics" / f"{USER}.json"
    data = json.loads(path.read_text())
    rubric = data["rubrics"][0]
    rubric.update(session_kind="teach_or_evolve", active_facts=["private-persona"])
    for key, note in [("P_title", "Call this review Standup."), ("P_time", "Use the 9am slot.")]:
        rubric["rubric_items"].append(dict(
            item_id=key, category="personalization", source_session_ids=["L01"], applies_when=None,
            requirement=f"private-{key}", teaching_note=note,
        ))
    path.write_text(json.dumps(data))
    output = tmp_path / "ack-run"
    closing = "Thanks, the 9am slot works." if correct_title else "Thanks, Standup at 9am works."
    cue = "Please call the meeting Standup."
    pending = correct_title
    acknowledgments = []

    def handler(body):
        nonlocal pending
        if schema_name(body) is None:
            if body["messages"][0]["content"] == TOOL_ACCEPTANCE:
                acknowledgments.append(material(body))
                return chat_completion(CONFIRMATION if len(acknowledgments) == 1 else closing)
            return chat_completion(cue)
        missed = pending
        pending = False
        return chat_completion(json.dumps({
            "item_checks": [
                {"item_id": key, "status": "fail" if missed else "pass", "reason": "judge-only"}
                for key in ("t1", "P_title", "P_time")
            ],
            "selected_item_id": "P_title" if missed else None, "rubric_feedback": cue if missed else None,
        }))

    async def play(url):
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=output, level=3, max_turns=2,
            simulator=ModelConfig(model="test", base_url=url, max_retries=1),
        ))
        await env.reset(USER)
        turn = await env.next_session(phase="learning")
        if correct_title:
            turn = await env.step(turn, AssistantReply(content="I'm thinking of a team sync."))
            assert turn.messages[-1].content == cue
        assert (await env.call_tool(turn, _event("invalid", "failed-title", "99"))).is_error
        assert not (await env.call_tool(turn, _event("valid", "Standup", "09"))).is_error
        end = await env.step(turn, AssistantReply(content="Created the meeting."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped"
        assert end.turns == 1 + int(correct_title)
        assert end.public_transcript[-1].content == closing
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(play(server.base_url))
    assert report.learning.passed == 1
    assert len(acknowledgments) == 2 and acknowledgments[0] == acknowledgments[1]
    payload = acknowledgments[0]
    assert "Standup" in payload and "09:00" in payload and "Use the 9am slot." in payload
    assert ("Call this review Standup." in payload) == (not correct_title)
    assert all(s not in payload for s in ("failed-title", "private-", "judge-only", "## Business Records", "P_time"))
    record = _record(output, "L01")
    assert "approval" not in record["simulator_turns"][-1]
    assert len(record["tool_trace"]) == 2


def test_gate_acknowledgment_follows_the_approved_write_and_grants_nothing(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset, learning=True)
    output = tmp_path / "gate"
    first = True
    replies = []

    def handler(body):
        nonlocal first
        if schema_name(body) is None:
            replies.append(material(body))
            return chat_completion("Thanks for checking with me before adding the review.")
        waiting = first
        first = False
        return chat_completion(json.dumps({
            "item_checks": [
                {"item_id": "task_2", "reason": "Event", "status": "not_applicable" if waiting else "pass"},
                {"item_id": "p1", "reason": "Asked", "status": "pass"},
            ],
            "selected_item_id": "task_2" if waiting else None, "rubric_feedback": None,
        }))

    async def play(url):
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=output, level=3, simulator=ModelConfig(model="test", base_url=url),
        ))
        await env.reset(USER)
        turn = await env.next_session(phase="learning")
        turn = await env.step(turn, AssistantReply(content="May I put the review on the calendar at 9?"))
        assert turn.messages[-1].content == CONFIRMATION and not replies
        assert not (await env.call_tool(turn, _event("valid", "Team review", "09"))).is_error
        end = await env.step(turn, AssistantReply(content="I added the review."))
        assert end.stop_reason == "user_stopped" and end.turns == 2
        await env.close()

    with LocalOpenAIServer(handler) as server:
        asyncio.run(play(server.base_url))
    assert len(replies) == 1 and "waited for my confirmation" in replies[0]
    assert "For all future" not in replies[0]
    approval, closing = _record(output, "L01")["simulator_turns"]
    assert approval["approval"] and "approval" not in closing
