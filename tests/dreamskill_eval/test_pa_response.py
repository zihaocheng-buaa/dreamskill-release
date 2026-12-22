"""Verify actual assistant requests, business actions, and retrieval over loopback HTTP."""

import asyncio
from contextlib import asynccontextmanager
import json

import pytest

from dreamskill_eval import Resources, SearchTool, ToolOutput, ToolSpec, respond, system_prompt
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import InvalidOutput, ModelCallError, ModelServices, ModelSettings, summarize_calls
from dreamskill_eval.projection import Timeline
from eval import Message, SessionEnd, TurnInput
from eval._tool_session import MalformedToolCall
from tests.eval.helpers import LocalOpenAIServer, chat_completion


_LOOKUP = ToolSpec(name="order", description="Read order", parameters={"type": "object"})
_SEARCH = ToolSpec(name="history", description="Search previous sessions", parameters={
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
})


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setenv("PA_LOCAL_KEY", "synthetic-test-secret")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


def _turn(sid="private_consultant_L08", phase="learning", text="Check order B_T04"):
    return TurnInput(
        user_id="private_consultant", session_id=sid, phase=phase, turn=1, max_turns=12, tools=(_LOOKUP,),
        messages=(Message(message_id=f"{sid}:u0", role="user", content=text),),
    )


def _call(key, name="order", arguments='{"id":"B_T04"}'):
    return {"id": key, "type": "function", "function": {"name": name, "arguments": arguments}}


def _tools(*calls):
    reply = chat_completion("", finish_reason="tool_calls")
    reply["choices"][0]["message"] = {
        "role": "assistant", "content": "internal draft", "tool_calls": list(calls),
    }
    return reply


@asynccontextmanager
async def _service(responses, *, retries=0):
    replies = iter(responses)
    with LocalOpenAIServer(lambda body: next(replies, (400, {"error": "unexpected request"}))) as server:
        config = ModelSettings(
            model="test-model", base_url=server.base_url, api_key_env="PA_LOCAL_KEY",
            max_retries=retries, thinking=False,
        )
        async with ModelServices(config, config) as models:
            yield models, server.requests


def test_empty_answer_retries_only_the_generation_after_a_tool():
    proposal = _tools(_call("one"))
    proposal["choices"][0]["message"]["content"] = None
    responses = [proposal, chat_completion(""), chat_completion("Done")]
    raw = _turn()
    actions = []

    async def execute(pending, call):
        actions.append(call.call_id)
        return ToolOutput(call_id=call.call_id, name=call.name, content="Order confirmed")

    async def run():
        async with _service(responses, retries=1) as (models, requests):
            timeline = Timeline("person", raw, record=lambda event: None)
            with timeline.bind(raw, execute) as turn, models.scope("learning"):
                assert await respond(turn, models.method) == "Done"
                assert turn.remaining_tool_calls == 19
            assert actions == ["one"]
            assert len(requests) == 3 and requests[1] == requests[2]
            assert requests[2]["messages"][-1]["content"] == "Order confirmed"
            return models.records

    calls = asyncio.run(run())
    assert [r["status"] for r in calls] == ["succeeded", "failed", "succeeded"]
    assert calls[1]["call_id"] == calls[2]["call_id"] != calls[0]["call_id"]
    assert [r["attempt"] for r in calls] == [1, 1, 2]
    costs = summarize_calls(calls)["learning_answer"]
    assert costs["calls"] == 3 and costs["total_tokens"] == 54
    assert costs["first_attempt_failures"] == costs["recovered"] == 1
    assert costs["first_attempt_failure_rate"] == 0.5 and costs["recovery_rate"] == 1
    assert costs["final_failures"] == 0


@pytest.mark.parametrize("kind", ["refusal", "missing_content"])
def test_refusal_and_malformed_message_do_not_retry_as_empty_answers(kind):
    reply = chat_completion("")
    message = reply["choices"][0]["message"]
    if kind == "refusal":
        message["refusal"] = "Declined"
    else:
        del message["content"]

    async def run():
        async with _service([reply, chat_completion("extra")], retries=1) as (models, requests):
            with models.scope("terminal"), pytest.raises(ModelCallError):
                await models.method.complete("answer", [{"role": "user", "content": "Reply"}])
            assert len(requests) == 1 and models.records[0]["status"] == "failed"

    asyncio.run(run())


def test_null_and_blank_stop_share_one_retry_budget():
    empty = chat_completion("")
    empty["choices"][0]["message"]["content"] = None

    async def run():
        async with _service([empty, chat_completion("  \n"), chat_completion("extra")], retries=1) as (models, requests):
            with models.scope("terminal"), pytest.raises(InvalidOutput, match="nonempty"):
                await models.method.complete("answer", [{"role": "user", "content": "Reply"}])
            assert len(requests) == 2
            return models.records

    calls = asyncio.run(run())
    assert [r["status"] for r in calls] == ["failed", "failed"]
    costs = summarize_calls(calls)
    assert costs["terminal"]["final_failures"] == 1
    assert costs["terminal"]["recovery_rate"] == 0
    assert costs["learning_answer"]["first_attempt_failure_rate"] is None
    assert costs["learning_answer"]["recovery_rate"] is None


def test_current_session_keeps_real_tool_order_and_restarts_without_prior_events(tmp_path):
    responses = [
        _tools(_call("bad", arguments="{}"), _call("good")), chat_completion("Draft"),
        chat_completion("Revised"), chat_completion("Fresh"), chat_completion("Fresh"),
    ]
    events, decisions = [], []

    async def execute(raw, call):
        assert raw is initial
        if not call.arguments:
            return ToolOutput(call_id=call.call_id, name=call.name, content="missing id", is_error=True)
        return ToolOutput(call_id=call.call_id, name=call.name, content="order B_T04 ready")

    async def run():
        async with _service(responses) as (models, requests):
            resources = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
            learner = await check_method("current_session", {}).init(resources)
            session = await learner.open_session()
            timeline = Timeline(resources.person_ref, initial, record=events.append)
            with timeline.bind(initial, execute) as turn, models.scope("learning"):
                draft = await session.respond(turn)
                assert turn.remaining_tool_calls == 18
            second = initial.model_copy(update={"turn": 2, "messages": (
                *initial.messages, Message(message_id="private:a0", role="assistant", content=draft),
                Message(message_id="private:u1", role="user", content="Specify the id"),
            )})
            await session.learn_turn(timeline.advance(second))
            with timeline.bind(second, execute) as turn, models.scope("learning"):
                final = await session.respond(turn)
            assert draft == "Draft" and final == "Revised"
            end = SessionEnd(
                user_id=initial.user_id, session_id=initial.session_id, phase="learning", turns=2,
                max_turns=12, stop_reason="user_stopped", public_transcript=(
                    *second.messages, Message(message_id="private:a1", role="assistant", content=final),
                    Message(message_id="private:u2", role="user", content="Looks good"),
                ),
            )
            await session.learn_turn(timeline.advance(end))
            experience = timeline.experience()
            receipt = await learner.learn_session(session, experience)
            assert receipt.decision == "unchanged"
            await session.aclose()
            frozen = await learner.freeze()
            assert frozen.version == learner.version == receipt.version

            for sid in ("private_T01", "private_T02"):
                fresh = await frozen.open_session()
                raw = _turn(sid, "terminal", text="New order")
                current = Timeline(resources.person_ref, raw, record=events.append)
                with current.bind(raw, execute) as turn, models.scope("terminal"):
                    assert await fresh.respond(turn) == "Fresh"
                await fresh.aclose()
            await resources.aclose()
            assert [r["bucket"] for r in models.records] == ["learning_answer"] * 3 + ["terminal"] * 2
            return requests, experience

    initial = _turn()
    requests, history = asyncio.run(run())
    assert requests[0]["tools"] == [_LOOKUP.to_openai_tool()]
    assert requests[0]["messages"] == [
        {"role": "system", "content": system_prompt(has_tools=True, remaining_tool_calls=20)},
        {"role": "user", "content": "Check order B_T04"},
    ]
    assert requests[1]["messages"][-2:] == [
        {"role": "tool", "tool_call_id": "bad", "content": "Error: missing id"},
        {"role": "tool", "tool_call_id": "good", "content": "order B_T04 ready"},
    ]
    replay = requests[2]["messages"]
    assert requests[1]["messages"][0]["content"].endswith("calls left this turn: 18.")
    assert replay[0] == requests[0]["messages"][0]
    assert [m["role"] for m in replay] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user",
    ]
    for i in (2, 4):
        assert replay[i]["tool_calls"][0]["id"] == replay[i + 1]["tool_call_id"]
    assert replay[-2:] == [
        {"role": "assistant", "content": "Draft"}, {"role": "user", "content": "Specify the id"},
    ]
    assert "internal draft" not in json.dumps(replay)
    assert "internal draft" not in history.model_dump_json()
    assert decisions[1]["data"]["events"] == [e.ref for e in history.events[:7]]
    assert requests[3] == requests[4]
    assert requests[3]["messages"][1:] == [{"role": "user", "content": "New order"}]
    assert "private" not in json.dumps([requests, decisions])
    assert len({row["session_ref"] for row in events}) == 3


def test_malformed_calls_and_backend_errors_share_one_business_budget():
    calls = [_call("invalid", arguments="not JSON"), *[_call(f"call{i}") for i in range(20)]]
    responses = [_tools(*calls), chat_completion("The lookup failed")]
    raw = _turn()
    events, performed = [], []

    async def execute(pending, call):
        if isinstance(call, MalformedToolCall):
            assert call.raw_arguments == "not JSON" and call.call_id == "invalid"
            return ToolOutput(call_id=call.call_id, name=call.name, content=call.error, is_error=True)
        performed.append(call.call_id)
        return ToolOutput(call_id=call.call_id, name=call.name, content="rejected", is_error=True)

    async def run():
        async with _service(responses) as (models, requests):
            timeline = Timeline("p", raw, record=events.append)
            with timeline.bind(raw, execute) as turn, models.scope("learning"):
                assert await respond(turn, models.method) == "The lookup failed"
                assert turn.remaining_tool_calls == 0
            return requests

    first, final = asyncio.run(run())
    assert first["tool_choice"] == "auto"
    assert performed == [f"call{i}" for i in range(19)]
    assert "tools" not in final
    assert "No task tool calls remain" in final["messages"][0]["content"]
    assert len(events) == 1 + 2 * 20
    assert [row["call_index"] for row in events[1:]] == [i for i in range(1, 21) for _ in range(2)]
    messages = final["messages"][-21:]
    assert [row["tool_call_id"] for row in messages] == [call["id"] for call in calls]
    assert "invalid JSON" in messages[0]["content"]
    assert messages[-2]["content"] == "Error: rejected"
    assert "budget exceeded" in messages[-1]["content"]


def test_interleaved_active_search_uses_observed_results_and_separate_limit():
    responses = [
        _tools(_call("a", "history", '{"query":"ticket"}')),
        _tools(_call("b")),
        _tools(_call("c", "history", '{"query":"group fare"}')),
        chat_completion("Please confirm"),
    ]
    raw = _turn()
    events, actions = [], []
    context = [{"role": "system", "content": "Use metric units."}]

    async def execute(pending, call):
        actions.append(call.name)
        return ToolOutput(call_id=call.call_id, name=call.name, content="group fare")

    async def history(call):
        actions.append(call.arguments["query"])
        return ToolOutput(call_id=call.call_id, name=call.name, content=f"found {call.arguments['query']}")

    async def run():
        async with _service(responses) as (models, requests):
            timeline = Timeline("p", raw, record=events.append)
            with timeline.bind(raw, execute) as turn, models.scope("terminal"):
                answer = await respond(
                    turn, models.method, extra_messages=context,
                    search=SearchTool(spec=_SEARCH, execute=history, limit=2),
                )
                assert answer == "Please confirm" and turn.remaining_tool_calls == 19
            assert len(models.records) == 4
            return requests

    requests = asyncio.run(run())
    assert actions == ["ticket", "order", "group fare"]
    assert [row["kind"] for row in events] == ["user", "tool_call", "tool_result"]
    assert [body["messages"][-1]["content"] for body in requests[1:]] == [
        "found ticket", "group fare", "found group fare",
    ]
    assert all(body["messages"][1:2] == context for body in requests)
    assert requests[0]["tools"] == [_LOOKUP.to_openai_tool(), _SEARCH.to_openai_tool()]
    assert requests[-1]["tools"] == [_LOOKUP.to_openai_tool()]


def test_history_budget_recomputed_for_actual_tool_responses():
    responses = [_tools(_call("a")), chat_completion("updated")]
    raw = _turn()
    contexts = []

    async def execute(pending, call):
        return ToolOutput(call_id=call.call_id, name=call.name, content="A much longer business result")

    def select_history(request):
        assert request.model == "test-model" and request.max_completion_tokens == 12000
        assert request.tools == [_LOOKUP.to_openai_tool()] and request.tool_choice == "auto"
        contexts.append(request.messages[-1])
        request.messages[0].clear()
        request.tools[0]["function"].clear()
        suffix = "latest" if contexts[-1]["role"] == "tool" else "older then latest"
        return [{"role": "user", "content": suffix}]

    async def run():
        async with _service(responses) as (models, requests):
            timeline = Timeline("p", raw, record=lambda row: None)
            with timeline.bind(raw, execute) as turn, models.scope("learning"):
                await respond(turn, models.method, history=select_history)
            return requests

    first, second = asyncio.run(run())
    assert contexts == [first["messages"][-1], second["messages"][-1]]
    assert first["messages"][1]["content"] == "older then latest"
    assert second["messages"][1]["content"] == "latest"
    assert "older" not in json.dumps(second["messages"])
    assert first["messages"][0] == {"role": "system", "content": system_prompt(has_tools=True, remaining_tool_calls=20)}
    assert second["messages"][0] == {"role": "system", "content": system_prompt(has_tools=True, remaining_tool_calls=19)}
    assert first["tools"] == second["tools"] == [_LOOKUP.to_openai_tool()]


def test_text_turn_with_history_search_keeps_the_business_boundary():
    raw = _turn().model_copy(update={"tools": ()})
    responses = [
        _tools(_call("s", "history", '{"query":"units"}')),
        chat_completion("Metric"), chat_completion("No preference"),
    ]

    async def search(call):
        return ToolOutput(call_id=call.call_id, name=call.name, content="Metric units")

    async def run():
        async with _service(responses) as (models, requests):
            for lookup in (SearchTool(spec=_SEARCH, execute=search, limit=1), None):
                timeline = Timeline("p", raw, record=lambda row: None)
                with timeline.bind(raw, None) as turn, models.scope("learning"):
                    assert turn.remaining_tool_calls == 0
                    await respond(turn, models.method, search=lookup)
            return requests

    first, second, baseline = asyncio.run(run())
    prompt = first["messages"][0]["content"]
    assert "history search" in prompt and "No business tools" in prompt
    assert "no external tools are provided" not in prompt
    assert first["tools"] == [_SEARCH.to_openai_tool()]
    assert second["messages"][-1] == {"role": "tool", "tool_call_id": "s", "content": "Metric units"}
    assert "tools" not in second and "tools" not in baseline
    assert baseline["messages"][0]["content"] == system_prompt(has_tools=False)
    assert "no external tools are provided" in baseline["messages"][0]["content"]
