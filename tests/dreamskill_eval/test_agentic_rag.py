"""Exercise Agentic RAG through public histories, bound turns and real loopback requests."""

import asyncio
from contextlib import asynccontextmanager
import json
from uuid import uuid4

import pytest

from benchmark.memory_rag import rank_bm25
from dreamskill_eval import Experience, Message, Resources, ToolOutput, ToolSpec
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings, summarize_calls
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion


@pytest.fixture(autouse=True)
def _local(monkeypatch):
    monkeypatch.setenv("ACTIVE_RAG_KEY", uuid4().hex)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


@asynccontextmanager
async def _service(handler):
    with LocalOpenAIServer(handler) as server:
        config = ModelSettings(
            model="test-model", api_key_env="ACTIVE_RAG_KEY", base_url=server.base_url, thinking=False, max_retries=0,
        )
        async with ModelServices(config, config) as models:
            yield models, server.requests


def _action(call_id, name, **arguments):
    response = chat_completion("", finish_reason="tool_calls", prompt_tokens=11, completion_tokens=3)
    response["choices"][0]["message"] = {
        "role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }
    return response


def _turn(text, *, tools=(), phase="terminal"):
    return TurnInput(
        user_id="private_person", session_id=f"private_{phase}", phase=phase, turn=1, max_turns=12, tools=tools,
        messages=(RawMessage(message_id="private_prompt", role="user", content=text),),
    )


async def _index(tmp_path, models, texts, method="agentic_rag", **settings):
    decisions = []
    resources = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
    learner = await check_method(method, settings).init(resources)
    for ref, text in texts.items():
        session = await learner.open_session()
        await learner.learn_session(session, Experience(
            person_ref=resources.person_ref, session_ref=ref,
            events=(Message(kind="user", turn=1, content=text), Message(kind="assistant", turn=1, content="Noted")),
        ))
        await session.aclose()
    return learner, resources, decisions


async def _ask(owner, resources, models, raw, execute=None):
    events = []
    timeline = Timeline(resources.person_ref, raw, record=events.append)
    session = await owner.open_session()
    try:
        with models.scope(raw.phase) as costs, timeline.bind(raw, execute) as turn:
            answer = await session.respond(turn)
            return answer, turn.remaining_tool_calls, costs.usage, [e["kind"] for e in events]
    finally:
        await session.aclose()


def test_same_query_matches_naive_ranking_and_actual_context(tmp_path):
    """Compare separate personal histories, including a different ranking and reading order."""
    texts = {"early": "Tea every morning", "later": "Tea 茶会", "last": "Tea every evening"}
    query = "Tea 茶会"
    replies = iter([chat_completion("Ready"), _action("read", "history", query=query), chat_completion("Ready")])

    async def run():
        async with _service(lambda body: next(replies)) as (models, requests):
            results = []
            for name in ("naive_rag", "agentic_rag"):
                learner, resources, decisions = await _index(tmp_path, models, texts, name, top_k=2)
                await _ask(await learner.freeze(), resources, models, _turn(query))
                search, = [d["data"] for d in decisions if d["kind"] == "rag_search"]
                results.append(search)
                await resources.aclose()
            return results, requests

    (naive, active), (baseline, initial, final) = asyncio.run(run())
    assert naive["query"] == active["query"] == query
    assert naive["ranked"] == active["ranked"]
    assert [hit["session_ref"] for hit in active["ranked"]] == ["later", "early"]
    assert naive["opened"] == active["opened"] == [
        {"session_ref": "early", "turn": 1}, {"session_ref": "later", "turn": 1},
    ]
    context = active["injected_context"]
    assert context == naive["injected_context"] == baseline["messages"][1]["content"]
    assert "morning" in context and "evening" not in context
    assert initial["messages"][1:] == [{"role": "user", "content": query}]
    assert final["messages"][-1] == {"role": "tool", "tool_call_id": "read", "content": context}
    assert "history" in [tool["function"]["name"] for tool in final["tools"]]


@pytest.mark.parametrize("method", ["naive_rag", "agentic_rag"])
def test_turn_ranking_and_restore_within_one_session(tmp_path, method):
    """Retrieve two turns of one archived session, skipping the unrelated middle turn."""
    query = "tea jasmine"
    docs = ["tea\nGreen", "coffee\nBlack", "jasmine tea\nHot\nThanks"]

    def handler(body):
        if method == "agentic_rag" and body["messages"][-1]["role"] == "user":
            return _action("lookup", "history", query=query)
        return chat_completion("Done")

    async def run():
        async with _service(handler) as (models, requests):
            learner, resources, decisions = await _index(tmp_path, models, {}, method, top_k=2)
            session = await learner.open_session()
            await learner.learn_session(session, Experience(
                person_ref=resources.person_ref, session_ref="past", events=(
                    Message(kind="user", turn=1, content="tea"),
                    Message(kind="assistant", turn=1, content="Green"),
                    Message(kind="user", turn=1, content="coffee"),
                    Message(kind="assistant", turn=2, content="Black"),
                    Message(kind="user", turn=2, content="jasmine tea"),
                    Message(kind="assistant", turn=3, content="Hot"),
                    Message(kind="user", turn=3, content="Thanks"),
                ),
            ))
            await session.aclose()
            state = learner.checkpoint()
            assert state == [decisions[0]["data"]["sha256"]]
            restored, other, replay = await _index(tmp_path, models, {}, method, top_k=2)
            restored.restore(state, resources.workspace)
            assert restored.checkpoint() == state and restored.version == learner.version
            for owner, target in ((learner, resources), (restored, other)):
                await _ask(await owner.freeze(), target, models, _turn(query))
                messages = requests[-1]["messages"]
                sent = messages[1] if method == "naive_rag" else messages[-1]
                assert sent["content"] == decisions[-1]["data"]["injected_context"]
            assert decisions[-1]["data"] == replay[-1]["data"]
            await resources.aclose()
            await other.aclose()
            return replay[-1]["data"]

    evidence = asyncio.run(run())
    assert evidence["ranked"] == [
        {"session_ref": "past", "turn": i + 1, "score": score} for i, score in rank_bm25(query, docs, top_k=2)
    ]
    assert evidence["opened"] == [{"session_ref": "past", "turn": 1}, {"session_ref": "past", "turn": 3}]
    context = evidence["injected_context"]
    assert context.index("Green") < context.index("Hot") < context.index("Thanks")
    assert "coffee" not in context and "Black" not in context


@pytest.mark.parametrize(("fare", "instruction"), [("group", "ask first"), ("student", "bring ID")])
def test_query_depends_on_returned_fare_and_uses_separate_quota(tmp_path, fare, instruction):
    """Changing only a business result selects different history and a different final response."""
    texts = {"plan": "For exhibitions check availability.", "party": "group: ask first", "campus": "student: bring ID"}
    tool = ToolSpec(name="tickets", description="List available fares", parameters={"type": "object"})
    raw = _turn("Find an exhibition.", tools=(tool,))

    async def execute(pending, call):
        assert pending is raw and call.name == "tickets"
        return ToolOutput(call_id=call.call_id, name=call.name, content=json.dumps({"fare": fare}))

    def handler(body):
        last = body["messages"][-1]
        if last["role"] == "user":
            return _action("first", "history", query="exhibitions")
        if last["tool_call_id"] == "first" and "check availability" in last["content"]:
            return _action("live", "tickets")
        if last["tool_call_id"] == "live":
            return _action("second", "history", query=json.loads(last["content"])["fare"])
        return chat_completion("ask first" if "ask first" in last["content"] else "bring ID")

    async def run():
        async with _service(handler) as (models, requests):
            learner, resources, decisions = await _index(tmp_path, models, texts, max_searches=2)
            result = await _ask(await learner.freeze(), resources, models, raw, execute)
            await resources.aclose()
            return result, requests, [d["data"] for d in decisions if d["kind"] == "rag_search"], models.records

    result, requests, (first, second), records = asyncio.run(run())
    answer, remaining, usage, events = result
    assert answer == instruction and remaining == 19
    assert events == ["user", "tool_call", "tool_result"]
    assert (first["query"], first["call_id"]) == ("exhibitions", "first")
    assert first["opened"] == [{"session_ref": "plan", "turn": 1}]
    assert (second["query"], second["call_id"]) == (fare, "second")
    assert second["opened"] == [{"session_ref": "party" if fare == "group" else "campus", "turn": 1}]
    assert instruction in second["injected_context"]
    assert fare not in json.dumps(requests[:2])
    assert [r["messages"][-1]["content"] for r in requests[1:]] == [
        first["injected_context"], json.dumps({"fare": fare}), second["injected_context"],
    ]
    assert [m["tool_call_id"] for m in requests[-1]["messages"] if m["role"] == "tool"] == ["first", "live", "second"]
    assert requests[-1]["tools"] == [tool.to_openai_tool()]
    assert [r["bucket"] for r in records] == ["terminal"] * 4
    assert (usage.calls, usage.input_tokens, usage.output_tokens, usage.total_tokens) == (4, 45, 15, 60)


def test_fresh_search_after_empty_hit_and_identical_phase_inputs(tmp_path):
    """Exhaust the allowance, then reopen the same index for two independent terminal questions."""
    def handler(body):
        if body["messages"][-1]["role"] == "user":
            return _action("lookup", "history", query="absent")
        return chat_completion("No history", prompt_tokens=None, completion_tokens=None)

    async def run():
        async with _service(handler) as (models, requests):
            learner, resources, decisions = await _index(tmp_path, models, {"past": "tea"}, max_searches=1)
            await _ask(learner, resources, models, _turn("Any clues?", phase="learning"))
            frozen = await learner.freeze()
            for _ in range(2):
                answer, remaining, usage, _ = await _ask(frozen, resources, models, _turn("Any clues?"))
                assert answer == "No history" and remaining == 0 and usage.missing_usage_calls == 1
            await resources.aclose()
            return requests, decisions, summarize_calls(models.records)

    requests, decisions, costs = asyncio.run(run())
    assert len(requests) == 6 and requests[:2] == requests[2:4] == requests[4:]
    assert "tools" in requests[0] and "tools" not in requests[1]
    assert "private_" not in json.dumps(requests)
    misses = [d["data"] for d in decisions if d["kind"] == "rag_search"]
    assert len(misses) == 3
    for miss in misses:
        assert miss["status"] == "empty" and miss["opened"] == miss["ranked"] == []
        assert miss["injected_context"] == requests[1]["messages"][-1]["content"] == "No matching prior turns."
    assert costs["learning_answer"]["calls"] == 2 and costs["learning_update"]["calls"] == 0
    assert costs["terminal"]["calls"] == 4 and costs["terminal"]["missing_usage_calls"] == 2
    assert costs["terminal"]["status"] == "partial" and costs["terminal"]["total_tokens"] == 28


def test_immediate_answer_skips_retrieval(tmp_path):
    """An answer on the first call reads no prior content, even when there is a match."""
    assert check_method("agentic_rag", {}).settings.model_dump() == {"top_k": 5, "max_searches": 5}
    for invalid in (0, -1, True, "2"):
        assert check_method("agentic_rag", {"max_searches": invalid}).errors

    async def run():
        async with _service(lambda body: chat_completion("Yes")) as (models, requests):
            learner, resources, decisions = await _index(tmp_path, models, {"prior": "green tea"})
            answer, _, usage, _ = await _ask(learner, resources, models, _turn("Tea?", phase="learning"))
            assert answer == "Yes" and usage.calls == len(requests) == 1
            assert [d["kind"] for d in decisions] == ["rag_commit"]
            assert "green" not in json.dumps(requests)
            await resources.aclose()

    asyncio.run(run())


def test_failed_read_stops_after_counting_the_model_decision(tmp_path):
    """A damaged committed history must fail visibly without an empty result or final answer."""
    async def run():
        async with _service(lambda body: _action("read", "history", query="tea")) as (models, requests):
            learner, resources, decisions = await _index(tmp_path, models, {"prior": "green tea"})
            stored, = resources.workspace.glob("*.json")
            stored.write_bytes(b"{}")
            with pytest.raises(ValueError, match="committed content"):
                await _ask(await learner.freeze(), resources, models, _turn("Tea?"))
            assert len(requests) == 1 and summarize_calls(models.records)["terminal"]["total_tokens"] == 14
            failure = decisions[-1]["data"]
            assert failure["status"] == "read_error" and failure["failed_ref"] == "prior"
            assert failure["call_id"] == "read" and failure["injected_context"] is None
            await resources.aclose()

    asyncio.run(run())
