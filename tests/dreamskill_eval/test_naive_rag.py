"""Check the built-in method against the baseline and real tool-enabled HTTP requests."""

import asyncio
import json
from uuid import uuid4

import pytest
import yaml

from tests.eval import helpers as wire
from benchmark.memory_rag import rank_bm25
from dreamskill_eval import Experiment, Experience, Message, Resources
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion
from tests.eval.test_l3_env_and_scoring import USER, _lookup_request, _tool_completion, _two_turn_simulator, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


@pytest.fixture(autouse=True)
def _local(monkeypatch):
    monkeypatch.setenv("RAG_TEST_KEY", uuid4().hex)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


async def _ask(owner, resources, models, query):
    raw = TurnInput(
        user_id="private_user", session_id="private_T01", phase="terminal", turn=1, max_turns=5,
        messages=(RawMessage(message_id="private:msg", role="user", content=query),),
    )
    timeline = Timeline(resources.person_ref, raw, record=lambda event: None)
    session = await owner.open_session()
    try:
        with models.scope("terminal"), timeline.bind(raw, None) as turn:
            assert await session.respond(turn) == "Done"
    finally:
        await session.aclose()


def test_multilingual_scores_ties_personal_snapshots_and_read_failure(tmp_path):
    """Compare exact scores and the sent chronological context for two independent indexes."""
    texts = [
        "tea tasting 北京花茶", "tea tasting 北京红茶", "tea tasting 茶会",
        "tea tasting 茶会", "tea tasting ชาเขียว", "tea tasting 차모임", "tea tasting 東京カフェ",
    ]
    queries = ["TEA tea 北京红茶", "ชาเขียว", "차모임", "東京カフェ", "茶会", "absent"]
    assert check_method("naive_rag", {}).settings.top_k == 5
    for invalid in (0, -1, True, "5"):
        assert check_method("naive_rag", {"top_k": invalid}).errors

    async def run(server):
        config = ModelSettings(
            model="test-model", api_key_env="RAG_TEST_KEY", base_url=server.base_url, thinking=False, max_retries=0,
        )
        async with ModelServices(config, config) as models:
            decisions = []
            resources = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
            learner = await check_method("naive_rag", {}).init(resources)
            for i, text in enumerate(texts):
                session = await learner.open_session()
                history = Experience(person_ref=resources.person_ref, session_ref=f"source-{i}", events=(
                    Message(kind="user", content=text, turn=1),
                    Message(kind="assistant", content="Noted", turn=1),
                ))
                receipt = await learner.learn_session(session, history)
                assert receipt.decision == "commit" and receipt.evidence == (decisions[-1]["ref"],)
                await session.aclose()
            frozen = await learner.freeze()
            assert frozen.version == learner.version == receipt.version
            with pytest.raises(RuntimeError, match="freeze"):
                await learner.learn_session(session, history)
            docs = [text + "\nNoted" for text in texts]
            for query in [*queries, queries[0]]:
                await _ask(frozen, resources, models, query)
                evidence = decisions[-1]["data"]
                ranked = rank_bm25(query, docs, top_k=5)
                assert evidence["ranked"] == [
                    {"session_ref": f"source-{i}", "turn": 1, "score": score} for i, score in ranked
                ]
                assert evidence["opened"] == [{"session_ref": f"source-{i}", "turn": 1} for i, _ in sorted(ranked)]
                messages = server.requests[-1]["messages"]
                if ranked:
                    assert evidence["status"] == "hit"
                    assert messages[1] == {"role": "system", "content": evidence["injected_context"]}
                    context = messages[1]["content"]
                    positions = [context.index(f"[Prior Session source-{i}, Turn 1]") for i, _ in sorted(ranked)]
                    assert positions == sorted(positions)
                else:
                    assert evidence["status"] == "empty" and evidence["injected_context"] == ""
                    assert len(messages) == 2
            assert server.requests[0] == server.requests[-1]
            assert len(decisions[-1]["data"]["ranked"]) == 5
            assert decisions[-1]["data"]["ranked"][0]["session_ref"] == "source-1"
            assert "private" not in json.dumps(server.requests)

            other = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
            separate = await check_method("naive_rag", {"top_k": 1}).init(other)
            for i in range(2):
                other_session = await separate.open_session()
                await separate.learn_session(other_session, Experience(
                    person_ref=other.person_ref, session_ref=f"other-{i}", events=(
                        Message(kind="user", content="tea", turn=1),
                        Message(kind="assistant", content="Other preference", turn=1),
                    ),
                ))
                await other_session.aclose()
            await _ask(await separate.freeze(), other, models, queries[0])
            assert decisions[-1]["data"]["opened"] == [{"session_ref": "other-0", "turn": 1}]
            assert "source-" not in server.requests[-1]["messages"][1]["content"]
            await other.aclose()

            count = len(server.requests)
            damaged = resources.workspace / (decisions[1]["data"]["sha256"] + ".json")
            damaged.write_bytes(b"{}")
            with pytest.raises(ValueError, match="committed content"):
                await _ask(frozen, resources, models, queries[0])
            assert len(server.requests) == count
            failure = decisions[-1]["data"]
            assert failure["status"] == "read_error" and failure["failed_ref"] == "source-1"
            assert failure["failed_turn"] == 1
            assert failure["injected_context"] is None
            await resources.aclose()

    with LocalOpenAIServer(lambda body: chat_completion("Done")) as server:
        asyncio.run(run(server))


@pytest.mark.parametrize(("query", "hit"), [("get_current_day", 1), ("weekday", 2)])
def test_once_per_visible_reply_with_two_business_rounds(tmp_path, l3_dataset, query, hit):
    """Use real AgentDojo results, a correction and closing feedback through Experiment.run."""
    (tmp_path / "L3").symlink_to(l3_dataset, target_is_directory=True)
    path = l3_dataset / "public" / f"{USER}.json"
    public = json.loads(path.read_text())
    public["terminal_sessions"][0]["initial_prompt"] = query
    path.write_text(json.dumps(public))
    first = public["learning_sessions"][0]["initial_prompt"]
    correction = "Please specify the weekday."
    replies = iter([
        _tool_completion([_lookup_request(call_id, args)], stream=False)
        for call_id, args in (("bad", '{"unexpected":true}'), ("good", "{}"))
    ] + [chat_completion("Date checked"), chat_completion("Wednesday"), chat_completion("It was Wednesday")])

    def handler(body):
        if "response_format" not in body and not wire.is_user_request(body):
            return next(replies)
        if wire.schema_name(body) is None:
            payload = wire.material(body)
            if wire.reply_goal(payload) != wire.ACKNOWLEDGEMENT:
                return chat_completion(correction)
        return _two_turn_simulator(body)

    with LocalOpenAIServer(handler) as server:
        endpoint = {
            "model": "test-model", "thinking": False, "base_url": server.base_url,
            "api_key_env": "RAG_TEST_KEY", "max_retries": 0,
        }
        config = tmp_path / "case.yaml"
        config.write_text(yaml.safe_dump({
            "dataset": "fixture", "dataset_dir": ".", "output_dir": "runs",
            "methods": {"naive_rag": {"top_k": 1}}, "models": {"method": endpoint, "simulator": dict(endpoint)},
        }))
        result = asyncio.run(Experiment.load(config).run())
    assert result.ok, result.trajectories
    row, = result.trajectories
    requests = [body["messages"] for body in server.requests if "response_format" not in body and not wire.is_user_request(body)]
    assert len(requests) == 5
    assert requests[1][-1]["content"].startswith("Error:")
    assert requests[2][-1] == {"role": "tool", "tool_call_id": "good", "content": "2026-12-02"}
    decisions = (result.run_dir / row["directory"] / "decisions.jsonl").read_text().splitlines()
    rows = [json.loads(line)["data"] for line in decisions]
    assert [d["kind"] for d in rows] == ["rag_search", "rag_search", "rag_commit", "rag_search"]
    start, edit, commit, final = [d["data"] for d in rows]
    assert start["query"] == first and edit["query"] == first + "\n" + correction
    assert start["status"] == edit["status"] == "empty"
    assert commit["turns"] == [1, 2]
    assert final["opened"] == [{"session_ref": commit["session_ref"], "turn": hit}]
    assert final["version"] == row["frozen_version"] == commit["version"]
    context = final["injected_context"]
    assert requests[-1][1] == {"role": "system", "content": context}
    turns = {
        1: [first, '"call_id": "bad"', '"is_error": true', '"call_id": "good"', "2026-12-02", "Date checked"],
        2: [correction, "Wednesday", "Thanks, that works for me."],
    }
    parts = turns[hit]
    assert [context.index(part) for part in parts] == sorted(context.index(part) for part in parts)
    assert all(context.count(part) == 1 for part in parts)
    for number, other in turns.items():
        if number != hit:
            assert all(part not in context for part in other)
    assert all(term not in context for term in ("L01", "T01", "Complete the request.", "rubric"))
