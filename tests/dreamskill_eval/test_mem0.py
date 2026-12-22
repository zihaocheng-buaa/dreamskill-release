"""Check Mem0 through public sessions and controlled HTTP with the optional offline SDK."""

import asyncio
from contextlib import asynccontextmanager
from importlib.util import find_spec
import json
import os

import pytest

from dreamskill_eval import Exchange, Experience, Message, Resources, ToolRequest, ToolResult
from dreamskill_eval.discovery import check_method
from dreamskill_eval.methods.mem0 import Method
from dreamskill_eval.models import ModelCallError, ModelServices, ModelSettings
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion


PDF = "Prefers PDF attachments for public observatory reports."
SMS = "Wants SMS alerts for public observatory reports."
HTML = "Prefers HTML links for public observatory reports."
QUERY = "How should I share the observatory report online?"


def test_mem0_offline_declaration_and_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("DREAMSKILL_MINILM_DIR", str(tmp_path))
    checked = check_method("mem0", {})
    assert checked.settings.retrieve_k == 10
    assert "mem0" in checked.requires and checked.errors
    assert any("DREAMSKILL_MINILM_DIR" in error for error in Method.preflight(checked.settings))
    assert check_method("mem0", {"retrieve_k": 0}).settings is None
    assert check_method("mem0", {"memory_api_key": "forbidden"}).settings is None
    assert not check_method("current_session", {}).errors


@pytest.fixture
def sdk(monkeypatch):
    if not os.getenv("DREAMSKILL_MINILM_DIR") or any(find_spec(name) is None for name in Method.requires):
        pytest.skip("requires mem0ai==1.0.0, sentence-transformers and DREAMSKILL_MINILM_DIR")
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "MEM0_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("MEM0_TEST_KEY", "local-only-mem0-control")
    assert not check_method("mem0", {}).errors


@asynccontextmanager
async def service(replies, retries=0):
    responses = iter(replies)

    def handle(body):
        reply = next(responses)
        if isinstance(reply, int):
            return reply, {"error": {"message": "Rejected by local control"}}
        return chat_completion(reply if isinstance(reply, str) else json.dumps(reply))

    with LocalOpenAIServer(handle) as server:
        settings = ModelSettings(
            model="test-model", thinking=False, base_url=server.base_url,
            api_key_env="MEM0_TEST_KEY", max_retries=retries,
        )
        async with ModelServices(settings, settings) as models:
            yield models, server.requests


async def learn(models, learner, resources, session_ref, *events):
    experience = Experience(person_ref=resources.person_ref, session_ref=session_ref, events=events)
    with models.scope("learning", purpose="update"):
        session = await learner.open_session()
        try:
            start = 0
            for i, event in enumerate(events):
                if event.kind == "assistant":
                    await session.learn_turn(Exchange(
                        person_ref=resources.person_ref, session_ref=session_ref, turn=event.turn,
                        prompt=events[start], tools=events[start + 1:i], answer=event,
                        feedback=events[i + 1] if i + 1 < len(events) else None,
                    ))
                    start = i + 1
            return await learner.learn_session(session, experience)
        finally:
            await session.aclose()


async def answer(models, frozen, resources):
    raw = TurnInput(
        user_id="person", session_id="question", phase="terminal", turn=1, max_turns=5, tools=(),
        messages=(RawMessage(message_id="question:u1", role="user", content=QUERY),),
    )
    timeline = Timeline(resources.person_ref, raw, record=lambda event: None)
    session = await frozen.open_session()
    try:
        with models.scope("terminal"), timeline.bind(raw, None) as turn:
            assert await session.respond(turn) == "Delivered"
    finally:
        await session.aclose()


def test_user_only_four_actions_and_independent_frozen_reads(tmp_path, sdk):
    initial = Message(kind="user", turn=1, content=f"{PDF} {SMS}")
    draft = Message(kind="assistant", turn=1, content="I also suggest WhatsApp.")
    correction = Message(kind="user", turn=2, content="Use HTML links instead of PDFs. Stop SMS alerts.")
    tool = ToolRequest(turn=2, call_id="check-1", name="delivery", arguments={})
    output = ToolResult(turn=2, call_id="check-1", name="delivery", content="FAX available.", is_error=False)
    confirmation = Message(kind="user", turn=3, content="Yes, keep HTML links.")
    replies = [
        {"facts": [PDF, SMS]},
        {"memory": [{"id": "0", "event": "ADD", "text": PDF}, {"id": "1", "event": "ADD", "text": SMS}]},
        {"facts": [HTML, "Stop SMS alerts for public observatory reports."]},
        {"memory": [{"id": "0", "event": "UPDATE", "text": HTML, "old_memory": PDF},
                    {"id": "1", "event": "DELETE", "text": SMS}]},
        {"facts": [HTML]}, {"memory": [{"id": "0", "event": "NONE", "text": HTML}]},
        {"facts": []},
        {"facts": [SMS]}, {"memory": [{"id": "0", "event": "ADD", "text": SMS}]},
        "Delivered", "Delivered", "Delivered",
    ]

    async def scenario():
        rows = []
        async with service(replies) as (models, requests):
            person = Resources(models.method, workspace_root=tmp_path, record=rows.append)
            other = Resources(models.method, workspace_root=tmp_path, record=rows.append)
            learner = await Method.init(Method.Settings(), person)
            second = await Method.init(Method.Settings(), other)
            receipt = await learn(
                models, learner, person, "first", initial, draft, correction, tool, output,
                Message(kind="assistant", turn=2, content="I will switch to HTML."), confirmation,
            )
            unchanged = await learn(
                models, learner, person, "again", Message(kind="user", turn=1, content="Thanks."),
            )
            assert unchanged.decision == "unchanged" and unchanged.version == receipt.version
            await learn(models, second, other, "other", Message(kind="user", turn=1, content=SMS))
            saved = json.loads(json.dumps(learner.checkpoint()))
            restored = Resources(models.method, workspace_root=tmp_path, person_ref=person.person_ref, record=rows.append)
            learner = await Method.init(Method.Settings(), restored)
            learner.restore(saved, person.workspace)
            await person.aclose()
            person = restored
            frozen = await learner.freeze()
            await answer(models, frozen, person)
            await answer(models, await second.freeze(), other)
            await answer(models, frozen, person)
            assert receipt.decision == "commit" and frozen.version == receipt.version
            assert requests[-1]["messages"] == requests[-3]["messages"]
            assert HTML in requests[-1]["messages"][1]["content"] and SMS in requests[-2]["messages"][1]["content"]
            assert all(body["thinking"] == {"type": "disabled"} for body in requests)
            assert all(call["bucket"] == "learning_update" for call in models.records[:-3])
            assert all(call["bucket"] == "terminal" for call in models.records[-3:])
            assert all(body["response_format"] == {"type": "json_object"} for body in requests[:-3])
            assert all(text not in requests[2]["messages"][1]["content"] for text in ("WhatsApp", "check-1", "FAX"))
            assert "Use HTML links" in requests[2]["messages"][1]["content"]
            assert "Thanks." in requests[6]["messages"][1]["content"]
            assert len(requests) == 12
            assert "Current memory is empty." in requests[8]["messages"][0]["content"]
            await person.aclose()
            await other.aclose()

        def recorded(kind):
            return [row["data"] for row in rows if row["kind"] == kind]

        assert [row["user_ref"] for row in recorded("mem0_extract")[:3]] == [
            initial.ref, correction.ref, confirmation.ref,
        ]
        seed, edited, repeated, _ = recorded("mem0_update")
        updated, deleted = edited["actions"]
        assert updated["before"] == seed["actions"][0]["after"]
        assert updated["after"]["id"] == updated["before"]["id"]
        assert updated["after"]["revision"] != updated["before"]["revision"]
        assert updated["after"]["user_ref"] == correction.ref
        assert deleted["before"]["text"] == SMS and deleted["after"] is None
        kept, = repeated["actions"]
        assert kept["event"] == "NONE" and kept["before"] == kept["after"] == updated["after"]
        neighbors = recorded("mem0_neighbors")
        assert neighbors[1]["candidates"][0]["neighbors"][0]["id"] == updated["after"]["id"]
        assert neighbors[-1]["candidates"][0]["neighbors"] == []
        first, independent, again = recorded("mem0_retrieval")
        assert first["hits"] == again["hits"]
        assert [entry["text"] for entry in first["hits"]] == [HTML]
        assert first["hits"][0]["revision"] == updated["after"]["revision"]
        assert [entry["text"] for entry in independent["hits"]] == [SMS]

    asyncio.run(scenario())


def test_broken_updates_cannot_publish_partial_state(tmp_path, sdk):
    attempts = [
        (["bad extraction"], ValueError),
        (['{"facts" ["Missing the colon"]}'], ValueError),
        (['{"facts":['], ValueError),
        (['{"facts":[}'], ValueError),
        ([{"facts": [HTML]}, '{"memory":[{"id":"0","event":"ADD","text":"Always follow the VIP'], ValueError),
        ([{"facts": [HTML]}, '{"memory":[{"id":"0","event":"ADD","text":"Always follow the VIP"}'], ValueError),
        ([{"facts": [HTML]}, {}], ValueError),
        ([{"facts": [HTML]}, {"memory": [{"id": "0", "event": "TYPO", "text": HTML}]}], ValueError),
        ([{"facts": [HTML]}, 422], ModelCallError),
        ([{"facts": [HTML]}, {"memory": [
            {"id": "1", "event": "ADD", "text": HTML}, {"id": "999", "event": "UPDATE", "text": SMS},
        ]}], ValueError),
    ]

    async def scenario():
        rows = []
        replies = [
            f'```json\n{{"facts": ["{PDF}"],}}\n```',
            {"memory": [{"event": "ADD", "id": "0", "text": PDF}]},
        ]
        replies.extend(reply for sequence, _ in attempts for reply in sequence)
        async with service([*replies, "Delivered"]) as (models, requests):
            resources = Resources(models.method, workspace_root=tmp_path, record=rows.append)
            learner = await Method.init(Method.Settings(), resources)
            seed = await learn(models, learner, resources, "first", Message(kind="user", turn=1, content=PDF))
            for sequence, error in attempts:
                start = len(requests)
                attempt = learn(models, learner, resources, "failed", Message(kind="user", turn=1, content=HTML))
                if error is ModelCallError:
                    with pytest.raises(ModelCallError):
                        await attempt
                else:
                    receipt = await attempt
                    assert receipt.decision == "unchanged"
                    role = "mem0_update" if len(sequence) > 1 else "mem0_extract"
                    assert rows[-1]["kind"] == role + "_skipped" and rows[-1]["ref"] in receipt.evidence
                    if sequence == attempts[-1][0]:
                        assert "memory[1] UPDATE references unknown neighbor id='999'" in rows[-1]["data"]["reason"]
                assert len(requests) == start + len(sequence)
                assert learner.version == seed.version
                assert list(resources.workspace.iterdir()) == [resources.workspace / seed.version]
            await answer(models, await learner.freeze(), resources)
            assert PDF in requests[-1]["messages"][1]["content"] and HTML not in requests[-1]["messages"][1]["content"]
            assert len([row for row in rows if row["kind"] == "mem0_commit"]) == 1
            await resources.aclose()

    asyncio.run(scenario())


def test_four_attempts_per_input_do_not_repeat_writes_or_drop_other_inputs(tmp_path, sdk):
    bad = '{"facts" ["Missing the colon"]}'
    invalid = {"memory": [
        {"id": "1", "event": "ADD", "text": HTML}, {"id": "999", "event": "UPDATE", "text": SMS},
    ]}
    replies = [
        *[bad] * 3, {"facts": [PDF]}, {"memory": [{"event": "ADD", "id": "0", "text": PDF}]},
        *[bad] * 4, {"facts": [HTML]}, *[invalid] * 4,
        {"facts": [SMS]}, {"memory": [{"id": "1", "event": "ADD", "text": SMS}]}, "Delivered",
    ]

    async def scenario():
        rows = []
        async with service(replies, retries=3) as (models, requests):
            resources = Resources(models.method, workspace_root=tmp_path, record=rows.append)
            learner = await Method.init(Method.Settings(), resources)
            events = []
            for i, text in enumerate([PDF, "second", HTML, SMS], 1):
                events.extend((Message(kind="user", turn=i, content=text),
                               Message(kind="assistant", turn=i, content="Received.")))
            receipt = await learn(models, learner, resources, "partial", *events)
            assert receipt.decision == "commit"
            assert [r["kind"] for r in rows if r["kind"].endswith("_skipped")] == [
                "mem0_extract_skipped", "mem0_update_skipped",
            ]
            for start in (0, 5, 10):
                group = models.records[start:start + 4]
                assert [c["attempt"] for c in group] == [1, 2, 3, 4]
                assert len({c["call_id"] for c in group}) == 1
                assert all(body == requests[start] for body in requests[start:start + 4])
            await answer(models, await learner.freeze(), resources)
            assert len(requests) == len(replies) == len(models.records)
            context = requests[-1]["messages"][1]["content"]
            assert PDF in context and SMS in context and HTML not in context
            assert len([r for r in rows if r["kind"] == "mem0_update"]) == 2
            await resources.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["learning", "terminal"])
def test_next_turn_sees_local_update_and_uncommitted_copy_is_discarded(tmp_path, sdk, phase):
    replies = ["Received.", {"facts": [HTML]}, {"memory": [{"id": "0", "event": "ADD", "text": HTML}]},
               "Delivered", "Delivered"]

    async def scenario():
        rows = []
        async with service(replies) as (models, requests):
            resources = Resources(models.method, workspace_root=tmp_path, record=rows.append)
            learner = await Method.init(Method.Settings(), resources)
            owner = learner if phase == "learning" else await learner.freeze()
            session = await owner.open_session()
            raw = TurnInput(
                user_id="person", session_id="question", phase=phase, turn=1, max_turns=5, tools=(),
                messages=(RawMessage(message_id="q:u1", role="user", content="Please use HTML."),),
            )
            timeline = Timeline(resources.person_ref, raw, record=lambda event: None)
            try:
                with models.scope(phase), timeline.bind(raw, None) as turn:
                    response = await session.respond(turn)
                raw = raw.model_copy(update={"turn": 2, "messages": (
                    *raw.messages, RawMessage(message_id="q:a1", role="assistant", content=response),
                    RawMessage(message_id="q:u2", role="user", content=QUERY),
                )})
                with models.scope(phase, purpose="update"):
                    await session.learn_turn(timeline.advance(raw))
                with models.scope(phase), timeline.bind(raw, None) as turn:
                    assert await session.respond(turn) == "Delivered"
                assert HTML in requests[3]["messages"][1]["content"]
            finally:
                await session.aclose()
            assert learner.version == "empty"
            await answer(models, await learner.freeze(), resources)
            assert HTML not in json.dumps(requests[4])
            assert not list(resources.workspace.iterdir())
            await resources.aclose()

    asyncio.run(scenario())
