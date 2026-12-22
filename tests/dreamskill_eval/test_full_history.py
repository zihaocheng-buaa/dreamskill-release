"""Exercise Full History through public sessions, requests and a local model service."""

import asyncio
from contextlib import asynccontextmanager
import json
import os

import pytest

from dreamskill_eval import Experience, Message, Resources, ToolOutput, ToolRequest, ToolResult, ToolSpec, system_prompt
from dreamskill_eval.discovery import check_method
from dreamskill_eval.methods import _history_tokens
from dreamskill_eval.methods.full_history import Method
from dreamskill_eval.models import ModelServices, ModelSettings
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setenv("HISTORY_TEST_KEY", "loopback-only-history-secret")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


@asynccontextmanager
async def trajectory(tmp_path, context, *, responses=None, output=256, tokens=False):
    decisions = []
    replies = iter(responses) if responses else None

    def handler(body):
        return next(replies) if replies else chat_completion("Done", model="arbitrary-model")

    with LocalOpenAIServer(handler) as server:
        config = ModelSettings(
            model="arbitrary-model", base_url=server.base_url, api_key_env="HISTORY_TEST_KEY",
            thinking=False, max_completion_tokens=output, max_retries=0,
        )
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
            options = {"max_history_tokens": context} if tokens else {"max_history_chars": context}
            learner = await Method.init(Method.Settings(**options), resources)
            try:
                yield learner, resources, models, server.requests, decisions
            finally:
                await resources.aclose()


async def seed(learner, resources, events):
    session = await learner.open_session()
    stored = Experience(person_ref=resources.person_ref, session_ref="prior", events=events)
    receipt = await learner.learn_session(session, stored)
    await session.aclose()
    frozen = await learner.freeze()
    assert receipt.decision == "commit" and frozen.version == learner.version == receipt.version
    return frozen


async def answer(frozen, resources, models, text, tools=(), execute=None):
    raw = TurnInput(
        user_id="person", session_id="question", phase="terminal", turn=1, max_turns=12, tools=tools,
        messages=(RawMessage(message_id="question:u1", role="user", content=text),),
    )
    timeline = Timeline(resources.person_ref, raw, record=lambda event: None)
    session = await frozen.open_session()
    try:
        with models.scope("terminal"), timeline.bind(raw, execute) as turn:
            return await session.respond(turn)
    finally:
        await session.aclose()


def test_token_budget_requires_valid_asset_and_excludes_character_limit(tmp_path, monkeypatch):
    asset = tmp_path / "tokenizer.json"
    monkeypatch.setenv("DREAMSKILL_FLASH_TOKENIZER", str(asset))
    for thinking in (True, False):
        model = ModelSettings(model="my-model", thinking=thinking)
        assert not check_method("full_history", {}, model=model).errors
    token_config = {"max_history_tokens": 8192}
    assert "DREAMSKILL_FLASH_TOKENIZER" in str(check_method("full_history", token_config).errors)
    asset.write_text("{}")
    assert "SHA-256" in str(check_method("full_history", token_config).errors)
    assert check_method("full_history", {**token_config, "max_history_chars": 20}).settings is None
    assert check_method("full_history", {"max_history_tokens": 0}).settings is None
    assert check_method("full_history", {"max_history_chars": 0}).errors


@pytest.mark.parametrize("budget", [1, 8192, 32768])
def test_flash_limit_is_measured_on_the_inserted_history_only(tmp_path, budget):
    tokenizers = pytest.importorskip("tokenizers")
    if not os.getenv("DREAMSKILL_FLASH_TOKENIZER") and not _history_tokens.DEFAULT_PATH.is_file():
        pytest.skip("requires Flash 1017 tokenizer.json")
    tokenizer = tokenizers.Tokenizer.from_str(_history_tokens.tokenizer_data().decode())
    assert not check_method("full_history", {"max_history_tokens": budget}).errors

    async def run():
        async with trajectory(tmp_path, budget, tokens=True) as (learner, resources, models, requests, decisions):
            old = Message(kind="user", content="早期记录 hello🌱" * 8500, turn=1)
            latest = Message(kind="assistant", content="最新答复", turn=1)
            frozen = await seed(learner, resources, (old, latest))
            await answer(frozen, resources, models, "当前请求" * 3200)
            messages = requests[0]["messages"]
            assert messages[-1]["content"] == "当前请求" * 3200
            prefix = messages[1:-1]
            row = decisions[-1]["data"]
            assert row["max_history_tokens"] == budget and row["original_tokens"] > budget
            assert row["truncated"] and row["retained_tokens"] <= budget
            if budget == 1:
                assert prefix == [] and row["retained_tokens"] == 0
            else:
                fragment = "[Earlier text omitted]\n" + old.content[row["earliest"]["offset"]:]
                assert row["fragment"] and prefix[1]["content"] == fragment
                expected = (
                    "<｜System｜>Earlier conversation with this user.<｜User｜>" + fragment
                    + "<｜Assistant｜></think>最新答复<｜end▁of▁sentence｜><｜System｜>Current conversation."
                )
                count = len(tokenizer.encode(expected, add_special_tokens=False))
                assert budget - 12 <= count == row["retained_tokens"] <= budget
            restored = await Method.init(Method.Settings(max_history_tokens=budget), resources)
            restored.restore(json.loads(json.dumps(learner.checkpoint())), resources.workspace)
            assert (await restored.freeze()).select() == prefix
    asyncio.run(run())


@pytest.mark.parametrize("budget", [1, 255, 4096])
def test_unicode_suffix_and_current_messages(tmp_path, budget):
    async def run():
        async with trajectory(tmp_path, budget, output=None) as (learner, resources, models, requests, decisions):
            text = 'a"\n汉🌱' * 400
            old = Message(kind="user", content=text, turn=1)
            frozen = await seed(learner, resources, (old,))
            await answer(frozen, resources, models, "Current" * 1000)
            messages = requests[0]["messages"]
            assert messages[0]["content"] == system_prompt(has_tools=False)
            assert messages[-1]["content"] == "Current" * 1000
            prefix = messages[1:-1]
            size = sum(len(json.dumps(m, ensure_ascii=False, separators=(",", ":"))) for m in prefix)
            row = decisions[-1]["data"]
            assert row["retained_chars"] == size <= budget
            assert row["truncated"] == (budget < 4096)
            if budget == 1:
                assert not prefix and row["earliest"] is None
            elif budget == 255:
                start = row["earliest"]["offset"]
                assert start > 0 and prefix[1]["content"] == "[Earlier text omitted]\n" + text[start:]
                assert size >= budget - 1
            else:
                assert prefix[1]["content"] == text and row["events"] == [old.ref]
    asyncio.run(run())


@pytest.mark.parametrize("budget,kept", [(300, False), (4096, True)])
def test_tool_pair_retained_together_across_followup(tmp_path, budget, kept):
    async def run():
        tool = ToolSpec(name="lookup", description="Search", parameters={"type": "object", "properties": {}})
        action = chat_completion("", model="arbitrary-model", finish_reason="tool_calls")
        action["choices"][0]["message"].update(content=None, tool_calls=[
            {"id": "now", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ])
        replies = [action, chat_completion("Done", model="arbitrary-model")]
        async with trajectory(tmp_path, budget, responses=replies) as (learner, resources, models, requests, decisions):
            call = ToolRequest(turn=1, call_id="old", name="lookup", arguments={})
            result = ToolResult(turn=1, call_id="old", name="lookup", content="h" * 500, is_error=False)
            end = Message(turn=1, kind="assistant", content="recent")
            frozen = await seed(learner, resources, (call, result, end))

            async def execute(raw, request):
                return ToolOutput(call_id=request.call_id, name=request.name, content="large" * 1000)

            assert await answer(frozen, resources, models, "New", (tool,), execute) == "Done"
            for body in requests:
                assert json.dumps(body).count('"old"') == (2 if kept else 0)
                assert any(m["content"] == "recent" for m in body["messages"])
            assert requests[-1]["messages"][-1]["content"] == "large" * 1000
            assert decisions[-1]["data"]["events"] == ([call.ref, result.ref, end.ref] if kept else [end.ref])
    asyncio.run(run())
