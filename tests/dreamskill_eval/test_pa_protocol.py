"""Session contracts, event ordering and lifetime of the public capabilities."""

import asyncio
from copy import deepcopy
import json

import pytest

from dreamskill_eval import (
    Receipt, Resources, ToolCall, ToolOutput, ToolRequest, ToolResult, ToolSpec,
)
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage
from eval import RunConfig, SessionEnd, ToolCallRecord, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion


def _initial():
    return TurnInput(
        user_id="secret_consultant", session_id="secret_consultant_T01", phase="terminal",
        turn=1, max_turns=12,
        messages=(RawMessage(message_id="secret_consultant_T01:u0", role="user", content="Look up O_T01"),),
        tools=(ToolSpec(
            name="lookup", description="Find an order",
            parameters={"type": "object", "properties": {"ids": {"type": "array"}}},
        ),),
    )


def test_public_sequence_preserves_business_ids_and_detaches_all_nested_values():
    async def run():
        raw = _initial()
        rows, actions = [], []
        timeline = Timeline("opaque", raw, record=rows.append)

        async def execute(turn, call):
            assert turn is raw
            actions.append(call)
            return ToolOutput(call_id=call.call_id, name=call.name, content="O_T01 ready")

        with pytest.raises(RuntimeError):
            with timeline.bind(deepcopy(raw), execute):
                pytest.fail("accepted a copied environment handle")
        with timeline.bind(raw, execute) as first:
            assert first.turn == 1 and first.max_turns == 12
            assert first.events[-1].content == "Look up O_T01"
            assert first.remaining_tool_calls == 20
            first.tools[0].parameters["properties"].clear()
            call = ToolCall(call_id="find", name="lookup", arguments={"ids": ["O_T01"]})
            observed = await first.call_tool(call)
            call.arguments["ids"].clear()
            assert observed.content == "O_T01 ready"
            assert first.remaining_tool_calls == 19
            copied_turn = deepcopy(first)
            delayed = first.call_tool(call)

        for stale in [first.call_tool(call), copied_turn.call_tool(call), delayed]:
            with pytest.raises(RuntimeError, match="expired"):
                await stale
        assert first.remaining_tool_calls == 0
        assert actions[0].arguments["ids"] == ["O_T01"]
        assert raw.tools[0].parameters["properties"]["ids"] == {"type": "array"}
        next_turn = raw.model_copy(update={"turn": 2, "messages": (
            *raw.messages, RawMessage(message_id="secret:a0", role="assistant", content="Ready"),
            RawMessage(message_id="secret:u1", role="user", content="Give the date"),
        )})
        exchange = timeline.advance(next_turn)
        assert exchange.prompt.ref == first.events[-1].ref
        assert isinstance(exchange.tools[0], ToolRequest)
        assert isinstance(exchange.tools[1], ToolResult)
        assert exchange.tools[1].content == observed.content
        exchange.tools[0].arguments["ids"].clear()

        with timeline.bind(next_turn, execute) as second:
            assert second.remaining_tool_calls == 20
            assert second.events[-1] == exchange.feedback
            assert second.events[1].arguments == {"ids": ["O_T01"]}
            second.events[1].arguments.clear()
            with pytest.raises(RuntimeError, match="expired"):
                await first.call_tool(call)
        end = SessionEnd(
            user_id=raw.user_id, session_id=raw.session_id, phase=raw.phase,
            public_transcript=(
                *next_turn.messages, RawMessage(message_id="secret:a1", role="assistant", content="Friday"),
                RawMessage(message_id="secret:u2", role="user", content="Thanks"),
            ),
            max_turns=12, turns=3, stop_reason="user_stopped",
            tool_trace=(ToolCallRecord(
                turn_index=1, call_index=1, call_id="secret", name="lookup", arguments={},
                output="secret", calendar_owner_only=True,
            ),),
        )
        last = timeline.advance(end)
        assert last.prompt.ref == exchange.feedback.ref
        assert last.answer.content == "Friday" and last.feedback.content == "Thanks"
        history = timeline.experience()
        assert history.events[-1].ref == last.feedback.ref
        assert [event.kind for event in history.events] == [
            "user", "tool_call", "tool_result", "assistant", "user", "assistant", "user",
        ]
        assert [event.turn for event in history.events] == [1, 1, 1, 1, 1, 2, 2]
        assert history.events[1].arguments == {"ids": ["O_T01"]}
        assert [row["ref"] for row in rows] == [event.ref for event in history.events]
        assert len({event.ref for event in history.events}) == len(history.events)
        assert rows[1]["call_index"] == rows[2]["call_index"] == 1
        assert rows[3]["message_id"] == "secret:a0"
        public = repr((first, second, exchange, last, history))
        assert "O_T01" in public
        for forbidden in ("secret", "consultant", "terminal", "phase", "user_stopped", "calendar_owner_only"):
            assert forbidden not in public
        assert not hasattr(last, "call_tool") and not hasattr(history, "call_tool")
        assert len(actions) == 1

    asyncio.run(run())


@pytest.mark.parametrize("exc", [ValueError, asyncio.CancelledError])
def test_exception_revokes_tool_and_keeps_executed_events(exc):
    rows = []
    raw = _initial()
    timeline = Timeline("person", raw, record=rows.append)

    async def execute(pending, call):
        return ToolOutput(call_id=call.call_id, name=call.name, content="rejected", is_error=True)

    async def run():
        call = ToolCall(call_id="i", name="lookup", arguments={})
        with pytest.raises(exc):
            with timeline.bind(raw, execute) as turn:
                for _ in range(20):
                    assert (await turn.call_tool(call)).is_error
                assert turn.remaining_tool_calls == 0
                with pytest.raises(RuntimeError, match="remaining"):
                    await turn.call_tool(call)
                raise exc()
        with pytest.raises(RuntimeError, match="expired"):
            await turn.call_tool(call)
        assert [r.get("call_index") for r in rows if r["kind"] == "tool_result"] == list(range(1, 21))

    asyncio.run(run())


@pytest.mark.parametrize(("level", "limit"), [(1, 8), (2, 8), (3, 8)])
def test_final_actual_turn_has_no_fabricated_feedback(tmp_path, level, limit):
    config = RunConfig(
        level=level, dataset_dir=tmp_path, output_dir=tmp_path / "out", simulator=ModelSettings(
            model="local", thinking=False,
        ),
    )
    assert config.max_turns == limit
    assert config.max_tool_calls_per_turn == 20
    raw = _initial().model_copy(update={"max_turns": limit, "tools": ()})
    timeline = Timeline("person", raw, record=lambda row: None)
    for number in range(1, limit + 1):
        with timeline.bind(raw, None) as turn:
            assert turn.max_turns == limit and turn.turn == number
            assert turn.remaining_tool_calls == 0
        messages = (*raw.messages, RawMessage(message_id=f"a{number}", role="assistant", content="reply"))
        if number < limit:
            raw = raw.model_copy(update={
                "turn": number + 1,
                "messages": (*messages, RawMessage(message_id=f"u{number}", role="user", content="revise")),
            })
            assert timeline.advance(raw).feedback.content == "revise"
        else:
            end = SessionEnd(
                user_id=raw.user_id, session_id=raw.session_id, phase=raw.phase, turns=limit,
                max_turns=limit, stop_reason="max_turns_reached", public_transcript=messages,
            )
            assert timeline.advance(end).feedback is None
    assert len(timeline.experience().events) == limit * 2


def test_external_respond_only_method_can_use_scoped_resources_and_open_fresh_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("PA_TEST_KEY", "synthetic-test-secret")
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "lab_pa.py").write_text('''from dreamskill_eval import Responder

class Echo(Responder):
    async def respond(self, turn):
        assert not hasattr(self, "seen")
        self.seen = True
        return await self.resources.model.complete("echo", [
            {"role": "user", "content": turn.events[-1].content},
        ])
''')
    declaration = check_method("echo", {"entry": "lab_pa:Echo"})
    assert not declaration.errors
    assert check_method("echo", {"entry": "lab_pa:Echo", "typo": True}).errors

    async def run(server):
        settings = ModelSettings(
            model="test-model", base_url=server.base_url, api_key_env="PA_TEST_KEY", thinking=False, max_retries=0,
        )
        rows = []
        async with ModelServices(settings, settings) as models:
            root = tmp_path / "workspaces"
            resources = Resources(models.method, workspace_root=root, record=rows.append)
            other = Resources(models.method, workspace_root=root, record=rows.append)
            assert resources.workspace == root / resources.person_ref
            assert resources.person_ref != other.person_ref
            assert not list(resources.workspace.iterdir())
            (resources.workspace / "state").write_text("my state")
            assert not list(other.workspace.iterdir())
            assert not hasattr(resources, "simulator") and not hasattr(resources, "records")
            data = {"refs": ["history"]}
            ref = resources.record("recall", result=data)
            data["refs"].clear()
            assert rows == [{"ref": ref, "kind": "recall", "data": {"result": {"refs": ["history"]}}}]
            learner = await declaration.init(resources)
            raw = _initial()
            session = await learner.open_session()
            timeline = Timeline(resources.person_ref, raw, record=lambda row: None)
            with timeline.bind(raw, None) as turn:
                with pytest.raises(RuntimeError, match="scope"):
                    await session.respond(turn)
            await session.aclose()
            frozen = await learner.freeze()
            assert frozen.version == learner.version
            assert not hasattr(frozen, "learn_session")
            for _ in range(2):
                session = await frozen.open_session()
                timeline = Timeline(resources.person_ref, raw, record=lambda row: None)
                with models.scope("terminal"), timeline.bind(raw, None) as turn:
                    assert await session.respond(turn) == "observed"
                await session.aclose()
            await resources.aclose()
            await other.aclose()
            with pytest.raises(RuntimeError, match="closed"):
                resources.record("too_late")
            assert (resources.workspace / "state").read_text() == "my state"
        assert len(server.requests) == 2 and server.requests[0] == server.requests[1]
        assert "secret" not in json.dumps(server.requests)

    with LocalOpenAIServer(lambda request: chat_completion("observed")) as server:
        asyncio.run(run(server))


def test_receipts_require_a_known_decision_version_and_reason():
    args = {"decision": "unchanged", "version": "empty", "reason": "No new state"}
    assert Receipt(**args).model_dump(mode="json") == {**args, "evidence": []}
    for invalid in [{"decision": "unknown"}, {"reason": " "}, {"version": ""}, {"evidence": ("",)}]:
        with pytest.raises(ValueError):
            Receipt(**{**args, **invalid})
