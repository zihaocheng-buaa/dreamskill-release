"""Model contract exercised through SDK serialization, loopback HTTP and EvalEnv."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import threading

import httpx
from openai import AsyncOpenAI
import pytest

from dreamskill_eval.models import ModelCallError, ModelServices, ModelSettings, summarize_calls
from tests.eval import helpers as wire
from eval import AssistantReply, EvalEnv, RunConfig, SessionEnd, TokenUsage
from eval._client import CallProgress, StrictSchemaModel, StructuredLLMClient
from tests.eval.helpers import (
    LocalOpenAIServer, chat_completion, l1_user_card,
    ok_sim_and_judge_handler, write_l1_dataset,
)

FLASH = "deepseek-v4.1-flash-1017"
MESSAGES = [{"role": "system", "content": "private-instruction"}, {"role": "user", "content": "private-query"}]


@pytest.fixture(autouse=True)
def _local_endpoints(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("METHOD_TEST_KEY", "synthetic-method-key")
    monkeypatch.setenv("SIM_TEST_KEY", "synthetic-simulator-key")
    monkeypatch.setattr("dreamskill_eval.models.RETRY_DELAYS", (0, 0, 0))
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0, 0, 0))


def settings(server, **overrides):
    return ModelSettings.model_validate({
        "model": FLASH, "thinking": False, "api_key_env": "METHOD_TEST_KEY",
        "base_url": server.base_url, "max_retries": 0, **overrides,
    })


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_roles_tool_roundtrip_schema_and_sdk_share_final_requests():
    tools = [{"type": "function", "function": {
        "name": "lookup", "description": "private-tool-description",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}]
    call = {"id": "private-tool-id", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    assistant = {"role": "assistant", "content": None, "tool_calls": [call]}
    tool_result = {"role": "tool", "tool_call_id": call["id"], "content": "private-tool-output"}
    schema = {
        "type": "json_schema", "json_schema": {
            "name": "private-schema", "strict": True, "schema": {
                "type": "object", "properties": {"answer": {"type": "string"}},
                "required": ["answer"], "additionalProperties": False,
            },
        },
    }

    def handler(body):
        reply = chat_completion('{"answer":"private-return"}', model=FLASH)
        if "tools" not in body and "response_format" not in body:
            reply["usage"]["prompt_tokens_details"] = {"cached_tokens": 8}
        if body.get("tools"):
            reply["usage"]["prompt_cache_hit_tokens"] = 4
        if body.get("tools") and body["messages"][-1]["role"] == "user":
            reply["choices"][0].update(message=assistant, finish_reason="tool_calls")
        return reply

    async def run(server):
        recorded = []
        config = settings(server, temperature=1)
        async with ModelServices(config, config, record=recorded.append) as models:
            model = models.method
            with models.scope("learning", session_id="s", turn=1) as answer:
                await model.complete("query_rewrite", MESSAGES, temperature=0, purpose="mixed")
                async with AsyncOpenAI(
                    api_key="managed", base_url="https://managed.invalid/v1", max_retries=0,
                    http_client=httpx.AsyncClient(transport=model.transport("skill_select")),
                ) as sdk:
                    reply = await sdk.chat.completions.create(
                        model=model.model, messages=MESSAGES, response_format={"type": "json_object"},
                    )
                    assert reply.choices[0].message.content == '{"answer":"private-return"}'
                proposal = await model.complete("answer", MESSAGES, tools=tools, tool_choice="auto")
                assert proposal == assistant
                final = await model.complete(
                    "answer", [*MESSAGES, proposal, tool_result], tools=tools, tool_choice="auto",
                )
                assert final == '{"answer":"private-return"}'
            assert answer.usage.calls == 4
            with models.scope("learning", session_id="s", purpose="update") as update:
                for role in ("extract", "practice", "internal_score"):
                    await model.complete(role, MESSAGES, response_format=schema)
            assert update.usage.calls == 3
            with models.scope("terminal", session_id="t", turn=1, purpose="update"):
                await model.complete("extract", MESSAGES, response_format=schema)
            with pytest.raises(RuntimeError):
                await model.complete("answer", MESSAGES)
        assert models.records == recorded
        recorded[0].clear()
        assert models.records[0]["role"] == "query_rewrite"
        with models.scope("learning"), pytest.raises(RuntimeError):
            await model.complete("answer", MESSAGES)
        return models.records

    with LocalOpenAIServer(handler) as server:
        rows = asyncio.run(run(server))

    base = {"model": FLASH, "thinking": {"type": "disabled"}, "max_tokens": 12000, "messages": MESSAGES, "temperature": 1}
    assert server.requests == [
        base,
        {**base, "response_format": {"type": "json_object"}},
        {**base, "tools": tools, "tool_choice": "auto"},
        {**base, "messages": [*MESSAGES, assistant, tool_result], "tools": tools, "tool_choice": "auto"},
        *[{**base, "response_format": schema} for _ in range(4)],
    ]
    assert [r["role"] for r in rows] == [
        "query_rewrite", "skill_select", "answer", "answer", "extract", "practice", "internal_score", "extract",
    ]
    for row, body in zip(rows, server.requests, strict=True):
        assert row["request"]["sha256"] == digest(body)
        assert row["response"]["model_check"] == "matched"
        assert row["response"]["thinking_check"] == "unconfirmed"
        assert row["status"] == "succeeded" and row["sent"] and row["status_code"] == 200
        assert row["latency_ms"] > 0
    assert rows[0]["purpose"] == "mixed"
    assert [r["cached_input_tokens"] for r in rows[:4]] == [8, None, 4, 4]
    assert all(r["started_at"].endswith("Z") for r in rows)
    assert rows[2]["request"]["tools"] == [digest(tools[0])]
    assert rows[3]["request"]["messages"][-1]["tool_call_id_sha256"] == digest(call["id"])
    assert rows[2]["response"]["message"]["tool_calls"][0]["id_sha256"] == digest(call["id"])
    assert rows[4]["request"]["response_format"]["sha256"] == digest(schema)
    assert "private-" not in json.dumps(rows) and "synthetic-" not in json.dumps(rows)
    costs = summarize_calls(json.loads(json.dumps(rows)))
    for bucket, count in (("learning_answer", 4), ("learning_update", 3), ("terminal", 1), ("environment", 0)):
        assert costs[bucket]["calls"] == count
        assert costs[bucket]["input_tokens"] == count * 12
        assert costs[bucket]["output_tokens"] == count * 6
        assert costs[bucket]["total_tokens"] == count * 18
        assert costs[bucket]["latency_ms"] == sum(r["latency_ms"] for r in rows if r["bucket"] == bucket)


def test_real_env_keeps_both_online_roles_independent_when_method_changes(tmp_path):
    dataset = write_l1_dataset(
        tmp_path / "data", user_id="p",
        learning_sessions=[{"session_id": "a", "phase": "learning", "initial_prompt": "private-public"}],
        terminal_sessions=[{"session_id": "b", "phase": "terminal", "initial_prompt": "private-next"}],
        user_cards=[l1_user_card("a"), l1_user_card("b")],
        rubrics=[{
            "session_id": sid, "session_kind": kind, "active_facts": [],
            "rubric_items": [
                {"item_id": "t", "category": "task", "requirement": "private-task",
                 "source_session_ids": [], "applies_when": None},
                {"item_id": "p", "category": "personalization", "requirement": "private-rubric",
                 "source_session_ids": ["a"], "applies_when": None,
                 "teaching_note": "private-choice" if sid == "a" else None},
            ],
        } for sid, kind in [("a", "teach_or_evolve"), ("b", "reuse")]],
    )

    async def run(method, simulator, out):
        async with ModelServices(method, simulator) as models:
            env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=out, simulator=models.simulator))
            try:
                await env.reset("p")
                for phase in ("learning", "terminal"):
                    turn = await env.next_session(phase=phase)
                    with models.scope(phase, session_id=turn.session_id, turn=1) as costs:
                        text = await models.method.complete("answer", MESSAGES)
                    with models.environment(phase, session_id=turn.session_id, turn=1) as env_costs:
                        end = await env.step(turn, AssistantReply(content=text, usage=costs.usage))
                    assert isinstance(end, SessionEnd)
                    assert env_costs.usage.calls == (2 if phase == "learning" else 1)
                    assert await env.next_session(phase=phase) is None
            finally:
                report = await env.close()
        assert report.run_status == "completed"
        assert report.usage.simulator_total.calls == 3
        assert report.usage.system_respond_total.calls == 2
        return models.records

    with (
        LocalOpenAIServer(lambda body: chat_completion("private-answer", model=body["model"])) as pa,
        LocalOpenAIServer(ok_sim_and_judge_handler) as sim,
    ):
        simulator = settings(sim, model="test-model", api_key_env="SIM_TEST_KEY")
        for method in (settings(pa), settings(pa, model="gpt-local", thinking=None, reasoning_effort="medium")):
            rows = asyncio.run(run(method, simulator, tmp_path / method.model))
            assert [r["role"] for r in rows] == ["answer", "rubric_check", "reply_generation", "answer", "rubric_check"]
            assert "private-" not in json.dumps(rows)
            costs = summarize_calls(rows)
            assert costs["environment"]["calls"] == 3
            assert costs["environment"]["total_tokens"] == 75
            assert costs["learning_answer"]["calls"] == costs["terminal"]["calls"] == 1
            assert summarize_calls(r for r in rows if r["phase"] == "terminal")["environment"]["calls"] == 1
    assert [r["model"] for r in pa.requests] == [FLASH, FLASH, "gpt-local", "gpt-local"]
    assert all(r["reasoning_effort"] == "medium" and "thinking" not in r for r in pa.requests[2:])
    assert "private-rubric" not in json.dumps(pa.requests)
    assert len(sim.requests) == 6 and sim.requests[:3] == sim.requests[3:]
    for index, request in enumerate(sim.requests):
        assert request["model"] == "test-model" and request["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in request
        if index % 3 == 1:
            assert wire.is_user_request(request)
            assert "private-rubric" not in json.dumps(request)
        else:
            assert wire.schema_name(request) == "RubricCheckOutput"
            assert request["response_format"]["json_schema"]["strict"]
            assert "private-rubric" in wire.material(request)
        assert [m["role"] for m in request["messages"]] == ["system", "user"]


@pytest.mark.parametrize("model,limit,expected", [
    (FLASH, 4096, {"max_tokens": 4096}),
    ("gpt-local", 8192, {"max_completion_tokens": 8192}),
    (FLASH, None, {}),
])
def test_method_limits_and_sampling_apply_to_direct_and_sdk_calls(model, limit, expected):
    async def run(server):
        config = settings(server, model=model, temperature=1, top_p=0.9, max_completion_tokens=limit)
        async with ModelServices(config, config) as models:
            with models.scope("learning", purpose="update"):
                await models.method.complete("extract", MESSAGES, max_tokens=1000, temperature=0.1, top_p=0.1, top_k=5)
                async with AsyncOpenAI(
                    api_key="managed", base_url="https://managed.invalid/v1", max_retries=0,
                    http_client=httpx.AsyncClient(transport=models.method.transport("internal_score")),
                ) as sdk:
                    await sdk.chat.completions.create(
                        model=model, messages=MESSAGES, max_completion_tokens=512, temperature=0, seed=7,
                    )

    with LocalOpenAIServer(lambda _: chat_completion("ok", model=model)) as server:
        asyncio.run(run(server))
    assert server.requests == [
        {"model": model, "messages": MESSAGES, "temperature": 1, "top_p": 0.9,
         "thinking": {"type": "disabled"}, **expected}
    ] * 2


def test_sdk_retry_error_usage_missing_usage_and_reasoning_are_counted_once():
    success = chat_completion("private-return", model="method", prompt_tokens=10, completion_tokens=6)
    success["usage"]["completion_tokens_details"] = {"reasoning_tokens": 4}
    responses = iter([
        (429, {"error": {"message": "private-error", "usage": {"prompt_tokens": 2, "completion_tokens": 1}}}),
        success,
        chat_completion("no usage", model="method", prompt_tokens=None),
        (400, {"error": {"message": "synthetic-method-key private-error"}}),
    ])

    async def run(server):
        config = settings(server, model="method", thinking=None, reasoning_effort="medium", max_retries=1)
        async with ModelServices(config, config) as models:
            with models.scope("learning", purpose="update") as costs:
                async with AsyncOpenAI(
                    api_key="managed", base_url="https://managed.invalid/v1", max_retries=0,
                    http_client=httpx.AsyncClient(transport=models.method.transport("internal_score")),
                ) as sdk:
                    response = await sdk.chat.completions.create(model="method", messages=MESSAGES)
                    assert response.choices[0].message.content == "private-return"
                await models.method.complete("practice", MESSAGES)
            assert costs.usage == TokenUsage(
                calls=3, missing_usage_calls=1, input_tokens=12, output_tokens=7, total_tokens=19,
            )
            with models.scope("terminal"), pytest.raises(ModelCallError, match="400") as failure:
                await models.method.complete("answer", MESSAGES)
            assert "private-" not in str(failure.value) and "synthetic-" not in str(failure.value)
        return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        rows = asyncio.run(run(server))
    assert len(server.requests) == len(rows) == 4
    assert server.requests[0] == server.requests[1]
    assert [r["attempt"] for r in rows] == [1, 2, 1, 1]
    assert [r["status_code"] for r in rows] == [429, 200, 200, 400]
    assert rows[0]["call_id"] == rows[1]["call_id"] != rows[2]["call_id"]
    assert "private-" not in json.dumps(rows) and "synthetic-" not in json.dumps(rows)
    assert rows[2]["usage"]["input_tokens"] is None
    totals = summarize_calls(rows)
    update = totals["learning_update"]
    assert update["status"] == "partial" and update["calls"] == 3
    assert update["retries"] == update["failures"] == update["missing_usage_calls"] == 1
    assert (update["input_tokens"], update["output_tokens"], update["reasoning_tokens"]) == (12, 7, 4)
    assert update["total_tokens"] == 19
    assert totals["terminal"]["status"] == "unknown" and totals["terminal"]["total_tokens"] is None
    assert totals["terminal"]["failures"] == 1 and totals["terminal"]["retries"] == 0


class _Result(StrictSchemaModel):
    value: int


def test_environment_http_and_validation_retries_match_tracker_and_do_not_leak():
    responses = iter([
        (503, {"usage": {"prompt_tokens": 3, "completion_tokens": 0}, "error": {"message": "private-error"}}),
        chat_completion('{"value":1}', model=FLASH),
        chat_completion('{"value":2}', model=FLASH, completion_tokens=None),
    ])

    def validate(result):
        if result.value == 1:
            raise ValueError("private-feedback")

    async def run(server):
        config = settings(server, max_retries=2)
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            with models.environment("learning") as costs:
                parsed, error, meta, usage = await client.call_structured(
                    "private-instruction", {"input": "private-payload"}, _Result, validate,
                    inject_validation_error=True,
                )
            assert parsed.value == 2 and error is None and meta["attempts"] == 3
            assert meta["attempt_errors"] == ["model request failed with HTTP 503", "structured validation failed"]
            assert usage == costs.usage == TokenUsage(
                calls=3, missing_usage_calls=1, input_tokens=15, output_tokens=6, total_tokens=21,
            )
        return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        rows = asyncio.run(run(server))
    assert len(server.requests) == 3
    assert all(r["thinking"] == {"type": "disabled"} for r in server.requests)
    assert all(r["response_format"] == server.requests[0]["response_format"] for r in server.requests)
    assert "private-feedback" in server.requests[-1]["messages"][1]["content"]
    assert [r["status"] for r in rows] == ["failed", "failed", "succeeded"]
    assert len({r["call_id"] for r in rows}) == 1
    assert "private-" not in json.dumps(rows)
    summary = summarize_calls(rows)["environment"]
    assert summary["calls"] == 3 and summary["retries"] == summary["failures"] == 2
    assert summary["total_tokens"] == 21 and summary["missing_usage_calls"] == 1


@pytest.mark.parametrize("environment", [False, True])
def test_in_flight_cancellation_preserves_only_sent_attempts(environment):
    received = threading.Event()
    release = threading.Event()

    def handler(body):
        received.set()
        release.wait(5)
        return chat_completion('{"value":1}', model=body["model"])

    async def run(server):
        config = settings(server, max_retries=2, concurrency=1)
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            def call(progress):
                if environment:
                    return client.call_structured("input", {}, _Result, progress=progress)
                return models.method.complete("answer", MESSAGES)

            with (models.environment if environment else models.scope)("terminal") as active:
                sent_progress, queued_progress = CallProgress(), CallProgress()
                task = asyncio.create_task(call(sent_progress))
                try:
                    assert await asyncio.to_thread(received.wait, 3)
                    waiting = asyncio.create_task(call(queued_progress))
                    await asyncio.sleep(0)
                    waiting.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await waiting
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                finally:
                    release.set()
            assert active.usage == TokenUsage.unknown()
            if environment:
                assert sent_progress.attempts == len(sent_progress.attempt_errors) == 1
                assert "CancelledError" in sent_progress.attempt_errors[0]
                assert queued_progress == CallProgress()
        return models.records

    with LocalOpenAIServer(handler) as server:
        rows = asyncio.run(run(server))
    assert len(server.requests) == 1
    sent = [row for row in rows if row["sent"]]
    assert len(sent) == 1 and sent[0]["status"] == "cancelled" and sent[0]["status_code"] is None
    summary = summarize_calls(rows)["environment" if environment else "terminal"]
    assert summary["calls"] == summary["missing_usage_calls"] == 1
    assert summary["cancelled"] == 2 and summary["unsent"] == 1
    assert len({r["call_id"] for r in rows}) == 2
    assert summary["retries"] == 0 and summary["total_tokens"] is None


def test_connection_refusal_and_method_overrides_do_not_create_model_calls():
    async def run(url):
        config = ModelSettings(
            model=FLASH, api_key_env="METHOD_TEST_KEY", base_url=url, thinking=False, max_retries=1, timeout_seconds=1,
        )
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning") as costs:
                for override in (
                    {"model": "other"}, {"extra_body": {"model": "other"}}, {"thinking": {"type": "enabled"}},
                    {"reasoning_effort": "high"}, {"stream": True},
                ):
                    with pytest.raises(ValueError):
                        await models.method.complete("answer", MESSAGES, **override)
                async with httpx.AsyncClient(transport=models.method.transport("answer")) as sdk:
                    with pytest.raises(ValueError, match="override"):
                        await sdk.post("http://managed.invalid/chat/completions", json={"model": "other", "messages": MESSAGES})
                with pytest.raises(ModelCallError):
                    await models.method.complete("answer", MESSAGES)
            assert costs.usage == TokenUsage()
            with models.environment("learning"):
                parsed, error, _, usage = await client.call_structured("input", {}, _Result)
            assert parsed is None and error and usage == TokenUsage()
        return models.records

    with socket.socket() as blocked:
        blocked.bind(("127.0.0.1", 0))
        rows = asyncio.run(run(f"http://127.0.0.1:{blocked.getsockname()[1]}/v1"))
    assert [row["attempt"] for row in rows] == [1, 2, 1, 2]
    assert all(not row["sent"] and not row["outcome_unknown"] and row["status"] == "failed" for row in rows)
    for bucket in ("learning_answer", "environment"):
        assert summarize_calls(rows)[bucket]["calls"] == 0


def test_declared_route_requires_the_expected_response_model():
    absent = chat_completion("missing")
    del absent["model"]
    responses = iter([chat_completion("ok", model=FLASH), chat_completion("wrong", model="alias"), absent])

    async def run(server):
        config = settings(server, model="alias", expected_response_model=FLASH)
        async with ModelServices(config, config) as models:
            with models.scope("terminal"):
                assert await models.method.complete("answer", MESSAGES) == "ok"
                for reason in ("model differs", "omitted"):
                    with pytest.raises(ModelCallError, match=reason):
                        await models.method.complete("answer", MESSAGES)
        return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        records = asyncio.run(run(server))
    assert all(request["model"] == "alias" and "expected_response_model" not in request for request in server.requests)
    assert records[0]["response"]["model"] == FLASH
    assert [r["response"]["model_check"] for r in records] == ["matched", "mismatch", "unconfirmed"]


def test_mismatched_model_and_reasoning_are_visible_without_exposing_response():
    conflict = chat_completion("private-answer", model=FLASH)
    conflict["choices"][0]["message"]["reasoning_content"] = "private-reasoning"
    absent = chat_completion("private-answer")
    del absent["model"]
    responses = iter([chat_completion("private-return", model="private-provider-alias"), conflict, absent])

    async def run(server):
        config = settings(server, max_retries=1)
        async with ModelServices(config, config) as models:
            with models.scope("terminal"):
                for reason in ("model differs", "reasoning"):
                    with pytest.raises(ModelCallError, match=reason):
                        await models.method.complete("answer", MESSAGES)
                await models.method.complete("answer", MESSAGES)
        return models.records

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        rows = asyncio.run(run(server))
    assert [r["status"] for r in rows] == ["failed", "failed", "succeeded"]
    assert [r["response"]["model_check"] for r in rows] == ["mismatch", "matched", "unconfirmed"]
    assert rows[1]["response"]["thinking_check"] == "mismatch"
    assert "private-" not in json.dumps(rows)
    assert summarize_calls(rows)["terminal"]["total_tokens"] == 54
