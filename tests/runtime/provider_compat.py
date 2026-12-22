"""Isolated T02 provider adoption probe for pydantic-ai-slim[openai]==2.31.1 (Spec #60 §6.1, Ticket #62).

Run explicitly inside the isolated scratch environment (not collected by default pytest):
    "$PROBE_DIR/.venv/bin/python" -m pytest -q tests/runtime/provider_compat.py
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import httpx
from openai import AsyncOpenAI
import pytest

from pydantic_ai import Agent, ModelRetry, NativeOutput, RunCancelled, UnexpectedModelBehavior
from pydantic_ai.exceptions import ContentFilterError, IncompleteToolCall
from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart, TextPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from tests.runtime.local_openai import (
    JsonResponse,
    RecordedHTTPRequest,
    SseResponse,
    chat_completion,
    local_openai_server,
    sse_chunk,
    sse_usage_chunk,
)
from tests.runtime.probe_harness import (
    IncompleteResponseError,
    RoleSpec,
    TargetDecision,
    run_probe_call,
)


def test_native_stream_success():
    """Verify native + stream sends schema/effort/temp and attributes SSE body, thinking, and usage."""
    def handler(req: RecordedHTTPRequest) -> SseResponse:
        m = req.body["model"]
        return SseResponse(chunks=[
            sse_chunk(model=m, completion_id="c-1", role="assistant", reasoning_content="Check "),
            sse_chunk(model=m, completion_id="c-1", reasoning_content="candidates."),
            sse_chunk(model=m, completion_id="c-1", content='{"target_id":'),
            sse_chunk(model=m, completion_id="c-1", content=' "skill-alpha", '),
            sse_chunk(model=m, completion_id="c-1", content='"rationale": "matched"}'),
            sse_chunk(model=m, completion_id="c-1", finish_reason="stop"),
            sse_usage_chunk(model=m, completion_id="c-1", prompt_tokens=30, completion_tokens=12, total_tokens=42),
        ])

    with local_openai_server(handler) as (base_url, requests):
        res = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="probe-secret-native", model="deepseek-v4.1-flash-1017",
                     stream=True, output_mode="native", temperature=0.2, reasoning_effort="low"),
            system_prompt="Pick a valid skill ID.", user_prompt="Select the matching target.",
            allowed_ids={"skill-alpha", "skill-beta"},
        ))

    assert len(requests) == 1 and len(res.http_attempts) == 1
    req = requests[0]
    assert req.path == "/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer probe-secret-native"
    assert req.body["model"] == "deepseek-v4.1-flash-1017"
    assert req.body["stream"] is True and req.body["stream_options"] == {"include_usage": True}
    assert req.body["temperature"] == 0.2 and req.body["reasoning_effort"] == "low"
    js = req.body["response_format"]["json_schema"]
    assert req.body["response_format"]["type"] == "json_schema"
    assert js["name"] == "TargetDecision" and js["strict"] is True
    assert set(js["schema"]["properties"]) == {"target_id", "rationale"}
    assert res.result_event_count == 1
    assert res.output == TargetDecision(target_id="skill-alpha", rationale="matched")
    assert res.attempts[0].thinking == "Check candidates."
    assert (res.attempts[0].input_tokens, res.attempts[0].output_tokens, res.attempts[0].total_tokens) == (30, 12, 42)
    assert (res.run_requests, res.run_total_tokens) == (1, 42)


def test_native_stream_repair():
    """Verify native SSE invalid-ID business validation triggers repair and delivers one valid output."""
    turn = 0

    def handler(req: RecordedHTTPRequest) -> SseResponse:
        nonlocal turn
        turn += 1
        m = req.body["model"]
        if turn == 1:
            return SseResponse(chunks=[
                sse_chunk(model=m, completion_id="c-r1", role="assistant", reasoning_content="First try"),
                sse_chunk(model=m, completion_id="c-r1", content='{"target_id": "skill-missing", '),
                sse_chunk(model=m, completion_id="c-r1", content='"rationale": "guessed"}'),
                sse_chunk(model=m, completion_id="c-r1", finish_reason="stop"),
                sse_usage_chunk(model=m, completion_id="c-r1", prompt_tokens=20, completion_tokens=10, total_tokens=30),
            ])
        return SseResponse(chunks=[
            sse_chunk(model=m, completion_id="c-r2", role="assistant", reasoning_content="Fixed ID"),
            sse_chunk(model=m, completion_id="c-r2", content='{"target_id": "skill-alpha", '),
            sse_chunk(model=m, completion_id="c-r2", content='"rationale": "repaired"}'),
            sse_chunk(model=m, completion_id="c-r2", finish_reason="stop"),
            sse_usage_chunk(model=m, completion_id="c-r2", prompt_tokens=45, completion_tokens=15, total_tokens=60),
        ])

    with local_openai_server(handler) as (base_url, requests):
        res = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="probe-secret-repair", model="deepseek-v4.1-flash-1017",
                     stream=True, output_mode="native", reasoning_effort="low", timeout_seconds=10.0, max_repair_attempts=2),
            system_prompt="Return a TargetDecision referencing an existing skill ID.",
            user_prompt="Pick a skill for weekly summaries.",
            allowed_ids={"skill-alpha", "skill-beta"},
        ))

    assert len(requests) == 2 and len(res.http_attempts) == 2
    assert [a["retry_count"] for a in res.http_attempts] == [0, 0]
    assert all(r.body["stream"] is True and r.body["response_format"]["type"] == "json_schema" for r in requests)
    msgs_2 = requests[1].body["messages"]
    assert any(m["role"] == "assistant" and "skill-missing" in (m.get("content") or "") for m in msgs_2)
    assert any(m["role"] == "user" and "skill-missing" in str(m.get("content")) and "skill-alpha" in str(m.get("content")) for m in msgs_2)
    assert res.result_event_count == 1
    assert res.output == TargetDecision(target_id="skill-alpha", rationale="repaired")
    assert [a.thinking for a in res.attempts] == ["First try", "Fixed ID"]
    assert [a.total_tokens for a in res.attempts] == [30, 60]
    assert 0 < res.attempts[1].timeout_remaining <= res.attempts[0].timeout_remaining <= 10.0
    assert (res.run_requests, res.run_input_tokens, res.run_output_tokens, res.run_total_tokens) == (2, 65, 25, 90)
    assert sum(isinstance(m, ModelResponse) for m in res.all_messages) == 2
    assert any(isinstance(m, ModelRequest) and any(isinstance(p, RetryPromptPart) for p in m.parts) for m in res.all_messages)


def test_run_stream_does_not_support_output_repair():
    """Confirm spec §6.1 warning: agent.run_stream() fails on output validation instead of repairing."""
    def handler(req: RecordedHTTPRequest) -> SseResponse:
        m = req.body["model"]
        return SseResponse(chunks=[
            sse_chunk(model=m, role="assistant", content='{"target_id": "bad", "rationale": "x"}'),
            sse_chunk(model=m, finish_reason="stop"),
        ])

    async def attempt_run_stream(base_url: str) -> None:
        async with httpx.AsyncClient() as http_client:
            client = AsyncOpenAI(base_url=base_url, api_key="k", max_retries=0, http_client=http_client)
            model = OpenAIChatModel("deepseek-v4.1-flash-1017", provider=OpenAIProvider(openai_client=client))
            agent: Agent[None, TargetDecision] = Agent(model, output_type=NativeOutput(TargetDecision), retries=2)

            @agent.output_validator
            def _reject(value: TargetDecision) -> TargetDecision:
                raise ModelRetry("unknown ID")

            async with agent.run_stream("pick") as stream:
                await stream.get_output()

    with local_openai_server(handler) as (base_url, requests):
        with pytest.raises(UnexpectedModelBehavior, match="run_stream"):
            asyncio.run(attempt_run_stream(base_url))
    assert len(requests) == 1


def test_native_nonstream_success_and_repair():
    """Non-streaming control: verifies stream=false, no stream_options, thinking, usage, and repair."""
    turn = 0

    def handler(req: RecordedHTTPRequest) -> JsonResponse:
        nonlocal turn
        turn += 1
        if turn == 1:
            return JsonResponse(body=chat_completion(
                {"target_id": "skill-wrong", "rationale": "first"}, model=req.body["model"],
                reasoning_content="nonstream-think-1",
                usage={"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
            ))
        return JsonResponse(body=chat_completion(
            {"target_id": "skill-beta", "rationale": "fixed"}, model=req.body["model"],
            reasoning_content="nonstream-think-2",
            usage={"prompt_tokens": 35, "completion_tokens": 12, "total_tokens": 47},
        ))

    with local_openai_server(handler) as (base_url, requests):
        res = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="probe-nonstream", model="deepseek-v4.1-flash-1017",
                     stream=False, output_mode="native", reasoning_effort="none", max_repair_attempts=2),
            system_prompt="Pick a valid target.", user_prompt="Choose target.",
            allowed_ids={"skill-alpha", "skill-beta"},
        ))

    assert len(requests) == 2
    assert all(r.body["stream"] is False and "stream_options" not in r.body for r in requests)
    assert all(r.body["reasoning_effort"] == "none" for r in requests)
    assert res.output == TargetDecision(target_id="skill-beta", rationale="fixed")
    assert [a.thinking for a in res.attempts] == ["nonstream-think-1", "nonstream-think-2"]
    assert (res.run_requests, res.run_total_tokens) == (2, 70)


def test_tool_stream_fragments_validation_and_nonstream():
    """Verify tool mode emits tool schema, merges split SSE name/args, repairs invalid/broken/missing calls, and works non-stream."""
    turn = 0

    def stream_handler(req: RecordedHTTPRequest) -> SseResponse:
        nonlocal turn
        turn += 1
        m = req.body["model"]
        if turn == 1:
            return SseResponse(chunks=[
                sse_chunk(model=m, completion_id="tc-1", role="assistant", tool_calls=[
                    {"index": 0, "id": "call_001", "type": "function", "function": {"name": "submit_", "arguments": ""}},
                ]),
                sse_chunk(model=m, completion_id="tc-1", tool_calls=[{"index": 0, "function": {"name": "decision", "arguments": '{"target_'}}]),
                sse_chunk(model=m, completion_id="tc-1", tool_calls=[{"index": 0, "function": {"arguments": 'id": "skill-unknown", '}}]),
                sse_chunk(model=m, completion_id="tc-1", tool_calls=[{"index": 0, "function": {"arguments": '"rationale": "frag-1"}'}}]),
                sse_chunk(model=m, completion_id="tc-1", finish_reason="tool_calls"),
                sse_usage_chunk(model=m, completion_id="tc-1", prompt_tokens=22, completion_tokens=11),
            ])
        if turn == 2:
            return SseResponse(chunks=[
                sse_chunk(model=m, completion_id="tc-2", role="assistant", tool_calls=[
                    {"index": 0, "id": "call_002", "type": "function", "function": {"name": "submit_decision", "arguments": '{"target_id":'}},
                ]),
                sse_chunk(model=m, completion_id="tc-2", tool_calls=[{"index": 0, "function": {"arguments": " BROKEN"}}]),
                sse_chunk(model=m, completion_id="tc-2", finish_reason="tool_calls"),
            ])
        if turn == 3:
            return SseResponse(chunks=[
                sse_chunk(model=m, completion_id="tc-3", role="assistant", content="Forgot to call tool."),
                sse_chunk(model=m, completion_id="tc-3", finish_reason="stop"),
            ])
        return SseResponse(chunks=[
            sse_chunk(model=m, completion_id="tc-4", role="assistant", tool_calls=[
                {"index": 0, "id": "call_004", "type": "function", "function": {"name": "submit_decision", "arguments": '{"target_id": '}},
            ]),
            sse_chunk(model=m, completion_id="tc-4", tool_calls=[{"index": 0, "function": {"arguments": '"skill-beta", "rationale": "frag-ok"}'}}]),
            sse_chunk(model=m, completion_id="tc-4", finish_reason="tool_calls"),
            sse_usage_chunk(model=m, completion_id="tc-4", prompt_tokens=40, completion_tokens=14, total_tokens=54),
        ])

    with local_openai_server(stream_handler) as (base_url, requests):
        res = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="probe-tool", model="deepseek-v4.1-flash-1017",
                     stream=True, output_mode="tool", max_repair_attempts=4),
            system_prompt="Call submit_decision.", user_prompt="Decide target.",
            allowed_ids={"skill-alpha", "skill-beta"},
        ))

    assert len(requests) == 4
    first = requests[0].body
    assert "response_format" not in first
    assert first["tools"][0]["function"]["name"] == "submit_decision"
    assert first["tools"][0]["function"]["strict"] is True and first["tool_choice"] == "required"
    tool_msgs_2 = [m for m in requests[1].body["messages"] if m["role"] == "tool"]
    assert len(tool_msgs_2) == 1 and tool_msgs_2[0]["tool_call_id"] == "call_001" and "skill-unknown" in tool_msgs_2[0]["content"]
    assert res.attempts[0].tool_calls[0]["name"] == "submit_decision"
    assert res.attempts[0].total_tokens == 33 and res.attempts[1].usage_present is False
    assert res.output == TargetDecision(target_id="skill-beta", rationale="frag-ok")
    assert (res.run_requests, res.run_total_tokens) == (4, 87)

    def nonstream_handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(
            None, model=req.body["model"], finish_reason="tool_calls",
            tool_calls=[{"id": "call_ns_1", "type": "function", "function": {
                "name": "submit_decision",
                "arguments": json.dumps({"target_id": "skill-alpha", "rationale": "nonstream-tool"}),
            }}],
            usage={"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
        ))

    with local_openai_server(nonstream_handler) as (ns_url, ns_requests):
        ns_res = asyncio.run(run_probe_call(
            RoleSpec(base_url=ns_url, api_key="probe-tool-ns", model="deepseek-v4.1-flash-1017", stream=False, output_mode="tool"),
            system_prompt="Call submit_decision.", user_prompt="Decide target.",
            allowed_ids={"skill-alpha", "skill-beta"},
        ))
    assert len(ns_requests) == 1 and ns_requests[0].body["stream"] is False
    assert ns_res.output == TargetDecision(target_id="skill-alpha", rationale="nonstream-tool")


def test_failure_modes_exhaustion_refusal_truncation_and_missing_usage():
    """Cover repair exhaustion, refusal (stream & non-stream), truncation (native & tool), and missing usage."""
    trace: dict[str, Any] = {}
    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", content='{"target_id": "nope", "rationale": "bad"}'),
        sse_chunk(model=req.body["model"], finish_reason="stop"),
    ])) as (base_url, requests):
        with pytest.raises(UnexpectedModelBehavior, match="Exceeded maximum output retries"):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, max_repair_attempts=1),
                system_prompt="Pick.", user_prompt="Go.", allowed_ids={"skill-alpha"}, trace_out=trace,
            ))
    assert len(requests) == 2 and len(trace["attempts"]) == 2
    assert sum(isinstance(m, ModelResponse) for m in trace["messages"]) == 2

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", refusal="Cannot comply "),
        sse_chunk(model=req.body["model"], refusal="with policy."),
        sse_chunk(model=req.body["model"], finish_reason="stop"),
    ])) as (base_url, requests):
        with pytest.raises(ContentFilterError, match="Cannot comply with policy."):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, max_repair_attempts=2),
                system_prompt="Pick.", user_prompt="Go.",
            ))
    assert len(requests) == 1

    with local_openai_server(lambda req: JsonResponse(
        body=chat_completion(None, model=req.body["model"], refusal="Policy block")
    )) as (base_url, requests):
        with pytest.raises(ContentFilterError, match="Policy block"):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=False, max_repair_attempts=2),
                system_prompt="Pick.", user_prompt="Go.",
            ))
    assert len(requests) == 1

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", content='{"target_id": "skill-alpha"'),
        sse_chunk(model=req.body["model"], finish_reason="length"),
    ])) as (base_url, requests):
        with pytest.raises(IncompleteResponseError, match="truncated") as exc_info:
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, max_repair_attempts=0, strict_finish=True),
                system_prompt="Pick.", user_prompt="Go.",
            ))
    assert exc_info.value.kind == "truncated" and len(requests) == 1

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", tool_calls=[
            {"index": 0, "id": "call_trunc", "type": "function", "function": {"name": "submit_decision", "arguments": '{"target_id":'}},
        ]),
        sse_chunk(model=req.body["model"], finish_reason="length"),
    ])) as (base_url, requests):
        with pytest.raises(IncompleteToolCall):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="tool", max_repair_attempts=0),
                system_prompt="Pick.", user_prompt="Go.",
            ))
    assert len(requests) == 1

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", content='{"target_id": "skill-alpha", "rationale": "ok"}'),
        sse_chunk(model=req.body["model"], finish_reason="stop"),
    ])) as (base_url, requests):
        res_sse = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="k", model="m", stream=True),
            system_prompt="Pick.", user_prompt="Go.", allowed_ids={"skill-alpha"},
        ))
    assert len(requests) == 1 and res_sse.attempts[0].usage_present is False and res_sse.run_total_tokens == 0

    with local_openai_server(lambda req: JsonResponse(body=chat_completion(
        {"target_id": "skill-alpha", "rationale": "ok"}, model=req.body["model"], include_usage=False
    ))) as (base_url, requests):
        res_ns = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="k", model="m", stream=False),
            system_prompt="Pick.", user_prompt="Go.", allowed_ids={"skill-alpha"},
        ))
    assert len(requests) == 1 and res_ns.attempts[0].usage_present is False


def test_text_responder_rejects_thinking_only_missing_finish_and_midstream_drop():
    """Responder keeps thinking out of visible text and rejects thinking-only, missing finish_reason, and drops."""
    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", reasoning_content="PRIVATE_COT"),
        sse_chunk(model=req.body["model"], content="Visible "),
        sse_chunk(model=req.body["model"], content="reply."),
        sse_chunk(model=req.body["model"], finish_reason="stop"),
        sse_usage_chunk(model=req.body["model"], prompt_tokens=10, completion_tokens=5, total_tokens=15),
    ])) as (base_url, requests):
        res = asyncio.run(run_probe_call(
            RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", max_repair_attempts=0, strict_finish=True),
            system_prompt="Answer concisely.", user_prompt="Hello", output_model=None,
        ))
    assert len(requests) == 1 and res.output == "Visible reply." and res.attempts[0].thinking == "PRIVATE_COT"

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", reasoning_content="ONLY_THINKING"),
        sse_chunk(model=req.body["model"], finish_reason="stop"),
    ])) as (base_url, requests):
        with pytest.raises(UnexpectedModelBehavior, match="Exceeded maximum output retries"):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", max_repair_attempts=0, strict_finish=True),
                system_prompt="Answer.", user_prompt="Hello", output_model=None,
            ))
    assert len(requests) == 1

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", content="Halfway answer"),
    ])) as (base_url, requests):
        with pytest.raises(IncompleteResponseError, match="finish_reason") as exc_info:
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", max_repair_attempts=0, strict_finish=True),
                system_prompt="Answer.", user_prompt="Hello", output_model=None,
            ))
    assert exc_info.value.kind == "incomplete" and len(requests) == 1

    with local_openai_server(lambda req: SseResponse(chunks=[
        sse_chunk(model=req.body["model"], role="assistant", content="Partial "),
        sse_chunk(model=req.body["model"], content="never sent", finish_reason="stop"),
    ], drop_after=1)) as (base_url, requests):
        with pytest.raises((httpx.RemoteProtocolError, httpx.TransportError)):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", max_repair_attempts=0, strict_finish=True),
                system_prompt="Answer.", user_prompt="Hello", output_model=None,
            ))
    assert len(requests) == 1


def test_shared_deadline_timeout_and_midstream_cancellation():
    """Verify cumulative deadline does not refresh across repairs and cancellation preserves partial state."""
    turn = 0

    def slow_repair_handler(req: RecordedHTTPRequest) -> SseResponse:
        nonlocal turn
        turn += 1
        m = req.body["model"]
        if turn == 1:
            return SseResponse(chunks=[
                sse_chunk(model=m, role="assistant", content='{"target_id": "bad", "rationale": "x"}'),
                sse_chunk(model=m, finish_reason="stop"),
            ], chunk_delay=0.06)
        return SseResponse(chunks=[
            sse_chunk(model=m, role="assistant", content='{"target_id": "skill-alpha", "rationale": "late"}'),
            sse_chunk(model=m, finish_reason="stop"),
        ], chunk_delay=4.0)

    with local_openai_server(slow_repair_handler) as (base_url, requests):
        started = time.monotonic()
        with pytest.raises((TimeoutError, httpx.TimeoutException)):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, timeout_seconds=2.0, max_repair_attempts=2),
                system_prompt="Pick.", user_prompt="Go.", allowed_ids={"skill-alpha"},
            ))
        elapsed = time.monotonic() - started
    assert len(requests) == 2 and elapsed < 3.0

    with local_openai_server(lambda req: SseResponse(
        chunks=[sse_chunk(model=req.body["model"], role="assistant" if i == 0 else None, content="x") for i in range(10)],
        chunk_delay=0.06,
    )) as (base_url, requests):
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            asyncio.run(run_probe_call(
                RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", timeout_seconds=0.25, max_repair_attempts=0),
                system_prompt="Answer.", user_prompt="Trickle.", output_model=None,
            ))
        elapsed = time.monotonic() - started
    assert len(requests) == 1 and elapsed < 0.8

    release_server = threading.Event()

    def blocking_stream(req: RecordedHTTPRequest) -> SseResponse:
        m = req.body["model"]
        return SseResponse(
            chunks=[
                sse_chunk(model=m, role="assistant", content="Partial streamed text"),
                sse_chunk(model=m, content=" never delivered", finish_reason="stop"),
            ],
            wait_event=release_server,
        )

    async def run_and_cancel(base_url: str) -> RunCancelled | None:
        text_started = asyncio.Event()
        task = asyncio.create_task(run_probe_call(
            RoleSpec(base_url=base_url, api_key="k", model="m", stream=True, output_mode="text", max_repair_attempts=0),
            system_prompt="Answer.", user_prompt="Stream slowly.", output_model=None, text_started=text_started,
        ))
        await asyncio.wait_for(text_started.wait(), timeout=5.0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError as exc:
            return RunCancelled.from_cancellation(exc)
        raise AssertionError("Expected CancelledError")

    with local_openai_server(blocking_stream) as (base_url, requests):
        try:
            cancelled = asyncio.run(run_and_cancel(base_url))
        finally:
            release_server.set()
    assert len(requests) == 1 and cancelled is not None
    assert any(
        isinstance(m, ModelResponse) and any(isinstance(p, TextPart) and "Partial streamed text" in p.content for p in m.parts)
        for m in cancelled.all_messages()
    )


def test_two_endpoints_429_retry_and_concurrency_isolation():
    """Verify two endpoints, 429 retry vs output repair separation, missing usage, and concurrent trial isolation."""
    ep_a_calls = 0

    def endpoint_a_handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        nonlocal ep_a_calls
        ep_a_calls += 1
        m = req.body["model"]
        if ep_a_calls == 1:
            return JsonResponse(body={"error": {"message": "rate limited", "type": "rate_limit_error"}},
                                status=429, headers={"retry-after-ms": "1"})
        if ep_a_calls == 2:
            return SseResponse(chunks=[
                sse_chunk(model=m, role="assistant", content='{"target_id": "bad-id", "rationale": "r1"}'),
                sse_chunk(model=m, finish_reason="stop"),
            ])
        return SseResponse(chunks=[
            sse_chunk(model=m, role="assistant", content='{"target_id": "skill-alpha", "rationale": "r2"}'),
            sse_chunk(model=m, finish_reason="stop"),
            sse_usage_chunk(model=m, prompt_tokens=50, completion_tokens=16, total_tokens=66),
        ])

    def endpoint_b_handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(
            "Responder answer from endpoint B", model=req.body["model"],
            usage={"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        ))

    with local_openai_server(endpoint_a_handler) as (url_a, reqs_a), local_openai_server(endpoint_b_handler) as (url_b, reqs_b):
        res_a = asyncio.run(run_probe_call(
            RoleSpec(base_url=url_a, api_key="key-role-learner", model="model-learner", stream=True,
                     output_mode="native", reasoning_effort="low", max_retries=1, max_repair_attempts=2),
            system_prompt="Learner role.", user_prompt="Select ID.", allowed_ids={"skill-alpha"},
        ))
        res_b = asyncio.run(run_probe_call(
            RoleSpec(base_url=url_b, api_key="key-role-responder", model="model-responder", stream=False,
                     output_mode="text", temperature=0.2, reasoning_effort="medium", max_retries=0, max_repair_attempts=0),
            system_prompt="Responder role.", user_prompt="Reply briefly.", output_model=None,
        ))

    assert len(reqs_a) == 3 and len(res_a.http_attempts) == 3
    assert [a["retry_count"] for a in res_a.http_attempts] == [0, 1, 0]
    assert all(r.headers["authorization"] == "Bearer key-role-learner" and r.body["model"] == "model-learner" for r in reqs_a)
    assert res_a.run_requests == 2 and res_a.attempts[0].usage_present is False and res_a.attempts[1].usage_present is True
    assert res_a.run_total_tokens == 66 and res_a.output == TargetDecision(target_id="skill-alpha", rationale="r2")

    assert len(reqs_b) == 1 and reqs_b[0].headers["authorization"] == "Bearer key-role-responder"
    assert reqs_b[0].body["model"] == "model-responder" and reqs_b[0].body["temperature"] == 0.2
    assert reqs_b[0].body["reasoning_effort"] == "medium" and reqs_b[0].body["stream"] is False
    assert res_b.output == "Responder answer from endpoint B"

    barrier = threading.Barrier(4, timeout=5.0)
    in_flight, peak_in_flight, flight_lock = 0, 0, threading.Lock()

    def concurrent_handler(tag: str):
        def _handle(req: RecordedHTTPRequest) -> SseResponse:
            nonlocal in_flight, peak_in_flight
            with flight_lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
            try:
                barrier.wait()
                user_msg = [m for m in req.body["messages"] if m["role"] == "user"][-1]["content"]
                delay = 0.8 if user_msg == "trial-slow" else 0.0
                payload = json.dumps({"target_id": f"id-{user_msg}", "rationale": f"{tag}:{user_msg}"})
                m = req.body["model"]
                return SseResponse(chunks=[
                    sse_chunk(model=m, role="assistant", content=payload[:15]),
                    sse_chunk(model=m, content=payload[15:]),
                    sse_chunk(model=m, finish_reason="stop"),
                    sse_usage_chunk(model=m, prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ], chunk_delay=delay)
            finally:
                with flight_lock:
                    in_flight -= 1
        return _handle

    with local_openai_server(concurrent_handler("A")) as (c_url_a, c_reqs_a), local_openai_server(concurrent_handler("B")) as (c_url_b, c_reqs_b):
        async def run_all() -> list[Any]:
            return list(await asyncio.gather(
                run_probe_call(RoleSpec(base_url=c_url_a, api_key="tok-a1", model="m-a", timeout_seconds=5.0),
                               system_prompt="Echo.", user_prompt="trial-a1", allowed_ids={"id-trial-a1"}),
                run_probe_call(RoleSpec(base_url=c_url_a, api_key="tok-slow", model="m-a", timeout_seconds=0.25),
                               system_prompt="Echo.", user_prompt="trial-slow", allowed_ids={"id-trial-slow"}),
                run_probe_call(RoleSpec(base_url=c_url_b, api_key="tok-b1", model="m-b", timeout_seconds=7.0),
                               system_prompt="Echo.", user_prompt="trial-b1", allowed_ids={"id-trial-b1"}),
                run_probe_call(RoleSpec(base_url=c_url_b, api_key="tok-b2", model="m-b", timeout_seconds=8.0),
                               system_prompt="Echo.", user_prompt="trial-b2", allowed_ids={"id-trial-b2"}),
                return_exceptions=True,
            ))

        results = asyncio.run(run_all())

    assert peak_in_flight == 4 and len(c_reqs_a) == 2 and len(c_reqs_b) == 2
    assert {r.headers["authorization"] for r in c_reqs_a} == {"Bearer tok-a1", "Bearer tok-slow"}
    assert {r.headers["authorization"] for r in c_reqs_b} == {"Bearer tok-b1", "Bearer tok-b2"}
    assert isinstance(results[1], (TimeoutError, httpx.TimeoutException))
    assert [r.output for r in (results[0], results[2], results[3])] == [
        TargetDecision(target_id="id-trial-a1", rationale="A:trial-a1"),
        TargetDecision(target_id="id-trial-b1", rationale="B:trial-b1"),
        TargetDecision(target_id="id-trial-b2", rationale="B:trial-b2"),
    ]
