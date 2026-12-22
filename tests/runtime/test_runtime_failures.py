"""Seam tests for unsent connections, raw termination, partial capture, shared deadlines, cancellation, and redaction."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from typing import Any

from pydantic import BaseModel, ConfigDict
import pytest

from dreamskill import AppConfig, DataError, RoleConfig, RoleDefaults, RolesConfig, TokenUsage
from dreamskill.runtime import CallSpec, ModelCallError, ModelRuntime
from dreamskill.runtime.openai_adapter import AttemptState
from dreamskill.storage.runs import RunArchive, read_call
from tests.runtime.local_openai import (
    JsonResponse,
    RecordedHTTPRequest,
    SseResponse,
    chat_completion,
    local_openai_server,
    sse_chunk,
    sse_usage_chunk,
)


class DecisionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_id: str
    rationale: str


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_unsent_connection_distinguished_from_sent_http_errors(tmp_path, monkeypatch):
    """Refused TCP connections record 0 sent HTTP attempts (status='none'), while 401/429/500 count sent attempts."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-conn-test")
    dead_port = _unused_loopback_port()
    dead_url = f"http://127.0.0.1:{dead_port}/v1"

    archive = RunArchive.create(tmp_path / "runs", run_id="run-conn-vs-http")
    roles_dead = {
        "responder": RoleConfig(
            role="responder",
            base_url=dead_url,
            api_key_env="OPENAI_API_KEY",
            model="m-dead",
            stream=False,
            output_mode=None,
            timeout_seconds=5.0,
            max_retries=1,
        )
    }

    async def call_dead():
        async with ModelRuntime(roles_dead, archive=archive) as runtime:
            with pytest.raises(ModelCallError) as exc_info:
                await runtime.text(
                    "responder",
                    [{"role": "user", "content": "ping"}],
                    call=CallSpec(call_id="c-unsent", kind="use", stage="use", action="respond"),
                )
            return exc_info.value, runtime.usage

    err, usage = asyncio.run(call_dead())
    assert err.kind == "connection_error"
    assert err.usage == TokenUsage(calls=0, missing_usage_calls=0) and err.usage.status == "none"
    assert usage == TokenUsage()
    rec = read_call(archive.run_dir / "calls" / "c-unsent.json")
    assert rec.status == "failed" and len(rec.attempts) == 1
    assert rec.attempts[0].http_attempts == 0
    assert rec.attempts[0].request_messages == [{"role": "user", "content": "ping"}]
    assert rec.usage.status == "none"

    def error_handler(req: RecordedHTTPRequest) -> JsonResponse:
        code = int(req.body["messages"][-1]["content"])
        headers = {"retry-after-ms": "1"} if code in {429, 500} else {}
        return JsonResponse(body={"error": {"message": f"http {code}"}}, status=code, headers=headers)

    with local_openai_server(error_handler) as (url, requests):
        roles_http = {
            "responder": RoleConfig(
                role="responder",
                base_url=url,
                api_key_env="OPENAI_API_KEY",
                model="m-err",
                stream=False,
                output_mode=None,
                timeout_seconds=5.0,
                max_retries=1,
            )
        }

        async def call_http_errors():
            out: dict[int, ModelCallError] = {}
            async with ModelRuntime(roles_http, archive=archive) as runtime:
                for code in (401, 429, 500):
                    with pytest.raises(ModelCallError) as exc_info:
                        await runtime.text(
                            "responder",
                            [{"role": "user", "content": str(code)}],
                            call=CallSpec(call_id=f"c-http-{code}", kind="use", stage="use", action="respond"),
                        )
                    out[code] = exc_info.value
            return out

        errors = asyncio.run(call_http_errors())

    assert len(requests) == 5
    assert errors[401].kind == "auth_error" and errors[401].usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert errors[429].kind == "rate_limit" and errors[429].usage == TokenUsage(calls=2, missing_usage_calls=2)
    assert errors[500].kind == "api_error" and errors[500].usage == TokenUsage(calls=2, missing_usage_calls=2)


def test_raw_termination_refusal_truncation_incomplete_and_thinking_only(tmp_path, monkeypatch):
    """Verify raw termination guards catch refusal, length truncation, missing finish_reason, empty stream, and thinking-only."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-term-test")

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        case = req.body["messages"][-1]["content"]
        model = req.body["model"]
        if case == "ns-refusal":
            return JsonResponse(body=chat_completion(
                None, model=model, finish_reason="stop", refusal="Policy block",
                usage={"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            ))
        if case == "sse-refusal":
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", refusal="Cannot "),
                sse_chunk(model=model, refusal="comply."),
                sse_chunk(model=model, finish_reason="stop"),
            ])
        if case == "content-filter":
            return JsonResponse(body=chat_completion("partial", model=model, finish_reason="content_filter"))
        if case == "ns-length-native":
            return JsonResponse(body=chat_completion(
                '{"target_id": "a"', model=model, finish_reason="length",
                usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            ))
        if case == "sse-length-tool":
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", tool_calls=[
                    {"index": 0, "id": "call_tr", "type": "function", "function": {"name": "DecisionItem", "arguments": '{"target_id":'}},
                ]),
                sse_chunk(model=model, finish_reason="length"),
                sse_usage_chunk(model=model, prompt_tokens=15, completion_tokens=5, total_tokens=20),
            ])
        if case == "ns-missing-finish":
            return JsonResponse(body=chat_completion("Half answer", model=model, finish_reason=None))
        if case == "sse-missing-finish":
            return SseResponse(chunks=[sse_chunk(model=model, role="assistant", content="Halfway stream")])
        if case == "sse-empty-stream":
            return SseResponse(chunks=[])
        if case == "thinking-only-null":
            return JsonResponse(body=chat_completion(None, model=model, reasoning_content="ONLY_THINK", finish_reason="stop"))
        if case == "thinking-only-empty-sse":
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", reasoning_content="SSE_THINK", content=""),
                sse_chunk(model=model, finish_reason="stop"),
            ])
        if case == "unexpected-tool-in-text":
            return JsonResponse(body=chat_completion(
                None,
                model=model,
                finish_reason="tool_calls",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "foo", "arguments": "{}"}}],
            ))
        raise AssertionError(f"unexpected case {case}")

    with local_openai_server(handler) as (url, requests):
        archive = RunArchive.create(tmp_path / "runs", run_id="run-termination")

        async def run_cases() -> dict[str, ModelCallError]:
            results: dict[str, ModelCallError] = {}
            specs: list[tuple[str, RoleConfig, bool]] = [
                ("ns-refusal", RoleConfig(role="learner", base_url=url, model="m", stream=False, output_mode="native", max_retries=0, max_repair_attempts=2), True),
                ("sse-refusal", RoleConfig(role="learner", base_url=url, model="m", stream=True, output_mode="native", max_retries=0, max_repair_attempts=2), True),
                ("content-filter", RoleConfig(role="responder", base_url=url, model="m", stream=False, output_mode=None, max_retries=0), False),
                ("ns-length-native", RoleConfig(role="learner", base_url=url, model="m", stream=False, output_mode="native", max_retries=0, max_repair_attempts=2), True),
                ("sse-length-tool", RoleConfig(role="learner", base_url=url, model="m", stream=True, output_mode="tool", max_retries=0, max_repair_attempts=2), True),
                ("ns-missing-finish", RoleConfig(role="responder", base_url=url, model="m", stream=False, output_mode=None, max_retries=0), False),
                ("sse-missing-finish", RoleConfig(role="responder", base_url=url, model="m", stream=True, output_mode=None, max_retries=0), False),
                ("sse-empty-stream", RoleConfig(role="responder", base_url=url, model="m", stream=True, output_mode=None, max_retries=0), False),
                ("thinking-only-null", RoleConfig(role="responder", base_url=url, model="m", stream=False, output_mode=None, max_retries=0), False),
                ("thinking-only-empty-sse", RoleConfig(role="responder", base_url=url, model="m", stream=True, output_mode=None, max_retries=0), False),
                ("unexpected-tool-in-text", RoleConfig(role="responder", base_url=url, model="m", stream=False, output_mode=None, max_retries=0), False),
            ]
            for case, role_cfg, is_structured in specs:
                async with ModelRuntime({role_cfg.role: role_cfg}, archive=archive) as runtime:
                    with pytest.raises(ModelCallError) as exc_info:
                        if is_structured:
                            await runtime.structured(
                                role_cfg.role,
                                [{"role": "user", "content": case}],
                                DecisionItem,
                                call=CallSpec(call_id=f"c-{case}", kind="learn", stage="decision", action="decide"),
                            )
                        else:
                            await runtime.text(
                                role_cfg.role,
                                [{"role": "user", "content": case}],
                                call=CallSpec(call_id=f"c-{case}", kind="use", stage="use", action="respond"),
                            )
                    results[case] = exc_info.value
            return results

        errs = asyncio.run(run_cases())

    assert len(requests) == 11 + 2 * 2 + 2 * 3
    assert errs["ns-refusal"].kind == "refusal" and errs["ns-refusal"].usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=11, output_tokens=4, total_tokens=15)
    assert errs["sse-refusal"].kind == "refusal" and "Cannot comply." in str(errs["sse-refusal"])
    assert errs["content-filter"].kind == "refusal"
    assert errs["ns-length-native"].kind == "truncated"
    assert errs["ns-length-native"].call_record.attempts[0].response_text == '{"target_id": "a"'
    assert errs["ns-length-native"].usage.total_tokens == 90
    assert errs["sse-length-tool"].kind == "truncated"
    assert errs["sse-length-tool"].call_record.attempts[0].tool_calls[0]["arguments"] == '{"target_id":'
    assert errs["sse-length-tool"].usage.total_tokens == 60
    assert errs["ns-missing-finish"].kind == "incomplete"
    assert errs["ns-missing-finish"].call_record.attempts[0].response_text == "Half answer"
    assert errs["sse-missing-finish"].kind == "incomplete"
    assert errs["sse-missing-finish"].call_record.attempts[0].response_text == "Halfway stream"
    assert errs["sse-empty-stream"].kind == "incomplete" and errs["sse-empty-stream"].usage.calls == 1
    assert errs["thinking-only-null"].kind == "invalid_output"
    assert errs["thinking-only-null"].call_record.attempts[0].reasoning_content == "ONLY_THINK"
    assert errs["thinking-only-empty-sse"].kind == "invalid_output"
    assert errs["thinking-only-empty-sse"].call_record.attempts[0].reasoning_content == "SSE_THINK"
    assert errs["unexpected-tool-in-text"].kind == "invalid_output"


def test_repair_exhaustion_zero_repairs_and_midstream_drop_partial_evidence(tmp_path, monkeypatch):
    """Verify repair exhaustion vs zero-repair failure and mid-stream drop partial capture."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-repair-drop")

    def handler(req: RecordedHTTPRequest) -> SseResponse:
        case = next(message["content"] for message in req.body["messages"] if message["role"] == "user")
        model = req.body["model"]
        if case == "drop":
            return SseResponse(
                chunks=[
                    sse_chunk(model=model, role="assistant", reasoning_content="Partial think", content="Partial "),
                    sse_chunk(model=model, content="never sent", finish_reason="stop"),
                ],
                drop_after=1,
            )
        return SseResponse(chunks=[
            sse_chunk(model=model, role="assistant", content='{"target_id": "nope", "rationale": "still bad"}'),
            sse_chunk(model=model, finish_reason="stop"),
            sse_usage_chunk(model=model, prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ])

    with local_openai_server(handler) as (url, requests):
        archive = RunArchive.create(tmp_path / "runs", run_id="run-repair-drop")

        def reject_all(item: DecisionItem) -> None:
            raise ValueError(f"Unknown target_id {item.target_id!r}")

        async def run_all():
            roles_exhaust = {
                "learner": RoleConfig(
                    role="learner", base_url=url, model="m", stream=True, output_mode="native",
                    max_retries=0, max_repair_attempts=1,
                ),
                "skill_selector": RoleConfig(
                    role="skill_selector", base_url=url, model="m", stream=True, output_mode="native",
                    max_retries=0, max_repair_attempts=0,
                ),
                "responder": RoleConfig(
                    role="responder", base_url=url, model="m", stream=True, output_mode=None, max_retries=0,
                ),
            }
            async with ModelRuntime(roles_exhaust, archive=archive) as runtime:
                with pytest.raises(ModelCallError) as e_exhaust:
                    await runtime.structured(
                        "learner",
                        [{"role": "user", "content": "exhaust"}],
                        DecisionItem,
                        validate=reject_all,
                        call=CallSpec(call_id="c-exhaust", kind="learn", stage="decision", action="decide"),
                    )
                with pytest.raises(ModelCallError) as e_zero:
                    await runtime.structured(
                        "skill_selector",
                        [{"role": "user", "content": "zero"}],
                        DecisionItem,
                        validate=reject_all,
                        call=CallSpec(call_id="c-zero", kind="use", stage="use", action="select"),
                    )
                with pytest.raises(ModelCallError) as e_drop:
                    await runtime.text(
                        "responder",
                        [{"role": "user", "content": "drop"}],
                        call=CallSpec(call_id="c-drop", kind="use", stage="use", action="respond"),
                    )
                return e_exhaust.value, e_zero.value, e_drop.value

        err_exhaust, err_zero, err_drop = asyncio.run(run_all())

    assert len(requests) == 4
    assert err_exhaust.kind == "repair_exhausted" and "Unknown target_id 'nope'" in str(err_exhaust)
    rec_exhaust = read_call(archive.run_dir / "calls" / "c-exhaust.json")
    assert len(rec_exhaust.attempts) == 2
    assert rec_exhaust.attempts[0].parsed_output == {"target_id": "nope", "rationale": "still bad"}
    assert rec_exhaust.attempts[1].repair_feedback is not None
    assert rec_exhaust.usage == TokenUsage(calls=2, missing_usage_calls=0, input_tokens=20, output_tokens=10, total_tokens=30)

    assert err_zero.kind == "invalid_output" and "Unknown target_id 'nope'" in str(err_zero)
    assert len(err_zero.call_record.attempts) == 1

    assert err_drop.kind == "connection_error"
    rec_drop = read_call(archive.run_dir / "calls" / "c-drop.json")
    assert rec_drop.attempts[0].http_attempts == 1 and rec_drop.usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert rec_drop.attempts[0].response_text == "Partial "
    assert rec_drop.attempts[0].reasoning_provided is True and rec_drop.attempts[0].reasoning_content == "Partial think"


def test_shared_deadline_timeout_and_midstream_cancellation_capture_partial_messages(tmp_path, monkeypatch):
    """Verify non-refreshing shared deadline across repairs and deterministic mid-stream cancellation archiving."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-deadline-cancel")
    repair_turn = 0
    release_server = threading.Event()

    def handler(req: RecordedHTTPRequest) -> SseResponse:
        nonlocal repair_turn
        prompt = next(message["content"] for message in req.body["messages"] if message["role"] == "user")
        model = req.body["model"]
        if prompt == "slow-repair":
            repair_turn += 1
            if repair_turn == 1:
                return SseResponse(chunks=[
                    sse_chunk(model=model, role="assistant", content='{"target_id": "bad", "rationale": "r1"}'),
                    sse_chunk(model=model, finish_reason="stop"),
                    sse_usage_chunk(model=model, prompt_tokens=20, completion_tokens=10, total_tokens=30),
                ], chunk_delay=0.05)
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", content='{"target_id": "partial-'),
                sse_chunk(model=model, content='late", "rationale": "r2"}', finish_reason="stop"),
            ], wait_event=release_server)
        if prompt == "cancel-me":
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", reasoning_content="Partial think", content="Partial streamed text"),
                sse_chunk(model=model, content=" never delivered", finish_reason="stop"),
            ], wait_event=release_server)
        return SseResponse(chunks=[
            sse_chunk(model=model, role="assistant", content="Recovered cleanly"),
            sse_chunk(model=model, finish_reason="stop"),
            sse_usage_chunk(model=model, prompt_tokens=5, completion_tokens=3, total_tokens=8),
        ])

    with local_openai_server(handler) as (url, requests):
        archive = RunArchive.create(tmp_path / "runs", run_id="run-deadline-cancel")
        roles = {
            "learner": RoleConfig(
                role="learner", base_url=url, model="m", stream=True, output_mode="native",
                timeout_seconds=0.45, max_retries=0, max_repair_attempts=2,
            ),
            "responder": RoleConfig(
                role="responder", base_url=url, model="m", stream=True, output_mode=None,
                timeout_seconds=5.0, max_retries=0,
            ),
        }

        def require_ok(item: DecisionItem) -> None:
            if item.target_id != "ok":
                raise ValueError("bad id")

        async def run_timeouts():
            async with ModelRuntime(roles, archive=archive) as runtime:
                with pytest.raises(ModelCallError) as e_pre:
                    await runtime.text(
                        "responder",
                        [{"role": "user", "content": "never-sent"}],
                        call=CallSpec(call_id="c-pre-expired", kind="use", stage="use", action="respond"),
                        deadline=time.monotonic() - 1.0,
                    )
                started = time.monotonic()
                with pytest.raises(ModelCallError) as e_shared:
                    await runtime.structured(
                        "learner",
                        [{"role": "user", "content": "slow-repair"}],
                        DecisionItem,
                        validate=require_ok,
                        call=CallSpec(call_id="c-shared-timeout", kind="learn", stage="decision", action="decide"),
                    )
                elapsed = time.monotonic() - started
                return e_pre.value, e_shared.value, elapsed

        try:
            err_pre, err_shared, elapsed = asyncio.run(run_timeouts())
        finally:
            release_server.set()

        assert err_pre.kind == "timeout" and err_pre.usage == TokenUsage() and err_pre.usage.status == "none"
        assert err_shared.kind == "timeout" and elapsed < 1.5
        rec_shared = read_call(archive.run_dir / "calls" / "c-shared-timeout.json")
        assert len(rec_shared.attempts) == 2
        assert rec_shared.attempts[0].usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=20, output_tokens=10, total_tokens=30)
        assert rec_shared.attempts[1].http_attempts == 1 and rec_shared.attempts[1].usage == TokenUsage(calls=1, missing_usage_calls=1)
        assert rec_shared.attempts[1].response_text == '{"target_id": "partial-'
        assert rec_shared.usage == TokenUsage(calls=2, missing_usage_calls=1, input_tokens=20, output_tokens=10, total_tokens=30)

        release_server.clear()
        orig_observe = AttemptState.observe_stream_chunk

        async def run_cancel_and_recover():
            chunk_seen = asyncio.Event()

            def spy_observe(self: AttemptState, chunk: Any) -> None:
                orig_observe(self, chunk)
                if self.text_parts:
                    chunk_seen.set()

            monkeypatch.setattr(AttemptState, "observe_stream_chunk", spy_observe)
            async with ModelRuntime(roles, archive=archive) as runtime:
                task = asyncio.create_task(
                    runtime.text(
                        "responder",
                        [{"role": "user", "content": "cancel-me"}],
                        call=CallSpec(call_id="c-cancel", kind="use", stage="use", action="respond"),
                    )
                )
                await asyncio.wait_for(chunk_seen.wait(), timeout=5.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                monkeypatch.setattr(AttemptState, "observe_stream_chunk", orig_observe)
                recovered = await runtime.text(
                    "responder",
                    [{"role": "user", "content": "after-cancel"}],
                    call=CallSpec(call_id="c-after-cancel", kind="use", stage="use", action="respond"),
                )
                return recovered, runtime.usage

        try:
            recovered, runtime_usage = asyncio.run(run_cancel_and_recover())
        finally:
            release_server.set()

    assert recovered == "Recovered cleanly"
    rec_cancel = read_call(archive.run_dir / "calls" / "c-cancel.json")
    assert rec_cancel.status == "cancelled" and rec_cancel.error is not None and rec_cancel.error.kind == "cancelled"
    assert len(rec_cancel.attempts) == 1 and rec_cancel.attempts[0].status == "cancelled"
    assert rec_cancel.attempts[0].response_text == "Partial streamed text"
    assert rec_cancel.attempts[0].reasoning_provided is True and rec_cancel.attempts[0].reasoning_content == "Partial think"
    assert rec_cancel.attempts[0].http_attempts == 1 and rec_cancel.usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert runtime_usage == TokenUsage(calls=2, missing_usage_calls=1, input_tokens=5, output_tokens=3, total_tokens=8)
    assert len(requests) == 4


def test_input_guards_and_unconfigured_unused_roles(tmp_path, monkeypatch):
    """Verify duplicate call_id, empty messages, missing credentials, and unused-role isolation."""
    monkeypatch.setenv("ONLY_RESPONDER_KEY", "sk-only-responder-key-999")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with local_openai_server(lambda req: JsonResponse(body=chat_completion("hi", model=req.body["model"]))) as (url, requests):
        app_cfg = AppConfig(
            workspace=tmp_path / "ws",
            defaults=RoleDefaults(),
            roles=RolesConfig(
                responder={
                    "base_url": url,
                    "api_key_env": "ONLY_RESPONDER_KEY",
                    "model": "m-resp",
                    "stream": False,
                },
            ),
        )
        archive = RunArchive.create(app_cfg.runs_dir, run_id="run-guards")

        async def check():
            async with ModelRuntime(app_cfg, archive=archive) as runtime:
                with pytest.raises(DataError, match="messages"):
                    await runtime.text("responder", [], call=CallSpec(call_id="c-empty", kind="use", stage="use", action="respond"))
                with pytest.raises(DataError, match="learner"):
                    await runtime.structured(
                        "learner",
                        [{"role": "user", "content": "hi"}],
                        DecisionItem,
                        call=CallSpec(call_id="c-unconf", kind="learn", stage="decision", action="decide"),
                    )
                text = await runtime.text(
                    "responder",
                    [{"role": "user", "content": "ok"}],
                    call=CallSpec(call_id="c-dup", kind="use", stage="use", action="respond"),
                )
                assert text == "hi"
                with pytest.raises(DataError, match="duplicate call_id"):
                    await runtime.text(
                        "responder",
                        [{"role": "user", "content": "again"}],
                        call=CallSpec(call_id="c-dup", kind="use", stage="use", action="respond"),
                    )

        asyncio.run(check())
    assert len(requests) == 1
