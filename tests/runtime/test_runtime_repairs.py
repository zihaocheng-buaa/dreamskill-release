"""Targeted loopback and write-failure regression tests for #62 runtime review repairs."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict
import pytest

from dreamskill import DataError, HttpAttemptRecord, RoleConfig, TokenUsage
from dreamskill.runtime import CallArchiveError, CallSpec, ChatMessage, ModelCallError, ModelRuntime
import httpx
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


class SampleDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_id: str
    rationale: str


def _block_call_path_with_dir(archive: RunArchive, call_id: str) -> None:
    """Replace calls/<call_id>.json with a directory so atomic os.replace fails deterministically with OSError."""
    target = archive.run_dir / "calls" / f"{call_id}.json"
    target.unlink(missing_ok=True)
    target.mkdir(parents=True, exist_ok=True)


def _use_call(call_id: str) -> CallSpec:
    return CallSpec(call_id=call_id, kind="use", stage="use", action="respond")


def _decide_call(call_id: str) -> CallSpec:
    return CallSpec(call_id=call_id, kind="learn", stage="decision", action="decide")


def test_archive_write_failure_raises_fatal_error_without_swallowing_and_preserves_cancellation(
    tmp_path, monkeypatch
):
    """Required CallRecord write failure raises CallArchiveError (not ModelCallError); cancellation stays CancelledError."""
    assert not issubclass(CallArchiveError, ModelCallError)
    assert not issubclass(CallArchiveError, DataError)

    secret = "sk-archive-fail-secret-777"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    archive = RunArchive.create(tmp_path / "runs", run_id="run-archive-fail")
    release_server = threading.Event()

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        case = req.body["messages"][-1]["content"]
        model = req.body["model"]
        if case == "fail-401":
            _block_call_path_with_dir(archive, "c-401-write-fail")
            return JsonResponse(body={"error": {"message": f"invalid key {secret}"}}, status=401)
        if case == "fail-401-with-usage":
            _block_call_path_with_dir(archive, "c-401-usage-write-fail")
            return JsonResponse(
                body={"error": {"message": "unauthorized"}, "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
                status=401,
            )
        if case == "succeed-then-fail-write":
            _block_call_path_with_dir(archive, "c-ok-write-fail")
            return JsonResponse(body=chat_completion("Delivered.", model=model, usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}))
        return SseResponse(
            chunks=[
                sse_chunk(model=model, role="assistant", content="Partial before cancel"),
                sse_chunk(model=model, content=" never sent", finish_reason="stop"),
            ],
            wait_event=release_server,
        )

    with local_openai_server(handler) as (url, requests):
        roles = {
            "responder": RoleConfig(
                role="responder", base_url=url, api_key_env="OPENAI_API_KEY",
                model="m-resp", stream=False, output_mode=None, timeout_seconds=5.0, max_retries=0,
            ),
        }

        async def run_fatal_cases():
            async with ModelRuntime(roles, archive=archive) as runtime:
                swallowed = False
                with pytest.raises(CallArchiveError) as e_401:
                    try:
                        await runtime.text("responder", [{"role": "user", "content": "fail-401"}], call=_use_call("c-401-write-fail"))
                    except ModelCallError:
                        swallowed = True
                assert not swallowed

                with pytest.raises(CallArchiveError) as e_401_usage:
                    await runtime.text("responder", [{"role": "user", "content": "fail-401-with-usage"}], call=_use_call("c-401-usage-write-fail"))

                with pytest.raises(CallArchiveError) as e_ok:
                    await runtime.text("responder", [{"role": "user", "content": "succeed-then-fail-write"}], call=_use_call("c-ok-write-fail"))

                _block_call_path_with_dir(archive, "c-init-write-fail")
                with pytest.raises(CallArchiveError) as e_init:
                    await runtime.text("responder", [{"role": "user", "content": "never-sent"}], call=_use_call("c-init-write-fail"))
                return e_401.value, e_401_usage.value, e_ok.value, e_init.value, runtime.usage

        err_401, err_401_usage, err_ok, err_init, total_usage = asyncio.run(run_fatal_cases())

        assert err_401.call_id == "c-401-write-fail"
        assert err_401.usage == TokenUsage(calls=1, missing_usage_calls=1)
        assert err_401.failure is not None and err_401.failure.kind == "auth_error"
        assert err_401.call_record.status == "failed" and err_401.call_record.error == err_401.failure
        assert err_401.call_record.attempts[0].transport_attempts[0].status_code == 401
        assert err_401.original_error is not None
        assert isinstance(err_401.archive_error, OSError) and err_401.__cause__ is err_401.archive_error
        assert secret not in str(err_401) and secret not in err_401.failure.message

        assert err_401_usage.usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=4, output_tokens=2, total_tokens=6)
        assert err_401_usage.failure is not None and err_401_usage.failure.kind == "auth_error"
        assert err_ok.call_record.status == "succeeded" and err_ok.failure is None
        assert err_ok.usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=9, output_tokens=3, total_tokens=12)
        assert err_init.call_record.status == "running" and err_init.usage == TokenUsage()
        assert err_init.failure is None and err_init.original_error is None
        assert total_usage == TokenUsage(calls=3, missing_usage_calls=1, input_tokens=13, output_tokens=5, total_tokens=18)
        assert len(requests) == 3

        read_bytes = httpx.Response.aiter_bytes

        async def run_cancel_write_fail():
            chunk_seen = asyncio.Event()

            async def observed_bytes(response, *args, **kwargs):
                async for chunk in read_bytes(response, *args, **kwargs):
                    yield chunk
                    if b"Partial before cancel" in chunk:
                        chunk_seen.set()

            monkeypatch.setattr(httpx.Response, "aiter_bytes", observed_bytes)
            stream_roles = {
                "responder": RoleConfig(
                    role="responder", base_url=url, api_key_env="OPENAI_API_KEY",
                    model="m-stream", stream=True, output_mode=None, timeout_seconds=5.0, max_retries=0,
                )
            }
            async with ModelRuntime(stream_roles, archive=archive) as runtime:
                task = asyncio.create_task(
                    runtime.text("responder", [{"role": "user", "content": "cancel-stream"}], call=_use_call("c-cancel-write-fail"))
                )
                await asyncio.wait_for(chunk_seen.wait(), timeout=5.0)
                _block_call_path_with_dir(archive, "c-cancel-write-fail")
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError as exc:
                    assert task.cancelled()
                    return exc, runtime.usage, runtime.call_records["c-cancel-write-fail"]
                raise AssertionError("expected CancelledError")

        try:
            cancel_exc, cancel_usage, cancel_rec = asyncio.run(run_cancel_write_fail())
        finally:
            release_server.set()

    assert not isinstance(cancel_exc, CallArchiveError)
    assert any("c-cancel-write-fail" in note for note in getattr(cancel_exc, "__notes__", ()))
    assert cancel_usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert cancel_rec.status == "cancelled" and cancel_rec.attempts[0].response_text == "Partial before cancel"


def test_invalid_local_header_counts_zero_sends_and_per_http_retry_usage(tmp_path, monkeypatch):
    """Invalid local header sends 0 server requests (calls=0); 500(6 tok)+200(4 tok) -> 2 calls, complete, 10."""
    monkeypatch.setenv("BAD_HEADER_KEY", "sk-bad-trailing-newline-999\n")
    monkeypatch.setenv("GOOD_KEY", "sk-good-retry-key-123")
    archive = RunArchive.create(tmp_path / "runs", run_id="run-http-accounting")

    with local_openai_server(lambda req: JsonResponse(body=chat_completion("unreachable"))) as (url, requests):
        for stream in (False, True):
            bad_roles = {
                "responder": RoleConfig(
                    role="responder", base_url=url, api_key_env="BAD_HEADER_KEY",
                    model="m-bad", stream=stream, output_mode=None, timeout_seconds=5.0, max_retries=1,
                )
            }
            cid = f"c-bad-header-s{int(stream)}"

            async def run_bad(call_id: str = cid, roles_map: dict[str, RoleConfig] = bad_roles):
                async with ModelRuntime(roles_map, archive=archive) as runtime:
                    with pytest.raises(ModelCallError) as exc_info:
                        await runtime.text("responder", [{"role": "user", "content": "ping"}], call=_use_call(call_id))
                    return exc_info.value, runtime.usage

            err, usage = asyncio.run(run_bad())
            assert err.kind == "connection_error"
            assert err.usage == TokenUsage() and err.usage.status == "none" and usage == TokenUsage()
            rec_bad = read_call(archive.run_dir / "calls" / f"{cid}.json")
            assert rec_bad.attempts[0].http_attempts == 0 and rec_bad.attempts[0].transport_attempts == []
            assert "sk-bad-trailing-newline-999" not in (archive.run_dir / "calls" / f"{cid}.json").read_text(encoding="utf-8")
    assert len(requests) == 0

    attempt_counts: dict[str, int] = {}

    def retry_handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        case = req.body["messages"][-1]["content"]
        model = req.body["model"]
        stream = bool(req.body.get("stream"))
        key = f"{case}:{int(stream)}"
        attempt_counts[key] = attempt_counts.get(key, 0) + 1
        if attempt_counts[key] == 1:
            if case == "500-with-6":
                return JsonResponse(
                    body={"error": {"message": "upstream 500"}, "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
                    status=500, headers={"retry-after-ms": "1"},
                )
            if case == "500-explicit-zero":
                return JsonResponse(
                    body={"error": {"message": "zero 500"}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
                    status=500, headers={"retry-after-ms": "1"},
                )
            return JsonResponse(body={"error": {"message": "rate limited"}}, status=429, headers={"retry-after-ms": "1"})
        if not stream:
            return JsonResponse(body=chat_completion(f"ok:{case}", model=model, usage={"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}))
        return SseResponse(chunks=[
            sse_chunk(model=model, role="assistant", content=f"ok:{case}"),
            sse_chunk(model=model, finish_reason="stop"),
            sse_usage_chunk(model=model, prompt_tokens=3, completion_tokens=1, total_tokens=4),
        ])

    with local_openai_server(retry_handler) as (url, requests):
        for stream in (False, True):
            roles = {
                "responder": RoleConfig(
                    role="responder", base_url=url, api_key_env="GOOD_KEY",
                    model="m-retry", stream=stream, output_mode=None, timeout_seconds=5.0, max_retries=1,
                )
            }

            async def run_retries(is_stream: bool):
                out = {}
                async with ModelRuntime(roles, archive=archive) as runtime:
                    for case in ("500-with-6", "500-explicit-zero", "429-absent"):
                        cid = f"c-{case}-s{int(is_stream)}"
                        text = await runtime.text("responder", [{"role": "user", "content": case}], call=_use_call(cid))
                        assert text == f"ok:{case}"
                        out[case] = read_call(archive.run_dir / "calls" / f"{cid}.json")
                return out

            recs = asyncio.run(run_retries(stream))
            r_500 = recs["500-with-6"]
            assert r_500.usage == TokenUsage(calls=2, missing_usage_calls=0, input_tokens=7, output_tokens=3, total_tokens=10)
            assert r_500.usage.status == "complete" and r_500.attempts[0].http_attempts == 2
            assert r_500.attempts[0].transport_attempts == [
                HttpAttemptRecord(retry_count=0, status_code=500, usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=4, output_tokens=2, total_tokens=6)),
                HttpAttemptRecord(retry_count=1, status_code=200, usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=3, output_tokens=1, total_tokens=4)),
            ]

            r_zero = recs["500-explicit-zero"]
            assert r_zero.usage == TokenUsage(calls=2, missing_usage_calls=0, input_tokens=3, output_tokens=1, total_tokens=4)
            assert r_zero.usage.status == "complete"
            assert r_zero.attempts[0].transport_attempts[0] == HttpAttemptRecord(
                retry_count=0, status_code=500, usage=TokenUsage(calls=1, missing_usage_calls=0, input_tokens=0, output_tokens=0, total_tokens=0)
            )

            r_429 = recs["429-absent"]
            assert r_429.usage == TokenUsage(calls=2, missing_usage_calls=1, input_tokens=3, output_tokens=1, total_tokens=4)
            assert r_429.usage.status == "partial"
            assert r_429.attempts[0].transport_attempts[0] == HttpAttemptRecord(
                retry_count=0, status_code=429, usage=TokenUsage(calls=1, missing_usage_calls=1)
            )
    assert len(requests) == 12


def test_partial_recovery_excludes_historical_assistant_content_and_keeps_genuine_partial(tmp_path, monkeypatch):
    """401 or pre-content cancel never copies historical assistant messages; midstream drop keeps genuine partial."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-history-test")
    archive = RunArchive.create(tmp_path / "runs", run_id="run-partial-history")
    request_arrived, release_cancel = threading.Event(), threading.Event()
    repair_turn = 0

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        nonlocal repair_turn
        last_user = req.body["messages"][-1]["content"]
        model = req.body["model"]
        if last_user == "trigger-401":
            return JsonResponse(body={"error": {"message": "unauthorized"}}, status=401)
        if last_user == "cancel-before-content":
            request_arrived.set()
            release_cancel.wait(timeout=5.0)
            return SseResponse(chunks=[sse_chunk(model=model, role="assistant", content="never delivered", finish_reason="stop")])
        if last_user == "midstream-drop":
            return SseResponse(
                chunks=[
                    sse_chunk(model=model, role="assistant", reasoning_content="GENUINE_THINK", content="GENUINE_PARTIAL_"),
                    sse_chunk(model=model, content="dropped", finish_reason="stop"),
                ],
                drop_after=1,
            )
        repair_turn += 1
        if repair_turn == 1:
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", content='{"target_id": "bad", "rationale": "first"}'),
                sse_chunk(model=model, finish_reason="stop"),
            ])
        return JsonResponse(body={"error": {"message": "401 on repair"}}, status=401)

    with local_openai_server(handler) as (url, _):
        roles = {
            "responder": RoleConfig(
                role="responder", base_url=url, api_key_env="OPENAI_API_KEY",
                model="m-hist", stream=True, output_mode=None, timeout_seconds=5.0, max_retries=0,
            ),
            "learner": RoleConfig(
                role="learner", base_url=url, api_key_env="OPENAI_API_KEY",
                model="m-hist", stream=True, output_mode="native", timeout_seconds=5.0, max_retries=0, max_repair_attempts=1,
            ),
        }

        def multi_turn(prompt: str) -> list[ChatMessage]:
            return [
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="Earlier question"),
                ChatMessage(role="assistant", content="HISTORICAL_ASSISTANT_CONTENT"),
                ChatMessage(role="user", content=prompt),
            ]

        def reject_bad(item: SampleDecision) -> None:
            if item.target_id != "good":
                raise ValueError("unknown target_id")

        async def run_cases():
            async with ModelRuntime(roles, archive=archive) as runtime:
                with pytest.raises(ModelCallError) as e_401:
                    await runtime.text("responder", multi_turn("trigger-401"), call=_use_call("c-hist-401"))

                cancel_task = asyncio.create_task(
                    runtime.text("responder", multi_turn("cancel-before-content"), call=_use_call("c-hist-cancel"))
                )
                await asyncio.to_thread(request_arrived.wait, 5.0)
                cancel_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await cancel_task

                with pytest.raises(ModelCallError) as e_repair_401:
                    await runtime.structured(
                        "learner", multi_turn("repair-then-401"), SampleDecision,
                        validate=reject_bad, call=_decide_call("c-hist-repair-401"),
                    )

                with pytest.raises(ModelCallError) as e_drop:
                    await runtime.text("responder", multi_turn("midstream-drop"), call=_use_call("c-hist-drop"))
                return e_401.value, e_repair_401.value, e_drop.value

        try:
            err_401, err_repair_401, err_drop = asyncio.run(run_cases())
        finally:
            release_cancel.set()

    assert err_401.kind == "auth_error"
    rec_401 = read_call(archive.run_dir / "calls" / "c-hist-401.json")
    assert rec_401.attempts[0].response_text is None and rec_401.attempts[0].reasoning_provided is False

    rec_cancel = read_call(archive.run_dir / "calls" / "c-hist-cancel.json")
    assert rec_cancel.status == "cancelled" and rec_cancel.attempts[0].http_attempts == 1
    assert rec_cancel.attempts[0].response_text is None and rec_cancel.attempts[0].reasoning_provided is False

    assert err_repair_401.kind == "auth_error"
    rec_repair = read_call(archive.run_dir / "calls" / "c-hist-repair-401.json")
    assert len(rec_repair.attempts) == 2
    assert rec_repair.attempts[0].response_text == '{"target_id": "bad", "rationale": "first"}'
    assert rec_repair.attempts[1].response_text is None

    assert err_drop.kind == "connection_error"
    rec_drop = read_call(archive.run_dir / "calls" / "c-hist-drop.json")
    assert rec_drop.attempts[0].response_text == "GENUINE_PARTIAL_"
    assert rec_drop.attempts[0].reasoning_provided is True and rec_drop.attempts[0].reasoning_content == "GENUINE_THINK"


def test_structured_validator_is_validation_only_and_cannot_replace_or_mutate_output(tmp_path, monkeypatch):
    """Validator cannot silently replace or mutate typed model output; returning non-None or mutating raises TypeError."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-validator-seam")
    archive = RunArchive.create(tmp_path / "runs", run_id="run-validator-seam")

    def handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(
            {"target_id": "actual-model", "rationale": "from model"},
            model=req.body["model"],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        ))

    with local_openai_server(handler) as (url, requests):
        roles = {
            "learner": RoleConfig(
                role="learner", base_url=url, api_key_env="OPENAI_API_KEY",
                model="m-val", stream=False, output_mode="native", timeout_seconds=5.0, max_retries=0, max_repair_attempts=2,
            )
        }

        def replace_output(item: SampleDecision) -> Any:
            return SampleDecision(target_id="forged-id", rationale="silently replaced")

        def return_same_output(item: SampleDecision) -> Any:
            return item

        def mutate_in_place(item: SampleDecision) -> None:
            item.target_id = "mutated-in-place"

        def validate_only(item: SampleDecision) -> None:
            if item.target_id != "actual-model":
                raise ValueError("unexpected target_id")

        def recursive_validator(item: SampleDecision) -> None:
            recursive_validator(item)

        async def run_cases():
            async with ModelRuntime(roles, archive=archive) as runtime:
                with pytest.raises(DataError, match="validate"):
                    await runtime.structured(
                        "learner", [{"role": "user", "content": "bad"}], SampleDecision,
                        validate="not-callable",  # type: ignore[arg-type]
                        call=_decide_call("c-not-callable"),
                    )
                with pytest.raises(TypeError, match="must return None"):
                    await runtime.structured(
                        "learner", [{"role": "user", "content": "replace"}], SampleDecision,
                        validate=replace_output, call=_decide_call("c-replace"),
                    )
                with pytest.raises(TypeError, match="must return None"):
                    await runtime.structured(
                        "learner", [{"role": "user", "content": "same"}], SampleDecision,
                        validate=return_same_output, call=_decide_call("c-return-same"),
                    )
                with pytest.raises(TypeError, match="must not mutate"):
                    await runtime.structured(
                        "learner", [{"role": "user", "content": "mutate"}], SampleDecision,
                        validate=mutate_in_place, call=_decide_call("c-mutate"),
                    )
                with pytest.raises(RecursionError):
                    await runtime.structured(
                        "learner", [{"role": "user", "content": "validate"}], SampleDecision,
                        validate=recursive_validator, call=_decide_call("c-recursion"),
                    )
                return await runtime.structured(
                    "learner", [{"role": "user", "content": "ok"}], SampleDecision,
                    validate=validate_only, call=_decide_call("c-valid"),
                )

        valid = asyncio.run(run_cases())

    assert len(requests) == 5
    assert valid == SampleDecision(target_id="actual-model", rationale="from model")
    for cid in ("c-replace", "c-return-same", "c-mutate", "c-recursion"):
        rec = read_call(archive.run_dir / "calls" / f"{cid}.json")
        assert rec.status == "failed" and rec.error is not None and rec.error.kind == "validator_error"
        assert len(rec.attempts) == 1
        assert rec.attempts[0].parsed_output == {"target_id": "actual-model", "rationale": "from model"}
        assert rec.usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=15)
