from __future__ import annotations
import asyncio
import json
import threading
from typing import Any
from dreamskill import RoleConfig, TokenUsage
from dreamskill.runtime import CallSpec, ModelCallError, ModelRuntime
from dreamskill.storage.runs import RunArchive, read_call
from tests.runtime.local_openai import JsonResponse, RecordedHTTPRequest, SseResponse, chat_completion, local_openai_server, sse_chunk, sse_usage_chunk
from tests.runtime.test_role_delivery import TargetDecision


def test_raw_usage_preserves_explicit_zero_differing_total_and_derives_missing_total(tmp_path, monkeypatch):
    """Preserve explicit zero usage, differing reported total, derived missing total, and missing/malformed usage."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-usage-test")

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        case = req.body["messages"][-1]["content"]
        model = req.body["model"]
        stream = bool(req.body.get("stream"))
        usages: dict[str, tuple[dict[str, Any] | None, bool]] = {
            "explicit-zero": ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, True),
            "differing-total": ({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 25}, True),
            "derived-total": ({"prompt_tokens": 22, "completion_tokens": 11}, True),
            "omitted": (None, False),
            "malformed": ({"prompt_tokens": 10}, True),
        }
        raw_usage, include = usages[case]
        if not stream:
            return JsonResponse(body=chat_completion(
                f"ok:{case}", model=model, usage=raw_usage, include_usage=include,
            ))
        chunks = [
            sse_chunk(model=model, role="assistant", content=f"ok:{case}"),
            sse_chunk(model=model, finish_reason="stop"),
        ]
        if include and raw_usage is not None:
            chunks.append({
                "id": "chatcmpl-u",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": model,
                "choices": [],
                "usage": raw_usage,
            })
        return SseResponse(chunks=chunks)

    with local_openai_server(handler) as (url, _):
        for stream in (True, False):
            roles = {
                "responder": RoleConfig(
                    role="responder",
                    base_url=url,
                    api_key_env="OPENAI_API_KEY",
                    model="m-usage",
                    stream=stream,
                    output_mode=None,
                    max_retries=0,
                )
            }
            archive = RunArchive.create(tmp_path / "runs", run_id=f"usage-stream-{int(stream)}")

            async def run_cases() -> dict[str, TokenUsage]:
                out: dict[str, TokenUsage] = {}
                async with ModelRuntime(roles, archive=archive) as runtime:
                    for case in ("explicit-zero", "differing-total", "derived-total", "omitted", "malformed"):
                        cid = f"c-{case}"
                        text = await runtime.text(
                            "responder",
                            [{"role": "user", "content": case}],
                            call=CallSpec(call_id=cid, kind="use", stage="use", action="respond"),
                        )
                        assert text == f"ok:{case}"
                        out[case] = read_call(archive.run_dir / "calls" / f"{cid}.json").usage
                return out

            got = asyncio.run(run_cases())
            assert got["explicit-zero"] == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=0, output_tokens=0, total_tokens=0)
            assert got["explicit-zero"].status == "complete"
            assert got["differing-total"] == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=10, output_tokens=5, total_tokens=25)
            assert got["derived-total"] == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=22, output_tokens=11, total_tokens=33)
            assert got["omitted"] == TokenUsage(calls=1, missing_usage_calls=1)
            assert got["omitted"].status == "missing"
            assert got["malformed"] == TokenUsage(calls=1, missing_usage_calls=1)


def test_concurrent_trials_share_runtime_with_isolated_attempts_deadlines_and_archives(tmp_path, monkeypatch):
    """Verify concurrent trials on one ModelRuntime overlap (peak==4) without mixing messages, retries, or deadlines."""
    monkeypatch.setenv("KEY_A", "sk-concurrent-a")
    monkeypatch.setenv("KEY_B", "sk-concurrent-b")
    barrier = threading.Barrier(4, timeout=5.0)
    in_flight, peak, lock = 0, 0, threading.Lock()
    retried_once = False

    def make_handler(tag: str):
        def _handle(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
            nonlocal in_flight, peak, retried_once
            user_msg = [m for m in req.body["messages"] if m["role"] == "user"][-1]["content"]
            if user_msg == "trial-retry":
                with lock:
                    if not retried_once:
                        retried_once = True
                        return JsonResponse(
                            body={"error": {"message": "busy"}}, status=429, headers={"retry-after-ms": "1"}
                        )
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
            try:
                barrier.wait()
                delay = 0.8 if user_msg == "trial-slow" else 0.0
                model = req.body["model"]
                payload = json.dumps({"target_id": f"id-{user_msg}", "rationale": f"{tag}:{user_msg}"})
                return SseResponse(
                    chunks=[
                        sse_chunk(model=model, role="assistant", content=payload[:14]),
                        sse_chunk(model=model, content=payload[14:]),
                        sse_chunk(model=model, finish_reason="stop"),
                        sse_usage_chunk(model=model, prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    ],
                    chunk_delay=delay,
                )
            finally:
                with lock:
                    in_flight -= 1
        return _handle

    with (
        local_openai_server(make_handler("A")) as (url_a, reqs_a),
        local_openai_server(make_handler("B")) as (url_b, reqs_b),
    ):
        roles = {
            "learner": RoleConfig(
                role="learner",
                base_url=url_a,
                api_key_env="KEY_A",
                model="m-a",
                stream=True,
                output_mode="native",
                timeout_seconds=5.0,
                max_retries=1,
            ),
            "response_judge": RoleConfig(
                role="response_judge",
                base_url=url_b,
                api_key_env="KEY_B",
                model="m-b",
                stream=True,
                output_mode="native",
                timeout_seconds=5.0,
                max_retries=0,
            ),
        }
        archive = RunArchive.create(tmp_path / "runs", run_id="run-concurrent")

        async def run_all():
            import time

            now = time.monotonic()
            async with ModelRuntime(roles, archive=archive) as runtime:
                results = await asyncio.gather(
                    runtime.structured(
                        "learner",
                        [{"role": "user", "content": "trial-retry"}],
                        TargetDecision,
                        call=CallSpec(call_id="c-retry", kind="learn", stage="verification", action="judge", task_id="t1", repeat_index=0),
                    ),
                    runtime.structured(
                        "learner",
                        [{"role": "user", "content": "trial-slow"}],
                        TargetDecision,
                        call=CallSpec(call_id="c-slow", kind="learn", stage="verification", action="judge", task_id="t1", repeat_index=1),
                        deadline=now + 0.25,
                    ),
                    runtime.structured(
                        "response_judge",
                        [{"role": "user", "content": "trial-b1"}],
                        TargetDecision,
                        call=CallSpec(call_id="c-b1", kind="learn", stage="verification", action="judge", task_id="t2", repeat_index=0),
                    ),
                    runtime.structured(
                        "response_judge",
                        [{"role": "user", "content": "trial-b2"}],
                        TargetDecision,
                        call=CallSpec(call_id="c-b2", kind="learn", stage="verification", action="judge", task_id="t2", repeat_index=1),
                    ),
                    return_exceptions=True,
                )
                return results, runtime.usage

        results, total_usage = asyncio.run(run_all())

    assert peak == 4 and len(reqs_a) == 3 and len(reqs_b) == 2
    assert isinstance(results[1], ModelCallError) and results[1].kind == "timeout"
    assert [results[0], results[2], results[3]] == [
        TargetDecision(target_id="id-trial-retry", rationale="A:trial-retry"),
        TargetDecision(target_id="id-trial-b1", rationale="B:trial-b1"),
        TargetDecision(target_id="id-trial-b2", rationale="B:trial-b2"),
    ]
    rec_retry = read_call(archive.run_dir / "calls" / "c-retry.json")
    rec_slow = read_call(archive.run_dir / "calls" / "c-slow.json")
    rec_b1 = read_call(archive.run_dir / "calls" / "c-b1.json")
    assert rec_retry.attempts[0].http_attempts == 2 and rec_retry.usage.status == "partial"
    assert rec_slow.status == "failed" and rec_slow.error is not None and rec_slow.error.kind == "timeout"
    assert rec_b1.attempts[0].http_attempts == 1 and rec_b1.usage.status == "complete"
    assert total_usage.calls == sum(read_call(archive.run_dir / "calls" / f"{cid}.json").usage.calls for cid in ("c-retry", "c-slow", "c-b1", "c-b2"))
