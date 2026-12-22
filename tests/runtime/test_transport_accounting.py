"""Transport failures must preserve the SDK's retry decision and actual send count."""

import asyncio

import pytest

from dreamskill import RoleConfig, TokenUsage
from dreamskill.runtime import CallSpec, ModelCallError, ModelRuntime
from dreamskill.storage.runs import RunArchive
from tests.runtime.local_openai import SseResponse, local_openai_server


async def failed_delivery(base_url, archive, *, retries):
    role = RoleConfig(
        role="responder", base_url=base_url, api_key_env="TEST_KEY",
        model="m", stream=True, max_retries=retries, timeout_seconds=5,
    )
    async with ModelRuntime({"responder": role}, archive=archive) as runtime:
        with pytest.raises(ModelCallError):
            await runtime.text("responder", [{"role": "user", "content": "hi"}],
                               call=CallSpec(call_id="call", kind="use", stage="use", action="respond"))
        return runtime.usage


def test_truncated_unauthorized_response_does_not_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret")
    archive = RunArchive.create(tmp_path, run_id="unauthorized")
    response = SseResponse(status=401, headers={"x-should-retry": "false"},
                           chunks=[{"error": "unauthorized"}], drop_after=1)
    with local_openai_server(lambda _: response) as (url, requests):
        usage = asyncio.run(failed_delivery(url, archive, retries=1))
    assert len(requests) == 1
    assert usage == TokenUsage(calls=1, missing_usage_calls=1)


def test_rejected_proxy_connect_does_not_count_as_model_request(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.delenv("no_proxy", raising=False)
    archive = RunArchive.create(tmp_path, run_id="proxy")
    methods = []

    async def reject(reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        methods.append(request.split(b" ", 1)[0])
        writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def run():
        async with await asyncio.start_server(reject, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{port}")
            return await failed_delivery("https://model.invalid/v1", archive, retries=0)

    assert asyncio.run(run()) == TokenUsage()
    assert methods == [b"CONNECT"]
