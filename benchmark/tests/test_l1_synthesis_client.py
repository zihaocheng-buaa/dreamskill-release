import asyncio
import json

import httpx
import pytest
from openai import APIError, APIStatusError, AsyncOpenAI

from benchmark.l1_synthesis.client import Client


def api_with_transport(handler):
    return AsyncOpenAI(
        base_url="https://test.invalid/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def completion(content, finish_reason="stop"):
    return httpx.Response(200, json={"choices": [
        {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
    ]})


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def retry_sleeps(monkeypatch):
    sleeps = []

    async def record_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    return sleeps


def test_client_wire_modes_cache_and_shared_api(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []
    repaired = 'Here is the JSON:\n```json\n{"ok": true,}\n```'

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        return completion(repaired if "response_format" in body else " Plain text. ")

    system, user = "Summarize", "Déjà vu."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    async def run():
        async with api_with_transport(handler) as api:
            async with Client(tmp_path, api=api, stream=False) as client:
                assert client.api is api
                assert await client.ask("extract", "Extract", {"id": 1}) == {"ok": True}
                assert await client.ask("extract", "Extract", {"id": 1}) == {"ok": True}
                assert await client.ask_messages("shared", messages) == repaired
                assert await client.ask_messages("shared", messages) == repaired
                for _ in range(2):
                    assert await client.ask_text("shared", system, user) == " Plain text. "
            assert not api.is_closed()
            async with Client(tmp_path, api=api, stream=False) as client:
                for _ in range(2):
                    assert await client.ask_text("shared", system, user, cache=True) == " Plain text. "
                assert await client.ask_messages("shared", messages) == repaired
            assert not api.is_closed()

    asyncio.run(run())
    assert len(calls) == 5
    assert calls[0]["messages"] == [
        {"role": "system", "content": "Extract\nReturn exactly one JSON object."},
        {"role": "user", "content": '{"id": 1}'},
    ]
    assert all(call["messages"] == messages for call in calls[1:])
    assert all(call["response_format"] == {"type": "json_object"} for call in calls[:2])
    assert all("response_format" not in call for call in calls[2:])
    assert all(call["reasoning_effort"] == "high" for call in calls)
    assert len(read_log(tmp_path / "api_metrics.jsonl")) == len(calls)


def test_client_closes_owned_api(tmp_path):
    async def run():
        client = Client(tmp_path, base_url="https://test.invalid/v1", api_key="test")
        async with client as entered:
            assert entered is client
            assert not client.api.is_closed()
        assert client.api.is_closed()

    asyncio.run(run())


def test_stream_deadline_closes_stalled_response_and_retries(tmp_path, retry_sleeps):
    closed = []

    class StalledStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            await asyncio.Event().wait()

        async def aclose(self):
            closed.append(True)

    def handler(request):
        if not closed:
            return httpx.Response(200, stream=StalledStream(), headers={"Content-Type": "text/event-stream"})
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        chunk["choices"] = [{"index": 0, "delta": {"content": "Recovered."}, "finish_reason": "stop"}]
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                              headers={"Content-Type": "text/event-stream"})

    async def run():
        async with api_with_transport(handler) as api:
            client = Client(tmp_path, api=api, request_deadline_seconds=0.05)
            assert await asyncio.wait_for(client.ask_text("probe", "System", "User"), timeout=1) == "Recovered."

    asyncio.run(run())
    assert closed == [True] and retry_sleeps == [5.0]
    logs = read_log(tmp_path / "api_metrics.jsonl")
    assert [row["failure"] for row in logs] == ["TimeoutError", None]
    assert logs[0]["missing_usage"]


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504, 524, 400, 401])
def test_text_client_http_statuses(tmp_path, status, retry_sleeps):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(status, json={"error": {"message": "request failed"}})
        return completion("Recovered.")

    retryable = status >= 500 or status in {408, 409, 429}

    async def run():
        async with api_with_transport(handler) as api:
            async with Client(tmp_path, api=api, stream=False) as client:
                client.stage = "3"
                if retryable:
                    assert await client.ask_text("probe", "System", "User") == "Recovered."
                else:
                    with pytest.raises(APIStatusError) as exc:
                        await client.ask_text("probe", "System", "User")
                    assert exc.value.status_code == status

    asyncio.run(run())
    assert len(calls) == (2 if retryable else 1)
    assert all("response_format" not in call for call in calls)
    assert retry_sleeps == ([5.0] if retryable else [])
    first, *retries = read_log(tmp_path / "api_metrics.jsonl")
    assert first["stage"] == "3" and first["label"] == "probe"
    assert first["failure"] and first["retry"] is False and first["missing_usage"] is True
    if retryable:
        retry, = retries
        assert retry["retry"] and retry["failure"] is None and retry["missing_usage"]
        assert retry["input_tokens"] is None and retry["output_tokens"] is None


@pytest.mark.parametrize("recover", [True, False])
def test_stream_api_error_retries_and_records_usage(tmp_path, recover, retry_sleeps):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        chunks = [dict(chunk, choices=[{"index": 0, "delta": {"content": '{"ok": '}, "finish_reason": None}])]
        if len(calls) < 4 or not recover:
            chunks.append({"error": {"message": "mid-stream failure"}})
        else:
            chunks.append(dict(chunk, choices=[
                {"index": 0, "delta": {"content": "true}"}, "finish_reason": "stop"}
            ]))
            chunks.append(dict(chunk, choices=[], usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}))
        stream = "".join(f"data: {json.dumps(part)}\n\n" for part in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=stream, headers={"Content-Type": "text/event-stream"})

    async def run():
        async with api_with_transport(handler) as api:
            client = Client(tmp_path, api=api)
            if recover:
                assert await client.ask("extract", "Extract", {"id": 1}) == {"ok": True}
            else:
                with pytest.raises(APIError, match="mid-stream failure"):
                    await client.ask("extract", "Extract", {"id": 1})

    asyncio.run(run())
    assert retry_sleeps == [5.0, 10.0, 15.0]
    assert len(calls) == 4
    assert all(call["stream"] is True and call["stream_options"] == {"include_usage": True} for call in calls)
    metrics = read_log(tmp_path / "api_metrics.jsonl")
    assert [row["retry"] for row in metrics] == [False, True, True, True]
    assert [row["failure"] for row in metrics] == ["APIError"] * 3 + [None if recover else "APIError"]
    assert metrics[-1]["missing_usage"] is not recover
    assert metrics[-1]["input_tokens"] == (11 if recover else None)
    assert metrics[-1]["output_tokens"] == (7 if recover else None)
    assert all(row["elapsed_seconds"] >= 0 for row in metrics)


@pytest.mark.parametrize("content", ["not json at all", "   ", "[1, 2]", '{"ok": NaN}'])
def test_client_rejects_invalid_json_object(tmp_path, content):
    async def run():
        async with api_with_transport(lambda _: completion(content)) as api:
            with pytest.raises(ValueError):
                await Client(tmp_path, api=api, stream=False).ask("extract", "Extract", {"id": 1})

    asyncio.run(run())
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize(("content", "reason", "error"), [
    (None, "stop", "empty plain-text response"),
    ("   ", "stop", "empty plain-text response"),
    ("Truncated.", "length", "incomplete response: length"),
])
def test_client_rejects_invalid_plain_text(tmp_path, content, reason, error):
    async def run():
        async with api_with_transport(lambda _: completion(content, reason)) as api:
            with pytest.raises(ValueError, match=error):
                await Client(tmp_path, api=api, stream=False).ask_text("probe", "System", "User", cache=True)

    asyncio.run(run())
    assert not (tmp_path / "calls").exists()
    assert read_log(tmp_path / "api_metrics.jsonl")[0]["failure"] == "ValueError"


def test_ask_messages_json_mode_is_per_request_and_part_of_cache_key(tmp_path):
    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        return completion('{"ok":true}' if "response_format" in body else "plain reply")

    async def run():
        async with api_with_transport(respond) as api:
            client = Client(tmp_path, api=api, stream=False)
            messages = [dict(role="user", content="Reply")]
            assert await client.ask_messages("one", messages) == '{"ok":true}'
            assert await client.ask_messages("one", messages, json_mode=False) == "plain reply"
            assert await client.ask_messages("one", messages) == '{"ok":true}'
            assert await client.ask_messages("two", messages) == '{"ok":true}'

    asyncio.run(run())
    assert ["response_format" in body for body in bodies] == [True, False, True]
