"""Transport failures, private metadata, and cross-task accounting boundaries."""

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import threading

import httpx
from openai import APIStatusError, AsyncOpenAI
import pytest
from pydantic import ValidationError

from dreamskill_eval.models import ModelCallError, ModelServices, ModelSettings, summarize_calls
from eval._client import StrictSchemaModel, StructuredLLMClient
from tests.eval.helpers import LocalOpenAIServer, chat_completion, clean_subprocess_env

MESSAGES = [{"role": "user", "content": "sensitive-prompt"}]


class Reply(StrictSchemaModel):
    answer: str


@contextmanager
def _http_server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join(3)


def test_offline_settings_validate_explicit_policy_and_hide_invalid_values(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert ModelSettings.model_validate({"model": "model", "thinking": False}).model_dump()["thinking"] is False
    for fields in (
        {}, {"thinking": "false"}, {"thinking": False, "reasoning_effort": "none"},
        {"thinking": False, "stream": True}, {"thinking": False, "api_key": "sensitive"},
        {"thinking": False, "base_url": "http://user:sensitive@localhost/v1"},
    ):
        with pytest.raises(ValidationError) as error:
            ModelSettings(model="model", **fields)
        assert "sensitive" not in str(error.value)


def test_standalone_eval_does_not_load_the_runner_or_method_sdks(tmp_path):
    probe = """
import eval, importlib, pkgutil, sys
for mod in pkgutil.walk_packages(eval.__path__, 'eval.'):
    importlib.import_module(mod.name)
assert not {'dreamskill_eval', 'dreamskill', 'benchmark', 'examples', 'pydantic_ai'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", probe], cwd=tmp_path, env=clean_subprocess_env(), check=True)


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("LOCAL_FAKE_KEY", "sensitive-key")
    monkeypatch.setattr("dreamskill_eval.models.RETRY_DELAYS", (0, 0, 0))
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0, 0, 0))

    def create(url, record=None):
        config = ModelSettings(
            model="model", thinking=False, base_url=url, api_key_env="LOCAL_FAKE_KEY", max_retries=1,
        )
        return ModelServices(config, config, record=record)

    return create


@pytest.mark.parametrize("method,exception", [(True, TimeoutError), (False, ValueError)])
def test_evidence_failure_cannot_replay_a_completed_request(services, method, exception):
    def reject(row):
        row.clear()
        raise exception("record failed")

    async def run(url):
        async with services(url, reject) as models, StructuredLLMClient(models.simulator) as client:
            with pytest.raises(RuntimeError, match="evidence") as failure:
                if method:
                    with models.scope("learning"):
                        await models.method.complete("answer", MESSAGES)
                else:
                    with models.environment("learning"):
                        await client.call_structured("prompt", {}, Reply)
            assert isinstance(failure.value.__cause__, exception)
            assert len(models.records) == 1
            assert models.records[0]["status"] == "succeeded" and models.records[0]["usage"]["calls"] == 1

    with LocalOpenAIServer(lambda _: chat_completion('{"answer":"ok"}', model="model")) as server:
        asyncio.run(run(server.base_url))
    assert len(server.requests) == 1


def test_managed_redirects_never_resend_to_a_new_endpoint(services):
    hits = []

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(self.path)
            self.send_response(307)
            self.send_header("Location", destination.base_url + "/chat/completions")
            self.end_headers()

        def log_message(self, *args):
            pass

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("terminal"), pytest.raises(ModelCallError, match="307"):
                await models.method.complete("answer", MESSAGES)
            with models.environment("terminal"):
                _, error, meta, usage = await client.call_structured("prompt", {}, Reply)
            assert "307" in error and meta["attempts"] == usage.calls == 1
            assert [row["status_code"] for row in models.records] == [307, 307]

    with (
        LocalOpenAIServer(lambda _: chat_completion("unexpected")) as destination,
        _http_server(Redirect) as url,
    ):
        asyncio.run(run(url))
    assert hits == ["/v1/chat/completions"] * 2 and destination.requests == []


def test_untrusted_metadata_and_error_payloads_cannot_enter_evidence(services):
    reply = chat_completion("sensitive-reply", model="model")
    reply["choices"][0]["message"]["role"] = "sensitive-key"
    reply["choices"][0]["message"]["tool_calls"] = 1
    error = (400, {"error": {"message": "sensitive-key sensitive-echo"}})
    responses = iter([reply, error])

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning"):
                async with httpx.AsyncClient(transport=models.method.transport("extract")) as sdk:
                    result = await sdk.post("http://managed.invalid/chat/completions", json={
                        "model": "model", "messages": MESSAGES, "tool_choice": "sensitive-echo",
                        "temperature": "sensitive-echo", "response_format": {"type": "sensitive-echo"},
                    })
                    assert result.status_code >= 400 and "sensitive-" not in result.text
            with models.environment("learning"):
                parsed, reason, meta, _ = await client.call_structured("sensitive-input", {}, Reply)
            assert parsed is None and "400" in reason
            assert "sensitive-" not in json.dumps([models.records, reason, meta])
            assert len(models.records) == 2
            assert models.records[0]["response"]["message"]["role"] == "unknown"

    with LocalOpenAIServer(lambda _: next(responses)) as server:
        asyncio.run(run(server.base_url))


def test_concurrent_callbacks_retain_their_own_purpose_and_session(services):
    async def run(url):
        async with services(url) as models:
            async def invoke(phase, turn):
                with models.scope(phase, session_id=f"s{turn}", turn=turn, purpose="update") as scope:
                    await models.method.complete(f"role{turn}", MESSAGES)
                assert scope.usage.calls == 1

            await asyncio.gather(invoke("terminal", 1), invoke("learning", 2))
            return {r["role"]: (r["session_id"], r["turn"], r["bucket"]) for r in models.records}

    with LocalOpenAIServer(lambda _: chat_completion("answer", model="model")) as server:
        assert asyncio.run(run(server.base_url)) == {
            "role1": ("s1", 1, "terminal"), "role2": ("s2", 2, "learning_update"),
        }


@pytest.mark.parametrize("field", ["content", "metadata"])
def test_successful_http_payload_cannot_echo_an_endpoint_credential_to_a_caller(services, field):
    reply = chat_completion('{"answer":"sensitive-key"}' if field == "content" else '{"answer":"ok"}', model="model")
    if field == "metadata":
        reply["system_fingerprint"] = "gateway: sensitive-key"

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning"):
                async with httpx.AsyncClient(transport=models.method.transport("answer")) as sdk:
                    result = await sdk.post("http://managed.invalid/chat/completions", json={
                        "model": "model", "messages": MESSAGES,
                    })
                    assert result.status_code == 502 and "sensitive-key" not in result.text
            with models.environment("learning"):
                parsed, reason, meta, usage = await client.call_structured("input", {}, Reply)
            assert parsed is None and "credential" in reason and usage.calls == 1
            assert "sensitive-key" not in json.dumps([models.records, reason, meta])
            assert [r["status"] for r in models.records] == ["failed", "failed"]

    with LocalOpenAIServer(lambda _: reply) as server:
        asyncio.run(run(server.base_url))
    assert len(server.requests) == 2


def test_partial_token_fields_survive_without_inferring_the_missing_amount(services):
    reply = chat_completion("ok", model="model")
    reply["usage"] = {"prompt_tokens": 9, "completion_tokens": False}

    async def run(url):
        async with services(url) as models:
            with models.scope("terminal"):
                await models.method.complete("answer", MESSAGES)
        return models.records

    with LocalOpenAIServer(lambda _: reply) as server:
        rows = asyncio.run(run(server.base_url))
    totals = summarize_calls(rows)["terminal"]
    assert totals["missing_usage_calls"] == 1
    assert totals["input_tokens"] == 9 and totals["output_tokens"] is None and totals["total_tokens"] is None


def test_short_credential_in_protocol_key_is_not_an_echo(services, monkeypatch):
    monkeypatch.setenv("LOCAL_FAKE_KEY", "x")
    reply = chat_completion('{"answer":"ok"}', model="model")
    assert json.dumps(reply).count("x") == 1 and "index" in reply["choices"][0]

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning"):
                assert await models.method.complete("answer", MESSAGES) == '{"answer":"ok"}'
            with models.environment("learning"):
                result, error, _, _ = await client.call_structured("input", {}, Reply)
            assert result.answer == "ok" and error is None

    with LocalOpenAIServer(lambda _: reply) as server:
        asyncio.run(run(server.base_url))


def test_managed_endpoints_ignore_ambient_auth_and_billing_headers(monkeypatch, services):
    ambient = {
        "OPENAI_CUSTOM_HEADERS": "Authorization: Bearer ambient\nX-Other-Gateway: extra",
        "OPENAI_PROJECT_ID": "test-project",
        "OPENAI_ORG_ID": "test-org",
    }
    for name, value in ambient.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SIMULATOR_FAKE_KEY", "simulator-key")
    observed = []

    class Capture(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            expected = ("sensitive-key", "simulator-key", "ambient")[len(observed)]
            observed.append((
                self.headers.get_all("Authorization") == [f"Bearer {expected}"],
                "X-Other-Gateway" in self.headers, "OpenAI-Project" in self.headers,
                "OpenAI-Organization" in self.headers,
            ))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(chat_completion('{"answer":"ok"}', model=request["model"])).encode())

        def log_message(self, *args):
            pass

    async def run(method_url, env_url):
        method = ModelSettings(model="method", api_key_env="LOCAL_FAKE_KEY", base_url=method_url, thinking=False)
        env = ModelSettings(model="simulator", api_key_env="SIMULATOR_FAKE_KEY", base_url=env_url, thinking=False)
        async with ModelServices(method, env) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning"):
                await models.method.complete("answer", MESSAGES)
            with models.environment("learning"):
                result, error, _, _ = await client.call_structured("input", {}, Reply)
                assert result.answer == "ok" and error is None
            await client.call_structured("input", {}, Reply)
            assert len(models.records) == 2

    with _http_server(Capture) as method_url, _http_server(Capture) as env_url:
        asyncio.run(run(method_url, env_url))
    assert observed == [(True, False, False, False)] * 2 + [(True, True, True, True)]
    assert all(os.environ[key] == value for key, value in ambient.items())


def test_sdk_default_retries_cannot_replay_or_hide_evidence_failure(services):
    writes = []

    def sink(row):
        writes.append(row)
        if len(writes) == 1:
            raise OSError("sensitive-error")

    async def run(url):
        async with services(url, sink) as models:
            with models.scope("learning"):
                async with AsyncOpenAI(
                    api_key="managed", base_url="https://managed.invalid/v1",
                    http_client=httpx.AsyncClient(transport=models.method.transport("select")),
                ) as sdk:
                    with pytest.raises(APIStatusError, match="evidence") as error:
                        await sdk.chat.completions.create(model=models.method.model, messages=MESSAGES)
                    assert error.value.response.headers["x-should-retry"] == "false"
                    assert "sensitive-error" not in str(error.value)
            assert models.records == writes and len(writes) == 1
            assert writes[0]["usage"]["calls"] == 1

    with LocalOpenAIServer(lambda _: chat_completion("ok", model="model")) as server:
        asyncio.run(run(server.base_url))
    assert len(server.requests) == 1


@pytest.mark.parametrize("failure", ["disconnect", "truncated", "empty", "timeout"])
def test_sent_request_without_a_complete_result_is_never_replayed(services, failure):
    posts = []
    release = threading.Event()

    class Interrupted(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            posts.append("response_format" in body)
            if failure == "timeout":
                release.wait(5)
            if failure == "empty":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            if failure == "truncated":
                self.send_response(200)
                self.send_header("Content-Length", "1024")
                self.end_headers()
                self.wfile.write(b'{"choices":')
            self.close_connection = True

        def log_message(self, *args):
            pass

    async def run(url):
        config = ModelSettings(
            model="model", thinking=False, base_url=url, api_key_env="LOCAL_FAKE_KEY",
            max_retries=1, timeout_seconds=1,
        )
        async with ModelServices(config, config) as models, StructuredLLMClient(models.simulator) as client:
            with models.scope("learning"), pytest.raises(ModelCallError, match="outcome unknown"):
                await models.method.complete("answer", MESSAGES)
            with models.environment("terminal"):
                result, error, meta, usage = await client.call_structured("input", {}, Reply)
            assert result is None and "outcome unknown" in error
            assert meta["attempts"] == usage.calls == usage.missing_usage_calls == 1
            assert meta["attempt_errors"] == [error]
            assert len(models.records) == 2
            totals = summarize_calls(models.records)
            for bucket in ("learning_answer", "environment"):
                assert totals[bucket]["unknown_outcomes"] == totals[bucket]["final_failures"] == 1
                assert totals[bucket]["recovered"] == 0
            for row in models.records:
                assert row["sent"] and row["outcome_unknown"] and row["attempt"] == 1
                assert row["status"] == "failed" and row["latency_ms"] > 0
                assert row["usage"]["status"] == "unknown"
                assert row["status_code"] == (200 if failure in ("truncated", "empty") else None)

    with _http_server(Interrupted) as url:
        try:
            asyncio.run(run(url))
        finally:
            release.set()
    assert posts == [False, True]


@pytest.mark.parametrize("conflict", ["credential", "model", "reasoning"])
def test_provider_checks_precede_validation_and_forbid_repair(services, conflict):
    reply = chat_completion('{"answer":"sensitive-key"}', model="model")
    if conflict == "model":
        reply = chat_completion("malformed", model="different")
    if conflict == "reasoning":
        reply = chat_completion('{"answer":"ok"}', model="model")
        reply["thinking"] = {"type": "enabled", "budget_tokens": 128}
    validated = []

    def validate(result):
        validated.append(True)
        raise ValueError(result.answer)

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.environment("learning"):
                result, error, meta, usage = await client.call_structured(
                    "input", {}, Reply, validate, inject_validation_error=True,
                )
            assert result is None and conflict in error
            assert meta["attempts"] == usage.calls == 1 and usage.total_tokens == 18
            assert meta["attempt_errors"] == [error]
            with models.scope("terminal"), pytest.raises(ModelCallError, match=conflict):
                await models.method.complete("answer", MESSAGES)
            assert all(row["status"] == "failed" for row in models.records)
            assert "sensitive-key" not in json.dumps([models.records, error, meta])

    with LocalOpenAIServer(lambda _: reply) as server:
        asyncio.run(run(server.base_url))
    assert len(server.requests) == 2 and not validated
    assert "sensitive-key" not in json.dumps(server.requests)


def test_environment_repair_redacts_validator_feedback(services):
    responses = iter(["bad", "ok"])

    def validate(result):
        if result.answer == "bad":
            raise ValueError("retry without sensitive-key")

    async def run(url):
        async with services(url) as models, StructuredLLMClient(models.simulator) as client:
            with models.environment("learning"):
                result, error, meta, usage = await client.call_structured(
                    "input", {}, Reply, validate, inject_validation_error=True,
                )
            assert result.answer == "ok" and error is None and usage.calls == 2
            assert "sensitive-key" not in json.dumps([meta, models.records])

    with LocalOpenAIServer(lambda _: chat_completion(json.dumps({"answer": next(responses)}), model="model")) as server:
        asyncio.run(run(server.base_url))
    repair = json.loads(server.requests[1]["messages"][1]["content"])
    assert repair["previous_attempt_error"] == "retry without [REDACTED]"


@pytest.mark.parametrize("missing", ["id", "name", "arguments"])
def test_missing_tool_envelope_fields_are_not_delivered(services, missing):
    call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    (call if missing == "id" else call["function"]).pop(missing)
    response = chat_completion("", model="model", finish_reason="tool_calls")
    response["choices"][0]["message"]["tool_calls"] = [call]

    async def run(url):
        async with services(url) as models:
            with models.scope("terminal"), pytest.raises(ModelCallError):
                await models.method.complete(
                    "answer", MESSAGES, tools=[{"type": "function", "function": {"name": "lookup"}}],
                )
            assert len(models.records) == 1 and models.records[0]["status"] == "failed"
            assert models.records[0]["usage"]["total_tokens"] == 18

    with LocalOpenAIServer(lambda _: response) as server:
        asyncio.run(run(server.base_url))
    assert len(server.requests) == 1
