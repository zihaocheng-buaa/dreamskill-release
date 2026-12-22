"""Built-in interactive methods through the real runtime and formal skill store."""

import asyncio
import json

import pytest

from benchmark.data import Message
from benchmark.interactive_systems import FixedSkillSystem, create_system, list_systems
from dreamskill import AppConfig, DataError, read_run
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.mark.parametrize(
    "method,reported_usage,calls,status",
    [
        ("noskill", (), 0, "none"),
        ("noskill", (True,), 1, "complete"),
        ("noskill", (False,), 1, "missing"),
        ("fixed_skill", (True, False), 2, "partial"),
    ],
)
def test_builtin_methods_reply_without_learning(tmp_path, monkeypatch, method, reported_usage, calls, status):
    monkeypatch.setenv("METHOD_TEST_KEY", "loopback-method-key")
    seed = tmp_path / "report.md"
    seed.write_text("---\nname: Report\ndescription: Apply to status reports.\n---\nLead with metrics.\n")
    usage = iter(reported_usage)

    def handler(request):
        if request.body["model"] == "selector":
            output = {"skill_ids": ["report"]}
        else:
            output = "My reply"
        return JsonResponse(body=chat_completion(output, include_usage=next(usage)))

    async def run_method():
        system = create_system(method, cfg, fixed_skills=seed)
        initial = await system.start_trajectory("persona-1", tmp_path / "state")
        learning = await system.learn_session("first", messages)
        assert learning.status == "skipped" and learning.before == learning.after == initial
        assert learning.usage.usage_status() == "none"
        assert await system.freeze() == initial
        with pytest.raises(ValueError, match="after freeze"):
            await system.learn_session("second", messages)
        if not calls:
            assert initial.version == "noskill-v0"
            assert (tmp_path / "state" / "runs").exists() is False
            return
        reply = await system.respond("second", messages)
        assert reply.response == "My reply" and reply.snapshot == initial
        assert reply.usage.calls == calls and reply.usage.usage_status() == status
        native = read_run(reply.native_run_dir)
        assert native.usage.model_dump() == reply.usage.model_dump()
        if method == "fixed_skill":
            assert [s.skill_id for s in native.selection.skills] == ["report"]
        assert await system.freeze() == initial

    messages = [Message(message_id="u0", role="user", content="Write a status report.")]
    with local_openai_server(handler) as (url, requests):
        cfg = AppConfig.model_validate({
            "defaults": {"base_url": url, "api_key_env": "METHOD_TEST_KEY", "model": "responder", "max_retries": 0},
            "roles": {"skill_selector": {"model": "selector"}},
        })
        asyncio.run(run_method())

    assert len(requests) == calls
    if requests:
        assert [r.body["model"] for r in requests] == (
            ["selector", "responder"] if method == "fixed_skill" else ["responder"]
        )
        skills = model_input(requests[-1].body)["skills"]
        assert [skill["name"] for skill in skills] == (["Report"] if method == "fixed_skill" else [])


def test_registry_and_fixed_skill_preflight(tmp_path, monkeypatch):
    assert list_systems() == [
        "autoskill", "dreamskill", "fixed_skill", "memory_rag", "noskill", "noskill_full_history", "skillopt",
    ]
    monkeypatch.setenv("FIXED_KEY", "fixed-test-key")
    cfg = AppConfig.model_validate({
        "defaults": {"base_url": "http://127.0.0.1:1/v1", "api_key_env": "FIXED_KEY", "model": "m"},
    })
    source = tmp_path / "bad.md"
    source.write_text("Missing SKILL.md front matter.")
    with pytest.raises(DataError, match="invalid SKILL.md"):
        FixedSkillSystem(cfg, skills_path=source)
    assert list(tmp_path.iterdir()) == [source]


def test_example_cli_model_and_connection_overrides(tmp_path):
    import argparse

    from eval import EvalConfigError
    from examples.method_runner import add_common_eval_args, build_configs_from_args

    path = tmp_path / "config.yaml"
    config = {
        "defaults": {"base_url": "http://default.test/v1", "api_key_env": "DEFAULT_KEY", "stream": True},
        "roles": {
            "responder": {"model": "assistant", "base_url": "http://assistant.test/v1"},
            "learner": {"model": "learner", "api_key_env": "LEARNER_KEY"},
            "skill_selector": {"model": "selector"},
            "response_judge": {"model": "internal-judge", "reasoning_effort": "high"},
        },
    }
    path.write_text(json.dumps(config))
    parser = add_common_eval_args(argparse.ArgumentParser())
    required = ["--system-config", str(path), "--dataset", str(tmp_path / "dataset"),
                "--output", str(tmp_path / "output")]

    def build(*flags):
        return build_configs_from_args(parser.parse_args([*required, *flags]), system_name="dreamskill")

    with pytest.raises(EvalConfigError, match="provide --user-model"):
        build("--judge-model", "external-judge")
    online, _ = build("--user-model", "external-sim")
    assert online.simulator.model == "external-sim" and online.judge is None
    run, app = build("--user-model", "external-sim", "--judge-model", "external-judge")
    assert (run.simulator.model, run.judge.model) == ("external-sim", "external-judge")
    assert run.simulator.base_url == run.judge.base_url == "http://default.test/v1"
    assert app.resolve_role("responder").base_url == "http://assistant.test/v1"
    assert app.resolve_role("learner").api_key_env == "LEARNER_KEY"
    assert app.resolve_role("response_judge").model == "internal-judge"

    run, app = build("--model", "override", "--judge-model", "external-judge",
                     "--base-url", "http://override.test/v1/", "--api-key-env", "OVERRIDE_KEY", "--no-stream")
    assert run.simulator.model == "override"
    assert run.judge.model == "external-judge"
    for role in app.resolve_roles().values():
        assert (role.model, role.base_url, role.api_key_env, role.stream) == (
            "override", "http://override.test/v1", "OVERRIDE_KEY", False,
        )
    assert app.resolve_role("response_judge").reasoning_effort == "high"

    config["defaults"]["model"] = "shared-model"
    path.write_text(json.dumps(config))
    run, app = build()
    assert run.simulator.model == "shared-model" and run.judge is None
    assert app.resolve_role("response_judge").model == "internal-judge"


@pytest.mark.parametrize("status_code,attempts", [(503, 2), (401, 1)])
def test_benchmark_structured_client_retries_only_recoverable_http_failure(
    tmp_path, monkeypatch, status_code, attempts,
):
    from benchmark.client import CallConfig
    from benchmark.interactive_evaluate import Client, ReplyGenerationOutput, _call_with_retries_and_usage
    from tests.runtime.local_openai import SseResponse, sse_chunk, sse_usage_chunk

    attempt_count = 0

    def handler(request):
        nonlocal attempt_count
        attempt_count += 1
        body = request.body
        assert body["model"] == "benchmark-judge"
        assert body["reasoning_effort"] == "medium"
        assert body["stream_options"] == {"include_usage": True}
        assert body["response_format"]["json_schema"]["name"] == "ReplyGenerationOutput"
        assert body["messages"][0]["content"].startswith("External instruction")
        if attempt_count == 1:
            return JsonResponse(status=status_code, body={"error": {"message": "temporary test fault"}})
        return SseResponse(chunks=[
            sse_chunk(role="assistant", content='{"reply":'),
            sse_chunk(content='"Recovered."}', finish_reason="stop"),
            sse_usage_chunk(prompt_tokens=12, completion_tokens=6, total_tokens=18),
        ])

    async def call():
        async with Client(tmp_path, CallConfig(model="benchmark-judge", reasoning_effort="medium",
                                              max_retries=1, stream=True)) as client:
            return await _call_with_retries_and_usage(client, "External instruction", {"question": "Hello"}, ReplyGenerationOutput)

    monkeypatch.setenv("OPENAI_API_KEY", "loopback-benchmark-key")
    with local_openai_server(handler) as (url, requests):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        output, error, evidence, usage = asyncio.run(call())

    assert len(requests) == usage.calls == evidence["attempts"] == attempts
    assert usage.missing_usage_calls == 1
    assert str(status_code) in evidence["attempt_errors"][0]
    if status_code == 503:
        assert error is None and output.reply == "Recovered."
        assert usage.usage_status() == "partial" and usage.total_tokens == 18
    else:
        assert output is None and "401" in error
        assert usage.usage_status() == "missing"


def test_interactive_freezes_verified_snapshot_after_partial_learning(tmp_path, monkeypatch):
    from tests.integration.learning_cases import LearningService, create
    from tests.integration.verification_cases import config_with_urls

    monkeypatch.setenv("VERIFY_KEY", "loopback-partial-key")
    service = LearningService(create("reports", ref="u0"), create("alerts", ref="u0"))
    service.failed_tasks.add("alerts")

    async def exercise():
        adapter = create_system("dreamskill", cfg)
        initial = await adapter.start_trajectory("partial-persona", tmp_path / "state")
        record = await adapter.learn_session("partial-session", [
            Message(message_id="u0", role="user", content="Lead reports and alerts with an executive takeaway."),
            Message(message_id="a0", role="assistant", content="I will."),
        ])
        native = read_run(record.native_run_dir)
        assert record.status == "completed_with_errors"
        assert record.publication.published is True and record.publication.state_error is None
        assert initial.version == record.before.version == native.initial_snapshot_id
        assert native.final_snapshot_id == record.after.version != initial.version
        assert [item.status for item in native.items] == ["adopted", "failed"]
        assert record.usage.calls == native.usage.calls
        assert record.usage.usage_status() == "partial"
        assert await adapter.freeze() == record.after

    with local_openai_server(service) as (url, requests):
        cfg = config_with_urls(tmp_path, url, max_repair_attempts=0)
        asyncio.run(exercise())
    assert len(requests) == 10
