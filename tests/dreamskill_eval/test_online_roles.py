"""Exercise independent online model connections and their receipts over loopback."""

import asyncio
from hashlib import sha256
import json

import pytest
import yaml

from dreamskill_eval import Experiment
from dreamskill_eval.models import ModelSettings
from eval import score_run
from tests.dreamskill_eval.test_run import control, definition, read, rows, write_teaching_fixture
from tests.eval import helpers as wire
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler


@pytest.fixture(autouse=True)
def method_key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "loopback-method-credential")


def separate_online_roles(tmp_path, pa, judge, user, *, attempt_headers=False):
    write_teaching_fixture(tmp_path)
    definition(tmp_path, pa)
    path = tmp_path / "experiment.yaml"
    config = yaml.safe_load(path.read_text())
    config["methods"] = {"current_session": {}}
    config["cases"][0]["terminal_session_ids"] = ["pm2:590:t01"]
    config["models"].update(
        rubric_check={
            "model": "gpt-judge-route", "expected_response_model": "judge-return",
            "base_url": judge, "api_key_env": "JUDGE_TEST_KEY", "reasoning_effort": "high",
            "max_completion_tokens": 400, "max_retries": 1,
        },
        simulator={
            "model": "user-route", "expected_response_model": "user-return",
            "base_url": user, "api_key_env": "USER_TEST_KEY",
            "chat_template_kwargs": {"reasoning_effort": "low", "preserve_thinking": False},
            "max_completion_tokens": 300, "max_retries": 1, "trust_env": False,
            "temperature": 0.4, "top_p": 0.8, "top_k": 8, "min_p": 0.0, "presence_penalty": 0.2,
            "repetition_penalty": 1.1,
        },
        rubric_check_retry_max_tokens=800,
    )
    if attempt_headers:
        for model in config["models"].values():
            if isinstance(model, dict):
                model.update(loopback_attempt_headers=True, trust_env=False)
    path.write_text(yaml.safe_dump(config))
    return Experiment.load(path)


@pytest.mark.parametrize("attempt_headers", [False, True])
def test_independent_online_routing_preserves_feedback_and_online_scoring(tmp_path, monkeypatch, attempt_headers):
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0, 0, 0))
    monkeypatch.delenv("JUDGE_TEST_KEY", raising=False)
    monkeypatch.setenv("USER_TEST_KEY", "loopback-user-credential")
    judge_attempt = 0
    private_thought = "private-loopback-reasoning"
    correction = "Please revise this draft."
    thanks = "Thanks, that works."

    def grade(body):
        nonlocal judge_attempt
        judge_attempt += 1
        assert wire.schema_name(body) == "RubricCheckOutput"
        response = ok_sim_and_judge_handler(body)
        response["model"] = "judge-return"
        if judge_attempt == 1:
            return chat_completion("unfinished", model="judge-return", finish_reason="length")
        if judge_attempt == 2:
            message = response["choices"][0]["message"]
            decision = json.loads(message["content"])
            item, *_ = decision["item_checks"]
            item["status"] = "fail"
            decision.update(selected_item_id=item["item_id"], rubric_feedback=correction)
            message["content"] = json.dumps(decision)
        response["choices"][0]["message"]["reasoning_content"] = private_thought
        return response

    def reply(body):
        assert wire.is_user_request(body)
        goal = wire.reply_goal(wire.material(body))
        response = chat_completion(thanks if "## Choices you liked" in wire.material(body) else goal, model="user-return")
        response["choices"][0]["message"]["reasoning_content"] = private_thought
        return response

    with (
        LocalOpenAIServer(control) as pa,
        LocalOpenAIServer(grade) as judge,
        LocalOpenAIServer(reply) as user,
        LocalOpenAIServer(lambda _: (502, {})) as proxy,
    ):
        for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, proxy.base_url.removesuffix("/v1"))
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.setenv(name, "localhost")
        pa_url = pa.base_url if attempt_headers else pa.base_url.replace("127.0.0.1", "localhost")
        judge_url = judge.base_url if attempt_headers else judge.base_url.replace("127.0.0.1", "localhost")
        experiment = separate_online_roles(
            tmp_path, pa_url, judge_url, user.base_url, attempt_headers=attempt_headers,
        )
        assert experiment.check().ok
        with pytest.raises(ValueError, match=r"models\.rubric_check:.*JUDGE_TEST_KEY"):
            asyncio.run(experiment.run())
        assert not experiment.output_dir.exists()
        assert not (pa.requests or judge.requests or user.requests or proxy.requests)

        monkeypatch.setenv("JUDGE_TEST_KEY", "loopback-judge-credential")
        result = asyncio.run(experiment.run())

    assert result.ok, result.to_dict()
    assert not proxy.requests
    assert len(pa.requests) == 3 and pa.requests[1]["messages"][-1]["content"] == correction
    assert len(judge.requests) == 4 and len(user.requests) == 2
    assert private_thought not in json.dumps([pa.requests, judge.requests, user.requests])
    assert [r["max_completion_tokens"] for r in judge.requests] == [400, 800, 400, 400]
    assert all(
        r["reasoning_effort"] == "high" and "top_k" not in r and "chat_template_kwargs" not in r
        for r in judge.requests
    )
    effective = {
        "model": "user-route", "max_tokens": 300,
        "chat_template_kwargs": {"reasoning_effort": "low", "preserve_thinking": False},
        "temperature": 0.4, "top_p": 0.8, "top_k": 8, "min_p": 0.0, "presence_penalty": 0.2,
        "repetition_penalty": 1.1,
    }
    assert all({k: request[k] for k in effective} == effective for request in user.requests)
    assert all("reasoning_effort" not in request and "thinking" not in request for request in user.requests)

    manifest = read(result.run_dir / "run.json")
    assert manifest["effective_models"]["simulator"]["trust_env"] is False
    assert manifest["effective_models"]["rubric_check"]["model"] == "gpt-judge-route"
    row, = result.trajectories
    root = result.run_dir / row["directory"]
    calls = rows(root, "calls")
    traces = rows(root, "model_io")
    assert (root / "model_io.jsonl").stat().st_mode & 0o077 == 0
    assert len(traces) == len(pa.requests) + len(user.requests) + len(judge.requests)
    for call, trace in zip(calls, traces, strict=True):
        for field in ("call_id", "attempt", "role", "turn", "session_id", "status", "usage"):
            assert trace[field] == call[field]
        assert trace["request"]["messages"]
        assert "content" in trace["response"]["choices"][0]["message"]
        assert "headers" not in trace
    assert [t["request"] for t in traces if t["role"] == "rubric_check"] == judge.requests
    checks = [c for c in calls if c["role"] == "rubric_check"]
    replies = [c for c in calls if c["role"] == "reply_generation"]
    assert [(c["phase"], c["turn"], c["attempt"], c["status"]) for c in checks] == [
        ("learning", 1, 1, "failed"), ("learning", 1, 2, "succeeded"),
        ("learning", 2, 1, "succeeded"), ("terminal", 1, 1, "succeeded"),
    ]
    assert checks[0]["response"]["finish_reason"] == "length"
    assert checks[0]["call_id"] == checks[1]["call_id"] != checks[2]["call_id"]
    assert all(c["response"]["model"] == "judge-return" and c["usage"]["total_tokens"] > 0 for c in checks)
    assert [(c["phase"], c["turn"]) for c in replies] == [("learning", 1), ("learning", 2)]
    for server, receipts in ((pa, [c for c in calls if c["role"] == "answer"]), (judge, checks), (user, replies)):
        assert server.attempt_headers == [
            (c["call_id"], str(c["attempt"])) if attempt_headers else (None, None) for c in receipts
        ]
    for call, request in zip(replies, user.requests, strict=True):
        assert {k: call["request"][k] for k in effective} == effective
        assert call["request"]["sha256"] == sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert call["response"]["model"] == "user-return" and call["response"]["reasoning_observed"]

    archive = root / "environment"
    env_manifest = read(archive / "run.json")
    assert env_manifest["rubric_check_config"]["model"] == "gpt-judge-route" and env_manifest["judge_config"] is None
    sessions = {r["phase"]: r for r in map(read, archive.glob("trajectories/*/sessions/*.json"))}
    learning = sessions["learning"]["simulator_turns"]
    assert learning[-1]["reply_generation"]["reply"] == thanks
    terminal, = sessions["terminal"]["simulator_turns"]
    assert terminal["reply_skipped"] and terminal["reply_generation"] is None
    report = asyncio.run(score_run(archive, tmp_path / "separate-recomputed"))
    assert report.judge_calls == 0
    assert report.terminal.model_dump(mode="json") == read(archive / "report/report.json")["terminal"]
    absent = (private_thought, "loopback-method-credential", "loopback-judge-credential", "loopback-user-credential")
    for artifact in result.run_dir.rglob("*.json*"):
        text = artifact.read_text()
        assert not any(value in text for value in absent)


@pytest.mark.parametrize("failure", ["wrong_judge", "missing_judge", "wrong_user", "wrong_user_effort", "user_context"])
def test_independent_online_receipt_failure_preserves_stage_and_valid_judgment(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("JUDGE_TEST_KEY", "loopback-judge-credential")
    monkeypatch.setenv("USER_TEST_KEY", "loopback-user-credential")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")

    def grade(body):
        response = ok_sim_and_judge_handler(body)
        response["model"] = "wrong-return" if failure == "wrong_judge" else "judge-return"
        if failure == "missing_judge":
            del response["model"]
        return response

    def reply(body):
        if failure == "user_context":
            return 400, {"error": {"code": "context_length_exceeded", "message": "internal-loopback-error"}}
        if failure == "wrong_user_effort":
            return {**chat_completion("Invalid reply.", model="user-return"), "reasoning_effort": "high"}
        return chat_completion("Invalid reply.", model="wrong-return")

    with (
        LocalOpenAIServer(control) as pa,
        LocalOpenAIServer(grade) as judge,
        LocalOpenAIServer(reply) as user,
    ):
        result = asyncio.run(separate_online_roles(tmp_path, pa.base_url, judge.base_url, user.base_url).run())

    assert not result.ok and len(judge.requests) == 1
    row, = result.trajectories
    assert row["errors"][0]["reason"] == "simulator_error"
    root = result.run_dir / row["directory"]
    calls = [c for c in rows(root, "calls") if c["purpose"] == "environment"]
    assert all(c["attempt"] == 1 for c in calls)
    archive = root / "environment"
    session = read(next(archive.glob("trajectories/*/sessions/*.json")))
    record, = session["simulator_turns"]
    assert session["stop_reason"] == "simulator_error" and record["reply_generation"] is None
    if failure in ("wrong_judge", "missing_judge"):
        failed, = calls
        assert not user.requests and record["rubric_check"] is None
        assert failed["role"] == "rubric_check"
        assert failed["response"]["model_check"] == ("mismatch" if failure == "wrong_judge" else "unconfirmed")
    else:
        passed, failed = calls
        assert len(user.requests) == 1 and passed["status"] == "succeeded"
        assert failed["role"] == "reply_generation"
        assert record["rubric_check"]["selected_item_id"] is None
        assert all(item["status"] == "pass" for item in record["rubric_check"]["item_checks"])
        assert record["reply_payload"]
        if failure == "user_context":
            assert failed["status_code"] == 400 and "HTTP 400" in record["error"]
            assert failed["response"]["error_code"] == "context_length_exceeded"
        elif failure == "wrong_user_effort":
            assert failed["response"]["thinking_check"] == "mismatch"
        else:
            assert failed["response"]["model_check"] == "mismatch"
    assert failed["status"] == "failed"
    trace = rows(root, "model_io")[-1]
    assert trace["call_id"] == failed["call_id"] and trace["status"] == "failed"
    if failure == "user_context":
        assert trace["response"]["error"]["message"] == "internal-loopback-error"
    assert "internal-loopback-error" not in json.dumps([session, calls])


@pytest.mark.parametrize(("base_url", "trust_env"), [
    (None, False), ("http://localhost/v1", False), ("http://127.0.0.1/v1", True),
])
def test_attempt_headers_require_explicit_direct_loopback(base_url, trust_env):
    with pytest.raises(ValueError, match="loopback_attempt_headers requires"):
        ModelSettings(
            model="local", thinking=False, base_url=base_url, trust_env=trust_env, loopback_attempt_headers=True,
        )
