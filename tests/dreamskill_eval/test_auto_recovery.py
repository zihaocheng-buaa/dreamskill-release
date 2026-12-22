"""Exercise opt-in session and worker recovery with local HTTP and actual checkpoints."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import yaml

from dreamskill_eval import Report, Responder, respond
from dreamskill_eval import models, recovery
from tests.dreamskill_eval.test_run import control, definition, rows
from tests.eval.helpers import LocalOpenAIServer


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "local-testing-only")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(recovery, "RESTART_DELAYS", (0, 0, 0))


def experiment(root, server, count=1):
    return definition(root, server.base_url, repeats=count).model_copy(update={"methods": {"current_session": {}}})


@pytest.mark.parametrize("role", ["custom", "test-model"])
def test_resume_after_confirmed_session(tmp_path, role):
    armed = False
    events = []

    def progress(event):
        nonlocal armed
        events.append(event)
        if event["stage"] == "session_completed" and event["completed"] == 1:
            armed = True

    def handler(body):
        nonlocal armed
        if armed and body["model"] == role:
            armed = False
            return 503, {"error": {"message": "temporary"}}
        return control(body)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(experiment(tmp_path, server).run(auto_recover=True, progress=progress))
    row, = result.trajectories
    assert result.ok and Report.open(result).ok, row
    assert row["recovery"]["status"] == "recovered"
    prior, = row["attempts"]
    assert prior["completed"] == row["completed"][:1]
    assert sum(e["stage"] == "restore" and e["completed"] == 1 for e in events) == 1
    previous = rows(result.run_dir / prior["directory"], "calls")
    journal = rows(result.run_dir / row["directory"], "calls")
    assert journal[:len(previous)] == previous
    assert len(journal) == len(server.requests) == sum(cost["calls"] for cost in row["costs"].values())
    assert sum(c["role"] == "answer" and c["phase"] == "learning" for c in journal) == 1
    assert not list(result.run_dir.rglob("pending-*.json"))


@pytest.mark.parametrize(("codes", "reason"), [
    ([400], "permanent_error"),
    ([429, 429], "repeated_failure"),
    ([503, 502, 503, 504], "session_limit"),
    ([200], "outcome_unknown"),
])
def test_pause_and_continue_without_repeating_closed_rows(tmp_path, codes, reason):
    queue = codes.copy()

    def handler(body):
        if queue and body["model"] == "custom":
            code = queue.pop(0)
            return code, {} if code == 200 else {"error": {"message": "controlled error"}}
        return control(body)

    with LocalOpenAIServer(handler) as server:
        exp = experiment(tmp_path, server, 2)
        result = asyncio.run(exp.run(auto_recover=True, concurrency=1))
        failed, complete = result.trajectories
        assert failed["recovery"]["reason"] == reason, failed
        assert not queue and not result.ok and complete["status"] == "completed"
        assert len(failed.get("attempts", ())) == len(codes) - 1
        sent = len(server.requests)
        again = asyncio.run(exp.run(auto_recover=True, resume=result.run_dir))
        assert again.trajectories == result.trajectories and len(server.requests) == sent
        assert bool(list(result.run_dir.rglob("pending-*.json"))) == (reason == "outcome_unknown")


def test_manual_stop_does_not_trigger_recovery(tmp_path):
    def cancel(event):
        if event["stage"] == "session_completed":
            raise asyncio.CancelledError()

    with LocalOpenAIServer(control) as server:
        exp = experiment(tmp_path, server)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exp.run(auto_recover=True, progress=cancel))
    root, = exp.output_dir.iterdir()
    manifest = json.loads((root / "run.json").read_text())
    assert manifest["status"] == "cancelled"
    assert not manifest["trajectories"][0].get("attempts")


def test_consecutive_different_failures_reuse_the_same_confirmed_checkpoint(tmp_path):
    failures = []

    def progress(event):
        if event["stage"] == "session_completed" and event["completed"] == 1:
            failures.extend([429, 503])

    def handler(body):
        if failures:
            return failures.pop(), {"error": {"message": "temporarily unavailable"}}
        return control(body)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(experiment(tmp_path, server).run(auto_recover=True, progress=progress))
    row, = result.trajectories
    assert result.ok and len(row["attempts"]) == 2
    assert all(attempt["completed"] == row["completed"][:1] for attempt in row["attempts"])
    assert row["costs"]["terminal"]["failures"] == 2
    assert row["costs"]["learning_answer"]["calls"] == 1


@pytest.mark.parametrize("local_inference", [True, False])
def test_only_explicitly_replay_safe_model_may_repeat_a_read_timeout(tmp_path, monkeypatch, local_inference):
    monkeypatch.setattr(models, "RETRY_DELAYS", (0, 0, 0))
    first = True

    def handler(body):
        nonlocal first
        if first:
            first = False
            time.sleep(0.5)
        return control(body)

    with LocalOpenAIServer(handler) as server:
        exp = experiment(tmp_path, server)
        method = exp.models.method.model_copy(update={
            "replay_safe_inference": local_inference, "max_retries": 1, "trust_env": False,
            "timeout_seconds": 0.2, "retry_timeout_seconds": 3.0, "connect_timeout_seconds": 0.15,
        })
        exp = exp.model_copy(update={"models": exp.models.model_copy(update={"method": method})})
        result = asyncio.run(exp.run(auto_recover=True))
    row, = result.trajectories
    calls = rows(result.run_dir / row["directory"], "calls")
    assert calls[0]["outcome_unknown"] and calls[0]["sent"]
    if not local_inference:
        assert not result.ok and len(server.requests) == 1
        assert row["recovery"]["reason"] == "outcome_unknown"
    else:
        assert result.ok and calls[1]["call_id"] == calls[0]["call_id"]
        assert calls[1]["attempt"] == 2 and calls[1]["status"] == "succeeded"
        assert row["costs"]["learning_answer"]["missing_usage_calls"] == 1
        assert not list(result.run_dir.rglob("pending-*.json"))


@pytest.mark.parametrize("case", ["recover", "exhaust", "partial", "refusal", "tool", "default", "metered"])
def test_empty_output_at_limit_after_tool(tmp_path, case):
    from dreamskill_eval import ToolOutput
    from dreamskill_eval.projection import Timeline
    from tests.dreamskill_eval.test_pa_response import _call, _tools, _turn
    from tests.eval.helpers import chat_completion

    truncated = chat_completion("prefix" if case == "partial" else "", finish_reason="length")
    message = truncated["choices"][0]["message"]
    if case == "refusal":
        message["refusal"] = "Declined"
    if case == "tool":
        message["tool_calls"] = [_call("unfinished")]
    replies = iter([_tools(_call("first")), *([truncated] * (4 if case == "exhaust" else 1)), chat_completion("Done")])
    actions = []
    raw = _turn()

    async def execute(pending, call):
        actions.append(call.call_id)
        return ToolOutput(call_id=call.call_id, name=call.name, content="Order confirmed")

    async def run(server):
        method = models.ModelSettings(
            model="test-model", base_url=server.base_url, api_key_env="TEST_KEY", max_retries=3,
            reasoning_effort="high", replay_safe_inference=case != "metered",
        )
        simulator = method.model_copy(update={"replay_safe_inference": False})
        async with models.ModelServices(method, simulator, auto_recover=case != "default") as services:
            timeline = Timeline("person", raw, record=lambda event: None)
            with timeline.bind(raw, execute) as turn, services.scope("terminal"):
                if case == "recover":
                    assert await respond(turn, services.method) == "Done"
                else:
                    with pytest.raises(models.CompletionTruncated):
                        await respond(turn, services.method)
            return services.records

    with LocalOpenAIServer(lambda body: next(replies)) as server:
        calls = asyncio.run(run(server))
    assert actions == ["first"]
    assert len(calls) == len(server.requests) == {"recover": 3, "exhaust": 5}.get(case, 2)
    assert all(body == server.requests[1] for body in server.requests[1:])
    assert server.requests[1]["messages"][-1]["content"] == "Order confirmed"
    assert len({call["call_id"] for call in calls[1:]}) == 1
    assert [call["attempt"] for call in calls[1:]] == list(range(1, len(calls)))
    assert calls[1]["response"]["finish_reason"] == "length"


def test_simulator_cannot_opt_into_method_replay(tmp_path):
    with LocalOpenAIServer(control) as server:
        exp = experiment(tmp_path, server)
        simulator = exp.models.simulator.model_copy(update={"replay_safe_inference": True})
        exp = exp.model_copy(update={"models": exp.models.model_copy(update={"simulator": simulator})})
        with pytest.raises(ValueError, match="models.simulator.*replay_safe_inference"):
            asyncio.run(exp.run(auto_recover=True))
        assert not server.requests


class CrashOnce(Responder):
    async def respond(self, turn):
        directory = Path(os.environ["TEST_CRASH_DIRECTORY"])
        marker = directory / "second"
        if marker.exists() and not (directory / "crashed").exists():
            (directory / "crashed").touch()
            if os.environ.get("TEST_IN_FLIGHT") == "yes":
                async def crash_during_call():
                    while not (directory / "request").exists():
                        await asyncio.sleep(0.01)
                    os._exit(17)

                crash = asyncio.create_task(crash_during_call())
                try:
                    return await respond(turn, self.resources.model)
                finally:
                    crash.cancel()
            os._exit(17)
        marker.touch()
        return await respond(turn, self.resources.model)


@pytest.mark.parametrize("in_flight", [False, True])
def test_cli_supervision_resumes_only_the_interrupted_session(tmp_path, monkeypatch, in_flight):
    monkeypatch.setenv("TEST_CRASH_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("TEST_IN_FLIGHT", "yes" if in_flight else "no")

    def handler(body):
        if in_flight and (tmp_path / "crashed").exists() and not (tmp_path / "request").exists():
            (tmp_path / "request").touch()
            time.sleep(0.5)
        return control(body)

    with LocalOpenAIServer(handler) as server:
        experiment(tmp_path, server)
        config = tmp_path / "experiment.yaml"
        options = yaml.safe_load(config.read_text())
        options["methods"] = {"crash": {"entry": "tests.dreamskill_eval.test_auto_recovery:CrashOnce"}}
        config.write_text(yaml.safe_dump(options))
        run = subprocess.run(
            [sys.executable, "-m", "dreamskill", "eval", "run", config, "--auto-recover", "--progress", "json"],
            capture_output=True, text=True, timeout=60,
        )
    assert run.returncode == int(in_flight), run.stderr
    result = json.loads(run.stdout)
    events = [json.loads(line) for line in run.stderr.splitlines() if line.startswith("{")]
    assert sum(e["stage"] == "worker_exited" for e in events) == 1
    if in_flight:
        row, = result["trajectories"]
        assert row["recovery"]["reason"] == "outcome_unknown"
        assert len(row["completed"]) == 1 and not result["ok"]
        assert sum(req["model"] == "custom" for req in server.requests) == 2
        assert not Report.open(result["run_dir"]).ok
        return
    assert any(e["stage"] == "restore" and e["completed"] == 1 for e in events)
    assert len(list((tmp_path / "results").iterdir())) == 1
    assert Report.open(result["run_dir"]).ok
    assert sum(req["model"] == "custom" for req in server.requests) == 3
