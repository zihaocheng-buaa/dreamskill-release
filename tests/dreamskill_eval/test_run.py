"""Exercise scheduling, public method lifecycle, costs and sealed failures through Experiment."""

import asyncio
import json
from shutil import copytree

import pytest
import yaml

from dreamskill_eval import Experiment, MethodSettings
from dreamskill_eval.method import Receipt, Session
from eval import ToolCall, score_run
from tests.eval.helpers import LocalOpenAIServer, REAL_DATASET_DIR, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_env_and_scoring import USER, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


__all__ = ["agentdojo_repo", "l3_dataset"]


def read(path):
    return json.loads(path.read_text())


def rows(directory, name):
    return [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]


def write_teaching_fixture(tmp_path):
    dataset = copytree(REAL_DATASET_DIR, tmp_path / "L1")
    rubric_path = dataset / "private/rubrics/590.json"
    data = read(rubric_path)
    data["rubrics"][0]["rubric_items"][1]["teaching_note"] = "Stick to the symptoms I describe."
    rubric_path.write_text(json.dumps(data))


def definition(tmp_path, url, *, mode="ok", repeats=1, tools=False):
    if not tools and not (tmp_path / "L1").exists():
        (tmp_path / "L1").symlink_to(REAL_DATASET_DIR, target_is_directory=True)
    config = {
        "dataset": "fixture", "dataset_dir": ".", "output_dir": "results",
        "cases": [{"level": 3, "user_id": USER}] if tools else [{"level": 1, "user_id": "590"}],
        "methods": {"probe": {"entry": f"{__name__}:Probe", "mode": mode}},
        "models": {
            name: {"model": model, "thinking": False, "base_url": url, "max_retries": 0, "api_key_env": "TEST_KEY"}
            for name, model in (("method", "custom"), ("simulator", "test-model"))
        },
        "repeats": repeats, "concurrency": 2,
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    return Experiment.load(path)


def control(body):
    if body["model"] == "custom":
        return chat_completion("answer", model=body["model"])
    return ok_sim_and_judge_handler(body)


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "nonpublic-test-value")


class Probe:
    class Settings(MethodSettings):
        mode: str

    version = "fixture-1"
    started = None

    @classmethod
    async def init(cls, settings, resources):
        if settings.mode == "init":
            raise RuntimeError("nonpublic-test-value")
        assert not list(resources.workspace.iterdir())
        assert not hasattr(resources, "simulator")
        await resources.model.complete("init", [{"role": "user", "content": "start"}])
        return cls(settings.mode, resources)

    def __init__(self, mode, resources):
        self.resources = resources
        self.mode = mode
        self.version = "new"
        self.previous = None

    async def open_session(self):
        if self.mode == "reuse":
            if self.previous is None:
                self.previous = ProbeSession(self)
            return self.previous
        return ProbeSession(self)

    async def learn_session(self, session, experience):
        ref = self.resources.record("learn", events=[e.ref for e in experience.events])
        if self.mode == "commit":
            self.version = "unknown"
            raise OSError("nonpublic-test-value")
        if self.mode == "receipt":
            return Receipt(decision="commit", version="wrong", reason="incorrect")
        return Receipt(decision="pending", version=self.version, reason="defer", evidence=(ref,))

    async def settle(self):
        await self.resources.model.complete("settle", [{"role": "user", "content": "learn"}])
        self.version = "settled"
        return Receipt(decision="commit", version=self.version, reason="settled")

    async def freeze(self):
        if self.mode == "freeze":
            self.version = "unexpected"
        return self

    async def aclose(self):
        self.resources.record("close_learner")


class ProbeSession(Session):
    def __init__(self, owner):
        self.owner = owner
        self.responses = 0

    async def respond(self, turn):
        self.responses += 1
        assert self.responses == turn.turn
        if self.owner.mode == "drift" and self.owner.version == "settled":
            self.owner.version = "drift"
        if turn.tools:
            await turn.call_tool(ToolCall(call_id="calendar", name="create_calendar_event", arguments={
                "title": "Review", "start_time": "2026-12-02 13:00", "end_time": "2026-12-02 13:30",
            }))
            if self.owner.mode == "tool_failure":
                raise RuntimeError("nonpublic-test-value")
        if self.owner.mode == "cancel":
            self.owner.started.set()
            await asyncio.Event().wait()
        return await self.owner.resources.model.complete("draft", [{"role": "user", "content": "draft"}])

    async def learn_turn(self, exchange):
        self.owner.resources.record(
            "learn_turn", prompt=exchange.prompt.ref, answer=exchange.answer.ref,
            feedback=exchange.feedback.ref if exchange.feedback is not None else None,
        )
        if self.owner.mode == "learn_turn":
            raise RuntimeError("nonpublic-test-value")

    async def aclose(self):
        self.owner.resources.record("close_session")


@pytest.mark.parametrize("simulator_controls", [{"thinking": False}, {"reasoning_effort": "low"}])
def test_only_online_rubric_checks_use_high_effort(tmp_path, simulator_controls):
    write_teaching_fixture(tmp_path)
    with LocalOpenAIServer(control) as server:
        definition(tmp_path, server.base_url)
        path = tmp_path / "experiment.yaml"
        config = yaml.safe_load(path.read_text())
        simulator = config["models"]["simulator"]
        del simulator["thinking"]
        simulator.update(simulator_controls, model="simulator-route", expected_response_model="test-model")
        config["models"]["rubric_check_reasoning_effort"] = "high"
        path.write_text(yaml.safe_dump(config))
        experiment = Experiment.load(path)
        result = asyncio.run(experiment.run())
    assert result.ok, result.to_dict()
    manifest = read(result.run_dir / "run.json")
    assert manifest["effective_models"]["rubric_check_reasoning_effort"] == "high"
    root = result.run_dir / result.trajectories[0]["directory"]
    calls = rows(root, "calls")
    assert {c["role"] for c in calls} >= {"draft", "settle", "reply_generation", "rubric_check"}
    for call, body in zip(calls, server.requests, strict=True):
        if call["role"] in ("rubric_check", "reply_generation"):
            assert body["model"] == "simulator-route"
            assert call["response"]["model"] == "test-model"
        if call["role"] == "rubric_check":
            assert body["reasoning_effort"] == "high" and "thinking" not in body
        elif call["role"] == "reply_generation" and "reasoning_effort" in simulator_controls:
            assert body["reasoning_effort"] == "low" and "thinking" not in body
        else:
            assert body["thinking"] == {"type": "disabled"} and "reasoning_effort" not in body
        assert call["request"].get("reasoning_effort") == body.get("reasoning_effort")
    assert read(root / "environment/report/report.json")["judge_calls"] == 0


@pytest.mark.parametrize("first_finish,limit,retry_limit,second_limit", [
    ("length", None, 32768, 32768),
    ("stop", None, 32768, 12000),
    ("length", 65536, None, 65536),
    ("length", 32768, 65536, 65536),
])
def test_rubric_limits_on_first_attempt_and_retry(
    tmp_path, monkeypatch, first_finish, limit, retry_limit, second_limit,
):
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0, 0, 0))
    truncated = False

    def handler(body):
        nonlocal truncated
        name = body.get("response_format", {}).get("json_schema", {}).get("name")
        if name == "RubricCheckOutput" and not truncated:
            truncated = True
            return chat_completion("{}", model="test-model", finish_reason=first_finish)
        return control(body)

    with LocalOpenAIServer(handler) as server:
        definition(tmp_path, server.base_url)
        path = tmp_path / "experiment.yaml"
        config = yaml.safe_load(path.read_text())
        config["models"]["simulator"]["max_retries"] = 1
        config["models"]["rubric_check_reasoning_effort"] = "high"
        if limit is not None:
            config["models"]["rubric_check_max_tokens"] = limit
        if retry_limit is not None:
            config["models"]["rubric_check_retry_max_tokens"] = retry_limit
        path.write_text(yaml.safe_dump(config))
        result = asyncio.run(Experiment.load(path).run())
    assert result.ok
    models = read(result.run_dir / "run.json")["effective_models"]
    assert models["rubric_check_max_tokens"] == limit
    assert models["rubric_check_retry_max_tokens"] == retry_limit
    calls = rows(result.run_dir / result.trajectories[0]["directory"], "calls")
    checks = [c for c in calls if c["role"] == "rubric_check"]
    assert checks[0]["status"] == "failed" and checks[1]["status"] == "succeeded"
    assert checks[0]["call_id"] == checks[1]["call_id"] != checks[2]["call_id"]
    assert checks[1]["request"]["reasoning_effort"] == "high"
    for call, body in zip(calls, server.requests, strict=True):
        expected = limit if call["role"] == "rubric_check" and limit is not None else 12000
        if call is checks[1]:
            expected = second_limit
        assert call["request"]["max_tokens"] == body["max_tokens"] == expected


def test_lifecycle_and_recomputation(tmp_path):
    with LocalOpenAIServer(control) as server:
        exp = definition(tmp_path, server.base_url)
        progress = []
        result = asyncio.run(exp.run(progress=progress.append))
    assert result.ok, result.to_dict()
    row, = result.trajectories
    assert row["completed"] == ["pm2:590:s01", "pm2:590:t01", "pm2:590:t02"]
    assert row["initial_version"] == "new" and row["frozen_version"] == "settled"
    assert not row["unexecuted"] and not row["errors"]
    assert [p["completed"] for p in progress] == [0, 1, 2, 3, 3]
    root = result.run_dir / row["directory"]
    calls = rows(root, "calls")
    assert [c["role"] for c in calls] == [
        "init", "draft", "rubric_check", "settle", "draft", "rubric_check", "draft", "rubric_check",
    ]
    assert all(body["thinking"] == {"type": "disabled"} for body in server.requests)
    assert row["costs"]["learning_update"]["calls"] == 2
    assert row["costs"]["learning_answer"]["calls"] == 1
    assert row["costs"]["terminal"]["calls"] == 2 and row["costs"]["environment"]["calls"] == 3
    decisions = [r["data"] for r in rows(root, "decisions")]
    assert [d["kind"] for d in decisions] == [
        "learn_turn", "learn", "close_session", "learn_turn", "close_session",
        "learn_turn", "close_session", "close_learner",
    ]
    assert decisions[0]["data"]["feedback"] is not None
    assert decisions[3]["data"]["feedback"] is decisions[5]["data"]["feedback"] is None
    events = rows(root, "events")
    assert [r["data"]["ref"] for r in events[:3]] == decisions[1]["data"]["events"]
    versions = rows(root, "versions")
    assert [r["stage"] for r in versions] == [
        "init", "open_session", "learn_session", "settle", "freeze", "open_session", "open_session",
    ]
    assert versions[2]["data"]["receipt"]["evidence"] == [decisions[1]["ref"]]
    assert (result.run_dir / row["workspace"]).name == versions[0]["data"]["person_ref"]
    archive = root / "environment"
    report = asyncio.run(score_run(archive, tmp_path / "recomputed"))
    assert report.terminal.model_dump(mode="json") == read(archive / "report/report.json")["terminal"]
    assert report.judge_calls == 0
    assert all("nonpublic-test-value" not in p.read_text() for p in result.run_dir.rglob("*.json*"))


@pytest.mark.parametrize("mode,stage,remaining", [
    ("init", "init", 3), ("learn_turn", "learn_turn", 2), ("commit", "learn_session", 2),
    ("receipt", "learn_session", 2), ("freeze", "freeze", 2), ("drift", "respond", 1),
    ("reuse", "open_session", 1),
])
def test_callback_failure_is_sealed_without_retry(tmp_path, mode, stage, remaining):
    with LocalOpenAIServer(control) as server:
        result = asyncio.run(definition(tmp_path, server.base_url, mode=mode).run())
    row, = result.trajectories
    assert not result.ok and row["status"] == "failed"
    assert row["errors"][0]["stage"] == stage and len(row["unexecuted"]) == remaining
    assert row["run_status"] == "failed"
    root = result.run_dir / row["directory"]
    assert (root / "environment/report/report.json").is_file()
    assert "nonpublic-test-value" not in json.dumps(result.to_dict())
    assert "nonpublic-test-value" not in (root / "environment/run.json").read_text()
    failure = rows(root, "failures")[0]
    assert failure["stage"] == stage and failure["type"] == row["errors"][0]["type"]
    assert failure["type"] in failure["traceback"]
    assert "nonpublic-test-value" not in str(failure)
    if mode == "init":
        assert "[REDACTED]" in failure["traceback"]
        assert failure["message"] == "[REDACTED]"
    if stage == "init":
        assert not server.requests
    else:
        decisions = [item["data"]["kind"] for item in rows(root, "decisions")]
        assert "close_session" in decisions and decisions[-1] == "close_learner"


@pytest.mark.parametrize("mode", ["tool_failure", "cancel"])
def test_failure_after_real_write_and_queued_work(tmp_path, mode, l3_dataset):
    (tmp_path / "L3").symlink_to(l3_dataset, target_is_directory=True)

    async def exercise(exp):
        Probe.started = asyncio.Event()
        task = asyncio.create_task(exp.run(concurrency=1))
        if mode == "cancel":
            await asyncio.wait_for(Probe.started.wait(), timeout=10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert not (await task).ok

    with LocalOpenAIServer(control) as server:
        exp = definition(tmp_path, server.base_url, mode=mode, tools=True, repeats=2)
        asyncio.run(exercise(exp))
    root, = exp.output_dir.iterdir()
    manifest = read(root / "run.json")
    row, other = manifest["trajectories"]
    assert row["unexecuted"] == ["T01"] and not row["completed"]
    directory = root / row["directory"]
    assert [r["data"]["kind"] for r in rows(directory, "events")] == ["user", "tool_call", "tool_result"]
    assert [r["data"]["kind"] for r in rows(directory, "decisions")] == ["close_session", "close_learner"]
    env = directory / "environment"
    if mode == "cancel":
        assert row["status"] == manifest["status"] == "cancelled"
        assert other["unexecuted"] == ["L01", "T01"] and other["status"] == "cancelled"
        record, = read(env / "run.json")["incomplete_sessions"]
    else:
        assert row["status"] == other["status"] == manifest["status"] == "failed"
        record = read(next((env / "trajectories").rglob("*_L01.json")))
        assert record["stop_reason"] == "system_error"
    assert record["tool_trace"][0]["call_id"] == "calendar"
    assert record["final_env_diff"]["added"]["calendar"]["events"]["1"]["title"] == "Review"


@pytest.mark.parametrize("mode", ["approve", "reject", "exception", "cancel", "init"])
def test_inspection_checkpoints_exactly_one_then_continues_or_stops(tmp_path, mode):
    inspected = []
    progress = []

    async def inspect(root, row):
        inspected.append(row["repeat"])
        checkpoint = read(root / "run.json")
        assert [r["status"] for r in checkpoint["trajectories"]] == ["completed", "queued", "queued", "queued"]
        assert len(list((root / "workspaces").iterdir())) == 1
        assert (root / row["directory"] / "environment/report/report.json").is_file()
        assert row == checkpoint["trajectories"][0]
        row["completed"].clear()
        row["errors"].append("nonpublic-test-value")
        if mode == "exception":
            raise OSError("nonpublic-test-value")
        if mode == "cancel":
            raise asyncio.CancelledError()
        return mode == "approve"

    with LocalOpenAIServer(control) as server:
        exp = definition(tmp_path, server.base_url, mode="init" if mode == "init" else "ok", repeats=4)
        run = exp.run(after_first=inspect, progress=progress.append)
        if mode == "cancel":
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(run)
        else:
            result = asyncio.run(run)
            assert result.ok == (mode == "approve")
    root, = exp.output_dir.iterdir()
    manifest = read(root / "run.json")
    first, *remaining = manifest["trajectories"]
    assert "nonpublic-test-value" not in json.dumps(manifest)
    assert inspected == ([] if mode == "init" else [1])
    if mode != "init":
        assert len(first["completed"]) == 3 and first["status"] == "completed"
    assert manifest["inspection"]["status"] == {
        "approve": "approved", "reject": "rejected", "exception": "failed", "cancel": "cancelled", "init": "first_failed",
    }[mode]
    if mode == "approve":
        assert all(row["status"] == "completed" for row in remaining)
        starts = [entry["repeat"] for entry in progress if entry["stage"] == "initialize"]
        assert starts == [1, 2, 3, 4]
        assert len({r["workspace"] for r in manifest["trajectories"]}) == 4
        active = peak = 0
        for entry in progress:
            if entry["stage"] == "initialize":
                active += 1
            if entry["stage"] == "finish":
                active -= 1
            peak = max(active, peak)
        assert active == 0 and peak == 2
    else:
        assert all(len(row["unexecuted"]) == 3 and row["workspace"] is None for row in remaining)
        assert all(event["repeat"] == 1 for event in progress)
        assert manifest["status"] == ("cancelled" if mode == "cancel" else "failed")


def test_each_normal_turn_invokes_feedback_once(tmp_path):
    from tests.dreamskill_eval.test_run_cli import three_turns

    def handler(body):
        return control(body) if body["model"] == "custom" else three_turns(body)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(definition(tmp_path, server.base_url).run())
    assert result.ok
    row, = result.trajectories
    root = result.run_dir / row["directory"]
    records = rows(root, "decisions")
    assert sum(r["data"]["kind"] == "learn" for r in records) == 1
    for session_id in row["completed"]:
        decisions = [r for r in records if r["session_id"] == session_id and r["stage"] == "learn_turn"]
        assert [d["turn"] for d in decisions] == [1, 2, 3]
        exchanges = [d["data"]["data"] for d in decisions]
        assert [x["prompt"] for x in exchanges[1:]] == [x["feedback"] for x in exchanges[:2]]
        assert (exchanges[-1]["feedback"] is None) == (decisions[-1]["phase"] == "terminal")
        answers = [e["data"]["ref"] for e in rows(root, "events")
                   if e["session_id"] == session_id and e["data"]["kind"] == "assistant"]
        assert [x["answer"] for x in exchanges] == answers
    assert sum(call["role"] == "draft" for call in rows(root, "calls")) == 9


def test_scoring_failure_preserves_the_sealed_environment(tmp_path):
    def block_report(event):
        if event["stage"] == "session_completed" and event["unexecuted"] == 0:
            directory, = (tmp_path / "results").glob("*/trajectories/*/environment")
            (directory / "report").mkdir()

    with LocalOpenAIServer(control) as server:
        result = asyncio.run(definition(tmp_path, server.base_url).run(progress=block_report))
    row, = result.trajectories
    assert not result.ok and row["errors"][0]["stage"] == "score"
    assert row["score_status"] is None and len(row["completed"]) == 3
    archive = result.run_dir / row["directory"] / "environment"
    assert read(archive / "run.json")["run_status"] == "completed"
    assert asyncio.run(score_run(archive, tmp_path / "recovered")).terminal.completed == 2
