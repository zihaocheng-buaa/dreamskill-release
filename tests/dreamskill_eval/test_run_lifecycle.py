"""Verify sealed accounting, stable references and required hook completions."""

import asyncio
import json
import threading

import httpx
import pytest
from openai import AsyncOpenAI

from dreamskill_eval import Experiment, MethodSettings, Receipt, Responder, Session, ToolCall
from dreamskill_eval.models import ModelServices, ModelSettings, summarize_calls
from tests.eval import helpers as wire
from eval import score_run
from tests.dreamskill_eval.test_run import read, rows
from tests.eval.helpers import LocalOpenAIServer, REAL_DATASET_DIR, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_env_and_scoring import USER, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


__all__ = ["agentdojo_repo", "l3_dataset"]


def experiment(root, method, endpoint, *, tools=False, mode="ok"):
    if not tools:
        (root / "L1").symlink_to(REAL_DATASET_DIR, target_is_directory=True)
    config = root / "run.yaml"
    config.write_text(json.dumps({
        "dataset": "local", "dataset_dir": ".", "output_dir": "results",
        "cases": [{"level": 3, "user_id": USER}] if tools else [{"level": 1, "user_id": "590"}],
        "methods": {"custom": {"entry": f"{__name__}:{method.__name__}", "mode": mode}},
        "models": {
            role: {"model": "test-model", "thinking": False, "max_retries": 0,
                   "api_key_env": role.upper(), "base_url": endpoint}
            for role in ("method", "simulator")
        },
    }))
    return Experiment.load(config)


class Options(MethodSettings):
    mode: str


class Parallel(Responder):
    Settings = Options

    async def respond(self, turn):
        model = self.resources.model
        if self.tasks:
            return "Delivered"

        async def generate(role):
            messages = [{"role": "user", "content": role}]
            try:
                if role == "slow" and self.settings.mode.endswith("sdk"):
                    async with AsyncOpenAI(
                        base_url="https://managed.invalid/v1", api_key="managed", max_retries=0,
                        http_client=httpx.AsyncClient(transport=model.transport(role)),
                    ) as client:
                        return await client.chat.completions.create(model=model.model, messages=messages)
                return await model.complete(role, messages)
            finally:
                if role == "slow":
                    await self.release.wait()
                    with pytest.raises(RuntimeError, match="active model scope"):
                        await model.complete("late", messages)

        type(self).tasks = [asyncio.create_task(generate(role)) for role in ("slow", "fast")]
        if self.settings.mode.startswith("early"):
            return await self.tasks[1]
        answers = await asyncio.gather(*self.tasks)
        return answers[0]


@pytest.mark.parametrize("mode", ["direct", "sdk", "early_direct", "early_sdk"])
def test_inflight_sibling_is_accounted_before_return(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("METHOD", "local-placeholder-method")
    monkeypatch.setenv("SIMULATOR", "local-placeholder-simulator")

    async def exercise():
        Parallel.tasks = []
        Parallel.release = asyncio.Event()
        received = asyncio.Event()
        sent = []
        early = mode.startswith("early")

        async def endpoint(reader, writer):
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(h for h in headers.splitlines() if h.lower().startswith(b"content-length:"))
                request = json.loads(await reader.readexactly(int(length.partition(b":")[2])))
                status = b"200 OK"
                if "response_format" in request or wire.is_user_request(request):
                    payload = ok_sim_and_judge_handler(request)
                else:
                    role = request["messages"][0]["content"]
                    sent.append(role)
                    if role == "slow":
                        received.set()
                        await reader.read()
                        return
                    await received.wait()
                    if early:
                        payload = chat_completion("Selected", prompt_tokens=7, completion_tokens=1)
                    else:
                        status = b"400 Bad Request"
                        payload = {
                            "error": {"message": "invalid"}, "usage": {"prompt_tokens": 7, "completion_tokens": 1},
                        }
                data = json.dumps(payload).encode()
                writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\nConnection: close\r\n"
                             b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data)
                await writer.drain()
            finally:
                writer.close()

        async with await asyncio.start_server(endpoint, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
            try:
                exp = experiment(tmp_path, Parallel, url, mode=mode)
                result = await asyncio.wait_for(exp.run(), timeout=8)
                row, = result.trajectories
                assert result.ok is early, row["errors"]
                if not early:
                    assert row["errors"][0]["stage"] == "respond"
                directory = result.run_dir / row["directory"]
                journal = directory / "calls.jsonl"
                at_return = journal.read_bytes()
            finally:
                Parallel.release.set()
            outcomes = await asyncio.gather(*Parallel.tasks, return_exceptions=True)
            assert isinstance(outcomes[0], asyncio.CancelledError)
            assert sorted(sent) == ["fast", "slow"]
            assert journal.read_bytes() == at_return
            calls = rows(directory, "calls")
            assert len([r for r in calls if r["bucket"] == "learning_answer"]) == 2
            assert all(r["sent"] for r in calls)
            slow, = (r for r in calls if r["role"] == "slow")
            assert slow["outcome_unknown"] and slow["status"] == "cancelled"
            sealed, = read(result.run_dir / "run.json")["trajectories"]
            assert sealed["costs"] == row["costs"] == summarize_calls(calls)
            costs = row["costs"]["learning_answer"]
            assert costs["calls"] == 2 and costs["cancelled"] == costs["missing_usage_calls"] == 1
            assert costs["input_tokens"] == 7 and costs["output_tokens"] == 1 and costs["status"] == "partial"
            archive = directory / "environment"
            sessions = [read(p) for p in (archive / "trajectories").glob("*/sessions/*.json")]
            sessions.extend(read(archive / "run.json")["incomplete_sessions"])
            learning, = (s for s in sessions if s["phase"] == "learning")
            usage = learning["system_usage"]
            assert usage == {key: costs[key] for key in usage}
            report = read(archive / "report/report.json")["usage"]["system_learning_respond"]
            assert report == {**usage, "status": "partial"}
            offline = await score_run(archive, tmp_path / "recomputed")
            assert offline.usage.system_learning_respond.model_dump(mode="json") == report

    asyncio.run(exercise())


def test_finishing_response_preserves_prior_update_and_new_cleanup_scopes(monkeypatch):
    monkeypatch.setenv("METHOD", "local-placeholder-method")
    received, release = threading.Event(), threading.Event()
    messages = [{"role": "user", "content": "work"}]

    def endpoint(body):
        received.set()
        assert release.wait(timeout=5)
        return chat_completion("Done")

    async def exercise(url):
        config = ModelSettings(model="test-model", base_url=url, api_key_env="METHOD", thinking=False)
        async with ModelServices(config, config) as services:
            with services.scope("learning", purpose="update") as update:
                prior = asyncio.create_task(services.method.complete("prior", messages))
            try:
                assert await asyncio.to_thread(received.wait, 3)
                with services.scope("learning") as answer:
                    late = asyncio.create_task(services.method.complete("late", messages))
                    await services.finish_response()
                    with pytest.raises(RuntimeError, match="active model scope"):
                        await late
                assert not prior.done() and answer.usage.calls == 0
            finally:
                release.set()
            assert await prior == "Done" and update.usage.calls == 1
            with services.scope("learning", purpose="update") as cleanup:
                assert await services.method.complete("cleanup", messages) == "Done"
            assert cleanup.usage.calls == 1
            assert [r["role"] for r in services.records] == ["prior", "cleanup"]

    with LocalOpenAIServer(endpoint) as server:
        asyncio.run(exercise(server.base_url))


class Hooks:
    Settings = Options
    version = "v1"

    @classmethod
    async def init(cls, settings, resources):
        instance = cls()
        instance.mode = settings.mode
        instance.resources = resources
        return instance

    async def open_session(self):
        return HookSession(self)

    async def learn_session(self, session, experience):
        ref = self.resources.record(
            "learn", events=[e.ref for e in experience.events], detail="check local-placeholder-simulator",
            counters=[{e.ref: i for i, e in enumerate(experience.events)}],
        )
        return Receipt(decision="unchanged", version=self.version, reason="no update", evidence=(ref,))

    async def freeze(self):
        return self

    async def aclose(self):
        if self.mode == "learner":
            return False


class HookSession(Session):
    def __init__(self, learner):
        self.learner = learner

    async def respond(self, turn):
        if turn.tools:
            await turn.call_tool(ToolCall(call_id="probe", name="get_current_day", arguments={}))
        return "Delivered"

    async def process(self):
        self.learner.resources.record("processed")

    async def learn_turn(self, exchange):
        if self.learner.mode == "missed_await":
            return self.process()
        if self.learner.mode == "false":
            return False
        await self.process()

    async def aclose(self):
        if self.learner.mode == "session":
            return self.process()


@pytest.mark.parametrize("mode,stage", [
    ("missed_await", "learn_turn"), ("false", "learn_turn"), ("session", "close_session"), ("learner", "close_learner"),
])
def test_invalid_callback_completion_stops_trajectory(tmp_path, monkeypatch, mode, stage):
    monkeypatch.setenv("METHOD", "local-placeholder-method")
    monkeypatch.setenv("SIMULATOR", "local-placeholder-simulator")
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        result = asyncio.run(experiment(tmp_path, Hooks, server.base_url, mode=mode).run())
    row, = result.trajectories
    assert not result.ok and row["errors"][0]["stage"] == stage
    assert "must return None" in row["errors"][0]["reason"]
    if stage == "learn_turn":
        assert not rows(result.run_dir / row["directory"], "decisions")
        assert len(row["unexecuted"]) == 2 and not row["completed"]


@pytest.mark.parametrize("key", ["id", "x", "a"])
def test_short_keys_do_not_break_evidence_links(tmp_path, monkeypatch, l3_dataset, key):
    monkeypatch.setenv("METHOD", key)
    monkeypatch.setenv("SIMULATOR", "local-placeholder-simulator")
    (tmp_path / "L3").symlink_to(l3_dataset, target_is_directory=True)
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        result = asyncio.run(experiment(tmp_path, Hooks, server.base_url, tools=True).run())
    assert result.ok, result.to_dict()
    row, = result.trajectories
    directory = result.run_dir / row["directory"]
    events = [r["data"] for r in rows(directory, "events") if r["phase"] == "learning"]
    assert [e["kind"] for e in events] == ["user", "tool_call", "tool_result", "assistant", "user"]
    assert events[0]["message_id"] == "L01:u0" and events[1]["call_index"] == events[2]["call_index"] == 1
    assert all(e["person_ref"] == row["workspace"].split("/")[-1] for e in events)
    decision, = (r["data"] for r in rows(directory, "decisions") if r["stage"] == "learn_session")
    assert decision["data"]["events"] == [e["ref"] for e in events]
    assert decision["data"]["counters"] == [{e["ref"]: i for i, e in enumerate(events)}]
    assert "local-placeholder-simulator" not in json.dumps(decision)
    receipt, = (r["data"]["receipt"] for r in rows(directory, "versions") if r["stage"] == "learn_session")
    assert receipt["decision"] == "unchanged" and receipt["evidence"] == [decision["ref"]]


class Counters(Responder):
    Settings = Options

    async def respond(self, turn):
        self.resources.record(
            "stats", counters=[{
                "synthetic-method": 3, "[REDACTED]": 9, "synthetic-simulator": 5, "[REDACTED]#2": 8,
                "prefix-synthetic-method": {"synthetic-simulator": "synthetic-method"},
            }],
        )
        return "Ready"


def test_private_counter_keys_are_redacted_without_colliding(tmp_path, monkeypatch):
    monkeypatch.setenv("METHOD", "synthetic-method")
    monkeypatch.setenv("SIMULATOR", "synthetic-simulator")
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        result = asyncio.run(experiment(tmp_path, Counters, server.base_url).run())
    assert result.ok
    row, = result.trajectories
    decisions = rows(result.run_dir / row["directory"], "decisions")
    assert decisions and "synthetic-" not in json.dumps(decisions)
    for decision in decisions:
        counts, = decision["data"]["data"]["counters"]
        assert counts["[REDACTED]"] == 9 and counts["[REDACTED]#2"] == 8
        assert counts["prefix-[REDACTED]"] == {"[REDACTED]": "[REDACTED]"}
        assert sorted(v for v in counts.values() if isinstance(v, int)) == [3, 5, 8, 9]


class Interrupted(Responder):
    Settings = Options

    async def respond(self, turn):
        return await self.resources.model.complete("sent", [{"role": "user", "content": "await"}])


def test_cancel_before_submitting_reply_preserves_only_trajectory_costs(tmp_path, monkeypatch):
    monkeypatch.setenv("METHOD", "local-placeholder-method")
    monkeypatch.setenv("SIMULATOR", "local-placeholder-simulator")
    received, release = threading.Event(), threading.Event()

    def endpoint(body):
        received.set()
        assert release.wait(timeout=5)
        return chat_completion("Late")

    async def exercise(exp):
        task = asyncio.create_task(exp.run())
        try:
            assert await asyncio.to_thread(received.wait, 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
        finally:
            release.set()

    with LocalOpenAIServer(endpoint) as server:
        exp = experiment(tmp_path, Interrupted, server.base_url)
        asyncio.run(exercise(exp))
    root, = exp.output_dir.iterdir()
    row, = read(root / "run.json")["trajectories"]
    assert row["status"] == "cancelled" and not row["completed"]
    directory = root / row["directory"]
    call, = rows(directory, "calls")
    assert call["sent"] and call["outcome_unknown"] and call["status"] == "cancelled"
    assert row["costs"] == summarize_calls([call])
    costs = row["costs"]["learning_answer"]
    assert costs["calls"] == costs["missing_usage_calls"] == 1 and costs["status"] == "unknown"
    archive = directory / "environment"
    incomplete, = read(archive / "run.json")["incomplete_sessions"]
    assert not incomplete["assistant_replies"] and incomplete["completed_turns"] == 0
    assert incomplete["system_usage"]["calls"] == 0
    report = read(archive / "report/report.json")["usage"]["system_learning_respond"]
    assert report["status"] == "none" and report["calls"] == 0
    offline = asyncio.run(score_run(archive, tmp_path / "recomputed"))
    assert offline.usage.system_learning_respond.model_dump(mode="json") == report
