"""Exercise real cancellation boundaries through the runner and CLI with loopback models."""

import asyncio
import json

import pytest
import yaml

from dreamskill.cli import main
from dreamskill_eval import Experiment, Report
from dreamskill_eval.checkpoint import exclusive_run
from tests.eval.helpers import LocalOpenAIServer
from tests.dreamskill_eval.test_run import control, definition, read, rows
from tests.dreamskill_eval.test_run_cli import current, three_turns


def interrupt_after(count):
    def interrupt(event):
        if event["stage"] == "session_completed" and event["completed"] == count:
            raise asyncio.CancelledError()
    return interrupt


def resume_after_learning(exp):
    """Interrupt at the first confirmed learning boundary, then reopen from disk."""
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(exp.run(progress=interrupt_after(1)))
    root, = exp.output_dir.iterdir()
    result = asyncio.run(exp.run(resume=root))
    assert result.ok, result.to_dict()
    assert Report.open(root).ok
    return result


@pytest.mark.parametrize("name", ["current_session", "full_history", "naive_rag", "agentic_rag"])
def test_resume_learning_then_frozen_without_replaying(tmp_path, monkeypatch, name):
    monkeypatch.setenv("TEST_KEY", "private-loopback-key")
    with LocalOpenAIServer(control) as server:
        exp = definition(tmp_path, server.base_url).model_copy(update={"methods": {name: {}}})
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exp.run(progress=interrupt_after(1)))
        root, = exp.output_dir.iterdir()
        original = read(root / "run.json")
        with pytest.raises(ValueError, match="plan"):
            asyncio.run(exp.model_copy(update={"max_turns": 55}).run(resume=root))
        with exclusive_run(root), pytest.raises(ValueError, match="another process"):
            asyncio.run(exp.run(resume=root))
        assert read(root / "run.json") == original
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exp.run(resume=root, progress=interrupt_after(2)))
        result = asyncio.run(exp.run(resume=root, concurrency=1))
        row, = result.trajectories
        assert result.ok and Report.open(root).ok, row["errors"]
        assert len(row["attempts"]) == 2
        assert len(row["completed"]) == 3
        folder = root / row["directory"]
        assert len(rows(folder, "calls")) == len(server.requests)
        assert [r["request"] for r in rows(folder, "model_io")] == server.requests
        versions = rows(folder, "versions")
        assert len([v for v in versions if v["stage"] == "learn_session"]) == 1
        assert len([v for v in versions if v["stage"] == "freeze"]) == 1
        assert row["frozen_version"] == row["attempts"][1]["frozen_version"]
        if name == "full_history":
            assert any(m["content"] == "Earlier conversation with this user."
                       for r in server.requests if r["model"] == "custom" for m in r["messages"])
        count = len(server.requests)
        assert asyncio.run(exp.run(resume=root)).ok
        assert len(server.requests) == count


def test_cli_bar_and_completed_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WHEEL_TEST_KEY", "private-loopback-key")
    with LocalOpenAIServer(three_turns) as server:
        config = current(tmp_path, server.base_url)
        args = ["eval", "run", str(config), "--progress", "bar"]
        assert main(args) == 0
        out = capsys.readouterr()
        assert "100%" in out.err and "4/4" in out.err
        root = json.loads(out.out)["run_dir"]
        count = len(server.requests)
        assert main([*args, "--resume", root]) == 0
        assert len(server.requests) == count


def test_resume_rejects_changed_card(tmp_path, monkeypatch):
    from tests.dreamskill_eval.test_history_sessions import fixture, service

    monkeypatch.setenv("TEST_KEY", "private-loopback-key")
    fixture(tmp_path / "L2", "reader")
    with LocalOpenAIServer(service) as server:
        definition(tmp_path, server.base_url)
        path = tmp_path / "experiment.yaml"
        raw = yaml.safe_load(path.read_text())
        raw["cases"] = [{"level": 2, "user_id": "reader"}]
        raw["models"]["method"]["model"] = "test-pa"
        raw["methods"] = {"current_session": {}}
        path.write_text(yaml.safe_dump(raw))
        exp = Experiment.load(path)
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exp.run(progress=interrupt_after(1)))
        root, = exp.output_dir.iterdir()
        card = tmp_path / "L2/private/user_cards/reader.json"
        card.write_text(card.read_text() + "\n")
        with pytest.raises(ValueError, match="input_sha256"):
            asyncio.run(exp.run(resume=root))


def test_retry_incomplete_session_preserves_cost_and_completed_repeat(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "private-loopback-key")
    fail_next = False

    def handler(body):
        nonlocal fail_next
        if fail_next and body["model"] == "custom":
            fail_next = False
            return 422, {"error": {"message": "controlled terminal failure"}}
        return control(body)

    def fail_first_terminal(event):
        nonlocal fail_next
        if event["repeat"] == 2 and event["stage"] == "session_completed" and event["completed"] == 1:
            fail_next = True

    with LocalOpenAIServer(handler) as server:
        exp = definition(tmp_path, server.base_url, repeats=2).model_copy(update={"methods": {"full_history": {}}})
        first = asyncio.run(exp.run(concurrency=1, progress=fail_first_terminal))
        assert [r["status"] for r in first.trajectories] == ["completed", "failed"]
        prior = first.run_dir / first.trajectories[1]["directory"]
        before = rows(prior, "calls")
        assert before[-1]["status"] == "failed"
        result = asyncio.run(exp.run(resume=first.run_dir))
        assert result.ok and Report.open(result).ok
        assert result.trajectories[0] == first.trajectories[0]
        current = result.trajectories[1]
        recorded = rows(result.run_dir / current["directory"], "calls")
        assert recorded[:len(before)] == rows(prior, "calls") == before
        assert current["costs"]["terminal"]["failures"] == 1
        assert current["costs"]["terminal"]["calls"] == 3
        assert current["costs"]["learning_answer"]["calls"] == 1
        assert sum(cost["calls"] for row in result.trajectories for cost in row["costs"].values()) == len(server.requests)
