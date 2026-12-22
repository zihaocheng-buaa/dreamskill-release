"""Installed and in-process checks of Current Session, progress and CLI exit status."""

import asyncio
import json
from pathlib import Path
import subprocess

import pytest
import yaml

from dreamskill.cli import main
from dreamskill_eval import Experiment
from tests.eval import helpers as wire
from tests.eval.helpers import REAL_DATASET_DIR, REPO_ROOT, LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_installed_wheel import installed_eval


__all__ = ["installed_eval"]


def current(tmp_path, url):
    (tmp_path / "L1").symlink_to(REAL_DATASET_DIR, target_is_directory=True)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "dataset": "sample", "dataset_dir": ".", "output_dir": "runs",
        "methods": {"current_session": {}}, "repeats": 2,
        "cases": [{"level": 1, "user_id": "590", "terminal_session_ids": ["pm2:590:t02"]}],
        "models": {
            role: {"model": name, "base_url": url, "api_key_env": "WHEEL_TEST_KEY", "thinking": False, "max_retries": 0}
            for role, name in (("method", "pa"), ("simulator", "test-model"))
        },
    }))
    return path


def three_turns(body):
    if body["model"] == "pa":
        messages = body["messages"]
        return chat_completion(f"Draft {sum(m['role'] == 'user' for m in messages)}", model="pa")
    payload = wire.material(body)
    if wire.schema_name(body) == "RubricCheckOutput":
        if wire.turn_number(payload) <= 2:
            ids = wire.rubric_ids(payload)
            return chat_completion(json.dumps({
                "item_checks": [{"item_id": cid, "reason": "Check", "status": "fail"} for cid in ids],
                "selected_item_id": ids[0],
                "rubric_feedback": f"Please revise draft {wire.turn_number(payload)}.",
            }))
    elif wire.reply_goal(payload) != wire.ACKNOWLEDGEMENT:
        return chat_completion(wire.reply_goal(payload))
    return ok_sim_and_judge_handler(body)


def test_wheel_first_and_fresh_rerun(tmp_path, installed_eval):
    python, env = installed_eval
    assert not tmp_path.is_relative_to(REPO_ROOT)
    with LocalOpenAIServer(three_turns) as server:
        path = current(tmp_path, server.base_url)
        cli = subprocess.run([python.with_name("dreamskill"), "eval", "run", path, "--first"],
                             env=env, cwd=tmp_path, text=True, capture_output=True, timeout=60)
        assert cli.returncode == 0, (cli.stdout, cli.stderr)
        progress = [json.loads(line) for line in cli.stderr.splitlines()]
        assert progress[0]["completed"] == 0 and progress[-1]["completed"] == 2
        script = """import asyncio, json, sys
from pathlib import Path
import dreamskill_eval
assert Path(dreamskill_eval.__file__).is_relative_to(Path(sys.prefix))
assert not {"examples", "benchmark", "mem0", "autoskill", "skillopt"} & sys.modules.keys()
print(json.dumps(asyncio.run(dreamskill_eval.Experiment.load("run.yaml").run(first=True)).to_dict()))
"""
        api = subprocess.run([python, "-I", "-c", script], env=env, cwd=tmp_path, text=True,
                             capture_output=True, timeout=60, check=True)
    roots = []
    workspaces = set()
    for output in (cli.stdout, api.stdout):
        summary = json.loads(output)
        root = Path(summary["run_dir"])
        roots.append(root)
        assert summary["ok"] and json.loads((root / "run.json").read_text())["first"]
        row, = summary["trajectories"]
        assert row["completed"] == ["pm2:590:s01", "pm2:590:t02"]
        assert row["initial_version"] == row["frozen_version"] == "empty"
        workspaces.add(row["workspace"])
        directory = root / row["directory"]
        events = [json.loads(line)["data"] for line in (directory / "events.jsonl").read_text().splitlines()]
        assert [e["kind"] for e in events] == ["user", "assistant"] * 3 + ["user"] + ["user", "assistant"] * 3
        versions = [json.loads(line)["stage"] for line in (directory / "versions.jsonl").read_text().splitlines()]
        assert versions == ["init", "open_session", "learn_session", "freeze", "open_session"]
        assert row["costs"]["terminal"]["calls"] == row["costs"]["learning_answer"]["calls"] == 3
        assert row["costs"]["learning_update"]["calls"] == 0
        assert all("wheel-loopback-key" not in p.read_text() for p in root.rglob("*.json*"))
    assert roots[0] != roots[1] and len(workspaces) == 2
    requests = [body["messages"] for body in server.requests if body["model"] == "pa"]
    assert [len(messages) for messages in requests] == [2, 4, 6] * 4
    assert requests[0][1] != requests[3][1] and requests[:6] == requests[6:]
    assert all("pm2:590:" not in json.dumps(messages) for messages in requests)
    assert all(messages[-1]["content"] == "Please revise draft 2." for messages in requests[2::3])


def test_cli_simulator_error_stops_learning_and_marks_rest(tmp_path, monkeypatch, capsys):
    def fail(body):
        if body["model"] == "pa":
            return chat_completion("Delivered", model="pa")
        return 500, {"error": {"message": "service internal detail"}}

    monkeypatch.setenv("WHEEL_TEST_KEY", "dummy-key")
    with LocalOpenAIServer(fail) as server:
        path = current(tmp_path, server.base_url)
        assert main(["eval", "run", str(path), "--first"]) == 1
    out = capsys.readouterr()
    result = json.loads(out.out)
    row, = result["trajectories"]
    assert row["status"] == "failed" and row["errors"][0]["reason"] == "simulator_error"
    assert row["unexecuted"] == ["pm2:590:t02"]
    directory = Path(result["run_dir"]) / row["directory"]
    record = json.loads(next((directory / "environment/trajectories").rglob("*/sessions/*.json")).read_text())
    assert record["messages"][-1]["content"] == "Delivered"
    assert record["stop_reason"] == "simulator_error"
    assert "learn_session" not in (directory / "versions.jsonl").read_text()
    assert row["costs"]["environment"]["failures"] == 1
    assert "dummy-key" not in out.out + out.err and "service internal detail" not in out.out + out.err


def test_missing_credential_and_invalid_execution_options(tmp_path, monkeypatch):
    monkeypatch.delenv("WHEEL_TEST_KEY", raising=False)
    exp = Experiment.load(current(tmp_path, "http://127.0.0.1:1/v1"))
    assert exp.check().ok
    for options, reason in (({}, "WHEEL_TEST_KEY"), ({"first": 1}, "first"), ({"concurrency": True}, "concurrency"),
                            ({"after_first": print, "first": True}, "after_first")):
        with pytest.raises(ValueError, match=reason):
            asyncio.run(exp.run(**options))
    assert not exp.output_dir.exists()
