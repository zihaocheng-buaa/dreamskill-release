"""Exercise the installed eval entrypoints without importing from the checkout."""

import asyncio
import json
import shutil
import subprocess
import sys

import pytest

from tests.eval import helpers as wire
from tests.eval.helpers import (
    REAL_DATASET_DIR, REPO_ROOT, LocalOpenAIServer, chat_completion, clean_subprocess_env,
    ok_sim_and_judge_handler,
)
from tests.eval.test_l3_env_and_scoring import _two_turn_simulator, l3_dataset, seal_l3_run
from tests.eval.test_level_and_tool_backends import agentdojo_repo


def run(command, *, cwd, env):
    return subprocess.run(command, cwd=cwd, env=env, check=True, text=True, capture_output=True)


@pytest.fixture(scope="module")
def installed_eval(tmp_path_factory):
    root = tmp_path_factory.mktemp("installed-eval")
    dist = root / "dist"
    environment = root / "wheel-env"
    python = environment / "bin" / "python"
    env = clean_subprocess_env({"UV_PROJECT_ENVIRONMENT": str(environment), "WHEEL_TEST_KEY": "wheel-loopback-key"})
    run(["uv", "build", "--project", str(REPO_ROOT), "--wheel", "--out-dir", str(dist)], cwd=root, env=env)
    run(["uv", "sync", "--project", str(REPO_ROOT), "--locked", "--no-dev", "--no-install-project",
         "--python", sys.executable], cwd=root, env=env)
    (wheel,) = dist.glob("*.whl")
    run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)], cwd=root, env=env)
    return python, env


def test_score_run_outside_checkout(tmp_path, installed_eval):
    python, env = installed_eval
    dataset = tmp_path / "dataset"
    for part in ("public", "private/user_cards", "private/rubrics"):
        target = dataset / part / "590.json"
        target.parent.mkdir(parents=True)
        shutil.copyfile(REAL_DATASET_DIR / part / "590.json", target)

    def original_handler(body):
        if body["model"] == "agent":
            return chat_completion("Agent answer.", model=body["model"])
        payload = wire.material(body)
        if (wire.schema_name(body) == "RubricCheckOutput"
                and wire.turn_number(payload) == 1 and "working on fine details" in wire.utterances(payload, "User")[0]):
            ids = wire.rubric_ids(payload)
            return chat_completion(json.dumps({
                "item_checks": [
                    {"item_id": cid, "reason": "check", "status": "fail" if idx == 0 else "pass"}
                    for idx, cid in enumerate(ids)
                ],
                "selected_item_id": ids[0],
                "rubric_feedback": "Clarify the first requirement.",
            }))
        return ok_sim_and_judge_handler(body)

    archive = tmp_path / "sealed"
    with LocalOpenAIServer(original_handler) as server:
        run([str(python), "-I", str(REPO_ROOT / "examples" / "noskill.py"),
             "--dataset", str(dataset), "--output", str(archive), "--user", "590", "--max-turns", "3",
             "--model", "agent", "--user-model", "simulator", "--judge-model", "original-judge",
             "--base-url", server.base_url, "--api-key-env", "WHEEL_TEST_KEY", "--max-retries", "0"],
            cwd=tmp_path, env=env)

    manifest = json.loads((archive / "run.json").read_text())
    assert (manifest["format_version"], manifest["level"]) == ("eval-run-v4", 1)
    assert json.loads((archive / "report/report.json").read_text())["format_version"] == "eval-report-v4"
    simulator = [body for body in server.requests if body["model"] == "simulator"]
    assert [wire.schema_name(body) for body in simulator] == [
        "RubricCheckOutput", None, "RubricCheckOutput", "RubricCheckOutput", "RubricCheckOutput",
    ]
    for body in simulator:
        payload = wire.material(body)
        assert not any(key in payload for key in ("prior_passed_item_ids", "max_turns", "session_kind", "phase"))
        if wire.is_user_request(body):
            assert "## Voice Samples" in payload
            assert all(key not in payload for key in ("## Rubric", "## Known Facts", "task_goal", "item_checks"))
        else:
            assert wire.rubric_ids(payload)
            assert "## Voice Samples" not in payload
    assert wire.reply_goal(wire.material(simulator[1])) == "Clarify the first requirement."

    shutil.rmtree(dataset / "public")
    shutil.rmtree(dataset / "private" / "user_cards")
    manifest = (archive / "run.json").read_bytes()
    output = tmp_path / "rescore"
    script = tmp_path / "score.py"
    script.write_text(
        """\
import asyncio
import json
from pathlib import Path
import sys

import eval
from eval import ModelConfig, score_run

repo, archive, output, url = sys.argv[1:]
module = Path(eval.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix))
assert not module.is_relative_to(Path(repo))
assert all(not Path(entry).resolve().is_relative_to(Path(repo)) for entry in sys.path)
report = asyncio.run(score_run(
    archive, output,
    ModelConfig(model="offline-judge", base_url=url, api_key_env="WHEEL_TEST_KEY", max_retries=0),
))
assert not {"dreamskill", "benchmark", "examples"} & sys.modules.keys()
print(json.dumps([report.run_status, report.score_status, report.judge_calls, report.judge_config.model]))
""",
        encoding="utf-8",
    )

    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge:
        result = run([str(python), "-I", str(script), str(REPO_ROOT), str(archive), str(output),
                      judge.base_url], cwd=tmp_path, env=env)
    assert json.loads(result.stdout) == ["completed", "completed", 4, "offline-judge"]
    assert (archive / "run.json").read_bytes() == manifest
    payloads = []
    for body in judge.requests:
        assert body["model"] == "offline-judge"
        assert body["response_format"]["json_schema"]["name"] == "SessionJudgeOutput"
        payload = json.loads(body["messages"][1]["content"])
        assert set(payload) == {"session_id", "phase", "session_kind", "evaluation_scope", "transcript",
                                "rubric", "active_facts"}
        assert set(payload["rubric"][0]) == {"item_id", "category", "requirement", "applies_when", "source_session_ids"}
        payloads.append(payload)
    learning = {p["evaluation_scope"]: p["transcript"] for p in payloads if p["phase"] == "learning"}
    assert set(learning) == {"turn1_scoring", "full_session_scoring"}
    assert [m["role"] for m in learning["full_session_scoring"]] == ["user", "assistant", "user", "assistant"]
    assert learning["turn1_scoring"] == learning["full_session_scoring"][:2]


def test_level_3_scores_in_installed_wheel_without_tool_packages(tmp_path, installed_eval, l3_dataset, monkeypatch):
    python, env = installed_eval
    monkeypatch.setenv("OPENAI_API_KEY", "wheel-loopback-key")
    archive = tmp_path / "sealed-l3"
    with LocalOpenAIServer(_two_turn_simulator) as server:
        original = asyncio.run(seal_l3_run(l3_dataset, archive, server.base_url))
    assert original.run_status == original.score_status == "completed"
    shutil.rmtree(l3_dataset / "private" / "tool_envs")
    script = tmp_path / "score_l3.py"
    script.write_text(
        """\
import asyncio
from importlib.util import find_spec
import json
from pathlib import Path
import sys

import eval
from eval import ModelConfig, score_run

archive, output, url = sys.argv[1:]
assert Path(eval.__file__).resolve().is_relative_to(Path(sys.prefix))
assert all(find_spec(package) is None for package in ("vita", "agentdojo"))
report = asyncio.run(score_run(
    archive, output,
    ModelConfig(model="offline-judge", base_url=url, api_key_env="WHEEL_TEST_KEY", max_retries=0),
))
assert all(name.split(".")[0] not in {"vita", "agentdojo"} for name in sys.modules)
print(json.dumps([report.level, report.run_status, report.score_status,
                  report.learning.unscorable, report.terminal.unscorable]))
""",
        encoding="utf-8",
    )
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge:
        result = run([str(python), "-I", str(script), str(archive), str(tmp_path / "rescore"), judge.base_url],
                     cwd=tmp_path, env=env)
    assert json.loads(result.stdout) == [3, "completed", "completed", 0, 0]
    payloads = [json.loads(body["messages"][1]["content"]) for body in judge.requests]
    learning = {p["evaluation_scope"]: p for p in payloads if p["phase"] == "learning"}
    assert [r["call_id"] for r in learning["turn1_scoring"]["tool_trace"]] == ["read"]
    assert learning["turn1_scoring"]["env_diff"] == {}
    assert [r["call_id"] for r in learning["full_session_scoring"]["tool_trace"]] == ["read", "write"]
    assert learning["full_session_scoring"]["env_diff"]["added"]["calendar"]["events"]["1"]["title"] == "Standup"
