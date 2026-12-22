"""Module-boundary decoupling, unregistered agent subprocess, and examples/noskill.py tests."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.eval import helpers as wire
from tests.eval.helpers import (
    REAL_DATASET_DIR,
    REPO_ROOT,
    SSEResponse,
    LocalOpenAIServer,
    chat_completion,
    clean_subprocess_env,
    ok_sim_and_judge_handler,
    sse_chat_completion,
)

NOSKILL_SCRIPT = REPO_ROOT / "examples" / "noskill.py"
FORBIDDEN_EVAL_IMPORT_ROOTS = frozenset({"dreamskill", "benchmark", "examples"})


def test_eval_package_enforces_one_way_zero_method_dependency_boundary(tmp_path: Path) -> None:
    """`src/eval/` never imports `dreamskill`, `benchmark`, or `examples` statically or at runtime."""
    eval_src_dir = REPO_ROOT / "src" / "eval"
    py_files = sorted(eval_src_dir.rglob("*.py"))
    assert len(py_files) >= 8

    violations: list[str] = []
    for py_file in py_files:
        rel_path = py_file.relative_to(eval_src_dir)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in FORBIDDEN_EVAL_IMPORT_ROOTS:
                        violations.append(f"{rel_path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                if node.module.split(".", 1)[0] in FORBIDDEN_EVAL_IMPORT_ROOTS:
                    violations.append(f"{rel_path}:{node.lineno}: from {node.module} import ...")
    assert violations == [], f"forbidden imports in src/eval: {violations}"

    probe = (
        "import importlib, importlib.util, json, pkgutil, sys, eval\n"
        "loaded = ['eval']\n"
        "for mod in pkgutil.walk_packages(eval.__path__, 'eval.'):\n"
        "    importlib.import_module(mod.name)\n"
        "    loaded.append(mod.name)\n"
        "print(json.dumps({\n"
        "    'eval_file': eval.__file__,\n"
        "    'loaded_count': len(loaded),\n"
        "    'dreamskill_loaded': any(k == 'dreamskill' or k.startswith('dreamskill.') for k in sys.modules),\n"
        "    'benchmark_loaded': any(k == 'benchmark' or k.startswith('benchmark.') for k in sys.modules),\n"
        "    'examples_loaded': any(k == 'examples' or k.startswith('examples.') for k in sys.modules),\n"
        "    'benchmark_spec': importlib.util.find_spec('benchmark') is not None,\n"
        "    'examples_spec': importlib.util.find_spec('examples') is not None,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=str(tmp_path),
        env=clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    assert Path(info["eval_file"]).resolve() == (eval_src_dir / "__init__.py").resolve()
    assert info["loaded_count"] >= 8
    assert info["dreamskill_loaded"] is False
    assert info["benchmark_loaded"] is False
    assert info["examples_loaded"] is False
    assert info["benchmark_spec"] is False
    assert info["examples_spec"] is False


def _make_590_boundary_handler(agent_requests: list[dict[str, Any]]):
    """Shared local HTTP OpenAI model handler routing simulator, judge, and agent endpoints."""

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        rf = body.get("response_format")
        if rf is None and not wire.is_user_request(body):
            agent_requests.append(body)
            last_user = body["messages"][-1]["content"]
            return chat_completion(
                f"Agent response for: {last_user[:80]}",
                model=body["model"],
                prompt_tokens=25,
                completion_tokens=15,
            )

        schema_name = wire.schema_name(body)
        payload = wire.material(body)

        if schema_name == "RubricCheckOutput":
            turn = wire.turn_number(payload)
            cids = wire.rubric_ids(payload)
            if turn == 1 and "working on fine details" in wire.utterances(payload, "User")[0]:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "p1", "reason": "missed lighting detail", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Address whether monitor lighting triggers the eye pressure.",
                        }
                    ),
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )

        if schema_name is None:
            if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
                return chat_completion(
                    "Thanks, that makes sense for my monitor setup.",
                    prompt_tokens=12,
                    completion_tokens=6,
                )
            return chat_completion(
                f"Could you also cover: {wire.reply_goal(payload)}",
                prompt_tokens=12,
                completion_tokens=6,
            )

        assert schema_name == "SessionJudgeOutput"
        cids = [c["item_id"] for c in payload["rubric"]]
        grades = [{"item_id": cid, "reason": "verified against transcript", "status": "pass"} for cid in cids]
        return chat_completion(json.dumps({"grades": grades}), prompt_tokens=30, completion_tokens=10)

    return handler


@pytest.fixture(params=["direct", "socks5h"])
def proxy_env(request: pytest.FixtureRequest) -> dict[str, str]:
    if request.param == "direct":
        return {}
    return {
        "ALL_PROXY": "socks5h://127.0.0.1:7890",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }


def test_isolated_out_of_repo_unregistered_agent_on_user_590(
    proxy_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """Outside the repo under `python -I`, an unregistered agent completes user 590 via the 5 public async methods without loading dreamskill."""
    out_dir = tmp_path / "out-unregistered-590"
    external_script = tmp_path / "external_agent.py"
    external_script.write_text(
        """\
import asyncio
import json
import os
import sys
from pathlib import Path

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, TokenUsage, TurnInput


class BrandNewUnregisteredAgent:
    \"\"\"An agent class completely unknown to the eval package.\"\"\"

    def __init__(self) -> None:
        self.learned_transcripts: list[tuple[str, int]] = []

    def respond(self, turn: TurnInput) -> AssistantReply:
        return AssistantReply(
            content=f"[unregistered:{turn.session_id}:t{turn.turn}] reply to {len(turn.messages)} msgs",
            usage=TokenUsage(input_tokens=11, output_tokens=7, total_tokens=18, calls=1),
        )


async def main() -> None:
    dataset_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    base_url = sys.argv[3]

    config = RunConfig(
        dataset_dir=dataset_dir,
        level=1,
        user_ids=["590"],
        max_turns=3,
        simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_EXT_KEY", max_retries=0),
        judge=ModelConfig(model="judge-model", base_url=base_url, api_key_env="EVAL_EXT_KEY", max_retries=0),
        output_dir=output_dir,
        system_name="brand-new-unregistered-agent",
    )

    agent = BrandNewUnregisteredAgent()
    env = await EvalEnv.init(config)
    await env.reset("590")

    while (turn := await env.next_session(phase="learning")) is not None:
        cur: TurnInput | SessionEnd = turn
        while isinstance(cur, TurnInput):
            cur = await env.step(cur, agent.respond(cur))
        agent.learned_transcripts.append((cur.session_id, len(cur.public_transcript)))

    terminal_ids: list[str] = []
    while (turn := await env.next_session(phase="terminal")) is not None:
        cur = turn
        while isinstance(cur, TurnInput):
            cur = await env.step(cur, agent.respond(cur))
        terminal_ids.append(cur.session_id)

    report = await env.close()
    assert "dreamskill" not in sys.modules, "EvalEnv execution must never load dreamskill"
    print(json.dumps({
        "learned": agent.learned_transcripts,
        "all_proxy": os.environ.get("ALL_PROXY"),
        "terminal_ids": terminal_ids,
        "report_path": report.report_path,
        "user_ids": list(report.user_ids),
        "run_status": report.run_status,
        "score_status": report.score_status,
    }))


asyncio.run(main())
""",
        encoding="utf-8",
    )

    agent_requests: list[dict[str, Any]] = []
    with LocalOpenAIServer(_make_590_boundary_handler(agent_requests)) as server:
        proc = subprocess.run(
            [sys.executable, "-I", str(external_script), str(REAL_DATASET_DIR), str(out_dir), server.base_url],
            cwd=str(tmp_path),
            env=clean_subprocess_env({**proxy_env, "EVAL_EXT_KEY": "test-clean-venv-secret"}),
            capture_output=True,
            text=True,
            check=False,
        )

    assert proc.returncode == 0, f"external agent failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["all_proxy"] == proxy_env.get("ALL_PROXY")
    assert summary["user_ids"] == ["590"]
    assert summary["run_status"] == "completed"
    assert summary["score_status"] == "completed"
    assert summary["learned"] == [["pm2:590:s01", 5]]
    assert summary["terminal_ids"] == ["pm2:590:t01", "pm2:590:t02"]

    report_data = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
    assert report_data["user_ids"] == ["590"]
    assert list(report_data["users"].keys()) == ["590"]
    assert report_data["planned_learning_sessions"] == 1
    assert report_data["completed_learning_sessions"] == 1
    assert report_data["planned_terminal_sessions"] == 2
    assert report_data["completed_terminal_sessions"] == 2
    assert report_data["terminal"]["passed"] == 2
    assert report_data["terminal"]["avg_turns"] == pytest.approx(1.0)
    assert "test-clean-venv-secret" not in Path(summary["report_path"]).read_text(encoding="utf-8")


def _run_noskill_cli_590(
    *,
    out_dir: Path,
    base_url: str,
    api_key_env: str,
    api_key_value: str,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run examples/noskill.py for user 590 under `python -I` outside the repo."""
    env_vars = {**(extra_env or {}), api_key_env: api_key_value}
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(NOSKILL_SCRIPT),
            "--dataset",
            str(REAL_DATASET_DIR),
            "--output",
            str(out_dir),
            "--user",
            "590",
            "--max-turns",
            "3",
            "--model",
            "noskill-model",
            "--user-model",
            "sim-model",
            "--judge-model",
            "judge-model",
            "--base-url",
            base_url,
            "--api-key-env",
            api_key_env,
            "--max-retries",
            "0",
        ],
        cwd=str(cwd),
        env=clean_subprocess_env(env_vars),
        capture_output=True,
        text=True,
        check=False,
    )


def test_examples_noskill_runs_outside_repo_with_empty_cross_session_state(
    proxy_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """Top-level examples/noskill.py interacts normally during learning and keeps cross-session state empty."""
    assert NOSKILL_SCRIPT.is_file(), f"missing {NOSKILL_SCRIPT}"
    out_dir = tmp_path / "out-noskill-590"
    agent_requests: list[dict[str, Any]] = []

    with LocalOpenAIServer(_make_590_boundary_handler(agent_requests)) as server:
        proc = _run_noskill_cli_590(
            out_dir=out_dir,
            base_url=server.base_url,
            api_key_env="NOSKILL_TEST_KEY",
            api_key_value="test-noskill-secret",
            cwd=tmp_path,
            extra_env=proxy_env,
        )

    assert proc.returncode == 0, f"examples/noskill.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_out = json.loads(proc.stdout)
    assert cli_out["run_status"] == "completed"
    assert cli_out["score_status"] == "completed"
    assert cli_out["user_ids"] == ["590"]
    assert cli_out["planned_learning_sessions"] == 1
    assert cli_out["completed_learning_sessions"] == 1
    assert cli_out["planned_terminal_sessions"] == 2
    assert cli_out["completed_terminal_sessions"] == 2
    assert "terminal" in cli_out and "learning" in cli_out and "overall" not in cli_out

    assert len(agent_requests) == 4
    s01_t1, s01_t2, t01_t1, t02_t1 = agent_requests
    assert len(s01_t1["messages"]) == 2
    assert len(s01_t2["messages"]) == 4
    assert "monitor lighting" in s01_t1["messages"][1]["content"]
    assert len(t01_t1["messages"]) == 2
    assert "monitor lighting" not in json.dumps(t01_t1["messages"])
    assert "dull, lingering pressure" not in json.dumps(t01_t1["messages"])
    assert len(t02_t1["messages"]) == 2
    assert "monitor lighting" not in json.dumps(t02_t1["messages"])
    assert "computer" not in json.dumps(t02_t1["messages"])

    report_path = Path(cli_out["report_path"])
    assert report_path.is_file()
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data["system_name"] == "noskill"
    assert report_data["user_ids"] == ["590"]
    assert report_data["usage"]["system_respond_total"]["status"] == "complete"
    assert report_data["usage"]["system_respond_total"]["calls"] == 4
    assert "test-noskill-secret" not in report_path.read_text(encoding="utf-8")


def _load_noskill_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("examples_noskill_under_test", NOSKILL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_isolated_out_of_repo_standalone_score_run_zero_agent_and_simulator_calls(
    tmp_path: Path,
) -> None:
    """Outside the repo under `python -I`, `from eval import score_run` re-scores a sealed run with 0 agent/simulator calls without loading dreamskill."""
    run_dir = tmp_path / "out-run-for-rescore"
    rescore_dir = tmp_path / "out-standalone-rescore"
    agent_requests: list[dict[str, Any]] = []

    with LocalOpenAIServer(_make_590_boundary_handler(agent_requests)) as server:
        run_proc = _run_noskill_cli_590(
            out_dir=run_dir,
            base_url=server.base_url,
            api_key_env="RESCORE_VENV_KEY",
            api_key_value="test-rescore-venv-secret",
            cwd=tmp_path,
        )
        assert run_proc.returncode == 0, f"noskill run failed:\n{run_proc.stdout}\n{run_proc.stderr}"

    orig_report_path = run_dir / "report" / "report.json"
    orig_report_bytes = orig_report_path.read_text(encoding="utf-8")

    rescore_script = tmp_path / "standalone_rescore.py"
    rescore_script.write_text(
        """\
import asyncio
import json
import sys
from pathlib import Path

from eval import ModelConfig, score_run

async def main() -> None:
    report = await score_run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        ModelConfig(
            model="offline-judge",
            base_url=sys.argv[3],
            api_key_env="RESCORE_VENV_KEY",
            max_retries=0,
            concurrency=1,
        ),
    )
    assert "dreamskill" not in sys.modules
    print(json.dumps({
        "run_status": report.run_status,
        "score_status": report.score_status,
        "judge_calls": report.judge_calls,
        "judge_model": report.judge_config.model,
        "turn1_macro_rate": report.terminal.turn1_macro_rate,
        "avg_turns": report.terminal.avg_turns,
        "report_path": report.report_path,
    }))

asyncio.run(main())
""",
        encoding="utf-8",
    )

    non_judge_requests: list[dict[str, Any]] = []
    judge_requests: list[dict[str, Any]] = []

    def judge_only_handler(body: dict[str, Any]) -> dict[str, Any]:
        rf = body.get("response_format")
        if rf is None or rf["json_schema"]["name"] != "SessionJudgeOutput":
            non_judge_requests.append(body)
            raise AssertionError(f"unexpected non-judge request during offline rescore: {rf}")
        judge_requests.append(body)
        payload = json.loads(body["messages"][1]["content"])
        cids = [c["item_id"] for c in payload["rubric"]]
        grades = [{"item_id": cid, "reason": "offline check", "status": "pass"} for cid in cids]
        return chat_completion(json.dumps({"grades": grades}), prompt_tokens=20, completion_tokens=8)

    with LocalOpenAIServer(judge_only_handler) as judge_server:
        rescore_proc = subprocess.run(
            [sys.executable, "-I", str(rescore_script), str(run_dir), str(rescore_dir), judge_server.base_url],
            cwd=str(tmp_path),
            env=clean_subprocess_env({"RESCORE_VENV_KEY": "test-rescore-venv-secret"}),
            capture_output=True,
            text=True,
            check=False,
        )

    assert rescore_proc.returncode == 0, f"standalone rescore failed:\n{rescore_proc.stdout}\n{rescore_proc.stderr}"
    out = json.loads(rescore_proc.stdout)
    assert non_judge_requests == []
    assert len(judge_requests) == 4
    assert out["run_status"] == "completed"
    assert out["score_status"] == "completed"
    assert out["judge_calls"] == 4
    assert out["judge_model"] == "offline-judge"
    assert out["turn1_macro_rate"] == pytest.approx(1.0)
    assert out["avg_turns"] == pytest.approx(1.0)
    assert Path(out["report_path"]).is_file()
    assert orig_report_path.read_text(encoding="utf-8") == orig_report_bytes


def test_noskill_preserves_usage_and_attempts_across_retries_truncation_and_missing_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #5a: NoSkill keeps known tokens and actual attempt counts across retries, truncation, and missing usage."""
    import asyncio

    from eval import Message, ModelConfig, RunConfig, TurnInput

    noskill = _load_noskill_module()
    secret = "noskill-retry-secret"
    monkeypatch.setenv("NOSKILL_RETRY_KEY", secret)

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(noskill.asyncio, "sleep", fast_sleep)

    agent_call_num = 0

    def handler(body: dict[str, Any]):
        nonlocal agent_call_num
        rf = body.get("response_format")
        if rf is None and not wire.is_user_request(body):
            agent_call_num += 1
            if agent_call_num == 1:
                return 500, {"error": {"message": f"transient 500 using {secret}", "type": "server_error"}}
            if agent_call_num == 2:
                return chat_completion("Learning reply ok.", prompt_tokens=25, completion_tokens=15)
            if agent_call_num == 3:
                return chat_completion("Truncated t01...", prompt_tokens=40, completion_tokens=20, finish_reason="length")
            if agent_call_num == 4:
                return chat_completion("Complete t01 reply.", prompt_tokens=40, completion_tokens=10)
            if agent_call_num == 5:
                return chat_completion("Truncated t02 a1...", prompt_tokens=30, completion_tokens=10, finish_reason="length")
            return chat_completion("Truncated t02 a2...", prompt_tokens=None, completion_tokens=None, finish_reason="length")

        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            cids = wire.rubric_ids(payload)
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                )
            )
        if schema_name is None:
            return chat_completion("Thanks.")
        cids = [c["item_id"] for c in payload["rubric"]]
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]})
        )

    out_dir = tmp_path / "noskill-retry-run"
    with LocalOpenAIServer(handler) as server:
        agent_cfg = ModelConfig(
            model="noskill-model",
            base_url=server.base_url,
            api_key_env="NOSKILL_RETRY_KEY",
            max_retries=1,
        )
        env_model = ModelConfig(
            model="sim-judge-model",
            base_url=server.base_url,
            api_key_env="NOSKILL_RETRY_KEY",
            max_retries=0,
        )
        run_cfg = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            user_ids=["590"],
            max_turns=2,
            simulator=env_model,
            judge=env_model,
            output_dir=out_dir,
            system_name="noskill",
        )
        report = asyncio.run(noskill.run_noskill(run_cfg, agent_cfg))

    assert agent_call_num == 6
    assert report.run_status == "completed_with_errors"
    assert report.terminal.passed == 1
    assert report.terminal.system_error == 1
    assert report.terminal.avg_turns == pytest.approx(2.0)

    u_learn = report.usage.system_learning_respond
    assert (u_learn.status, u_learn.calls, u_learn.missing_usage_calls) == ("partial", 2, 1)
    assert (u_learn.input_tokens, u_learn.output_tokens, u_learn.total_tokens) == (25, 15, 40)

    u_term = report.usage.system_terminal_respond
    assert (u_term.status, u_term.calls, u_term.missing_usage_calls) == ("partial", 4, 1)
    assert (u_term.input_tokens, u_term.output_tokens, u_term.total_tokens) == (110, 40, 150)

    u_tot = report.usage.system_respond_total
    assert (u_tot.status, u_tot.calls, u_tot.missing_usage_calls) == ("partial", 6, 2)
    assert (u_tot.input_tokens, u_tot.output_tokens, u_tot.total_tokens) == (135, 55, 190)

    stream_calls = 0

    def stream_handler(body: dict[str, Any]):
        nonlocal stream_calls
        stream_calls += 1
        if stream_calls == 1:
            return sse_chat_completion("partial stream...", prompt_tokens=22, completion_tokens=11, finish_reason="length")
        if stream_calls == 2:
            return sse_chat_completion("no usage stream...", prompt_tokens=None, completion_tokens=None, finish_reason="length")
        return 400, {"error": {"message": f"invalid request {secret}", "type": "invalid_request_error"}}

    dummy_turn = TurnInput(
        user_id="590",
        session_id="pm2:590:t01",
        phase="terminal",
        turn=1,
        max_turns=2,
        messages=(Message(message_id="pm2:590:t01:u0", role="user", content="Hello"),),
    )

    async def check_stream_and_400(base_url: str):
        cfg_stream = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_RETRY_KEY", max_retries=0, stream=True)
        async with noskill.NoSkillAgent(cfg_stream) as agent:
            r_trunc_known = await agent.respond(dummy_turn)
            r_trunc_missing = await agent.respond(dummy_turn)

        cfg_400 = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_RETRY_KEY", max_retries=2, stream=False)
        async with noskill.NoSkillAgent(cfg_400) as agent:
            r_400 = await agent.respond(dummy_turn)
        return r_trunc_known, r_trunc_missing, r_400

    with LocalOpenAIServer(stream_handler) as s_server:
        r_trunc_known, r_trunc_missing, r_400 = asyncio.run(check_stream_and_400(s_server.base_url))

    assert r_trunc_known.status == "failed" and r_trunc_known.usage is not None
    assert (r_trunc_known.usage.status, r_trunc_known.usage.calls, r_trunc_known.usage.total_tokens) == ("complete", 1, 33)
    assert r_trunc_missing.status == "failed" and r_trunc_missing.usage is not None
    assert (r_trunc_missing.usage.status, r_trunc_missing.usage.calls, r_trunc_missing.usage.to_summary().total_tokens) == ("unknown", 1, None)
    assert r_400.status == "failed" and r_400.usage is not None
    assert (r_400.usage.status, r_400.usage.calls) == ("unknown", 1)
    assert stream_calls == 3
    assert secret not in (r_400.error or "") and "[REDACTED]" in (r_400.error or "")


def test_noskill_abnormal_exit_cleans_up_env_and_preserves_failure_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #5b: external exception in run_noskill closes all HTTP clients, seals run with redacted reason, and re-raises."""
    import asyncio

    import httpx

    from eval import ModelConfig, RunConfig, score_run

    noskill = _load_noskill_module()
    secret = "noskill-crash-secret"
    monkeypatch.setenv("NOSKILL_CRASH_KEY", secret)

    created_clients: list[httpx.AsyncClient] = []
    orig_init = httpx.AsyncClient.__init__

    def _track_init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        created_clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _track_init)

    def crashing_freeze(self: Any) -> None:
        raise RuntimeError(f"freeze failed while handling {secret}")

    monkeypatch.setattr(noskill.NoSkillAgent, "freeze", crashing_freeze)

    out_dir = tmp_path / "noskill-crash-run"
    agent_requests: list[dict[str, Any]] = []

    with LocalOpenAIServer(_make_590_boundary_handler(agent_requests)) as server:
        model = ModelConfig(model="test-model", base_url=server.base_url, api_key_env="NOSKILL_CRASH_KEY", max_retries=0)
        run_cfg = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            user_ids=["590"],
            max_turns=3,
            simulator=model,
            judge=model,
            output_dir=out_dir,
            system_name="noskill",
        )
        with pytest.raises(RuntimeError, match="freeze failed"):
            asyncio.run(noskill.run_noskill(run_cfg, model))

        assert len(created_clients) >= 2
        assert all(client.is_closed for client in created_clients)

        manifest_text = (out_dir / "run.json").read_text(encoding="utf-8")
        assert secret not in manifest_text
        manifest = json.loads(manifest_text)
        assert manifest["run_status"] == "failed"
        assert manifest["closed_at"] is not None
        assert manifest["completed_learning_sessions"] == 1
        assert manifest["completed_terminal_sessions"] == 0
        assert "RuntimeError: freeze failed" in (manifest["error"] or "")
        assert "[REDACTED]" in (manifest["error"] or "")

        report_text = (out_dir / "report" / "report.json").read_text(encoding="utf-8")
        assert secret not in report_text
        report_data = json.loads(report_text)
        assert report_data["run_status"] == "failed"
        assert report_data["completed_learning_sessions"] == 1
        assert "RuntimeError: freeze failed" in (report_data["error"] or "")

        rescored = asyncio.run(score_run(out_dir, tmp_path / "rescore-crashed", model))
        assert rescored.run_status == "failed"
        assert rescored.completed_learning_sessions == 1
        assert "RuntimeError: freeze failed" in (rescored.error or "")


def test_noskill_non_string_content_and_streaming_mid_failure_usage_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NoSkill retries non-string content with usage preserved and retains latest streaming usage across [DONE] timeout or connection drop."""
    import asyncio

    from eval import Message, ModelConfig, TurnInput

    noskill = _load_noskill_module()
    monkeypatch.setenv("NOSKILL_EDGE_KEY", "noskill-edge-secret")

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(noskill.asyncio, "sleep", fast_sleep)

    dummy_turn = TurnInput(
        user_id="590",
        session_id="pm2:590:t01",
        phase="terminal",
        turn=1,
        max_turns=2,
        messages=(Message(message_id="pm2:590:t01:u0", role="user", content="Hello"),),
    )

    non_str_calls = 0

    def non_str_handler(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal non_str_calls
        del body
        non_str_calls += 1
        if non_str_calls == 1:
            resp = chat_completion("unused", prompt_tokens=19, completion_tokens=7)
            resp["choices"][0]["message"]["content"] = [{"type": "text", "text": "part"}]
            return resp
        if non_str_calls == 2:
            return chat_completion("Plain text reply.", prompt_tokens=19, completion_tokens=11)
        if non_str_calls == 3:
            resp = chat_completion("unused", prompt_tokens=15, completion_tokens=5)
            resp["choices"][0]["message"]["content"] = [{"type": "text", "text": "still-list-1"}]
            return resp
        resp = chat_completion("unused", prompt_tokens=15, completion_tokens=6)
        resp["choices"][0]["message"]["content"] = [{"type": "text", "text": "still-list-2"}]
        return resp

    async def run_non_str(base_url: str):
        cfg = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_EDGE_KEY", max_retries=1, stream=False)
        async with noskill.NoSkillAgent(cfg) as agent:
            r_recovered = await agent.respond(dummy_turn)
            r_exhausted = await agent.respond(dummy_turn)
        return r_recovered, r_exhausted

    with LocalOpenAIServer(non_str_handler) as ns_server:
        r_recovered, r_exhausted = asyncio.run(run_non_str(ns_server.base_url))

    assert non_str_calls == 4
    assert r_recovered.status == "completed"
    assert r_recovered.content == "Plain text reply."
    assert r_recovered.metadata == {"attempts": 2}
    assert r_recovered.usage is not None
    assert (r_recovered.usage.status, r_recovered.usage.calls, r_recovered.usage.input_tokens, r_recovered.usage.output_tokens, r_recovered.usage.total_tokens) == (
        "complete",
        2,
        38,
        18,
        56,
    )
    assert r_exhausted.status == "failed"
    assert "ValueError" in (r_exhausted.error or "")
    assert r_exhausted.metadata == {"attempts": 2}
    assert r_exhausted.usage is not None
    assert (r_exhausted.usage.status, r_exhausted.usage.calls, r_exhausted.usage.input_tokens, r_exhausted.usage.output_tokens, r_exhausted.usage.total_tokens) == (
        "complete",
        2,
        30,
        11,
        41,
    )

    base_chunk = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1700000000, "model": "m"}

    def _stream_with_usage(prompt_t: int, comp_t: int, *, stall: bool = False, drop: bool = False) -> SSEResponse:
        chunks = (
            {**base_chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}]},
            {**base_chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                **base_chunk,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": prompt_t + comp_t,
                },
            },
        )
        return SSEResponse(
            chunks=chunks,
            send_done=False,
            stall_after_chunk=len(chunks) - 1 if stall else None,
            drop_after_chunk=len(chunks) - 1 if drop else None,
        )

    stream_call_num = 0

    def stream_edge_handler(body: dict[str, Any]) -> SSEResponse:
        nonlocal stream_call_num
        del body
        stream_call_num += 1
        if stream_call_num == 1:
            return _stream_with_usage(22, 11, stall=True)
        if stream_call_num == 2:
            return _stream_with_usage(22, 11, stall=True)
        if stream_call_num == 3:
            return sse_chat_completion("Recovered after stall.", prompt_tokens=22, completion_tokens=9)
        if stream_call_num == 4:
            return _stream_with_usage(18, 8, drop=True)
        if stream_call_num == 5:
            return _stream_with_usage(18, 6, drop=True)
        if stream_call_num == 6:
            return _stream_with_usage(18, 8, drop=True)
        return sse_chat_completion("Recovered after drop.", prompt_tokens=18, completion_tokens=12)

    async def run_stream_edges(base_url: str):
        cfg0 = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_EDGE_KEY", max_retries=0, timeout_seconds=0.2, stream=True)
        async with noskill.NoSkillAgent(cfg0) as agent0:
            r_stall_fail = await agent0.respond(dummy_turn)

        cfg1 = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_EDGE_KEY", max_retries=1, timeout_seconds=0.2, stream=True)
        async with noskill.NoSkillAgent(cfg1) as agent1:
            r_stall_retry_ok = await agent1.respond(dummy_turn)
            r_drop_fail = await agent1.respond(dummy_turn)
            r_drop_retry_ok = await agent1.respond(dummy_turn)
        return r_stall_fail, r_stall_retry_ok, r_drop_fail, r_drop_retry_ok

    with LocalOpenAIServer(stream_edge_handler) as s_server:
        r_stall_fail, r_stall_retry_ok, r_drop_fail, r_drop_retry_ok = asyncio.run(run_stream_edges(s_server.base_url))

    assert stream_call_num == 7

    assert r_stall_fail.status == "failed"
    assert "TimeoutError" in (r_stall_fail.error or "")
    assert r_stall_fail.metadata == {"attempts": 1}
    assert r_stall_fail.usage is not None
    assert (r_stall_fail.usage.status, r_stall_fail.usage.calls, r_stall_fail.usage.input_tokens, r_stall_fail.usage.output_tokens, r_stall_fail.usage.total_tokens) == (
        "complete",
        1,
        22,
        11,
        33,
    )

    assert r_stall_retry_ok.status == "completed"
    assert r_stall_retry_ok.content == "Recovered after stall."
    assert r_stall_retry_ok.metadata == {"attempts": 2}
    assert r_stall_retry_ok.usage is not None
    assert (r_stall_retry_ok.usage.status, r_stall_retry_ok.usage.calls, r_stall_retry_ok.usage.input_tokens, r_stall_retry_ok.usage.output_tokens, r_stall_retry_ok.usage.total_tokens) == (
        "complete",
        2,
        44,
        20,
        64,
    )

    assert r_drop_fail.status == "failed"
    assert "RemoteProtocolError" in (r_drop_fail.error or "")
    assert r_drop_fail.metadata == {"attempts": 2}
    assert r_drop_fail.usage is not None
    assert (r_drop_fail.usage.status, r_drop_fail.usage.calls, r_drop_fail.usage.input_tokens, r_drop_fail.usage.output_tokens, r_drop_fail.usage.total_tokens) == (
        "complete",
        2,
        36,
        14,
        50,
    )

    assert r_drop_retry_ok.status == "completed"
    assert r_drop_retry_ok.content == "Recovered after drop."
    assert r_drop_retry_ok.metadata == {"attempts": 2}
    assert r_drop_retry_ok.usage is not None
    assert (r_drop_retry_ok.usage.status, r_drop_retry_ok.usage.calls, r_drop_retry_ok.usage.input_tokens, r_drop_retry_ok.usage.output_tokens, r_drop_retry_ok.usage.total_tokens) == (
        "complete",
        2,
        36,
        20,
        56,
    )


def test_run_noskill_cancel_during_retry_backoff_preserves_usage_error_and_prior_trajectories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling run_noskill during retry backoff after finish_reason=length propagates CancelledError without retrying and preserves exact 1-call/18-token usage, original error, and earlier trajectories."""
    import asyncio

    from eval import ModelConfig, RunConfig, score_run

    noskill = _load_noskill_module()
    monkeypatch.setenv("NOSKILL_CANCEL_KEY", "noskill-cancel-secret")
    monkeypatch.setenv("SIM_CANCEL_KEY", "fixture-simulator-value")
    monkeypatch.setenv("JUDGE_CANCEL_KEY", "fixture-judge-value")
    cancel_reason = "cancel during s01 retry backoff: noskill-cancel-secret fixture-simulator-value fixture-judge-value"
    saved_reason = "CancelledError: cancel during s01 retry backoff: [REDACTED] [REDACTED] [REDACTED]"

    out_s01 = tmp_path / "noskill-cancel-s01-backoff"
    agent_requests_1: list[dict[str, Any]] = []
    non_agent_requests_1: list[dict[str, Any]] = []

    def handler_s01_truncated(body: dict[str, Any]) -> dict[str, Any]:
        if body.get("response_format") is None:
            agent_requests_1.append(body)
            return chat_completion(
                "Truncated partial answer...",
                model=body["model"],
                prompt_tokens=12,
                completion_tokens=6,
                finish_reason="length",
            )
        non_agent_requests_1.append(body)
        raise AssertionError(f"unexpected simulator/judge call: {body.get('response_format')}")

    real_sleep = asyncio.sleep

    async def cancel_in_backoff(base_url: str, output_dir: Path, reason: str) -> asyncio.CancelledError:
        entered_backoff = asyncio.Event()

        async def blocking_sleep(delay: float) -> None:
            if delay == 0:
                await real_sleep(0)
                return
            entered_backoff.set()
            await asyncio.Future()

        agent_cfg = ModelConfig(
            model="noskill-model",
            base_url=base_url,
            api_key_env="NOSKILL_CANCEL_KEY",
            max_retries=2,
        )
        env_model = ModelConfig(
            model="sim-judge-model",
            base_url=base_url,
            api_key_env="SIM_CANCEL_KEY",
            max_retries=0,
        )
        run_cfg = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            user_ids=["590"],
            max_turns=3,
            simulator=env_model,
            judge=env_model.model_copy(update={"api_key_env": "JUDGE_CANCEL_KEY"}),
            output_dir=output_dir,
            system_name="noskill",
        )
        with monkeypatch.context() as patch:
            patch.setattr(noskill.asyncio, "sleep", blocking_sleep)
            task = asyncio.create_task(noskill.run_noskill(run_cfg, agent_cfg))
            await asyncio.wait_for(entered_backoff.wait(), timeout=5.0)
            task.cancel(reason)
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await task
        return exc_info.value

    with LocalOpenAIServer(handler_s01_truncated) as server:
        caught_exc = asyncio.run(cancel_in_backoff(server.base_url, out_s01, cancel_reason))

    assert caught_exc.args == (cancel_reason,)
    assert len(agent_requests_1) == 1
    assert non_agent_requests_1 == []

    manifest_1 = json.loads((out_s01 / "run.json").read_text(encoding="utf-8"))
    assert manifest_1["run_status"] == "failed"
    assert manifest_1["closed_at"] is not None
    assert manifest_1["error"] == saved_reason
    assert manifest_1["completed_learning_sessions"] == 1
    assert manifest_1["completed_terminal_sessions"] == 0
    assert manifest_1["incomplete_sessions"] == []

    session_files_1 = sorted((out_s01 / "trajectories" / "590" / "sessions").glob("*.json"))
    assert len(session_files_1) == 1
    s01_rec = json.loads(session_files_1[0].read_text(encoding="utf-8"))
    assert s01_rec["session_id"] == "pm2:590:s01"
    assert s01_rec["turns"] == 0
    assert s01_rec["stop_reason"] == "system_error"
    assert len(s01_rec["assistant_replies"]) == 1
    assert s01_rec["assistant_replies"][0]["status"] == "failed"
    assert s01_rec["assistant_replies"][0]["metadata"] == {"attempts": 1}
    reply_error = s01_rec["assistant_replies"][0]["error"]
    assert reply_error.startswith(saved_reason)
    assert "finish_reason='length'" in reply_error
    assert (
        s01_rec["system_usage"]["calls"],
        s01_rec["system_usage"]["missing_usage_calls"],
        s01_rec["system_usage"]["input_tokens"],
        s01_rec["system_usage"]["output_tokens"],
        s01_rec["system_usage"]["total_tokens"],
    ) == (1, 0, 12, 6, 18)

    report_1 = json.loads((out_s01 / "report" / "report.json").read_text(encoding="utf-8"))
    assert report_1["run_status"] == "failed"
    assert report_1["error"] == saved_reason
    assert report_1["judge_calls"] == 0
    sys_tot_1 = report_1["usage"]["system_respond_total"]
    assert (
        sys_tot_1["status"],
        sys_tot_1["calls"],
        sys_tot_1["missing_usage_calls"],
        sys_tot_1["input_tokens"],
        sys_tot_1["output_tokens"],
        sys_tot_1["total_tokens"],
    ) == ("complete", 1, 0, 12, 6, 18)

    rescored_1 = asyncio.run(score_run(out_s01, tmp_path / "rescore-cancel-s01-backoff"))
    assert rescored_1.run_status == "failed"
    assert rescored_1.judge_calls == 0
    assert (
        rescored_1.usage.system_respond_total.status,
        rescored_1.usage.system_respond_total.calls,
        rescored_1.usage.system_respond_total.input_tokens,
        rescored_1.usage.system_respond_total.output_tokens,
        rescored_1.usage.system_respond_total.total_tokens,
    ) == ("complete", 1, 12, 6, 18)

    out_t01 = tmp_path / "noskill-cancel-t01-backoff"
    agent_requests_2: list[dict[str, Any]] = []

    def handler_after_s01(body: dict[str, Any]) -> dict[str, Any]:
        rf = body.get("response_format")
        if rf is None and not wire.is_user_request(body):
            agent_requests_2.append(body)
            if len(agent_requests_2) == 1:
                return chat_completion("Learning complete answer.", model=body["model"], prompt_tokens=25, completion_tokens=15)
            return chat_completion("Truncated terminal...", model=body["model"], prompt_tokens=12, completion_tokens=6, finish_reason="length")
        return ok_sim_and_judge_handler(body)

    with LocalOpenAIServer(handler_after_s01) as server:
        caught_exc_2 = asyncio.run(cancel_in_backoff(server.base_url, out_t01, "cancel during t01 retry backoff"))

    assert caught_exc_2.args == ("cancel during t01 retry backoff",)
    assert len(agent_requests_2) == 2

    session_files_2 = sorted((out_t01 / "trajectories" / "590" / "sessions").glob("*.json"))
    assert len(session_files_2) == 2
    saved_s01 = json.loads(session_files_2[0].read_text(encoding="utf-8"))
    saved_t01 = json.loads(session_files_2[1].read_text(encoding="utf-8"))
    assert (saved_s01["session_id"], saved_s01["turns"], saved_s01["stop_reason"]) == ("pm2:590:s01", 1, "user_stopped")
    assert (saved_t01["session_id"], saved_t01["turns"], saved_t01["stop_reason"]) == ("pm2:590:t01", 0, "system_error")
    assert (saved_t01["system_usage"]["calls"], saved_t01["system_usage"]["total_tokens"]) == (1, 18)

    report_2 = json.loads((out_t01 / "report" / "report.json").read_text(encoding="utf-8"))
    assert report_2["run_status"] == "failed"
    assert report_2["completed_learning_sessions"] == 1
    assert report_2["completed_terminal_sessions"] == 1
    assert report_2["terminal"]["planned"] == 2
    assert report_2["terminal"]["completed"] == 1
    assert report_2["terminal"]["unexecuted"] == 1
    assert report_2["terminal"]["system_error"] == 1
    assert (
        report_2["usage"]["system_learning_respond"]["calls"],
        report_2["usage"]["system_learning_respond"]["total_tokens"],
    ) == (1, 40)
    assert (
        report_2["usage"]["system_terminal_respond"]["calls"],
        report_2["usage"]["system_terminal_respond"]["input_tokens"],
        report_2["usage"]["system_terminal_respond"]["output_tokens"],
        report_2["usage"]["system_terminal_respond"]["total_tokens"],
    ) == (1, 12, 6, 18)
    assert (
        report_2["usage"]["system_respond_total"]["status"],
        report_2["usage"]["system_respond_total"]["calls"],
        report_2["usage"]["system_respond_total"]["input_tokens"],
        report_2["usage"]["system_respond_total"]["output_tokens"],
        report_2["usage"]["system_respond_total"]["total_tokens"],
    ) == ("complete", 2, 37, 21, 58)


def test_run_noskill_cancel_before_attempt_inflight_unknown_and_after_stream_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NoSkill cancellation records zero attempts before dispatch, unknown usage (not zero) when interrupted in-flight, and exact streamed usage when cancelled after a usage chunk."""
    import asyncio
    import threading

    import openai

    from eval import ModelConfig, RunConfig

    noskill = _load_noskill_module()
    monkeypatch.setenv("NOSKILL_CANCEL_MODES_KEY", "noskill-cancel-modes-secret")

    out_before = tmp_path / "noskill-cancel-before-attempt"
    agent_calls_before: list[dict[str, Any]] = []

    def ok_handler(body: dict[str, Any]) -> dict[str, Any]:
        rf = body.get("response_format")
        if rf is None and not wire.is_user_request(body):
            agent_calls_before.append(body)
            return chat_completion("Learning reply.", model=body["model"], prompt_tokens=20, completion_tokens=10)
        return ok_sim_and_judge_handler(body)

    orig_freeze = noskill.NoSkillAgent.freeze

    def cancel_in_freeze(self: Any) -> None:
        orig_freeze(self)
        task = asyncio.current_task()
        assert task is not None
        task.cancel("cancel before terminal attempt")

    monkeypatch.setattr(noskill.NoSkillAgent, "freeze", cancel_in_freeze)
    try:
        with LocalOpenAIServer(ok_handler) as server:
            model = ModelConfig(model="m", base_url=server.base_url, api_key_env="NOSKILL_CANCEL_MODES_KEY", max_retries=1)
            run_cfg = RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=2,
                simulator=model,
                judge=model,
                output_dir=out_before,
                system_name="noskill",
            )
            with pytest.raises(asyncio.CancelledError) as exc_before:
                asyncio.run(noskill.run_noskill(run_cfg, model))
    finally:
        monkeypatch.setattr(noskill.NoSkillAgent, "freeze", orig_freeze)

    assert exc_before.value.args == ("cancel before terminal attempt",)
    assert len(agent_calls_before) == 1
    manifest_before = json.loads((out_before / "run.json").read_text(encoding="utf-8"))
    assert manifest_before["run_status"] == "failed"
    assert manifest_before["completed_learning_sessions"] == 1
    assert manifest_before["completed_terminal_sessions"] == 0
    assert len(manifest_before["incomplete_sessions"]) == 1
    assert manifest_before["incomplete_sessions"][0]["session_id"] == "pm2:590:t01"
    assert manifest_before["incomplete_sessions"][0]["completed_turns"] == 0
    assert manifest_before["incomplete_sessions"][0]["system_usage"]["calls"] == 0
    report_before = json.loads((out_before / "report" / "report.json").read_text(encoding="utf-8"))
    assert report_before["usage"]["system_terminal_respond"]["status"] == "none"
    assert report_before["usage"]["system_terminal_respond"]["calls"] == 0

    out_inflight = tmp_path / "noskill-cancel-inflight-unknown"
    req_entered = threading.Event()
    req_release = threading.Event()
    inflight_agent_calls: list[dict[str, Any]] = []

    def blocking_agent_handler(body: dict[str, Any]) -> dict[str, Any]:
        assert body.get("response_format") is None
        inflight_agent_calls.append(body)
        req_entered.set()
        req_release.wait(timeout=5.0)
        return chat_completion("Too late.", prompt_tokens=50, completion_tokens=20)

    async def execute_inflight_cancel(base_url: str) -> asyncio.CancelledError:
        agent_cfg = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_CANCEL_MODES_KEY", max_retries=1)
        env_model = ModelConfig(model="m", base_url=base_url, api_key_env="NOSKILL_CANCEL_MODES_KEY", max_retries=0)
        run_cfg = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            user_ids=["590"],
            max_turns=2,
            simulator=env_model,
            judge=env_model,
            output_dir=out_inflight,
            system_name="noskill",
        )
        task = asyncio.create_task(noskill.run_noskill(run_cfg, agent_cfg))
        try:
            assert await asyncio.to_thread(req_entered.wait, 5.0), "timed out waiting for agent HTTP request"
            task.cancel("cancel inflight before response")
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await task
            return exc_info.value
        finally:
            req_release.set()

    with LocalOpenAIServer(blocking_agent_handler) as server:
        caught_inflight = asyncio.run(execute_inflight_cancel(server.base_url))

    assert caught_inflight.args == ("cancel inflight before response",)
    assert len(inflight_agent_calls) == 1
    report_inflight = json.loads((out_inflight / "report" / "report.json").read_text(encoding="utf-8"))
    assert report_inflight["run_status"] == "failed"
    assert report_inflight["error"] == "CancelledError: cancel inflight before response"
    u_inf = report_inflight["usage"]["system_respond_total"]
    assert (
        u_inf["status"],
        u_inf["calls"],
        u_inf["missing_usage_calls"],
        u_inf["input_tokens"],
        u_inf["output_tokens"],
        u_inf["total_tokens"],
    ) == ("unknown", 1, 1, None, None, None)

    out_stream = tmp_path / "noskill-cancel-stream-after-usage"
    stream_agent_calls: list[dict[str, Any]] = []
    base_chunk = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1700000000, "model": "m"}

    def stalled_stream_handler(body: dict[str, Any]) -> SSEResponse:
        assert body.get("response_format") is None
        stream_agent_calls.append(body)
        chunks = (
            {**base_chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Partial"}, "finish_reason": None}]},
            {**base_chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                **base_chunk,
                "choices": [],
                "usage": {"prompt_tokens": 22, "completion_tokens": 11, "total_tokens": 33},
            },
        )
        return SSEResponse(chunks=chunks, send_done=False, stall_after_chunk=len(chunks) - 1)

    async def execute_stream_cancel(base_url: str) -> asyncio.CancelledError:
        orig_aiter = openai.AsyncStream.__aiter__
        usage_consumed = asyncio.Event()

        async def observe_aiter(self: Any):
            async for chunk in orig_aiter(self):
                yield chunk
                if getattr(chunk, "usage", None) is not None:
                    usage_consumed.set()

        monkeypatch.setattr(openai.AsyncStream, "__aiter__", observe_aiter)
        try:
            agent_cfg = ModelConfig(
                model="m",
                base_url=base_url,
                api_key_env="NOSKILL_CANCEL_MODES_KEY",
                max_retries=1,
                timeout_seconds=10.0,
                stream=True,
            )
            env_model = ModelConfig(
                model="m",
                base_url=base_url,
                api_key_env="NOSKILL_CANCEL_MODES_KEY",
                max_retries=0,
            )
            run_cfg = RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=2,
                simulator=env_model,
                judge=env_model,
                output_dir=out_stream,
                system_name="noskill",
            )
            task = asyncio.create_task(noskill.run_noskill(run_cfg, agent_cfg))
            await asyncio.wait_for(usage_consumed.wait(), timeout=5.0)
            task.cancel("cancel after stream usage chunk")
            with pytest.raises(asyncio.CancelledError) as exc_info:
                await task
            return exc_info.value
        finally:
            monkeypatch.setattr(openai.AsyncStream, "__aiter__", orig_aiter)

    with LocalOpenAIServer(stalled_stream_handler) as server:
        caught_stream = asyncio.run(execute_stream_cancel(server.base_url))

    assert caught_stream.args == ("cancel after stream usage chunk",)
    assert len(stream_agent_calls) == 1
    report_stream = json.loads((out_stream / "report" / "report.json").read_text(encoding="utf-8"))
    assert report_stream["run_status"] == "failed"
    assert report_stream["error"] == "CancelledError: cancel after stream usage chunk"
    u_stream = report_stream["usage"]["system_respond_total"]
    assert (
        u_stream["status"],
        u_stream["calls"],
        u_stream["missing_usage_calls"],
        u_stream["input_tokens"],
        u_stream["output_tokens"],
        u_stream["total_tokens"],
    ) == ("complete", 1, 0, 22, 11, 33)


def test_model_config_routes_token_limit_param_for_openai_vs_compatible_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAI models send `max_completion_tokens` while compatible models (e.g. DeepSeek) send `max_tokens`."""
    import asyncio
    from eval import ModelConfig, RunConfig
    from examples import noskill

    monkeypatch.setenv("TOKEN_PARAM_TEST_KEY", "sk-token-param-test")
    assert ModelConfig(model="gpt-5-mini").token_limit_param() == "max_completion_tokens"
    assert ModelConfig(model="openai/o3-mini").token_limit_param() == "max_completion_tokens"
    assert ModelConfig(model="deepseek-v4.1-flash-tencent").token_limit_param() == "max_tokens"

    seen_bodies: list[dict[str, Any]] = []
    base_handler = _make_590_boundary_handler([])

    def capture_handler(body: dict[str, Any]) -> dict[str, Any]:
        seen_bodies.append(body)
        return base_handler(body)

    with LocalOpenAIServer(capture_handler) as server:
        ds_cfg = ModelConfig(
            model="deepseek-v4.1-flash-tencent",
            base_url=server.base_url,
            api_key_env="TOKEN_PARAM_TEST_KEY",
            max_completion_tokens=8192,
        )
        run_cfg = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            user_ids=["590"],
            max_turns=2,
            simulator=ds_cfg,
            output_dir=tmp_path / "ds-out",
            system_name="noskill",
        )
        report = asyncio.run(noskill.run_noskill(run_cfg, ds_cfg))

    assert report.run_status == "completed"
    assert seen_bodies
    for body in seen_bodies:
        assert body.get("max_tokens") == 8192
        assert "max_completion_tokens" not in body
