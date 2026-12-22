"""Seam tests for noskill_full_history, MemoryRAGSystem (BM25), run_memory_rag CLI, and unified base responder prompt."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

from tests.eval import helpers as wire
from benchmark.client import TokenUsage
from benchmark.data import Message
from benchmark.interactive_external import AutoSkillSystem, DEFAULT_SKILLOPT_REPO, SkillOptSystem, _resolve_repo_path
from benchmark.interactive_systems import create_system, list_systems
from benchmark.memory_rag import FullHistoryNoSkillSystem, MemoryRAGSystem, UNIFIED_RESPONDER_BASE_PROMPT
from dreamskill import AppConfig, DataError
from eval import Message as EvalMessage, ModelConfig, SessionEnd, TurnInput
from examples.run_memory_rag import main as run_memory_rag_main
from external_repos import autoskill_repo  # noqa: F401
from tests.eval.helpers import REAL_DATASET_DIR, REPO_ROOT, LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler

NOSKILL_SCRIPT = REPO_ROOT / "examples" / "noskill.py"
ALLOWED_NOSKILL_IMPORT_ROOTS = frozenset(set(sys.stdlib_module_names) | {"httpx", "json_repair", "openai", "eval"})


@pytest.fixture
def skillopt_repo() -> Path:
    try:
        return _resolve_repo_path(
            None, env_var="SKILLOPT_REPO", sibling_dirname="SkillOpt", fallback=DEFAULT_SKILLOPT_REPO, package_name="skillopt_sleep"
        )
    except DataError as exc:
        pytest.skip(f"SkillOpt repository not available: {exc}")


def _load_noskill_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("examples_noskill_t1_test", NOSKILL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_noskill_full_history_accumulates_freezes_and_stays_standalone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NoSkill --include-prior-sessions stays standalone, accumulates learning sessions chronologically, and freezes before terminals."""
    tree = ast.parse(NOSKILL_SCRIPT.read_text(encoding="utf-8"), filename="examples/noskill.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in ALLOWED_NOSKILL_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            assert node.module.split(".", 1)[0] in ALLOWED_NOSKILL_IMPORT_ROOTS

    noskill = _load_noskill_module()
    monkeypatch.setenv("T1_NOSKILL_FH_KEY", "t1-fh-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    agent_requests: list[dict[str, Any]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        if body.get("response_format") is None and not wire.is_user_request(body):
            agent_requests.append(body)
            return chat_completion(
                f"Reply: {body['messages'][-1]['content'][:50]}",
                model=body["model"],
                prompt_tokens=30 + len(body["messages"][0]["content"]) // 20,
                completion_tokens=10,
            )
        return ok_sim_and_judge_handler(body)

    with LocalOpenAIServer(handler) as server:
        cfg = ModelConfig(model="fh-model", base_url=server.base_url, api_key_env="T1_NOSKILL_FH_KEY", max_retries=0)

        async def exercise_agent() -> None:
            async with noskill.NoSkillAgent(cfg, include_prior_sessions=True) as agent:
                agent.reset_user("u1")
                r1 = await agent.respond(
                    TurnInput(user_id="u1", session_id="s01", phase="learning", turn=1, max_turns=2, messages=(EvalMessage(message_id="s01:u0", role="user", content="First ask"),))
                )
                assert r1.metadata == {"attempts": 1, "prior_session_count": 0}
                assert agent_requests[-1]["messages"][0]["content"] == noskill.NOSKILL_SYSTEM_PROMPT

                for sid, u_txt, a_txt in (("s01", "I prefer oolong tea.", "Noted oolong."), ("s02", "Skip tea after 6pm.", "Will avoid tea after 6pm.")):
                    agent.learn(
                        SessionEnd(
                            user_id="u1", session_id=sid, phase="learning", turns=1, max_turns=2, stop_reason="user_stopped",
                            public_transcript=(EvalMessage(message_id=f"{sid}:u0", role="user", content=u_txt), EvalMessage(message_id=f"{sid}:a0", role="assistant", content=a_txt)),
                        )
                    )
                agent.freeze()
                with pytest.raises(RuntimeError, match="freeze"):
                    agent.learn(
                        SessionEnd(user_id="u1", session_id="s03", phase="learning", turns=1, max_turns=2, stop_reason="user_stopped", public_transcript=(EvalMessage(message_id="s03:u0", role="user", content="Late"),))
                    )

                rt = await agent.respond(
                    TurnInput(user_id="u1", session_id="t01", phase="terminal", turn=1, max_turns=2, messages=(EvalMessage(message_id="t01:u0", role="user", content="Evening drink?"),))
                )
                assert rt.metadata == {"attempts": 1, "prior_session_count": 2}
                sys_prompt = agent_requests[-1]["messages"][0]["content"]
                assert sys_prompt.startswith(noskill.NOSKILL_SYSTEM_PROMPT)
                assert "## Completed Prior Sessions (Read-Only Context)" in sys_prompt
                assert sys_prompt.index("[Prior Session s01]") < sys_prompt.index("[Prior Session s02]")
                assert "user: I prefer oolong tea.\nassistant: Noted oolong." in sys_prompt

                agent.reset_user("u2")
                r_u2 = await agent.respond(
                    TurnInput(user_id="u2", session_id="u2_s01", phase="learning", turn=1, max_turns=2, messages=(EvalMessage(message_id="u2:u0", role="user", content="Fresh user"),))
                )
                assert r_u2.metadata == {"attempts": 1, "prior_session_count": 0}

        asyncio.run(exercise_agent())

        agent_requests.clear()
        out_dir = tmp_path / "noskill-fh-590"
        rc = noskill.main([
            "--include-prior-sessions", "--dataset", str(REAL_DATASET_DIR), "--output", str(out_dir),
            "--user", "590", "--max-turns", "2", "--model", "fh-model",
            "--base-url", server.base_url, "--api-key-env", "T1_NOSKILL_FH_KEY", "--max-retries", "0",
        ])
        assert rc == 0

    report_data = json.loads((out_dir / "report" / "report.json").read_text(encoding="utf-8"))
    assert (report_data["system_name"], report_data["run_status"]) == ("noskill_full_history", "completed")
    s01_req, t01_req, t02_req = agent_requests
    assert "[Prior Session" not in s01_req["messages"][0]["content"]
    assert "[Prior Session pm2:590:s01]" in t01_req["messages"][0]["content"]
    assert t01_req["messages"][0]["content"] == t02_req["messages"][0]["content"]
    assert "pm2:590:t01" not in t02_req["messages"][0]["content"]
    session_files = sorted((out_dir / "trajectories" / "590" / "sessions").glob("*.json"))
    assert json.loads(session_files[1].read_text(encoding="utf-8"))["assistant_replies"][0]["metadata"]["prior_session_count"] == 1
    assert json.loads(session_files[2].read_text(encoding="utf-8"))["assistant_replies"][0]["metadata"]["prior_session_count"] == 1


def test_memory_rag_multilingual_bm25_freeze_and_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MemoryRAGSystem retrieves English, Chinese, and Thai sessions via BM25, orders hits chronologically, enforces freeze, and registers cleanly."""
    assert UNIFIED_RESPONDER_BASE_PROMPT == _load_noskill_module().NOSKILL_SYSTEM_PROMPT
    assert {"memory_rag", "noskill_full_history"} <= set(list_systems())

    monkeypatch.setenv("T1_MEMRAG_KEY", "memrag-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    seen_requests: list[dict[str, Any]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        seen_requests.append(body)
        return chat_completion("RAG reply ok.", model=body["model"], prompt_tokens=40, completion_tokens=12)

    with LocalOpenAIServer(handler) as server:
        app_cfg = AppConfig.model_validate({
            "defaults": {"model": "default-model", "base_url": "http://127.0.0.1:1/v1", "max_retries": 0},
            "roles": {"responder": {
                "model": "rag-model", "base_url": server.base_url, "api_key_env": "T1_MEMRAG_KEY",
                "timeout_seconds": 30.0, "reasoning_effort": "low", "temperature": 0.0,
            }},
        })
        for bad_k in (0, -1, True, False):
            with pytest.raises(ValueError, match="top_k"):
                MemoryRAGSystem(app_cfg, top_k=bad_k)  # type: ignore[arg-type]
        with monkeypatch.context() as mp:
            mp.delenv("T1_MEMRAG_KEY", raising=False)
            with pytest.raises(DataError, match="T1_MEMRAG_KEY"):
                MemoryRAGSystem(app_cfg)

        assert isinstance(create_system("memory_rag", app_cfg, top_k=2), MemoryRAGSystem)
        assert isinstance(create_system("noskill_full_history", app_cfg), FullHistoryNoSkillSystem)

        async def exercise_rag() -> None:
            rag = MemoryRAGSystem(app_cfg, top_k=2)
            state_dir = tmp_path / "rag_state"
            snap0 = await rag.start_trajectory("u_multi", state_dir)
            assert (snap0.version, snap0.format) == ("memory-rag-empty", "memory_rag.bm25.v1")

            prev = snap0
            for sid, u_txt, a_txt in (
                ("s01", "I enjoy loose-leaf oolong tea in the morning.", "Noted morning oolong."),
                ("s02", "周末晚餐我喜欢清蒸鲈鱼配姜丝，少油少盐。", "记下清蒸鲈鱼少油少盐偏好。"),
                ("s03", "ตอนบ่ายฉันชอบดื่มชาอู่หลงเย็นไม่ใส่น้ำตาล", "รับทราบเรื่องชาอู่หลงเย็นไม่ใส่น้ำตาล"),
                ("s04", "For loose-leaf oolong tea brewing, steep oolong leaves lightly for 90 seconds.", "Noted."),
            ):
                rec = await rag.learn_session(sid, [Message(message_id=f"{sid}:u", role="user", content=u_txt), Message(message_id=f"{sid}:a", role="assistant", content=a_txt)])
                assert rec.status == "completed" and rec.usage == TokenUsage() and rec.after.version.startswith("memory-rag-")
                prev = rec.after

            assert len(seen_requests) == 0
            assert await rag.freeze() == prev
            with pytest.raises(ValueError, match="freeze"):
                await rag.learn_session("s05", [Message(message_id="s05:u", role="user", content="late")])

            rep_en = await rag.respond("t_en", [Message(message_id="1", role="user", content="How should I steep my loose-leaf oolong tea?")])
            sys_en = seen_requests[-1]["messages"][0]["content"]
            assert "## Retrieved Prior Sessions (Read-Only Context)" in sys_en
            assert sys_en.index("[Prior Session s01]") < sys_en.index("[Prior Session s04]")
            assert "s02" not in sys_en and "s03" not in sys_en
            doc_en = json.loads((Path(rep_en.native_run_dir or "") / "respond.json").read_text(encoding="utf-8"))
            assert {x["session_id"] for x in doc_en["retrieved_sessions"]} == {"s01", "s04"}

            rep_zh = await rag.respond("t_zh", [Message(message_id="2", role="user", content="请推荐清蒸鲈鱼晚餐做法")])
            assert json.loads((Path(rep_zh.native_run_dir or "") / "respond.json").read_text(encoding="utf-8"))["retrieved_sessions"][0]["session_id"] == "s02"

            rep_th = await rag.respond("t_th", [Message(message_id="3", role="user", content="แนะนำชาอู่หลงเย็นไม่ใส่น้ำตาล")])
            assert json.loads((Path(rep_th.native_run_dir or "") / "respond.json").read_text(encoding="utf-8"))["retrieved_sessions"][0]["session_id"] == "s03"

            rep_none = await rag.respond("t_none", [Message(message_id="4", role="user", content="Configure PostgreSQL WAL archiving.")])
            assert seen_requests[-1]["messages"][0]["content"] == UNIFIED_RESPONDER_BASE_PROMPT
            assert json.loads((Path(rep_none.native_run_dir or "") / "respond.json").read_text(encoding="utf-8"))["retrieved_sessions"] == []

            store_file = state_dir / "memory_store.json"
            tampered = json.loads(store_file.read_text(encoding="utf-8"))
            tampered["sessions"].append({"session_id": "s99", "messages": [{"role": "user", "content": "x"}]})
            store_file.write_text(json.dumps(tampered), encoding="utf-8")
            with pytest.raises(ValueError, match="freeze"):
                await rag.respond("t_tamper", [Message(message_id="5", role="user", content="Hello")])
            assert rag.last_respond_failure is not None and rag.last_respond_failure.state_intact is False

            fh = FullHistoryNoSkillSystem(app_cfg)
            await fh.start_trajectory("u_fh", tmp_path / "fh_state")
            await fh.learn_session("s1", [Message(message_id="1", role="user", content="Alpha"), Message(message_id="2", role="assistant", content="Ack1")])
            await fh.learn_session("s2", [Message(message_id="3", role="user", content="Beta"), Message(message_id="4", role="assistant", content="Ack2")])
            await fh.freeze()
            await fh.respond("t1", [Message(message_id="5", role="user", content="Unrelated gamma")])
            sys_fh = seen_requests[-1]["messages"][0]["content"]
            assert "## Completed Prior Sessions (Read-Only Context)" in sys_fh
            assert sys_fh.index("[Prior Session s1]") < sys_fh.index("[Prior Session s2]")

        asyncio.run(exercise_rag())
    assert [(r["model"], r["reasoning_effort"]) for r in seen_requests] == [("rag-model", "low")] * 5
    assert [r["temperature"] for r in seen_requests] == [0.0] * 5


def test_run_memory_rag_cli_e2e_on_user_590(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """examples/run_memory_rag.py runs user 590 end-to-end with system_name='memory_rag', 0 learning LLM calls, and respond.json artifacts."""
    monkeypatch.setenv("T1_CLI_RAG_KEY", "cli-rag-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    agent_requests: list[dict[str, Any]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        if body.get("response_format") is None and not wire.is_user_request(body):
            agent_requests.append(body)
            return chat_completion("CLI RAG answer.", model=body["model"], prompt_tokens=28, completion_tokens=11)
        return ok_sim_and_judge_handler(body)

    out_dir = tmp_path / "cli-memory-rag-590"
    with LocalOpenAIServer(handler) as server:
        rc = run_memory_rag_main([
            "--dataset", str(REAL_DATASET_DIR), "--output", str(out_dir), "--user", "590",
            "--max-turns", "2", "--top-k", "3", "--model", "rag-cli-model",
            "--base-url", server.base_url, "--api-key-env", "T1_CLI_RAG_KEY", "--max-retries", "0", "--no-stream",
        ])
    assert rc == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert (cli_summary["system_name"], cli_summary["run_status"], cli_summary["score_status"], cli_summary["method_status"]) == (
        "memory_rag", "completed", "completed", "completed"
    )
    assert cli_summary["usage"]["method"]["system_learning_internal"]["calls"] == 0
    assert "[Prior Session pm2:590:s01]" in agent_requests[1]["messages"][0]["content"]
    respond_files = list((out_dir / "method").rglob("respond.json"))
    assert len(respond_files) == 3
    assert any(json.loads(p.read_text(encoding="utf-8"))["retrieved_sessions"] for p in respond_files)


def test_unified_responder_base_prompt_across_autoskill_skillopt_memrag_and_noskill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, autoskill_repo: Path, skillopt_repo: Path
) -> None:
    """AutoSkillSystem, SkillOptSystem, MemoryRAGSystem, and NoSkillAgent share UNIFIED_RESPONDER_BASE_PROMPT while preserving skill/memory blocks."""
    noskill = _load_noskill_module()
    assert UNIFIED_RESPONDER_BASE_PROMPT == noskill.NOSKILL_SYSTEM_PROMPT
    assert "You are a helpful personal assistant" not in UNIFIED_RESPONDER_BASE_PROMPT

    monkeypatch.setenv("T1_PARITY_KEY", "parity-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    captured: list[dict[str, Any]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        msgs = body["messages"]
        if len(msgs) == 1 and msgs[0]["role"] == "user":
            prompt = msgs[0]["content"]
            if "You are mining a user's past AI-assistant sessions" in prompt:
                return chat_completion(json.dumps([
                    {"intent": "Draft a brief status note for my supervisor", "rubric": "Lead with key numbers.", "checks": [{"op": "no_refusal", "description": "ok"}], "satisfied": False},
                    {"intent": "Summarize team action items clearly", "rubric": "Plain text.", "checks": [{"op": "no_refusal", "description": "ok"}], "satisfied": False},
                ]), model=body["model"])
            if "You are SkillOpt's optimizer" in prompt:
                rule = "User prefers plain text." if "# Current memory" in prompt else "Lead with key numbers."
                return chat_completion(json.dumps([{"op": "add", "content": rule, "rationale": "r"}]), model=body["model"])
            if "Score how well the response satisfies the rubric" in prompt:
                resp_part = prompt.split("# Response", 1)[-1]
                score = 0.95 if "SKILL+MEM:" in resp_part else (0.60 if "SKILL_ONLY:" in resp_part else 0.10)
                return chat_completion(json.dumps({"score": score, "reason": "ok"}), model=body["model"])
            has_s = "Lead with key numbers." in prompt
            has_m = "User prefers plain text." in prompt
            tag = "SKILL+MEM: ok" if (has_s and has_m) else ("SKILL_ONLY: ok" if has_s else "BASE: ok")
            return chat_completion(tag, model=body["model"])
        captured.append(body)
        return chat_completion("Parity reply.", model=body["model"], prompt_tokens=20, completion_tokens=8)

    with LocalOpenAIServer(handler) as server:
        app_cfg = AppConfig.model_validate({
            "defaults": {"model": "default-model", "base_url": "http://127.0.0.1:1/v1", "max_retries": 0},
            "roles": {"responder": {
                "model": "parity-model", "base_url": server.base_url, "api_key_env": "T1_PARITY_KEY",
                "timeout_seconds": 30.0,
            }},
        })
        msg = [Message(message_id="u0", role="user", content="Draft a brief note.")]

        async def verify_systems() -> None:
            for sys_inst, sub in ((MemoryRAGSystem(app_cfg), "rag"), (AutoSkillSystem(app_cfg, repo_path=autoskill_repo), "autoskill")):
                await sys_inst.start_trajectory("u_p", tmp_path / sub)
                await sys_inst.respond("s1", msg)
                assert captured[-1]["messages"][0]["content"] == UNIFIED_RESPONDER_BASE_PROMPT

            so_sys = SkillOptSystem(app_cfg, repo_path=skillopt_repo)
            await so_sys.start_trajectory("u_p", tmp_path / "skillopt")
            await so_sys.respond("s1", msg)
            assert captured[-1]["messages"][0]["content"] == UNIFIED_RESPONDER_BASE_PROMPT

            rec = await so_sys.learn_session("s_learn", [
                Message(message_id="m0", role="user", content="Draft a brief note."),
                Message(message_id="m1", role="assistant", content="Verbose note."),
                Message(message_id="m2", role="user", content="Please lead with key numbers in plain text."),
                Message(message_id="m3", role="assistant", content="Summary: 5 items."),
            ])
            assert rec.status == "completed"
            await so_sys.freeze()
            await so_sys.respond("s2", msg)
            sys_so = captured[-1]["messages"][0]["content"]
            assert sys_so.startswith(UNIFIED_RESPONDER_BASE_PROMPT + "\n\n# Skill\n")
            assert "Lead with key numbers." in sys_so and "# Memory\n" in sys_so and "User prefers plain text." in sys_so
            assert "You are a helpful personal assistant" not in sys_so

        asyncio.run(verify_systems())
    assert [r["model"] for r in captured] == ["parity-model"] * 4
