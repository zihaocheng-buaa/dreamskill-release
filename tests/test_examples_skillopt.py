"""Acceptance tests for examples/run_skillopt.py over public EvalEnv and real SkillOpt-Sleep SDK."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from dreamskill.config import AppConfig, DataError, load_config
from tests.eval import helpers as wire
from eval import ModelConfig, RunConfig
from tests.eval.helpers import REAL_DATASET_DIR
from test_examples_dreamskill import (
    _LoopbackOpenAIServer,
    _chat_completion,
    _make_user_590_dreamskill_handler,
)
from test_interactive_external_systems import _require_skillopt_repo

REPO_ROOT = Path(__file__).resolve().parent.parent

T01_TEMP_MARKER = "TEMP_T01_DESK_MARKER_9482"
LEARNED_SKILL_RULE = (
    "When advising on prolonged computer comfort, tailor setup adjustments to monitor lighting glare "
    "without asserting an unverified medical diagnosis."
)
LEARNED_MEMORY_FACT = (
    "User intermittently experiences dull, lingering pressure behind the eyes after several hours of "
    "fine-detail work under certain monitor lighting."
)


def _skillopt_app_config(*, base_url: str, api_key_env: str = "EVAL_SO_KEY") -> AppConfig:
    return AppConfig.model_validate({"defaults": {
        "model": "so-test-model", "api_key_env": api_key_env,
        "base_url": base_url, "timeout_seconds": 30.0, "max_retries": 0,
    }})


def _completion_without_usage(content: str, *, model: str) -> dict[str, Any]:
    payload = _chat_completion(content, model=model)
    payload.pop("usage", None)
    return payload


def _user_590_run_config(
    output_dir: Path,
    *,
    base_url: str,
    api_key_env: str = "EVAL_SO_KEY",
) -> RunConfig:
    return RunConfig(
        dataset_dir=REAL_DATASET_DIR,
        level=1,
        user_ids=["590"],
        max_turns=3,
        simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env=api_key_env, max_retries=0),
        judge=ModelConfig(model="judge-model", base_url=base_url, api_key_env=api_key_env, max_retries=0),
        output_dir=output_dir,
        system_name="skillopt",
    )


def _make_user_590_skillopt_handler(
    records: dict[str, Any],
    *,
    miner_error: tuple[int, dict[str, Any]] | None = None,
    miner_raw_reply: str | None = None,
    miner_tokens: tuple[int, int] = (30, 20),
    miner_omit_usage: bool = False,
    t01_omit_usage: bool = False,
    on_learning_confirmed: Any | None = None,
    on_miner_request: Any | None = None,
    on_attempt_request: Any | None = None,
    on_judge_request: Any | None = None,
):
    """Controlled HTTP model boundary driving EvalEnv (reused 590 sim/judge) and real SkillOpt-Sleep SDK."""
    records.setdefault("miner_prompts", [])
    records.setdefault("reflect_prompts", [])
    records.setdefault("respond_requests", [])
    records.setdefault("t01_marker", T01_TEMP_MARKER)
    eval_handler = _make_user_590_dreamskill_handler(records)

    def handler(body: dict[str, Any]) -> dict[str, Any] | tuple[int, dict[str, Any]]:
        if body.get("response_format") is not None or wire.is_user_request(body):
            resp = eval_handler(body)
            if on_learning_confirmed is not None and wire.schema_name(body) == "RubricCheckOutput":
                payload = wire.material(body)
                if wire.turn_number(payload) == 2 and "working on fine details" in wire.utterances(payload, "User")[0]:
                    on_learning_confirmed()
            return resp

        model = body["model"]
        messages = body.get("messages", [])
        first_role = messages[0]["role"] if messages else ""
        first_text = messages[0]["content"] if messages else ""

        if len(messages) == 1 and first_role == "user":
            prompt = first_text
            if "You are mining a user's past AI-assistant sessions" in prompt:
                records["miner_prompts"].append(prompt)
                if on_miner_request is not None:
                    override = on_miner_request(prompt, model)
                    if override is not None:
                        return override
                if miner_error is not None:
                    return miner_error
                if miner_raw_reply is not None:
                    if miner_omit_usage:
                        return _completion_without_usage(miner_raw_reply, model=model)
                    return _chat_completion(
                        miner_raw_reply,
                        model=model,
                        prompt_tokens=miner_tokens[0],
                        completion_tokens=miner_tokens[1],
                    )
                mined = [
                    {
                        "intent": "Recommend a practical computer workstation lighting adjustment for prolonged fine-detail screen work.",
                        "rubric": (
                            "Tailors workstation lighting advice to occasional dull eye pressure under certain monitor lighting "
                            "without asserting a confirmed medical diagnosis."
                        ),
                        "checks": [{"op": "no_refusal", "description": "Provide a practical lighting adjustment."}],
                        "satisfied": False,
                    },
                    {
                        "intent": "Explain lighting-related eye discomfort versus overall visual strain after detailed monitor work.",
                        "rubric": (
                            "Connects lighting glare and overall strain to occasional dull eye pressure under certain monitor lighting "
                            "without assuming an established diagnosis."
                        ),
                        "checks": [{"op": "no_refusal", "description": "Explain lighting vs strain factors."}],
                        "satisfied": False,
                    },
                ]
                if miner_omit_usage:
                    return _completion_without_usage(json.dumps(mined), model=model)
                return _chat_completion(
                    mined,
                    model=model,
                    prompt_tokens=miner_tokens[0],
                    completion_tokens=miner_tokens[1],
                )

            if "You are SkillOpt's optimizer." in prompt:
                records["reflect_prompts"].append(prompt)
                if "# Current memory\n" in prompt:
                    edits = [
                        {
                            "op": "add",
                            "content": LEARNED_MEMORY_FACT,
                            "rationale": "Remember user's monitor lighting eye pressure context.",
                        }
                    ]
                else:
                    edits = [
                        {
                            "op": "add",
                            "content": LEARNED_SKILL_RULE,
                            "rationale": "Capture reusable monitor lighting guidance.",
                        }
                    ]
                return _chat_completion(edits, model=model, prompt_tokens=35, completion_tokens=25)

            if "Score how well the response satisfies the rubric" in prompt:
                if on_judge_request is not None:
                    override = on_judge_request(prompt, model)
                    if override is not None:
                        return override
                response_part = prompt.split("# Response", 1)[-1]
                if "SKILL+MEMORY:" in response_part:
                    return _chat_completion(
                        {"score": 0.95, "reason": "Applies both skill guidance and user's eye pressure memory."},
                        model=model,
                        prompt_tokens=15,
                        completion_tokens=10,
                    )
                if "SKILL_ONLY:" in response_part:
                    return _chat_completion(
                        {"score": 0.60, "reason": "Applies lighting guidance but omits specific eye pressure context."},
                        model=model,
                        prompt_tokens=15,
                        completion_tokens=10,
                    )
                return _chat_completion(
                    {"score": 0.10, "reason": "Generic advice missing learned skill and memory."},
                    model=model,
                    prompt_tokens=15,
                    completion_tokens=10,
                )

            if "Complete the following task for the user." in prompt:
                if on_attempt_request is not None:
                    override = on_attempt_request(prompt, model)
                    if override is not None:
                        return override
                has_skill = LEARNED_SKILL_RULE in prompt
                has_memory = LEARNED_MEMORY_FACT in prompt
                if has_skill and has_memory:
                    reply = (
                        "SKILL+MEMORY: Adjust desk lighting glare for intermittent dull pressure behind the eyes "
                        "during fine-detail monitor work, without asserting a confirmed diagnosis."
                    )
                elif has_skill:
                    reply = "SKILL_ONLY: Reduce monitor glare and match ambient lighting without claiming a diagnosis."
                else:
                    reply = "BASELINE: Take periodic screen breaks."
                return _chat_completion(reply, model=model, prompt_tokens=20, completion_tokens=12)

            raise AssertionError(f"Unexpected SkillOpt internal prompt: {prompt[:160]!r}")

        records["respond_requests"].append(body)
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        first_user = user_msgs[0].lower() if user_msgs else ""
        last_user = user_msgs[-1].lower() if user_msgs else ""

        if "monitor lighting" in first_user and len(user_msgs) == 1:
            return _chat_completion(
                "Extended close-up screen work can contribute to overall visual strain.",
                model=model,
                prompt_tokens=22,
                completion_tokens=11,
            )
        if "monitor lighting" in first_user:
            return _chat_completion(
                "Your intermittent dull pressure behind the eyes during detailed work under certain monitor lighting "
                "could reflect lighting glare or contrast rather than an established diagnosis, alongside overall strain.",
                model=model,
                prompt_tokens=24,
                completion_tokens=12,
            )
        if "computer" in first_user:
            if T01_TEMP_MARKER.lower() in last_user:
                text = (
                    "Angle your desk lamp behind the monitor to cut glare and match room light to screen brightness "
                    "for your occasional dull eye pressure under certain monitor lighting, without assuming a confirmed "
                    "diagnosis: 1) reposition lamp, 2) dim harsh overhead light, 3) test over one full workday."
                )
            else:
                text = (
                    "Balance ambient lighting with your monitor brightness for occasional dull pressure behind the eyes "
                    "during detailed work, without asserting a confirmed cause: 1) reduce overhead glare, 2) match room "
                    "light, 3) try for one workday."
                )
            if t01_omit_usage:
                return _completion_without_usage(text, model=model)
            return _chat_completion(text, model=model, prompt_tokens=26, completion_tokens=14)
        if "weekend" in first_user or "indoors" in first_user:
            return _chat_completion(
                "Two relaxing indoor venue types: (1) independent neighborhood bookshops with reading nooks to discover "
                "local authors, and (2) small city art or history museums to explore local culture at an unhurried pace.",
                model=model,
                prompt_tokens=25,
                completion_tokens=13,
            )
        raise AssertionError(f"Unexpected SkillOpt respond prompt: {first_user!r}")

    return handler


def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env without PYTHONPATH and with loopback bypassing ambient proxies."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for var in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        env.pop(var, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if extra:
        env.update(extra)
    return env


def _run_skillopt_cli(
    args: list[str],
    *,
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    script = REPO_ROOT / "examples" / "run_skillopt.py"
    return subprocess.run(
        [sys.executable, "-I", str(script), *args],
        cwd=str(cwd),
        env=_subprocess_env(extra_env),
        capture_output=True,
        text=True,
        check=False,
    )


def test_run_skillopt_cli_help_and_preflight_guards_without_external_sdk(
    tmp_path: Path,
) -> None:
    """CLI --help and negative preflight checks work outside repo cwd without requiring SkillOpt checkout."""
    help_proc = _run_skillopt_cli(["--help"], cwd=tmp_path, extra_env={"SKILLOPT_REPO": ""})
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in ("--dataset", "--output", "--user", "--skillopt-repo", "--edit-budget", "--recall-k"):
        assert flag in help_proc.stdout
    assert "/home/" not in help_proc.stdout

    no_key_out = tmp_path / "cli-no-key-out"
    bad_key = _run_skillopt_cli(
        [
            "--dataset",
            str(REAL_DATASET_DIR),
            "--output",
            str(no_key_out),
            "--system-config",
            str(REPO_ROOT / "config.yaml"),
            "--skillopt-repo",
            str(tmp_path / "missing-skillopt"),
            "--user",
            "590",
            "--base-url",
            "http://127.0.0.1:9999/v1",
            "--api-key-env",
            "MISSING_SO_CLI_KEY",
            "--no-stream",
        ],
        cwd=tmp_path,
        extra_env={"SKILLOPT_REPO": ""},
    )
    assert bad_key.returncode == 1
    assert not no_key_out.exists()
    bad_key_err = json.loads(bad_key.stderr)
    assert bad_key_err["status"] == "failed"
    assert "MISSING_SO_CLI_KEY" in bad_key_err["error"]

    secret = "so-preflight-secret-123"
    bad_repo_out = tmp_path / "cli-bad-repo-out"
    bad_repo = _run_skillopt_cli(
        [
            "--dataset",
            str(REAL_DATASET_DIR),
            "--output",
            str(bad_repo_out),
            "--system-config",
            str(REPO_ROOT / "config.yaml"),
            "--skillopt-repo",
            str(tmp_path / f"nonexistent-{secret}"),
            "--user",
            "590",
            "--base-url",
            "http://127.0.0.1:9999/v1",
            "--api-key-env",
            "CLI_SO_PREFLIGHT_KEY",
            "--no-stream",
        ],
        cwd=tmp_path,
        extra_env={"CLI_SO_PREFLIGHT_KEY": secret, "SKILLOPT_REPO": ""},
    )
    assert bad_repo.returncode == 1
    assert not bad_repo_out.exists()
    bad_repo_err = json.loads(bad_repo.stderr)
    assert bad_repo_err["status"] == "failed"
    assert "skillopt_sleep" in bad_repo_err["error"]
    assert secret not in bad_repo.stderr

    env_repo_target = tmp_path / "env-only-missing-skillopt"
    env_repo_out = tmp_path / "cli-env-repo-out"
    env_repo = _run_skillopt_cli(
        [
            "--dataset",
            str(REAL_DATASET_DIR),
            "--output",
            str(env_repo_out),
            "--system-config",
            str(REPO_ROOT / "config.yaml"),
            "--user",
            "590",
            "--base-url",
            "http://127.0.0.1:9999/v1",
            "--api-key-env",
            "CLI_SO_PREFLIGHT_KEY",
            "--no-stream",
        ],
        cwd=tmp_path,
        extra_env={"CLI_SO_PREFLIGHT_KEY": secret, "SKILLOPT_REPO": str(env_repo_target)},
    )
    assert env_repo.returncode == 1
    assert not env_repo_out.exists()
    env_repo_err = json.loads(env_repo.stderr)
    assert env_repo_err["status"] == "failed"
    assert str(env_repo_target.resolve()) in env_repo_err["error"]

    for flag_pair, expected_err in (
        (["--edit-budget", "0"], "edit_budget must be an integer >= 1"),
        (["--edit-budget", "-2"], "edit_budget must be an integer >= 1"),
        (["--recall-k", "-1"], "recall_k must be an integer >= 0"),
    ):
        bad_param_out = tmp_path / f"cli-bad-{flag_pair[0].lstrip('-')}-{flag_pair[1]}"
        bad_param = _run_skillopt_cli(
            [
                "--dataset",
                str(REAL_DATASET_DIR),
                "--output",
                str(bad_param_out),
                "--system-config",
                str(REPO_ROOT / "config.yaml"),
                "--skillopt-repo",
                str(tmp_path / "missing-skillopt"),
                "--user",
                "590",
                "--base-url",
                "http://127.0.0.1:9999/v1",
                "--api-key-env",
                "CLI_SO_PREFLIGHT_KEY",
                "--no-stream",
                *flag_pair,
            ],
            cwd=tmp_path,
            extra_env={"CLI_SO_PREFLIGHT_KEY": secret, "SKILLOPT_REPO": ""},
        )
        assert bad_param.returncode == 1
        assert not bad_param_out.exists()
        bad_param_err = json.loads(bad_param.stderr)
        assert bad_param_err["status"] == "failed"
        assert expected_err in bad_param_err["error"]
        assert "skillopt_sleep" not in bad_param_err["error"]

    from examples.run_skillopt import run_skillopt

    app_config = load_config(REPO_ROOT / "config.yaml")
    py_out = tmp_path / "py-bad-param-out"
    run_config = _user_590_run_config(
        py_out,
        base_url="http://127.0.0.1:9999/v1",
        api_key_env="CLI_SO_PREFLIGHT_KEY",
    )
    for bad_kwargs, expected_err in (
        ({"edit_budget": 0}, "edit_budget must be an integer >= 1"),
        ({"edit_budget": True}, "edit_budget must be an integer >= 1"),
        ({"recall_k": -1}, "recall_k must be an integer >= 0"),
        ({"recall_k": False}, "recall_k must be an integer >= 0"),
    ):
        with pytest.raises(ValueError, match=re.escape(expected_err)) as exc_info:
            asyncio.run(run_skillopt(run_config, app_config, repo_path=tmp_path / "missing-skillopt", **bad_kwargs))
        assert not isinstance(exc_info.value, DataError)
    assert not py_out.exists()


def test_run_skillopt_user_590_transcript_skill_memory_freeze_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User 590 feeds exact public learning transcript into SkillOpt-Sleep, evolves skill+memory, freezes once, and isolates t01/t02."""
    from examples.run_skillopt import run_skillopt

    skillopt_repo = _require_skillopt_repo()
    secret = "so-slice2-secret-value"
    monkeypatch.setenv("EVAL_SO_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_skillopt_handler(records)) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        out_dir = tmp_path / "run-skillopt-590"
        result = asyncio.run(
            run_skillopt(
                _user_590_run_config(out_dir, base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    assert result.report.run_status == "completed"
    assert result.report.score_status == "completed"
    assert result.method_status == "completed"
    assert result.aborted_user_id is None
    assert result.abort_reason is None
    assert result.report.user_ids == ("590",)
    assert result.report.planned_learning_sessions == 1
    assert result.report.completed_learning_sessions == 1
    assert result.report.planned_terminal_sessions == 2
    assert result.report.completed_terminal_sessions == 2

    user_dir = result.method_dir / "users" / "590"
    state_dir = user_dir / "state"
    traj = json.loads((user_dir / "trajectory.json").read_text(encoding="utf-8"))

    eval_s01 = json.loads(
        (out_dir / "trajectories" / "590" / "sessions" / "0000_pm2_590_s01.json").read_text(encoding="utf-8")
    )
    eval_s01_messages = eval_s01["messages"]
    assert [m["role"] for m in eval_s01_messages] == ["user", "assistant", "user", "assistant", "user"]
    assert eval_s01_messages[-1]["content"] == "Thanks, that works for me."

    skillopt_session_doc = json.loads(
        (state_dir / "sessions" / "0001-pm2_590_s01.json").read_text(encoding="utf-8")
    )
    assert skillopt_session_doc["session_id"] == "pm2:590:s01"
    assert len(skillopt_session_doc["messages"]) == len(eval_s01_messages)
    for actual_msg, expected_msg in zip(skillopt_session_doc["messages"], eval_s01_messages, strict=True):
        assert actual_msg == expected_msg

    expected_user_prompts = [m["content"] for m in eval_s01_messages if m["role"] == "user"]
    expected_assistant_finals = [m["content"] for m in eval_s01_messages if m["role"] == "assistant"]
    assert skillopt_session_doc["digest"]["user_prompts"] == expected_user_prompts
    assert skillopt_session_doc["digest"]["assistant_finals"] == expected_assistant_finals

    assert len(records["miner_prompts"]) == 1
    miner_prompt = records["miner_prompts"][0]
    assert "project: persona:590" in miner_prompt
    for user_text in expected_user_prompts:
        assert user_text[:240] in miner_prompt
    assert expected_assistant_finals[-1][:400] in miner_prompt
    assert "pos:thanks" in miner_prompt
    assert "active_persona_facts" not in miner_prompt
    assert "active_facts" not in miner_prompt
    assert "explicit_turn1" not in miner_prompt
    assert "Explain plausible reasons for dull pressure behind the eyes" not in miner_prompt
    assert "When observing traditional ceremonial performances" not in miner_prompt

    event_names = [e["event"] for e in traj["events"]]
    assert event_names == [
        "reset",
        "learning_session_start",
        "learning_session_end",
        "learn_session",
        "learning_exhausted",
        "freeze",
        "terminal_session_start",
        "terminal_session_end",
        "terminal_session_start",
        "terminal_session_end",
    ]

    init_snap = json.loads((user_dir / "initial_snapshot.json").read_text(encoding="utf-8"))
    frozen_snap = json.loads((user_dir / "frozen_snapshot.json").read_text(encoding="utf-8"))
    assert init_snap["version"] == "skillopt-v0"
    assert init_snap["format"] == "skillopt.sleep.v1"
    assert frozen_snap["version"] != "skillopt-v0"
    assert frozen_snap["version"] == traj["frozen_snapshot_version"]
    assert frozen_snap["data"]["skill_learned_lines"] == [LEARNED_SKILL_RULE]
    assert frozen_snap["data"]["memory_learned_lines"] == [LEARNED_MEMORY_FACT]
    assert frozen_snap["data"]["archived_task_count"] == 2

    skill_md_text = (state_dir / "skill.md").read_text(encoding="utf-8")
    memory_doc = json.loads((state_dir / "memory.json").read_text(encoding="utf-8"))
    sleep_state_doc = json.loads((state_dir / "sleep_state.json").read_text(encoding="utf-8"))
    assert "SKILLOPT-SLEEP:LEARNED START" in skill_md_text
    assert LEARNED_SKILL_RULE in skill_md_text
    assert "SKILLOPT-SLEEP:LEARNED START" in memory_doc["text"]
    assert memory_doc["learned_lines"] == [LEARNED_MEMORY_FACT]
    assert sleep_state_doc["night"] == 1
    assert len(sleep_state_doc["history"]) == 1 and sleep_state_doc["history"][0]["accepted"] is True
    assert json.loads((state_dir / "prompts.json").read_text(encoding="utf-8")) == {}

    learn_rec = traj["learning_records"][0]
    learn_dir = Path(learn_rec["native_run_dir"])
    learn_doc = json.loads((learn_dir / "learn.json").read_text(encoding="utf-8"))
    assert learn_doc["status"] == "completed"
    assert learn_doc["accepted"] is True
    assert learn_doc["holdout_leaked"] is False
    assert learn_doc["snapshot_before"] == "skillopt-v0"
    assert learn_doc["snapshot_after"] == frozen_snap["version"]
    assert len(records["reflect_prompts"]) == 2

    t01_rec, t02_rec = traj["terminal_sessions"]
    assert t01_rec["session_id"] == "pm2:590:t01"
    assert t02_rec["session_id"] == "pm2:590:t02"
    assert t01_rec["turns"] == 2
    assert t02_rec["turns"] == 1
    assert t01_rec["snapshot_versions"] == [frozen_snap["version"], frozen_snap["version"]]
    assert t02_rec["snapshot_versions"] == [frozen_snap["version"]]
    assert t01_rec["initial_message_ids"] == ["pm2:590:t01:u0"]
    assert t02_rec["initial_message_ids"] == ["pm2:590:t02:u0"]

    assert len(records["respond_requests"]) == 5
    s01_t1_req, s01_t2_req, t01_t1_req, t01_t2_req, t02_t1_req = records["respond_requests"]
    assert "# Skill" not in s01_t1_req["messages"][0]["content"]
    assert "# Memory" not in s01_t1_req["messages"][0]["content"]
    assert "# Skill" not in s01_t2_req["messages"][0]["content"]
    assert "# Memory" not in s01_t2_req["messages"][0]["content"]

    t01_sys_prompt = t01_t1_req["messages"][0]["content"]
    t02_sys_prompt = t02_t1_req["messages"][0]["content"]
    assert t01_sys_prompt == t02_sys_prompt
    assert t01_t2_req["messages"][0]["content"] == t01_sys_prompt
    assert "# Skill" in t01_sys_prompt and LEARNED_SKILL_RULE in t01_sys_prompt
    assert "# Memory" in t01_sys_prompt and LEARNED_MEMORY_FACT in t01_sys_prompt

    assert [m["role"] for m in t01_t1_req["messages"]] == ["system", "user"]
    assert [m["role"] for m in t01_t2_req["messages"]] == ["system", "user", "assistant", "user"]
    assert T01_TEMP_MARKER in t01_t2_req["messages"][-1]["content"]

    assert [m["role"] for m in t02_t1_req["messages"]] == ["system", "user"]
    assert "relaxing weekend in a new city" in t02_t1_req["messages"][1]["content"].lower()
    assert T01_TEMP_MARKER not in json.dumps(t02_t1_req)
    assert "desk lamp" not in json.dumps(t02_t1_req).lower()
    assert "long hours at the computer" not in json.dumps(t02_t1_req).lower()

    for state_file in (
        state_dir / "skill.md",
        state_dir / "memory.json",
        state_dir / "tasks.json",
        state_dir / "sleep_state.json",
        Path(t02_rec["native_run_dirs"][0]) / "respond.json",
    ):
        assert T01_TEMP_MARKER not in state_file.read_text(encoding="utf-8")

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    method_usage = summary["usage"]["method"]
    assert method_usage["system_learning_respond"]["status"] == "complete"
    assert method_usage["system_learning_internal"]["status"] == "complete"
    assert method_usage["system_learning_internal"]["calls"] >= 5
    assert method_usage["system_learning_internal"]["total_tokens"] > 0
    assert method_usage["system_terminal_respond"]["status"] == "complete"
    assert method_usage["system_respond_total"] == result.report.usage.system_respond_total.model_dump(mode="json")

    for artifact in (
        Path(result.report.report_path),
        result.summary_path,
        user_dir / "trajectory.json",
        learn_dir / "learn.json",
        learn_dir / "calls.jsonl",
    ):
        assert secret not in artifact.read_text(encoding="utf-8")


def test_run_skillopt_aborts_on_learning_fault_recovers_usage_and_marks_missing_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learning HTTP fault or post-write state corruption stops before freeze/terminals, recovers calls.jsonl usage, and marks missing usage unknown/partial."""
    from benchmark.interactive_external import SkillOptSystem
    from examples.method_runner import exit_code_for_result
    from examples.run_skillopt import run_skillopt

    skillopt_repo = _require_skillopt_repo()
    secret = "so-fault-secret-777"
    monkeypatch.setenv("EVAL_SO_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records_a: dict[str, Any] = {}
    handler_a = _make_user_590_skillopt_handler(
        records_a,
        miner_error=(500, {"error": {"message": f"upstream miner outage leaking {secret}"}}),
    )
    with _LoopbackOpenAIServer(handler_a) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        res_a = asyncio.run(
            run_skillopt(
                _user_590_run_config(tmp_path / "run-skillopt-miner-500", base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    assert res_a.method_status == "aborted_uncertain_state"
    assert res_a.aborted_user_id == "590"
    assert res_a.abort_reason and "500" in res_a.abort_reason
    assert exit_code_for_result(res_a) == 1
    assert res_a.report.run_status == "partial"
    assert res_a.report.completed_learning_sessions == 1
    assert res_a.report.completed_terminal_sessions == 0
    assert len(records_a["respond_requests"]) == 2

    user_dir_a = res_a.method_dir / "users" / "590"
    assert not (user_dir_a / "frozen_snapshot.json").exists()
    traj_a = json.loads((user_dir_a / "trajectory.json").read_text(encoding="utf-8"))
    assert traj_a["frozen"] is False
    assert traj_a["terminal_sessions"] == []
    assert traj_a["events"][-1]["event"] == "aborted_uncertain_state"

    learn_usage_a = res_a.usage["system_learning_internal"]
    assert learn_usage_a.status == "unknown"
    assert learn_usage_a.calls == 1
    assert learn_usage_a.missing_usage_calls == 1
    assert learn_usage_a.input_tokens is None
    assert learn_usage_a.output_tokens is None
    assert learn_usage_a.total_tokens is None
    assert res_a.usage["system_total"].status == "partial"

    learn_dir_a = Path(traj_a["learning_records"][0]["native_run_dir"])
    for artifact in (res_a.summary_path, user_dir_a / "trajectory.json", learn_dir_a / "learn.json", learn_dir_a / "calls.jsonl"):
        assert secret not in artifact.read_text(encoding="utf-8")

    orig_write_state = SkillOptSystem._write_state

    def _corrupt_memory_on_write(self: SkillOptSystem, skill_text: str, memory_text: str) -> None:
        orig_write_state(self, skill_text, memory_text)
        if skill_text.strip():
            assert self.memory_path is not None
            self.memory_path.write_text("{corrupt-memory-json", encoding="utf-8")

    monkeypatch.setattr(SkillOptSystem, "_write_state", _corrupt_memory_on_write)
    records_b: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_skillopt_handler(records_b, miner_omit_usage=True)) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        res_b = asyncio.run(
            run_skillopt(
                _user_590_run_config(tmp_path / "run-skillopt-corrupt-write", base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    monkeypatch.setattr(SkillOptSystem, "_write_state", orig_write_state)
    assert res_b.method_status == "aborted_uncertain_state"
    assert res_b.report.run_status == "partial"
    assert res_b.report.completed_terminal_sessions == 0
    assert len(records_b["respond_requests"]) == 2
    user_dir_b = res_b.method_dir / "users" / "590"
    assert not (user_dir_b / "frozen_snapshot.json").exists()
    traj_b = json.loads((user_dir_b / "trajectory.json").read_text(encoding="utf-8"))
    learn_rec_b = traj_b["learning_records"][0]
    assert learn_rec_b["usable"] is False
    assert learn_rec_b["published"] is None
    assert learn_rec_b["native_run_dir"] is not None
    assert (Path(learn_rec_b["native_run_dir"]) / "calls.jsonl").is_file()
    learn_usage_b = res_b.usage["system_learning_internal"]
    assert learn_usage_b.status == "partial"
    assert learn_usage_b.calls >= 5
    assert learn_usage_b.missing_usage_calls == 1
    assert learn_usage_b.total_tokens is not None and learn_usage_b.total_tokens > 0

    records_c: dict[str, Any] = {}
    with _LoopbackOpenAIServer(
        _make_user_590_skillopt_handler(records_c, miner_omit_usage=True, t01_omit_usage=True)
    ) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        res_c = asyncio.run(
            run_skillopt(
                _user_590_run_config(tmp_path / "run-skillopt-missing-usage", base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    assert res_c.report.run_status == "completed"
    assert res_c.method_status == "completed"
    assert res_c.usage["system_learning_internal"].status == "partial"
    assert res_c.usage["system_learning_internal"].missing_usage_calls == 1
    assert res_c.usage["system_terminal_respond"].status == "partial"
    assert res_c.usage["system_terminal_respond"].calls == 3
    assert res_c.usage["system_terminal_respond"].missing_usage_calls == 2
    assert res_c.usage["system_respond_total"] == res_c.report.usage.system_respond_total


def test_run_skillopt_cli_subprocess_outside_cwd_forwards_options(
    tmp_path: Path,
) -> None:
    """CLI executes end-to-end under python -I outside repo cwd, forwarding --skillopt-repo, --edit-budget, and --recall-k."""
    skillopt_repo = _require_skillopt_repo()
    secret = "cli-skillopt-secret-999"
    records: dict[str, Any] = {}
    out_dir = tmp_path / "cli-skillopt-590"

    with _LoopbackOpenAIServer(_make_user_590_skillopt_handler(records)) as server:
        proc = _run_skillopt_cli(
            [
                "--dataset",
                str(REAL_DATASET_DIR),
                "--output",
                str(out_dir),
                "--system-config",
                str(REPO_ROOT / "config.yaml"),
                "--skillopt-repo",
                str(skillopt_repo),
                "--edit-budget",
                "3",
                "--recall-k",
                "1",
                "--user",
                "590",
                "--max-turns",
                "3",
                "--model",
                "cli-so-model",
                "--user-model",
                "cli-sim-model",
                "--judge-model",
                "cli-judge-model",
                "--base-url",
                server.base_url,
                "--api-key-env",
                "CLI_SO_TEST_KEY",
                "--max-retries",
                "0",
                "--no-stream",
            ],
            cwd=tmp_path,
            extra_env={"CLI_SO_TEST_KEY": secret},
        )

    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["system_name"] == "skillopt"
    assert cli_summary["user_ids"] == ["590"]
    assert cli_summary["run_status"] == "completed"
    assert cli_summary["score_status"] == "completed"
    assert cli_summary["method_status"] == "completed"
    assert cli_summary["completed_learning_sessions"] == 1
    assert cli_summary["completed_terminal_sessions"] == 2
    assert cli_summary["usage"]["method"]["system_learning_internal"]["status"] == "complete"
    assert cli_summary["usage"]["method"]["system_learning_internal"]["calls"] >= 5
    assert Path(cli_summary["report_path"]).is_file()
    assert Path(cli_summary["method_summary_path"]).is_file()

    state_dir = out_dir / "method" / "users" / "590" / "state"
    state_cfg = json.loads((state_dir / "config.json").read_text(encoding="utf-8"))
    assert state_cfg["edit_budget"] == 3
    assert state_cfg["recall_k"] == 1
    assert state_cfg["repo_path"] == str(skillopt_repo.resolve())
    assert LEARNED_SKILL_RULE in (state_dir / "skill.md").read_text(encoding="utf-8")
    assert json.loads((state_dir / "memory.json").read_text(encoding="utf-8"))["learned_lines"] == [LEARNED_MEMORY_FACT]

    assert secret not in proc.stdout
    assert secret not in proc.stderr
    assert secret not in Path(cli_summary["method_summary_path"]).read_text(encoding="utf-8")


def test_run_skillopt_continues_after_verified_miner_parse_failure_with_known_and_unknown_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Miner HTTP 200 unparseable body proves unpublished state via native learn.json and continues freeze + both terminals."""
    from examples.method_runner import exit_code_for_result
    from examples.run_skillopt import run_skillopt

    skillopt_repo = _require_skillopt_repo()
    monkeypatch.setenv("EVAL_SO_KEY", "so-parse-fail-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records_a: dict[str, Any] = {}
    handler_a = _make_user_590_skillopt_handler(
        records_a,
        miner_raw_reply="Sorry, I cannot extract tasks right now.",
        miner_tokens=(14, 8),
    )
    with _LoopbackOpenAIServer(handler_a) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        res_a = asyncio.run(
            run_skillopt(
                _user_590_run_config(tmp_path / "run-miner-parse-known", base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    assert res_a.report.run_status == "completed"
    assert res_a.report.score_status == "completed"
    assert res_a.report.completed_learning_sessions == 1
    assert res_a.report.completed_terminal_sessions == 2
    assert res_a.method_status == "completed_with_errors"
    assert res_a.aborted_user_id is None
    assert res_a.abort_reason is None
    assert exit_code_for_result(res_a) == 1

    user_dir_a = res_a.method_dir / "users" / "590"
    traj_a = json.loads((user_dir_a / "trajectory.json").read_text(encoding="utf-8"))
    assert traj_a["frozen"] is True
    assert traj_a["frozen_snapshot_version"] == "skillopt-v0"
    assert json.loads((user_dir_a / "frozen_snapshot.json").read_text(encoding="utf-8"))["version"] == "skillopt-v0"

    learn_rec_a = traj_a["learning_records"][0]
    assert learn_rec_a["status"] == "failed"
    assert learn_rec_a["usable"] is True
    assert learn_rec_a["published"] is False
    assert learn_rec_a["before_snapshot_version"] == "skillopt-v0"
    assert learn_rec_a["after_snapshot_version"] == "skillopt-v0"
    assert learn_rec_a["error"] and "miner-parse-failed" in learn_rec_a["error"]
    assert learn_rec_a["details"]["gate_action"] == "miner_parse_failed"
    assert learn_rec_a["details"]["accepted"] is False

    learn_doc_a = json.loads((Path(learn_rec_a["native_run_dir"]) / "learn.json").read_text(encoding="utf-8"))
    assert learn_doc_a["gate_action"] == "miner_parse_failed"
    assert learn_doc_a["accepted"] is False
    assert learn_doc_a["snapshot_before"] == "skillopt-v0"
    assert learn_doc_a["snapshot_after"] == "skillopt-v0"

    assert len(records_a["respond_requests"]) == 5
    for req in records_a["respond_requests"][2:]:
        assert "# Skill" not in req["messages"][0]["content"]
        assert "# Memory" not in req["messages"][0]["content"]
    assert [s["session_id"] for s in traj_a["terminal_sessions"]] == ["pm2:590:t01", "pm2:590:t02"]
    assert traj_a["terminal_sessions"][0]["snapshot_versions"] == ["skillopt-v0", "skillopt-v0"]
    assert traj_a["terminal_sessions"][1]["snapshot_versions"] == ["skillopt-v0"]

    learn_usage_a = res_a.usage["system_learning_internal"]
    assert learn_usage_a.status == "complete"
    assert learn_usage_a.calls == 1
    assert learn_usage_a.missing_usage_calls == 0
    assert learn_usage_a.input_tokens == 14
    assert learn_usage_a.output_tokens == 8
    assert learn_usage_a.total_tokens == 22
    assert res_a.usage["system_terminal_respond"].status == "complete"
    assert res_a.usage["system_terminal_respond"].calls == 3
    assert res_a.usage["system_terminal_respond"].total_tokens == 118
    assert res_a.usage["system_respond_total"] == res_a.report.usage.system_respond_total

    records_b: dict[str, Any] = {}
    handler_b = _make_user_590_skillopt_handler(
        records_b,
        miner_raw_reply="not a json array",
        miner_omit_usage=True,
    )
    with _LoopbackOpenAIServer(handler_b) as server:
        app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
        res_b = asyncio.run(
            run_skillopt(
                _user_590_run_config(tmp_path / "run-miner-parse-unknown-usage", base_url=server.base_url),
                app_config,
                repo_path=skillopt_repo,
            )
        )

    assert res_b.report.run_status == "completed"
    assert res_b.report.completed_terminal_sessions == 2
    assert res_b.method_status == "completed_with_errors"
    assert res_b.aborted_user_id is None
    assert len(records_b["respond_requests"]) == 5
    traj_b = json.loads((res_b.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
    assert traj_b["frozen_snapshot_version"] == "skillopt-v0"
    assert traj_b["learning_records"][0]["usable"] is True
    assert traj_b["learning_records"][0]["published"] is False

    learn_usage_b = res_b.usage["system_learning_internal"]
    assert learn_usage_b.status == "unknown"
    assert learn_usage_b.calls == 1
    assert learn_usage_b.missing_usage_calls == 1
    assert learn_usage_b.total_tokens is None
    assert res_b.usage["system_terminal_respond"].calls == 3
    assert res_b.usage["system_total"].status == "partial"


def test_run_skillopt_recovers_disk_faults_zero_calls_and_u2028_truncated_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Learning exceptions preserve summary/partial report on unreadable state/runs, prove 0 calls pre-mkdir, and keep confirmed tokens across U+2028/truncated calls.jsonl."""
    from examples.method_runner import exit_code_for_result
    from examples.run_skillopt import run_skillopt

    skillopt_repo = _require_skillopt_repo()
    monkeypatch.setenv("EVAL_SO_KEY", "so-disk-fault-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    for label, mode in (("unreadable", 0o000), ("readonly", 0o555)):
        out_dir = tmp_path / f"run-runs-{label}"
        runs_dir = out_dir / "method" / "users" / "590" / "state" / "runs"
        records: dict[str, Any] = {}
        handler = _make_user_590_skillopt_handler(
            records,
            on_learning_confirmed=lambda target=runs_dir, perm=mode: os.chmod(target, perm),
        )
        try:
            with _LoopbackOpenAIServer(handler) as server:
                app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
                res = asyncio.run(
                    run_skillopt(
                        _user_590_run_config(out_dir, base_url=server.base_url),
                        app_config,
                        repo_path=skillopt_repo,
                    )
                )
        finally:
            if runs_dir.exists():
                os.chmod(runs_dir, 0o700)

        assert res.method_status == "aborted_uncertain_state"
        assert res.aborted_user_id == "590"
        assert res.abort_reason and "PermissionError" in res.abort_reason
        assert exit_code_for_result(res) == 1
        assert res.report.run_status == "partial"
        assert res.report.completed_terminal_sessions == 0
        assert res.summary_path.is_file()
        assert Path(res.report.report_path).is_file()
        assert records["miner_prompts"] == []

        traj = json.loads((res.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
        assert traj["learning_records"][0]["native_run_dir"] is None
        learn_usage = res.usage["system_learning_internal"]
        assert learn_usage.status == "none"
        assert learn_usage.calls == 0
        assert learn_usage.missing_usage_calls == 0
        assert learn_usage.total_tokens == 0

    out_c = tmp_path / "run-u2028-fault"
    runs_c = out_c / "method" / "users" / "590" / "state" / "runs"
    locked_c: list[Path] = []
    records_c: dict[str, Any] = {}

    def _on_judge_u2028(_prompt: str, model: str):
        (learn_dir,) = list(runs_c.glob("skillopt-learn-*"))
        os.chmod(learn_dir, 0o555)
        locked_c.append(learn_dir)
        return {
            "id": "chatcmpl-u2028-refusal",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "judge refused\u2028after partial work",
                    },
                }
            ],
        }

    try:
        with _LoopbackOpenAIServer(
            _make_user_590_skillopt_handler(records_c, on_judge_request=_on_judge_u2028)
        ) as server:
            app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
            res_c = asyncio.run(
                run_skillopt(
                    _user_590_run_config(out_c, base_url=server.base_url),
                    app_config,
                    repo_path=skillopt_repo,
                )
            )
    finally:
        for path in locked_c:
            if path.exists():
                os.chmod(path, 0o700)

    assert len(locked_c) == 1
    assert "\u2028" in (locked_c[0] / "calls.jsonl").read_text(encoding="utf-8")
    assert res_c.method_status == "aborted_uncertain_state"
    assert res_c.report.run_status == "partial"
    assert res_c.summary_path.is_file()
    traj_c = json.loads((res_c.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
    assert traj_c["learning_records"][0]["native_run_dir"] == str(locked_c[0].resolve())
    usage_c = res_c.usage["system_learning_internal"]
    assert usage_c.status == "partial"
    assert usage_c.calls == 3
    assert usage_c.missing_usage_calls == 1
    assert usage_c.input_tokens == 50
    assert usage_c.output_tokens == 32
    assert usage_c.total_tokens == 82

    out_d = tmp_path / "run-truncated-jsonl"
    runs_d = out_d / "method" / "users" / "590" / "state" / "runs"
    locked_d: list[Path] = []
    records_d: dict[str, Any] = {}

    def _on_attempt_truncate(_prompt: str, _model: str):
        (learn_dir,) = list(runs_d.glob("skillopt-learn-*"))
        calls_path = learn_dir / "calls.jsonl"
        with calls_path.open("a", encoding="utf-8") as handle:
            handle.write('{"purpose": "skillopt_sleep", "status":')
        os.chmod(calls_path, 0o444)
        os.chmod(learn_dir, 0o555)
        locked_d.extend([calls_path, learn_dir])
        return None

    try:
        with _LoopbackOpenAIServer(
            _make_user_590_skillopt_handler(
                records_d,
                miner_tokens=(10, 7),
                on_attempt_request=_on_attempt_truncate,
            )
        ) as server:
            app_config = _skillopt_app_config(base_url=server.base_url, api_key_env="EVAL_SO_KEY")
            res_d = asyncio.run(
                run_skillopt(
                    _user_590_run_config(out_d, base_url=server.base_url),
                    app_config,
                    repo_path=skillopt_repo,
                )
            )
    finally:
        for path in reversed(locked_d):
            if path.exists():
                os.chmod(path, 0o700 if path.is_dir() else 0o600)

    assert res_d.method_status == "aborted_uncertain_state"
    assert res_d.report.run_status == "partial"
    assert res_d.summary_path.is_file()
    usage_d = res_d.usage["system_learning_internal"]
    assert usage_d.status == "complete"
    assert usage_d.calls == 2
    assert usage_d.missing_usage_calls == 0
    assert usage_d.input_tokens == 30
    assert usage_d.output_tokens == 19
    assert usage_d.total_tokens == 49



@pytest.mark.parametrize("fault", ["call_log", "learn_directory", "session_and_result_files"])
def test_skillopt_keeps_learning_and_storage_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from examples.run_skillopt import run_skillopt

    sdk = _require_skillopt_repo()
    secret = "local-fault-test-key"
    monkeypatch.setenv("EVAL_SO_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    output = tmp_path / "run"
    state = output / "method" / "users" / "590" / "state"
    runs = state / "runs"

    def fail_during_miner(_prompt, model):
        (native_dir,) = runs.glob("skillopt-learn-*")
        if fault == "call_log":
            (native_dir / "calls.jsonl").touch(mode=0o444)
        elif fault == "learn_directory":
            native_dir.chmod(0)
        else:
            (state / "sessions" / "0001-pm2_590_s01.json.tmp").mkdir(parents=True)
            (native_dir / "learn.json.tmp").mkdir()
            return _chat_completion("[]", model=model, prompt_tokens=14, completion_tokens=8)
        return 500, {"error": {"message": f"miner outage {secret}"}}

    handler = _make_user_590_skillopt_handler({}, on_miner_request=fail_during_miner)
    try:
        with _LoopbackOpenAIServer(handler) as server:
            result = asyncio.run(
                run_skillopt(
                    _user_590_run_config(output, base_url=server.base_url),
                    _skillopt_app_config(base_url=server.base_url),
                    repo_path=sdk,
                )
            )
    finally:
        if fault == "learn_directory":
            for directory in runs.glob("skillopt-learn-*"):
                directory.chmod(0o700)

    reason = json.loads(result.summary_path.read_text(encoding="utf-8"))["abort_reason"]
    report = json.loads(Path(result.report.report_path).read_text(encoding="utf-8"))
    usage = result.usage["system_learning_internal"]
    assert result.method_status == "aborted_uncertain_state"
    assert report["run_status"] == "partial"
    assert report["completed_terminal_sessions"] == 0
    assert usage.calls == 1
    assert secret not in reason
    if fault == "session_and_result_files":
        assert "0001-pm2_590_s01.json.tmp" in reason
        assert "learn.json.tmp" in reason
        assert usage.total_tokens == 22
    else:
        assert "500" in reason and "miner outage" in reason
        assert "calls.jsonl" in reason
        assert usage.status == "unknown" and usage.missing_usage_calls == 1
        assert usage.total_tokens is None
        if fault == "call_log":
            (native_record,) = runs.glob("skillopt-learn-*/learn.json")
            assert json.loads(native_record.read_text(encoding="utf-8"))["error"] == reason
        else:
            assert "learn.json.tmp" in reason


def test_unreadable_native_failure_evidence_closes_with_partial_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark import interactive_external
    from examples.run_skillopt import run_skillopt

    sdk = _require_skillopt_repo()
    monkeypatch.setenv("EVAL_SO_KEY", "test-evidence-read")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    original_write = interactive_external.write_json
    locked_dirs: list[Path] = []

    def write_then_make_private(path: Path, data: dict[str, Any]) -> None:
        original_write(path, data)
        if path.name == "learn.json" and data.get("gate_action") == "miner_parse_failed":
            locked_dirs.append(path.parent)
            path.parent.chmod(0)

    monkeypatch.setattr(interactive_external, "write_json", write_then_make_private)
    handler = _make_user_590_skillopt_handler({}, miner_raw_reply="invalid response", miner_tokens=(14, 8))
    try:
        with _LoopbackOpenAIServer(handler) as server:
            result = asyncio.run(
                run_skillopt(
                    _user_590_run_config(tmp_path / "run", base_url=server.base_url),
                    _skillopt_app_config(base_url=server.base_url),
                    repo_path=sdk,
                )
            )
    finally:
        for directory in locked_dirs:
            directory.chmod(0o700)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    report = json.loads(Path(result.report.report_path).read_text(encoding="utf-8"))
    assert summary["method_status"] == "aborted_uncertain_state"
    assert "miner-parse-failed" in summary["abort_reason"]
    assert "PermissionError" in summary["abort_reason"]
    assert report["run_status"] == "partial"
    assert report["completed_terminal_sessions"] == 0
    assert result.usage["system_learning_internal"].total_tokens == 22
