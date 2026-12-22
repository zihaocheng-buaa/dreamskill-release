"""End-to-end tests for examples/run_dreamskill.py and examples/method_runner.py over real EvalEnv + loopback HTTP."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import pytest
import yaml

from dreamskill import AppConfig, load_config, read_run
from tests.eval import helpers as wire
from eval import ModelConfig, RunConfig
from tests.eval.helpers import REAL_DATASET_DIR
from tests.integration.learning_cases import create, decisions, review, selection, skip, task
from tests.runtime.local_openai import JsonResponse, RecordedHTTPRequest, chat_completion, local_openai_server
from tests.runtime.material import model_input

REPO_ROOT = Path(__file__).resolve().parent.parent


class _LoopbackOpenAIServer:
    """Adapt the example model handler to the shared loopback server."""

    def __init__(self, handler: Callable[[dict[str, Any]], dict[str, Any] | tuple[int, dict[str, Any]]]):
        self._handler = handler
        self._cm: Any = None
        self._base_url: str = ""
        self._raw_requests: list[RecordedHTTPRequest] = []

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def requests(self) -> list[dict[str, Any]]:
        return [entry.body for entry in self._raw_requests]

    def __enter__(self) -> "_LoopbackOpenAIServer":
        def respond(request):
            response = self._handler(request.body)
            if isinstance(response, tuple):
                status, body = response
                return JsonResponse(body=body, status=status)
            return JsonResponse(body=response)

        self._cm = local_openai_server(respond)
        self._base_url, self._raw_requests = self._cm.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._cm is not None:
            self._cm.__exit__(*args)


def _chat_completion(
    content: str | dict[str, Any],
    *,
    model: str = "test-model",
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
) -> dict[str, Any]:
    return chat_completion(
        content,
        model=model,
        usage={
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


def _write_dreamskill_config(tmp_path: Path, *, base_url: str, api_key_env: str = "EVAL_DS_KEY") -> tuple[Path, AppConfig]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "dreamskill_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "workspace": str(tmp_path / "global"),
                "defaults": {
                    "model": "ds-test-model", "base_url": base_url, "api_key_env": api_key_env,
                    "timeout_seconds": 30.0, "max_retries": 0, "max_repair_attempts": 0,
                },
                "roles": {"response_judge": {"model": "internal-judge"}},
                "verification": {"max_candidate_rounds": 1},
            }
        ),
        encoding="utf-8",
    )
    return cfg_path, load_config(cfg_path)


def _make_user_590_dreamskill_handler(records: dict[str, Any]):
    """Controlled HTTP model boundary driving real EvalEnv (sim+judge) and real DreamSkill (learn+use) on user 590."""
    records.setdefault("decision_payloads", [])
    records.setdefault("selection_payloads", [])
    records.setdefault("execution_payloads", [])
    records.setdefault("t01_marker", "TEMP_T01_DESK_MARKER_9482")

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        model = body["model"]
        rf = body.get("response_format")

        if rf is None and not wire.is_user_request(body):
            payload = model_input(body)
            records["execution_payloads"].append(payload)
            last_user = payload["messages"][-1]["content"]
            if "monitor lighting" in last_user.lower() and len(payload["messages"]) == 1:
                return _chat_completion(
                    "Extended close-up screen work can contribute to overall visual strain.",
                    model=model,
                    prompt_tokens=22,
                    completion_tokens=11,
                )
            if "monitor lighting" in last_user.lower() or "eye pressure" in last_user.lower():
                return _chat_completion(
                    "Your intermittent dull pressure behind the eyes during detailed work under certain monitor lighting "
                    "could reflect lighting glare or contrast rather than an established diagnosis, alongside overall strain.",
                    model=model,
                    prompt_tokens=24,
                    completion_tokens=12,
                )
            if "computer" in last_user.lower() or records["t01_marker"] in last_user:
                return _chat_completion(
                    "Try adjusting monitor glare and ambient desk lighting to match "
                    "screen brightness for your occasional dull eye pressure during fine-detail work, without assuming a "
                    "confirmed medical cause: 1) reduce overhead glare, 2) match room light, 3) test over one workday.",
                    model=model,
                    prompt_tokens=26,
                    completion_tokens=14,
                )
            if "weekend" in last_user.lower() or "indoors" in last_user.lower():
                return _chat_completion(
                    "Two relaxing indoor venue types: (1) local independent bookshops with a reading corner to browse "
                    "regional authors, and (2) small neighborhood art or history museums to explore local culture at your own pace.",
                    model=model,
                    prompt_tokens=25,
                    completion_tokens=13,
                )
            return _chat_completion(
                "For long detailed workstation sessions, adjust desk lighting contrast to ease glare without claiming a confirmed diagnosis.",
                model=model,
                prompt_tokens=18,
                completion_tokens=9,
            )

        schema_name = rf["json_schema"]["name"] if rf else None
        payload = body["messages"][1]["content"]
        if schema_name == "SessionJudgeOutput":
            payload = json.loads(payload)
        elif schema_name not in {"RubricCheckOutput", None}:
            payload = model_input(body)

        if schema_name == "RubricCheckOutput":
            turn = wire.turn_number(payload)
            cids = wire.rubric_ids(payload)
            first_user = wire.utterances(payload, "User")[0]
            if turn == 1 and "working on fine details" in wire.utterances(payload, "User")[0]:
                return _chat_completion(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "covered general strain", "status": "pass"},
                            {"item_id": "p1", "reason": "missed specific monitor lighting pressure context", "status": "fail"},
                        ],
                        "selected_item_id": "p1",
                        "rubric_feedback": "Ground the explanation in the dull pressure under certain monitor lighting.",
                    },
                    model=model,
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            if turn == 1 and "computer" in first_user.lower():
                return _chat_completion(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "missing quick verification step", "status": "fail"},
                            {"item_id": "p1", "reason": "addressed lighting pressure", "status": "pass"},
                        ],
                        "selected_item_id": "t1",
                        "rubric_feedback": "Add a brief concrete step using my existing desk lamp setup.",
                    },
                    model=model,
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            return _chat_completion(
                {
                    "item_checks": [{"item_id": cid, "reason": "pass", "status": "pass"} for cid in cids],
                    "selected_item_id": None,
                    "rubric_feedback": None,
                },
                model=model,
                prompt_tokens=20,
                completion_tokens=10,
            )

        if schema_name is None:
            if "desk lamp" in wire.reply_goal(payload).lower():
                return _chat_completion(
                    f"Could you add one step for my desk lamp? ({records['t01_marker']})",
                    model=model,
                    prompt_tokens=12,
                    completion_tokens=6,
                )
            return _chat_completion(
                "Could you ground that specifically in my dull eye pressure under certain monitor lighting?",
                model=model,
                prompt_tokens=12,
                completion_tokens=6,
            )

        if schema_name == "SessionJudgeOutput":
            records.setdefault("external_judge_models", []).append(model)
            cids = [c["item_id"] for c in payload["rubric"]]
            return _chat_completion(
                {"grades": [{"item_id": cid, "reason": "verified", "status": "pass"} for cid in cids]},
                model=model,
                prompt_tokens=30,
                completion_tokens=10,
            )

        if schema_name == "DecisionOutput":
            records["decision_payloads"].append(payload)
            session = payload["sessions"][0]
            user_msgs = [m for m in session["messages"] if m["role"] == "user"]
            return _chat_completion(
                decisions(create("Monitor lighting eye comfort", ref=user_msgs[0]["message_id"]) | {
                    "requirements": [
                        "When advising on computer or monitor setup, account for occasional dull pressure "
                        "behind the eyes under certain monitor lighting without asserting a diagnosis."
                    ],
                    "reason": "User reported intermittent dull eye pressure during fine-detail work under certain lighting.",
                }),
                model=model,
                prompt_tokens=40,
                completion_tokens=20,
            )

        if schema_name == "CandidateDraft":
            return _chat_completion(
                {
                    "description": "Use when advising on computer workstation setup or screen comfort for prolonged detail work.",
                    "content": (
                        "## Screen comfort\n- When the user asks for computer comfort or workstation adjustments, tailor the recommendation "
                        "to their occasional dull pressure behind the eyes under certain monitor lighting, without "
                        "presenting an unverified cause or medical diagnosis as certain."
                    ),
                },
                model=model,
                prompt_tokens=35,
                completion_tokens=15,
            )

        if schema_name == "SkillReview":
            return _chat_completion(review(), model=model)

        if schema_name == "ValidationTaskOutput":
            trial = task("Give one desk lighting adjustment for long detailed workstation sessions.") | {
                "task_checks": ["Suggest a lighting adjustment."],
                "preference_checks": ["Account for monitor lighting discomfort without diagnosing a cause."],
            }
            return _chat_completion(trial, model=model, prompt_tokens=30, completion_tokens=15)

        if schema_name == "SelectionReview":
            records["selection_payloads"].append(payload)
            skill_ids = [s["skill_id"] for s in payload["skill_catalog"]]
            user_text = " ".join(m["content"] for m in payload["task_input"] if m["role"] == "user").lower()
            is_computer_task = ("computer" in user_text) or ("workstation" in user_text) or ("desk lighting" in user_text)
            return _chat_completion(
                selection(skill_ids if is_computer_task else []),
                model=model,
                prompt_tokens=16,
                completion_tokens=8,
            )

        if schema_name == "JudgeOutput":
            records.setdefault("internal_judge_models", []).append(model)
            criteria = payload["task_checks"] + payload["preference_checks"]
            return _chat_completion(
                {
                    "criterion_results": [
                        {"criterion_id": c["criterion_id"], "score": 1, "reason": "Observed."}
                        for c in criteria
                    ],
                },
                model=model,
                prompt_tokens=18,
                completion_tokens=6,
            )

        raise AssertionError(f"Unexpected schema_name={schema_name!r}")

    return handler


def test_run_dreamskill_user_590_order_freeze_isolation_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """User 590 runs learning -> full transcript learn -> single freeze -> two isolated terminals via public EvalEnv."""
    from examples.run_dreamskill import run_dreamskill

    secret = "ds-slice1-secret-value"
    monkeypatch.setenv("EVAL_DS_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        out_dir = tmp_path / "run-dreamskill-590"
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(
                model="sim-model",
                base_url=server.base_url,
                api_key_env="EVAL_DS_KEY",
                max_retries=0,
            ),
            judge=ModelConfig(
                model="judge-model",
                base_url=server.base_url,
                api_key_env="EVAL_DS_KEY",
                max_retries=0,
            ),
            output_dir=out_dir,
            system_name="dreamskill",
        )
        result = asyncio.run(run_dreamskill(run_config, app_config))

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

    assert not (tmp_path / "global").exists()

    assert len(records["decision_payloads"]) == 1
    learned_session = records["decision_payloads"][0]["sessions"][0]
    assert [m["role"] for m in learned_session["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert learned_session["messages"][-1]["content"] == "Thanks, that works for me."

    user_traj_path = result.method_dir / "users" / "590" / "trajectory.json"
    assert user_traj_path.is_file()
    traj = json.loads(user_traj_path.read_text(encoding="utf-8"))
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
    assert event_names.count("freeze") == 1
    assert event_names.index("learning_exhausted") < event_names.index("freeze") < event_names.index("terminal_session_start")

    assert traj["initial_snapshot_version"] != traj["frozen_snapshot_version"]
    frozen_snapshot = json.loads((result.method_dir / "users" / "590" / "frozen_snapshot.json").read_text(encoding="utf-8"))
    assert frozen_snapshot["version"] == traj["frozen_snapshot_version"]
    learned_skill_ids = list(frozen_snapshot["data"]["snapshot"]["skills"].keys())
    assert len(learned_skill_ids) == 1

    assert len(traj["learning_records"]) == 1
    learn_rec = traj["learning_records"][0]
    assert learn_rec["session_id"] == "pm2:590:s01"
    assert learn_rec["status"] == "completed"
    assert learn_rec["published"] is True
    loaded_learn = read_run(learn_rec["native_run_dir"])
    assert loaded_learn.published is True
    assert loaded_learn.final_snapshot_id == traj["frozen_snapshot_version"]

    assert len(traj["terminal_sessions"]) == 2
    t01_rec, t02_rec = traj["terminal_sessions"]
    assert t01_rec["session_id"] == "pm2:590:t01"
    assert t02_rec["session_id"] == "pm2:590:t02"
    assert t01_rec["turns"] == 2
    assert t02_rec["turns"] == 1
    assert t01_rec["snapshot_versions"] == [traj["frozen_snapshot_version"], traj["frozen_snapshot_version"]]
    assert t02_rec["snapshot_versions"] == [traj["frozen_snapshot_version"]]
    assert t01_rec["initial_message_ids"] == ["pm2:590:t01:u0"]
    assert t02_rec["initial_message_ids"] == ["pm2:590:t02:u0"]
    for run_dir_str in [*t01_rec["native_run_dirs"], *t02_rec["native_run_dirs"]]:
        loaded_use = read_run(run_dir_str)
        assert loaded_use.status == "completed"
        assert loaded_use.snapshot_id == traj["frozen_snapshot_version"]

    assert len(records["selection_payloads"]) == 6
    assert set(records["external_judge_models"]) == {"judge-model"}
    assert set(records["internal_judge_models"]) == {"internal-judge"}
    t01_t1_sel, t01_t2_sel, t02_t1_sel = records["selection_payloads"][-3:]
    assert t01_t1_sel["skill_catalog"] == t02_t1_sel["skill_catalog"]
    assert t01_t1_sel["skill_catalog"] == t01_t2_sel["skill_catalog"]
    assert [m["role"] for m in t01_t1_sel["task_input"]] == ["user"]
    assert [m["role"] for m in t01_t2_sel["task_input"]] == ["user", "assistant", "user"]
    assert records["t01_marker"] in t01_t2_sel["task_input"][-1]["content"]
    assert [m["role"] for m in t02_t1_sel["task_input"]] == ["user"]
    assert records["t01_marker"] not in json.dumps(t02_t1_sel["task_input"])
    assert "monitor lighting" not in json.dumps(t02_t1_sel["task_input"]).lower()
    assert "computer" not in json.dumps(t02_t1_sel["task_input"]).lower()

    t01_t1_exec, t01_t2_exec, t02_t1_exec = records["execution_payloads"][-3:]
    learned_skills = [
        {key: skill[key] for key in ("name", "description", "content")}
        for skill in frozen_snapshot["data"]["skills"]
    ]
    assert t01_t1_exec["skills"] == learned_skills
    assert t01_t2_exec["skills"] == learned_skills
    assert t02_t1_exec["skills"] == []
    assert records["t01_marker"] not in json.dumps(t02_t1_exec)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["method_status"] == "completed"
    method_usage = summary["usage"]["method"]
    assert method_usage["system_learning_respond"]["status"] == "complete"
    assert method_usage["system_learning_internal"]["status"] == "complete"
    assert method_usage["system_learning_internal"]["calls"] == 13
    assert method_usage["system_learning_internal"]["total_tokens"] > 0
    assert method_usage["system_terminal_respond"]["status"] == "complete"
    assert method_usage["system_respond_total"] == result.report.usage.system_respond_total.model_dump(mode="json")
    assert (
        method_usage["system_total"]["total_tokens"]
        == method_usage["system_respond_total"]["total_tokens"]
        + method_usage["system_learning_internal"]["total_tokens"]
    )

    for artifact in (Path(result.report.report_path), result.summary_path, user_traj_path):
        assert secret not in artifact.read_text(encoding="utf-8")


def test_run_dreamskill_cli_subprocess_outside_cwd_and_preflight_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI works from outside repo cwd without PYTHONPATH, overrides config.yaml flags, and fails before output_dir on missing key."""
    script = REPO_ROOT / "examples" / "run_dreamskill.py"
    assert script.is_file()

    def _clean_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        for var in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "PYTHONPATH"):
            env.pop(var, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        if extra:
            env.update(extra)
        return env

    no_key_out = tmp_path / "cli-no-key-out"
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(REAL_DATASET_DIR),
            "--output",
            str(no_key_out),
            "--system-config",
            str(REPO_ROOT / "config.yaml"),
            "--user",
            "590",
            "--base-url",
            "http://127.0.0.1:9999/v1",
            "--api-key-env",
            "MISSING_DS_CLI_KEY",
            "--no-stream",
        ],
        cwd=str(tmp_path),
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1
    assert not no_key_out.exists()
    err_json = json.loads(bad_proc.stderr)
    assert err_json["status"] == "failed"
    assert "MISSING_DS_CLI_KEY" in err_json["error"]

    secret = "cli-dreamskill-secret-999"
    records: dict[str, Any] = {}
    out_dir = tmp_path / "cli-dreamskill-590"
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--dataset",
                str(REAL_DATASET_DIR),
                "--output",
                str(out_dir),
                "--system-config",
                str(REPO_ROOT / "config.yaml"),
                "--user",
                "590",
                "--max-turns",
                "3",
                "--model",
                "cli-ds-model",
                "--user-model",
                "cli-sim-model",
                "--judge-model",
                "cli-judge-model",
                "--base-url",
                server.base_url,
                "--api-key-env",
                "CLI_DS_TEST_KEY",
                "--max-retries",
                "0",
                "--max-repair-attempts",
                "0",
                "--no-stream",
            ],
            cwd=str(tmp_path),
            env=_clean_subprocess_env({"CLI_DS_TEST_KEY": secret}),
            capture_output=True,
            text=True,
            check=False,
        )

    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["system_name"] == "dreamskill"
    assert cli_summary["user_ids"] == ["590"]
    assert cli_summary["run_status"] == "completed"
    assert cli_summary["score_status"] == "completed"
    assert cli_summary["method_status"] == "completed"
    assert cli_summary["completed_learning_sessions"] == 1
    assert cli_summary["completed_terminal_sessions"] == 2
    assert cli_summary["usage"]["method"]["system_learning_internal"]["status"] == "complete"
    assert cli_summary["usage"]["method"]["system_learning_internal"]["calls"] == 13
    assert Path(cli_summary["report_path"]).is_file()
    assert Path(cli_summary["method_summary_path"]).is_file()
    assert secret not in proc.stdout
    assert secret not in Path(cli_summary["method_summary_path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("fault", ["unknown", "published", "snapshot_mismatch"])
def test_run_dreamskill_stops_on_uncertain_publication_state_and_preserves_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """The runner avoids terminal use when learning cannot certify a usable state."""
    from dreamskill.storage import library
    from dreamskill.storage.runs import RunArchive
    from examples.method_runner import exit_code_for_result
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-uncertain-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    replace = library.os.replace
    original_pointer = None

    def _fail_pointer_swap(source, target):
        nonlocal original_pointer
        if Path(source).name == Path(target).name == "current.json":
            original_pointer = Path(target).read_bytes()
            if fault == "unknown":
                Path(target).write_text("{corrupt", encoding="utf-8")
                raise OSError("simulated disk fault during atomic pointer swap")
        return replace(source, target)

    monkeypatch.setattr(library.os, "replace", _fail_pointer_swap)
    write_run = RunArchive.write_run

    def finish_run(archive, record):
        if record.kind == "learn" and record.status == "completed":
            if fault == "published":
                raise OSError("simulated final archive write failure after publication")
            if fault == "snapshot_mismatch":
                pointer = archive.run_dir.parents[1] / "libraries" / "personal" / "current.json"
                pointer.write_bytes(original_pointer)
        return write_run(archive, record)

    monkeypatch.setattr(RunArchive, "write_run", finish_run)

    records: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            output_dir=tmp_path / "run-uncertain-590",
            system_name="dreamskill",
        )
        result = asyncio.run(run_dreamskill(run_config, app_config))

    assert result.method_status == "aborted_uncertain_state"
    assert result.aborted_user_id == "590"
    assert result.abort_reason is not None
    expected_reason = {
        "unknown": "published=unknown",
        "published": "learning failed after publication",
        "snapshot_mismatch": "differs from actual",
    }
    assert expected_reason[fault] in result.abort_reason
    assert exit_code_for_result(result) == 1

    assert result.report.run_status == "partial"
    assert result.report.completed_learning_sessions == 1
    assert result.report.planned_terminal_sessions == 2
    assert result.report.completed_terminal_sessions == 0

    user_dir = result.method_dir / "users" / "590"
    assert not (user_dir / "frozen_snapshot.json").exists()
    traj = json.loads((user_dir / "trajectory.json").read_text(encoding="utf-8"))
    assert traj["status"] == "aborted_uncertain_state"
    assert traj["frozen"] is False
    assert traj["frozen_snapshot_version"] is None
    assert traj["state_uncertain"] is True
    assert traj["terminal_sessions"] == []
    event_names = [e["event"] for e in traj["events"]]
    assert "freeze" not in event_names
    assert "terminal_session_start" not in event_names
    assert event_names[-1] == "aborted_uncertain_state"

    assert len(traj["learning_records"]) == 1
    learn_rec = traj["learning_records"][0]
    assert learn_rec["usable"] is False
    assert learn_rec["published"] is (None if fault == "unknown" else True)
    assert learn_rec["native_run_dir"] is not None
    assert learn_rec["usage"]["status"] == "complete"
    assert learn_rec["usage"]["calls"] == 13
    assert result.usage["system_learning_internal"].calls == 13
    assert result.usage["system_terminal_respond"].calls == 0

    assert len(records["selection_payloads"]) == 3


def test_run_dreamskill_continues_when_decision_fails_with_verified_published_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Decision fails with HTTP 503 before publication (published=False, unchanged library), freeze & terminals proceed."""
    from examples.method_runner import exit_code_for_result
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-decision503-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    base_handler = _make_user_590_dreamskill_handler(records)

    def failing_decision_handler(body: dict[str, Any]):
        rf = body.get("response_format")
        if rf and rf["json_schema"]["name"] == "DecisionOutput":
            return 503, {"error": {"message": "synthetic decision stage outage"}}
        return base_handler(body)

    with _LoopbackOpenAIServer(failing_decision_handler) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            output_dir=tmp_path / "run-decision-503-590",
            system_name="dreamskill",
        )
        result = asyncio.run(run_dreamskill(run_config, app_config))

    assert result.report.run_status == "completed"
    assert result.report.completed_terminal_sessions == 2
    assert result.method_status == "completed_with_errors"
    assert result.aborted_user_id is None
    assert exit_code_for_result(result) == 1

    traj = json.loads((result.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
    assert traj["frozen"] is True
    assert traj["frozen_snapshot_version"] == traj["initial_snapshot_version"]
    assert traj["learning_records"][0]["status"] == "failed"
    assert traj["learning_records"][0]["usable"] is True
    assert traj["learning_records"][0]["published"] is False


def test_method_runner_default_stops_on_failed_learning_and_marks_missing_usage_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default verification for generic InteractiveSystem (e.g. AutoSkill/SkillOpt) stops on failed learning and marks missing usage unknown."""
    from benchmark.interactive_systems import LearnRecord, TokenUsage as BenchTokenUsage, TurnReply
    from benchmark.systems import Snapshot
    from examples.method_runner import run_interactive_method

    monkeypatch.setenv("EVAL_DS_KEY", "ds-generic-fail-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    called: list[str] = []

    class _FailingLearnSystem:
        def __init__(self) -> None:
            self._snap = Snapshot(version="v0", format="generic.test", data={"items": []})

        async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
            directory.mkdir(parents=True, exist_ok=False)
            called.append(f"start:{persona_id}")
            return self._snap

        async def respond(self, session_id: str, messages) -> TurnReply:
            called.append(f"respond:{session_id}")
            return TurnReply(
                session_id=session_id,
                response="Learning response grounded in monitor lighting eye pressure.",
                status="completed",
                snapshot=self._snap,
                usage=BenchTokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
            )

        async def learn_session(self, session_id: str, messages) -> LearnRecord:
            called.append(f"learn:{session_id}")
            return LearnRecord(
                session_id=session_id,
                before=self._snap,
                after=self._snap,
                status="failed",
                usage=BenchTokenUsage(calls=1, missing_usage_calls=1),
                error="synthetic external store write error",
            )

        async def freeze(self) -> Snapshot:
            called.append("freeze")
            return self._snap

    records: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            output_dir=tmp_path / "run-generic-fail",
            system_name="generic-test-method",
        )
        result = asyncio.run(run_interactive_method(run_config, system_factory=_FailingLearnSystem))

    assert result.method_status == "aborted_uncertain_state"
    assert result.report.run_status == "partial"
    assert result.report.completed_terminal_sessions == 0
    assert "freeze" not in called
    assert not any(c.startswith("respond:pm2:590:t") for c in called)

    learn_usage = result.usage["system_learning_internal"]
    assert learn_usage.status == "unknown"
    assert learn_usage.calls == 1
    assert learn_usage.missing_usage_calls == 1
    assert learn_usage.input_tokens is None
    assert learn_usage.output_tokens is None
    assert learn_usage.total_tokens is None


def test_run_dreamskill_multi_user_590_and_671_isolates_libraries_and_contexts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running user 590 followed by user 671 isolates personal libraries and contexts across users."""
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-multiuser-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    base_handler = _make_user_590_dreamskill_handler(records)

    def multi_user_handler(body: dict[str, Any]) -> dict[str, Any]:
        rf = body.get("response_format")
        if rf and rf["json_schema"]["name"] == "DecisionOutput":
            payload = model_input(body)
            first_msg = payload["sessions"][0]["messages"][0]["content"]
            if "Royal Festival Hall" in first_msg:
                records["decision_payloads"].append(payload)
                return _chat_completion(
                    decisions(skip()),
                    model=body["model"],
                    prompt_tokens=30,
                    completion_tokens=15,
                )
        if rf and rf["json_schema"]["name"] == "RubricCheckOutput":
            payload = wire.material(body)
            if "Royal Festival Hall" in wire.utterances(payload, "User")[0]:
                cids = wire.rubric_ids(payload)
                return _chat_completion(
                    {
                        "item_checks": [{"item_id": cid, "reason": "pass", "status": "pass"} for cid in cids],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    },
                    model=body["model"],
                    prompt_tokens=20,
                    completion_tokens=10,
                )
        return base_handler(body)

    with _LoopbackOpenAIServer(multi_user_handler) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590", "671"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            output_dir=tmp_path / "run-multi-590-671",
            system_name="dreamskill",
        )
        result = asyncio.run(run_dreamskill(run_config, app_config))

    assert result.report.run_status == "completed"
    assert result.report.score_status == "completed"
    assert result.method_status == "completed"
    assert result.report.user_ids == ("590", "671")
    assert result.report.planned_learning_sessions == 2
    assert result.report.completed_learning_sessions == 2
    assert result.report.planned_terminal_sessions == 4
    assert result.report.completed_terminal_sessions == 4

    snap_590_frozen = json.loads(
        (result.method_dir / "users" / "590" / "frozen_snapshot.json").read_text(encoding="utf-8")
    )
    snap_671_init = json.loads(
        (result.method_dir / "users" / "671" / "initial_snapshot.json").read_text(encoding="utf-8")
    )
    snap_671_frozen = json.loads(
        (result.method_dir / "users" / "671" / "frozen_snapshot.json").read_text(encoding="utf-8")
    )
    assert len(snap_590_frozen["data"]["snapshot"]["skills"]) == 1
    assert snap_671_init["data"]["snapshot"]["skills"] == {}
    assert snap_671_frozen["data"]["snapshot"]["skills"] == {}

    exec_671 = records["execution_payloads"][-3:]
    for payload in exec_671:
        assert payload["skills"] == []
        dumped = json.dumps(payload)
        assert records["t01_marker"] not in dumped
        assert "monitor lighting" not in dumped.lower()


def _build_zero_learning_dataset(target_dir: Path) -> Path:
    (target_dir / "public").mkdir(parents=True)
    (target_dir / "private" / "user_cards").mkdir(parents=True)
    (target_dir / "private" / "rubrics").mkdir(parents=True)
    orig_pub = json.loads((REAL_DATASET_DIR / "public" / "590.json").read_text(encoding="utf-8"))
    orig_cards = json.loads((REAL_DATASET_DIR / "private" / "user_cards" / "590.json").read_text(encoding="utf-8"))
    orig_acc = json.loads((REAL_DATASET_DIR / "private" / "rubrics" / "590.json").read_text(encoding="utf-8"))
    t02_pub = next(s for s in orig_pub["terminal_sessions"] if s["session_id"] == "pm2:590:t02")
    t02_card = next(c for c in orig_cards["user_cards"] if c["session_id"] == "pm2:590:t02")
    t02_acc = next(a for a in orig_acc["rubrics"] if a["session_id"] == "pm2:590:t02")
    t01_zero_pub = {**t02_pub, "session_id": "pm2:590:t01"}
    t01_zero_card = {**t02_card, "session_id": "pm2:590:t01"}
    t01_zero_acc = {**t02_acc, "session_id": "pm2:590:t01", "active_facts": []}
    t02_zero_acc = {**t02_acc, "active_facts": []}
    (target_dir / "public" / "590.json").write_text(
        json.dumps({"user_id": "590", "learning_sessions": [], "terminal_sessions": [t01_zero_pub, t02_pub]}, indent=2),
        encoding="utf-8",
    )
    (target_dir / "private" / "user_cards" / "590.json").write_text(
        json.dumps({"user_id": "590", "user_cards": [t01_zero_card, t02_card]}, indent=2),
        encoding="utf-8",
    )
    (target_dir / "private" / "rubrics" / "590.json").write_text(
        json.dumps({"user_id": "590", "rubrics": [t01_zero_acc, t02_zero_acc]}, indent=2),
        encoding="utf-8",
    )
    return target_dir


def test_run_dreamskill_zero_learning_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero learning sessions still runs reset -> learning_exhausted -> freeze -> isolated terminals."""
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-zero-learning-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    zero_ds = _build_zero_learning_dataset(tmp_path / "zero_learning_dataset")
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        zero_result = asyncio.run(
            run_dreamskill(
                RunConfig(
                    dataset_dir=zero_ds,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-zero-learning",
                    system_name="dreamskill",
                ),
                app_config,
            )
        )

    assert zero_result.report.run_status == "completed"
    assert zero_result.method_status == "completed"
    assert zero_result.report.planned_learning_sessions == 0
    assert zero_result.report.completed_terminal_sessions == 2
    zero_traj = json.loads((zero_result.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
    assert [e["event"] for e in zero_traj["events"]] == [
        "reset",
        "learning_exhausted",
        "freeze",
        "terminal_session_start",
        "terminal_session_end",
        "terminal_session_start",
        "terminal_session_end",
    ]
    assert zero_traj["learning_records"] == []
    assert zero_traj["frozen_snapshot_version"] == zero_traj["initial_snapshot_version"]


def test_method_runner_aborts_on_post_freeze_snapshot_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-freeze snapshot drift during t01 stops immediately and never opens t02."""
    from benchmark.interactive_systems import LearnRecord, TokenUsage as BenchTokenUsage, TurnReply
    from benchmark.systems import Snapshot
    from examples.method_runner import run_interactive_method

    monkeypatch.setenv("EVAL_DS_KEY", "ds-drift-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    zero_ds = _build_zero_learning_dataset(tmp_path / "drift_dataset")
    opened_sessions: list[str] = []

    class _DriftingTerminalSystem:
        def __init__(self) -> None:
            self._v0 = Snapshot(version="v0", format="drift.test", data={})
            self._v1 = Snapshot(version="v1-mutated", format="drift.test", data={"leaked": True})

        async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
            directory.mkdir(parents=True, exist_ok=False)
            return self._v0

        async def respond(self, session_id: str, messages) -> TurnReply:
            opened_sessions.append(session_id)
            snap = self._v1 if session_id == "pm2:590:t01" else self._v0
            return TurnReply(
                session_id=session_id,
                response="Mutated reply",
                status="completed",
                snapshot=snap,
                usage=BenchTokenUsage(input_tokens=5, output_tokens=5, total_tokens=10, calls=1),
            )

        async def learn_session(self, session_id: str, messages) -> LearnRecord:
            return LearnRecord(
                session_id=session_id,
                before=self._v0,
                after=self._v0,
                status="skipped",
                usage=BenchTokenUsage(),
            )

        async def freeze(self) -> Snapshot:
            return self._v0

    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        drift_result = asyncio.run(
            run_interactive_method(
                RunConfig(
                    dataset_dir=zero_ds,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-drift-abort",
                    system_name="drift-test",
                ),
                system_factory=_DriftingTerminalSystem,
            )
        )

    assert drift_result.method_status == "aborted_uncertain_state"
    assert drift_result.report.run_status == "partial"
    assert "drifted" in (drift_result.abort_reason or "")
    assert opened_sessions == ["pm2:590:t01"]
    assert drift_result.report.completed_terminal_sessions == 0


def test_run_dreamskill_uses_native_result_when_archive_is_later_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native result and verified formal snapshot suffice when the learning archive is later unreadable."""
    from benchmark.interactive_systems import DreamSkillSystem
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-bad-utf8-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    orig_learn_session = DreamSkillSystem.learn_session

    async def _corrupt_run_json_utf8(self: DreamSkillSystem, session_id: str, messages):
        rec = await orig_learn_session(self, session_id, messages)
        assert rec.native_run_dir is not None
        (Path(rec.native_run_dir) / "run.json").write_bytes(b"\xff")
        return rec

    monkeypatch.setattr(DreamSkillSystem, "learn_session", _corrupt_run_json_utf8)

    records: dict[str, Any] = {}
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        _, app_config = _write_dreamskill_config(tmp_path / "cfg", base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        result = asyncio.run(
            run_dreamskill(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-invalid-utf8",
                    system_name="dreamskill",
                ),
                app_config,
            )
        )

    assert result.method_status == "completed"
    assert result.report.run_status == "completed"
    assert result.report.completed_terminal_sessions == 2
    assert result.usage["system_learning_internal"].calls == 13
    traj = json.loads((result.method_dir / "users" / "590" / "trajectory.json").read_text())
    rec = traj["learning_records"][0]
    assert rec["usable"] and rec["published"]
    assert traj["frozen_snapshot_version"] == rec["after_snapshot_version"]
    with pytest.raises(ValueError):
        read_run(rec["native_run_dir"])


def test_turn2_readonly_retrieval_failure_preserves_turn1_score_and_continues_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn-2 read-only retrieval exception in DreamSkill submits AssistantReply.failed, keeps Turn-1 blind score, and runs t02."""
    from examples.method_runner import exit_code_for_result
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-turn2-retrieval-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    base_handler = _make_user_590_dreamskill_handler(records)

    def fail_terminal_selection(body):
        fmt = body.get("response_format")
        if fmt and fmt["json_schema"]["name"] == "SelectionReview" and records["t01_marker"] in str(body):
            return 503, {"error": {"message": "read-only selector unavailable"}}
        return base_handler(body)

    with _LoopbackOpenAIServer(fail_terminal_selection) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        run_config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
            output_dir=tmp_path / "run-ds-turn2-retrieval",
            system_name="dreamskill",
        )
        result = asyncio.run(run_dreamskill(run_config, app_config))

    assert result.method_status == "completed_with_errors"
    assert result.aborted_user_id is None
    assert result.report.run_status == "completed_with_errors"
    assert result.report.score_status == "completed"
    assert result.report.completed_learning_sessions == 1
    assert result.report.completed_terminal_sessions == 2
    assert exit_code_for_result(result) == 1

    assert result.report.terminal.scored == 2
    assert result.report.terminal.turn1_scored == 2
    assert result.report.terminal.system_error == 1
    assert result.report.terminal.passed == 1
    assert result.report.terminal.turn1_micro_rate == pytest.approx(1.0)
    assert result.report.terminal.turn1_macro_rate == pytest.approx(1.0)
    assert result.report.terminal.avg_turns == pytest.approx(2.5)

    score_files = sorted((Path(result.report.report_dir) / "scores").glob("*.json"))
    scores_by_sid = {json.loads(p.read_text(encoding="utf-8"))["session_id"]: json.loads(p.read_text(encoding="utf-8")) for p in score_files}
    t01_score = scores_by_sid["pm2:590:t01"]
    t02_score = scores_by_sid["pm2:590:t02"]
    assert t01_score["stop_reason"] == "system_error"
    assert t01_score["outcome"] == "system_error"
    assert t01_score["turns"] == 1
    assert t01_score["turn1_all_passed"] is True
    assert t01_score["turn1_passed_items"] == 2
    assert t01_score["turn1_applicable_items"] == 2
    assert t01_score["penalized_turns"] == 4
    assert t02_score["outcome"] == "passed"
    assert t02_score["turn1_all_passed"] is True
    assert t02_score["penalized_turns"] == 1

    traj = json.loads((result.method_dir / "users" / "590" / "trajectory.json").read_text(encoding="utf-8"))
    assert len(traj["terminal_sessions"]) == 2
    assert traj["terminal_sessions"][0]["turn_statuses"] == ["completed", "failed"]
    assert traj["terminal_sessions"][0]["snapshot_versions"] == [traj["frozen_snapshot_version"], traj["frozen_snapshot_version"]]
    assert traj["terminal_sessions"][1]["snapshot_versions"] == [traj["frozen_snapshot_version"]]
    assert records["t01_marker"] not in json.dumps(records["execution_payloads"][-1])

    term_usage = result.usage["system_terminal_respond"]
    assert term_usage.status == "partial"
    assert term_usage.calls == 5
    assert term_usage.missing_usage_calls == 1
    assert result.usage["system_respond_total"] == result.report.usage.system_respond_total


def test_autoskill_turn2_readonly_retrieval_failure_preserves_turn1_score_and_counts_exact_http_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AutoSkill SDK search read error on t01 Turn 2 keeps Turn-1 blind score, isolates t02, and reports exact 2 HTTP calls."""
    autoskill_repo = Path(os.environ.get("AUTOSKILL_REPO", Path.home() / "codebase" / "AutoSkill"))
    if not (autoskill_repo / "autoskill").is_dir():
        pytest.skip(f"AutoSkill checkout not available at {autoskill_repo}")

    from benchmark.interactive_external import AutoSkillSystem
    from examples.method_runner import run_interactive_method

    monkeypatch.setenv("EVAL_DS_KEY", "ds-autoskill-turn2-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    as_records: dict[str, Any] = {}
    base_handler = _make_user_590_dreamskill_handler(as_records)
    public_plan = json.loads((REAL_DATASET_DIR / "public" / "590.json").read_text(encoding="utf-8"))
    terminal_prompts = [session["initial_prompt"] for session in public_plan["terminal_sessions"]]
    terminal_requests: list[str] = []
    terminal_payloads: list[list[dict[str, Any]]] = []

    def _autoskill_handler(body: dict[str, Any]) -> dict[str, Any]:
        if body.get("response_format") is None and not wire.is_user_request(body):
            opening = next((m["content"] for m in body["messages"] if m["role"] == "user"), None)
            if opening in terminal_prompts:
                terminal_requests.append(opening)
                terminal_payloads.append(body["messages"])
            text = " ".join(m["content"] for m in body["messages"]).lower()
            if "extract" in text or "skill" in text and "json" in text:
                return _chat_completion("[]", model=body["model"], prompt_tokens=15, completion_tokens=5)
            return _chat_completion(
                "Adjust desk lighting glare for intermittent dull eye pressure without claiming a diagnosis.",
                model=body["model"],
                prompt_tokens=20,
                completion_tokens=10,
            )
        return base_handler(body)

    search_errors = 0
    with _LoopbackOpenAIServer(_autoskill_handler) as server:
        _, as_app_config = _write_dreamskill_config(tmp_path / "as_cfg", base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        AutoSkillSystem(as_app_config, repo_path=autoskill_repo)
        from autoskill.client import AutoSkill

        orig_search = AutoSkill.search

        def _fail_sdk_search_on_t01_turn2(self_sdk, query: str, *args: Any, **kwargs: Any):
            nonlocal search_errors
            if as_records["t01_marker"] in query:
                search_errors += 1
                raise OSError("simulated AutoSkill local index read error on t01 turn 2")
            return orig_search(self_sdk, query, *args, **kwargs)

        monkeypatch.setattr(AutoSkill, "search", _fail_sdk_search_on_t01_turn2)

        as_result = asyncio.run(
            run_interactive_method(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-as-turn2-retrieval",
                    system_name="autoskill",
                ),
                system_factory=lambda: AutoSkillSystem(as_app_config, repo_path=autoskill_repo),
                secret_env_vars=("EVAL_DS_KEY",),
            )
        )

    assert search_errors == 1
    assert as_result.method_status == "completed_with_errors"
    assert as_result.aborted_user_id is None
    assert as_result.report.run_status == "completed_with_errors"
    assert as_result.report.completed_terminal_sessions == 2
    assert as_result.report.terminal.turn1_scored == 2
    assert as_result.report.terminal.system_error == 1
    assert as_result.report.terminal.passed == 1
    assert as_result.report.terminal.turn1_macro_rate == pytest.approx(1.0)
    assert as_result.report.terminal.avg_turns == pytest.approx(2.5)

    assert terminal_requests == terminal_prompts
    assert len(terminal_requests) == 2
    assert as_records["t01_marker"] not in json.dumps(terminal_payloads[-1])
    as_term_usage = as_result.usage["system_terminal_respond"]
    assert as_term_usage.calls == 2
    assert as_term_usage.status == "complete"
    assert as_term_usage.missing_usage_calls == 0
    assert as_term_usage.total_tokens == 60
    assert as_result.report.usage.system_terminal_respond == as_term_usage


def test_respond_local_io_and_unverifiable_state_abort_without_marking_model_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local OSError in respond() and unverifiable state abort cleanly without submitting AssistantReply.failed."""
    from benchmark.interactive_systems import LearnRecord, TokenUsage as BenchTokenUsage, TurnReply
    from benchmark.systems import Snapshot
    from examples.method_runner import run_interactive_method
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-local-io-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    from dreamskill.storage.runs import RunArchive

    orig_write_run = RunArchive.write_run
    records: dict[str, Any] = {}
    t01_result_writes = 0

    def fail_final_use_write(archive, record):
        nonlocal t01_result_writes
        if record.kind == "use" and record.status == "completed" and any(
            records["t01_marker"] in m.content for m in record.input_messages
        ):
            t01_result_writes += 1
            raise OSError("simulated ENOSPC writing run.json")
        return orig_write_run(archive, record)

    monkeypatch.setattr(RunArchive, "write_run", fail_final_use_write)

    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler(records)) as server:
        _, app_config = _write_dreamskill_config(tmp_path / "io_cfg", base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        io_result = asyncio.run(
            run_dreamskill(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-ds-local-io",
                    system_name="dreamskill",
                ),
                app_config,
            )
        )

    assert t01_result_writes == 1
    assert io_result.method_status == "aborted_uncertain_state"
    assert io_result.report.run_status == "partial"
    assert io_result.report.completed_terminal_sessions == 0
    assert io_result.report.terminal.system_error == 0
    assert "ENOSPC" in (io_result.abort_reason or "")
    assert io_result.usage["system_terminal_respond"].status == "complete"
    assert io_result.usage["system_terminal_respond"].calls == 4
    assert io_result.usage["system_terminal_respond"].total_tokens == (24 + 40) * 2

    monkeypatch.setattr(RunArchive, "write_run", orig_write_run)
    opened: list[str] = []

    class _OpaqueUnverifiableSystem:
        def __init__(self) -> None:
            self._snap = Snapshot(version="v0", format="opaque.test", data={})
            self._t01_calls = 0

        async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
            directory.mkdir(parents=True, exist_ok=False)
            return self._snap

        async def respond(self, session_id: str, messages) -> TurnReply:
            opened.append(session_id)
            if session_id == "pm2:590:t01":
                self._t01_calls += 1
                if self._t01_calls == 2:
                    raise RuntimeError("opaque failure on turn 2")
            return TurnReply(
                session_id=session_id,
                response="Ground in monitor lighting eye pressure and workstation adjustment.",
                status="completed",
                snapshot=self._snap,
                usage=BenchTokenUsage(input_tokens=20, output_tokens=10, total_tokens=30, calls=1),
            )

        async def learn_session(self, session_id: str, messages) -> LearnRecord:
            return LearnRecord(session_id=session_id, before=self._snap, after=self._snap, status="skipped", usage=BenchTokenUsage())

        async def freeze(self) -> Snapshot:
            return self._snap

    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        opaque_result = asyncio.run(
            run_interactive_method(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-opaque-unverifiable",
                    system_name="opaque-test",
                ),
                system_factory=_OpaqueUnverifiableSystem,
            )
        )

    assert opaque_result.method_status == "aborted_uncertain_state"
    assert opaque_result.report.run_status == "partial"
    assert opaque_result.report.completed_terminal_sessions == 0
    assert "pm2:590:t02" not in opened
    assert opaque_result.usage["system_terminal_respond"].status == "partial"
    assert opaque_result.usage["system_terminal_respond"].calls == 2
    assert opaque_result.usage["system_terminal_respond"].missing_usage_calls == 1
    assert opaque_result.usage["system_terminal_respond"].total_tokens == 30


def test_method_runner_closes_env_once_on_cancel_step_and_write_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during respond, step failure, or artifact write errors seal EvalEnv once and preserve original error."""
    from benchmark.interactive_systems import LearnRecord, TokenUsage as BenchTokenUsage, TurnReply
    from benchmark.systems import Snapshot
    from eval import EvalEnv, EvalTurnError
    from examples import method_runner
    from examples.method_runner import run_interactive_method

    monkeypatch.setenv("EVAL_DS_KEY", "ds-cleanup-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    zero_ds = _build_zero_learning_dataset(tmp_path / "cleanup_dataset")
    orig_close = EvalEnv.close
    close_calls = 0

    async def _counting_close(self: EvalEnv):
        nonlocal close_calls
        close_calls += 1
        return await orig_close(self)

    monkeypatch.setattr(EvalEnv, "close", _counting_close)

    entered_respond = asyncio.Event()

    class _BlockingRespondSystem:
        def __init__(self) -> None:
            self._snap = Snapshot(version="v0", format="cancel.test", data={})

        async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
            directory.mkdir(parents=True, exist_ok=False)
            return self._snap

        async def respond(self, session_id: str, messages) -> TurnReply:
            entered_respond.set()
            await asyncio.Future()
            raise AssertionError("unreachable")

        async def learn_session(self, session_id: str, messages) -> LearnRecord:
            return LearnRecord(session_id=session_id, before=self._snap, after=self._snap, status="skipped", usage=BenchTokenUsage())

        async def freeze(self) -> Snapshot:
            return self._snap

    async def _run_cancel_case(base_url: str, out_dir: Path) -> None:
        task = asyncio.create_task(
            run_interactive_method(
                RunConfig(
                    dataset_dir=zero_ds,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=out_dir,
                    system_name="cancel-test",
                ),
                system_factory=_BlockingRespondSystem,
            )
        )
        await entered_respond.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    close_calls = 0
    cancel_out = tmp_path / "run-cancel"
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        asyncio.run(_run_cancel_case(server.base_url, cancel_out))

    assert close_calls == 1
    cancel_manifest = json.loads((cancel_out / "run.json").read_text(encoding="utf-8"))
    assert cancel_manifest["run_status"] == "partial"
    assert cancel_manifest["closed_at"] is not None

    class _FastSystem:
        def __init__(self) -> None:
            self._snap = Snapshot(version="v0", format="fast.test", data={})

        async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
            directory.mkdir(parents=True, exist_ok=False)
            return self._snap

        async def respond(self, session_id: str, messages) -> TurnReply:
            return TurnReply(
                session_id=session_id,
                response="Two quiet indoor venues: bookshops and local museums.",
                status="completed",
                snapshot=self._snap,
                usage=BenchTokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
            )

        async def learn_session(self, session_id: str, messages) -> LearnRecord:
            return LearnRecord(session_id=session_id, before=self._snap, after=self._snap, status="skipped", usage=BenchTokenUsage())

        async def freeze(self) -> Snapshot:
            return self._snap

    orig_step = EvalEnv.step
    step_calls = 0

    async def _failing_step(self: EvalEnv, turn, reply):
        nonlocal step_calls
        step_calls += 1
        raise EvalTurnError("synthetic step rejection")

    monkeypatch.setattr(EvalEnv, "step", _failing_step)
    close_calls = 0
    step_out = tmp_path / "run-step-err"
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        with pytest.raises(EvalTurnError, match="synthetic step rejection"):
            asyncio.run(
                run_interactive_method(
                    RunConfig(
                        dataset_dir=zero_ds,
                        level=1,
                        user_ids=["590"],
                        max_turns=3,
                        simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        output_dir=step_out,
                        system_name="step-err-test",
                    ),
                    system_factory=_FastSystem,
                )
            )
    monkeypatch.setattr(EvalEnv, "step", orig_step)

    assert step_calls == 1
    assert close_calls == 1
    assert json.loads((step_out / "run.json").read_text(encoding="utf-8"))["run_status"] == "partial"

    orig_runner_write = method_runner.write_json

    def _fail_trajectory_write(path: Path, value, *, secrets=()):
        if path.name == "trajectory.json":
            raise OSError("synthetic trajectory disk error")
        return orig_runner_write(path, value, secrets=secrets)

    monkeypatch.setattr(method_runner, "write_json", _fail_trajectory_write)
    close_calls = 0
    traj_out = tmp_path / "run-traj-err"
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        with pytest.raises(OSError, match="synthetic trajectory disk error"):
            asyncio.run(
                run_interactive_method(
                    RunConfig(
                        dataset_dir=zero_ds,
                        level=1,
                        user_ids=["590"],
                        max_turns=3,
                        simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        output_dir=traj_out,
                        system_name="traj-err-test",
                    ),
                    system_factory=_FastSystem,
                )
            )
    monkeypatch.setattr(method_runner, "write_json", orig_runner_write)

    assert close_calls == 1
    assert json.loads((traj_out / "run.json").read_text(encoding="utf-8"))["run_status"] == "completed"

    def _fail_summary_write(path: Path, value, *, secrets=()):
        if path.name == "summary.json":
            raise OSError("synthetic summary disk error")
        return orig_runner_write(path, value, secrets=secrets)

    monkeypatch.setattr(method_runner, "write_json", _fail_summary_write)
    close_calls = 0
    summary_out = tmp_path / "run-summary-err"
    with _LoopbackOpenAIServer(_make_user_590_dreamskill_handler({})) as server:
        with pytest.raises(OSError, match="synthetic summary disk error"):
            asyncio.run(
                run_interactive_method(
                    RunConfig(
                        dataset_dir=zero_ds,
                        level=1,
                        user_ids=["590"],
                        max_turns=3,
                        simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                        output_dir=summary_out,
                        system_name="summary-err-test",
                    ),
                    system_factory=_FastSystem,
                )
            )
        judge_reqs = [
            req
            for req in server.requests
            if isinstance(req.get("response_format"), dict)
            and req["response_format"]["json_schema"]["name"] == "SessionJudgeOutput"
        ]
    monkeypatch.setattr(method_runner, "write_json", orig_runner_write)

    assert close_calls == 1
    assert len(judge_reqs) == 2


def test_simulator_error_only_keeps_method_status_completed_and_reports_env_fault_separately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only the simulated user fails, method_status stays 'completed' while EvalReport reports the env fault."""
    from examples.method_runner import exit_code_for_result
    from examples.run_dreamskill import run_dreamskill

    monkeypatch.setenv("EVAL_DS_KEY", "ds-sim-err-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    base_handler = _make_user_590_dreamskill_handler({})

    def _sim_fails_on_t01(body: dict[str, Any]):
        rf = body.get("response_format")
        if rf and rf["json_schema"]["name"] == "RubricCheckOutput":
            payload = wire.material(body)
            if "computer" in wire.utterances(payload, "User")[0].lower():
                return 503, {"error": {"message": "synthetic simulator outage on t01"}}
        return base_handler(body)

    with _LoopbackOpenAIServer(_sim_fails_on_t01) as server:
        _, app_config = _write_dreamskill_config(tmp_path, base_url=server.base_url, api_key_env="EVAL_DS_KEY")
        result = asyncio.run(
            run_dreamskill(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_DS_KEY", max_retries=0),
                    output_dir=tmp_path / "run-sim-error-only",
                    system_name="dreamskill",
                ),
                app_config,
            )
        )

    assert result.method_status == "completed"
    assert result.users["590"]["status"] == "completed"
    assert result.aborted_user_id is None
    assert result.report.run_status == "completed_with_errors"
    assert result.report.score_status == "completed_with_errors"
    assert result.report.completed_terminal_sessions == 2
    assert result.report.terminal.unscorable == 1
    assert result.report.terminal.passed == 1
    assert result.report.terminal.system_error == 0
    assert exit_code_for_result(result) == 1

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["method_status"] == "completed"
    assert summary["run_status"] == "completed_with_errors"
    assert summary["score_status"] == "completed_with_errors"


def test_method_runner_requires_installed_eval_without_src_sys_path_fallback(tmp_path: Path) -> None:
    """method_runner and noskill do not inject src/ onto sys.path and fail cleanly when the root project is uninstalled."""
    import venv

    repo_root_str = str(REPO_ROOT.resolve())

    delta_probe = (
        "import importlib.util, json, pathlib, sys; "
        "before = {str(pathlib.Path(p).resolve()) for p in sys.path if p}; "
        f"spec = importlib.util.spec_from_file_location('method_runner_probe', {str(REPO_ROOT / 'examples' / 'method_runner.py')!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod); "
        "after = {str(pathlib.Path(p).resolve()) for p in sys.path if p}; "
        "print(json.dumps(sorted(after - before)))"
    )
    delta_proc = subprocess.run(
        [sys.executable, "-I", "-c", delta_probe],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert delta_proc.returncode == 0, delta_proc.stderr
    assert json.loads(delta_proc.stdout) == [repo_root_str]

    venv_dir = tmp_path / "venv-missing-project"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
    venv_python = venv_dir / "bin" / "python"
    sp_proc = subprocess.run(
        [str(venv_python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True,
        text=True,
        check=True,
    )
    venv_sp = Path(sp_proc.stdout.strip())
    seen_dirs: set[Path] = set()
    for raw_path in sys.path:
        if not raw_path:
            continue
        sdir = Path(raw_path).resolve()
        if sdir in seen_dirs or not sdir.is_dir() or sdir.name not in {"site-packages", "dist-packages"}:
            continue
        seen_dirs.add(sdir)
        for entry in sorted(sdir.iterdir()):
            name = entry.name
            if (
                name == "__pycache__"
                or name.endswith(".pth")
                or name.startswith(("_editable_", "__editable__", "_uv_"))
                or name in {"eval", "dreamskill"}
                or (name.startswith(("eval-", "dreamskill-")) and name.endswith(".dist-info"))
            ):
                continue
            target = venv_sp / name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(entry)

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for script_rel, expected_missing in (
        ("examples/run_dreamskill.py", "dreamskill"),
        ("examples/noskill.py", "eval"),
    ):
        cli_proc = subprocess.run(
            [str(venv_python), "-I", str(REPO_ROOT / script_rel), "--help"],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_proc.returncode != 0, f"expected CLI failure for {script_rel}:\n{cli_proc.stdout}"
        assert f"No module named '{expected_missing}'" in cli_proc.stderr
