"""End-to-end tests for examples/run_autoskill.py over real EvalEnv, real AutoSkill SDK, and LocalOpenAIServer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
from external_repos import autoskill_repo  # noqa: F401
from dreamskill import AppConfig
from tests.eval import helpers as wire
from eval import ModelConfig, RunConfig
from tests.eval.helpers import REAL_DATASET_DIR, LocalOpenAIServer, chat_completion, clean_subprocess_env

REPO_ROOT = Path(__file__).resolve().parent.parent

T01_TEMP_MARKER = "TEMP_T01_DESK_MARKER_9482"
LEARNED_SKILL_NAME = "computer-monitor-lighting-comfort"


def _run_user_590(base_url: str, output_dir: Path, autoskill_repo: Path):
    from examples.run_autoskill import run_autoskill

    app_config = AppConfig.model_validate({"defaults": {
        "model": "as-test-model", "api_key_env": "EVAL_AS_KEY",
        "base_url": base_url, "timeout_seconds": 30.0, "max_retries": 0,
    }})
    simulator = ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_AS_KEY", max_retries=0)
    config = RunConfig(
        dataset_dir=REAL_DATASET_DIR,
        level=1,
        user_ids=["590"],
        max_turns=3,
        simulator=simulator,
        judge=simulator.model_copy(update={"model": "judge-model"}),
        output_dir=output_dir,
        system_name="autoskill",
    )
    return asyncio.run(run_autoskill(config, app_config, repo_path=autoskill_repo))


def _make_user_590_autoskill_handler(
    records: dict[str, Any],
    *,
    extract_usage: tuple[int, int] | None = (40, 30),
    extract_error: tuple[int, dict[str, Any]] | None = None,
    t01_respond_error: tuple[int, dict[str, Any]] | dict[str, Any] | None = None,
):
    """Controlled HTTP model boundary driving real EvalEnv (sim+judge) and real AutoSkill SDK on user 590."""
    records.setdefault("extract_payloads", [])
    records.setdefault("maintainer_requests", [])
    records.setdefault("respond_requests", [])
    records.setdefault("t01_marker", T01_TEMP_MARKER)

    def handler(body: dict[str, Any]) -> dict[str, Any] | tuple[int, dict[str, Any]]:
        model = body["model"]
        rf = body.get("response_format")

        if rf is not None or wire.is_user_request(body):
            schema_name = wire.schema_name(body)
            payload = wire.material(body)

            if schema_name == "RubricCheckOutput":
                turn = wire.turn_number(payload)
                cids = wire.rubric_ids(payload)
                first_user = wire.utterances(payload, "User")[0]
                if turn == 1 and "working on fine details" in wire.utterances(payload, "User")[0]:
                    return chat_completion(
                        json.dumps(
                            {
                                "item_checks": [
                                    {"item_id": "t1", "reason": "covered general strain", "status": "pass"},
                                    {
                                        "item_id": "p1",
                                        "reason": "missed specific monitor lighting pressure context",
                                        "status": "fail",
                                    },
                                ],
                                "selected_item_id": "p1",
                                "rubric_feedback": "Ground the explanation in the dull pressure under certain monitor lighting.",
                            }
                        ),
                        model=model,
                        prompt_tokens=20,
                        completion_tokens=10,
                    )
                if turn == 1 and "computer" in first_user.lower():
                    return chat_completion(
                        json.dumps(
                            {
                                "item_checks": [
                                    {"item_id": "t1", "reason": "missing quick desk lamp step", "status": "fail"},
                                    {"item_id": "p1", "reason": "addressed lighting pressure", "status": "pass"},
                                ],
                                "selected_item_id": "t1",
                                "rubric_feedback": "Add a brief concrete step using my existing desk lamp setup.",
                            }
                        ),
                        model=model,
                        prompt_tokens=20,
                        completion_tokens=10,
                    )
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [{"item_id": cid, "reason": "pass", "status": "pass"} for cid in cids],
                            "selected_item_id": None,
                            "rubric_feedback": None,
                        }
                    ),
                    model=model,
                    prompt_tokens=20,
                    completion_tokens=10,
                )

            if schema_name is None:
                if "desk lamp" in wire.reply_goal(payload).lower():
                    return chat_completion(
                        f"Could you add one step for my desk lamp? ({records['t01_marker']})",
                        model=model,
                        prompt_tokens=12,
                        completion_tokens=6,
                    )
                return chat_completion(
                    "Could you ground that specifically in my dull eye pressure under certain monitor lighting?",
                    model=model,
                    prompt_tokens=12,
                    completion_tokens=6,
                )

            if schema_name == "SessionJudgeOutput":
                cids = wire.rubric_ids(payload)
                return chat_completion(
                    json.dumps(
                        {"grades": [{"item_id": cid, "reason": "verified", "status": "pass"} for cid in cids]}
                    ),
                    model=model,
                    prompt_tokens=30,
                    completion_tokens=10,
                )

            raise AssertionError(f"Unexpected schema_name={schema_name!r}")

        messages = body.get("messages", [])
        sys_text = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""

        if "AutoSkill's Skill Extractor" in sys_text:
            records["extract_payloads"].append(json.loads(messages[-1]["content"]))
            if extract_error is not None:
                return extract_error
            extracted = {
                "skills": [
                    {
                        "name": LEARNED_SKILL_NAME,
                        "description": (
                            "Practical computer setup and monitor lighting adjustment for staying comfortable "
                            "during prolonged screen work with occasional dull eye pressure."
                        ),
                        "prompt": (
                            "# Goal\nRecommend one practical adjustment for staying comfortable at the computer.\n\n"
                            "# Constraints & Style\n"
                            "- Tailor the adjustment to the user's occasional dull pressure behind the eyes under certain monitor lighting.\n"
                            "- Avoid claiming an established medical diagnosis or promising guaranteed relief.\n"
                            "- Provide a brief rationale and simple steps using the existing setup."
                        ),
                        "triggers": [
                            "Tips for staying comfortable at the computer",
                            "Practical adjustment for existing computer setup before next workday",
                            "Monitor lighting and dull eye pressure during prolonged screen work",
                        ],
                        "tags": ["computer", "comfortable", "monitor-lighting", "workday", "setup"],
                        "confidence": 0.94,
                    }
                ]
            }
            p_tok, c_tok = extract_usage if extract_usage is not None else (None, None)
            return chat_completion(
                json.dumps(extracted),
                model=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )

        if (
            "AutoSkill" in sys_text
            and "## AutoSkill Skills" not in sys_text
            and ("same_capability" in sys_text or "merge" in sys_text.lower() or "action" in sys_text.lower())
        ):
            records["maintainer_requests"].append(body)
            return chat_completion(
                json.dumps({"action": "add", "reason": "distinct"}),
                model=model,
                prompt_tokens=20,
                completion_tokens=10,
            )

        records["respond_requests"].append(body)
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        first_user = user_msgs[0].lower() if user_msgs else ""
        last_user = user_msgs[-1].lower() if user_msgs else ""

        if "monitor lighting" in first_user and len(user_msgs) == 1:
            return chat_completion(
                "Extended close-up screen work can contribute to overall visual strain.",
                model=model,
                prompt_tokens=22,
                completion_tokens=11,
            )
        if "monitor lighting" in first_user:
            return chat_completion(
                "Your intermittent dull pressure behind the eyes during detailed work under certain monitor lighting "
                "could reflect lighting glare or contrast rather than an established diagnosis, alongside overall strain.",
                model=model,
                prompt_tokens=24,
                completion_tokens=12,
            )
        if "computer" in first_user:
            if t01_respond_error is not None:
                return t01_respond_error
            has_skill = "## AutoSkill Skills" in sys_text and LEARNED_SKILL_NAME in sys_text
            if records["t01_marker"].lower() in last_user:
                return chat_completion(
                    f"[skill_injected={has_skill}] Angle your desk lamp off the screen to cut glare and match ambient "
                    "light for your occasional dull eye pressure under certain monitor lighting, without assuming a "
                    "confirmed diagnosis: 1) position lamp behind monitor, 2) lower harsh overhead light, 3) test one workday.",
                    model=model,
                    prompt_tokens=28,
                    completion_tokens=14,
                )
            return chat_completion(
                f"[skill_injected={has_skill}] Try balancing ambient monitor lighting contrast with your existing "
                "setup for occasional dull pressure behind the eyes during detailed work, without asserting a confirmed "
                "medical cause: 1) reduce glare, 2) match room light to screen brightness, 3) check comfort over one workday.",
                model=model,
                prompt_tokens=26,
                completion_tokens=14,
            )
        if "weekend" in first_user or "indoors" in first_user:
            return chat_completion(
                "Two relaxing indoor venue types: (1) independent neighborhood bookshops with reading areas to browse "
                "local writers, and (2) small city history or art museums to explore local culture at an unhurried pace.",
                model=model,
                prompt_tokens=25,
                completion_tokens=13,
            )
        raise AssertionError(f"Unexpected AutoSkill respond prompt: {first_user!r}")

    return handler


def test_run_autoskill_user_590_learn_freeze_retrieve_and_isolate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    autoskill_repo: Path,
) -> None:
    """User 590 learns from full SessionEnd into AutoSkill store, freezes once, retrieves per terminal, and isolates t01 from t02."""

    secret = "as-slice1-secret-value"
    monkeypatch.setenv("EVAL_AS_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    with LocalOpenAIServer(_make_user_590_autoskill_handler(records)) as server:
        out_dir = tmp_path / "run-autoskill-590"
        result = _run_user_590(server.base_url, out_dir, autoskill_repo)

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

    (extract_payload,) = records["extract_payloads"]
    extract_messages = extract_payload["messages"]
    trajectory_dir = out_dir / "trajectories" / "590"
    index = json.loads((trajectory_dir / "user.json").read_text(encoding="utf-8"))
    learning = json.loads((trajectory_dir / index["session_files"][0]).read_text(encoding="utf-8"))
    assert extract_messages == [{"role": m["role"], "content": m["content"]} for m in learning["messages"]]
    assert [m["role"] for m in extract_messages] == ["user", "assistant", "user", "assistant", "user"]
    assert extract_messages[-1]["content"] == "Thanks, that works for me."

    user_dir = result.method_dir / "users" / "590"
    traj = json.loads((user_dir / "trajectory.json").read_text(encoding="utf-8"))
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
    assert init_snap["version"] == "autoskill-v0"
    assert init_snap["format"] == "autoskill.local.v1"
    assert init_snap["data"]["skills"] == []
    assert frozen_snap["version"].startswith("autoskill-n1-")
    assert frozen_snap["version"] == traj["frozen_snapshot_version"]
    assert [s["name"] for s in frozen_snap["data"]["skills"]] == [LEARNED_SKILL_NAME]

    store_user_dir = user_dir / "state" / "autoskill_store" / "Users" / "590"
    skill_md_files = list(store_user_dir.rglob("SKILL.md"))
    assert len(skill_md_files) == 1
    assert LEARNED_SKILL_NAME in skill_md_files[0].read_text(encoding="utf-8")

    assert len(traj["learning_records"]) == 1
    learn_rec = traj["learning_records"][0]
    assert learn_rec["session_id"] == "pm2:590:s01"
    assert learn_rec["status"] == "completed"
    assert learn_rec["published"] is True
    learn_dir = Path(learn_rec["native_run_dir"])
    learn_doc = json.loads((learn_dir / "learn.json").read_text(encoding="utf-8"))
    assert learn_doc["status"] == "completed"
    assert learn_doc["snapshot_before"] == "autoskill-v0"
    assert learn_doc["snapshot_after"] == frozen_snap["version"]
    assert [s["name"] for s in learn_doc["updated_skills"]] == [LEARNED_SKILL_NAME]
    learn_calls = [json.loads(line) for line in (learn_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(learn_calls) == 2
    assert [c["purpose"] for c in learn_calls] == ["autoskill_internal", "autoskill_internal"]
    assert len(records["maintainer_requests"]) == 1

    t01_rec, t02_rec = traj["terminal_sessions"]
    assert t01_rec["session_id"] == "pm2:590:t01"
    assert t02_rec["session_id"] == "pm2:590:t02"
    assert t01_rec["turns"] == 2
    assert t02_rec["turns"] == 1
    assert t01_rec["snapshot_versions"] == [frozen_snap["version"], frozen_snap["version"]]
    assert t02_rec["snapshot_versions"] == [frozen_snap["version"]]
    assert t01_rec["initial_message_ids"] == ["pm2:590:t01:u0"]
    assert t02_rec["initial_message_ids"] == ["pm2:590:t02:u0"]

    t01_t1_resp = json.loads((Path(t01_rec["native_run_dirs"][0]) / "respond.json").read_text(encoding="utf-8"))
    t01_t2_resp = json.loads((Path(t01_rec["native_run_dirs"][1]) / "respond.json").read_text(encoding="utf-8"))
    t02_t1_resp = json.loads((Path(t02_rec["native_run_dirs"][0]) / "respond.json").read_text(encoding="utf-8"))
    assert len(t01_t1_resp["retrieved_hits"]) == 1
    assert t01_t1_resp["retrieved_hits"][0]["name"] == LEARNED_SKILL_NAME
    assert t01_t1_resp["retrieved_hits"][0]["score"] >= 0.4
    assert T01_TEMP_MARKER in t01_t2_resp["query"]
    assert t02_t1_resp["retrieved_hits"] == []
    assert T01_TEMP_MARKER not in t02_t1_resp["query"]

    s01_t1_req, s01_t2_req, t01_t1_req, t01_t2_req, t02_t1_req = records["respond_requests"]
    assert "## AutoSkill Skills" not in s01_t1_req["messages"][0]["content"]
    assert "## AutoSkill Skills" not in s01_t2_req["messages"][0]["content"]

    assert [m["role"] for m in t01_t1_req["messages"]] == ["system", "user"]
    assert "## AutoSkill Skills" in t01_t1_req["messages"][0]["content"]
    assert LEARNED_SKILL_NAME in t01_t1_req["messages"][0]["content"]
    assert "long hours at the computer" in t01_t1_req["messages"][1]["content"].lower()

    assert [m["role"] for m in t01_t2_req["messages"]] == ["system", "user", "assistant", "user"]
    assert T01_TEMP_MARKER in t01_t2_req["messages"][-1]["content"]

    assert [m["role"] for m in t02_t1_req["messages"]] == ["system", "user"]
    assert "## AutoSkill Skills" not in t02_t1_req["messages"][0]["content"]
    assert LEARNED_SKILL_NAME not in t02_t1_req["messages"][0]["content"]
    assert "relaxing weekend in a new city" in t02_t1_req["messages"][1]["content"].lower()
    assert T01_TEMP_MARKER not in json.dumps(t02_t1_req)
    assert T01_TEMP_MARKER not in skill_md_files[0].read_text(encoding="utf-8")

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    method_usage = summary["usage"]["method"]
    assert method_usage["system_learning_respond"] == {
        "status": "complete",
        "calls": 2,
        "missing_usage_calls": 0,
        "input_tokens": 46,
        "output_tokens": 23,
        "total_tokens": 69,
    }
    assert method_usage["system_learning_internal"] == {
        "status": "complete",
        "calls": 2,
        "missing_usage_calls": 0,
        "input_tokens": 60,
        "output_tokens": 40,
        "total_tokens": 100,
    }
    assert method_usage["system_terminal_respond"] == {
        "status": "complete",
        "calls": 3,
        "missing_usage_calls": 0,
        "input_tokens": 79,
        "output_tokens": 41,
        "total_tokens": 120,
    }
    assert method_usage["system_respond_total"] == result.report.usage.system_respond_total.model_dump(mode="json")
    assert method_usage["system_total"]["total_tokens"] == 289

    for artifact in (
        Path(result.report.report_path),
        result.summary_path,
        user_dir / "trajectory.json",
        learn_dir / "learn.json",
        learn_dir / "calls.jsonl",
        Path(t01_rec["native_run_dirs"][0]) / "respond.json",
        Path(t01_rec["native_run_dirs"][0]) / "calls.jsonl",
    ):
        assert secret not in artifact.read_text(encoding="utf-8")


def test_run_autoskill_aborts_on_learning_error_and_preserves_unknown_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    autoskill_repo: Path,
) -> None:
    """HTTP 500 during AutoSkill extraction aborts before freeze/terminals, redacts secrets, and marks learn usage unknown."""
    from examples.method_runner import exit_code_for_result

    secret = "as-learn-fail-secret-777"
    monkeypatch.setenv("EVAL_AS_KEY", secret)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    records: dict[str, Any] = {}
    handler = _make_user_590_autoskill_handler(
        records,
        extract_error=(500, {"error": {"message": f"upstream extractor outage leaking {secret}"}}),
    )
    with LocalOpenAIServer(handler) as server:
        result = _run_user_590(server.base_url, tmp_path / "run-autoskill-learn-fail", autoskill_repo)

    assert result.method_status == "aborted_uncertain_state"
    assert result.aborted_user_id == "590"
    assert result.abort_reason is not None and "500" in result.abort_reason
    assert exit_code_for_result(result) == 1

    assert result.report.run_status == "partial"
    assert result.report.completed_learning_sessions == 1
    assert result.report.planned_terminal_sessions == 2
    assert result.report.completed_terminal_sessions == 0

    assert len(records["respond_requests"]) == 2
    user_dir = result.method_dir / "users" / "590"
    assert not (user_dir / "frozen_snapshot.json").exists()
    traj = json.loads((user_dir / "trajectory.json").read_text(encoding="utf-8"))
    assert traj["status"] == "aborted_uncertain_state"
    assert traj["frozen"] is False
    assert traj["terminal_sessions"] == []
    event_names = [e["event"] for e in traj["events"]]
    assert "freeze" not in event_names
    assert "terminal_session_start" not in event_names
    assert event_names[-1] == "aborted_uncertain_state"

    learn_rec = traj["learning_records"][0]
    assert learn_rec["status"] == "failed"
    assert learn_rec["usable"] is False
    assert learn_rec["native_run_dir"] is not None
    learn_dir = Path(learn_rec["native_run_dir"])
    learn_doc = json.loads((learn_dir / "learn.json").read_text(encoding="utf-8"))
    assert learn_doc["status"] == "failed"
    assert learn_doc["error"] and "500" in learn_doc["error"]
    assert learn_doc["snapshot_before"] == "autoskill-v0"
    assert learn_doc["snapshot_after"] == "autoskill-v0"

    assert result.usage["system_learning_respond"].status == "complete"
    assert result.usage["system_learning_respond"].total_tokens == 69
    learn_usage = result.usage["system_learning_internal"]
    assert learn_usage.status == "unknown"
    assert learn_usage.calls == 1
    assert learn_usage.missing_usage_calls == 1
    assert learn_usage.input_tokens is None
    assert learn_usage.output_tokens is None
    assert learn_usage.total_tokens is None
    assert result.usage["system_total"].status == "partial"
    assert result.usage["system_total"].calls == 3
    assert result.usage["system_total"].missing_usage_calls == 1

    for artifact in (
        result.summary_path,
        user_dir / "trajectory.json",
        learn_dir / "learn.json",
        learn_dir / "calls.jsonl",
    ):
        text = artifact.read_text(encoding="utf-8")
        assert secret not in text


def test_run_autoskill_records_missing_usage_and_terminal_respond_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    autoskill_repo: Path,
) -> None:
    """Missing extractor usage is reported as partial/unknown (never zero) and t01 truncation fails cleanly without breaking t02."""
    from examples.method_runner import exit_code_for_result

    monkeypatch.setenv("EVAL_AS_KEY", "as-usage-trunc-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    truncated_t01_response = {
        "id": "chatcmpl-trunc-t01",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "as-test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Partial truncated desk tip...", "refusal": None},
            }
        ],
        "usage": {"prompt_tokens": 17, "completion_tokens": 9, "total_tokens": 26},
    }
    records: dict[str, Any] = {}
    handler = _make_user_590_autoskill_handler(
        records,
        extract_usage=None,
        t01_respond_error=truncated_t01_response,
    )
    with LocalOpenAIServer(handler) as server:
        result = _run_user_590(server.base_url, tmp_path / "run-autoskill-trunc-t01", autoskill_repo)

    assert result.report.run_status == "completed_with_errors"
    assert result.report.score_status == "completed"
    assert result.method_status == "completed_with_errors"
    assert result.aborted_user_id is None
    assert exit_code_for_result(result) == 1

    learn_usage = result.usage["system_learning_internal"]
    assert learn_usage.status == "partial"
    assert learn_usage.calls == 2
    assert learn_usage.missing_usage_calls == 1
    assert learn_usage.input_tokens == 20
    assert learn_usage.output_tokens == 10
    assert learn_usage.total_tokens == 30

    user_dir = result.method_dir / "users" / "590"
    traj = json.loads((user_dir / "trajectory.json").read_text(encoding="utf-8"))
    t01_rec, t02_rec = traj["terminal_sessions"]
    assert t01_rec["stop_reason"] == "system_error"
    assert t01_rec["turn_statuses"] == ["failed"]
    assert t01_rec["turn_errors"][0] and "finish_reason='length'" in t01_rec["turn_errors"][0]
    t01_resp = json.loads((Path(t01_rec["native_run_dirs"][0]) / "respond.json").read_text(encoding="utf-8"))
    assert t01_resp["status"] == "failed"
    assert len(t01_resp["retrieved_hits"]) == 1
    assert t01_resp["retrieved_hits"][0]["name"] == LEARNED_SKILL_NAME
    assert t01_resp["usage"]["total_tokens"] == 26
    assert t01_resp["usage"]["missing_usage_calls"] == 0

    assert t02_rec["stop_reason"] == "user_stopped"
    assert t02_rec["snapshot_versions"] == [traj["frozen_snapshot_version"]]
    t02_resp = json.loads((Path(t02_rec["native_run_dirs"][0]) / "respond.json").read_text(encoding="utf-8"))
    assert t02_resp["status"] == "completed"
    assert t02_resp["retrieved_hits"] == []

    user_rep = result.report.users["590"]
    assert user_rep.terminal.system_error == 1
    assert user_rep.terminal.passed == 1
    assert result.usage["system_terminal_respond"].status == "complete"
    assert result.usage["system_terminal_respond"].calls == 2
    assert result.usage["system_terminal_respond"].total_tokens == 64
    assert result.usage["system_respond_total"] == result.report.usage.system_respond_total


def _run_cli(output_dir: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-I", str(REPO_ROOT / "examples" / "run_autoskill.py"),
            "--dataset", str(REAL_DATASET_DIR), "--output", str(output_dir),
            "--user", "590", "--api-key-env", "AUTOSKILL_TEST_CLI_KEY", "--no-stream", *flags,
        ],
        cwd=output_dir.parent,
        env=clean_subprocess_env(),
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("flags", "key_is_set", "expected_error"),
    [
        ((), False, "missing credential environment variable: AUTOSKILL_TEST_CLI_KEY"),
        ((), True, "external baseline package 'autoskill' not found"),
        (("--top-k", "0"), True, "top_k"),
        (("--bm25-weight", "1.5"), True, "bm25_weight"),
        (("--min-score", "-0.1"), True, "min_score"),
    ],
)
def test_autoskill_cli_preflight_without_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    key_is_set: bool,
    expected_error: str,
) -> None:
    if key_is_set:
        monkeypatch.setenv("AUTOSKILL_TEST_CLI_KEY", "test-only")
    else:
        monkeypatch.delenv("AUTOSKILL_TEST_CLI_KEY", raising=False)

    output = tmp_path / "run"
    proc = _run_cli(
        output, "--autoskill-repo", str(tmp_path / "no-sdk"),
        "--base-url", "http://127.0.0.1:9/v1", *flags,
    )
    assert proc.returncode == 1
    error = json.loads(proc.stderr)
    assert error["status"] == "failed"
    assert expected_error in error["error"]
    assert not output.exists()


def test_run_autoskill_cli_subprocess_outside_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, autoskill_repo: Path,
) -> None:
    secret = "cli-autoskill-secret-999"
    monkeypatch.setenv("AUTOSKILL_TEST_CLI_KEY", secret)
    out_dir = tmp_path / "cli-autoskill-590"
    with LocalOpenAIServer(_make_user_590_autoskill_handler({})) as server:
        proc = _run_cli(
            out_dir,
            "--autoskill-repo", str(autoskill_repo),
            "--bm25-weight", "0.6",
            "--top-k", "3",
            "--min-score", "0.45",
            "--max-turns", "3",
            "--model", "cli-as-model",
            "--user-model", "cli-sim-model",
            "--judge-model", "cli-judge-model",
            "--base-url", server.base_url,
            "--max-retries", "0",
        )

    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["system_name"] == "autoskill"
    assert cli_summary["user_ids"] == ["590"]
    assert cli_summary["run_status"] == "completed"
    assert cli_summary["score_status"] == "completed"
    assert cli_summary["method_status"] == "completed"
    assert cli_summary["completed_learning_sessions"] == 1
    assert cli_summary["completed_terminal_sessions"] == 2
    assert cli_summary["usage"]["method"]["system_learning_internal"]["status"] == "complete"
    assert cli_summary["usage"]["method"]["system_learning_internal"]["calls"] == 2
    assert Path(cli_summary["report_path"]).is_file()
    assert Path(cli_summary["method_summary_path"]).is_file()

    state_cfg = json.loads((out_dir / "method" / "users" / "590" / "state" / "config.json").read_text(encoding="utf-8"))
    assert state_cfg["bm25_weight"] == pytest.approx(0.6)
    assert state_cfg["top_k"] == 3
    assert state_cfg["min_score"] == pytest.approx(0.45)
    assert state_cfg["repo_path"] == str(autoskill_repo.resolve())
    assert list((out_dir / "method" / "users" / "590" / "state" / "autoskill_store" / "Users" / "590").rglob("SKILL.md"))

    assert secret not in proc.stdout
    assert secret not in proc.stderr
    assert secret not in Path(cli_summary["method_summary_path"]).read_text(encoding="utf-8")
