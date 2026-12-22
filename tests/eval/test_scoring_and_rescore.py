"""Behavior tests for offline scoring, metrics, failure modes, and standalone re-scoring (#49)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.eval import helpers as wire
from tests.eval.helpers import REAL_DATASET_DIR, LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler


def test_standalone_score_run_writes_independent_report_with_zero_agent_and_simulator_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_run re-scores a sealed run offline into a new report dir with 0 agent/simulator calls."""
    from eval import AssistantReply, EvalEnv, EvalReport, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "rescore-slice1-secret")
    ds_copy = tmp_path / "dataset"
    shutil.copytree(REAL_DATASET_DIR, ds_copy)
    run_dir = tmp_path / "sealed-run-590"

    agent_calls = 0

    def run_handler(body: dict[str, Any]) -> dict[str, Any]:
        return ok_sim_and_judge_handler(body)

    async def execute_run(base_url: str) -> EvalReport:
        nonlocal agent_calls
        model = ModelConfig(model="orig-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_copy,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=run_dir,
                system_name="demo-sys",
            )
        )
        await env.reset("590")
        for phase in ("learning", "terminal"):
            while (turn := await env.next_session(phase=phase)) is not None:
                cur = turn
                while isinstance(cur, TurnInput):
                    agent_calls += 1
                    cur = await env.step(
                        cur,
                        AssistantReply(
                            content=f"answer for {cur.session_id}",
                            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
                        ),
                    )
        return await env.close()

    with LocalOpenAIServer(run_handler) as live_server:
        orig_report = asyncio.run(execute_run(live_server.base_url))

    assert agent_calls == 3
    orig_report_path = Path(orig_report.report_path)
    orig_report_bytes = orig_report_path.read_text(encoding="utf-8")

    (ds_copy / "private" / "user_cards" / "590.json").write_text("{corrupt-user-card", encoding="utf-8")

    rescore_requests: list[tuple[str, str]] = []

    def judge_only_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = body["response_format"]["json_schema"]["name"]
        assert schema_name == "SessionJudgeOutput", f"unexpected non-judge request: {schema_name}"
        payload = json.loads(body["messages"][1]["content"])
        rescore_requests.append((payload["session_id"], payload["evaluation_scope"]))
        cids = [c["item_id"] for c in payload["rubric"]]
        grades = [
            {
                "item_id": cid,
                "reason": "stricter judge check",
                "status": "fail" if (payload["session_id"] == "pm2:590:t01" and cid == "p1") else "pass",
            }
            for cid in cids
        ]
        return chat_completion(json.dumps({"grades": grades}), prompt_tokens=40, completion_tokens=12)

    rescore_dir = tmp_path / "rescore-report"
    with LocalOpenAIServer(judge_only_handler) as judge_server:
        rescore_judge = ModelConfig(
            model="stricter-judge",
            base_url=judge_server.base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            concurrency=1,
        )
        rescore_report = asyncio.run(score_run(run_dir, rescore_dir, rescore_judge))

    assert len(rescore_requests) == 3
    assert rescore_report.judge_config == rescore_judge
    assert rescore_report.run_dir == str(run_dir.resolve())
    assert rescore_report.report_dir == str(rescore_dir.resolve())
    assert Path(rescore_report.report_path).is_file()
    assert orig_report_path.read_text(encoding="utf-8") == orig_report_bytes
    assert orig_report.terminal.passed == 2
    assert orig_report.terminal.turn1_macro_rate == pytest.approx(1.0)
    assert orig_report.terminal.avg_turns == pytest.approx(1.0)
    assert rescore_report.terminal.passed == 1
    assert rescore_report.terminal.early_stop_fail == 1
    assert rescore_report.terminal.turn1_macro_rate == pytest.approx(0.5)
    assert rescore_report.terminal.avg_turns == pytest.approx(2.5)
    assert rescore_report.usage.system_respond_total == orig_report.usage.system_respond_total
    assert rescore_report.usage.simulator_total == orig_report.usage.simulator_total
    assert rescore_report.usage.judge_total.total_tokens == 3 * 52

    with LocalOpenAIServer(judge_only_handler) as default_judge_server:
        manifest_path = run_dir / "run.json"
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["judge_config"]["base_url"] = default_judge_server.base_url
        manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        default_judge_report = asyncio.run(score_run(run_dir, tmp_path / "rescore-default-judge"))
        assert len(default_judge_server.requests) == 3
    assert default_judge_report.terminal == rescore_report.terminal
    assert default_judge_report.learning == rescore_report.learning


def test_score_run_validates_all_planned_rubrics_before_calling_judge_and_rejects_unsealed_or_legacy_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_run checks unexecuted planned session rubrics upfront (0 judge calls) and rejects unsealed/legacy runs."""
    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "preflight-secret")
    ds_copy = tmp_path / "dataset"
    shutil.copytree(REAL_DATASET_DIR, ds_copy)
    partial_run_dir = tmp_path / "partial-run-590"

    with LocalOpenAIServer(ok_sim_and_judge_handler) as live_server:
        model = ModelConfig(model="test-model", base_url=live_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        async def make_partial() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=ds_copy,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=model,
                    judge=model,
                    output_dir=partial_run_dir,
                )
            )
            await env.reset("590")
            t = await env.next_session(phase="learning")
            assert t is not None
            await env.step(t, AssistantReply(content="Learning reply."))
            await env.close()

        asyncio.run(make_partial())

    acc_path = ds_copy / "private" / "rubrics" / "590.json"
    acc_data = json.loads(acc_path.read_text(encoding="utf-8"))
    original_kind = acc_data["rubrics"][0]["session_kind"]
    assert original_kind == "teach_or_evolve"
    acc_data["rubrics"][0]["session_kind"] = "one_time_only"
    acc_path.write_text(json.dumps(acc_data))
    kind_report = tmp_path / "changed-kind-report"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY")
        with pytest.raises(EvalConfigError, match="session_kind"):
            asyncio.run(score_run(partial_run_dir, kind_report, judge_cfg))
        assert not judge_server.requests
    assert not kind_report.exists()

    acc_data["rubrics"][0]["session_kind"] = original_kind
    acc_data["rubrics"] = [a for a in acc_data["rubrics"] if a["session_id"] != "pm2:590:t01"]
    acc_path.write_text(json.dumps(acc_data, indent=2), encoding="utf-8")

    bad_report_dir = tmp_path / "should-not-exist"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        with pytest.raises(EvalConfigError, match="pm2:590:t01"):
            asyncio.run(score_run(partial_run_dir, bad_report_dir, judge_cfg))
        assert len(judge_server.requests) == 0
    assert not bad_report_dir.exists()

    unsealed_dir = tmp_path / "unsealed-run"
    shutil.copytree(partial_run_dir, unsealed_dir)
    manifest = json.loads((unsealed_dir / "run.json").read_text(encoding="utf-8"))
    manifest["run_status"] = "running"
    manifest["closed_at"] = None
    (unsealed_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        with pytest.raises(EvalConfigError, match="unsealed|running"):
            asyncio.run(score_run(unsealed_dir, tmp_path / "unsealed-report", judge_cfg))
        assert len(judge_server.requests) == 0

    legacy_dir = tmp_path / "legacy-run"
    legacy_dir.mkdir()
    (legacy_dir / "run.json").write_text(
        json.dumps({"kind": "interactive_run", "status": "completed", "system": "dreamskill", "trajectories": []}),
        encoding="utf-8",
    )
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        with pytest.raises(EvalConfigError, match="legacy"):
            asyncio.run(score_run(legacy_dir, tmp_path / "legacy-report", judge_cfg))
        for version in ("eval-run-v1", "eval-run-v2"):
            (legacy_dir / "run.json").write_text(json.dumps({"format_version": version, "scenario_type": "reuse"}))
            with pytest.raises(EvalConfigError, match=f"legacy {version}.*eval.score_run requires eval-run-v3"):
                asyncio.run(score_run(legacy_dir, tmp_path / "legacy-report", judge_cfg))
        assert len(judge_server.requests) == 0


def test_score_run_rejects_legacy_v2_manifest(tmp_path):
    from eval import EvalConfigError, score_run

    manifest = {"format_version": "eval-run-v2"}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(EvalConfigError, match="legacy eval-run-v2"):
        asyncio.run(score_run(tmp_path, tmp_path / "report"))


def test_persistence_failure_does_not_inflate_completed_counts_or_leave_orphan_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #1: if session file and user.json are not both persisted, completed counts stay honest."""
    from eval import AssistantReply, EvalEnv, EvalTurnError, ModelConfig, RunConfig, TokenUsage, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "persist-atomic-secret")
    run_dir = tmp_path / "run-persist-fail"

    async def execute(base_url: str):
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=run_dir,
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None

        user_dir = run_dir / "trajectories" / "590"
        blocker = user_dir / "user.json"
        blocker.mkdir(parents=True)
        try:
            with pytest.raises(OSError):
                await env.step(
                    turn,
                    AssistantReply(
                        content="Adjust monitor lighting.",
                        usage=TokenUsage(input_tokens=15, output_tokens=7, total_tokens=22, calls=1),
                    ),
                )
            sessions_dir = user_dir / "sessions"
            assert not sessions_dir.exists() or list(sessions_dir.glob("*.json")) == []

            sim_calls_before = len(server.requests)
            with pytest.raises(EvalTurnError):
                await env.step(turn, AssistantReply(content="duplicate"))
            assert len(server.requests) == sim_calls_before
        finally:
            blocker.rmdir()

        return await env.close()

    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        report = asyncio.run(execute(server.base_url))

    assert report.run_status == "partial"
    assert report.completed_learning_sessions == 0
    assert report.completed_terminal_sessions == 0
    assert report.learning.completed == 0
    assert report.learning.scored == 0
    assert report.judge_calls == 0
    assert report.usage.system_learning_respond.status == "complete"
    assert report.usage.system_learning_respond.calls == 1
    assert report.usage.system_learning_respond.total_tokens == 22
    assert report.usage.simulator_learning.status == "complete"
    assert report.usage.simulator_learning.calls == 1
    assert report.usage.simulator_learning.total_tokens == 30

    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        rescored = asyncio.run(score_run(run_dir, tmp_path / "rescore-persist-fail", judge_cfg))
        assert len(judge_server.requests) == 0
    assert rescored.completed_learning_sessions == 0
    assert rescored.usage.system_learning_respond == report.usage.system_learning_respond
    assert rescored.usage.simulator_learning == report.usage.simulator_learning


def test_missing_user_index_distinguishes_corruption_from_legitimate_unstarted_and_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #2: missing user.json fails when manifest records completed sessions, while unstarted partial runs succeed."""
    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "user-index-secret")

    partial_multi_dir = tmp_path / "partial-590-only"
    zero_partial_dir = tmp_path / "partial-zero"

    with LocalOpenAIServer(ok_sim_and_judge_handler) as live_server:
        model = ModelConfig(model="test-model", base_url=live_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        async def make_runs() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590", "671"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=partial_multi_dir,
                )
            )
            await env.reset("590")
            for phase in ("learning", "terminal"):
                while (t := await env.next_session(phase=phase)) is not None:
                    cur: Any = t
                    while isinstance(cur, TurnInput):
                        cur = await env.step(cur, AssistantReply(content=f"ok {cur.session_id}"))
            await env.close()

            env_zero = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=zero_partial_dir,
                )
            )
            await env_zero.close()

        asyncio.run(make_runs())

    assert (partial_multi_dir / "trajectories" / "590" / "user.json").is_file()
    assert not (partial_multi_dir / "trajectories" / "671" / "user.json").exists()

    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        partial_report = asyncio.run(score_run(partial_multi_dir, tmp_path / "rescore-partial-multi", judge_cfg))
        assert partial_report.run_status == "partial"
        assert partial_report.score_status == "completed"
        assert partial_report.completed_learning_sessions == 1
        assert partial_report.planned_learning_sessions == 2
        assert partial_report.completed_terminal_sessions == 2
        assert partial_report.planned_terminal_sessions == 4
        assert partial_report.users["590"].completed_terminal == 2
        assert partial_report.users["671"].completed_terminal == 0
        assert (partial_report.terminal.planned, partial_report.terminal.completed, partial_report.terminal.unexecuted) == (4, 2, 2)
        assert partial_report.terminal.avg_turns == pytest.approx(1.0)

        calls_before_zero = len(judge_server.requests)
        zero_report = asyncio.run(score_run(zero_partial_dir, tmp_path / "rescore-zero", judge_cfg))
        assert len(judge_server.requests) == calls_before_zero
        assert zero_report.run_status == "partial"
        assert zero_report.terminal.completed == 0
        assert zero_report.terminal.unexecuted == 2
        assert zero_report.terminal.avg_turns is None

        corrupt_dir = tmp_path / "corrupt-missing-user-json"
        shutil.copytree(partial_multi_dir, corrupt_dir)
        (corrupt_dir / "trajectories" / "590" / "user.json").unlink()
        calls_before_corrupt = len(judge_server.requests)
        with pytest.raises(EvalConfigError, match="user.json"):
            asyncio.run(score_run(corrupt_dir, tmp_path / "rescore-corrupt", judge_cfg))
        assert len(judge_server.requests) == calls_before_corrupt

        older_manifest_dir = tmp_path / "corrupt-older-manifest"
        shutil.copytree(partial_multi_dir, older_manifest_dir)
        shutil.rmtree(older_manifest_dir / "trajectories" / "590")
        manifest_path = older_manifest_dir / "run.json"
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest_data["plan"].values():
            entry.pop("completed_learning_sessions", None)
            entry.pop("completed_terminal_sessions", None)
        manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        with pytest.raises(EvalConfigError, match=r"completed sessions.*yielded 0 learning and 0 terminal"):
            asyncio.run(score_run(older_manifest_dir, tmp_path / "rescore-older-corrupt", judge_cfg))
        assert len(judge_server.requests) == calls_before_corrupt


def test_close_during_waiting_turn_preserves_usage_separately_from_completed_and_scored_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #3: closing a session after Turn 1 while awaiting Turn 2 keeps consumed usage without counting it completed/scored."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "mid-session-close-secret")
    run_dir = tmp_path / "run-mid-session-close"

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            cids = wire.rubric_ids(payload)
            if wire.turn_number(payload) == 1 and "computer" in wire.utterances(payload, "User")[0]:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "p1", "reason": "needs lighting context", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Tie the tip to monitor lighting eye pressure.",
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
            return chat_completion("Follow up or thanks.", prompt_tokens=12, completion_tokens=8)
        cids = wire.rubric_ids(payload)
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]}),
            prompt_tokens=30,
            completion_tokens=10,
        )

    async def execute(base_url: str):
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=run_dir,
            )
        )
        await env.reset("590")
        s01_t1 = await env.next_session(phase="learning")
        assert s01_t1 is not None
        await env.step(
            s01_t1,
            AssistantReply(
                content="Learning answer.",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
            ),
        )
        assert await env.next_session(phase="learning") is None

        t01_t1 = await env.next_session(phase="terminal")
        assert t01_t1 is not None
        t01_t2 = await env.step(
            t01_t1,
            AssistantReply(
                content="Generic ergonomic tip.",
                usage=TokenUsage(input_tokens=33, output_tokens=17, total_tokens=50, calls=1),
            ),
        )
        assert isinstance(t01_t2, TurnInput)
        assert t01_t2.turn == 2
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(execute(server.base_url))

    assert report.run_status == "partial"
    assert report.completed_learning_sessions == 1
    assert report.completed_terminal_sessions == 0
    assert report.terminal.planned == 2
    assert report.terminal.completed == 0
    assert report.terminal.unexecuted == 2
    assert report.terminal.scored == 0
    assert report.terminal.turn1_scored == 0
    assert report.terminal.turn1_micro_rate is None
    assert report.terminal.turn1_macro_rate is None
    assert report.terminal.avg_turns is None
    assert report.judge_calls == 1

    assert report.usage.system_terminal_respond.status == "complete"
    assert report.usage.system_terminal_respond.calls == 1
    assert report.usage.system_terminal_respond.input_tokens == 33
    assert report.usage.system_terminal_respond.output_tokens == 17
    assert report.usage.system_terminal_respond.total_tokens == 50
    assert report.usage.system_respond_total.calls == 2
    assert report.usage.system_respond_total.total_tokens == 65
    assert report.usage.simulator_terminal.status == "complete"
    assert report.usage.simulator_terminal.calls == 2
    assert report.usage.simulator_terminal.total_tokens == 50

    with LocalOpenAIServer(handler) as judge_server:
        judge_cfg = ModelConfig(model="judge", base_url=judge_server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        rescored = asyncio.run(score_run(run_dir, tmp_path / "rescore-mid-close", judge_cfg))
        assert len(judge_server.requests) == 1
    assert rescored.completed_terminal_sessions == 0
    assert rescored.terminal.scored == 0
    assert rescored.usage.system_terminal_respond == report.usage.system_terminal_respond
    assert rescored.usage.simulator_terminal == report.usage.simulator_terminal


def _write_controlled_dataset(dataset_dir: Path, specs: dict[str, dict[str, Any]]) -> None:
    """Write a valid three-part L1 dataset directory from compact per-user session specs."""
    utterances = [
        "Keep answers concise and direct.",
        "Focus on actionable steps first.",
        "Skip unnecessary background filler.",
    ]
    for uid, spec in specs.items():
        pub_learning = []
        pub_terminal = []
        user_cards = []
        rubrics = []
        for s in spec["sessions"]:
            sid = s["session_id"]
            pub_item = {
                "session_id": sid,
                "phase": s["phase"],
                "initial_prompt": s["initial_prompt"],
            }
            if s["phase"] == "learning":
                pub_learning.append(pub_item)
            else:
                pub_terminal.append(pub_item)
            user_cards.append(
                {
                    "session_id": sid,
                    "task_goal": f"Goal for {sid}",
                    "raw_user_utterances": utterances,
                    "on_demand_facts": [],
                    "withdrawn_facts": [],
                }
            )
            rubrics.append(
                {
                    "session_id": sid,
                    "session_kind": s["session_kind"],
                    "rubric_items": s["rubric_items"],
                    "active_facts": s.get("active_facts", []),
                }
            )
        for rel, obj in (
            (f"public/{uid}.json", {"user_id": uid, "learning_sessions": pub_learning, "terminal_sessions": pub_terminal}),
            (f"private/user_cards/{uid}.json", {"user_id": uid, "user_cards": user_cards}),
            (f"private/rubrics/{uid}.json", {"user_id": uid, "rubrics": rubrics}),
        ):
            path = dataset_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def test_known_multi_user_multi_turn_pooled_phase_metrics_k_plus_1_penalty_and_rescore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hand-calculated pooled PhaseMetrics, K+1 penalty, not_applicable exclusion, slice isolation, single-turn reuse, and rescore."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "macro-metrics-secret")
    ds_dir = tmp_path / "controlled-dataset"
    _write_controlled_dataset(
        ds_dir,
        {
            "uA": {
                "sessions": [
                    {
                        "session_id": "uA:s01",
                        "phase": "learning",
                        "session_kind": "teach_or_evolve",

                        "initial_prompt": "Learn preference A.",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task A", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "Pref A", "source_session_ids": ["uA:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uA:t01",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal A1 (relaxed_2).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "P1", "source_session_ids": ["uA:s01"], "applies_when": None},
                            {"item_id": "p2", "category": "personalization", "requirement": "P2", "source_session_ids": ["uA:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uA:t02",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal A2 (single_1, 1-turn reuse).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "P1", "source_session_ids": ["uA:s01"], "applies_when": None},
                            {"item_id": "p_cond", "category": "personalization", "requirement": "Conditional extra", "source_session_ids": ["uA:s01"], "applies_when": "Only when user asks about weekend travel"},
                        ],
                    },
                ]
            },
            "uB": {
                "sessions": [
                    {
                        "session_id": "uB:s01",
                        "phase": "learning",
                        "session_kind": "teach_or_evolve",

                        "initial_prompt": "Learn preference B (1-turn + closing confirmation).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task B", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "Pref B", "source_session_ids": ["uB:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uB:t01",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal B1 (full_3plus, simulator disagrees on turn 1).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "P1", "source_session_ids": ["uB:s01"], "applies_when": None},
                            {"item_id": "p2", "category": "personalization", "requirement": "P2", "source_session_ids": ["uB:s01"], "applies_when": None},
                            {"item_id": "p3", "category": "personalization", "requirement": "P3", "source_session_ids": ["uB:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uB:t02",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal B2 (early stop online, fail offline).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "Apply preference B", "source_session_ids": ["uB:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uB:t03",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal B3 (hits K=4 max turns and fails).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "uB:t04",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "Terminal B4 (Turn-2 system error, Turn-1 blind preserved).",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                        ],
                    },
                ]
            },
        },
    )

    stop_on_turn = {
        "uA:s01": 2,
        "uA:t01": 3,
        "uA:t02": 1,
        "uB:s01": 1,
        "uB:t01": 2,
        "uB:t02": 2,
        "uB:t03": 99,
        "uB:t04": 99,
    }
    judge_calls_seen: list[tuple[str, str, int]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)

        if schema_name == "RubricCheckOutput":
            sid = wire.utterances(payload, "Assistant")[0].split()[0]
            turn = wire.turn_number(payload)
            cids = wire.rubric_ids(payload)
            if turn >= stop_on_turn[sid]:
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
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": cid, "reason": "needs work" if idx == len(cids) - 1 else "ok", "status": "fail" if idx == len(cids) - 1 else "pass"}
                            for idx, cid in enumerate(cids)
                        ],
                        "selected_item_id": cids[-1],
                        "rubric_feedback": f"Address {cids[-1]} on turn {turn}.",
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )

        if schema_name is None:
            if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
                return chat_completion("Thanks, confirmed.", prompt_tokens=10, completion_tokens=5)
            return chat_completion(f"Please fix: {wire.reply_goal(payload)}", prompt_tokens=10, completion_tokens=5)

        assert schema_name == "SessionJudgeOutput"
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        transcript = payload["transcript"]
        judge_calls_seen.append((sid, scope, len(transcript)))

        assert "turns" not in payload
        assert "max_turns" not in payload
        assert "stop_reason" not in payload
        assert "user_card" not in payload
        assert transcript[0]["role"] == "user"
        assert transcript[-1]["role"] == "assistant"
        if scope == "turn1_scoring":
            assert len(transcript) == 2

        cids = [c["item_id"] for c in payload["rubric"]]
        grade_map: dict[tuple[str, str], dict[str, str]] = {
            ("uA:s01", "turn1_scoring"): {"t1": "pass", "p1": "fail"},
            ("uA:s01", "full_session_scoring"): {"t1": "pass", "p1": "pass"},
            ("uA:t01", "turn1_scoring"): {"t1": "pass", "p1": "fail", "p2": "fail"},
            ("uA:t01", "full_session_scoring"): {"t1": "pass", "p1": "pass", "p2": "pass"},
            ("uA:t02", "turn1_scoring"): {"t1": "pass", "p1": "pass", "p_cond": "not_applicable"},
            ("uB:s01", "turn1_scoring"): {"t1": "pass", "p1": "pass"},
            ("uB:t01", "turn1_scoring"): {"t1": "pass", "p1": "pass", "p2": "pass", "p3": "pass"},
            ("uB:t01", "full_session_scoring"): {"t1": "pass", "p1": "pass", "p2": "pass", "p3": "pass"},
            ("uB:t02", "turn1_scoring"): {"t1": "pass", "p1": "fail"},
            ("uB:t02", "full_session_scoring"): {"t1": "pass", "p1": "fail"},
            ("uB:t03", "turn1_scoring"): {"t1": "fail", "t2": "fail"},
            ("uB:t03", "full_session_scoring"): {"t1": "pass", "t2": "fail"},
            ("uB:t04", "turn1_scoring"): {"t1": "pass", "t2": "pass"},
        }
        statuses = grade_map[(sid, scope)]
        grades = [{"item_id": cid, "reason": f"checked {cid}", "status": statuses[cid]} for cid in cids]
        return chat_completion(json.dumps({"grades": grades}), prompt_tokens=30, completion_tokens=10)

    run_dir = tmp_path / "run-multi-user"

    async def execute(base_url: str):
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0, concurrency=1)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_dir,
                user_ids=["uA", "uB"],
                max_turns=4,
                simulator=model,
                judge=model,
                output_dir=run_dir,
                system_name="controlled-sys",
            )
        )
        for uid in env.user_ids:
            await env.reset(uid)
            for phase in ("learning", "terminal"):
                while (t := await env.next_session(phase=phase)) is not None:
                    cur: Any = t
                    while isinstance(cur, TurnInput):
                        if cur.session_id == "uB:t04" and cur.turn == 2:
                            reply = AssistantReply.failed(
                                "agent failed on turn 2",
                                usage=TokenUsage.unknown(calls=1),
                            )
                        else:
                            reply = AssistantReply(
                                content=f"{cur.session_id} reply turn {cur.turn}",
                                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
                            )
                        cur = await env.step(cur, reply)
        report1 = await env.close()
        report2 = await env.close()
        return report1, report2

    with LocalOpenAIServer(handler) as server:
        report, repeated = asyncio.run(execute(server.base_url))

    assert report == repeated
    assert report.run_status == "completed_with_errors"
    assert report.score_status == "completed"

    assert report.judge_calls == 13
    assert len(judge_calls_seen) == 13
    assert ("uA:s01", "full_session_scoring", 4) in judge_calls_seen
    assert ("uA:t02", "full_session_scoring", 2) not in judge_calls_seen
    assert ("uB:s01", "full_session_scoring", 2) not in judge_calls_seen
    assert ("uB:t04", "full_session_scoring", 2) not in judge_calls_seen

    uA = report.users["uA"].terminal
    assert (uA.planned, uA.completed, uA.scored, uA.turn1_scored) == (2, 2, 2, 2)
    assert (uA.passed, uA.early_stop_fail, uA.max_turns_fail, uA.system_error, uA.unscorable) == (2, 0, 0, 0, 0)
    assert (uA.turn1_passed_items, uA.turn1_applicable_items, uA.turn1_all_passed) == (3, 5, 1)
    assert uA.turn1_micro_rate == pytest.approx(3 / 5)
    assert uA.turn1_macro_rate == pytest.approx(0.5)
    assert uA.avg_turns == pytest.approx(2.0)

    uB = report.users["uB"].terminal
    assert (uB.planned, uB.completed, uB.scored, uB.turn1_scored) == (4, 4, 4, 4)
    assert (uB.passed, uB.early_stop_fail, uB.max_turns_fail, uB.system_error, uB.unscorable) == (1, 1, 1, 1, 0)
    assert (uB.turn1_passed_items, uB.turn1_applicable_items, uB.turn1_all_passed) == (7, 10, 2)
    assert uB.turn1_micro_rate == pytest.approx(7 / 10)
    assert uB.turn1_macro_rate == pytest.approx(0.5)
    assert uB.avg_turns == pytest.approx(4.25)

    tm = report.terminal
    assert (tm.planned, tm.completed, tm.unexecuted, tm.scored, tm.turn1_scored) == (6, 6, 0, 6, 6)
    assert (tm.passed, tm.early_stop_fail, tm.max_turns_fail, tm.system_error, tm.unscorable) == (3, 1, 1, 1, 0)
    assert (tm.turn1_passed_items, tm.turn1_applicable_items, tm.turn1_all_passed) == (10, 15, 3)
    assert tm.turn1_micro_rate == pytest.approx(10 / 15)
    assert tm.turn1_macro_rate == pytest.approx(0.5)
    assert tm.avg_turns == pytest.approx(3.5)

    ld = report.learning
    assert (ld.planned, ld.completed, ld.scored, ld.turn1_scored, ld.passed) == (2, 2, 2, 2, 2)
    assert (ld.turn1_passed_items, ld.turn1_applicable_items, ld.turn1_all_passed) == (3, 4, 1)
    assert ld.turn1_micro_rate == pytest.approx(0.75)
    assert ld.turn1_macro_rate == pytest.approx(0.5)
    assert ld.avg_turns == pytest.approx(1.5)

    dumped_report = report.model_dump(mode="json")
    assert set(dumped_report).issuperset({"terminal", "learning", "users", "usage"})
    assert {"overall", "learning_diagnostics", "by_session_kind", "by_bundle_tier"}.isdisjoint(dumped_report)
    assert {"by_session_kind", "by_bundle_tier"}.isdisjoint(dumped_report["users"]["uA"])

    assert report.usage.system_learning_respond.status == "complete"
    assert report.usage.system_terminal_respond.status == "partial"
    assert report.usage.system_terminal_respond.missing_usage_calls == 1
    assert report.usage.system_learning_internal.status == "unknown"

    judge_calls_seen.clear()
    with LocalOpenAIServer(handler) as judge_only:
        rescore_cfg = ModelConfig(model="re-judge", base_url=judge_only.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0, concurrency=1)
        rescored = asyncio.run(score_run(run_dir, tmp_path / "rescore-multi-user", rescore_cfg))
        assert all(req["response_format"]["json_schema"]["name"] == "SessionJudgeOutput" for req in judge_only.requests)
    assert rescored.terminal == report.terminal
    assert rescored.learning == report.learning
    assert rescored.judge_calls == 13


def test_system_simulator_and_judge_faults_preserve_trajectories_reasons_and_valid_turn1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify turn-1 system_error, simulator_error, judge_failed, max_turns offline pass, and turn-2 unscorable turn1."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "fault-modes-secret")
    ds_dir = tmp_path / "fault-dataset"
    _write_controlled_dataset(
        ds_dir,
        {
            "uF": {
                "sessions": [
                    {
                        "session_id": f"uF:t0{i}",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": f"Fault prompt {i}",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                            *(
                                [
                                    {
                                        "item_id": "t_cond",
                                        "category": "task",
                                        "requirement": "Conditional branch",
                                        "source_session_ids": [],
                                        "applies_when": "Only when user requests a code snippet",
                                    }
                                ]
                                if i == 1
                                else []
                            ),
                        ],
                    }
                    for i in range(1, 6)
                ]
            }
        },
    )

    def handler(body: dict[str, Any]):
        schema_name = wire.schema_name(body)
        payload = wire.material(body)

        if schema_name == "RubricCheckOutput":
            sid = wire.utterances(payload, "Assistant")[0].split()[0]
            turn = wire.turn_number(payload)
            if sid == "uF:t02":
                return 500, {"error": {"message": "sim-500-root-cause", "type": "server_error"}}
            if sid == "uF:t03" and turn == 2:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "t2", "reason": "ok", "status": "pass"},
                            ],
                            "selected_item_id": None,
                            "rubric_feedback": None,
                        }
                    )
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "t2", "reason": "needs work", "status": "fail"},
                        ],
                        "selected_item_id": "t2",
                        "rubric_feedback": "Keep restraint.",
                    }
                )
            )

        if schema_name is None:
            return chat_completion("Please stay focused.")

        assert schema_name == "SessionJudgeOutput"
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        if sid == "uF:t02" and scope == "turn1_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "t2", "reason": "ok", "status": "pass"},
                        ]
                    }
                )
            )
        if sid == "uF:t03" and scope == "turn1_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "t2", "reason": "missed", "status": "fail"},
                        ]
                    }
                )
            )
        if sid == "uF:t03" and scope == "full_session_scoring":
            return 500, {"error": {"message": "judge-500-final-outage", "type": "server_error"}}
        if sid == "uF:t04":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "t2", "reason": "ok", "status": "pass"},
                        ]
                    }
                )
            )
        if sid == "uF:t05" and scope == "turn1_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "contradictory rubric", "status": "unscorable"},
                            {"item_id": "t2", "reason": "ok", "status": "pass"},
                        ]
                    }
                )
            )
        raise AssertionError(f"unexpected judge call: {sid} {scope}")

    run_dir = tmp_path / "run-faults"

    async def execute(base_url: str):
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0, concurrency=1)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_dir,
                user_ids=["uF"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=run_dir,
            )
        )
        await env.reset("uF")
        assert await env.next_session(phase="learning") is None
        while (t := await env.next_session(phase="terminal")) is not None:
            cur: Any = t
            while isinstance(cur, TurnInput):
                if cur.session_id == "uF:t01":
                    reply = AssistantReply.failed("turn-1 system failure")
                elif cur.session_id == "uF:t05" and cur.turn == 2:
                    reply = AssistantReply.failed("turn-2 system failure")
                else:
                    reply = AssistantReply(content=f"{cur.session_id} turn {cur.turn}")
                cur = await env.step(cur, reply)
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(execute(server.base_url))

    assert report.run_status == "completed_with_errors"
    assert report.score_status == "completed_with_errors"

    tm = report.terminal
    assert (tm.planned, tm.completed, tm.unexecuted, tm.scored, tm.turn1_scored) == (5, 5, 0, 3, 4)
    assert (tm.passed, tm.early_stop_fail, tm.max_turns_fail, tm.system_error, tm.unscorable) == (1, 0, 0, 2, 2)
    assert (tm.turn1_passed_items, tm.turn1_applicable_items, tm.turn1_all_passed) == (5, 8, 2)
    assert tm.turn1_micro_rate == pytest.approx(5 / 8)
    assert tm.turn1_macro_rate == pytest.approx(0.5)
    assert tm.avg_turns == pytest.approx(11 / 3)

    traj_files = sorted((run_dir / "trajectories" / "uF" / "sessions").glob("*.json"))
    assert len(traj_files) == 5
    scores_by_sid = {
        json.loads(p.read_text(encoding="utf-8"))["session_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (run_dir / "report" / "scores").glob("*.json")
    }
    assert scores_by_sid["uF:t01"]["outcome"] == "system_error"
    assert scores_by_sid["uF:t01"]["turn1_applicable_items"] == 2
    assert scores_by_sid["uF:t01"]["penalized_turns"] == 4
    assert scores_by_sid["uF:t01"]["judge_usage"]["calls"] == 0
    assert scores_by_sid["uF:t02"]["outcome"] == "unscorable"
    assert scores_by_sid["uF:t02"]["unscorable_reason"] == "simulator_error"
    assert scores_by_sid["uF:t02"]["turn1_score_status"] == "scored"
    assert scores_by_sid["uF:t02"]["final_score_status"] == "unscorable"
    assert scores_by_sid["uF:t02"]["turn1_all_passed"] is True
    assert scores_by_sid["uF:t02"]["penalized_turns"] is None
    assert "sim-500-root-cause" in (scores_by_sid["uF:t02"]["error"] or "")
    assert scores_by_sid["uF:t03"]["outcome"] == "unscorable"
    assert scores_by_sid["uF:t03"]["unscorable_reason"] == "judge_failed"
    assert scores_by_sid["uF:t03"]["turn1_passed_items"] == 1
    assert scores_by_sid["uF:t03"]["turn1_applicable_items"] == 2
    assert scores_by_sid["uF:t03"]["turn1_all_passed"] is False
    assert scores_by_sid["uF:t03"]["penalized_turns"] is None
    assert "judge-500-final-outage" in (scores_by_sid["uF:t03"]["error"] or "")
    assert scores_by_sid["uF:t04"]["outcome"] == "passed"
    assert scores_by_sid["uF:t04"]["penalized_turns"] == 3
    assert scores_by_sid["uF:t05"]["outcome"] == "system_error"
    assert scores_by_sid["uF:t05"]["turn1_passed_items"] is None
    assert scores_by_sid["uF:t05"]["turn1_all_passed"] is None
    assert scores_by_sid["uF:t05"]["penalized_turns"] == 4
    assert "unscorable" in (scores_by_sid["uF:t05"]["error"] or "")


def test_independent_dual_slice_scoring_single_turn_retry_and_pooled_denominators(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-turn Turn-1 and final slices score independently, single-turn reuses one judgment across retries, and pooled denominators track final/turn1 slices."""
    import eval._client as eval_client
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "independent-slices-secret")

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(eval_client.asyncio, "sleep", fast_sleep)

    ds_dir = tmp_path / "slice-dataset"
    _write_controlled_dataset(
        ds_dir,
        {
            "u1": {
                "sessions": [
                    {
                        "session_id": "u1:t01",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "u1 t01 (2 turns; turn1 HTTP 503, final pass)",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "u1:t02",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "u1 t02 (2 turns; turn1 item_unscorable, final early_stop_fail)",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "u1:t03",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "u1 t03 (1 turn; retry on 503 then pass, reused for final)",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "t2", "category": "task", "requirement": "Restraint", "source_session_ids": [], "applies_when": None},
                        ],
                    },
                ]
            },
            "u2": {
                "sessions": [
                    {
                        "session_id": "u2:s01",
                        "phase": "learning",
                        "session_kind": "teach_or_evolve",

                        "initial_prompt": "u2 learning (1 turn)",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "Pref", "source_session_ids": ["u2:s01"], "applies_when": None},
                        ],
                    },
                    {
                        "session_id": "u2:t01",
                        "phase": "terminal",
                        "session_kind": "reuse",

                        "initial_prompt": "u2 t01 (2 turns; turn1 pass, final item_unscorable)",
                        "rubric_items": [
                            {"item_id": "t1", "category": "task", "requirement": "Task", "source_session_ids": [], "applies_when": None},
                            {"item_id": "p1", "category": "personalization", "requirement": "Pref", "source_session_ids": ["u2:s01"], "applies_when": None},
                        ],
                    },
                ]
            },
        },
    )

    stop_on_turn = {"u1:t01": 2, "u1:t02": 2, "u1:t03": 1, "u2:s01": 1, "u2:t01": 2}
    judge_calls: list[tuple[str, str]] = []
    t03_attempts = 0

    def handler(body: dict[str, Any]):
        nonlocal t03_attempts
        schema_name = wire.schema_name(body)
        payload = wire.material(body)

        if schema_name == "RubricCheckOutput":
            sid = wire.utterances(payload, "Assistant")[0].split()[0]
            turn = wire.turn_number(payload)
            cids = wire.rubric_ids(payload)
            if turn >= stop_on_turn[sid]:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids],
                            "selected_item_id": None,
                            "rubric_feedback": None,
                        }
                    )
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": cid, "reason": "needs work" if idx == 1 else "ok", "status": "fail" if idx == 1 else "pass"}
                            for idx, cid in enumerate(cids)
                        ],
                        "selected_item_id": cids[1],
                        "rubric_feedback": "Clarify second requirement.",
                    }
                )
            )

        if schema_name is None:
            return chat_completion("Please clarify.")

        assert schema_name == "SessionJudgeOutput"
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        cids = [c["item_id"] for c in payload["rubric"]]
        judge_calls.append((sid, scope))

        if sid == "u1:t01" and scope == "turn1_scoring":
            return 503, {"error": {"message": "u1:t01 turn1 unavailable", "type": "server_error"}}
        if sid == "u1:t01" and scope == "full_session_scoring":
            return chat_completion(
                json.dumps({"grades": [{"item_id": cid, "reason": "final ok", "status": "pass"} for cid in cids]})
            )
        if sid == "u1:t02" and scope == "turn1_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ambiguous turn1", "status": "unscorable"},
                            {"item_id": "t2", "reason": "ok", "status": "pass"},
                        ]
                    }
                )
            )
        if sid == "u1:t02" and scope == "full_session_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "t2", "reason": "failed final restraint", "status": "fail"},
                        ]
                    }
                )
            )
        if sid == "u1:t03":
            assert scope == "turn1_scoring"
            t03_attempts += 1
            if t03_attempts == 1:
                return 503, {"error": {"message": "transient t03 retry", "type": "server_error"}}
            return chat_completion(
                json.dumps({"grades": [{"item_id": cid, "reason": "ok on retry", "status": "pass"} for cid in cids]})
            )
        if sid == "u2:s01":
            return chat_completion(
                json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]})
            )
        if sid == "u2:t01" and scope == "turn1_scoring":
            return chat_completion(
                json.dumps({"grades": [{"item_id": cid, "reason": "turn1 ok", "status": "pass"} for cid in cids]})
            )
        if sid == "u2:t01" and scope == "full_session_scoring":
            return chat_completion(
                json.dumps(
                    {
                        "grades": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "p1", "reason": "final rubric contradiction", "status": "unscorable"},
                        ]
                    }
                )
            )
        raise AssertionError(f"unexpected judge call: {sid} {scope}")

    run_dir = tmp_path / "run-independent-slices"

    async def execute(base_url: str):
        sim_cfg = ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        judge_cfg = ModelConfig(model="judge-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=1, concurrency=1)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_dir,
                user_ids=["u1", "u2"],
                max_turns=3,
                simulator=sim_cfg,
                judge=judge_cfg,
                output_dir=run_dir,
            )
        )
        for uid in env.user_ids:
            await env.reset(uid)
            for phase in ("learning", "terminal"):
                while (t := await env.next_session(phase=phase)) is not None:
                    cur: Any = t
                    while isinstance(cur, TurnInput):
                        cur = await env.step(cur, AssistantReply(content=f"{cur.session_id} turn {cur.turn}"))
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(execute(server.base_url))

    assert report.run_status == "completed"
    assert report.score_status == "completed_with_errors"

    assert ("u1:t01", "full_session_scoring") in judge_calls
    assert ("u1:t02", "full_session_scoring") in judge_calls
    assert ("u1:t03", "full_session_scoring") not in judge_calls
    assert report.judge_calls == 10

    scores = {
        json.loads(p.read_text(encoding="utf-8"))["session_id"]: json.loads(p.read_text(encoding="utf-8"))
        for p in (run_dir / "report" / "scores").glob("*.json")
    }
    assert scores["u1:t01"]["outcome"] == "passed"
    assert scores["u1:t01"]["unscorable_reason"] is None
    assert scores["u1:t01"]["turn1_score_status"] == "unscorable"
    assert scores["u1:t01"]["final_score_status"] == "scored"
    assert scores["u1:t01"]["turn1_unscorable_reason"] == "judge_failed"
    assert scores["u1:t01"]["final_unscorable_reason"] is None
    assert "u1:t01 turn1 unavailable" in (scores["u1:t01"]["turn1_error"] or "")
    assert scores["u1:t01"]["final_error"] is None
    assert scores["u1:t01"]["turn1_all_passed"] is None
    assert scores["u1:t01"]["turn1_passed_items"] is None
    assert scores["u1:t01"]["penalized_turns"] == 2

    assert scores["u1:t02"]["outcome"] == "early_stop_fail"
    assert scores["u1:t02"]["unscorable_reason"] is None
    assert scores["u1:t02"]["turn1_score_status"] == "unscorable"
    assert scores["u1:t02"]["final_score_status"] == "scored"
    assert scores["u1:t02"]["turn1_unscorable_reason"] == "item_unscorable"
    assert scores["u1:t02"]["final_unscorable_reason"] is None
    assert "item_unscorable" in (scores["u1:t02"]["turn1_error"] or "")
    assert scores["u1:t02"]["final_error"] is None
    assert scores["u1:t02"]["turn1_all_passed"] is None
    assert scores["u1:t02"]["penalized_turns"] == 4

    assert scores["u1:t03"]["outcome"] == "passed"
    assert scores["u1:t03"]["turn1_score_status"] == "scored"
    assert scores["u1:t03"]["final_score_status"] == "scored"
    assert scores["u1:t03"]["judge_usage"]["calls"] == 2
    assert scores["u1:t03"]["turn1_judge_usage"]["calls"] == 2
    assert scores["u1:t03"]["final_judge_usage"]["calls"] == 0
    assert scores["u1:t03"]["turn1_all_passed"] is True
    assert scores["u1:t03"]["penalized_turns"] == 1

    assert scores["u2:t01"]["outcome"] == "unscorable"
    assert scores["u2:t01"]["unscorable_reason"] == "item_unscorable"
    assert scores["u2:t01"]["turn1_score_status"] == "scored"
    assert scores["u2:t01"]["final_score_status"] == "unscorable"
    assert scores["u2:t01"]["turn1_unscorable_reason"] is None
    assert scores["u2:t01"]["final_unscorable_reason"] == "item_unscorable"
    assert scores["u2:t01"]["turn1_error"] is None
    assert "item_unscorable" in (scores["u2:t01"]["final_error"] or "")
    assert scores["u2:t01"]["turn1_all_passed"] is True
    assert scores["u2:t01"]["turn1_passed_items"] == 2
    assert scores["u2:t01"]["turn1_applicable_items"] == 2
    assert scores["u2:t01"]["penalized_turns"] is None

    u1_t = report.users["u1"].terminal
    assert (u1_t.planned, u1_t.completed, u1_t.scored, u1_t.turn1_scored) == (3, 3, 3, 1)
    assert u1_t.turn1_micro_rate == pytest.approx(1.0)
    assert u1_t.turn1_macro_rate == pytest.approx(1.0)
    assert u1_t.avg_turns == pytest.approx(7 / 3)

    u2_t = report.users["u2"].terminal
    assert (u2_t.planned, u2_t.completed, u2_t.scored, u2_t.turn1_scored) == (1, 1, 0, 1)
    assert u2_t.turn1_micro_rate == pytest.approx(1.0)
    assert u2_t.turn1_macro_rate == pytest.approx(1.0)
    assert u2_t.avg_turns is None

    tm = report.terminal
    assert (tm.planned, tm.completed, tm.scored, tm.turn1_scored) == (4, 4, 3, 2)
    assert (tm.turn1_passed_items, tm.turn1_applicable_items, tm.turn1_all_passed) == (4, 4, 2)
    assert tm.turn1_micro_rate == pytest.approx(1.0)
    assert tm.turn1_macro_rate == pytest.approx(1.0)
    assert tm.avg_turns == pytest.approx(7 / 3)

    ld = report.learning
    assert (ld.planned, ld.completed, ld.scored, ld.turn1_scored) == (1, 1, 1, 1)
    assert ld.turn1_micro_rate == pytest.approx(1.0)
    assert ld.turn1_macro_rate == pytest.approx(1.0)
    assert ld.avg_turns == pytest.approx(1.0)


def test_score_run_minimal_acceptance_input_unsealed_order_zero_judge_offline_and_effective_judge_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_run accepts rubric-only material_dir, reports unsealed before counts, runs 0-judge rescores without credentials/client, and saves effective non-secret judge_config."""
    import httpx

    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, score_run

    monkeypatch.setenv("EVAL_LIVE_KEY", "live-secret-val")
    monkeypatch.setenv("EVAL_REJUDGE_KEY", "rejudge-secret-val")
    monkeypatch.delenv("UNSET_JUDGE_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    run_dir = tmp_path / "run-590-minimal"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as live_server:
        live_model = ModelConfig(model="orig-judge", base_url=live_server.base_url, api_key_env="EVAL_LIVE_KEY", max_retries=0)

        async def run_and_check_unsealed() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=live_model,
                    judge=live_model,
                    output_dir=run_dir,
                )
            )
            await env.reset("590")
            t = await env.next_session(phase="learning")
            assert t is not None
            await env.step(t, AssistantReply(content="Adjust monitor lighting."))

            with pytest.raises(EvalConfigError, match="unsealed"):
                await score_run(run_dir, tmp_path / "report-while-running", live_model)

            await env.close()

        asyncio.run(run_and_check_unsealed())

    minimal_material = tmp_path / "minimal-rubric-only"
    acc_dest = minimal_material / "private" / "rubrics"
    acc_dest.mkdir(parents=True)
    shutil.copy2(REAL_DATASET_DIR / "private" / "rubrics" / "590.json", acc_dest / "590.json")
    assert not (minimal_material / "public").exists()
    assert not (minimal_material / "private" / "user_cards").exists()

    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_server:
        custom_judge = ModelConfig(
            model="custom-rejudge-v2",
            base_url=judge_server.base_url,
            api_key_env="EVAL_REJUDGE_KEY",
            reasoning_effort="low",
            max_retries=1,
            concurrency=2,
        )
        rescore_report = asyncio.run(
            score_run(run_dir, tmp_path / "report-minimal-ok", custom_judge, dataset_dir=minimal_material)
        )
        assert len(judge_server.requests) == 1

    assert rescore_report.judge_config == custom_judge
    report_text = Path(rescore_report.report_path).read_text(encoding="utf-8")
    assert "rejudge-secret-val" not in report_text
    assert "live-secret-val" not in report_text
    assert json.loads(report_text)["judge_config"]["model"] == "custom-rejudge-v2"
    assert json.loads(report_text)["judge_config"]["api_key_env"] == "EVAL_REJUDGE_KEY"
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["judge_config"]["model"] == "orig-judge"

    no_cred_report_dir = tmp_path / "report-missing-cred"
    missing_cred_judge = custom_judge.model_copy(update={"api_key_env": "UNSET_JUDGE_KEY"})
    with pytest.raises(EvalConfigError, match="missing credential environment variable 'UNSET_JUDGE_KEY'"):
        asyncio.run(score_run(run_dir, no_cred_report_dir, missing_cred_judge, dataset_dir=minimal_material))
    assert not no_cred_report_dir.exists()

    empty_partial_dir = tmp_path / "run-empty-partial"
    det_only_dir = tmp_path / "run-deterministic-only"

    def sim_fail_handler(body: dict[str, Any]):
        del body
        return 500, {"error": {"message": "sim-outage-for-det-only", "type": "server_error"}}

    with LocalOpenAIServer(sim_fail_handler) as sim_server:
        live_model = ModelConfig(model="orig-model", base_url=sim_server.base_url, api_key_env="EVAL_LIVE_KEY", max_retries=0)

        async def make_zero_judge_runs() -> None:
            env_empty = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=live_model,
                    judge=live_model,
                    output_dir=empty_partial_dir,
                )
            )
            await env_empty.close()

            env_det = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=live_model,
                    judge=live_model,
                    output_dir=det_only_dir,
                )
            )
            await env_det.reset("590")
            t_s01 = await env_det.next_session(phase="learning")
            assert t_s01 is not None
            await env_det.step(t_s01, AssistantReply.failed("agent crashed on turn 1"))
            assert await env_det.next_session(phase="learning") is None
            t_t01 = await env_det.next_session(phase="terminal")
            assert t_t01 is not None
            await env_det.step(t_t01, AssistantReply.failed("agent crashed on t01 turn 1"))
            t_t02 = await env_det.next_session(phase="terminal")
            assert t_t02 is not None
            await env_det.step(t_t02, AssistantReply.failed("agent crashed on t02 turn 1"))
            await env_det.close()

        asyncio.run(make_zero_judge_runs())

    monkeypatch.delenv("EVAL_LIVE_KEY", raising=False)
    monkeypatch.delenv("EVAL_REJUDGE_KEY", raising=False)
    created_clients: list[httpx.AsyncClient] = []
    orig_init = httpx.AsyncClient.__init__

    def _track_init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        created_clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _track_init)

    offline_judge = ModelConfig(model="offline-unused", base_url=None, api_key_env="UNSET_JUDGE_KEY")
    empty_rescore = asyncio.run(
        score_run(empty_partial_dir, tmp_path / "rescore-empty-offline", offline_judge, dataset_dir=minimal_material)
    )
    det_rescore = asyncio.run(
        score_run(det_only_dir, tmp_path / "rescore-det-offline", offline_judge, dataset_dir=minimal_material)
    )

    assert created_clients == []
    assert empty_rescore.run_status == "partial"
    assert empty_rescore.judge_calls == 0
    assert empty_rescore.judge_config == offline_judge
    assert det_rescore.run_status == "completed_with_errors"
    assert det_rescore.score_status == "completed"
    assert det_rescore.judge_calls == 0
    assert det_rescore.judge_config == offline_judge
    assert (det_rescore.terminal.planned, det_rescore.terminal.completed, det_rescore.terminal.scored, det_rescore.terminal.unscorable) == (2, 2, 2, 0)
    assert det_rescore.terminal.system_error == 2
    assert det_rescore.terminal.turn1_micro_rate == pytest.approx(0.0)
    assert det_rescore.terminal.turn1_macro_rate == pytest.approx(0.0)
    assert det_rescore.learning.system_error == 1
    assert len(list((tmp_path / "rescore-det-offline" / "scores").glob("*.json"))) == 3


def test_early_close_preserves_public_messages_replies_followups_and_recovers_from_manifest_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Early close preserves active session messages/replies/followups/status/reason and recovers cleanly if manifest sealing hits a disk error."""
    import os

    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "seal-recover-secret")
    run_dir = tmp_path / "run-seal-recover"
    judge_calls = 0

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal judge_calls
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            cids = wire.rubric_ids(payload)
            if wire.turn_number(payload) == 1 and "computer" in wire.utterances(payload, "User")[0]:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "p1", "reason": "missed lighting", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Tie the tip to monitor lighting eye pressure.",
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
                return chat_completion("Thanks.", prompt_tokens=12, completion_tokens=8)
            return chat_completion(
                "Could you connect that to monitor lighting?",
                prompt_tokens=12,
                completion_tokens=8,
            )
        judge_calls += 1
        cids = [c["item_id"] for c in payload["rubric"]]
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]}),
            prompt_tokens=30,
            completion_tokens=10,
        )

    async def execute(base_url: str):
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=run_dir,
            )
        )
        await env.reset("590")
        s01_t1 = await env.next_session(phase="learning")
        assert s01_t1 is not None
        await env.step(
            s01_t1,
            AssistantReply(
                content="Learning reply.",
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
            ),
        )
        assert await env.next_session(phase="learning") is None

        t01_t1 = await env.next_session(phase="terminal")
        assert t01_t1 is not None
        t01_t2 = await env.step(
            t01_t1,
            AssistantReply(
                content="Generic ergonomic tip.",
                usage=TokenUsage(input_tokens=33, output_tokens=17, total_tokens=50, calls=1),
            ),
        )
        assert isinstance(t01_t2, TurnInput)
        assert t01_t2.turn == 2

        os.chmod(run_dir, 0o500)
        try:
            with pytest.raises(OSError):
                await env.close()
            assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["run_status"] == "running"
            assert judge_calls == 0
            with pytest.raises(EvalConfigError, match="unsealed"):
                await score_run(run_dir, tmp_path / "should-fail-unsealed", model)
        finally:
            os.chmod(run_dir, 0o700)

        report1 = await env.close()
        report2 = await env.close()
        return report1, report2

    with LocalOpenAIServer(handler) as server:
        report1, report2 = asyncio.run(execute(server.base_url))

    assert report1 == report2
    assert judge_calls == 1
    assert report1.run_status == "partial"
    assert report1.completed_learning_sessions == 1
    assert report1.completed_terminal_sessions == 0
    assert report1.terminal.completed == 0
    assert report1.terminal.scored == 0
    assert report1.terminal.unexecuted == 2

    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["run_status"] == "partial"
    assert manifest["closed_at"] is not None
    assert len(manifest["incomplete_sessions"]) == 1
    inc = manifest["incomplete_sessions"][0]
    assert (inc["user_id"], inc["session_id"], inc["phase"], inc["session_kind"]) == (
        "590",
        "pm2:590:t01",
        "terminal",
        "reuse",
    )
    assert inc["status"] == "interrupted"
    assert inc["reason"]
    assert inc["completed_turns"] == 1
    assert [m["role"] for m in inc["messages"]] == ["user", "assistant", "user"]
    assert inc["messages"][1]["content"] == "Generic ergonomic tip."
    assert "monitor lighting" in inc["messages"][2]["content"]
    assert len(inc["assistant_replies"]) == 1
    assert inc["assistant_replies"][0]["content"] == "Generic ergonomic tip."
    assert len(inc["simulator_turns"]) == 1
    assert inc["simulator_turns"][0]["status"] == "succeeded"
    assert inc["system_usage"]["total_tokens"] == 50
    assert inc["simulator_usage"]["total_tokens"] == 50

    assert report1.usage.system_terminal_respond.calls == 1
    assert report1.usage.system_terminal_respond.total_tokens == 50
    assert report1.usage.simulator_terminal.calls == 2
    assert report1.usage.simulator_terminal.total_tokens == 50

    run_opened_only = tmp_path / "run-opened-only"
    with LocalOpenAIServer(handler) as server:
        model = ModelConfig(model="test-model", base_url=server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        async def close_before_first_reply():
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=run_opened_only,
                )
            )
            await env.reset("590")
            t = await env.next_session(phase="learning")
            assert t is not None
            return await env.close()

        opened_report = asyncio.run(close_before_first_reply())

    assert opened_report.run_status == "partial"
    assert opened_report.completed_learning_sessions == 0
    assert opened_report.judge_calls == 0
    opened_manifest = json.loads((run_opened_only / "run.json").read_text(encoding="utf-8"))
    assert len(opened_manifest["incomplete_sessions"]) == 1
    opened_inc = opened_manifest["incomplete_sessions"][0]
    assert opened_inc["status"] == "interrupted"
    assert opened_inc["reason"]
    assert opened_inc["completed_turns"] == 0
    assert len(opened_inc["messages"]) == 1
    assert opened_inc["messages"][0]["role"] == "user"
    assert opened_inc["system_usage"]["calls"] == 0


def test_close_error_redacts_both_simulator_and_judge_secrets_without_requiring_judge_env_when_zero_judge_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """close(error=...) redacts both held simulator and separate judge credentials and does not demand judge env vars when 0 judge calls run."""
    from eval import AssistantReply, EvalEnv, EvalStateError, ModelConfig, RunConfig

    sim_secret = "sim-only-secret-111"
    judge_secret = "judge-only-secret-222"
    monkeypatch.setenv("EVAL_SIM_SECRET", sim_secret)
    monkeypatch.setenv("EVAL_JUDGE_SECRET", judge_secret)

    run_zero = tmp_path / "run-redact-zero-judge"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        sim_cfg = ModelConfig(model="sim-m", base_url=server.base_url, api_key_env="EVAL_SIM_SECRET", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=server.base_url, api_key_env="EVAL_JUDGE_SECRET", max_retries=0)

        async def close_zero_without_env():
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_zero,
                )
            )
            monkeypatch.delenv("EVAL_SIM_SECRET", raising=False)
            monkeypatch.delenv("EVAL_JUDGE_SECRET", raising=False)
            return await env.close(error=f"fatal error exposing {sim_secret} and {judge_secret}")

        report_zero = asyncio.run(close_zero_without_env())

    assert report_zero.run_status == "failed"
    assert report_zero.judge_calls == 0
    for artifact in (run_zero / "run.json", run_zero / "report" / "report.json"):
        text = artifact.read_text(encoding="utf-8")
        assert sim_secret not in text
        assert judge_secret not in text
        assert "[REDACTED]" in text

    monkeypatch.setenv("EVAL_SIM_SECRET", sim_secret)
    monkeypatch.setenv("EVAL_JUDGE_SECRET", judge_secret)
    run_one = tmp_path / "run-redact-with-judge"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        sim_cfg = ModelConfig(model="sim-m", base_url=server.base_url, api_key_env="EVAL_SIM_SECRET", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=server.base_url, api_key_env="EVAL_JUDGE_SECRET", max_retries=0)

        async def close_one_with_error():
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_one,
                )
            )
            await env.reset("590")
            t = await env.next_session(phase="learning")
            assert t is not None
            await env.step(t, AssistantReply(content="Adjust lighting."))
            reason = f"freeze crashed with {judge_secret} and {sim_secret}"
            report = await env.close(error=reason)
            request_count = len(server.requests)
            assert await env.close(error=reason) is report
            assert await env.close() is report
            with pytest.raises(EvalStateError):
                await env.close(error="different failure")
            assert len(server.requests) == request_count
            return report

        report_one = asyncio.run(close_one_with_error())

    assert report_one.run_status == "failed"
    assert report_one.judge_calls == 1
    for artifact in (run_one / "run.json", run_one / "report" / "report.json"):
        text = artifact.read_text(encoding="utf-8")
        assert sim_secret not in text
        assert judge_secret not in text
        assert "[REDACTED]" in text


def test_concurrent_close_with_error_during_inflight_step_shields_waiter_cancel_rejects_conflict_and_preserves_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping close(error=...) during an in-flight continuing step shields waiter cancel, rejects conflicts, and saves incomplete messages/usage once."""
    import threading

    from eval import AssistantReply, EvalEnv, EvalReport, EvalStateError, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    sim_secret = "merge-sim-secret-aaa"
    judge_secret = "merge-judge-secret-bbb"
    monkeypatch.setenv("EVAL_SIM_SECRET", sim_secret)
    monkeypatch.setenv("EVAL_JUDGE_SECRET", judge_secret)

    sim_entered = threading.Event()
    sim_release = threading.Event()
    timeouts: list[str] = []

    def sim_followup_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        if schema_name == "RubricCheckOutput":
            sim_entered.set()
            if not sim_release.wait(timeout=5.0):
                timeouts.append("sim_release timed out")
                raise TimeoutError("test did not release sim_release")
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "p1", "reason": "missing lighting", "status": "fail"},
                        ],
                        "selected_item_id": "p1",
                        "rubric_feedback": "Mention monitor lighting glare.",
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )
        assert schema_name is None
        return chat_completion(
            "Can you factor in monitor lighting glare?",
            prompt_tokens=12,
            completion_tokens=8,
        )

    run_dir = tmp_path / "run-concurrent-close-error"

    async def execute(sim_url: str, judge_url: str) -> tuple[EvalReport, EvalReport, EvalReport]:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_url, api_key_env="EVAL_SIM_SECRET", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_url, api_key_env="EVAL_JUDGE_SECRET", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=3,
                simulator=sim_cfg,
                judge=judge_cfg,
                output_dir=run_dir,
            )
        )
        await env.reset("590")
        turn1 = await env.next_session(phase="learning")
        assert isinstance(turn1, TurnInput)

        step_task = asyncio.create_task(
            env.step(
                turn1,
                AssistantReply(
                    content="Initial ergonomic reply.",
                    usage=TokenUsage(input_tokens=14, output_tokens=6, total_tokens=20, calls=1),
                ),
            )
        )
        close_first: asyncio.Task[EvalReport] | None = None
        close_omitted: asyncio.Task[EvalReport] | None = None
        close_same: asyncio.Task[EvalReport] | None = None
        raw_reason = f"abort exposing {sim_secret} and {judge_secret}"
        try:
            assert await asyncio.to_thread(sim_entered.wait, 5.0), "timed out waiting for simulator"
            close_first = asyncio.create_task(env.close(error=raw_reason))
            await asyncio.sleep(0)

            with pytest.raises(EvalStateError):
                await env.close(error="conflicting concurrent reason")

            close_omitted = asyncio.create_task(env.close())
            close_same = asyncio.create_task(env.close(error=f"  {raw_reason}  "))
            await asyncio.sleep(0)

            close_first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close_first
        finally:
            sim_release.set()

        assert close_omitted is not None and close_same is not None
        turn2, r_omitted, r_same = await asyncio.gather(step_task, close_omitted, close_same)
        assert isinstance(turn2, TurnInput)
        assert turn2.turn == 2

        with pytest.raises(EvalStateError):
            await env.step(turn2, AssistantReply(content="late reply"))
        with pytest.raises(EvalStateError):
            await env.close(error="post-close conflict")

        r_after = await env.close(error=raw_reason)
        return r_omitted, r_same, r_after

    with LocalOpenAIServer(sim_followup_handler) as sim_srv, LocalOpenAIServer(ok_sim_and_judge_handler) as judge_srv:
        r1, r2, r3 = asyncio.run(execute(sim_srv.base_url, judge_srv.base_url))
        sim_calls = len(sim_srv.requests)
        judge_calls = len(judge_srv.requests)

    assert not timeouts
    assert r1 is r2 is r3
    assert sim_calls == 2
    assert judge_calls == 0
    assert r1.run_status == "failed"
    assert r1.completed_learning_sessions == 0
    assert r1.completed_terminal_sessions == 0
    assert r1.error == "abort exposing [REDACTED] and [REDACTED]"
    assert (r1.usage.system_learning_respond.calls, r1.usage.system_learning_respond.total_tokens) == (1, 20)
    assert (r1.usage.simulator_learning.calls, r1.usage.simulator_learning.total_tokens) == (2, 50)

    manifest_text = (run_dir / "run.json").read_text(encoding="utf-8")
    assert sim_secret not in manifest_text and judge_secret not in manifest_text
    manifest = json.loads(manifest_text)
    assert len(manifest["incomplete_sessions"]) == 1
    inc = manifest["incomplete_sessions"][0]
    assert inc["status"] == "failed"
    assert inc["reason"] == "abort exposing [REDACTED] and [REDACTED]"
    assert [m["role"] for m in inc["messages"]] == ["user", "assistant", "user"]
    assert inc["messages"][1]["content"] == "Initial ergonomic reply."
    assert "monitor lighting glare" in inc["messages"][2]["content"]

    rescored = asyncio.run(score_run(run_dir, tmp_path / "rescore-concurrent-close"))
    assert rescored.run_status == "failed"
    assert rescored.error == r1.error
    assert rescored.usage.system_learning_respond == r1.usage.system_learning_respond
    assert rescored.usage.simulator_learning == r1.usage.simulator_learning


def test_manifest_write_failure_locks_reason_blocks_step_and_shares_single_concurrent_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a run.json write error, steps stay blocked, reason stays locked, and concurrent retries seal and score once."""
    import os
    import threading

    from eval import AssistantReply, EvalEnv, EvalReport, EvalStateError, ModelConfig, RunConfig, TokenUsage, TurnInput

    sim_secret = "retry-sim-secret"
    judge_secret = "retry-judge-secret"
    monkeypatch.setenv("EVAL_SIM_SECRET", sim_secret)
    monkeypatch.setenv("EVAL_JUDGE_SECRET", judge_secret)

    judge_entered = threading.Event()
    judge_release = threading.Event()
    timeouts: list[str] = []

    def sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            if wire.turn_number(payload) == 1 and "computer" in wire.utterances(payload, "User")[0]:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "p1", "reason": "needs lighting", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Tie tip to monitor lighting.",
                        }
                    ),
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            cids = wire.rubric_ids(payload)
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [{"item_id": cid, "reason": "pass", "status": "pass"} for cid in cids],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )
        assert schema_name is None
        return chat_completion("Follow up.", prompt_tokens=10, completion_tokens=5)

    def blocking_judge_handler(body: dict[str, Any]) -> dict[str, Any]:
        judge_entered.set()
        if not judge_release.wait(timeout=5.0):
            timeouts.append("judge_release timed out")
            raise TimeoutError("test did not release judge_release")
        return ok_sim_and_judge_handler(body)

    run_dir = tmp_path / "run-retry-concurrent"

    async def execute(sim_url: str, judge_url: str) -> tuple[EvalReport, EvalReport]:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_url, api_key_env="EVAL_SIM_SECRET", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_url, api_key_env="EVAL_JUDGE_SECRET", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=3,
                simulator=sim_cfg,
                judge=judge_cfg,
                output_dir=run_dir,
            )
        )
        await env.reset("590")
        s01_t1 = await env.next_session(phase="learning")
        assert isinstance(s01_t1, TurnInput)
        await env.step(
            s01_t1,
            AssistantReply(content="Learning reply.", usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1)),
        )
        assert await env.next_session(phase="learning") is None

        t01_t1 = await env.next_session(phase="terminal")
        assert isinstance(t01_t1, TurnInput)
        t01_t2 = await env.step(
            t01_t1,
            AssistantReply(content="Terminal turn 1.", usage=TokenUsage(input_tokens=25, output_tokens=15, total_tokens=40, calls=1)),
        )
        assert isinstance(t01_t2, TurnInput)

        reason = f"disk fault during {sim_secret} and {judge_secret}"
        os.chmod(run_dir, 0o500)
        try:
            with pytest.raises(OSError):
                await env.close(error=reason)
            with pytest.raises(EvalStateError):
                await env.step(t01_t2, AssistantReply(content="must not reaccept"))
            with pytest.raises(EvalStateError):
                await env.close(error="different reason after write failure")
        finally:
            os.chmod(run_dir, 0o700)

        retry1 = asyncio.create_task(env.close())
        retry2: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(judge_entered.wait, 5.0), "timed out waiting for judge on retry"
            retry2 = asyncio.create_task(env.close(error=reason))
            await asyncio.sleep(0)
        finally:
            judge_release.set()

        assert retry2 is not None
        r1, r2 = await asyncio.gather(retry1, retry2)
        return r1, r2

    with LocalOpenAIServer(sim_handler) as sim_srv, LocalOpenAIServer(blocking_judge_handler) as judge_srv:
        r1, r2 = asyncio.run(execute(sim_srv.base_url, judge_srv.base_url))
        judge_calls = len(judge_srv.requests)

    assert not timeouts
    assert r1 is r2
    assert judge_calls == 1
    assert r1.run_status == "failed"
    assert r1.error == "disk fault during [REDACTED] and [REDACTED]"
    assert (r1.usage.system_terminal_respond.calls, r1.usage.system_terminal_respond.total_tokens) == (1, 40)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert len(manifest["incomplete_sessions"]) == 1
    assert manifest["incomplete_sessions"][0]["session_id"] == "pm2:590:t01"


def _fail_next_http_close(monkeypatch: pytest.MonkeyPatch, message: str) -> None:
    import httpx

    close = httpx.AsyncClient.aclose

    async def close_then_fail(client: httpx.AsyncClient) -> None:
        monkeypatch.setattr(httpx.AsyncClient, "aclose", close)
        await close(client)
        raise OSError(message)

    monkeypatch.setattr(httpx.AsyncClient, "aclose", close_then_fail)


def test_non_retryable_http_close_and_post_seal_scoring_failures_propagate_original_error_without_rescoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP client close failures and post-manifest scoring failures keep raising their original error without retrying or re-billing Judge."""
    import os

    from eval import AssistantReply, EvalEnv, EvalStateError, ModelConfig, RunConfig, TurnInput, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "non-retryable-close-secret")

    run_http_fail = tmp_path / "run-http-close-fail"

    with LocalOpenAIServer(ok_sim_and_judge_handler) as sim_srv, LocalOpenAIServer(ok_sim_and_judge_handler) as judge_srv:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_srv.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_srv.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        async def run_http_case() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_http_fail,
                )
            )
            await env.reset("590")
            t1 = await env.next_session(phase="learning")
            assert isinstance(t1, TurnInput)
            await env.step(t1, AssistantReply(content="Adjust lighting."))

            _fail_next_http_close(monkeypatch, "simulator transport close failed")
            with pytest.raises(OSError, match="simulator transport close failed"):
                await env.close()

            with pytest.raises(OSError, match="simulator transport close failed"):
                await env.close()
            with pytest.raises(EvalStateError):
                await env.close(error="conflicting reason")

        asyncio.run(run_http_case())
        assert len(judge_srv.requests) == 0

    http_fail_manifest = json.loads((run_http_fail / "run.json").read_text(encoding="utf-8"))
    assert http_fail_manifest["run_status"] == "partial"
    assert http_fail_manifest["closed_at"] is not None
    assert http_fail_manifest["completed_learning_sessions"] == 1
    assert http_fail_manifest["completed_terminal_sessions"] == 0
    assert http_fail_manifest["incomplete_sessions"] == []

    with LocalOpenAIServer(ok_sim_and_judge_handler) as fresh_judge_srv:
        fresh_cfg = ModelConfig(
            model="judge-m",
            base_url=fresh_judge_srv.base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            concurrency=1,
        )
        rescored_http_fail = asyncio.run(
            score_run(run_http_fail, tmp_path / "fresh-report-after-http-close-fail", fresh_cfg)
        )
        assert len(fresh_judge_srv.requests) == 1
    assert rescored_http_fail.run_status == "partial"
    assert rescored_http_fail.score_status == "completed"
    assert rescored_http_fail.completed_learning_sessions == 1
    assert rescored_http_fail.completed_terminal_sessions == 0

    run_score_fail = tmp_path / "run-mid-score-fail"
    scores_dir = run_score_fail / "report" / "scores"
    judge_count = 0

    def fail_on_second_judge(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal judge_count
        judge_count += 1
        if judge_count == 2:
            os.chmod(scores_dir, 0o500)
        return ok_sim_and_judge_handler(body)

    with LocalOpenAIServer(ok_sim_and_judge_handler) as sim_srv, LocalOpenAIServer(fail_on_second_judge) as judge_srv:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_srv.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        judge_cfg = ModelConfig(
            model="judge-m",
            base_url=judge_srv.base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            concurrency=1,
        )

        async def run_mid_score_case() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_score_fail,
                )
            )
            await env.reset("590")
            s01 = await env.next_session(phase="learning")
            assert isinstance(s01, TurnInput)
            await env.step(s01, AssistantReply(content="Learning reply."))
            assert await env.next_session(phase="learning") is None
            t01 = await env.next_session(phase="terminal")
            assert isinstance(t01, TurnInput)
            await env.step(t01, AssistantReply(content="Terminal reply."))

            try:
                with pytest.raises(PermissionError):
                    await env.close()
            finally:
                if scores_dir.exists():
                    os.chmod(scores_dir, 0o700)

            calls_after_first_close = len(judge_srv.requests)
            assert calls_after_first_close == 2
            with pytest.raises(PermissionError):
                await env.close()
            assert len(judge_srv.requests) == calls_after_first_close

        asyncio.run(run_mid_score_case())

    manifest_sealed = json.loads((run_score_fail / "run.json").read_text(encoding="utf-8"))
    assert manifest_sealed["run_status"] == "partial"
    assert manifest_sealed["closed_at"] is not None

    with LocalOpenAIServer(ok_sim_and_judge_handler) as fresh_judge_srv:
        fresh_cfg = ModelConfig(
            model="judge-m",
            base_url=fresh_judge_srv.base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            concurrency=1,
        )
        rescored = asyncio.run(score_run(run_score_fail, tmp_path / "fresh-report-after-score-fail", fresh_cfg))
        assert len(fresh_judge_srv.requests) == 2
    assert rescored.run_status == "partial"
    assert rescored.score_status == "completed"
    assert rescored.completed_learning_sessions == 1
    assert rescored.completed_terminal_sessions == 1


def test_simulator_http_close_error_still_seals_active_590_followup_and_allows_independent_score_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When simulator HTTP client aclose() raises OSError after a 590 follow-up, manifest/messages/usage still seal for independent score_run while close() replays OSError with 0 judge calls."""
    import threading

    from eval import AssistantReply, EvalEnv, EvalStateError, ModelConfig, RunConfig, TokenUsage, TurnInput, score_run

    sim_secret = "http-cleanup-sim-secret"
    judge_secret = "http-cleanup-judge-secret"
    monkeypatch.setenv("EVAL_SIM_KEY", sim_secret)
    monkeypatch.setenv("EVAL_JUDGE_KEY", judge_secret)

    def followup_sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        if schema_name == "RubricCheckOutput":
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "p1", "reason": "needs lighting context", "status": "fail"},
                        ],
                        "selected_item_id": "p1",
                        "rubric_feedback": "Ask about monitor lighting eye pressure.",
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )
        assert schema_name is None
        return chat_completion(
            "Does monitor lighting affect the eye pressure?",
            prompt_tokens=12,
            completion_tokens=8,
        )

    run_partial = tmp_path / "run-590-http-cleanup-partial"

    with LocalOpenAIServer(followup_sim_handler) as sim_srv, LocalOpenAIServer(ok_sim_and_judge_handler) as judge_srv:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_srv.base_url, api_key_env="EVAL_SIM_KEY", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_srv.base_url, api_key_env="EVAL_JUDGE_KEY", max_retries=0)

        async def run_partial_case() -> TurnInput:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_partial,
                )
            )
            await env.reset("590")
            turn1 = await env.next_session(phase="learning")
            assert isinstance(turn1, TurnInput)
            turn2 = await env.step(
                turn1,
                AssistantReply(
                    content="Adjust desk distance and take breaks.",
                    usage=TokenUsage(input_tokens=14, output_tokens=6, total_tokens=20, calls=1),
                ),
            )
            assert isinstance(turn2, TurnInput)
            assert turn2.turn == 2
            assert [m.role for m in turn2.messages] == ["user", "assistant", "user"]

            _fail_next_http_close(monkeypatch, "simulator transport close boom")
            with pytest.raises(OSError, match="simulator transport close boom"):
                await env.close()

            sim_calls_after_first_close = len(sim_srv.requests)
            with pytest.raises(OSError, match="simulator transport close boom"):
                await env.close()
            with pytest.raises(EvalStateError):
                await env.close(error="conflicting after cleanup failure")
            with pytest.raises(EvalStateError):
                await env.step(turn2, AssistantReply(content="late reply"))
            assert len(sim_srv.requests) == sim_calls_after_first_close
            return turn2

        turn2 = asyncio.run(run_partial_case())
        assert len(sim_srv.requests) == 2
        assert len(judge_srv.requests) == 0

    manifest = json.loads((run_partial / "run.json").read_text(encoding="utf-8"))
    assert manifest["run_status"] == "partial"
    assert manifest["closed_at"] is not None
    assert manifest["error"] is None
    assert manifest["completed_learning_sessions"] == 0
    assert manifest["completed_terminal_sessions"] == 0
    assert len(manifest["incomplete_sessions"]) == 1
    inc = manifest["incomplete_sessions"][0]
    assert (inc["user_id"], inc["session_id"], inc["phase"], inc["session_kind"]) == (
        "590",
        "pm2:590:s01",
        "learning",
        "teach_or_evolve",
    )
    assert inc["status"] == "interrupted"
    assert inc["completed_turns"] == 1
    assert [m["role"] for m in inc["messages"]] == ["user", "assistant", "user"]
    assert inc["messages"][0]["content"] == turn2.messages[0].content
    assert inc["messages"][1]["content"] == "Adjust desk distance and take breaks."
    assert inc["messages"][2]["content"] == "Does monitor lighting affect the eye pressure?"
    assert len(inc["assistant_replies"]) == 1
    assert inc["assistant_replies"][0]["content"] == "Adjust desk distance and take breaks."
    assert len(inc["simulator_turns"]) == 1
    assert inc["simulator_turns"][0]["status"] == "succeeded"
    assert (inc["system_usage"]["calls"], inc["system_usage"]["input_tokens"], inc["system_usage"]["output_tokens"], inc["system_usage"]["total_tokens"]) == (1, 14, 6, 20)
    assert (inc["simulator_usage"]["calls"], inc["simulator_usage"]["input_tokens"], inc["simulator_usage"]["output_tokens"], inc["simulator_usage"]["total_tokens"]) == (2, 32, 18, 50)

    with LocalOpenAIServer(ok_sim_and_judge_handler) as rescore_srv:
        rescore_cfg = ModelConfig(model="judge-m", base_url=rescore_srv.base_url, api_key_env="EVAL_JUDGE_KEY", max_retries=0)
        rescored = asyncio.run(score_run(run_partial, tmp_path / "rescore-590-http-cleanup-partial", rescore_cfg))
        assert len(rescore_srv.requests) == 0
    assert rescored.run_status == "partial"
    assert rescored.score_status == "completed"
    assert rescored.completed_learning_sessions == 0
    assert rescored.completed_terminal_sessions == 0
    assert rescored.judge_calls == 0
    assert (rescored.usage.system_learning_respond.status, rescored.usage.system_learning_respond.calls, rescored.usage.system_learning_respond.total_tokens) == ("complete", 1, 20)
    assert (rescored.usage.simulator_learning.status, rescored.usage.simulator_learning.calls, rescored.usage.simulator_learning.total_tokens) == ("complete", 2, 50)

    sim_entered = threading.Event()
    sim_release = threading.Event()
    timeouts: list[str] = []

    def blocking_followup_handler(body: dict[str, Any]) -> dict[str, Any]:
        if wire.schema_name(body) == "RubricCheckOutput":
            sim_entered.set()
            if not sim_release.wait(timeout=5.0):
                timeouts.append("sim_release timed out")
                raise TimeoutError("test did not release sim_release")
        return followup_sim_handler(body)

    run_failed = tmp_path / "run-590-http-cleanup-failed"

    with LocalOpenAIServer(blocking_followup_handler) as sim_srv, LocalOpenAIServer(ok_sim_and_judge_handler) as judge_srv:
        sim_cfg = ModelConfig(model="sim-m", base_url=sim_srv.base_url, api_key_env="EVAL_SIM_KEY", max_retries=0)
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_srv.base_url, api_key_env="EVAL_JUDGE_KEY", max_retries=0)

        async def run_failed_case() -> None:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=run_failed,
                )
            )
            await env.reset("590")
            turn1 = await env.next_session(phase="learning")
            assert isinstance(turn1, TurnInput)
            step_task = asyncio.create_task(
                env.step(
                    turn1,
                    AssistantReply(
                        content="In-flight reply.",
                        usage=TokenUsage(input_tokens=11, output_tokens=7, total_tokens=18, calls=1),
                    ),
                )
            )
            raw_reason = f"outer failure {sim_secret} {judge_secret}"
            close_cancelled: asyncio.Task[Any] | None = None
            close_waiter: asyncio.Task[Any] | None = None
            _fail_next_http_close(monkeypatch, "simulator transport close failed on error close")
            try:
                assert await asyncio.to_thread(sim_entered.wait, 5.0), "timed out waiting for simulator"
                close_cancelled = asyncio.create_task(env.close(error=raw_reason))
                await asyncio.sleep(0)
                close_waiter = asyncio.create_task(env.close(error=f"  {raw_reason}  "))
                await asyncio.sleep(0)
                close_cancelled.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await close_cancelled
            finally:
                sim_release.set()

            step_result = await step_task
            assert isinstance(step_result, TurnInput)
            assert close_waiter is not None
            with pytest.raises(OSError, match="simulator transport close failed on error close"):
                await close_waiter

            with pytest.raises(OSError, match="simulator transport close failed on error close"):
                await env.close()
            with pytest.raises(OSError, match="simulator transport close failed on error close"):
                await env.close(error=raw_reason)
            with pytest.raises(EvalStateError):
                await env.close(error="different reason")

        asyncio.run(run_failed_case())
        assert not timeouts
        assert len(sim_srv.requests) == 2
        assert len(judge_srv.requests) == 0

    failed_text = (run_failed / "run.json").read_text(encoding="utf-8")
    assert sim_secret not in failed_text and judge_secret not in failed_text
    failed_manifest = json.loads(failed_text)
    assert failed_manifest["run_status"] == "failed"
    assert failed_manifest["closed_at"] is not None
    assert failed_manifest["error"] == "outer failure [REDACTED] [REDACTED]"
    assert len(failed_manifest["incomplete_sessions"]) == 1
    assert failed_manifest["incomplete_sessions"][0]["status"] == "failed"
    assert failed_manifest["incomplete_sessions"][0]["reason"] == "outer failure [REDACTED] [REDACTED]"
    assert [m["role"] for m in failed_manifest["incomplete_sessions"][0]["messages"]] == ["user", "assistant", "user"]
    assert failed_manifest["incomplete_sessions"][0]["system_usage"]["total_tokens"] == 18

    rescored_failed = asyncio.run(score_run(run_failed, tmp_path / "rescore-590-http-cleanup-failed"))
    assert rescored_failed.run_status == "failed"
    assert rescored_failed.error == "outer failure [REDACTED] [REDACTED]"
    assert rescored_failed.usage.system_learning_respond.total_tokens == 18
    assert rescored_failed.usage.simulator_learning.total_tokens == 50


def test_score_run_rejects_mismatched_session_max_turns_and_plan_session_list_disagreement_before_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """score_run rejects copied sessions with a different max_turns K and partial manifests whose plan.sessions disagrees with phase ID lists, before creating report_dir or calling Judge."""
    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, score_run

    monkeypatch.setenv("EVAL_TEST_KEY", "input-validation-secret")

    run_k3 = tmp_path / "run-590-k3"
    run_k5 = tmp_path / "run-590-k5"

    with LocalOpenAIServer(ok_sim_and_judge_handler) as live_srv:
        live_model = ModelConfig(model="live-m", base_url=live_srv.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)

        async def make_two_k_runs() -> None:
            for out_dir, k_val in ((run_k3, 3), (run_k5, 5)):
                env = await EvalEnv.init(
                    RunConfig(
                        dataset_dir=REAL_DATASET_DIR,
                        user_ids=["590"],
                        max_turns=k_val,
                        simulator=live_model,
                        judge=live_model,
                        output_dir=out_dir,
                    )
                )
                await env.reset("590")
                s01 = await env.next_session(phase="learning")
                assert s01 is not None
                await env.step(s01, AssistantReply(content="Learning reply."))
                assert await env.next_session(phase="learning") is None
                t01 = await env.next_session(phase="terminal")
                assert t01 is not None
                await env.step(t01, AssistantReply(content="Terminal reply."))
                await env.close()

        asyncio.run(make_two_k_runs())

    mixed_k_dir = tmp_path / "run-mixed-k"
    shutil.copytree(run_k3, mixed_k_dir)
    k5_t01 = next((run_k5 / "trajectories" / "590" / "sessions").glob("*t01*.json"))
    k3_t01 = next((mixed_k_dir / "trajectories" / "590" / "sessions").glob("*t01*.json"))
    shutil.copy2(k5_t01, k3_t01)

    corrupt_plan_dir = tmp_path / "run-corrupt-plan"
    shutil.copytree(run_k3, corrupt_plan_dir)
    corrupt_manifest_path = corrupt_plan_dir / "run.json"
    corrupt_manifest = json.loads(corrupt_manifest_path.read_text(encoding="utf-8"))
    corrupt_manifest["plan"]["590"]["sessions"] = [
        item for item in corrupt_manifest["plan"]["590"]["sessions"] if item["session_id"] != "pm2:590:t02"
    ]
    corrupt_manifest_path.write_text(json.dumps(corrupt_manifest, indent=2), encoding="utf-8")

    trimmed_material = tmp_path / "trimmed-rubric"
    acc_dest = trimmed_material / "private" / "rubrics"
    acc_dest.mkdir(parents=True)
    acc_data = json.loads((REAL_DATASET_DIR / "private" / "rubrics" / "590.json").read_text(encoding="utf-8"))
    acc_data["rubrics"] = [item for item in acc_data["rubrics"] if item["session_id"] != "pm2:590:t02"]
    (acc_dest / "590.json").write_text(json.dumps(acc_data, indent=2), encoding="utf-8")

    reordered_plan_dir = tmp_path / "run-reordered-plan"
    shutil.copytree(run_k3, reordered_plan_dir)
    plan_path = reordered_plan_dir / "run.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["plan"]["590"]["terminal_session_ids"].reverse()
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    mixed_k_report = tmp_path / "report-mixed-k-should-not-exist"
    corrupt_plan_report = tmp_path / "report-corrupt-plan-should-not-exist"
    reordered_plan_report = tmp_path / "report-reordered-plan"
    with LocalOpenAIServer(ok_sim_and_judge_handler) as judge_srv:
        judge_cfg = ModelConfig(model="judge-m", base_url=judge_srv.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        with pytest.raises(EvalConfigError, match="max_turns"):
            asyncio.run(score_run(mixed_k_dir, mixed_k_report, judge_cfg))
        with pytest.raises(EvalConfigError, match="learning_session_ids/terminal_session_ids"):
            asyncio.run(
                score_run(corrupt_plan_dir, corrupt_plan_report, judge_cfg, dataset_dir=trimmed_material)
            )
        with pytest.raises(EvalConfigError, match="learning_session_ids/terminal_session_ids"):
            asyncio.run(score_run(reordered_plan_dir, reordered_plan_report, judge_cfg))
        assert len(judge_srv.requests) == 0

    assert not mixed_k_report.exists()
    assert not corrupt_plan_report.exists()
    assert not reordered_plan_report.exists()


def test_init_pins_resolved_env_endpoints_for_run_close_and_default_rescore_without_persisting_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eval import AssistantReply, EvalConfigError, EvalEnv, EvalReport, ModelConfig, RunConfig, score_run

    sim_key = "EVAL_SIM_ENDPOINT_KEY"
    judge_key = "EVAL_JUDGE_ENDPOINT_KEY"
    override_key = "EVAL_OVERRIDE_ENDPOINT_KEY"
    credentials = {
        sim_key: "fixture-sim-secret-value-991",
        judge_key: "fixture-judge-secret-value-992",
        override_key: "fixture-override-secret-value-993",
    }
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)

    def read_record(path: Path) -> dict:
        raw = path.read_text(encoding="utf-8")
        assert all(value not in raw for value in credentials.values())
        return json.loads(raw)

    def check_report(report: EvalReport, expected_url: str | None, expected_key: str) -> None:
        saved = read_record(Path(report.report_path))["judge_config"]
        assert saved == report.judge_config.model_dump(mode="json")
        assert saved["base_url"] == expected_url
        assert saved["api_key_env"] == expected_key

    def copy_with_historical_url(source: Path, name: str) -> Path:
        target = tmp_path / name
        shutil.copytree(source, target)
        manifest_path = target / "run.json"
        manifest = read_record(manifest_path)
        manifest["judge_config"]["base_url"] = None
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return target

    run_dir = tmp_path / "run"
    empty_dir = tmp_path / "empty"
    config = RunConfig(
        dataset_dir=REAL_DATASET_DIR,
        level=1,
        user_ids=["590"],
        max_turns=2,
        simulator=ModelConfig(model="sim-env-model", api_key_env=sim_key, max_retries=0),
        judge=ModelConfig(model="judge-env-model", api_key_env=judge_key, max_retries=0),
        output_dir=run_dir,
    )

    async def exercise_routes(service_a: LocalOpenAIServer, service_b: LocalOpenAIServer) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", f"{service_a.base_url}/")
        env = await EvalEnv.init(config)
        empty_env = await EvalEnv.init(config.model_copy(update={"output_dir": empty_dir}))
        assert config.simulator.base_url is None
        assert config.judge.base_url is None
        manifest = read_record(run_dir / "run.json")
        assert manifest["format_version"] == "eval-run-v4"
        for field, name in (("simulator_config", sim_key), ("judge_config", judge_key)):
            assert manifest[field]["base_url"] == service_a.base_url
            assert manifest[field]["api_key_env"] == name

        monkeypatch.setenv("OPENAI_BASE_URL", service_b.base_url)
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        await env.step(turn, AssistantReply(content="Adjust monitor glare and ambient desk lighting."))
        check_report(await env.close(), service_a.base_url, judge_key)
        sealed = read_record(run_dir / "run.json")
        assert sealed["simulator_config"] == manifest["simulator_config"]
        assert sealed["judge_config"] == manifest["judge_config"]
        check_report(await score_run(run_dir, tmp_path / "default"), service_a.base_url, judge_key)

        for label, url in (("explicit", service_b.base_url), ("env", None)):
            override = ModelConfig(model=f"judge-b-{label}", base_url=url, api_key_env=override_key, max_retries=0)
            report = await score_run(run_dir, tmp_path / label, judge_config=override)
            check_report(report, service_b.base_url, override_key)
            assert override.base_url == url

        monkeypatch.delenv("OPENAI_BASE_URL")
        monkeypatch.delenv(judge_key)
        check_report(await empty_env.close(), service_a.base_url, judge_key)
        with pytest.raises(EvalConfigError, match=judge_key):
            await score_run(run_dir, tmp_path / "missing-credential")

        historical_empty = copy_with_historical_url(empty_dir, "historical-empty")
        check_report(await score_run(historical_empty, tmp_path / "rescore-empty"), None, judge_key)
        assert [body["model"] for body in service_a.requests] == [
            "sim-env-model", "judge-env-model", "judge-env-model",
        ]
        assert [body["model"] for body in service_b.requests] == ["judge-b-explicit", "judge-b-env"]

        monkeypatch.setenv(judge_key, credentials[judge_key])
        monkeypatch.setenv("OPENAI_BASE_URL", service_b.base_url)
        historical_run = copy_with_historical_url(run_dir, "historical-run")
        historical_report = await score_run(historical_run, tmp_path / "rescore-historical")
        check_report(historical_report, service_b.base_url, judge_key)
        assert [body["model"] for body in service_b.requests] == ["judge-b-explicit", "judge-b-env", "judge-env-model"]
        assert len(service_a.requests) == 3
        assert read_record(historical_run / "run.json")["judge_config"]["base_url"] is None

    with (
        LocalOpenAIServer(ok_sim_and_judge_handler) as service_a,
        LocalOpenAIServer(ok_sim_and_judge_handler) as service_b,
    ):
        asyncio.run(exercise_routes(service_a, service_b))
