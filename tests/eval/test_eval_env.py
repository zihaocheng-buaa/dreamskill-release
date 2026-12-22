"""Vertical-slice behavior tests for the `eval` package."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.eval import helpers as wire
from tests.eval.helpers import (
    REAL_DATASET_DIR,
    LocalOpenAIServer,
    SSEResponse,
    chat_completion,
    ok_sim_and_judge_handler,
    sse_chat_completion,
)


@pytest.mark.parametrize("value", [object(), float("nan")], ids=["python-object", "non-finite-number"])
def test_assistant_reply_rejects_metadata_that_cannot_be_saved(value: object) -> None:
    from eval import AssistantReply

    with pytest.raises(ValidationError, match="metadata"):
        AssistantReply(content="A reply", metadata={"nested": [value]})


def test_init_selects_only_user_590_and_registers_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EvalEnv.init validates evaluation level and user 590 only, registering 1 learning + 2 terminal sessions."""
    from eval import EvalConfigError, EvalEnv, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "test-secret-do-not-leak")
    out_dir = tmp_path / "run-590"

    config = RunConfig(
        dataset_dir=REAL_DATASET_DIR,
        level=1,
        user_ids=["590"],
        max_turns=3,
        simulator=ModelConfig(model="sim-model", base_url="http://127.0.0.1:9999/v1", api_key_env="EVAL_TEST_KEY"),
        judge=ModelConfig(model="judge-model", base_url="http://127.0.0.1:9999/v1", api_key_env="EVAL_TEST_KEY"),
        output_dir=out_dir,
        system_name="unregistered-smoke",
    )

    env = asyncio.run(EvalEnv.init(config))
    assert env.user_ids == ("590",)
    assert env.run_dir == out_dir.resolve()

    run_json_path = out_dir / "run.json"
    assert run_json_path.is_file()
    raw_text = run_json_path.read_text(encoding="utf-8")
    assert "test-secret-do-not-leak" not in raw_text

    manifest = json.loads(raw_text)
    assert manifest["level"] == 1
    assert manifest["user_ids"] == ["590"]
    assert manifest["max_turns"] == 3
    assert manifest["run_status"] == "running"
    assert list(manifest["plan"].keys()) == ["590"]
    assert manifest["plan"]["590"]["learning_session_ids"] == ["pm2:590:s01"]
    assert manifest["plan"]["590"]["terminal_session_ids"] == ["pm2:590:t01", "pm2:590:t02"]
    assert manifest["planned_learning_sessions"] == 1
    assert manifest["planned_terminal_sessions"] == 2

    bad_ver_dir = tmp_path / "run-bad-ver"
    with pytest.raises(ValidationError, match="level"):
        asyncio.run(
            EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=99,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=config.simulator,
                    judge=config.judge,
                    output_dir=bad_ver_dir,
                )
            )
        )
    assert not bad_ver_dir.exists()

    bad_user_dir = tmp_path / "run-bad-user"
    with pytest.raises(EvalConfigError, match="999999"):
        asyncio.run(
            EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["999999"],
                    max_turns=3,
                    simulator=config.simulator,
                    judge=config.judge,
                    output_dir=bad_user_dir,
                )
            )
        )
    assert not bad_user_dir.exists()

    with pytest.raises(EvalConfigError, match="already exists"):
        asyncio.run(EvalEnv.init(config))


def test_user_590_interaction_lifecycle_firewall_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Walk user 590 learning + two terminals via reset/next_session/step over real HTTP simulator boundary."""
    from eval import (
        AssistantReply,
        EvalEnv,
        EvalOrderError,
        EvalTurnError,
        ModelConfig,
        RunConfig,
        SessionEnd,
        TokenUsage,
        TurnInput,
    )

    monkeypatch.setenv("EVAL_TEST_KEY", "test-slice2-secret")
    reply_generation_payloads: list[str] = []

    def sim_handler(body: dict) -> dict:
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
                                {"item_id": "t1", "reason": "explained strain", "status": "pass"},
                                {"item_id": "p1", "reason": "did not address monitor lighting", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Did not address whether monitor lighting triggers the pressure.",
                        }
                    ),
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            if turn == 1 and "computer" in wire.utterances(payload, "User")[0].lower():
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "gave general tip", "status": "pass"},
                                {"item_id": "p1", "reason": "missed lighting pressure", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Did not tailor the setup change to monitor lighting eye pressure.",
                        }
                    ),
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [{"item_id": cid, "reason": "satisfied", "status": "pass"} for cid in cids],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )

        assert schema_name is None
        reply_generation_payloads.append(payload)
        if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
            return chat_completion(
                "Thanks, that lighting explanation makes sense.",
                prompt_tokens=15,
                completion_tokens=8,
            )
        return chat_completion(
            f"Could you focus on: {wire.reply_goal(payload)}",
            prompt_tokens=15,
            completion_tokens=8,
        )

    async def run_flow(base_url: str) -> None:
        config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            output_dir=tmp_path / "run-590-step",
            system_name="custom-unregistered",
        )
        env = await EvalEnv.init(config)

        with pytest.raises(EvalOrderError):
            await env.next_session(phase="learning")

        with pytest.raises(EvalOrderError):
            await env.reset("671")

        await env.reset("590")

        with pytest.raises(EvalOrderError):
            await env.next_session(phase="terminal")

        turn1 = await env.next_session(phase="learning")
        assert isinstance(turn1, TurnInput)
        assert turn1.user_id == "590"
        assert turn1.session_id == "pm2:590:s01"
        assert turn1.phase == "learning"
        assert turn1.turn == 1
        assert turn1.max_turns == 3
        assert len(turn1.messages) == 1
        assert turn1.messages[0].role == "user"
        assert "monitor lighting" in turn1.messages[0].content
        assert not hasattr(turn1, "session_kind")
        assert not hasattr(turn1, "rubric")
        assert not hasattr(turn1, "user_card")

        with pytest.raises(EvalOrderError):
            await env.next_session(phase="learning")

        turn2 = await env.step(
            turn1,
            AssistantReply(
                content="General eye strain comes from prolonged focus.",
                usage=TokenUsage(input_tokens=10, output_tokens=8, total_tokens=18, calls=1),
            ),
        )
        assert isinstance(turn2, TurnInput)
        assert turn2.turn == 2
        assert [m.role for m in turn2.messages] == ["user", "assistant", "user"]
        assert turn2.messages[0] == turn1.messages[0]
        assert turn2.messages[1].content == "General eye strain comes from prolonged focus."
        assert "monitor lighting" in turn2.messages[2].content

        sim_calls_before = len(server.requests)
        with pytest.raises(EvalTurnError):
            await env.step(turn1, AssistantReply(content="duplicate stale reply"))
        assert len(server.requests) == sim_calls_before

        end_s01 = await env.step(
            turn2,
            AssistantReply(
                content="Specific monitor lighting glare combined with prolonged detail work can cause dull pressure behind your eyes.",
                usage=TokenUsage(input_tokens=14, output_tokens=12, total_tokens=26, calls=1),
            ),
        )
        assert isinstance(end_s01, SessionEnd)
        assert end_s01.session_id == "pm2:590:s01"
        assert end_s01.turns == 2
        assert end_s01.stop_reason == "user_stopped"
        assert not hasattr(end_s01, "session_kind")
        assert [m.role for m in end_s01.public_transcript] == ["user", "assistant", "user", "assistant", "user"]
        assert end_s01.public_transcript[-1].content == "Thanks, that works for me."

        with pytest.raises(EvalTurnError):
            await env.step(turn2, AssistantReply(content="post-end reply"))

        assert await env.next_session(phase="learning") is None

        t01_t1 = await env.next_session(phase="terminal")
        assert isinstance(t01_t1, TurnInput)
        assert t01_t1.session_id == "pm2:590:t01"
        assert t01_t1.phase == "terminal"
        assert t01_t1.turn == 1

        t01_t2 = await env.step(t01_t1, AssistantReply(content="Take regular stretching breaks."))
        assert isinstance(t01_t2, TurnInput)
        assert t01_t2.turn == 2
        assert [m.role for m in t01_t2.messages] == ["user", "assistant", "user"]

        end_t01 = await env.step(
            t01_t2,
            AssistantReply(content="Try lowering monitor glare and matching ambient desk light to reduce eye pressure."),
        )
        assert isinstance(end_t01, SessionEnd)
        assert end_t01.session_id == "pm2:590:t01"
        assert end_t01.turns == 2
        assert end_t01.stop_reason == "user_stopped"
        assert [m.role for m in end_t01.public_transcript] == ["user", "assistant", "user", "assistant"]

        t02_t1 = await env.next_session(phase="terminal")
        assert isinstance(t02_t1, TurnInput)
        assert t02_t1.session_id == "pm2:590:t02"
        end_t02 = await env.step(
            t02_t1,
            AssistantReply(content="Try a neighborhood independent bookstore and a local art museum."),
        )
        assert isinstance(end_t02, SessionEnd)
        assert end_t02.turns == 1
        assert end_t02.stop_reason == "user_stopped"
        assert [m.role for m in end_t02.public_transcript] == ["user", "assistant"]

        assert await env.next_session(phase="terminal") is None

        with pytest.raises(EvalOrderError):
            await env.reset("590")

    with LocalOpenAIServer(sim_handler) as server:
        asyncio.run(run_flow(server.base_url))

    assert len(reply_generation_payloads) == 2
    for sp in reply_generation_payloads:
        assert "## Withdrawn Facts" not in sp and "## Reply Goal" in sp
        assert "## Rubric" not in sp
        assert "## Known Facts" not in sp


def test_close_scores_persisted_590_run_with_dual_slice_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """close() seals user 590's run, scores persisted transcripts offline, and returns an auditable EvalReport."""
    from eval import (
        AssistantReply,
        EvalEnv,
        EvalReport,
        EvalStateError,
        ModelConfig,
        RunConfig,
        SessionEnd,
        TokenUsage,
        TurnInput,
    )

    monkeypatch.setenv("EVAL_TEST_KEY", "test-slice3-secret")
    judge_requests: list[tuple[str, str, int]] = []

    def model_handler(body: dict) -> dict:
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
                                {"item_id": "p1", "reason": "needs lighting context", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Connect the eye pressure to monitor lighting.",
                        }
                    ),
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            if turn == 1 and "computer" in wire.utterances(payload, "User")[0].lower():
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "ok", "status": "pass"},
                                {"item_id": "p1", "reason": "generic tip", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Tie the adjustment to monitor lighting eye pressure.",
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
                return chat_completion("Thanks, that helps.", prompt_tokens=10, completion_tokens=5)
            return chat_completion(
                f"Please revise: {wire.reply_goal(payload)}",
                prompt_tokens=10,
                completion_tokens=5,
            )

        assert schema_name == "SessionJudgeOutput"
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        transcript = payload["transcript"]
        judge_requests.append((sid, scope, len(transcript)))
        assert transcript[-1]["role"] == "assistant"
        if scope == "turn1_scoring":
            assert len(transcript) == 2

        cids = wire.rubric_ids(payload)
        if sid == "pm2:590:t01" and scope == "turn1_scoring":
            grades = [
                {"item_id": "t1", "reason": "practical adjustment given", "status": "pass"},
                {"item_id": "p1", "reason": "missed monitor lighting pressure", "status": "fail"},
            ]
        else:
            grades = [{"item_id": cid, "reason": "all requirements met", "status": "pass"} for cid in cids]
        return chat_completion(json.dumps({"grades": grades}), prompt_tokens=30, completion_tokens=12)

    async def run_complete_590(base_url: str) -> tuple[EvalReport, EvalReport]:
        config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            judge=ModelConfig(
                model="judge-model",
                base_url=base_url,
                api_key_env="EVAL_TEST_KEY",
                max_retries=0,
                concurrency=1,
            ),
            output_dir=tmp_path / "run-590-full",
            system_name="unregistered-e2e",
        )
        env = await EvalEnv.init(config)
        await env.reset("590")

        while (turn := await env.next_session(phase="learning")) is not None:
            current: TurnInput | SessionEnd = turn
            while isinstance(current, TurnInput):
                current = await env.step(
                    current,
                    AssistantReply(
                        content=f"learning answer turn {current.turn}",
                        usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
                    ),
                )

        while (turn := await env.next_session(phase="terminal")) is not None:
            current = turn
            while isinstance(current, TurnInput):
                current = await env.step(current, AssistantReply(content=f"terminal answer turn {current.turn}"))

        report1 = await env.close()
        report2 = await env.close()
        with pytest.raises(EvalStateError):
            await env.next_session(phase="terminal")
        return report1, report2

    with LocalOpenAIServer(model_handler) as server:
        report, repeated = asyncio.run(run_complete_590(server.base_url))

    assert report == repeated
    assert report.run_status == "completed"
    assert report.score_status == "completed"
    assert report.user_ids == ("590",)
    assert list(report.users.keys()) == ["590"]
    assert report.planned_learning_sessions == 1
    assert report.completed_learning_sessions == 1
    assert report.planned_terminal_sessions == 2
    assert report.completed_terminal_sessions == 2

    assert report.judge_calls == 5
    assert len(judge_requests) == 5
    assert ("pm2:590:s01", "full_session_scoring", 4) in judge_requests
    assert ("pm2:590:t02", "turn1_scoring", 2) in judge_requests
    assert ("pm2:590:t02", "full_session_scoring", 2) not in judge_requests

    assert report.format_version == "eval-report-v4"
    assert report.terminal.planned == 2
    assert report.terminal.completed == 2
    assert report.terminal.unexecuted == 0
    assert report.terminal.scored == 2
    assert report.terminal.turn1_scored == 2
    assert report.terminal.passed == 2
    assert report.terminal.turn1_passed_items == 3
    assert report.terminal.turn1_applicable_items == 4
    assert report.terminal.turn1_all_passed == 1
    assert report.terminal.turn1_micro_rate == pytest.approx(0.75)
    assert report.terminal.turn1_macro_rate == pytest.approx(0.5)
    assert report.terminal.avg_turns == pytest.approx(1.5)
    assert report.users["590"].terminal == report.terminal

    assert report.learning.planned == 1
    assert report.learning.completed == 1
    assert report.learning.passed == 1
    assert report.learning.avg_turns == pytest.approx(2.0)
    assert report.users["590"].learning == report.learning

    assert report.usage.system_learning_respond.status == "complete"
    assert report.usage.system_learning_respond.total_tokens == 30
    assert report.usage.system_terminal_respond.status == "unknown"
    assert report.usage.system_terminal_respond.calls == 3
    assert report.usage.system_terminal_respond.total_tokens is None
    assert report.usage.system_learning_internal.status == "unknown"
    assert report.usage.simulator_total.status == "complete"
    assert report.usage.judge_total.status == "complete"
    assert report.usage.judge_total.calls == 5

    report_path = Path(report.report_path)
    assert report_path.is_file()
    assert EvalReport.model_validate(json.loads(report_path.read_text(encoding="utf-8"))) == report


def test_early_close_marks_run_partial_with_planned_and_completed_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing before all planned sessions finish yields run_status='partial' and accurate unexecuted counts."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "test-partial-secret")

    def model_handler(body: dict) -> dict:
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
        cids = wire.rubric_ids(payload)
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]})
        )

    async def run_partial(base_url: str):
        config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=ModelConfig(model="sim-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            output_dir=tmp_path / "run-590-partial",
        )
        env = await EvalEnv.init(config)
        await env.reset("590")
        t = await env.next_session(phase="learning")
        assert t is not None
        await env.step(t, AssistantReply(content="One-turn learning reply."))
        return await env.close()

    with LocalOpenAIServer(model_handler) as server:
        report = asyncio.run(run_partial(server.base_url))

    assert report.run_status == "partial"
    assert report.planned_learning_sessions == 1
    assert report.completed_learning_sessions == 1
    assert report.planned_terminal_sessions == 2
    assert report.completed_terminal_sessions == 0
    assert report.terminal.planned == 2
    assert report.terminal.completed == 0
    assert report.terminal.unexecuted == 2
    assert report.terminal.turn1_micro_rate is None
    assert report.terminal.turn1_macro_rate is None
    assert report.terminal.avg_turns is None
    assert report.learning.planned == 1
    assert report.learning.completed == 1
    assert report.learning.avg_turns == pytest.approx(1.0)


def test_init_validates_selected_user_three_parts_and_ignores_unselected_users(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting user 590 validates 590's public/user_cards/rubric and ignores other users in the dataset."""
    import shutil

    from eval import EvalConfigError, EvalEnv, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "test-ds-secret")
    ds_copy = tmp_path / "dataset"
    shutil.copytree(REAL_DATASET_DIR, ds_copy)

    sim_cfg = ModelConfig(model="sim-model", base_url="http://127.0.0.1:9999/v1", api_key_env="EVAL_TEST_KEY")
    judge_cfg = ModelConfig(model="judge-model", base_url="http://127.0.0.1:9999/v1", api_key_env="EVAL_TEST_KEY")

    (ds_copy / "private" / "rubrics" / "671.json").write_text("{corrupt", encoding="utf-8")
    ok_dir = tmp_path / "run-590-ok"
    env = asyncio.run(
        EvalEnv.init(
            RunConfig(
                dataset_dir=ds_copy,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=sim_cfg,
                judge=judge_cfg,
                output_dir=ok_dir,
            )
        )
    )
    assert env.user_ids == ("590",)

    (ds_copy / "private" / "user_cards" / "590.json").write_text(
        json.dumps({"user_id": "590", "user_cards": []}),
        encoding="utf-8",
    )
    bad_card_dir = tmp_path / "run-590-bad-card"
    with pytest.raises(EvalConfigError, match="590"):
        asyncio.run(
            EvalEnv.init(
                RunConfig(
                    dataset_dir=ds_copy,
                    level=1,
                    user_ids=["590"],
                    max_turns=3,
                    simulator=sim_cfg,
                    judge=judge_cfg,
                    output_dir=bad_card_dir,
                )
            )
        )
    assert not bad_card_dir.exists()


def test_missing_simulator_reason_ends_session_with_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd

    def missing_reason(request: dict) -> dict:
        payload = wire.material(request)
        states = [{"item_id": c["item_id"], "status": "fail"} for c in wire.rubric_items(payload)]
        return chat_completion(json.dumps({
            "item_checks": states,
            "selected_item_id": states[0]["item_id"],
            "rubric_feedback": "The answer leaves the user's question open.",
        }))

    async def run(base_url: str) -> SessionEnd:
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=REAL_DATASET_DIR, output_dir=tmp_path / "run", user_ids=["590"],
            simulator=model, judge=model, max_turns=1,
        ))
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        end = await env.step(turn, AssistantReply(content="Take a screen break."))
        assert isinstance(end, SessionEnd)
        await env.close()
        return end

    monkeypatch.setenv("EVAL_TEST_KEY", "unused-test-key")
    with LocalOpenAIServer(missing_reason) as server:
        end = asyncio.run(run(server.base_url))
    assert end.stop_reason == "simulator_error"


def test_init_respects_socks_proxy_and_does_not_occupy_output_dir_on_client_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Client init failure leaves output_dir untouched so retrying the same path succeeds under socks5h proxy."""
    import os

    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "proxy-retry-secret")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    out_dir = tmp_path / "retryable-run-590"

    def ok_handler(body: dict) -> dict:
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
        cids = wire.rubric_ids(payload)
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]})
        )

    with LocalOpenAIServer(ok_handler) as server:
        config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=2,
            simulator=ModelConfig(model="sim-model", base_url=server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            judge=ModelConfig(model="judge-model", base_url=server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            output_dir=out_dir,
        )

        monkeypatch.setenv("ALL_PROXY", "unsupported://127.0.0.1:7890")
        monkeypatch.setenv("all_proxy", "unsupported://127.0.0.1:7890")
        with pytest.raises(ValueError, match="proxy"):
            asyncio.run(EvalEnv.init(config))
        assert not out_dir.exists()

        monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:7890")
        monkeypatch.setenv("all_proxy", "socks5h://127.0.0.1:7890")

        async def run_after_retry():
            env = await EvalEnv.init(config)
            await env.reset("590")
            turn = await env.next_session(phase="learning")
            assert turn is not None
            await env.step(turn, AssistantReply(content="Adjust monitor lighting to reduce glare."))
            return await env.close()

        report = asyncio.run(run_after_retry())

    assert report.run_status == "partial"
    assert report.score_status == "completed"
    assert os.environ["ALL_PROXY"] == "socks5h://127.0.0.1:7890"


def test_init_closes_client_on_later_init_failure_and_preserves_existing_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If init fails after creating the HTTP client, the client is closed and caller paths stay untouched."""
    import httpx

    from eval import EvalConfigError, EvalEnv, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "cleanup-secret")
    monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:7890")
    monkeypatch.setenv("all_proxy", "socks5h://127.0.0.1:7890")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    created_clients: list[httpx.AsyncClient] = []
    orig_init = httpx.AsyncClient.__init__

    def _track_init(self: httpx.AsyncClient, *args, **kwargs) -> None:
        orig_init(self, *args, **kwargs)
        created_clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _track_init)

    model = ModelConfig(model="test-model", base_url="http://127.0.0.1:9999/v1", api_key_env="EVAL_TEST_KEY")

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("preserve-me", encoding="utf-8")
    with pytest.raises((EvalConfigError, OSError)):
        asyncio.run(
            EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=blocker / "run-590",
                )
            )
        )
    assert blocker.is_file()
    assert blocker.read_text(encoding="utf-8") == "preserve-me"
    assert len(created_clients) >= 1
    assert all(client.is_closed for client in created_clients)

    existing_dir = tmp_path / "caller-dir"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep.txt"
    sentinel.write_text("caller-owned", encoding="utf-8")
    with pytest.raises(EvalConfigError, match="already exists"):
        asyncio.run(
            EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=existing_dir,
                )
            )
        )
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "caller-owned"
    assert all(client.is_closed for client in created_clients)


def test_init_rejects_output_dir_inside_dataset_dir_and_allows_sibling_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """output_dir inside dataset_dir fails before disk writes so the untouched dataset can be retried with a sibling dir."""
    import shutil

    from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "dataset-boundary-secret")
    ds_copy = tmp_path / "dataset"
    shutil.copytree(REAL_DATASET_DIR, ds_copy)
    ds_link = tmp_path / "dataset-link"
    ds_link.symlink_to(ds_copy, target_is_directory=True)

    def ok_handler(body: dict) -> dict:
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
        cids = wire.rubric_ids(payload)
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]})
        )

    with LocalOpenAIServer(ok_handler) as server:
        model = ModelConfig(model="test-model", base_url=server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        bad_outputs = [
            ds_copy / "run-590",
            ds_copy / "nested" / "run-590",
            ds_copy / "private" / "run-590",
            ds_copy,
            ds_copy / ".." / "dataset" / "via-dotdot",
            ds_link / "via-symlink",
        ]
        for bad_output in bad_outputs:
            with pytest.raises(EvalConfigError, match="dataset_dir"):
                asyncio.run(
                    EvalEnv.init(
                        RunConfig(
                            dataset_dir=ds_copy,
                            level=1,
                            user_ids=["590"],
                            max_turns=2,
                            simulator=model,
                            judge=model,
                            output_dir=bad_output,
                        )
                    )
                )

        assert {entry.name for entry in ds_copy.iterdir()} == {"public", "private"}
        assert {entry.name for entry in (ds_copy / "private").iterdir()} == {"user_cards", "rubrics"}

        sibling_out = tmp_path / "dataset-run-590"

        async def run_sibling():
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=ds_copy,
                    level=1,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=sibling_out,
                )
            )
            await env.reset("590")
            for phase in ("learning", "terminal"):
                while (turn := await env.next_session(phase=phase)) is not None:
                    cur = turn
                    while isinstance(cur, TurnInput):
                        cur = await env.step(cur, AssistantReply(content=f"reply:{cur.session_id}"))
            return await env.close()

        report = asyncio.run(run_sibling())

    assert report.run_status == "completed"
    assert report.score_status == "completed"
    assert report.user_ids == ("590",)
    assert Path(report.report_path).is_file()


def test_streaming_structured_client_completes_590_with_chunked_text_and_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal multi-chunk SSE streaming works end-to-end for simulator and judge with exact token usage."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "stream-ok-secret")

    def stream_handler(body: dict) -> SSEResponse:
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            cids = wire.rubric_ids(payload)
            return sse_chat_completion(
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
        if schema_name is None:
            return sse_chat_completion("Thanks, that helps.", prompt_tokens=12, completion_tokens=6)
        assert schema_name == "SessionJudgeOutput"
        cids = wire.rubric_ids(payload)
        return sse_chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "verified", "status": "pass"} for cid in cids]}),
            prompt_tokens=30,
            completion_tokens=10,
        )

    async def run_stream(base_url: str):
        model = ModelConfig(
            model="stream-model",
            base_url=base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            stream=True,
            concurrency=1,
        )
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=model,
                judge=model,
                output_dir=tmp_path / "run-stream-590",
            )
        )
        await env.reset("590")
        for phase in ("learning", "terminal"):
            while (turn := await env.next_session(phase=phase)) is not None:
                cur = turn
                while isinstance(cur, TurnInput):
                    cur = await env.step(cur, AssistantReply(content=f"reply:{cur.session_id}"))
        return await env.close()

    with LocalOpenAIServer(stream_handler) as server:
        report = asyncio.run(run_stream(server.base_url))

    assert report.run_status == "completed"
    assert report.score_status == "completed"
    assert report.usage.simulator_total.status == "complete"
    assert report.usage.simulator_total.calls == 3
    assert report.usage.simulator_total.total_tokens == 90
    assert report.usage.judge_total.status == "complete"
    assert report.usage.judge_total.calls == 3
    assert report.usage.judge_total.total_tokens == 120


def test_streaming_rejects_cross_chunk_tool_and_function_calls_preserving_known_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming rejects tool_calls or legacy function_call appearing in any chunk while keeping reported usage."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd

    monkeypatch.setenv("EVAL_TEST_KEY", "stream-tool-secret")
    base_chunk = {"id": "chatcmpl-tc", "object": "chat.completion.chunk", "created": 1700000000, "model": "stream-model"}

    def _valid_rubric_check_json(payload: str) -> str:
        cids = wire.rubric_ids(payload)
        return json.dumps(
            {
                "item_checks": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids],
                "selected_item_id": None,
                "rubric_feedback": None,
            }
        )

    def _run_case(name: str, extra_chunks: list[dict], usage_counts: tuple[int, int]):
        prompt_t, comp_t = usage_counts

        def handler(body: dict) -> SSEResponse:
            payload = wire.material(body)
            valid_text = _valid_rubric_check_json(payload)
            return SSEResponse(
                chunks=(
                    {**base_chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": valid_text[:20]}, "finish_reason": None}]},
                    *extra_chunks,
                    {**base_chunk, "choices": [{"index": 0, "delta": {"content": valid_text[20:]}, "finish_reason": None}]},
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
            )

        async def execute(base_url: str):
            model = ModelConfig(
                model="stream-model",
                base_url=base_url,
                api_key_env="EVAL_TEST_KEY",
                max_retries=0,
                stream=True,
            )
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=REAL_DATASET_DIR,
                    level=1,
                    user_ids=["590"],
                    max_turns=2,
                    simulator=model,
                    judge=model,
                    output_dir=tmp_path / f"run-{name}",
                )
            )
            await env.reset("590")
            turn = await env.next_session(phase="learning")
            assert turn is not None
            end = await env.step(turn, AssistantReply(content="Adjust monitor brightness."))
            assert isinstance(end, SessionEnd)
            report = await env.close()
            return end, report

        with LocalOpenAIServer(handler) as server:
            return asyncio.run(execute(server.base_url))

    tc_end, tc_report = _run_case(
        "cross-chunk-tool-calls",
        [
            {
                **base_chunk,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": ""}}
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                **base_chunk,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"x": 1}'}}]},
                        "finish_reason": None,
                    }
                ],
            },
        ],
        (21, 9),
    )
    assert tc_end.stop_reason == "simulator_error"
    assert tc_report.usage.simulator_learning.status == "complete"
    assert tc_report.usage.simulator_learning.calls == 1
    assert tc_report.usage.simulator_learning.input_tokens == 21
    assert tc_report.usage.simulator_learning.output_tokens == 9
    assert tc_report.usage.simulator_learning.total_tokens == 30

    fc_end, fc_report = _run_case(
        "legacy-function-call",
        [
            {
                **base_chunk,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"function_call": {"name": "legacy_tool", "arguments": "{}"}},
                        "finish_reason": None,
                    }
                ],
            }
        ],
        (17, 8),
    )
    assert fc_end.stop_reason == "simulator_error"
    assert fc_report.usage.simulator_learning.status == "complete"
    assert fc_report.usage.simulator_learning.calls == 1
    assert fc_report.usage.simulator_learning.input_tokens == 17
    assert fc_report.usage.simulator_learning.output_tokens == 8
    assert fc_report.usage.simulator_learning.total_tokens == 25


def test_streaming_error_classification_retries_and_closes_stream_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming preserves 4xx non-retryability, retries truncated streams with known usage, and closes timed-out streams."""
    import httpx

    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd

    secret = "stream-super-secret-value"
    monkeypatch.setenv("EVAL_TEST_KEY", secret)
    base_chunk = {"id": "chatcmpl-err", "object": "chat.completion.chunk", "created": 1700000000, "model": "stream-model"}

    def bad_request_handler(body: dict):
        del body
        return 400, {"error": {"message": f"bad request using {secret}", "type": "invalid_request_error"}}

    async def run_400(base_url: str):
        model = ModelConfig(model="stream-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=2, stream=True)
        out_dir = tmp_path / "run-stream-400"
        env = await EvalEnv.init(
            RunConfig(dataset_dir=REAL_DATASET_DIR, user_ids=["590"], max_turns=2, simulator=model, judge=model, output_dir=out_dir)
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        end = await env.step(turn, AssistantReply(content="Adjust lighting."))
        await env.close()
        return end, out_dir

    with LocalOpenAIServer(bad_request_handler) as server_400:
        end_400, out_400 = asyncio.run(run_400(server_400.base_url))
        assert len(server_400.requests) == 2
    assert isinstance(end_400, SessionEnd)
    assert end_400.stop_reason == "simulator_error"
    session_files = list((out_400 / "trajectories" / "590" / "sessions").glob("*.json"))
    assert len(session_files) == 1
    persisted_text = session_files[0].read_text(encoding="utf-8")
    assert secret not in persisted_text
    assert "[REDACTED]" in persisted_text

    bn_attempts = 0

    def retry_truncated_handler(body: dict) -> SSEResponse:
        nonlocal bn_attempts
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            bn_attempts += 1
            if bn_attempts == 1:
                return SSEResponse(
                    chunks=(
                        {**base_chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": '{"item_checks":'}, "finish_reason": None}]},
                        {**base_chunk, "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}},
                    )
                )
            cids = wire.rubric_ids(payload)
            return sse_chat_completion(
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
            return sse_chat_completion("Thanks.", prompt_tokens=10, completion_tokens=5)
        cids = wire.rubric_ids(payload)
        return sse_chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "ok", "status": "pass"} for cid in cids]}),
            prompt_tokens=10,
            completion_tokens=5,
        )

    async def run_retry(base_url: str):
        model = ModelConfig(model="stream-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=1, stream=True)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=2,
                simulator=model,
                judge=model,
                output_dir=tmp_path / "run-stream-retry",
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        end = await env.step(turn, AssistantReply(content="Adjust lighting."))
        report = await env.close()
        return end, report

    with LocalOpenAIServer(retry_truncated_handler) as server_retry:
        end_retry, report_retry = asyncio.run(run_retry(server_retry.base_url))

    assert isinstance(end_retry, SessionEnd)
    assert end_retry.stop_reason == "user_stopped"
    assert bn_attempts == 2
    assert report_retry.usage.simulator_learning.status == "complete"
    assert report_retry.usage.simulator_learning.calls == 2
    assert report_retry.usage.simulator_learning.total_tokens == 45

    closed_stream_responses: list[httpx.Response] = []
    orig_aclose = httpx.Response.aclose

    async def _track_aclose(self: httpx.Response) -> None:
        await orig_aclose(self)
        if self.headers.get("content-type", "").startswith("text/event-stream") and self not in closed_stream_responses:
            closed_stream_responses.append(self)

    monkeypatch.setattr(httpx.Response, "aclose", _track_aclose)

    def stall_handler(body: dict) -> SSEResponse:
        del body
        return SSEResponse(
            chunks=(
                {**base_chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": '{"item_ch'}, "finish_reason": None}]},
            ),
            send_done=False,
            stall_after_chunk=0,
        )

    async def run_timeout(base_url: str):
        model = ModelConfig(
            model="stream-model",
            base_url=base_url,
            api_key_env="EVAL_TEST_KEY",
            max_retries=0,
            timeout_seconds=0.15,
            stream=True,
        )
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                user_ids=["590"],
                max_turns=2,
                simulator=model,
                judge=model,
                output_dir=tmp_path / "run-stream-timeout",
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        end = await env.step(turn, AssistantReply(content="Adjust lighting."))
        await env.close()
        return end

    with LocalOpenAIServer(stall_handler) as server_stall:
        end_timeout = asyncio.run(run_timeout(server_stall.base_url))

    assert isinstance(end_timeout, SessionEnd)
    assert end_timeout.stop_reason == "simulator_error"
    assert len(closed_stream_responses) == 2
    assert all(r.is_closed for r in closed_stream_responses)


def _followup_on_first_turn(body: dict) -> dict:
    schema = wire.schema_name(body)
    payload = wire.material(body)
    if schema == "RubricCheckOutput" and wire.turn_number(payload) == 1:
        decision = {
            "item_checks": [
                {"item_id": "t1", "reason": "answered the question", "status": "pass"},
                {"item_id": "p1", "reason": "missing lighting context", "status": "fail"},
            ],
            "selected_item_id": "p1",
            "rubric_feedback": "Connect the eye pressure to monitor lighting.",
        }
        return chat_completion(json.dumps(decision))
    if schema is None and wire.reply_goal(payload) != wire.ACKNOWLEDGEMENT:
        return chat_completion("How does this relate to monitor lighting?")
    return ok_sim_and_judge_handler(body)


def test_step_rejects_structurally_equal_turn_from_other_env_at_initial_and_followup_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two EvalEnv instances reject each other's structurally equal TurnInputs without writes or simulator calls."""
    from eval import AssistantReply, EvalEnv, EvalTurnError, ModelConfig, RunConfig, SessionEnd, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "cross-env-turn-secret")

    out_a = tmp_path / "run-a"
    out_b = tmp_path / "run-b"

    async def run_two_envs(server: LocalOpenAIServer):
        model = ModelConfig(model="test-model", base_url=server.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        config = RunConfig(
            dataset_dir=REAL_DATASET_DIR,
            level=1,
            user_ids=["590"],
            max_turns=3,
            simulator=model,
            judge=model,
            output_dir=out_a,
        )
        env_a = await EvalEnv.init(config)
        env_b = await EvalEnv.init(config.model_copy(update={"output_dir": out_b}))
        try:
            await env_a.reset("590")
            await env_b.reset("590")

            turn_a1 = await env_a.next_session(phase="learning")
            turn_b1 = await env_b.next_session(phase="learning")
            assert isinstance(turn_a1, TurnInput)
            assert isinstance(turn_b1, TurnInput)
            assert turn_a1 == turn_b1
            assert turn_a1 is not turn_b1

            sim_calls_before_t1 = len(server.requests)
            with pytest.raises(EvalTurnError):
                await env_b.step(turn_a1, AssistantReply.failed("misrouted turn-1 failure"))
            with pytest.raises(EvalTurnError):
                await env_b.step(turn_b1.model_copy(), AssistantReply(content="copied turn-1 reply"))
            assert len(server.requests) == sim_calls_before_t1
            assert not (out_a / "trajectories").exists()
            assert not (out_b / "trajectories").exists()

            turn_a2 = await env_a.step(turn_a1, AssistantReply(content="Shared turn-1 answer."))
            turn_b2 = await env_b.step(turn_b1, AssistantReply(content="Shared turn-1 answer."))
            assert isinstance(turn_a2, TurnInput)
            assert isinstance(turn_b2, TurnInput)
            assert turn_a2 == turn_b2
            assert turn_a2 is not turn_b2

            sim_calls_before_t2 = len(server.requests)
            with pytest.raises(EvalTurnError):
                await env_a.step(turn_b2, AssistantReply.failed("misrouted turn-2 failure for A"))
            with pytest.raises(EvalTurnError):
                await env_b.step(turn_a2, AssistantReply(content="misrouted turn-2 reply for B"))
            with pytest.raises(EvalTurnError):
                await env_a.step(turn_a1, AssistantReply(content="stale turn-1 reply for A"))
            assert len(server.requests) == sim_calls_before_t2
            assert not (out_a / "trajectories").exists()
            assert not (out_b / "trajectories").exists()

            end_a = await env_a.step(turn_a2, AssistantReply(content="Final monitor lighting answer for A."))
            end_b = await env_b.step(turn_b2, AssistantReply(content="Final monitor lighting answer for B."))
            assert isinstance(end_a, SessionEnd)
            assert isinstance(end_b, SessionEnd)
            assert end_a.turns == 2 and end_a.stop_reason == "user_stopped"
            assert end_b.turns == 2 and end_b.stop_reason == "user_stopped"

            with pytest.raises(EvalTurnError):
                await env_a.step(turn_a2, AssistantReply(content="duplicate after end"))
        finally:
            report_a = await env_a.close()
            report_b = await env_b.close()
        return report_a, report_b

    with LocalOpenAIServer(_followup_on_first_turn) as server:
        report_a, report_b = asyncio.run(run_two_envs(server))

    assert report_a.completed_learning_sessions == 1
    assert report_a.learning.passed == 1
    assert report_a.learning.system_error == 0
    assert report_b.completed_learning_sessions == 1
    assert report_b.learning.passed == 1
    assert report_b.learning.system_error == 0

    saved_a = json.loads(next((out_a / "trajectories" / "590" / "sessions").glob("*.json")).read_text(encoding="utf-8"))
    saved_b = json.loads(next((out_b / "trajectories" / "590" / "sessions").glob("*.json")).read_text(encoding="utf-8"))
    assert [r["content"] for r in saved_a["assistant_replies"]] == [
        "Shared turn-1 answer.",
        "Final monitor lighting answer for A.",
    ]
    assert [r["content"] for r in saved_b["assistant_replies"]] == [
        "Shared turn-1 answer.",
        "Final monitor lighting answer for B.",
    ]
    assert "misrouted" not in json.dumps(saved_a)
    assert "misrouted" not in json.dumps(saved_b)


def test_step_snapshots_nested_reply_metadata_against_caller_mutation_after_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutating nested lists/dicts in AssistantReply.metadata after step() returns a follow-up does not corrupt persisted session JSON."""
    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, TurnInput

    secret = "metadata-boundary-secret-771"
    monkeypatch.setenv("EVAL_TEST_KEY", secret)

    out_dir = tmp_path / "run-metadata-snapshot"

    async def run_flow(base_url: str) -> None:
        model = ModelConfig(model="test-model", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=model,
                judge=model,
                output_dir=out_dir,
                system_name="metadata-check",
            )
        )
        try:
            await env.reset("590")

            s01_t1 = await env.next_session(phase="learning")
            assert isinstance(s01_t1, TurnInput)
            s01_meta_t1 = {"references": ["one"], "trace": {"stage": "initial", "tags": ["v1"]}}
            s01_reply_t1 = AssistantReply(content="Turn 1 general answer.", metadata=s01_meta_t1)
            s01_t2 = await env.step(s01_t1, s01_reply_t1)
            assert isinstance(s01_t2, TurnInput)

            s01_reply_t1.metadata["references"].append("later")
            s01_reply_t1.metadata["trace"]["stage"] = "mutated"
            s01_reply_t1.metadata["trace"]["tags"].append("polluted")
            s01_meta_t1["references"].append("caller-dict-later")

            s01_reply_t2 = AssistantReply(
                content="Turn 2 monitor lighting answer.",
                metadata={"references": ["two"], "trace": {"stage": "final", "tags": ["v2"]}},
            )
            s01_end = await env.step(s01_t2, s01_reply_t2)
            assert isinstance(s01_end, SessionEnd)
            s01_reply_t2.metadata["references"].append("post-end")

            assert await env.next_session(phase="learning") is None

            t01_t1 = await env.next_session(phase="terminal")
            assert isinstance(t01_t1, TurnInput)
            t01_reply_t1 = AssistantReply(
                content="Generic ergonomic suggestion.",
                metadata={"items": [{"k": "before"}]},
            )
            t01_t2 = await env.step(t01_t1, t01_reply_t1)
            assert isinstance(t01_t2, TurnInput)
            t01_reply_t1.metadata["items"][0]["k"] = "after"
            t01_reply_t1.metadata["items"].append({"k": "extra"})

            t01_reply_t2 = AssistantReply.failed(
                f"agent failure carrying {secret}",
                metadata={"attempts": [1], "ctx": {"ok": False}},
            )
            t01_end = await env.step(t01_t2, t01_reply_t2)
            assert isinstance(t01_end, SessionEnd)
            assert t01_end.stop_reason == "system_error"
            t01_reply_t2.metadata["attempts"].append(2)
            t01_reply_t2.metadata["ctx"]["ok"] = True
        finally:
            await env.close()

    with LocalOpenAIServer(_followup_on_first_turn) as server:
        asyncio.run(run_flow(server.base_url))

    sessions_dir = out_dir / "trajectories" / "590" / "sessions"
    s01_path = next(sessions_dir.glob("*s01*.json"))
    t01_path = next(sessions_dir.glob("*t01*.json"))

    s01_saved = json.loads(s01_path.read_text(encoding="utf-8"))
    assert s01_saved["assistant_replies"][0]["metadata"] == {
        "references": ["one"],
        "trace": {"stage": "initial", "tags": ["v1"]},
    }
    assert s01_saved["assistant_replies"][1]["metadata"] == {
        "references": ["two"],
        "trace": {"stage": "final", "tags": ["v2"]},
    }

    t01_raw = t01_path.read_text(encoding="utf-8")
    assert secret not in t01_raw
    t01_saved = json.loads(t01_raw)
    assert t01_saved["assistant_replies"][0]["metadata"] == {"items": [{"k": "before"}]}
    assert t01_saved["assistant_replies"][1]["metadata"] == {"attempts": [1], "ctx": {"ok": False}}
    assert t01_saved["assistant_replies"][1]["error"] == "agent failure carrying [REDACTED]"
