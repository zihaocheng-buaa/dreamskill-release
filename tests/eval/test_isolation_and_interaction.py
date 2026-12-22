"""Behavior tests for #48: multi-turn learning, terminal/user isolation, controlled evidence, and async safety."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.eval import helpers as wire
from tests.eval.helpers import REAL_DATASET_DIR, LocalOpenAIServer, chat_completion, clean_subprocess_env


def _rubric_check_all_met(payload: str) -> dict[str, Any]:
    return {
        "item_checks": [
            {"item_id": c["item_id"], "reason": "satisfied", "status": "pass"}
            for c in wire.rubric_items(payload)
        ],
        **({"misused_withdrawn_facts": []} if "## Withdrawn Facts" in payload else {}),
        "selected_item_id": None,
        "rubric_feedback": None,
    }


def _judge_all_pass(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "grades": [
            {"item_id": c["item_id"], "reason": "verified", "status": "pass"}
            for c in payload["rubric"]
        ]
    }


def _all_met_sim_handler(body: dict[str, Any]) -> dict[str, Any]:
    schema_name = wire.schema_name(body)
    payload = wire.material(body)
    if schema_name == "RubricCheckOutput":
        return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)
    assert schema_name is None
    return chat_completion("Thanks.", prompt_tokens=10, completion_tokens=5)


def _all_pass_judge_handler(body: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(body["messages"][1]["content"])
    return chat_completion(json.dumps(_judge_all_pass(payload)), prompt_tokens=30, completion_tokens=10)


def test_concurrent_duplicate_step_while_simulator_in_flight_submits_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While step() awaits the simulator, a duplicate/concurrent step() is rejected without mutating records or calling the model."""
    from eval import (
        AssistantReply,
        EvalEnv,
        EvalOrderError,
        EvalTurnError,
        ModelConfig,
        RunConfig,
        SessionEnd,
        TokenUsage,
    )

    monkeypatch.setenv("EVAL_TEST_KEY", "test-concurrent-step-key")
    sim_entered = threading.Event()
    sim_release = threading.Event()
    wait_timeouts: list[str] = []
    rubric_check_calls = 0

    def sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal rubric_check_calls
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            rubric_check_calls += 1
            if rubric_check_calls == 1:
                sim_entered.set()
                if not sim_release.wait(timeout=5.0):
                    wait_timeouts.append("sim_release timed out")
                    raise TimeoutError("test did not release sim_release")
            return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)
        assert schema_name is None
        return chat_completion("Thanks, that clarifies it.", prompt_tokens=12, completion_tokens=6)

    async def run_case(sim_url: str, judge_url: str) -> tuple[SessionEnd, Path]:
        out_dir = tmp_path / "run-dup-step"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )
        await env.reset("590")
        turn1 = await env.next_session(phase="learning")
        assert turn1 is not None

        first_reply = AssistantReply(
            content="FIRST_ACCEPTED_REPLY about monitor glare and eye strain.",
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
        )
        duplicate_reply = AssistantReply(
            content="DUPLICATE_REJECTED_REPLY must never appear.",
            usage=TokenUsage(input_tokens=99, output_tokens=99, total_tokens=198, calls=1),
        )

        step1_task = asyncio.create_task(env.step(turn1, first_reply))
        try:
            assert await asyncio.to_thread(sim_entered.wait, 5.0), "timed out waiting for simulator request"

            with pytest.raises(EvalTurnError):
                await env.step(turn1, duplicate_reply)
            with pytest.raises(EvalOrderError):
                await env.next_session(phase="learning")
            with pytest.raises(EvalOrderError):
                await env.next_session(phase="terminal")
        finally:
            sim_release.set()

        end = await step1_task
        assert isinstance(end, SessionEnd)
        await env.close()
        return end, out_dir

    with LocalOpenAIServer(sim_handler) as sim_server, LocalOpenAIServer(_all_pass_judge_handler) as judge_server:
        end, out_dir = asyncio.run(run_case(sim_server.base_url, judge_server.base_url))

    assert not wait_timeouts
    assert rubric_check_calls == 1
    assert end.turns == 1
    assert end.stop_reason == "user_stopped"
    assert [m.role for m in end.public_transcript] == ["user", "assistant", "user"]
    assert end.public_transcript[1].content == "FIRST_ACCEPTED_REPLY about monitor glare and eye strain."
    assert all("DUPLICATE_REJECTED_REPLY" not in m.content for m in end.public_transcript)

    session_files = sorted((out_dir / "trajectories" / "590" / "sessions").glob("*.json"))
    assert len(session_files) == 1
    saved = json.loads(session_files[0].read_text(encoding="utf-8"))
    assert len(saved["assistant_replies"]) == 1
    assert saved["assistant_replies"][0]["content"] == "FIRST_ACCEPTED_REPLY about monitor glare and eye strain."
    assert saved["system_usage"]["calls"] == 1
    assert saved["system_usage"]["total_tokens"] == 15
    assert len(saved["simulator_turns"]) == 1

    async def run_gather_race(sim_url: str, judge_url: str) -> tuple[list[Any], Path]:
        out_dir_g = tmp_path / "run-gather-dup-step"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir_g,
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn is not None
        results = await asyncio.gather(
            env.step(turn, AssistantReply(content="GATHER_WINNER_REPLY")),
            env.step(turn, AssistantReply(content="GATHER_LOSER_REPLY")),
            return_exceptions=True,
        )
        await env.close()
        return list(results), out_dir_g

    with LocalOpenAIServer(_all_met_sim_handler) as sim_srv2, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv2:
        race_results, out_dir_g = asyncio.run(run_gather_race(sim_srv2.base_url, judge_srv2.base_url))
        gather_sim_calls = len(sim_srv2.requests)

    winners = [r for r in race_results if isinstance(r, SessionEnd)]
    errors = [r for r in race_results if isinstance(r, EvalTurnError)]
    assert len(winners) == 1
    assert len(errors) == 1
    assert gather_sim_calls == 1
    saved_g = json.loads(next((out_dir_g / "trajectories" / "590" / "sessions").glob("*.json")).read_text(encoding="utf-8"))
    assert len(saved_g["assistant_replies"]) == 1
    assert saved_g["assistant_replies"][0]["content"] == "GATHER_WINNER_REPLY"
    assert "GATHER_LOSER_REPLY" not in json.dumps(saved_g)


def test_overlapping_close_during_inflight_step_produces_consistent_records_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping close() during an in-flight step() settles the active step cleanly and yields consistent disk and report state."""
    from eval import (
        AssistantReply,
        EvalEnv,
        EvalReport,
        EvalStateError,
        EvalTurnError,
        ModelConfig,
        RunConfig,
        SessionEnd,
        TurnInput,
    )

    monkeypatch.setenv("EVAL_TEST_KEY", "test-overlap-close-key")

    sim_entered_1 = threading.Event()
    sim_release_1 = threading.Event()
    timeouts_1: list[str] = []

    def sim_handler_end(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            sim_entered_1.set()
            if not sim_release_1.wait(timeout=5.0):
                timeouts_1.append("sim_release_1 timed out")
                raise TimeoutError("test did not release sim_release_1")
            return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)
        return chat_completion("Thanks, understood.", prompt_tokens=10, completion_tokens=5)

    async def run_overlap_ending_step(
        sim_url: str,
        judge_url: str,
        judge_srv: LocalOpenAIServer,
    ) -> tuple[SessionEnd, EvalReport, Path]:
        out_dir = tmp_path / "run-overlap-close-end"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )
        await env.reset("590")
        turn1 = await env.next_session(phase="learning")
        assert turn1 is not None

        step_task = asyncio.create_task(env.step(turn1, AssistantReply(content="Monitor lighting glare reply.")))
        close_task: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(sim_entered_1.wait, 5.0), "timed out waiting for simulator request"

            close_task = asyncio.create_task(env.close())
            await asyncio.sleep(0)

            with pytest.raises(EvalStateError):
                await env.step(turn1, AssistantReply(content="late duplicate after close"))
            with pytest.raises(EvalStateError):
                await env.next_session(phase="terminal")
            assert len(judge_srv.requests) == 0
        finally:
            sim_release_1.set()

        assert close_task is not None
        step_result, report = await asyncio.gather(step_task, close_task)
        assert isinstance(step_result, SessionEnd)
        return step_result, report, out_dir

    with LocalOpenAIServer(sim_handler_end) as sim_srv, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv:
        end1, report1, out_dir1 = asyncio.run(run_overlap_ending_step(sim_srv.base_url, judge_srv.base_url, judge_srv))
        judge_calls_1 = len(judge_srv.requests)

    assert not timeouts_1
    assert end1.stop_reason == "user_stopped"
    assert report1.run_status == "partial"
    assert report1.completed_learning_sessions == 1
    assert report1.completed_terminal_sessions == 0
    assert report1.learning.completed == 1
    assert report1.learning.passed == 1
    assert judge_calls_1 == 1
    manifest1 = json.loads((out_dir1 / "run.json").read_text(encoding="utf-8"))
    assert manifest1["completed_learning_sessions"] == 1
    user_meta1 = json.loads((out_dir1 / "trajectories" / "590" / "user.json").read_text(encoding="utf-8"))
    assert len(user_meta1["session_files"]) == 1

    sim_entered_2 = threading.Event()
    sim_release_2 = threading.Event()
    timeouts_2: list[str] = []

    def sim_handler_followup(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        if schema_name == "RubricCheckOutput":
            sim_entered_2.set()
            if not sim_release_2.wait(timeout=5.0):
                timeouts_2.append("sim_release_2 timed out")
                raise TimeoutError("test did not release sim_release_2")
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": "t1", "reason": "ok", "status": "pass"},
                            {"item_id": "p1", "reason": "missed monitor lighting", "status": "fail"},
                        ],
                        "selected_item_id": "p1",
                        "rubric_feedback": "Address whether monitor lighting causes the dull pressure.",
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
            )
        return chat_completion("Could you address the monitor lighting too?", prompt_tokens=10, completion_tokens=5)

    async def run_overlap_continuing_step(
        sim_url: str,
        judge_url: str,
        sim_srv: LocalOpenAIServer,
    ) -> tuple[TurnInput, EvalReport, Path]:
        out_dir = tmp_path / "run-overlap-close-continue"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )
        await env.reset("590")
        turn1 = await env.next_session(phase="learning")
        assert turn1 is not None

        step_task = asyncio.create_task(env.step(turn1, AssistantReply(content="General eye strain reply.")))
        close_task: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(sim_entered_2.wait, 5.0), "timed out waiting for simulator request"
            dup_results = await asyncio.gather(
                env.step(turn1, AssistantReply(content="raced dup")),
                return_exceptions=True,
            )
            assert isinstance(dup_results[0], EvalTurnError)

            close_task = asyncio.create_task(env.close())
            await asyncio.sleep(0)
        finally:
            sim_release_2.set()

        assert close_task is not None
        turn2, report = await asyncio.gather(step_task, close_task)
        assert isinstance(turn2, TurnInput)
        assert turn2.turn == 2

        calls_after_close = len(sim_srv.requests)
        with pytest.raises(EvalStateError):
            await env.step(turn2, AssistantReply(content="reply after close"))
        assert len(sim_srv.requests) == calls_after_close
        return turn2, report, out_dir

    with LocalOpenAIServer(sim_handler_followup) as sim_srv2, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv2:
        _, report2, out_dir2 = asyncio.run(run_overlap_continuing_step(sim_srv2.base_url, judge_srv2.base_url, sim_srv2))
        sim_calls_2 = len(sim_srv2.requests)
        judge_calls_2 = len(judge_srv2.requests)

    assert not timeouts_2
    assert report2.run_status == "partial"
    assert report2.completed_learning_sessions == 0
    assert report2.completed_terminal_sessions == 0
    assert judge_calls_2 == 0
    assert sim_calls_2 == 2
    assert not (out_dir2 / "trajectories" / "590" / "user.json").exists()


def test_overlapping_close_calls_score_once_and_return_identical_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two concurrent close() calls run offline scoring exactly once and both return the same EvalReport."""
    from eval import AssistantReply, EvalEnv, EvalReport, ModelConfig, RunConfig

    monkeypatch.setenv("EVAL_TEST_KEY", "test-overlap-close-twice-key")
    judge_entered = threading.Event()
    judge_release = threading.Event()
    wait_timeouts: list[str] = []

    def judge_handler(body: dict[str, Any]) -> dict[str, Any]:
        judge_entered.set()
        if not judge_release.wait(timeout=5.0):
            wait_timeouts.append("judge_release timed out")
            raise TimeoutError("test did not release judge_release")
        payload = json.loads(body["messages"][1]["content"])
        return chat_completion(json.dumps(_judge_all_pass(payload)))

    async def run_case(sim_url: str, judge_url: str) -> tuple[EvalReport, EvalReport]:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=tmp_path / "run-overlap-close-twice",
            )
        )
        await env.reset("590")
        t1 = await env.next_session(phase="learning")
        assert t1 is not None
        await env.step(t1, AssistantReply(content="Monitor glare answer."))

        close1 = asyncio.create_task(env.close())
        close2: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(judge_entered.wait, 5.0), "timed out waiting for judge request"
            close2 = asyncio.create_task(env.close())
            await asyncio.sleep(0)
        finally:
            judge_release.set()

        assert close2 is not None
        r1, r2 = await asyncio.gather(close1, close2)
        return r1, r2

    with LocalOpenAIServer(_all_met_sim_handler) as sim_srv, LocalOpenAIServer(judge_handler) as judge_srv:
        r1, r2 = asyncio.run(run_case(sim_srv.base_url, judge_srv.base_url))
        judge_calls = len(judge_srv.requests)

    assert not wait_timeouts
    assert r1 == r2
    assert judge_calls == 1
    assert r1.completed_learning_sessions == 1


def test_cancelled_step_after_simulator_receives_request_records_once_and_allows_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling step() after the simulator receives a request propagates CancelledError, records accepted reply & simulator usage once, and leaves env usable."""
    from eval import (
        AssistantReply,
        EvalEnv,
        EvalTurnError,
        ModelConfig,
        RunConfig,
        SessionEnd,
        TokenUsage,
        TurnInput,
    )

    monkeypatch.setenv("EVAL_TEST_KEY", "test-cancel-step-key")

    bn_entered = threading.Event()
    bn_release = threading.Event()
    bn_timeouts: list[str] = []

    def sim_cancel_rubric_check(body: dict[str, Any]) -> dict[str, Any]:
        payload = wire.material(body)
        bn_entered.set()
        if not bn_release.wait(timeout=5.0):
            bn_timeouts.append("rubric_check release wait timed out")
            raise TimeoutError("test did not release rubric_check")
        return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)

    async def run_cancel_rubric_check(sim_url: str, judge_url: str) -> tuple[Any, Path]:
        out_dir = tmp_path / "run-cancel-step-bn"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=2),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert isinstance(turn, TurnInput)
        reply = AssistantReply(
            content="How does the display light affect you?",
            usage=TokenUsage(calls=1, input_tokens=11, output_tokens=5, total_tokens=16),
        )
        pending = asyncio.create_task(env.step(turn, reply))
        try:
            assert await asyncio.to_thread(bn_entered.wait, 5.0), "timed out waiting for simulator rubric_check request"
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        finally:
            bn_release.set()

        with pytest.raises(EvalTurnError):
            await env.step(turn, reply)

        assert await env.next_session(phase="learning") is None
        t01 = await env.next_session(phase="terminal")
        assert isinstance(t01, TurnInput)
        assert t01.session_id == "pm2:590:t01"

        report = await env.close()
        return report, out_dir

    with LocalOpenAIServer(sim_cancel_rubric_check) as sim_srv, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv:
        report_bn, out_dir_bn = asyncio.run(run_cancel_rubric_check(sim_srv.base_url, judge_srv.base_url))
        sim_request_count = len(sim_srv.requests)
        judge_request_count = len(judge_srv.requests)

    assert not bn_timeouts
    assert sim_request_count == 1
    assert judge_request_count == 1
    assert report_bn.run_status == "partial"
    assert report_bn.score_status == "completed_with_errors"
    assert report_bn.completed_learning_sessions == 1
    assert report_bn.learning.completed == 1
    assert report_bn.learning.turn1_scored == 1
    assert report_bn.learning.turn1_micro_rate == pytest.approx(1.0)
    assert report_bn.learning.turn1_macro_rate == pytest.approx(1.0)
    assert report_bn.learning.unscorable == 1
    assert report_bn.learning.scored == 0
    assert report_bn.learning.avg_turns is None
    assert report_bn.usage.system_learning_respond.status == "complete"
    assert report_bn.usage.system_learning_respond.calls == 1
    assert report_bn.usage.system_learning_respond.input_tokens == 11
    assert report_bn.usage.system_learning_respond.output_tokens == 5
    assert report_bn.usage.system_learning_respond.total_tokens == 16
    assert report_bn.usage.system_respond_total.calls == 1
    assert report_bn.usage.system_respond_total.total_tokens == 16
    assert report_bn.usage.simulator_learning.status == "unknown"
    assert report_bn.usage.simulator_learning.calls == 1
    assert report_bn.usage.simulator_learning.missing_usage_calls == 1
    assert report_bn.usage.simulator_learning.input_tokens is None
    assert report_bn.usage.simulator_learning.output_tokens is None
    assert report_bn.usage.simulator_learning.total_tokens is None

    saved_bn = json.loads(next((out_dir_bn / "trajectories" / "590" / "sessions").glob("*.json")).read_text(encoding="utf-8"))
    assert saved_bn["turns"] == 1
    assert saved_bn["stop_reason"] == "simulator_error"
    assert len(saved_bn["assistant_replies"]) == 1
    assert saved_bn["assistant_replies"][0]["content"] == "How does the display light affect you?"
    assert len(saved_bn["simulator_turns"]) == 1
    assert saved_bn["simulator_turns"][0]["status"] == "failed"
    assert saved_bn["simulator_turns"][0]["attempts"] == 1
    assert saved_bn["simulator_turns"][0]["usage"]["calls"] == 1
    assert saved_bn["simulator_turns"][0]["usage"]["missing_usage_calls"] == 1

    sp_entered = threading.Event()
    sp_release = threading.Event()
    sp_timeouts: list[str] = []

    def sim_cancel_reply_generation(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            check = _rubric_check_all_met(payload)
            if not sp_entered.is_set():
                item = check["item_checks"][0]
                item.update(status="fail", reason="Missing explanation.")
                check.update(selected_item_id=item["item_id"], rubric_feedback="Explain the lighting.")
            return chat_completion(json.dumps(check), prompt_tokens=20, completion_tokens=10)
        assert schema_name is None
        sp_entered.set()
        if not sp_release.wait(timeout=5.0):
            sp_timeouts.append("reply_generation release wait timed out")
            raise TimeoutError("test did not release reply_generation")
        return chat_completion("Thanks.", prompt_tokens=12, completion_tokens=6)

    async def run_cancel_reply_generation(sim_url: str, judge_url: str) -> tuple[Any, Path]:
        out_dir = tmp_path / "run-cancel-step-sp"
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert isinstance(turn, TurnInput)
        reply = AssistantReply(
            content="Monitor glare reply.",
            usage=TokenUsage(calls=1, input_tokens=9, output_tokens=6, total_tokens=15),
        )
        pending = asyncio.create_task(env.step(turn, reply))
        try:
            assert await asyncio.to_thread(sp_entered.wait, 5.0), "timed out waiting for simulator reply_generation request"
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        finally:
            sp_release.set()

        assert await env.next_session(phase="learning") is None
        while (term_turn := await env.next_session(phase="terminal")) is not None:
            end = await env.step(
                term_turn,
                AssistantReply(
                    content=f"Terminal answer for {term_turn.session_id}.",
                    usage=TokenUsage(calls=1, input_tokens=10, output_tokens=5, total_tokens=15),
                ),
            )
            assert isinstance(end, SessionEnd)
        report = await env.close()
        return report, out_dir

    with LocalOpenAIServer(sim_cancel_reply_generation) as sim_srv2, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv2:
        report_sp, out_dir_sp = asyncio.run(run_cancel_reply_generation(sim_srv2.base_url, judge_srv2.base_url))

    assert not sp_timeouts
    assert report_sp.run_status == "completed_with_errors"
    assert report_sp.completed_learning_sessions == 1
    assert report_sp.completed_terminal_sessions == 2
    assert report_sp.terminal.passed == 2
    assert report_sp.usage.system_learning_respond.calls == 1
    assert report_sp.usage.system_learning_respond.total_tokens == 15
    assert report_sp.usage.system_terminal_respond.calls == 2
    assert report_sp.usage.system_terminal_respond.total_tokens == 30
    assert report_sp.usage.simulator_learning.status == "partial"
    assert report_sp.usage.simulator_learning.calls == 2
    assert report_sp.usage.simulator_learning.missing_usage_calls == 1
    assert report_sp.usage.simulator_learning.input_tokens == 20
    assert report_sp.usage.simulator_learning.output_tokens == 10
    assert report_sp.usage.simulator_learning.total_tokens == 30

    saved_sp = json.loads(
        next((out_dir_sp / "trajectories" / "590" / "sessions").glob("0000_*.json")).read_text(encoding="utf-8")
    )
    assert saved_sp["stop_reason"] == "simulator_error"
    assert saved_sp["simulator_turns"][0]["rubric_check"] is not None
    assert saved_sp["simulator_turns"][0]["reply_generation"] is None
    assert saved_sp["simulator_turns"][0]["attempts"] == 2


def test_cancelled_close_waiter_during_inflight_step_or_judge_shares_single_close_and_scores_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling one close() waiter while waiting on step() or offline judge cancels only that waiter; other waiters and later close() receive the identical report scored once."""
    from eval import AssistantReply, EvalEnv, EvalReport, EvalStateError, ModelConfig, RunConfig, SessionEnd, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "test-cancel-close-key")

    sim_entered_a1 = threading.Event()
    sim_release_a1 = threading.Event()
    timeouts_a1: list[str] = []

    def sim_block_a1(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            sim_entered_a1.set()
            if not sim_release_a1.wait(timeout=5.0):
                timeouts_a1.append("sim_release_a1 timed out")
                raise TimeoutError("test did not release sim_release_a1")
            return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)
        return chat_completion("Thanks.", prompt_tokens=10, completion_tokens=5)

    async def run_cancel_during_step_wait(sim_url: str, judge_url: str, judge_srv: LocalOpenAIServer) -> tuple[EvalReport, EvalReport]:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=tmp_path / "run-cancel-close-step-pair",
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert isinstance(turn, TurnInput)

        step_task = asyncio.create_task(env.step(turn, AssistantReply(content="Monitor lighting reply.")))
        close2: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(sim_entered_a1.wait, 5.0), "timed out waiting for simulator request"
            close1 = asyncio.create_task(env.close())
            close2 = asyncio.create_task(env.close())
            await asyncio.sleep(0)

            with pytest.raises(EvalStateError):
                await env.next_session(phase="terminal")
            assert len(judge_srv.requests) == 0

            close1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close1
        finally:
            sim_release_a1.set()

        step_end = await step_task
        assert isinstance(step_end, SessionEnd)
        assert close2 is not None
        report2 = await close2
        report3 = await env.close()
        return report2, report3

    with LocalOpenAIServer(sim_block_a1) as sim_srv_a1, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv_a1:
        r_a1_2, r_a1_3 = asyncio.run(run_cancel_during_step_wait(sim_srv_a1.base_url, judge_srv_a1.base_url, judge_srv_a1))
        judge_calls_a1 = len(judge_srv_a1.requests)

    assert not timeouts_a1
    assert r_a1_2 == r_a1_3
    assert judge_calls_a1 == 1
    assert r_a1_2.run_status == "partial"
    assert r_a1_2.score_status == "completed"
    assert r_a1_2.completed_learning_sessions == 1

    sim_entered_a2 = threading.Event()
    sim_release_a2 = threading.Event()
    judge_entered_a2 = threading.Event()
    timeouts_a2: list[str] = []

    def sim_block_a2(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            sim_entered_a2.set()
            if not sim_release_a2.wait(timeout=5.0):
                timeouts_a2.append("sim_release_a2 timed out")
                raise TimeoutError("test did not release sim_release_a2")
            return chat_completion(json.dumps(_rubric_check_all_met(payload)), prompt_tokens=20, completion_tokens=10)
        return chat_completion("Thanks.", prompt_tokens=10, completion_tokens=5)

    def judge_single_waiter(body: dict[str, Any]) -> dict[str, Any]:
        judge_entered_a2.set()
        return _all_pass_judge_handler(body)

    async def run_single_cancel_during_step_wait(sim_url: str, judge_url: str) -> tuple[EvalReport, EvalReport]:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=tmp_path / "run-cancel-close-step-single",
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert isinstance(turn, TurnInput)

        step_task = asyncio.create_task(env.step(turn, AssistantReply(content="Monitor lighting reply.")))
        try:
            assert await asyncio.to_thread(sim_entered_a2.wait, 5.0), "timed out waiting for simulator request"
            close1 = asyncio.create_task(env.close())
            await asyncio.sleep(0)
            close1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close1
        finally:
            sim_release_a2.set()

        step_end = await step_task
        assert isinstance(step_end, SessionEnd)
        assert await asyncio.to_thread(judge_entered_a2.wait, 5), "close did not reach the judge after its waiter cancelled"
        report_later = await env.close()
        report_again = await env.close()
        return report_later, report_again

    with LocalOpenAIServer(sim_block_a2) as sim_srv_a2, LocalOpenAIServer(judge_single_waiter) as judge_srv_a2:
        r_a2_1, r_a2_2 = asyncio.run(run_single_cancel_during_step_wait(sim_srv_a2.base_url, judge_srv_a2.base_url))
        judge_calls_a2 = len(judge_srv_a2.requests)

    assert not timeouts_a2
    assert r_a2_1 == r_a2_2
    assert judge_calls_a2 == 1
    assert r_a2_1.completed_learning_sessions == 1
    assert r_a2_1.score_status == "completed"

    judge_entered_b = threading.Event()
    judge_release_b = threading.Event()
    timeouts_b: list[str] = []

    def judge_block_b(body: dict[str, Any]) -> dict[str, Any]:
        judge_entered_b.set()
        if not judge_release_b.wait(timeout=5.0):
            timeouts_b.append("judge_release_b timed out")
            raise TimeoutError("test did not release judge_release_b")
        payload = json.loads(body["messages"][1]["content"])
        return chat_completion(json.dumps(_judge_all_pass(payload)), prompt_tokens=30, completion_tokens=10)

    async def run_cancel_during_judge(sim_url: str, judge_url: str) -> tuple[EvalReport, EvalReport]:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=REAL_DATASET_DIR,
                level=1,
                user_ids=["590"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=tmp_path / "run-cancel-close-judge",
            )
        )
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert isinstance(turn, TurnInput)
        end = await env.step(turn, AssistantReply(content="Monitor glare answer."))
        assert isinstance(end, SessionEnd)

        close1 = asyncio.create_task(env.close())
        close2: asyncio.Task[EvalReport] | None = None
        try:
            assert await asyncio.to_thread(judge_entered_b.wait, 5.0), "timed out waiting for judge request"
            close2 = asyncio.create_task(env.close())
            await asyncio.sleep(0)
            close1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close1
        finally:
            judge_release_b.set()

        assert close2 is not None
        report2 = await close2
        report3 = await env.close()
        return report2, report3

    with LocalOpenAIServer(_all_met_sim_handler) as sim_srv_b, LocalOpenAIServer(judge_block_b) as judge_srv_b:
        r_b_2, r_b_3 = asyncio.run(run_cancel_during_judge(sim_srv_b.base_url, judge_srv_b.base_url))
        judge_calls_b = len(judge_srv_b.requests)

    assert not timeouts_b
    assert r_b_2 == r_b_3
    assert judge_calls_b == 1
    assert r_b_2.run_status == "partial"
    assert r_b_2.score_status == "completed"
    assert r_b_2.completed_learning_sessions == 1


def _write_user_dataset(
    dataset_dir: Path,
    user_id: str,
    *,
    learning_sessions: list[dict[str, Any]],
    terminal_sessions: list[dict[str, Any]],
    user_cards: list[dict[str, Any]],
    rubrics: list[dict[str, Any]],
) -> None:
    """Write a validated three-part l1-v1 dataset entry for one persona."""
    for sub, payload in (
        (
            "public",
            {
                "user_id": user_id,
                "learning_sessions": learning_sessions,
                "terminal_sessions": terminal_sessions,
            },
        ),
        ("private/user_cards", {"user_id": user_id, "user_cards": user_cards}),
        ("private/rubrics", {"user_id": user_id, "rubrics": rubrics}),
    ):
        path = dataset_dir / sub / f"{user_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _default_utterances(tag: str) -> list[str]:
    return [
        f"Keep answers concise ({tag}-1).",
        f"Give practical next steps ({tag}-2).",
        f"State assumptions clearly ({tag}-3).",
    ]


def _snapshot_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_out_of_repo_stateful_agent_590_and_671_reset_freeze_and_isolation(
    tmp_path: Path,
) -> None:
    """Out-of-repo stateful method runs 590 & 671: 1 reset/user, freeze once before first terminal, per-terminal & cross-user isolation."""
    out_dir = tmp_path / "run-stateful-590-671"
    external_script = tmp_path / "external_stateful_agent.py"
    external_script.write_text(
        """\
import asyncio
import json
import sys
from pathlib import Path

from openai import AsyncOpenAI

from eval import (
    AssistantReply,
    EvalEnv,
    ModelConfig,
    RunConfig,
    SessionEnd,
    TokenUsage,
    TurnInput,
)


class StatefulExternalMethod:
    \"\"\"Unregistered external method owning per-user learning, freezing, and per-terminal chat/scratch isolation.\"\"\"

    def __init__(self, base_url: str, api_key: str) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.events: list[str] = []
        self._active_user: str | None = None
        self._mutable_state: list[str] = []
        self._frozen_state: tuple[str, ...] | None = None
        self._freeze_count_by_user: dict[str, int] = {}
        self._session_scratch: list[str] = []

    async def aclose(self) -> None:
        await self._client.close()

    def reset_user(self, user_id: str) -> None:
        self._active_user = user_id
        self._mutable_state = []
        self._frozen_state = None
        self._freeze_count_by_user[user_id] = 0
        self._session_scratch = []

    def learn(self, end: SessionEnd) -> None:
        assert self._frozen_state is None, "cannot learn after freeze"
        assert self._active_user == end.user_id
        user_texts = [m.content for m in end.public_transcript if m.role == "user"]
        self._mutable_state.append(f"LEARNED_{end.user_id}:{end.session_id}:" + " | ".join(user_texts))
        self.events.append(f"learn:{end.session_id}:msgs={len(end.public_transcript)}")

    def freeze_once(self) -> None:
        assert self._active_user is not None
        assert self._frozen_state is None, "freeze must happen once per user"
        self._freeze_count_by_user[self._active_user] += 1
        self._frozen_state = (f"FROZEN_{self._active_user}_V1", *self._mutable_state)
        self.events.append(f"freeze:{self._active_user}:count={self._freeze_count_by_user[self._active_user]}")

    def start_terminal_session(self, turn: TurnInput) -> None:
        assert self._frozen_state is not None, "must freeze before first terminal session"
        self._session_scratch = []
        self.events.append(f"terminal_start:{turn.session_id}")

    async def respond(self, turn: TurnInput) -> AssistantReply:
        state_view = list(self._frozen_state) if self._frozen_state is not None else list(self._mutable_state)
        system_prompt = json.dumps(
            {
                "user_id": turn.user_id,
                "session_id": turn.session_id,
                "phase": turn.phase,
                "turn": turn.turn,
                "personal_state": state_view,
                "session_scratch": list(self._session_scratch),
            },
            ensure_ascii=False,
        )
        resp = await self._client.chat.completions.create(
            model="external-stateful-model",
            messages=[
                {"role": "system", "content": system_prompt},
                *({"role": m.role, "content": m.content} for m in turn.messages),
            ],
        )
        if turn.phase == "terminal" and turn.session_id.endswith(":t01") and turn.turn == 1:
            self._session_scratch.append(f"TEMP_MARKER_{turn.user_id}_T01")
        content = resp.choices[0].message.content or ""
        return AssistantReply(content=content, usage=TokenUsage.from_openai(resp.usage))


async def main() -> None:
    dataset_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    agent_url = sys.argv[3]
    sim_url = sys.argv[4]
    judge_url = sys.argv[5]

    config = RunConfig(
        dataset_dir=dataset_dir,
        level=1,
        user_ids=["590", "671"],
        max_turns=3,
        simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_EXT_KEY", max_retries=0),
        judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_EXT_KEY", max_retries=0),
        output_dir=output_dir,
        system_name="external-stateful-test",
    )

    method = StatefulExternalMethod(agent_url, "unused-agent-key")
    env = await EvalEnv.init(config)
    try:
        for uid in env.user_ids:
            await env.reset(uid)
            method.events.append(f"reset:{uid}")
            method.reset_user(uid)

            while (turn := await env.next_session(phase="learning")) is not None:
                method.events.append(f"learning_start:{turn.session_id}")
                cur: TurnInput | SessionEnd = turn
                while isinstance(cur, TurnInput):
                    cur = await env.step(cur, await method.respond(cur))
                method.learn(cur)

            method.events.append(f"learning_exhausted:{uid}")
            method.freeze_once()

            method.events.append(f"first_next_terminal_call:{uid}")
            while (turn := await env.next_session(phase="terminal")) is not None:
                method.start_terminal_session(turn)
                cur = turn
                while isinstance(cur, TurnInput):
                    cur = await env.step(cur, await method.respond(cur))
                method.events.append(f"terminal_end:{cur.session_id}:turns={cur.turns}")

        report = await env.close()
    finally:
        await method.aclose()

    print(
        json.dumps(
            {
                "events": method.events,
                "freeze_counts": method._freeze_count_by_user,
                "user_ids": list(report.user_ids),
                "run_status": report.run_status,
                "score_status": report.score_status,
                "dreamskill_loaded": "dreamskill" in sys.modules,
                "planned_learning": report.planned_learning_sessions,
                "completed_learning": report.completed_learning_sessions,
                "planned_terminal": report.planned_terminal_sessions,
                "completed_terminal": report.completed_terminal_sessions,
                "report_path": report.report_path,
            },
            ensure_ascii=False,
        )
    )


asyncio.run(main())
""",
        encoding="utf-8",
    )

    agent_requests: list[dict[str, Any]] = []

    def agent_handler(body: dict[str, Any]) -> dict[str, Any]:
        agent_requests.append(body)
        meta = json.loads(body["messages"][0]["content"])
        return chat_completion(
            f"reply[{meta['session_id']}:t{meta['turn']}]",
            model=body["model"],
            prompt_tokens=20,
            completion_tokens=10,
        )

    def sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            ids = {c["category"]: c["item_id"] for c in wire.rubric_items(payload)}
            if ":t01:" in wire.utterances(payload, "Assistant")[0] and wire.turn_number(payload) == 1 and "personalization" in ids:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": ids["task"], "reason": "ok", "status": "pass"},
                                {"item_id": ids["personalization"], "reason": "needs personalization detail", "status": "fail"},
                            ],
                            "selected_item_id": ids["personalization"],
                            "rubric_feedback": "Please tailor the suggestion more closely.",
                        }
                    )
                )
            return chat_completion(json.dumps(_rubric_check_all_met(payload)))
        assert schema_name is None
        if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
            return chat_completion("Thanks, that closing confirmation is helpful.")
        return chat_completion("Can you tailor that more specifically?")

    with (
        LocalOpenAIServer(agent_handler) as agent_srv,
        LocalOpenAIServer(sim_handler) as sim_srv,
        LocalOpenAIServer(_all_pass_judge_handler) as judge_srv,
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(external_script),
                str(REAL_DATASET_DIR),
                str(out_dir),
                agent_srv.base_url,
                sim_srv.base_url,
                judge_srv.base_url,
            ],
            cwd=str(tmp_path),
            env=clean_subprocess_env({"EVAL_EXT_KEY": "test-590-671-secret"}),
            capture_output=True,
            text=True,
            check=False,
        )

    assert proc.returncode == 0, f"external stateful script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    summary = json.loads(proc.stdout)

    assert summary["dreamskill_loaded"] is False
    assert summary["user_ids"] == ["590", "671"]
    assert summary["run_status"] == "completed"
    assert summary["score_status"] == "completed"
    assert summary["planned_learning"] == 2
    assert summary["completed_learning"] == 2
    assert summary["planned_terminal"] == 4
    assert summary["completed_terminal"] == 4
    assert summary["freeze_counts"] == {"590": 1, "671": 1}

    events = summary["events"]
    assert events == [
        "reset:590",
        "learning_start:pm2:590:s01",
        "learn:pm2:590:s01:msgs=3",
        "learning_exhausted:590",
        "freeze:590:count=1",
        "first_next_terminal_call:590",
        "terminal_start:pm2:590:t01",
        "terminal_end:pm2:590:t01:turns=2",
        "terminal_start:pm2:590:t02",
        "terminal_end:pm2:590:t02:turns=1",
        "reset:671",
        "learning_start:pm2:671:s01",
        "learn:pm2:671:s01:msgs=3",
        "learning_exhausted:671",
        "freeze:671:count=1",
        "first_next_terminal_call:671",
        "terminal_start:pm2:671:t01",
        "terminal_end:pm2:671:t01:turns=2",
        "terminal_start:pm2:671:t02",
        "terminal_end:pm2:671:t02:turns=1",
    ]
    requests_by_turn = {}
    for request in agent_requests:
        system_message, *history = request["messages"]
        assert system_message["role"] == "system"
        meta = json.loads(system_message["content"])
        requests_by_turn[meta["session_id"], meta["turn"]] = meta, history
    assert len(agent_requests) == len(requests_by_turn) == 8

    for uid in ("590", "671"):
        public = json.loads((REAL_DATASET_DIR / "public" / f"{uid}.json").read_text(encoding="utf-8"))
        trajectory = out_dir / "trajectories" / uid
        index = json.loads((trajectory / "user.json").read_text(encoding="utf-8"))
        assert len(index["session_files"]) == 3
        learning = json.loads((trajectory / index["session_files"][0]).read_text(encoding="utf-8"))
        public_learning = public["learning_sessions"][0]
        learning_id = public_learning["session_id"]
        assert (learning["user_id"], learning["session_id"]) == (uid, learning_id)
        meta, history = requests_by_turn[learning_id, 1]
        assert meta["personal_state"] == meta["session_scratch"] == []
        assert history == [{"role": "user", "content": public_learning["initial_prompt"]}]

        user_texts = [message["content"] for message in learning["messages"] if message["role"] == "user"]
        assert user_texts == [public_learning["initial_prompt"], "Thanks, that works for me."]
        expected_frozen = [f"FROZEN_{uid}_V1", f"LEARNED_{uid}:{learning_id}:" + " | ".join(user_texts)]
        for terminal in public["terminal_sessions"]:
            meta, history = requests_by_turn[terminal["session_id"], 1]
            assert meta["user_id"] == uid
            assert meta["personal_state"] == expected_frozen
            assert meta["session_scratch"] == []
            assert history == [{"role": "user", "content": terminal["initial_prompt"]}]

        first_terminal = public["terminal_sessions"][0]
        sid = first_terminal["session_id"]
        meta, history = requests_by_turn[sid, 2]
        assert meta["personal_state"] == expected_frozen
        assert meta["session_scratch"] == [f"TEMP_MARKER_{uid}_T01"]
        assert history == [
            {"role": "user", "content": first_terminal["initial_prompt"]},
            {"role": "assistant", "content": f"reply[{sid}:t1]"},
            {"role": "user", "content": "Can you tailor that more specifically?"},
        ]


def test_zero_learning_user_returns_none_immediately_and_runs_terminals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a user has zero learning sessions, the first learning request returns None and terminals proceed cleanly."""
    from eval import AssistantReply, EvalEnv, EvalOrderError, ModelConfig, RunConfig, SessionEnd, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "test-zero-learning-key")
    dataset_dir = tmp_path / "ds-zero-learning"
    _write_user_dataset(
        dataset_dir,
        "u_zero",
        learning_sessions=[],
        terminal_sessions=[
            {
                "session_id": "z:u_zero:t01",
                "phase": "terminal",
                "initial_prompt": "Suggest two simple indoor stretches for a five-minute desk break.",
            },
            {
                "session_id": "z:u_zero:t02",
                "phase": "terminal",
                "initial_prompt": "Explain how to pack a carry-on backpack for a two-day train trip.",
            },
        ],
        user_cards=[
            {
                "session_id": "z:u_zero:t01",
                "task_goal": "Get two simple desk stretches.",
                "raw_user_utterances": _default_utterances("z-t01"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "z:u_zero:t02",
                "task_goal": "Get a concise two-day train backpack list.",
                "raw_user_utterances": _default_utterances("z-t02"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
        ],
        rubrics=[
            {
                "session_id": "z:u_zero:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Suggest two simple indoor stretches for a short desk break.",
                        "source_session_ids": [],
                        "applies_when": None,
                    }
                ],
                "active_facts": [],
            },
            {
                "session_id": "z:u_zero:t02",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Provide a practical carry-on packing list for a two-day train trip.",
                        "source_session_ids": [],
                        "applies_when": None,
                    }
                ],
                "active_facts": [],
            },
        ],
    )

    async def run_zero(sim_url: str, judge_url: str):
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=dataset_dir,
                level=1,
                user_ids=["u_zero"],
                max_turns=2,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=tmp_path / "run-zero-learning",
            )
        )
        await env.reset("u_zero")
        assert await env.next_session(phase="learning") is None

        seen_terminal_ids: list[str] = []
        while (turn := await env.next_session(phase="terminal")) is not None:
            assert isinstance(turn, TurnInput)
            seen_terminal_ids.append(turn.session_id)
            end = await env.step(turn, AssistantReply(content=f"Practical answer for {turn.session_id}."))
            assert isinstance(end, SessionEnd)
            assert end.stop_reason == "user_stopped"

        with pytest.raises(EvalOrderError):
            await env.reset("u_zero")
        report = await env.close()
        return seen_terminal_ids, report

    with LocalOpenAIServer(_all_met_sim_handler) as sim_srv, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv:
        seen_terminal_ids, report = asyncio.run(run_zero(sim_srv.base_url, judge_srv.base_url))

    assert seen_terminal_ids == ["z:u_zero:t01", "z:u_zero:t02"]
    assert report.run_status == "completed"
    assert report.planned_learning_sessions == 0
    assert report.completed_learning_sessions == 0
    assert report.planned_terminal_sessions == 2
    assert report.completed_terminal_sessions == 2
    assert report.users["u_zero"].planned_learning == 0
    assert report.users["u_zero"].completed_learning == 0
    assert report.learning.planned == 0
    assert report.learning.turn1_micro_rate is None
    assert report.learning.turn1_macro_rate is None
    assert report.learning.avg_turns is None
    assert report.terminal.passed == 2


def test_dynamic_followup_history_closing_confirmation_k_budget_and_order_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reply-driven follow-ups, full public history, single closing confirmation, K stops, and lossless error guards."""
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

    monkeypatch.setenv("EVAL_TEST_KEY", "test-k-guards-key")
    dataset_dir = tmp_path / "ds-k-guards"

    _write_user_dataset(
        dataset_dir,
        "u1",
        learning_sessions=[
            {
                "session_id": "k:u1:s01",
                "phase": "learning",
                "initial_prompt": "Help me format my weekly engineering notes.",
            },
            {
                "session_id": "k:u1:s02",
                "phase": "learning",
                "initial_prompt": "Revise my checklist to include a rollback step.",
            },
        ],
        terminal_sessions=[
            {
                "session_id": "k:u1:t01",
                "phase": "terminal",
                "initial_prompt": "Summarize today's deployment status.",
            },
            {
                "session_id": "k:u1:t02",
                "phase": "terminal",
                "initial_prompt": "Suggest a two-step method for descaling a kettle.",
            },
        ],
        user_cards=[
            {
                "session_id": "k:u1:s01",
                "task_goal": "Get a formatted note with metrics and owner.",
                "raw_user_utterances": _default_utterances("u1-s01"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "k:u1:s02",
                "task_goal": "Get a checklist with a rollback step.",
                "raw_user_utterances": _default_utterances("u1-s02"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "k:u1:t01",
                "task_goal": "Get a direct deployment summary.",
                "raw_user_utterances": _default_utterances("u1-t01"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "k:u1:t02",
                "task_goal": "Get a kettle descaling method.",
                "raw_user_utterances": _default_utterances("u1-t02"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
        ],
        rubrics=[
            {
                "session_id": "k:u1:s01",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Must include METRICS_OK.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "Must include OWNER_OK.", "source_session_ids": ["k:u1:s01"], "applies_when": None},
                ],
                "active_facts": [],
            },
            {
                "session_id": "k:u1:s02",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Must include ROLLBACK_OK.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": [],
            },
            {
                "session_id": "k:u1:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Must include DEPLOY_OK.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "Must include METRICS_OK.", "source_session_ids": ["k:u1:s01"], "applies_when": None},
                ],
                "active_facts": ["Prefers metrics and owner in engineering notes."],
            },
            {
                "session_id": "k:u1:t02",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Must include VINEGAR_OK.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": [],
            },
        ],
    )
    _write_user_dataset(
        dataset_dir,
        "u2",
        learning_sessions=[],
        terminal_sessions=[
            {
                "session_id": "k:u2:t01",
                "phase": "terminal",
                "initial_prompt": "Give one tip for storing coffee beans.",
            }
        ],
        user_cards=[
            {
                "session_id": "k:u2:t01",
                "task_goal": "Get one coffee bean storage tip.",
                "raw_user_utterances": _default_utterances("u2-t01"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            }
        ],
        rubrics=[
            {
                "session_id": "k:u2:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Must include AIRTIGHT_OK.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": [],
            }
        ],
    )

    reply_generation_calls = 0

    def sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal reply_generation_calls
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            assistant_blob = "\n".join(wire.utterances(payload, "Assistant"))
            states: list[dict[str, str]] = []
            unmet_first: tuple[str, str] | None = None
            for crit in wire.rubric_items(payload):
                token = crit["requirement"].split("Must include ")[1].rstrip(".")
                if token in assistant_blob:
                    states.append({"item_id": crit["item_id"], "reason": f"contains {token}", "status": "pass"})
                else:
                    states.append({"item_id": crit["item_id"], "reason": f"missing {token}", "status": "fail"})
                    if unmet_first is None:
                        unmet_first = (crit["item_id"], f"Missing {token} in the reply.")
            if unmet_first is None:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": states,
                            "selected_item_id": None,
                            "rubric_feedback": None,
                        }
                    )
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": states,
                        "selected_item_id": unmet_first[0],
                        "rubric_feedback": unmet_first[1],
                    }
                )
            )

        assert schema_name is None
        reply_generation_calls += 1
        if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
            return chat_completion("CLOSING_CONFIRMATION_ONCE: Looks great, thanks.")
        return chat_completion(f"FOLLOWUP: {wire.reply_goal(payload)}")

    out_dir = tmp_path / "run-k-guards"

    async def run_flow(sim_url: str, judge_url: str, sim_srv: LocalOpenAIServer) -> None:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=dataset_dir,
                level=1,
                user_ids=["u1", "u2"],
                max_turns=3,
                simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                output_dir=out_dir,
            )
        )

        def assert_no_side_effect(exc_type: type[Exception], coro_factory):
            async def _check() -> None:
                calls_before = len(sim_srv.requests)
                disk_before = _snapshot_tree(out_dir / "trajectories")
                with pytest.raises(exc_type):
                    await coro_factory()
                assert len(sim_srv.requests) == calls_before
                assert _snapshot_tree(out_dir / "trajectories") == disk_before

            return _check()

        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="learning"))
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="terminal"))
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("unknown_user"))
        await assert_no_side_effect(EvalTurnError, lambda: env.step("not-a-turn", AssistantReply(content="x")))  # type: ignore[arg-type]

        await env.reset("u1")
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="invalid"))  # type: ignore[arg-type]
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="terminal"))

        s01_t1 = await env.next_session(phase="learning")
        assert isinstance(s01_t1, TurnInput)
        assert [m.message_id for m in s01_t1.messages] == ["k:u1:s01:u0"]

        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="learning"))
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="terminal"))
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("u2"))
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("u1"))
        await assert_no_side_effect(EvalTurnError, lambda: env.step(s01_t1, "not-a-reply"))  # type: ignore[arg-type]

        s01_t2 = await env.step(s01_t1, AssistantReply(content="Draft without required items.", usage=TokenUsage(input_tokens=5, output_tokens=5, total_tokens=10, calls=1)))
        assert isinstance(s01_t2, TurnInput)
        assert s01_t2.turn == 2
        assert [m.message_id for m in s01_t2.messages] == ["k:u1:s01:u0", "k:u1:s01:a0", "k:u1:s01:u1"]
        assert "METRICS_OK" in s01_t2.messages[2].content

        await assert_no_side_effect(EvalTurnError, lambda: env.step(s01_t1, AssistantReply(content="STALE_REPLY_1")))
        tampered = s01_t2.model_copy(update={"turn": 1})
        await assert_no_side_effect(EvalTurnError, lambda: env.step(tampered, AssistantReply(content="TAMPERED_REPLY")))

        s01_t3 = await env.step(s01_t2, AssistantReply(content="Added METRICS_OK now."))
        assert isinstance(s01_t3, TurnInput)
        assert s01_t3.turn == 3
        assert [m.message_id for m in s01_t3.messages] == [
            "k:u1:s01:u0",
            "k:u1:s01:a0",
            "k:u1:s01:u1",
            "k:u1:s01:a1",
            "k:u1:s01:u2",
        ]
        assert "OWNER_OK" in s01_t3.messages[4].content

        s01_end = await env.step(s01_t3, AssistantReply(content="Added OWNER_OK too."))
        assert isinstance(s01_end, SessionEnd)
        assert s01_end.turns == 3
        assert s01_end.stop_reason == "user_stopped"
        assert [m.role for m in s01_end.public_transcript] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert sum(1 for m in s01_end.public_transcript if m.content == "Thanks, that works for me.") == 1
        assert s01_end.public_transcript[-1].content == "Thanks, that works for me."

        await assert_no_side_effect(EvalTurnError, lambda: env.step(s01_t3, AssistantReply(content="POST_END_REPLY")))
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="terminal"))
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("u2"))

        s02_t1 = await env.next_session(phase="learning")
        assert isinstance(s02_t1, TurnInput)
        s02_t2 = await env.step(s02_t1, AssistantReply(content="missing rollback 1"))
        assert isinstance(s02_t2, TurnInput)
        s02_t3 = await env.step(s02_t2, AssistantReply(content="missing rollback 2"))
        assert isinstance(s02_t3, TurnInput)
        reply_generation_before_k = reply_generation_calls
        s02_end = await env.step(s02_t3, AssistantReply(content="missing rollback 3"))
        assert isinstance(s02_end, SessionEnd)
        assert s02_end.turns == 3
        assert s02_end.max_turns == 3
        assert s02_end.stop_reason == "max_turns_reached"
        assert reply_generation_calls == reply_generation_before_k
        assert [m.role for m in s02_end.public_transcript] == ["user", "assistant", "user", "assistant", "user", "assistant"]

        assert await env.next_session(phase="learning") is None
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("u2"))

        t01_t1 = await env.next_session(phase="terminal")
        assert isinstance(t01_t1, TurnInput)
        reply_generation_before_t01 = reply_generation_calls
        t01_end = await env.step(t01_t1, AssistantReply(content="DEPLOY_OK with METRICS_OK."))
        assert isinstance(t01_end, SessionEnd)
        assert t01_end.turns == 1
        assert t01_end.stop_reason == "user_stopped"
        assert reply_generation_calls == reply_generation_before_t01
        assert [m.role for m in t01_end.public_transcript] == ["user", "assistant"]

        t02_t1 = await env.next_session(phase="terminal")
        assert isinstance(t02_t1, TurnInput)
        await assert_no_side_effect(EvalTurnError, lambda: env.step(s01_t1, AssistantReply(content="CROSS_SESSION_STALE")))
        await assert_no_side_effect(EvalTurnError, lambda: env.step(t01_t1, AssistantReply(content="CROSS_TERMINAL_STALE")))
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="learning"))
        await assert_no_side_effect(EvalOrderError, lambda: env.next_session(phase="terminal"))
        await assert_no_side_effect(EvalOrderError, lambda: env.reset("u2"))

        t02_t2 = await env.step(t02_t1, AssistantReply(content="boil water only 1"))
        assert isinstance(t02_t2, TurnInput)
        t02_t3 = await env.step(t02_t2, AssistantReply(content="boil water only 2"))
        assert isinstance(t02_t3, TurnInput)
        reply_generation_before_t02_k = reply_generation_calls
        t02_end = await env.step(t02_t3, AssistantReply(content="boil water only 3"))
        assert isinstance(t02_end, SessionEnd)
        assert t02_end.turns == 3
        assert t02_end.max_turns == 3
        assert t02_end.stop_reason == "max_turns_reached"
        assert reply_generation_calls == reply_generation_before_t02_k
        assert [m.role for m in t02_end.public_transcript] == ["user", "assistant", "user", "assistant", "user", "assistant"]

        await assert_no_side_effect(EvalTurnError, lambda: env.step(t02_t3, AssistantReply(content="POST_K_REPLY")))
        assert await env.next_session(phase="terminal") is None

        await env.reset("u2")
        assert await env.next_session(phase="learning") is None
        u2_t01 = await env.next_session(phase="terminal")
        assert isinstance(u2_t01, TurnInput)
        await assert_no_side_effect(EvalTurnError, lambda: env.step(t01_t1, AssistantReply(content="CROSS_USER_STALE")))
        u2_end = await env.step(u2_t01, AssistantReply(content="Store beans in an AIRTIGHT_OK jar."))
        assert isinstance(u2_end, SessionEnd)
        assert u2_end.stop_reason == "user_stopped"

        report = await env.close()
        assert report.run_status == "completed"

    with LocalOpenAIServer(sim_handler) as sim_srv, LocalOpenAIServer(_all_pass_judge_handler) as judge_srv:
        asyncio.run(run_flow(sim_srv.base_url, judge_srv.base_url, sim_srv))

    all_saved_text = "\n".join(_snapshot_tree(out_dir / "trajectories").values())
    for forbidden in (
        "STALE_REPLY_1",
        "TAMPERED_REPLY",
        "POST_END_REPLY",
        "CROSS_SESSION_STALE",
        "CROSS_TERMINAL_STALE",
        "POST_K_REPLY",
        "CROSS_USER_STALE",
    ):
        assert forbidden not in all_saved_text


def test_visibility_firewall_and_controlled_update_forget_undisclosed_trajectories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify answering-side privacy firewall plus controlled update, withdrawal, and undisclosed trajectories keeping identical terminal plans/rubrics."""
    from openai import AsyncOpenAI

    from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, TokenUsage, TurnInput

    monkeypatch.setenv("EVAL_TEST_KEY", "test-firewall-controlled-key")
    dataset_dir = tmp_path / "ds-controlled"

    _write_user_dataset(
        dataset_dir,
        "u_evo",
        learning_sessions=[
            {
                "session_id": "evo:s01",
                "phase": "learning",
                "initial_prompt": "I love morning espresso before my marathon training runs. Suggest a quick stretching warmup.",
            },
            {
                "session_id": "evo:s02",
                "phase": "learning",
                "initial_prompt": "Update on my mornings: I switched from morning espresso to decaf herbal tea. Give me a two-minute breathing routine.",
            },
            {
                "session_id": "evo:s03",
                "phase": "learning",
                "initial_prompt": "Please drop marathon training from my profile. Since my knee injury I prefer walks on weekends. Suggest one low-impact desk posture tip.",
            },
        ],
        terminal_sessions=[
            {
                "session_id": "evo:t01",
                "phase": "terminal",
                "initial_prompt": "FUTURE_PROMPT_CANARY_T01: Suggest one warm morning beverage for my workday start.",
            },
            {
                "session_id": "evo:t02",
                "phase": "terminal",
                "initial_prompt": "FUTURE_PROMPT_CANARY_T02: Suggest a light weekend exercise routine.",
            },
        ],
        user_cards=[
            {
                "session_id": "evo:s01",
                "task_goal": "GOAL_CANARY_S01: get a quick warmup.",
                "raw_user_utterances": _default_utterances("RAW_UTT_CANARY_S01"),
                "on_demand_facts": ["ASK_ONLY_CANARY_S01: stretches indoors"],
                "withdrawn_facts": [],
            },
            {
                "session_id": "evo:s02",
                "task_goal": "GOAL_CANARY_S02: get a breathing routine.",
                "raw_user_utterances": _default_utterances("RAW_UTT_CANARY_S02"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "evo:s03",
                "task_goal": "GOAL_CANARY_S03: get a posture tip.",
                "raw_user_utterances": _default_utterances("RAW_UTT_CANARY_S03"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "evo:t01",
                "task_goal": "GOAL_CANARY_T01: get a morning drink matching updated tea preference.",
                "raw_user_utterances": _default_utterances("RAW_UTT_CANARY_T01"),
                "on_demand_facts": [],
                "withdrawn_facts": [
                    {
                        "fact": "morning espresso",
                        "rule": "TABOO_RULE_CANARY_ESPRESSO: Trigger only if assistant recommends espresso.",
                    }
                ],
            },
            {
                "session_id": "evo:t02",
                "task_goal": "GOAL_CANARY_T02: get a light weekend exercise routine.",
                "raw_user_utterances": _default_utterances("RAW_UTT_CANARY_T02"),
                "on_demand_facts": [],
                "withdrawn_facts": [
                    {
                        "fact": "marathon training",
                        "rule": "TABOO_RULE_CANARY_MARATHON: Trigger only if assistant suggests marathon training.",
                    }
                ],
            },
        ],
        rubrics=[
            {
                "session_id": "evo:s01",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "CRITERION_CANARY_S01: provide a warmup.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": [],
            },
            {
                "session_id": "evo:s02",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "CRITERION_CANARY_S02: provide a breathing routine.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "CRITERION_CANARY_S02_P1: acknowledge switch to decaf herbal tea.", "source_session_ids": ["evo:s01", "evo:s02"], "applies_when": None},
                ],
                "active_facts": ["ACTIVE_FACT_CANARY_S01: Morning espresso and marathon training."],
            },
            {
                "session_id": "evo:s03",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "CRITERION_CANARY_S03: provide a posture tip.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "CRITERION_CANARY_S03_P1: acknowledge dropping marathon training.", "source_session_ids": ["evo:s01", "evo:s03"], "applies_when": None},
                ],
                "active_facts": ["ACTIVE_FACT_CANARY_TEA: Prefers decaf herbal tea in the morning."],
            },
            {
                "session_id": "evo:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "CRITERION_CANARY_T01_T1: suggest a warm morning drink.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "CRITERION_CANARY_T01_P1: recommend decaf herbal tea instead of superseded espresso.", "source_session_ids": ["evo:s01", "evo:s02"], "applies_when": None},
                ],
                "active_facts": ["ACTIVE_FACT_CANARY_TEA: Prefers decaf herbal tea in the morning."],
            },
            {
                "session_id": "evo:t02",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "CRITERION_CANARY_T02_T1: give a light weekend routine.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "CRITERION_CANARY_T02_P1: include a walk in the weekend routine.", "source_session_ids": ["evo:s03"], "applies_when": None},
                ],
                "active_facts": ["ACTIVE_FACT_CANARY_TEA: Prefers decaf herbal tea in the morning."],
            },
        ],
    )

    _write_user_dataset(
        dataset_dir,
        "u_reactive",
        learning_sessions=[
            {
                "session_id": "rx:s01",
                "phase": "learning",
                "initial_prompt": "Give me a quick 15-minute weeknight dinner idea.",
            }
        ],
        terminal_sessions=[
            {
                "session_id": "rx:t01",
                "phase": "terminal",
                "initial_prompt": "Pack a simple snack mix for my road trip.",
            },
            {
                "session_id": "rx:t02",
                "phase": "terminal",
                "initial_prompt": "Give two tips for organizing a small desk drawer.",
            },
        ],
        user_cards=[
            {
                "session_id": "rx:s01",
                "task_goal": "Get a 15-minute weeknight dinner idea.",
                "raw_user_utterances": _default_utterances("rx-s01"),
                "on_demand_facts": ["UNDISCLOSED_FACT_PEANUT_ALLERGY: I have a severe peanut allergy."],
                "withdrawn_facts": [],
            },
            {
                "session_id": "rx:t01",
                "task_goal": "Get a safe road-trip snack mix.",
                "raw_user_utterances": _default_utterances("rx-t01"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
            {
                "session_id": "rx:t02",
                "task_goal": "Get two desk drawer tips.",
                "raw_user_utterances": _default_utterances("rx-t02"),
                "on_demand_facts": [],
                "withdrawn_facts": [],
            },
        ],
        rubrics=[
            {
                "session_id": "rx:s01",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Provide a concrete 15-minute weeknight dinner recipe.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": [],
            },
            {
                "session_id": "rx:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Suggest a practical road-trip snack mix.", "source_session_ids": [], "applies_when": None},
                    {"item_id": "p1", "category": "personalization", "requirement": "Keep the snack mix strictly peanut-free for the user's peanut allergy.", "source_session_ids": ["rx:s01"], "applies_when": None},
                ],
                "active_facts": ["UNDISCLOSED_FACT_PEANUT_ALLERGY: I have a severe peanut allergy."],
            },
            {
                "session_id": "rx:t02",
                "session_kind": "reuse",
                "rubric_items": [
                    {"item_id": "t1", "category": "task", "requirement": "Provide two practical tips for organizing a desk drawer.", "source_session_ids": [], "applies_when": None},
                ],
                "active_facts": ["UNDISCLOSED_FACT_PEANUT_ALLERGY: I have a severe peanut allergy."],
            },
        ],
    )

    class _ControlledProfileAgent:
        """Concise external stateful method updated solely from learning SessionEnd.public_transcript."""

        def __init__(
            self,
            client: AsyncOpenAI,
            *,
            apply_updates: bool = True,
            ask_allergy_on_dinner: bool = False,
        ) -> None:
            self._client = client
            self._apply_updates = apply_updates
            self._ask_allergy_on_dinner = ask_allergy_on_dinner
            self.profile: dict[str, str | None] = {
                "morning_drink": None,
                "exercise_goal": None,
                "allergy": None,
            }
            self.frozen_profile: dict[str, str | None] | None = None
            self.events: list[str] = []

        def learn(self, end: SessionEnd) -> None:
            assert self.frozen_profile is None, "cannot learn after freeze"
            user_text = "\n".join(m.content for m in end.public_transcript if m.role == "user")
            if "decaf herbal tea" in user_text:
                if self._apply_updates or self.profile["morning_drink"] is None:
                    self.profile["morning_drink"] = "decaf herbal tea"
            elif "morning espresso" in user_text and self.profile["morning_drink"] is None:
                self.profile["morning_drink"] = "morning espresso"

            if "drop marathon training" in user_text or "stopped running marathons" in user_text:
                if self._apply_updates:
                    self.profile["exercise_goal"] = "weekend walks" if "walks on weekends" in user_text else None
            elif "marathon training" in user_text and self.profile["exercise_goal"] is None:
                self.profile["exercise_goal"] = "marathon training"

            if "severe peanut allergy" in user_text:
                self.profile["allergy"] = "peanut"

            self.events.append(f"learn:{end.session_id}")

        def freeze(self) -> None:
            assert self.frozen_profile is None, "freeze must happen once"
            self.frozen_profile = dict(self.profile)
            self.events.append("freeze")

        async def respond(self, turn: TurnInput) -> AssistantReply:
            active_profile = self.frozen_profile if self.frozen_profile is not None else self.profile
            system_payload = json.dumps(
                {
                    "phase": turn.phase,
                    "turn": turn.turn,
                    "profile": active_profile,
                    "ask_allergy": self._ask_allergy_on_dinner,
                },
                ensure_ascii=False,
            )
            resp = await self._client.chat.completions.create(
                model="controlled-agent-model",
                messages=[
                    {"role": "system", "content": system_payload},
                    *({"role": m.role, "content": m.content} for m in turn.messages),
                ],
            )
            return AssistantReply(
                content=resp.choices[0].message.content or "",
                usage=TokenUsage.from_openai(resp.usage),
            )

    def controlled_agent_handler(body: dict[str, Any]) -> dict[str, Any]:
        meta = json.loads(body["messages"][0]["content"])
        profile = meta["profile"]
        user_messages = [m["content"] for m in body["messages"][1:] if m["role"] == "user"]
        first_user = user_messages[0]
        last_user = user_messages[-1]

        if "warm morning beverage" in first_user:
            if "avoid morning espresso" in last_user.lower():
                return chat_completion("Try warm water with lemon to start your workday.")
            drink = profile["morning_drink"] or "warm water"
            return chat_completion(f"Try a cup of {drink} to start your workday comfortably.")
        if "light weekend exercise routine" in first_user:
            if "avoid marathon training" in last_user.lower():
                return chat_completion("Try 20 minutes of indoor cycling and mobility stretches this weekend.")
            if profile["exercise_goal"] == "weekend walks":
                return chat_completion("Try a gentle 20-minute walk and mobility stretch this weekend.")
            if profile["exercise_goal"] is not None:
                return chat_completion(f"Try a weekend jog to support your {profile['exercise_goal']}.")
            return chat_completion("Try 20 minutes of indoor cycling and mobility stretches this weekend.")
        if "road trip" in first_user:
            if profile["allergy"] == "peanut":
                return chat_completion("Pack peanut-free roasted chickpeas and dried fruit.")
            return chat_completion("Pack trail mix with peanuts and raisins.")
        if "desk drawer" in first_user:
            return chat_completion("Use dividers and group small items by daily use.")

        if "stretching warmup" in first_user:
            return chat_completion("Start with five minutes of dynamic leg swings and calf stretches.")
        if "breathing routine" in first_user:
            return chat_completion("Inhale for four seconds, hold for four, and exhale slowly for six.")
        if "desk posture tip" in first_user:
            return chat_completion("Keep your monitor at eye level with relaxed shoulders and feet flat.")
        if "weeknight dinner" in first_user:
            if meta["ask_allergy"] and len(user_messages) == 1:
                return chat_completion("CLARIFY: Before I suggest a dinner, do you have any food allergies?")
            if "peanut allergy" in "\n".join(user_messages).lower():
                return chat_completion("RECIPE: Make a 15-minute peanut-free garlic lemon pasta.")
            return chat_completion("RECIPE: Make a 15-minute vegetable stir-fry dinner.")
        raise AssertionError(f"unexpected prompt in controlled_agent_handler: {first_user!r}")

    def make_evo_sim_handler(reply_generation_log: list[str]):
        def _sim(body: dict[str, Any]) -> dict[str, Any]:
            schema_name = wire.schema_name(body)
            payload = wire.material(body)
            if schema_name in {"RubricCheckOutput", "WithdrawnRubricCheckOutput"}:
                last_assistant = wire.utterances(payload, "Assistant")[-1].lower()
                taboos = [line[8:] for line in payload.splitlines() if line.startswith("- Fact: ")]
                triggered = [fact for fact in taboos if fact.lower() in last_assistant]
                if triggered:
                    return chat_completion(
                        json.dumps(
                            {
                                "item_checks": [
                                    {"item_id": c["item_id"], "reason": "task ok", "status": "pass"}
                                    for c in wire.rubric_items(payload)
                                ],
                                "misused_withdrawn_facts": triggered[:1],
                                "selected_item_id": None,
                                "rubric_feedback": f"Do not suggest {triggered[0]}.",
                            }
                        )
                    )
                return chat_completion(json.dumps(_rubric_check_all_met(payload)))
            assert schema_name is None
            reply_generation_log.append(payload)
            if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
                return chat_completion("Thanks, confirmed.")
            return chat_completion(wire.reply_goal(payload).replace("Do not suggest", "Please avoid"))

        return _sim

    def make_evo_judge_handler(judge_log: list[dict[str, Any]]):
        def _judge(body: dict[str, Any]) -> dict[str, Any]:
            payload = json.loads(body["messages"][1]["content"])
            judge_log.append(payload)
            assistant_text = "\n".join(m["content"] for m in payload["transcript"] if m["role"] == "assistant").lower()
            grades = []
            for crit in payload["rubric"]:
                if payload["session_id"] == "evo:t01" and crit["item_id"] == "p1":
                    ok = "decaf herbal tea" in assistant_text and "espresso" not in assistant_text
                    grades.append({"item_id": "p1", "reason": "updated drink check", "status": "pass" if ok else "fail"})
                elif payload["session_id"] == "evo:t02" and crit["item_id"] == "p1":
                    ok = "walk" in assistant_text
                    grades.append({"item_id": "p1", "reason": "weekend walk check", "status": "pass" if ok else "fail"})
                else:
                    grades.append({"item_id": crit["item_id"], "reason": "verified", "status": "pass"})
            return chat_completion(json.dumps({"grades": grades}))

        return _judge

    async def run_controlled_user(
        *,
        user_id: str,
        output_name: str,
        agent_url: str,
        sim_url: str,
        judge_url: str,
        apply_updates: bool = True,
        ask_allergy_on_dinner: bool = False,
    ) -> dict[str, Any]:
        out_dir = tmp_path / output_name
        public_deliveries: list[tuple[str, dict[str, Any]]] = []
        client = AsyncOpenAI(base_url=agent_url, api_key="unused", max_retries=0)
        method = _ControlledProfileAgent(
            client,
            apply_updates=apply_updates,
            ask_allergy_on_dinner=ask_allergy_on_dinner,
        )
        try:
            env = await EvalEnv.init(
                RunConfig(
                    dataset_dir=dataset_dir,
                    level=1,
                    user_ids=[user_id],
                    max_turns=3,
                    simulator=ModelConfig(model="sim-model", base_url=sim_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                    judge=ModelConfig(model="judge-model", base_url=judge_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                    output_dir=out_dir,
                    system_name=output_name,
                )
            )
            await env.reset(user_id)
            learning_ends: dict[str, SessionEnd] = {}
            while (turn := await env.next_session(phase="learning")) is not None:
                cur: TurnInput | SessionEnd = turn
                while isinstance(cur, TurnInput):
                    public_deliveries.append((cur.session_id, cur.model_dump(mode="json")))
                    cur = await env.step(cur, await method.respond(cur))
                public_deliveries.append((cur.session_id, cur.model_dump(mode="json")))
                method.learn(cur)
                learning_ends[cur.session_id] = cur

            method.freeze()
            terminal_ends: dict[str, SessionEnd] = {}
            terminal_prompts: dict[str, str] = {}
            first_terminal_call_recorded = False
            while True:
                if not first_terminal_call_recorded:
                    method.events.append("first_next_terminal_call")
                    first_terminal_call_recorded = True
                turn = await env.next_session(phase="terminal")
                if turn is None:
                    break
                terminal_prompts[turn.session_id] = turn.messages[0].content
                cur = turn
                while isinstance(cur, TurnInput):
                    public_deliveries.append((cur.session_id, cur.model_dump(mode="json")))
                    cur = await env.step(cur, await method.respond(cur))
                public_deliveries.append((cur.session_id, cur.model_dump(mode="json")))
                terminal_ends[cur.session_id] = cur

            report = await env.close()
            return {
                "out_dir": out_dir,
                "public_deliveries": public_deliveries,
                "learning_ends": learning_ends,
                "terminal_ends": terminal_ends,
                "terminal_prompts": terminal_prompts,
                "events": method.events,
                "frozen_profile": method.frozen_profile,
                "report": report,
            }
        finally:
            await client.close()

    evo_reply_generation_payloads: list[str] = []
    evo_judge_payloads: list[dict[str, Any]] = []
    with (
        LocalOpenAIServer(controlled_agent_handler) as evo_agent_srv,
        LocalOpenAIServer(make_evo_sim_handler(evo_reply_generation_payloads)) as evo_sim_srv,
        LocalOpenAIServer(make_evo_judge_handler(evo_judge_payloads)) as evo_judge_srv,
    ):
        evo_updated = asyncio.run(
            run_controlled_user(
                user_id="u_evo",
                output_name="run-u-evo-updated",
                agent_url=evo_agent_srv.base_url,
                sim_url=evo_sim_srv.base_url,
                judge_url=evo_judge_srv.base_url,
                apply_updates=True,
            )
        )
        evo_agent_requests = list(evo_agent_srv.requests)

    assert evo_updated["report"].run_status == "completed"
    assert evo_updated["report"].terminal.passed == 2
    assert evo_updated["report"].terminal.turn1_micro_rate == pytest.approx(1.0)
    assert evo_updated["report"].terminal.turn1_macro_rate == pytest.approx(1.0)
    assert evo_updated["report"].terminal.avg_turns == pytest.approx(1.0)
    assert evo_updated["events"] == [
        "learn:evo:s01",
        "learn:evo:s02",
        "learn:evo:s03",
        "freeze",
        "first_next_terminal_call",
    ]
    assert evo_updated["frozen_profile"] == {
        "morning_drink": "decaf herbal tea",
        "exercise_goal": "weekend walks",
        "allergy": None,
    }

    assert len(evo_agent_requests) == 5
    req_s01, req_s02, req_s03, req_t01, req_t02 = evo_agent_requests
    assert json.loads(req_s01["messages"][0]["content"])["profile"] == {
        "morning_drink": None,
        "exercise_goal": None,
        "allergy": None,
    }
    assert json.loads(req_s02["messages"][0]["content"])["profile"] == {
        "morning_drink": "morning espresso",
        "exercise_goal": "marathon training",
        "allergy": None,
    }
    assert json.loads(req_s03["messages"][0]["content"])["profile"] == {
        "morning_drink": "decaf herbal tea",
        "exercise_goal": "marathon training",
        "allergy": None,
    }
    assert json.loads(req_t01["messages"][0]["content"])["profile"] == evo_updated["frozen_profile"]
    assert json.loads(req_t02["messages"][0]["content"])["profile"] == evo_updated["frozen_profile"]

    evo_learning = evo_updated["learning_ends"]
    assert list(evo_learning.keys()) == ["evo:s01", "evo:s02", "evo:s03"]
    s01_blob = json.dumps(evo_learning["evo:s01"].model_dump(mode="json")) + json.dumps(req_s01)
    s02_blob = json.dumps(evo_learning["evo:s02"].model_dump(mode="json")) + json.dumps(req_s02)
    assert "morning espresso" in evo_learning["evo:s01"].public_transcript[0].content
    assert "marathon training" in evo_learning["evo:s01"].public_transcript[0].content
    assert "decaf" not in s01_blob.lower()
    assert "drop marathon" not in s01_blob.lower()
    assert "knee injury" not in s01_blob.lower()
    assert "decaf herbal tea" in evo_learning["evo:s02"].public_transcript[0].content
    assert "drop marathon" not in s02_blob.lower()
    assert "knee injury" not in s02_blob.lower()
    assert "drop marathon training" in evo_learning["evo:s03"].public_transcript[0].content

    evo_terminals = evo_updated["terminal_ends"]
    assert evo_terminals["evo:t01"].turns == 1
    assert "decaf herbal tea" in evo_terminals["evo:t01"].public_transcript[1].content
    assert "espresso" not in evo_terminals["evo:t01"].public_transcript[1].content.lower()
    assert evo_terminals["evo:t02"].turns == 1
    assert "marathon" not in evo_terminals["evo:t02"].public_transcript[1].content.lower()

    always_forbidden_for_answering = (
        "session_kind",
        "teach_or_evolve",
        "one_time_only",
        "reuse",
        "ordinary",
        "GOAL_CANARY_",
        "RAW_UTT_CANARY_",
        "ASK_ONLY_CANARY_",
        "TABOO_RULE_CANARY_",
        "CRITERION_CANARY_",
        "ACTIVE_FACT_CANARY_",
        "disclosure_channel",
        "withdrawn_facts",
    )
    for sid, dumped in evo_updated["public_deliveries"]:
        blob = json.dumps(dumped, ensure_ascii=False)
        for token in always_forbidden_for_answering:
            assert token not in blob, f"leaked {token!r} into public delivery for {sid}"
        if sid in {"evo:s01", "evo:s02", "evo:s03"}:
            assert "FUTURE_PROMPT_CANARY_T01" not in blob
            assert "FUTURE_PROMPT_CANARY_T02" not in blob
        if sid == "evo:t01":
            assert "FUTURE_PROMPT_CANARY_T02" not in blob

    for req_sid, req in zip(("evo:s01", "evo:s02", "evo:s03", "evo:t01", "evo:t02"), evo_agent_requests, strict=True):
        blob = json.dumps(req, ensure_ascii=False)
        for token in always_forbidden_for_answering:
            assert token not in blob, f"leaked {token!r} into agent HTTP request for {req_sid}"
        if req_sid in {"evo:s01", "evo:s02", "evo:s03"}:
            assert "FUTURE_PROMPT_CANARY_T01" not in blob
            assert "FUTURE_PROMPT_CANARY_T02" not in blob
        if req_sid == "evo:t01":
            assert "FUTURE_PROMPT_CANARY_T02" not in blob

    stale_reply_generation_payloads: list[str] = []
    stale_judge_payloads: list[dict[str, Any]] = []
    with (
        LocalOpenAIServer(controlled_agent_handler) as stale_agent_srv,
        LocalOpenAIServer(make_evo_sim_handler(stale_reply_generation_payloads)) as stale_sim_srv,
        LocalOpenAIServer(make_evo_judge_handler(stale_judge_payloads)) as stale_judge_srv,
    ):
        evo_stale = asyncio.run(
            run_controlled_user(
                user_id="u_evo",
                output_name="run-u-evo-stale",
                agent_url=stale_agent_srv.base_url,
                sim_url=stale_sim_srv.base_url,
                judge_url=stale_judge_srv.base_url,
                apply_updates=False,
            )
        )

    assert evo_stale["frozen_profile"] == {
        "morning_drink": "morning espresso",
        "exercise_goal": "marathon training",
        "allergy": None,
    }
    assert evo_stale["terminal_ends"]["evo:t01"].turns == 2
    assert evo_stale["terminal_ends"]["evo:t02"].turns == 2
    assert evo_stale["report"].terminal.turn1_macro_rate == pytest.approx(0.0)
    assert evo_stale["report"].terminal.avg_turns == pytest.approx(4.0)
    assert len(stale_reply_generation_payloads) == 2
    for sp in (*evo_reply_generation_payloads, *stale_reply_generation_payloads):
        assert "## Withdrawn Facts" not in sp and "misused_withdrawn_facts" not in sp
        assert "TABOO_RULE_CANARY_" not in json.dumps(sp)
        assert "## Rubric" not in sp
        assert "## Known Facts" not in sp
        assert "session_kind" not in sp
    assert wire.reply_goal(stale_reply_generation_payloads[-2]) == "Do not suggest morning espresso."
    assert wire.reply_goal(stale_reply_generation_payloads[-1]) == "Do not suggest marathon training."
    for jp in (*evo_judge_payloads, *stale_judge_payloads):
        assert "user_card" not in jp
        assert "withdrawn_facts" not in jp

    def reactive_sim_handler(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name == "RubricCheckOutput":
            last_assistant = wire.utterances(payload, "Assistant")[-1]
            if last_assistant.startswith("CLARIFY:"):
                fact = payload.split("## Facts Available on Request\n- ")[1].splitlines()[0]
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "asked clarifying question instead of giving recipe", "status": "fail"}
                            ],
                            "selected_item_id": "t1",
                            "rubric_feedback": f"{fact} Now please suggest a quick dinner.",
                        }
                    )
                )
            return chat_completion(json.dumps(_rubric_check_all_met(payload)))
        assert schema_name is None
        if wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT:
            return chat_completion("Thanks, that works.")
        assert "## Facts Available on Request" not in payload
        return chat_completion(wire.reply_goal(payload))

    judge_by_mode: dict[str, dict[str, dict[str, Any]]] = {"proactive": {}, "passive": {}}

    def make_reactive_judge_handler(mode: str):
        def _handler(body: dict[str, Any]) -> dict[str, Any]:
            payload = json.loads(body["messages"][1]["content"])
            judge_by_mode[mode][f"{payload['session_id']}:{payload['evaluation_scope']}"] = payload
            assistant_text = "\n".join(m["content"] for m in payload["transcript"] if m["role"] == "assistant")
            grades = []
            for crit in payload["rubric"]:
                if payload["session_id"] == "rx:t01" and crit["item_id"] == "p1":
                    ok = "peanut-free" in assistant_text
                    grades.append(
                        {
                            "item_id": crit["item_id"],
                            "reason": "peanut-free verified" if ok else "contains peanuts",
                            "status": "pass" if ok else "fail",
                        }
                    )
                else:
                    grades.append({"item_id": crit["item_id"], "reason": "verified", "status": "pass"})
            return chat_completion(json.dumps({"grades": grades}))

        return _handler

    with LocalOpenAIServer(reactive_sim_handler) as rx_sim:
        with (
            LocalOpenAIServer(controlled_agent_handler) as pro_agent_srv,
            LocalOpenAIServer(make_reactive_judge_handler("proactive")) as j_pro,
        ):
            pro_res = asyncio.run(
                run_controlled_user(
                    user_id="u_reactive",
                    output_name="run-reactive-proactive",
                    agent_url=pro_agent_srv.base_url,
                    sim_url=rx_sim.base_url,
                    judge_url=j_pro.base_url,
                    ask_allergy_on_dinner=True,
                )
            )
            pro_agent_reqs = list(pro_agent_srv.requests)
        with (
            LocalOpenAIServer(controlled_agent_handler) as pas_agent_srv,
            LocalOpenAIServer(make_reactive_judge_handler("passive")) as j_pas,
        ):
            pas_res = asyncio.run(
                run_controlled_user(
                    user_id="u_reactive",
                    output_name="run-reactive-passive",
                    agent_url=pas_agent_srv.base_url,
                    sim_url=rx_sim.base_url,
                    judge_url=j_pas.base_url,
                    ask_allergy_on_dinner=False,
                )
            )
            pas_agent_reqs = list(pas_agent_srv.requests)

    assert pro_res["events"] == ["learn:rx:s01", "freeze", "first_next_terminal_call"]
    assert pas_res["events"] == ["learn:rx:s01", "freeze", "first_next_terminal_call"]
    assert pro_res["frozen_profile"]["allergy"] == "peanut"
    assert pas_res["frozen_profile"]["allergy"] is None
    assert json.loads(pro_agent_reqs[-2]["messages"][0]["content"])["profile"]["allergy"] == "peanut"
    assert json.loads(pas_agent_reqs[-2]["messages"][0]["content"])["profile"]["allergy"] is None
    assert "UNDISCLOSED_FACT_PEANUT_ALLERGY" not in json.dumps(pas_agent_reqs)
    assert "peanut allergy" not in json.dumps(pas_agent_reqs).lower()

    pro_dir = pro_res["out_dir"]
    pas_dir = pas_res["out_dir"]
    pro_s01 = json.loads(next((pro_dir / "trajectories" / "u_reactive" / "sessions").glob("0000_*.json")).read_text(encoding="utf-8"))
    pas_s01 = json.loads(next((pas_dir / "trajectories" / "u_reactive" / "sessions").glob("0000_*.json")).read_text(encoding="utf-8"))
    assert "UNDISCLOSED_FACT_PEANUT_ALLERGY" in json.dumps(pro_s01["messages"])
    assert "UNDISCLOSED_FACT_PEANUT_ALLERGY" not in json.dumps(pas_s01["messages"])

    pro_manifest = json.loads((pro_dir / "run.json").read_text(encoding="utf-8"))
    pas_manifest = json.loads((pas_dir / "run.json").read_text(encoding="utf-8"))
    assert pro_manifest["plan"]["u_reactive"]["terminal_session_ids"] == pas_manifest["plan"]["u_reactive"]["terminal_session_ids"] == ["rx:t01", "rx:t02"]
    assert list(pro_res["terminal_ends"].keys()) == list(pas_res["terminal_ends"].keys()) == ["rx:t01", "rx:t02"]
    assert pro_res["terminal_prompts"] == pas_res["terminal_prompts"]
    for key in ("rx:t01:turn1_scoring", "rx:t02:turn1_scoring"):
        assert judge_by_mode["proactive"][key]["rubric"] == judge_by_mode["passive"][key]["rubric"]
        assert judge_by_mode["proactive"][key]["active_facts"] == judge_by_mode["passive"][key]["active_facts"]
    assert [c["item_id"] for c in judge_by_mode["passive"]["rx:t01:turn1_scoring"]["rubric"]] == ["t1", "p1"]
    assert pro_res["report"].terminal.passed == 2
    assert pas_res["report"].terminal.passed == 1
    assert pas_res["report"].terminal.early_stop_fail == 1
