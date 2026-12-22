"""Task and personalization rates across online evaluation and offline rescoring."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tests.eval import helpers as wire
from eval import (
    AssistantReply,
    EvalEnv,
    ModelConfig,
    PhaseMetrics,
    RunConfig,
    SessionEnd,
    TokenUsage,
    TurnInput,
    score_run,
)
from tests.eval.helpers import LocalOpenAIServer, chat_completion, l1_user_card, write_l1_dataset


def test_separated_task_and_personalization_metrics_in_close_and_score_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify separated task/personalization counts and rates across turn1, final, not_applicable, control-only, and system_error sessions."""
    monkeypatch.setenv("EVAL_TEST_KEY", "slice1-metrics-key")

    manual_defaults = PhaseMetrics(
        planned=1,
        completed=1,
        unexecuted=0,
        scored=1,
        turn1_scored=1,
        turn1_passed_items=1,
        turn1_applicable_items=1,
        turn1_all_passed=1,
        passed=1,
        early_stop_fail=0,
        max_turns_fail=0,
        system_error=0,
        unscorable=0,
        turn1_micro_rate=1.0,
        turn1_macro_rate=1.0,
        avg_turns=1.0,
    )
    assert manual_defaults.turn1_task_passed_items == 0
    assert manual_defaults.turn1_task_micro_rate is None
    assert manual_defaults.turn1_personalization_scored == 0
    assert manual_defaults.final_personalization_micro_rate is None

    ds_dir = write_l1_dataset(
        tmp_path / "metrics-ds",
        user_id="u1",
        learning_sessions=[
            {
                "session_id": "u1:s01",
                "phase": "learning",
                "initial_prompt": "Draft a launch note.",
            },
        ],
        terminal_sessions=[
            {
                "session_id": "u1:t01",
                "phase": "terminal",
                "initial_prompt": "Write the Q1 brief.",
            },
            {
                "session_id": "u1:t02",
                "phase": "terminal",
                "initial_prompt": "Write the Q2 brief.",
            },
            {
                "session_id": "u1:t03",
                "phase": "terminal",
                "initial_prompt": "Convert this CSV to JSON.",
            },
            {
                "session_id": "u1:t04",
                "phase": "terminal",
                "initial_prompt": "Write the Q3 brief.",
            },
            {
                "session_id": "u1:t05",
                "phase": "terminal",
                "initial_prompt": "Write the Q4 brief.",
            },
        ],
        user_cards=[
            l1_user_card("u1:s01"),
            l1_user_card("u1:t01"),
            l1_user_card("u1:t02"),
            l1_user_card("u1:t03"),
            l1_user_card("u1:t04"),
            l1_user_card("u1:t05"),
        ],
        rubrics=[
            {
                "session_id": "u1:s01",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Include launch milestones.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Use a top summary line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                        "teaching_note": "Standing preference going forward for briefs.",
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:t01",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Cover Q1 goals.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Use a top summary line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p2",
                        "category": "personalization",
                        "requirement": "Use first-person wording in the summary.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:t02",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Cover Q2 goals.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Use a top summary line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p2",
                        "category": "personalization",
                        "requirement": "List budget owners when budget is discussed.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": "Only when budget figures appear.",
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:t03",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Emit valid JSON.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "t2",
                        "category": "task",
                        "requirement": "Preserve all rows.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:t04",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Cover Q3 goals.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Use a top summary line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:t05",
                "session_kind": "reuse",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Cover Q4 goals.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Use a top summary line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p2",
                        "category": "personalization",
                        "requirement": "Optional appendix rule.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": "Only when an appendix is included.",
                    },
                ],
                "active_facts": [],
            },
        ],
    )

    judge_matrix: dict[tuple[str, str], dict[str, str]] = {
        ("u1:s01", "turn1_scoring"): {"t1": "pass", "p1": "fail"},
        ("u1:s01", "full_session_scoring"): {"t1": "pass", "p1": "pass"},
        ("u1:t01", "turn1_scoring"): {"t1": "pass", "p1": "fail", "p2": "pass"},
        ("u1:t01", "full_session_scoring"): {"t1": "pass", "p1": "pass", "p2": "pass"},
        ("u1:t02", "turn1_scoring"): {"t1": "pass", "p1": "pass", "p2": "not_applicable"},
        ("u1:t03", "turn1_scoring"): {"t1": "pass", "t2": "fail"},
        ("u1:t04", "turn1_scoring"): {"t1": "fail", "p1": "pass"},
    }

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema == "RubricCheckOutput":
            sid = wire.utterances(payload, "Assistant")[0].split()[0]
            turn = wire.turn_number(payload)
            if sid in {"u1:s01", "u1:t01", "u1:t04"} and turn == 1:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {
                                    "item_id": item["item_id"],
                                    "reason": "check",
                                    "status": "fail" if item["item_id"] == "p1" else "pass",
                                }
                                for item in wire.rubric_items(payload)
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Add a top summary line.",
                        }
                    )
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": item["item_id"], "reason": "ok", "status": "pass"}
                            for item in wire.rubric_items(payload)
                        ],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                )
            )
        if schema is None:
            return chat_completion("Please update.")
        assert schema == "SessionJudgeOutput"
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        statuses = judge_matrix[(sid, scope)]
        return chat_completion(
            json.dumps(
                {
                    "grades": [
                        {"item_id": item["item_id"], "reason": "graded", "status": statuses[item["item_id"]]}
                        for item in payload["rubric"]
                    ]
                }
            )
        )

    run_dir = tmp_path / "metrics-run"

    async def execute(base_url: str):
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_dir,
                output_dir=run_dir,
                max_turns=3,
                simulator=ModelConfig(model="sim", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            )
        )
        await env.reset("u1")
        for phase in ("learning", "terminal"):
            while (turn := await env.next_session(phase=phase)) is not None:
                cur: TurnInput | SessionEnd = turn
                while isinstance(cur, TurnInput):
                    if cur.session_id == "u1:t04" and cur.turn == 2:
                        reply = AssistantReply.failed("turn2 boom")
                    elif cur.session_id == "u1:t05" and cur.turn == 1:
                        reply = AssistantReply.failed("turn1 boom")
                    else:
                        reply = AssistantReply(
                            content=f"{cur.session_id} turn {cur.turn}",
                            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
                        )
                    cur = await env.step(cur, reply)
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(execute(server.base_url))

    ld = report.learning
    assert ld.turn1_task_passed_items == 1
    assert ld.turn1_task_applicable_items == 1
    assert ld.turn1_task_micro_rate == pytest.approx(1.0)
    assert ld.turn1_personalization_scored == 1
    assert ld.turn1_personalization_passed_items == 0
    assert ld.turn1_personalization_applicable_items == 1
    assert ld.turn1_personalization_all_passed == 0
    assert ld.turn1_personalization_micro_rate == pytest.approx(0.0)
    assert ld.turn1_personalization_macro_rate == pytest.approx(0.0)
    assert ld.final_task_passed_items == 1
    assert ld.final_task_applicable_items == 1
    assert ld.final_task_micro_rate == pytest.approx(1.0)
    assert ld.final_personalization_passed_items == 1
    assert ld.final_personalization_applicable_items == 1
    assert ld.final_personalization_micro_rate == pytest.approx(1.0)

    tm = report.terminal
    assert tm.turn1_task_passed_items == 3
    assert tm.turn1_task_applicable_items == 6
    assert tm.turn1_task_micro_rate == pytest.approx(3 / 6)
    assert tm.turn1_personalization_scored == 4
    assert tm.turn1_personalization_passed_items == 3
    assert tm.turn1_personalization_applicable_items == 5
    assert tm.turn1_personalization_all_passed == 2
    assert tm.turn1_personalization_micro_rate == pytest.approx(3 / 5)
    assert tm.turn1_personalization_macro_rate == pytest.approx(2 / 4)
    assert tm.turn1_micro_rate == pytest.approx(6 / 11)
    assert tm.turn1_macro_rate == pytest.approx(1 / 5)
    assert tm.final_task_passed_items == 3
    assert tm.final_task_applicable_items == 5
    assert tm.final_task_micro_rate == pytest.approx(3 / 5)
    assert tm.final_personalization_passed_items == 3
    assert tm.final_personalization_applicable_items == 4
    assert tm.final_personalization_micro_rate == pytest.approx(3 / 4)
    assert report.users["u1"].terminal == tm
    assert report.users["u1"].learning == ld

    with LocalOpenAIServer(handler) as judge_only:
        rescored = asyncio.run(
            score_run(
                run_dir,
                tmp_path / "metrics-rescore",
                ModelConfig(model="re-judge", base_url=judge_only.base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            )
        )
    assert rescored.terminal == report.terminal
    assert rescored.learning == report.learning
