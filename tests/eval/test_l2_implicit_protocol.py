"""Seam tests for level=2 dataset contracts, implicit simulator protocol, and judge isolation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tests.eval import helpers as wire
from benchmark.data import write_json
from pydantic import ValidationError

from benchmark.interactive_data import load_interactive_trajectories, write_interactive_dataset
from eval import (
    SUPPORTED_LEVELS, AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, SessionEnd, TurnInput,
    score_run, validate_level,
)
from eval.dataset import load_rubrics_for_users, load_selected_dataset
from eval.prompts import LOCAL_ACCEPTANCE, TEXT_USER_REPLY_PROMPT, rubric_check_prompt
from tests.eval.helpers import LocalOpenAIServer, chat_completion


def _write_l2_dataset(
    root: Path,
    *,
    user_id: str = "u_sched",
    labeled: bool = True,
    card_rule_changes: list[dict[str, Any]] | None = None,
    terminal_source_ids: list[str] | None = None,
    utterances: list[str] | None = None,
) -> Path:
    learning_sessions = [
        {
            "session_id": f"{user_id}:L01",
            "phase": "learning",
            "initial_prompt": (
                "Lin and He want Prof. Chen to join a 30-minute thesis kickoff. "
                "The room is free Wed 10:00 and Thu 15:00; confirm by Tue 18:00. Draft a coordination plan."
            ),
        },
        {
            "session_id": f"{user_id}:L02",
            "phase": "learning",
            "initial_prompt": (
                "Rescheduling the reading group with Prof. Li and two speakers. "
                "Room slots are Wed 14:00 and Fri 10:00. Draft a coordination plan."
            ),
        },
    ]
    terminal_sessions = [
        {
            "session_id": f"{user_id}:T01",
            "phase": "terminal",
            "initial_prompt": (
                "Next week we have a 30-minute project review with Prof. Zhao, Lin, and He. "
                "The room is free Tue 14:00 and Thu 15:00. Draft a coordination plan."
            ),
        },
    ]
    raw_utts = ["Keep it brief."] if utterances is None else utterances
    cards = [
        {
            "session_id": f"{user_id}:L01",
            "task_goal": "Draft a coordination plan for the thesis kickoff.",
            "raw_user_utterances": raw_utts,
            "on_demand_facts": ["The room fits eight."],
            "withdrawn_facts": [],
            **({"rule_changes": card_rule_changes} if card_rule_changes is not None else {}),
        },
        {
            "session_id": f"{user_id}:L02",
            "task_goal": "Draft a coordination plan for the reading group.",
            "raw_user_utterances": raw_utts,
            "on_demand_facts": ["The room fits eight."],
            "withdrawn_facts": [],
        },
        {
            "session_id": f"{user_id}:T01",
            "task_goal": "Draft a coordination plan for the project review.",
            "raw_user_utterances": raw_utts,
            "on_demand_facts": ["The room fits eight."],
            "withdrawn_facts": [],
        },
    ]
    t_sources = [f"{user_id}:L01", f"{user_id}:L02"] if terminal_source_ids is None else terminal_source_ids
    l01_task: dict[str, Any] = {
        "item_id": "t1",
        "category": "task",
        "source_session_ids": [],
        "requirement": "Cover Prof. Chen, Lin, He, both room slots, and the Tue 18:00 deadline.",
        "applies_when": None,
    }
    t01_pers: dict[str, Any] = {
        "item_id": "p1",
        "category": "personalization",
        "mode": "apply",
        "requirement": "Check Prof. Zhao's availability first before polling Lin and He.",
        "source_session_ids": t_sources,
        "applies_when": None,
    }

    rubrics = [
        {
            "session_id": f"{user_id}:L01",
            "session_kind": "teach_or_evolve",
            "rubric_items": [
                l01_task,
                {
                    "item_id": "p1",
                    "category": "personalization",
                    "requirement": "Confirm Prof. Chen's open slot first before asking Lin and He.",
                    "source_session_ids": [f"{user_id}:L01"],
                    "applies_when": None,
                    "teaching_note": "Hold off on a group poll for now—I don't know which slot works for Prof. Chen yet.",
                },
            ],
            "active_facts": [],
        },
        {
            "session_id": f"{user_id}:L02",
            "session_kind": "reuse",
            "rubric_items": [
                {
                    "item_id": "t1",
                    "category": "task",
                    "source_session_ids": [],
                    "requirement": "Cover Prof. Li, both speakers, and both candidate slots.",
                    "applies_when": None,
                },
                {
                    "item_id": "p1",
                    "category": "personalization",
                    "requirement": "Confirm Prof. Li's slot before sending options to the speakers.",
                    "source_session_ids": [f"{user_id}:L01"],
                    "applies_when": None,
                    "teaching_note": "Wait, has Prof. Li actually confirmed Wednesday yet?",
                },
            ],
            "active_facts": [],
        },
        {
            "session_id": f"{user_id}:T01",
            "session_kind": "reuse",
            "rubric_items": [
                {
                    "item_id": "t1",
                    "category": "task",
                    "source_session_ids": [],
                    "requirement": "Cover Prof. Zhao, Lin, He, and both room slots.",
                    "applies_when": None,
                },
                t01_pers,
                {
                    "item_id": "p2",
                    "category": "personalization",
                    "mode": "apply",
                    "requirement": "Include the 30-minute duration on each proposed slot.",
                    "source_session_ids": [f"{user_id}:L01", f"{user_id}:L02"],
                    "applies_when": None,
                },
            ],
            "active_facts": [],
        },
    ]
    label = {"level": 2} if labeled else {}
    write_json(
        root / f"public/{user_id}.json",
        {**label, "user_id": user_id, "learning_sessions": learning_sessions, "terminal_sessions": terminal_sessions},
    )
    write_json(root / f"private/user_cards/{user_id}.json", {**label, "user_id": user_id, "user_cards": cards})
    write_json(root / f"private/rubrics/{user_id}.json", {**label, "user_id": user_id, "rubrics": rubrics})
    return root


def test_default_report_uses_the_first_and_last_online_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMULATOR_KEY", "local-simulator-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dataset = _write_l2_dataset(tmp_path / "dataset")
    output = tmp_path / "run"

    def handler(body):
        name = wire.schema_name(body)
        if name is None:
            return chat_completion("Please fix the ordering.")
        assert name == "RubricCheckOutput"
        payload = wire.material(body)
        failed_item = "p1" if wire.turn_number(payload) == 1 else "t1"
        return chat_completion(json.dumps({
            "item_checks": [
                {"item_id": item["item_id"], "reason": f"Check from turn {wire.turn_number(payload)}.",
                 "status": "fail" if item["item_id"] == failed_item else "pass"}
                for item in wire.rubric_items(payload)
            ],
            "selected_item_id": failed_item, "rubric_feedback": "Please revise the plan.",
        }))

    async def play(base_url):
        simulator = ModelConfig(model="simulator", base_url=base_url, api_key_env="SIMULATOR_KEY", max_retries=0)
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=output, level=2,
                                           max_turns=2, simulator=simulator))
        await env.reset("u_sched")
        first = await env.next_session(phase="learning")
        second = await env.step(first, AssistantReply(content="Initial plan."))
        assert isinstance(second, TurnInput)
        end = await env.step(second, AssistantReply(content="Revised plan."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "max_turns_reached"
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(play(server.base_url))
        assert len(server.requests) == 3
    assert report.judge_config is None and report.judge_calls == 0
    assert report.learning.turn1_micro_rate == 0.5
    assert report.learning.final_task_micro_rate == 0 and report.learning.final_personalization_micro_rate == 1
    assert report.learning.max_turns_fail == 1 and report.learning.avg_turns == 3
    row = json.loads(next((output / "report/scores").glob("*.json")).read_text())
    assert [g["status"] for g in row["turn1_grades"]] == ["pass", "fail"]
    assert [g["status"] for g in row["grades"]] == ["fail", "pass"]
    assert row["grades"][0]["reason"] == "Check from turn 2."
    rescored = asyncio.run(score_run(output, tmp_path / "rebuilt-report"))
    assert rescored.learning == report.learning and rescored.judge_calls == 0
    rubric_path = dataset / "private/rubrics/u_sched.json"
    rubrics = json.loads(rubric_path.read_text())
    rubrics["rubrics"][0]["rubric_items"][0]["item_id"] = "revised_item"
    write_json(rubric_path, rubrics)
    rejected = tmp_path / "mismatched-report"
    with pytest.raises(EvalConfigError, match="invalid rubric check"):
        asyncio.run(score_run(output, rejected))
    assert not rejected.exists()


@pytest.mark.parametrize("value", [True, False, "2", 2.0, 0, 4])
def test_invalid_levels(value, tmp_path):
    assert SUPPORTED_LEVELS == {1, 2, 3}
    with pytest.raises(EvalConfigError, match="level"):
        validate_level(value)
    with pytest.raises((ValidationError, EvalConfigError), match="level"):
        RunConfig(dataset_dir=tmp_path, output_dir=tmp_path, simulator=ModelConfig(model="m"),
                  judge=ModelConfig(model="m"), level=value)


@pytest.mark.parametrize("part", ["public", "private/user_cards", "private/rubrics"])
@pytest.mark.parametrize("disk_level", [None, 1, 4, True, "2"])
def test_disk_level_must_match_request(tmp_path, part, disk_level):
    root = _write_l2_dataset(tmp_path)
    path = root / part / "u_sched.json"
    data = json.loads(path.read_text())
    data["level"] = disk_level
    write_json(path, data)
    for loader in (load_selected_dataset, load_interactive_trajectories):
        with pytest.raises((EvalConfigError, ValidationError), match="level"):
            loader(root, level=2)
    if part == "private/rubrics":
        with pytest.raises(EvalConfigError, match="level"):
            load_rubrics_for_users(root, level=2, user_ids=["u_sched"])


@pytest.mark.parametrize("sources", [None, ["u_sched:L01"], ["u_sched:L01", "missing"], ["u_sched:L01"] * 2])
def test_reuse_requires_personalization_with_distinct_learning_sources(tmp_path, sources):
    root = _write_l2_dataset(tmp_path)
    path = root / "private/rubrics/u_sched.json"
    data = json.loads(path.read_text())
    criteria = data["rubrics"][-1]["rubric_items"]
    if sources is None:
        criteria[:] = criteria[:1]
    else:
        criteria.append(dict(criteria[-1], item_id="second", source_session_ids=sources))
    write_json(path, data)
    for loader in (load_selected_dataset, load_interactive_trajectories):
        with pytest.raises(ValueError, match="personalization|source_session_ids"):
            loader(root, level=2)


@pytest.mark.parametrize("phase,index,fields,error", [
    ("learning", 0, {"mode": "apply"}, "task item cannot carry mode"),
    ("terminal", 1, {"mode": "avoid"}, "mode"),
    ("terminal", 1, {"source_session_ids": []}, "requires source_session_ids"),
])
def test_rubric_mode_constraints(tmp_path, phase, index, fields, error):
    root = _write_l2_dataset(tmp_path)
    path = root / "private/rubrics/u_sched.json"
    data = json.loads(path.read_text())
    session = data["rubrics"][0 if phase == "learning" else -1]
    session["rubric_items"][index].update(fields)
    write_json(path, data)
    for loader in (load_selected_dataset, load_interactive_trajectories):
        with pytest.raises(ValueError, match=error):
            loader(root, level=2)


def test_unlabeled_l2_round_trip_and_explicit_level_mismatch(tmp_path):
    dataset = _write_l2_dataset(tmp_path / "unlabeled", labeled=False)
    trajectory, = load_interactive_trajectories(dataset, level=2)
    assert trajectory.public.level is trajectory.level is None
    assert load_selected_dataset(dataset, level=2)[0].public.level is None
    output = tmp_path / "copy"
    write_interactive_dataset(output, [trajectory])
    for part in ("public", "private/user_cards", "private/rubrics"):
        assert "level" not in json.loads((output / part / "u_sched.json").read_text())
    labeled = _write_l2_dataset(tmp_path / "labeled")
    with pytest.raises(EvalConfigError, match="declares level=2, requested level=1"):
        load_selected_dataset(labeled)
    with pytest.raises(EvalConfigError, match="declares level=2, requested level=1"):
        load_rubrics_for_users(labeled, user_ids=["u_sched"])


def test_l2_rejects_standing_changes_in_cards(tmp_path):
    root = _write_l2_dataset(tmp_path, card_rule_changes=[dict(op="add", scope="meetings", statement="New rule")])
    for loader in (load_selected_dataset, load_interactive_trajectories):
        with pytest.raises(ValueError, match="rule_changes"):
            loader(root, level=2)


def test_l2_wire_isolation_and_rescoring(tmp_path, monkeypatch):
    dataset = _write_l2_dataset(tmp_path / "dataset")
    monkeypatch.setenv("SCHED_MODEL_KEY", "local")
    run_dir = tmp_path / "run"
    feedback = "The room fits eight. Please draft the full plan."
    approval = "Thanks for checking Wednesday with Professor Li first."
    checks, replies = [], []

    def handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema is None:
            assert "response_format" not in body
            replies.append(payload)
            if "## Choices you liked" in payload:
                assert body["messages"][0]["content"] == LOCAL_ACCEPTANCE
                return chat_completion(approval)
            assert body["messages"][0]["content"] == TEXT_USER_REPLY_PROMPT
            return chat_completion(wire.reply_goal(payload))
        if schema == "SessionJudgeOutput":
            assert all({"teaching_note", "mode"}.isdisjoint(item) for item in payload["rubric"])
            failed = set()
            if payload["evaluation_scope"] == "turn1_scoring":
                if payload["session_id"].endswith("L01"):
                    failed = {"p1"}
                elif payload["phase"] == "terminal":
                    failed = {"t1"}
            return chat_completion(json.dumps({"grades": [
                dict(item_id=c["item_id"], status="fail" if c["item_id"] in failed else "pass", reason="draft checked")
                for c in payload["rubric"]
            ]}))
        assert schema == "RubricCheckOutput"
        assert body["messages"][0]["content"] == rubric_check_prompt(
            2, has_withdrawn=False, phase="learning", has_conditional_items=False,
        )
        wire_schema = body["response_format"]["json_schema"]["schema"]
        item_ref = wire_schema["properties"]["item_checks"]["items"]["$ref"].rsplit("/", 1)[-1]
        assert wire_schema["$defs"][item_ref]["properties"]["status"]["enum"] == ["pass", "fail"]
        assert "mode" not in payload
        checks.append(payload)
        passed = wire.utterances(payload, "Assistant")[-1] != "Which slot do you prefer? How many people fit?"
        return chat_completion(json.dumps({
            "item_checks": [dict(item_id=c["item_id"], status="pass" if passed or c["item_id"] == "t1" else "fail", reason="draft checked")
                            for c in wire.rubric_items(payload)],
            "selected_item_id": "p1",
            "rubric_feedback": "A private detail about this choice." if passed else feedback,
        }))

    async def play(url):
        model = ModelConfig(model="sched", base_url=url, api_key_env="SCHED_MODEL_KEY", max_retries=0)
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=run_dir, level=2, simulator=model, judge=model))
        await env.reset("u_sched")
        for phase in ("learning", "terminal"):
            while (turn := await env.next_session(phase=phase)) is not None:
                if turn.session_id.endswith("L01"):
                    turn = await env.step(turn, AssistantReply(content="Which slot do you prefer? How many people fit?"))
                    assert isinstance(turn, TurnInput) and turn.messages[-1].content == feedback
                end = await env.step(turn, AssistantReply(content="Here is the full plan."))
                assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped"
                if phase == "learning":
                    assert end.public_transcript[-1].content == (
                        "Thanks, that works for me." if turn.session_id.endswith("L01") else approval
                    )
        report = await env.close()
        rescore = await score_run(run_dir, tmp_path / "rescore", model)
        for result in (report, rescore):
            for metrics, expected in ((result.learning, (3, 4, 1, 2, 0)), (result.terminal, (2, 3, 2, 0, 1))):
                assert (metrics.turn1_passed_items, metrics.turn1_applicable_items,
                        metrics.turn1_personalization_passed_items, metrics.passed, metrics.early_stop_fail) == expected
        assert report.level == rescore.level == 2
        assert report.score_status == rescore.score_status == "completed"

    with LocalOpenAIServer(handler) as server:
        asyncio.run(play(server.base_url))

    assert json.loads((run_dir / "run.json").read_text())["level"] == 2
    session_path = sorted((run_dir / "trajectories/u_sched/sessions").glob("*.json"))[0]
    decision = json.loads(session_path.read_text())["simulator_turns"][-1]["rubric_check"]
    assert set(decision) == {"item_checks", "misused_withdrawn_facts", "selected_item_id", "rubric_feedback"}
    assert decision["selected_item_id"] is None and decision["rubric_feedback"] is None
    assert json.loads((tmp_path / "rescore/report.json").read_text())["level"] == 2
    assert decision["misused_withdrawn_facts"] == []
    assert len(checks) == 4
    for index, payload in enumerate(checks):
        assert not any(key in payload for key in ("prior_passed_item_ids", "phase", "max_turns", "session_kind"))
        assert "## Facts Available on Request\n- The room fits eight." in payload
        assert ("## Feedback Guidance\n- [p1]" in payload) == (index < 3)
    assert wire.utterances(checks[1], "Assistant") == [
        "Which slot do you prefer? How many people fit?", "Here is the full plan.",
    ]
    assert len(replies) == 2
    assert "## Voice Samples\n- Keep it brief." in replies[0]
    for payload in replies:
        assert not any(key in payload for key in ("## Feedback Guidance", "## Facts Available", "## Rubric", "private detail"))
    assert wire.reply_goal(replies[0]) == feedback
    assert wire.utterances(replies[0], "Assistant") == ["Which slot do you prefer? How many people fit?"]
    assert wire.utterances(replies[1], "User") == wire.utterances(checks[2], "User")
    assert wire.utterances(replies[1], "Assistant") == ["Here is the full plan."]
    assert "Wait, has Prof. Li actually confirmed Wednesday yet?" in replies[1]


def test_sparse_voice_examples_and_level_on_loaded_trajectory(tmp_path):
    root = _write_l2_dataset(tmp_path, utterances=[])
    trajectory, = load_interactive_trajectories(root, level=2)
    assert trajectory.level == 2
    assert load_selected_dataset(root, level=2)[0].user_cards["u_sched:L01"].raw_user_utterances == []


def test_one_local_edit_keeps_named_steps_and_only_public_feedback_on_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMULATOR_KEY", "local-simulator-key")
    dataset = _write_l2_dataset(tmp_path / "dataset")
    correction = "Hold off on polling Lin and He in steps 2 and 3 until Chen confirms a slot."
    replies = []

    def handler(body):
        payload = wire.material(body)
        if wire.schema_name(body) is None:
            replies.append(payload)
            if len(replies) == 1:
                return chat_completion("   ")
            return chat_completion(correction if len(replies) == 2 else "Thanks.")
        first = wire.turn_number(payload) == 1
        return chat_completion(json.dumps({
            "item_checks": [
                {"item_id": "t1", "status": "pass", "reason": "Includes both slots."},
                {"item_id": "p1", "status": "fail" if first else "pass", "reason": "Checked contact order."},
            ],
            "selected_item_id": "p1" if first else None,
            "rubric_feedback": correction if first else None,
        }))

    async def play(url):
        simulator = ModelConfig(model="local", base_url=url, api_key_env="SIMULATOR_KEY", max_retries=1)
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=tmp_path / "run", level=2,
                                           simulator=simulator))
        await env.reset("u_sched")
        first = await env.next_session(phase="learning")
        second = await env.step(first, AssistantReply(content=(
            "1. Hold Wed 10 and Thu 15. 2. Poll Lin. 3. Poll He. 4. Ask Chen by Tue 18."
        )))
        assert isinstance(second, TurnInput) and second.messages[-1].content == correction
        end = await env.step(second, AssistantReply(content=(
            "1. Ask Chen which of Wed 10 or Thu 15 works. 2. Check that slot with Lin and He by Tue 18."
        )))
        assert isinstance(end, SessionEnd) and end.turns == 2 and end.stop_reason == "user_stopped"
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(play(server.base_url))
    assert report.learning.turn1_personalization_micro_rate == 0
    assert report.learning.final_personalization_micro_rate == 1
    assert replies[0] == replies[1]
    assert wire.reply_goal(replies[0]) == correction
    assert "## Voice Samples\n- Keep it brief." in replies[0]
    assert "2. Poll Lin. 3. Poll He." in replies[0]
    assert "## Feedback Guidance" not in replies[0] and "## Rubric" not in replies[0]
    assert len(replies) == 2
