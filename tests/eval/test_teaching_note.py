"""Teaching notes and interaction across learning and terminal sessions."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.eval import helpers as wire
from eval import (
    AssistantReply,
    EvalConfigError,
    EvalEnv,
    Message,
    ModelConfig,
    RunConfig,
    SessionEnd,
    TokenUsage,
    TurnInput,
)
from eval._messages import acceptance_payload
from eval.dataset import PrivateUserCard, RubricItem, SessionRubric, load_selected_dataset
from eval.simulator import RubricCheckDecision, RubricItemCheck, validate_rubric_check
from tests.eval.helpers import LocalOpenAIServer, chat_completion, l1_user_card, write_l1_dataset


def test_rubric_item_teaching_note_and_learning_control_validation(tmp_path: Path) -> None:
    standing_note = "Standing preference going forward for all briefs."
    task = dict(item_id="t1", category="task", source_session_ids=[], requirement="Complete the requested draft.", applies_when=None)
    with pytest.raises(ValidationError, match="task item cannot carry teaching_note"):
        RubricItem.model_validate(dict(task, teaching_note=standing_note))

    intro_id, control_id, terminal_id = "u1:s01", "u1:s02", "u1:t01"
    standing = dict(
        item_id="p1", category="personalization", requirement="Start with decisions needed.",
        source_session_ids=[intro_id], applies_when=None,
    )
    one_time = dict(
        item_id="p1", category="personalization", requirement="Keep this email to two sentences.",
        source_session_ids=[control_id], applies_when=None, teaching_note="For this follow-up only.",
    )
    intro = dict(
        session_id=intro_id, phase="learning", initial_prompt="Draft a weekly update brief.",
    )
    control = dict(
        session_id=control_id, phase="learning",
        initial_prompt="Write a quick follow-up email.",
    )
    terminal = dict(
        session_id=terminal_id, phase="terminal", initial_prompt="Draft the Q3 brief.",
    )
    cards = [
        l1_user_card(intro_id), l1_user_card(control_id), l1_user_card(terminal_id),
    ]
    intro_acceptance = dict(session_id=intro_id, session_kind="teach_or_evolve", active_facts=[], rubric_items=[task, dict(standing, teaching_note=standing_note)])
    control_acceptance = dict(session_id=control_id, session_kind="one_time_only", active_facts=[], rubric_items=[task, one_time])
    terminal_acceptance = dict(session_id=terminal_id, session_kind="reuse", active_facts=[], rubric_items=[task, standing])
    terminal_with_note = dict(terminal_acceptance, rubric_items=[task, dict(standing, teaching_note=standing_note)])
    control_with_future_source = dict(control_acceptance, rubric_items=[task, dict(one_time, source_session_ids=[intro_id])])

    def write_fixture(name, learning, rubrics):
        return write_l1_dataset(
            tmp_path / name, user_id="u1", learning_sessions=learning, terminal_sessions=[terminal],
            user_cards=cards, rubrics=rubrics,
        )

    valid = write_fixture("valid", [intro, control], [intro_acceptance, control_acceptance, terminal_acceptance])
    bundle, = load_selected_dataset(valid, level=1, user_ids=["u1"])
    assert bundle.rubrics[intro_id].rubric_items[1].teaching_note == standing_note
    assert bundle.rubrics[control_id].rubric_items[1].source_session_ids == [control_id]

    bad_terminal = write_fixture("bad-terminal", [intro, control], [intro_acceptance, control_acceptance, terminal_with_note])
    with pytest.raises(EvalConfigError, match="terminal item cannot carry teaching_note"):
        load_selected_dataset(bad_terminal, level=1, user_ids=["u1"])

    bad_control = write_fixture("bad-control", [control, intro], [control_with_future_source, intro_acceptance, terminal_acceptance])
    with pytest.raises(EvalConfigError, match="unavailable source_session_ids"):
        load_selected_dataset(bad_control, level=1, user_ids=["u1"])


def test_validate_rubric_check_can_stop_feedback_gating() -> None:
    """Preserve confirmation rubric_feedback on can_stop=True only for learning sessions carrying teaching_note."""
    card = PrivateUserCard.model_validate(l1_user_card("u1:s01"))
    rubric_with_note = SessionRubric.model_validate(
        {
            "session_id": "u1:s01",
            "session_kind": "teach_or_evolve",
            "active_facts": [],
            "rubric_items": [
                {
                    "item_id": "t1",
                    "category": "task",
                    "requirement": "Draft the brief.",
                    "source_session_ids": [],
                    "applies_when": None,
                },
                {
                    "item_id": "p1",
                    "category": "personalization",
                    "requirement": "Lead with decisions.",
                    "source_session_ids": ["u1:s01"],
                    "applies_when": None,
                    "teaching_note": "Standing preference going forward for briefs.",
                },
            ],
        }
    )
    rubric_without_note = SessionRubric.model_validate(
        {
            "session_id": "u1:s01",
            "session_kind": "teach_or_evolve",
            "active_facts": [],
            "rubric_items": [
                {
                    "item_id": "t1",
                    "category": "task",
                    "requirement": "Draft the brief.",
                    "source_session_ids": [],
                    "applies_when": None,
                },
                {
                    "item_id": "p1",
                    "category": "personalization",
                    "requirement": "Lead with decisions.",
                    "source_session_ids": ["u1:s01"],
                    "applies_when": None,
                },
            ],
        }
    )

    def _passing_decision() -> RubricCheckDecision:
        return RubricCheckDecision(
            item_checks=[
                RubricItemCheck(item_id="t1", reason="done", status="pass"),
                RubricItemCheck(item_id="p1", reason="done", status="pass"),
            ],
            misused_withdrawn_facts=[],
            selected_item_id="p1",
            rubric_feedback="Confirm leading with decisions going forward for briefs.",
        )

    learning_with_note = _passing_decision()
    validate_rubric_check(learning_with_note, rubric_with_note, card, phase="learning")
    assert learning_with_note.selected_item_id is None
    assert learning_with_note.rubric_feedback == "Confirm leading with decisions going forward for briefs."

    learning_without_note = _passing_decision()
    validate_rubric_check(learning_without_note, rubric_without_note, card, phase="learning")
    assert learning_without_note.selected_item_id is None
    assert learning_without_note.rubric_feedback is None

    terminal_default = _passing_decision()
    validate_rubric_check(terminal_default, rubric_with_note, card)
    assert terminal_default.selected_item_id is None
    assert terminal_default.rubric_feedback is None


@pytest.mark.parametrize("level", [1, 2])
def test_acceptance_only_confirms_unaddressed_passed_notes(level):
    notes = {
        "corrected": "Already requested.",
        "absent": "Inapplicable choice.",
        "plain": None,
        "order": "Start with the date.",
        "style": "Put the venue in italics.",
    }
    rubric = SessionRubric(
        session_id="intro", session_kind="teach_or_evolve", active_facts=["private fact"],
        rubric_items=[
            RubricItem(item_id="task", category="task", requirement="private task",
                       source_session_ids=[], applies_when=None),
            *[RubricItem(item_id=key, category="personalization", requirement="private requirement",
                         source_session_ids=["intro"], teaching_note=note,
                         applies_when="private condition" if key == "absent" else None)
              for key, note in notes.items()],
        ],
    )
    decision = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id=item.item_id, reason="private reason",
                            status="not_applicable" if item.item_id == "absent" else "pass")
            for item in rubric.rubric_items
        ],
        rubric_feedback="private cue" if level == 1 else None,
    )
    messages = [
        Message(message_id="u", role="user", content="Write the invite."),
        Message(message_id="a", role="assistant", content="Friday at *Town Hall*."),
    ]
    payload = acceptance_payload(rubric, decision, messages, {"corrected"}, level)
    assert "Friday at *Town Hall*." in payload
    assert "Start with the date.\n- Put the venue in italics." in payload
    assert "every bullet" in payload and "private" not in payload
    assert "Already requested." not in payload and "Inapplicable choice." not in payload
    assert acceptance_payload(rubric, decision, messages, {"corrected", "order", "style"}, level) is None


def test_simulator_teaching_note_miss_lucky_hit_and_no_prior_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify learning teaching_note forwarding, Turn-1 miss correction, Turn-1 lucky-hit confirmation, and Turn >= 2 prior_passed_item_ids."""
    monkeypatch.setenv("EVAL_TEST_KEY", "slice1-sim-key")
    ds_dir = write_l1_dataset(
        tmp_path / "sim-ds",
        user_id="u1",
        learning_sessions=[
            {
                "session_id": "u1:s01",
                "phase": "learning",
                "initial_prompt": "Draft an email and an SMS update for the launch.",
            },
            {
                "session_id": "u1:s02",
                "phase": "learning",
                "initial_prompt": "Prepare a short sprint brief.",
            },
        ],
        terminal_sessions=[
            {
                "session_id": "u1:t01",
                "phase": "terminal",
                "initial_prompt": "Draft an email and an SMS update for Q4.",
            },
        ],
        user_cards=[
            l1_user_card("u1:s01"),
            l1_user_card("u1:s02"),
            l1_user_card("u1:t01"),
        ],
        rubrics=[
            {
                "session_id": "u1:s01",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Include the launch email.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "t2",
                        "category": "task",
                        "requirement": "Include the launch SMS.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Put the key date in the email opening line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                        "teaching_note": "Standing preference going forward for launch emails.",
                    },
                ],
                "active_facts": [],
            },
            {
                "session_id": "u1:s02",
                "session_kind": "teach_or_evolve",
                "rubric_items": [
                    {
                        "item_id": "t1",
                        "category": "task",
                        "requirement": "Cover sprint goals.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Start with a decisions block.",
                        "source_session_ids": ["u1:s02"],
                        "applies_when": None,
                        "teaching_note": "Standing preference going forward for all sprint briefs.",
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
                        "requirement": "Include the Q4 email.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "p1",
                        "category": "personalization",
                        "requirement": "Put the key date in the email opening line.",
                        "source_session_ids": ["u1:s01"],
                        "applies_when": None,
                    },
                ],
                "active_facts": [],
            },
        ],
    )

    rubric_check_payloads: list[str] = []
    reply_gen_payloads: list[str] = []
    judge_payloads: list[dict[str, Any]] = []

    def handler(body: dict[str, Any]) -> dict[str, Any]:
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema == "RubricCheckOutput":
            rubric_check_payloads.append(payload)
            sid = wire.utterances(payload, "Assistant")[0].split()[2]
            turn = wire.turn_number(payload)
            if sid == "u1:s01" and turn == 1:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "email present", "status": "pass"},
                                {"item_id": "t2", "reason": "sms present", "status": "pass"},
                                {"item_id": "p1", "reason": "date missing in opener", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Put the key date in the opening line going forward for launch emails.",
                        }
                    )
                )
            if sid == "u1:s02" and turn == 1:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "goals covered", "status": "pass"},
                                {"item_id": "p1", "reason": "already opens with decisions", "status": "pass"},
                            ],
                            "selected_item_id": None,
                            "rubric_feedback": "Confirm starting with a decisions block going forward for all sprint briefs.",
                        }
                    )
                )
            if sid == "u1:t01" and turn == 1:
                return chat_completion(
                    json.dumps(
                        {
                            "item_checks": [
                                {"item_id": "t1", "reason": "email present", "status": "pass"},
                                {"item_id": "p1", "reason": "missing date in opener", "status": "fail"},
                            ],
                            "selected_item_id": "p1",
                            "rubric_feedback": "Move the key date into the opening line.",
                        }
                    )
                )
            return chat_completion(
                json.dumps(
                    {
                        "item_checks": [
                            {"item_id": item["item_id"], "reason": "satisfied", "status": "pass"}
                            for item in wire.rubric_items(payload)
                        ],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    }
                )
            )
        if schema is None:
            reply_gen_payloads.append(payload)
            goal = wire.reply_goal(payload)
            if "## Choices you liked" in payload:
                return chat_completion("Thanks, I like a decisions block going forward for all sprint briefs.")
            if goal == wire.ACKNOWLEDGEMENT:
                return chat_completion("Thanks, works for me.")
            return chat_completion(f"Please adjust: {goal}")
        assert schema == "SessionJudgeOutput"
        judge_payloads.append(payload)
        return chat_completion(
            json.dumps(
                {
                    "grades": [
                        {"item_id": item["item_id"], "reason": "ok", "status": "pass"}
                        for item in payload["rubric"]
                    ]
                }
            )
        )

    async def run_all(base_url: str) -> tuple[dict[str, SessionEnd], Any]:
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=ds_dir,
                output_dir=tmp_path / "sim-run",
                max_turns=3,
                simulator=ModelConfig(model="sim", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
                judge=ModelConfig(model="judge", base_url=base_url, api_key_env="EVAL_TEST_KEY", max_retries=0),
            )
        )
        await env.reset("u1")
        ends: dict[str, SessionEnd] = {}
        for phase in ("learning", "terminal"):
            while (turn := await env.next_session(phase=phase)) is not None:
                cur: TurnInput | SessionEnd = turn
                while isinstance(cur, TurnInput):
                    cur = await env.step(
                        cur,
                        AssistantReply(
                            content=(
                                "Reply for u1:s02 turn 1. Decisions: ship on Friday. Goals: finish the release."
                                if cur.session_id == "u1:s02" else f"Reply for {cur.session_id} turn {cur.turn}"
                            ),
                            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
                        ),
                    )
                ends[cur.session_id] = cur
        report = await env.close()
        return ends, report

    with LocalOpenAIServer(handler) as server:
        ends, report = asyncio.run(run_all(server.base_url))

    assert report.run_status == "completed"
    assert report.score_status == "completed"

    by_session_turn = {
        (wire.utterances(p, "Assistant")[0].split()[2], wire.turn_number(p)): p
        for p in rubric_check_payloads
    }

    s01_t1 = by_session_turn[("u1:s01", 1)]
    assert "prior_passed_item_ids" not in s01_t1
    assert s01_t1.split("## Feedback Guidance\n")[1] == "- [p1] Standing preference going forward for launch emails."

    s01_t2 = by_session_turn[("u1:s01", 2)]
    assert "prior_passed_item_ids" not in s01_t2
    assert wire.rubric_ids(s01_t2) == ["t1", "t2", "p1"]
    assert wire.utterances(s01_t2, "Assistant") == ["Reply for u1:s01 turn 1", "Reply for u1:s01 turn 2"]
    assert ends["u1:s01"].turns == 2
    assert ends["u1:s01"].stop_reason == "user_stopped"

    s02_t1 = by_session_turn[("u1:s02", 1)]
    assert "prior_passed_item_ids" not in s02_t1
    assert s02_t1.split("## Feedback Guidance\n")[1] == "- [p1] Standing preference going forward for all sprint briefs."
    assert ends["u1:s02"].turns == 1
    assert ends["u1:s02"].stop_reason == "user_stopped"
    assert len(ends["u1:s02"].public_transcript) == 3
    assert "decisions block going forward for all sprint briefs" in ends["u1:s02"].public_transcript[-1].content

    s02_reply_payload = next(p for p in reply_gen_payloads if "## Choices you liked" in p)
    assert "## Feedback Guidance" not in s02_reply_payload
    assert "Standing preference going forward for all sprint briefs." in s02_reply_payload
    assert "Decisions: ship on Friday." in s02_reply_payload
    assert "## Rubric" not in s02_reply_payload
    assert len(reply_gen_payloads) == 3
    assert ends["u1:s01"].public_transcript[-1].content == "Thanks, that works for me."

    t01_t1 = by_session_turn[("u1:t01", 1)]
    assert "prior_passed_item_ids" not in t01_t1
    assert "## Feedback Guidance" not in t01_t1
    t01_t2 = by_session_turn[("u1:t01", 2)]
    assert "prior_passed_item_ids" not in t01_t2 and "## Feedback Guidance" not in t01_t2
    assert wire.rubric_ids(t01_t2) == ["t1", "p1"]

    for jp in judge_payloads:
        assert all("teaching_note" not in item for item in jp["rubric"])
