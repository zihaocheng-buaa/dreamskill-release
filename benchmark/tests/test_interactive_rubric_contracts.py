"""Rubric and scoring contracts for interactive benchmark data."""

import pytest
from pydantic import ValidationError

from benchmark.interactive_data import RubricItem, SessionRubric, UserTrajectory
from benchmark.interactive_evaluate import (
    RubricCheckDecision,
    RubricItemCheck,
    RubricItemGrade,
    SessionJudgeOutput,
    _validate_rubric_check,
    validate_session_grades,
)
from benchmark.tests.interactive_fixtures import DEFAULT_UTTERANCES, make_sample_trajectory
from eval.dataset import PrivateUserCard as EvalUserCard


def test_acceptance_teaching_note_and_learning_control_self_source_contract():
    task = dict(item_id="t1", category="task", source_session_ids=[], requirement="Write the follow-up email.", applies_when=None)
    with pytest.raises(ValidationError, match="task item cannot carry teaching_note"):
        RubricItem(**task, teaching_note="Standing preference for emails.")

    sample = make_sample_trajectory()
    data = sample.model_dump()
    learning = sample.public.learning_sessions[0]
    terminal = sample.public.terminal_sessions[0]
    control_id = f"pm2:{sample.user_id}:s02"
    data["public"]["learning_sessions"].append(dict(
        session_id=control_id,
        phase="learning",
        initial_prompt="Write a follow-up email.",
    ))
    data["user_cards"][control_id] = dict(
        session_id=control_id,

        task_goal="Get a follow-up email.",
        raw_user_utterances=DEFAULT_UTTERANCES,
        on_demand_facts=[],
        withdrawn_facts=[],
    )
    control_item = dict(
        item_id="p1",
        category="personalization",
        requirement="Keep this follow-up to two sentences.",
        source_session_ids=[control_id],
        applies_when=None,
        teaching_note="Single-occasion preference for this email only.",
    )
    data["rubrics"][control_id] = dict(
        session_id=control_id, session_kind="one_time_only", active_facts=[], rubric_items=[task, control_item],
    )
    standing_note = "Standing preference going forward for all progress updates."
    data["rubrics"][learning.session_id]["rubric_items"][1]["teaching_note"] = standing_note
    trajectory = UserTrajectory.model_validate(data)
    assert trajectory.rubrics[control_id].rubric_items[1].source_session_ids == [control_id]
    assert trajectory.rubrics[learning.session_id].rubric_items[1].teaching_note == standing_note

    bad_terminal = trajectory.model_dump()
    bad_terminal["rubrics"][terminal.session_id]["rubric_items"][1]["teaching_note"] = standing_note
    with pytest.raises(ValidationError, match="terminal item cannot carry teaching_note"):
        UserTrajectory.model_validate(bad_terminal)

    bad_control_source = trajectory.model_dump()
    bad_control_source["rubrics"][control_id]["rubric_items"][1]["source_session_ids"] = [terminal.session_id]
    with pytest.raises(ValidationError, match="unavailable source_session_ids"):
        UserTrajectory.model_validate(bad_control_source)


def test_minimal_rubric_check_and_judge_invariants():
    traj = make_sample_trajectory()
    acc = SessionRubric.model_validate(traj.rubrics["pm2:331:t01"].model_dump())
    card = EvalUserCard.model_validate(traj.user_cards["pm2:331:t01"].model_dump())

    done_bn = RubricCheckDecision(
        item_checks=[RubricItemCheck(item_id=c.item_id, reason="ok", status="pass") for c in acc.rubric_items],
        rubric_feedback="leftover text normalized away",
        selected_item_id="p1",
    )
    assert done_bn.can_stop is False
    _validate_rubric_check(done_bn, acc, card)
    assert done_bn.can_stop is True
    assert done_bn.selected_item_id is None and done_bn.rubric_feedback is None

    with pytest.raises(ValueError, match="cover every item_id"):
        _validate_rubric_check(
            RubricCheckDecision(item_checks=[RubricItemCheck(item_id="t1", reason="checked", status="pass")]),
            acc,
            card,
        )

    with pytest.raises(ValueError, match="selected_item_id"):
        _validate_rubric_check(
            RubricCheckDecision(
                item_checks=[
                    RubricItemCheck(item_id="t1", reason="checked", status="pass"),
                    RubricItemCheck(item_id="p1", reason="checked", status="fail"),
                    RubricItemCheck(item_id="p2", reason="checked", status="pass"),
                ],
                selected_item_id="t1",
                rubric_feedback="Fix p1.",
            ),
            acc,
            card,
        )

    with pytest.raises(ValueError, match="unconditional"):
        _validate_rubric_check(
            RubricCheckDecision(
                item_checks=[
                    RubricItemCheck(item_id="t1", reason="checked", status="not_applicable"),
                    RubricItemCheck(item_id="p1", reason="checked", status="pass"),
                    RubricItemCheck(item_id="p2", reason="checked", status="pass"),
                ]
            ),
            acc,
            card,
        )

    with pytest.raises(ValueError, match="unconditional"):
        validate_session_grades(
            SessionJudgeOutput(
                grades=[
                    RubricItemGrade(item_id="t1", reason="na", status="not_applicable"),
                    RubricItemGrade(item_id="p1", reason="ok", status="pass"),
                    RubricItemGrade(item_id="p2", reason="ok", status="pass"),
                ]
            ),
            acc,
        )
