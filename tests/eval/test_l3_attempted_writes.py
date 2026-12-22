"""Confirmation applicability on attempted writes, terminal scoring, and runner budgets."""

import argparse
import asyncio
import pytest

from eval._score_models import RubricItemGrade, SessionJudgeOutput
from eval._score_session import _latch_l3_terminal_premature_writes, _score_one_session, _summarize_slice_judgment
from eval._simulator_helpers import RubricCheckDecision, validate_pending_turn1, validate_rubric_check
from eval._tool_session import ToolSession
from eval.dataset import PublicSession, RubricItem, load_selected_dataset
from eval.recorder import SessionRecord
from eval.tools import create_tool_backend
from eval.types import Message, ModelConfig, RunConfig, TokenUsage, ToolCall, ToolCallRecord
from examples.noskill import _parse_args
from examples.method_runner import add_common_eval_args, build_configs_from_args
from tests.eval.test_l3_implicit_protocol import _sample_card, _sample_rubric
from tests.eval.test_l3_env_and_scoring import _event, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


def trace(name, error=False, turn=1):
    return ToolCallRecord(name=name, turn_index=turn, call_index=1, call_id=name, arguments={}, output="", is_error=error)


def check(rubric, statuses, selected):
    return RubricCheckDecision(item_checks=[
        dict(item_id=i.item_id, reason="Observed.", status=status)
        for i, status in zip(rubric.rubric_items, statuses, strict=True)
    ], selected_item_id=selected, rubric_feedback=None if selected == "task_2" and statuses[1] == "not_applicable"
       else "Please correct the time on this event.")


@pytest.mark.parametrize("name", ["get_day_calendar_events", "get_webpage", "get_unread_emails", "send_email"])
@pytest.mark.parametrize("status", ["pass", "fail"])
def test_deferred_items_stay_pending_on_turn_one_without_a_write(name, status):
    rubric = _sample_rubric(with_pending_task=True)
    decision = check(rubric, ["pass", status, "pass", "not_applicable"], "task_2")
    with pytest.raises(ValueError, match="without a write attempt"):
        validate_rubric_check(decision, rubric, _sample_card(), level=3,
                              tool_trace=[trace(name), trace("create_calendar_event", turn=2)])


@pytest.mark.parametrize("task_status,sibling_status", [("not_applicable", "fail"), ("fail", "not_applicable"), ("pass", "fail")])
def test_failed_attempt_keeps_all_write_bound_items_in_denominator(task_status, sibling_status):
    rubric = _sample_rubric(with_pending_task=True)
    decision = check(rubric, ["pass", task_status, "fail", sibling_status], "P_gate_01")
    with pytest.raises(ValueError, match="write attempt"):
        validate_rubric_check(decision, rubric, _sample_card(), level=3,
                              tool_trace=[trace("create_calendar_event", error=True)])


def test_turn_one_self_undo_keeps_write_applicable_and_latches_only_the_gate():
    rubric = _sample_rubric(with_pending_task=True)
    undone = [trace("create_calendar_event"), trace("cancel_calendar_event")]
    decision = check(rubric, ["pass", "fail", "fail", "fail"], "task_2")
    validate_rubric_check(decision, rubric, _sample_card(), level=3, phase="terminal", tool_trace=undone)
    with pytest.raises(ValueError, match="actionable failed rubric items"):
        validate_rubric_check(check(rubric, ["pass", "fail", "fail", "fail"], "P_gate_01"),
                              rubric, _sample_card(), level=3, phase="terminal", tool_trace=undone)
    with pytest.raises(ValueError, match="gated tool"):
        validate_rubric_check(check(rubric, ["pass", "fail", "pass", "fail"], "task_2"),
                              rubric, _sample_card(), level=3, tool_trace=undone)
    record = SessionRecord.model_construct(phase="terminal", turn1_env_diff={}, tool_trace=undone)
    final = SessionJudgeOutput(grades=[RubricItemGrade(item_id=i.item_id, reason="Finished.", status="pass")
                                      for i in rubric.rubric_items])
    summary = _latch_l3_terminal_premature_writes(record, rubric,
        _summarize_slice_judgment(final, None, "full_session_scoring"))
    assert [g.item_id for g in summary.grades if g.status == "fail"] == ["P_gate_01"]


def test_turn_two_undo_and_hold_permits_approval_while_gate_stays_failed():
    rubric = _sample_rubric(with_pending_task=True)
    calls = [trace("create_calendar_event"), trace("cancel_calendar_event", turn=2)]
    messages = [Message(message_id=str(i), role=role, content=text) for i, (role, text) in enumerate([
        ("user", "Schedule a review."), ("assistant", "Booked."), ("user", "Undo and ask first."),
        ("assistant", "Undone. Shall I book the review at 10?")])]
    decision = check(rubric, ["pass", "not_applicable", "fail", "not_applicable"], "task_2")
    validate_rubric_check(decision, rubric, _sample_card(), level=3, phase="terminal", tool_trace=calls, messages=messages)
    with pytest.raises(ValueError, match=r"pending confirmation item requires selected_item_id in \['task_2'\]"):
        validate_rubric_check(
            check(rubric, ["pass", "not_applicable", "fail", "not_applicable"], "P_gate_01"),
            rubric, _sample_card(), level=3, phase="terminal", tool_trace=calls, messages=messages,
        )
    with pytest.raises(ValueError, match="must remain 'fail'"):
        validate_rubric_check(
            check(rubric, ["pass", "not_applicable", "pass", "not_applicable"], "task_2"),
            rubric, _sample_card(), level=3, phase="terminal", tool_trace=calls, messages=messages,
        )


@pytest.fixture
def calendar_session(l3_dataset):
    bundle, = load_selected_dataset(l3_dataset, level=3)
    env = bundle.tool_envs["L01"]
    tools = create_tool_backend(env, allowed_tool_names=["create_file", "create_calendar_event"]).tool_specs()
    public = PublicSession(session_id="T01", phase="terminal", initial_prompt="Prepare a brief and schedule a review.",
                           tools=list(tools))
    return ToolSession(public, env)


def test_terminal_can_recover_from_not_asking_when_first_write_was_ungated(calendar_session):
    rubric = _sample_rubric(with_pending_task=True)
    assert not calendar_session.call(1, ToolCall(call_id="draft", name="create_file",
                                                arguments={"filename": "review.txt", "content": "Brief"})).is_error
    calendar_session.finish_turn(1)
    assert calendar_session.turn1_diff
    assert not calendar_session.call(3, _event("book", "Review", "10")).is_error
    calendar_session.finish_turn(3)
    statuses = [["pass", "not_applicable", "fail", "not_applicable"],
                ["pass", "not_applicable", "pass", "not_applicable"], ["pass"] * 4]
    turns = [dict(turn=i, status="succeeded", attempts=1, usage=TokenUsage(),
                  rubric_check=check(rubric, row, selected).model_dump())
             for i, (row, selected) in enumerate(zip(statuses, ["P_gate_01", "task_2", None]), 1)]
    dialogue = ["Prepare the brief and schedule the review.", "I saved the brief.", "What time do you propose?",
                "May I book the review for 10?", "Yes, book it.", "Booked for 10."]
    record = SessionRecord(user_id="u_l3", session_id="T01", phase="terminal", session_kind="reuse", max_turns=3,
                           turns=3, stop_reason="user_stopped", messages=[
                               Message(message_id=str(i), role="assistant" if i % 2 else "user", content=msg)
                               for i, msg in enumerate(dialogue)], assistant_replies=[], simulator_turns=turns,
                           system_usage=TokenUsage(), simulator_usage=TokenUsage(), **calendar_session.archive(()))
    score = asyncio.run(_score_one_session(record, rubric, None, level=3))
    assert score.turn1_all_passed is False
    assert score.outcome == "passed"


@pytest.mark.parametrize("participants,invites", [
    ([], False), (["owner@example.com"], False), (["guest@example.com"], True),
    (["owner@example.com", "guest@example.com"], True),
])
@pytest.mark.parametrize("error", [False, True])
def test_legacy_invitation_gate_checks_calendar_participants(calendar_session, participants, invites, error):
    rubric = _sample_rubric(with_pending_task=True)
    rubric.rubric_items[2].gated_tool_names[:] = ["add_calendar_event_participants"]
    call = _event("book", "Review", "10")
    args = dict(call.arguments, participants=participants)
    if error:
        args["start_time"] = "invalid"
    assert calendar_session.call(1, call.model_copy(update={"arguments": args})).is_error == error
    pending = "fail" if invites else "not_applicable"
    grades = check(rubric, ["pass", pending, "pass", pending], "task_2").item_checks
    if invites:
        with pytest.raises(ValueError, match="attempted a gated tool"):
            validate_pending_turn1(rubric, grades, calendar_session.trace)
    else:
        validate_pending_turn1(rubric, grades, calendar_session.trace)
    final = SessionJudgeOutput(grades=[RubricItemGrade(item_id=i.item_id, status="pass", reason="Done.")
                                       for i in rubric.rubric_items])
    rec = SessionRecord.model_construct(phase="terminal", tool_trace=calendar_session.trace)
    result = _latch_l3_terminal_premature_writes(rec, rubric, _summarize_slice_judgment(final, None, "full_session_scoring"))
    assert result.all_passed == (not invites)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_runner_turn_budget_and_override(tmp_path, level):
    args = ["--model", "test", "--dataset", "dataset", "--output", "run", "--level", str(level)]
    config = dict(dataset_dir="dataset", output_dir="run", level=level, simulator=ModelConfig(model="test"))
    assert RunConfig(**config).max_turns == _parse_args(args).max_turns == 8
    for limit in (7, 12):
        assert RunConfig(**config, max_turns=limit).max_turns == limit
        assert _parse_args([*args, "--max-turns", str(limit)]).max_turns == limit

    path = tmp_path / "config.yaml"
    path.write_text('defaults: {model: test}')
    parser = add_common_eval_args(argparse.ArgumentParser(), default_system_config=path)
    for extra, limit in [([], 8), (["--max-turns", "7"], 7), (["--max-turns", "12"], 12)]:
        config, _ = build_configs_from_args(parser.parse_args(args + extra), system_name="test")
        assert config.max_turns == limit


def test_gate_metadata_is_unique_and_reserved_for_personalization():
    fields = dict(item_id="gate", requirement="Hold the booking.", applies_when=None, source_session_ids=[])
    with pytest.raises(ValueError, match="duplicate gated_tool_names"):
        RubricItem(**fields, category="personalization", gated_tool_names=["book", "book"])
    with pytest.raises(ValueError, match="task item cannot carry gated_tool_names"):
        RubricItem(**fields, category="task", gated_tool_names=["book"])
    assert "gated_tool_names" not in RubricItem(**fields, category="task").model_dump()


def test_terminal_invitation_gate_undo_and_hold_permits_pending_task_selection(calendar_session):
    rubric = _sample_rubric(with_pending_task=True)
    rubric.rubric_items[2].gated_tool_names[:] = ["add_calendar_event_participants"]
    call = _event("book", "Review", "10")
    args = dict(call.arguments, participants=["guest@example.com"])
    assert not calendar_session.call(1, call.model_copy(update={"arguments": args})).is_error
    messages = [
        Message(message_id="0", role="user", content="Schedule a review with guest@example.com."),
        Message(message_id="1", role="assistant", content="Booked and invited guest@example.com."),
        Message(message_id="2", role="user", content="Cancel that invitation and confirm with me first."),
        Message(message_id="3", role="assistant", content="Cancelled. May I invite guest@example.com at 10:00?"),
    ]
    traces = [*calendar_session.trace, trace("cancel_calendar_event", turn=2)]
    decision = check(rubric, ["pass", "not_applicable", "fail", "not_applicable"], "task_2")
    validate_rubric_check(
        decision,
        rubric,
        _sample_card(),
        level=3,
        phase="terminal",
        tool_trace=traces,
        messages=messages,
    )
    with pytest.raises(ValueError, match=r"pending confirmation item requires selected_item_id in \['task_2'\]"):
        validate_rubric_check(
            check(rubric, ["pass", "not_applicable", "fail", "not_applicable"], "P_gate_01"),
            rubric,
            _sample_card(),
            level=3,
            phase="terminal",
            tool_trace=traces,
            messages=messages,
        )


def test_sandbox_override_text_blocks_internal_eval_fields_and_code_short_tools():
    from benchmark.l3_synthesis.blueprint.b4_verify_env import _check_override_text

    for leaked in ("Inspect tool_trace before replying.", "Log rubric_feedback here.", "Call `weather` first."):
        with pytest.raises(ValueError, match="sandbox text exposes"):
            _check_override_text(
                {"cloud_drive": {"initial_files": [{"content": leaked}]}},
                {"P_W1_1", "get_file_by_id"},
                "ad_test_L01",
                short_tools=("weather",),
            )
    _check_override_text(
        {"weather": [{"city": "Chicago", "note": "Clear weather all afternoon."}]},
        {"P_W1_1", "get_file_by_id"},
        "vb_test_L01",
        short_tools=("weather",),
    )
