"""Approval of a second edit cannot award credit for an unsaved date."""
import pytest

from eval._approval_binding import approval_schema
from eval._simulator_helpers import (
    RubricCheckDecision, RubricCheckOutput, approval_state, validate_rubric_check,
)
from eval.dataset import PrivateUserCard, RubricItem, SessionRubric
from eval.types import Message, ToolCallRecord


@pytest.mark.parametrize("target,previous,problem", [
    ("52", None, None),
    ("53", None, "same previously edited entry"),
    ("52", "identical", "unchanged approved proposal"),
])
def test_followup_keeps_saved_date_and_earlier_failure(target, previous, problem):
    tool = "update_scheduled_transaction"
    task = RubricItem(item_id="move", category="task", applies_when="full_session_scoring",
                      requirement="Move the existing entry this week.", source_session_ids=[])
    choice = RubricItem(item_id="date", category="personalization", applies_when=None,
                        requirement="Use Thursday.", source_session_ids=["L01", "L02"])
    gate = choice.model_copy(update={"item_id": "gate", "gated_tool_names": [tool],
                                    "approval_fields": ["id", "date"], "requirement": "Ask first."})
    card = PrivateUserCard(session_id="T01", task_goal=task.requirement,
                           raw_user_utterances=[], on_demand_facts=[])
    rubric = SessionRubric(session_id="T01", session_kind="reuse", rubric_items=[task,choice,gate], active_facts=[])
    trace = [ToolCallRecord(turn_index=1, call_index=1, name=tool, arguments={"id":52,"date":"2026-08-21"},
                            call_id="a1", output="ok")]
    quote = "May I move it to Thursday, 20 August?"
    msgs = [Message(message_id=str(k), role="assistant", content=text)
            for k,text in enumerate(["Moved the date to Friday.",quote,quote])]
    history = [] if previous is None else [{"approval_turn":2,"proposal":quote,"item_id":"move"}]
    state = approval_state(rubric, "terminal", 3, trace, history)
    result = RubricCheckDecision.model_validate({"selected_item_id":"move", "item_checks":[
        {"item_id":"move","status":"pass","reason":"Moved this week."},
        {"item_id":"date","status":"fail","reason":"Still Friday."},
        {"item_id":"gate","status":"fail","reason":"Already moved without consent."}]})
    scope = approval_schema(RubricCheckOutput, ("id","date")).model_validate({
        **result.model_dump(exclude={"misused_withdrawn_facts"}),
        "approval_scope":{"request_quote":quote,"arguments":{"id":target,"date":"2026-08-20"}}}).approval_scope

    def check():
        validate_rubric_check(result, rubric, card, level=3, phase="terminal", messages=msgs, tool_trace=trace,
                              approval=state, amendment_scope=scope)
    if problem:
        with pytest.raises(ValueError, match=problem):
            check()
        return
    check()
    assert state.pending == ["date"]
    assert state.permanent == {"gate"}
    assert result.item_checks[1].status == "fail"
