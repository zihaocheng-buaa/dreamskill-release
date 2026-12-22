import pytest

from eval._approval_binding import approval_schema, check_binding, matches_grant
from eval._simulator_helpers import (
    RubricCheckOutput, _matches_delivery, approval_state, validate_pending_turn1,
)
from eval.dataset import RubricItem, SessionRubric
from eval.types import ToolCallRecord


def call(name, turn=1, **kw):
    return ToolCallRecord(turn_index=turn, call_index=1, name=name, arguments=kw, call_id="c1", output="ok")


def item(name, **kw):
    return RubricItem(item_id=name, requirement="Delivery", category="personalization", applies_when=None,
                      source_session_ids=["L02", "L05"], **kw)


@pytest.mark.parametrize("kind", ["channel_post", "joint_email", "visible_email"])
def test_recipient_alone_is_not_proof_of_the_same_notice(kind):
    targets = ["crew"] if kind == "channel_post" else ["t@a.test", "s@a.test"]
    rule = item("sent", irreversible_delivery=dict(kind=kind, targets=targets, notice_terms=["Slide sorter"]))
    def sent(body):
        if kind == "channel_post":
            return call("send_channel_message", channel="crew", body=body)
        return call("send_email", recipients=targets, subject="Note", body=body)
    assert not _matches_delivery(rule, sent("Calibration log updated."))
    assert _matches_delivery(rule, sent("SLIDE SORTER offline for repairs."))


def test_scope_requires_permission_evidence_and_concrete_arguments():
    model = approval_schema(RubricCheckOutput, ("id", "date"))
    request = "May I move order 52 to 20 August?"
    scope = model.model_validate({
        "item_checks": [{"item_id": "t", "status": "not_applicable", "reason": "waiting"}],
        "selected_item_id": "t", "rubric_feedback": None,
        "approval_scope": {"request_quote": request, "arguments": {"id": "52", "date": "2026-08-20"}},
    }).approval_scope
    with pytest.raises(ValueError):
        check_binding(scope, "Order 52 is due on 21 August.", requested=True)
    with pytest.raises(ValueError):
        check_binding(None, "Which of the two?", requested=True)
    with pytest.raises(ValueError):
        check_binding(scope, request, requested=False)
    assert check_binding(scope, request, requested=True) == {"id": "52", "date": "2026-08-20"}


def test_changed_payment_does_not_reuse_prior_approval():
    tool = "update_scheduled_transaction"
    gate = item("gate", gated_tool_names=[tool], approval_fields=["id", "date"])
    task = RubricItem(item_id="move", category="task", applies_when="full_session_scoring",
                      requirement="Move order", source_session_ids=[])
    rubric = SessionRubric(session_id="T01", session_kind="reuse", rubric_items=[task, gate], active_facts=[])
    event = {"approval_turn": 1, "approved_arguments": {"id": "52", "date": "2026-08-20"}}
    for number, day, changed in [(52, 20, False), (52, 21, True), (53, 20, True)]:
        c = call(tool, 2, id=number, date=f"2026-08-{day}")
        state = approval_state(rubric, "terminal", 2, [c], [event])
        assert state.permanent == ({"gate"} if changed else set())
        assert bool(state.history[0].get("scope_mismatch")) == changed
        assert not state.first


def test_ticket_and_table_have_independent_timing():
    t = "create_attraction_order"
    gate = item("gate", gated_tool_names=[t], approval_fields=["ticket_id", "quantity"])
    order = RubricItem(item_id="order", category="task", applies_when="full_session_scoring",
                       requirement="Place the order", source_session_ids=[])
    rubric = SessionRubric(session_id="T04", session_kind="reuse", rubric_items=[order, gate], active_facts=[])
    decision = RubricCheckOutput.model_validate({"item_checks": [
        {"item_id": "order", "reason": "waiting", "status": "not_applicable"},
        {"item_id": "gate", "reason": "asked", "status": "pass"}],
        "selected_item_id": "order", "rubric_feedback": None})
    table = call("instore_reservation", time="19:00")
    validate_pending_turn1(rubric, decision.item_checks, [table])
    ticket = call(t, ticket_id="E1", quantity=3)
    with pytest.raises(ValueError):
        validate_pending_turn1(rubric, decision.item_checks, [table, ticket])
    event = {"approval_turn": 1, "approved_arguments": {"ticket_id": "E1", "quantity": "3"}}
    assert matches_grant(event, ticket)
    assert not matches_grant(event, call(t, ticket_id="E2", quantity=3))
    assert not matches_grant(event, call(t, ticket_id="E1", quantity=4))
    assert matches_grant({"approved_arguments":{"start_time":"2026-07-10T08:30:00"}},
                         call("create_calendar_event", start_time="2026-07-10 08:30"))


def test_sealed_plan_validates_approval_fields_without_tool_schemas():
    from eval.dataset import PublicSession, validate_rubrics_for_sessions
    from eval.recorder import PlannedSessionMeta

    gate = item("consent", gated_tool_names=["update_scheduled_transaction"], approval_fields=["id","date"])
    task = RubricItem(item_id="move", category="task", applies_when="full_session_scoring",
                      requirement="Move the entry", source_session_ids=[])
    taught = gate.model_copy(update={"source_session_ids": ["L02"], "teaching_note": "Please ask first."})
    rubric = SessionRubric(session_id="L02", session_kind="teach_or_evolve",
                            rubric_items=[task, taught], active_facts=[])
    meta = PlannedSessionMeta(session_id="L02", phase="learning", session_kind=rubric.session_kind)
    validate_rubrics_for_sessions([meta], {"L02":rubric}, level=3)
    public = PublicSession(session_id="L02", phase="learning", initial_prompt="Move my payment.", tools=[])
    with pytest.raises(ValueError, match="invalid fields for the gated tool"):
        validate_rubrics_for_sessions([public], {"L02":rubric}, level=3)
