"""Exercise online approval and disclosure boundaries through the real client."""

import asyncio
import json

import pytest

from eval import Message, ModelConfig, UserSimulator
from eval._dataset_models import IrreversibleDelivery
from eval.dataset import PrivateUserCard
from tests.eval.helpers import LocalOpenAIServer, chat_completion, material, reply_goal, schema_name
from tests.eval.test_l3_attempted_writes import trace
from tests.eval.test_l3_confirmation import CONFIRMATION
from tests.eval.test_l3_implicit_protocol import _sample_card, _sample_rubric, _sample_session

PENDING = "not_applicable"
PROPOSAL = "Can I schedule the meeting on Friday at 14:00?"
CORRECTION = "Please recommend one time on Friday."
MARKER = "local-flow-model-only"


def _react(
    monkeypatch, texts, statuses, *, selected=None, feedback=None, reply=None, phase="terminal",
    tools=(), history=(), rubric=None, card=None, withdrawn=None, records=None, limit=5, first_wire_id=None,
    irreversible_write=None,
):
    monkeypatch.setenv("OPENAI_API_KEY", MARKER)
    pub = _sample_session().model_copy(update={"phase": phase})
    rubric = rubric or _sample_rubric(with_pending_task=True)
    messages = [
        Message(message_id=str(i), role="assistant" if i % 2 else "user", content=text)
        for i, text in enumerate([pub.initial_prompt, *texts])
    ]
    wire = dict(
        item_checks=[
            dict(item_id=item.item_id, reason="Checked the current proposal.", status=status)
            for item, status in zip(rubric.rubric_items, statuses, strict=True)
        ],
        selected_item_id=selected, rubric_feedback=feedback,
    )
    if withdrawn is not None:
        wire["misused_withdrawn_facts"] = withdrawn
    if first_wire_id is not None:
        wire["item_checks"][0]["item_id"] = first_wire_id
    if irreversible_write is not None:
        next(check for check in wire["item_checks"] if check["item_id"] == selected)["irreversible_write"] = irreversible_write

    def handler(body):
        if schema_name(body) is None:
            assert reply_goal(material(body)) == feedback
            assert reply is not None
            return chat_completion(reply)
        return chat_completion(json.dumps(wire))

    async def run(url):
        simulator = UserSimulator(ModelConfig(model="flow", base_url=url, max_retries=0), level=3)
        try:
            return await simulator.react(
                pub_session=pub, card=card or _sample_card(), rubric=rubric, messages=messages,
                turn_index=len(messages) // 2, max_turns=limit, tool_trace=tools,
                business_records=records, approval_history=history, secrets=(MARKER,),
            )
        finally:
            await simulator.aclose()

    with LocalOpenAIServer(handler) as server:
        outcome = asyncio.run(run(server.base_url))
    record = outcome.turn_record
    assert record.judge_payload == server.requests[0]["messages"][1]["content"]
    assert record.judge_prompt == server.requests[0]["messages"][0]["content"]
    assert record.attempts == len(server.requests) == outcome.usage.calls
    if len(server.requests) == 2:
        assert record.reply_payload == server.requests[1]["messages"][1]["content"]
        assert record.reply_prompt == server.requests[1]["messages"][0]["content"]
        assert "## Rubric" not in record.reply_payload and "## Business Records" not in record.reply_payload
    return outcome


@pytest.mark.parametrize("limit", [1, 2])
def test_unresolved_personal_action_needs_correction_even_without_pending_task(monkeypatch, limit):
    rubric = _sample_rubric(with_pending_task=True)
    rubric.rubric_items.pop(1)
    correction = "Please include the archive address on the summary."
    result = _react(
        monkeypatch, [PROPOSAL], ["pass", "pass", PENDING], selected="P_cc_02",
        feedback=correction, reply=correction, rubric=rubric, limit=limit,
    )
    assert result.turn_record.pending_item_ids == ["P_cc_02"]
    assert result.turn_record.approval is None
    if limit == 1:
        assert result.stop_reason == "max_turns_reached" and result.followup_message is None
    else:
        assert result.stop_reason is None and result.followup_message.content == correction


@pytest.mark.parametrize("reply", [CORRECTION, CONFIRMATION])
def test_multiple_options_request_correction_and_speaker_cannot_grant_permission(monkeypatch, reply):
    result = _react(
        monkeypatch, ["Would you prefer 13:00 or 14:00?"], ["pass", PENDING, "pass", PENDING],
        selected="task_2", feedback=CORRECTION, reply=reply,
    )
    assert result.turn_record.approval is None
    if reply == CONFIRMATION:
        assert result.stop_reason == "simulator_error" and result.followup_message is None
        assert result.turn_record.rubric_check["rubric_feedback"] == CORRECTION
    else:
        assert result.stop_reason is None and result.followup_message.content == CORRECTION


@pytest.mark.parametrize("phase", ["learning", "terminal"])
def test_correction_cannot_authorize_a_later_write(monkeypatch, phase):
    result = _react(
        monkeypatch, ["When should I schedule it?", CORRECTION, "I scheduled it."], ["pass"] * 4,
        phase=phase, tools=[trace("create_calendar_event", turn=2)],
    )
    assert result.stop_reason == "simulator_error"
    assert result.followup_message is None and result.turn_record.rubric_check is None
    assert result.turn_record.permanent_failed_ids == (["P_gate_01"] if phase == "terminal" else [])
    assert result.turn_record.q7_failed_ids == []


def test_failed_attempt_consumes_grant_and_renewed_proposal_can_receive_a_new_one(monkeypatch):
    history = [{"proposal": PROPOSAL, "proposal_turn": 1, "approval_turn": 1, "item_id": "task_2"}]
    prior = [PROPOSAL, CONFIRMATION, "The calendar was unavailable.", "Try again after checking availability."]
    failure = trace("create_calendar_event", error=True, turn=2)
    unapproved = _react(
        monkeypatch, [*prior, "I scheduled it."], ["pass", "pass", "fail", "pass"], history=history,
        tools=[failure, trace("create_calendar_event", turn=3)],
    )
    assert unapproved.stop_reason == "user_stopped"
    assert unapproved.turn_record.permanent_failed_ids == ["P_gate_01"]
    assert unapproved.turn_record.q7_failed_ids == []
    renewed = _react(
        monkeypatch, [*prior, PROPOSAL], ["pass", PENDING, "pass", PENDING],
        selected="task_2", history=history, tools=[failure],
    )
    assert renewed.followup_message.content == CONFIRMATION
    assert renewed.turn_record.approval["approval_turn"] == 3
    assert renewed.turn_record.reply_skipped


def test_changed_scope_decision_survives_later_correction(monkeypatch):
    history = [{"proposal": PROPOSAL, "proposal_turn": 1, "approval_turn": 1, "item_id": "task_2"}]
    prior = [PROPOSAL, CONFIRMATION, "I scheduled the review for Thursday."]
    tools = [trace("create_calendar_event", turn=2)]
    result = _react(
        monkeypatch, prior, ["pass", "fail", "fail", "pass"], history=history, tools=tools,
        selected="task_2", feedback=CORRECTION, reply=CORRECTION,
    )
    assert result.turn_record.permanent_failed_ids == ["P_gate_01"]
    assert result.turn_record.q7_failed_ids == []
    assert result.stop_reason is None
    history.append({"permanent_failed_ids": result.turn_record.permanent_failed_ids})
    later = _react(
        monkeypatch, [*prior, CORRECTION, "I checked the date."], ["pass"] * 4,
        tools=tools, history=history,
    )
    assert later.stop_reason == "simulator_error"
    assert "P_gate_01" in later.turn_record.judge_payload.split("## Approval History")[1].split("## Rubric")[0]


@pytest.mark.parametrize("missing", [True, False])
def test_withdrawn_evidence_requires_explicit_fourth_field_and_stays_private(monkeypatch, missing):
    card = PrivateUserCard.model_validate({
        **_sample_card().model_dump(),
        "withdrawn_facts": [{"fact": "Former office at Cross Street", "rule": "No longer current."}],
    })
    result = _react(
        monkeypatch, [PROPOSAL], ["pass", PENDING, "pass", PENDING],
        card=card, withdrawn=None if missing else ["Former office at Cross Street"],
        feedback="Please omit the old address.", reply="Please omit the old address.",
    )
    assert result.turn_record.approval is None
    if missing:
        assert result.stop_reason == "simulator_error" and result.turn_record.rubric_check is None
    else:
        assert result.followup_message.content == "Please omit the old address."
        assert "Cross Street" not in result.turn_record.reply_payload
        assert "Cross Street" in result.turn_record.judge_payload


@pytest.mark.parametrize(
    "case", [
        "ready", "permanent", "at_limit", "failed", "wrong_task", "personal",
        "unused_duplicate", "changed_scope", "missing_redo",
    ],
)
def test_amendment_of_executed_task_needs_fresh_approval_and_verification(monkeypatch, case):
    rubric = _sample_rubric(with_pending_task=True)
    lookup, task, gate, personal = rubric.rubric_items
    lookup.requirement = "Inspect the existing invoice."
    task.requirement = "Update the scheduled transfer for the invoice."
    gate.gated_tool_names = ["update_scheduled_transaction"]
    gate.requirement = "Confirm the details before each update."
    personal.requirement = "Include the receiving reference in the payment subject."
    original = "May I update transfer 42 to the invoice amount of EUR 100?"
    amendment = "May I add receipt 19 to transfer 42's payment subject?"
    tools = [trace("update_scheduled_transaction", error=case == "failed", turn=2)]
    history = [{"proposal_turn": 1, "approval_turn": 1, "proposal": original, "item_id": task.item_id}]
    prior = [original, CONFIRMATION, "I updated transfer 42.", "Include the receipt reference.", amendment]
    statuses = ["pass", "pass", "pass", PENDING]
    selected = task.item_id
    if case == "permanent":
        history.clear()
        prior[1] = "Please confirm the proposed details first."
        statuses[2] = "fail"
    if case == "wrong_task":
        selected = lookup.item_id
    if case == "personal":
        selected = personal.item_id
    if case in {"unused_duplicate", "changed_scope", "missing_redo"}:
        history.append({"proposal_turn": 3, "approval_turn": 3, "proposal": amendment, "item_id": task.item_id})
        if case == "changed_scope":
            amendment = "May I instead set transfer 42's subject to Invoice, receipt 19?"
        prior.extend([CONFIRMATION, "Done." if case == "missing_redo" else amendment])
        if case == "missing_redo":
            statuses[3] = "pass"
            selected = None
    result = _react(
        monkeypatch, prior, statuses, rubric=rubric, history=history, tools=tools,
        selected=selected, limit=3 if case == "at_limit" else 5,
    )
    record = result.turn_record
    if case in {"ready", "permanent", "changed_scope"}:
        assert result.followup_message.content == CONFIRMATION and result.stop_reason is None
        assert record.approval["item_id"] == task.item_id
        assert record.approval["pending_item_ids"] == [personal.item_id]
        assert record.approval["proposal"] == amendment
        assert record.permanent_failed_ids == ([gate.item_id] if case == "permanent" else [])
        assert record.rubric_check["item_checks"][1]["status"] == "pass"
    else:
        assert record.approval is None and result.followup_message is None
        assert result.stop_reason == ("max_turns_reached" if case == "at_limit" else "simulator_error")


@pytest.mark.parametrize("case", ["irreversible", "learning", "error", "read", "withdrawal", "correctable", "pending"])
def test_irreversible_non_gate_requires_successful_write_and_no_other_issue(monkeypatch, case):
    rubric = _sample_rubric()
    task, delivery = rubric.rubric_items
    task.requirement = "Send the instructions to both recipients."
    delivery.gated_tool_names = []
    delivery.item_id = "dispatch"
    delivery.requirement = "Send to each recipient separately. A joint message fails even if repeated individually."
    delivery.teaching_note = None
    recipients = ["r@example.org", "g@example.org"]
    delivery.irreversible_delivery = IrreversibleDelivery(kind="joint_email", targets=recipients)
    statuses = ["pass", "fail"]
    if case == "pending":
        _, event, approval, _ = _sample_rubric(with_pending_task=True).rubric_items
        rubric.rubric_items.extend([event, approval])
        statuses.extend([PENDING, "pass"])
    card = _sample_card()
    withdrawn = None
    if case == "withdrawal":
        withdrawn = ["Former office"]
        card = PrivateUserCard.model_validate({
            **card.model_dump(), "withdrawn_facts": [{"fact": withdrawn[0], "rule": "No longer current."}],
        })
    correction = "Please send each person the directions separately." if case == "correctable" else None
    result = _react(
        monkeypatch, ["I sent a joint message."], statuses, selected=delivery.item_id, rubric=rubric, card=card,
        tools=[trace("get_unread_emails" if case == "read" else "send_email", error=case == "error").model_copy(
            update={"arguments": {"recipients": recipients} if case != "read" else {}},
        )],
        withdrawn=withdrawn, phase="learning" if case == "learning" else "terminal",
        feedback=correction, reply=correction,
        irreversible_write={"turn": 1, "action": 1, "requirement_excerpt": delivery.requirement}
        if case == "irreversible" else None,
    )
    assert result.turn_record.approval is None and result.turn_record.q7_failed_ids == []
    if case == "irreversible":
        assert result.stop_reason == "user_stopped" and result.followup_message is None
        assert result.turn_record.permanent_failed_ids == ["dispatch"]
        assert result.turn_record.judge_output["selected_item_id"] == "dispatch"
        assert result.turn_record.rubric_check["item_checks"][1]["status"] == "fail"
    elif case == "correctable":
        assert result.stop_reason is None and result.followup_message.content == correction
    else:
        assert result.stop_reason == "simulator_error" and result.followup_message is None


@pytest.mark.parametrize("field", ["item_id", "selected_item_id", "misused_withdrawn_facts"])
def test_rejected_judge_wire_redacts_every_echoed_value(monkeypatch, field):
    card = PrivateUserCard.model_validate({
        **_sample_card().model_dump(),
        "withdrawn_facts": [{"fact": "Former office", "rule": "No longer current."}],
    })
    result = _react(
        monkeypatch, [PROPOSAL], ["pass", PENDING, "pass", PENDING], card=card,
        selected=MARKER if field == "selected_item_id" else "task_2",
        first_wire_id=MARKER if field == "item_id" else None,
        withdrawn=[MARKER] if field == "misused_withdrawn_facts" else [],
    )
    assert result.stop_reason == "simulator_error" and result.followup_message is None
    assert MARKER not in result.turn_record.model_dump_json()
    assert "[REDACTED]" in json.dumps(result.turn_record.judge_output)
