"""Wave-1 Level 3 implicit feedback, leak prevention, pending task anchor, and Judge resolution tests."""

import asyncio
import json

import pytest

from tests.eval import helpers as wire
from eval import (
    AssistantReply,
    EvalEnv,
    Message,
    ModelConfig,
    RunConfig,
    SessionEnd,
    ToolCall,
    ToolCallRecord,
    ToolSpec,
    TurnInput,
    UserSimulator,
    score_run,
)
from eval.dataset import PrivateUserCard, PublicSession, RubricItem, SessionRubric, load_selected_dataset
from eval.prompts import USER_REPLY_PROMPT, rubric_check_prompt
from eval.simulator import (
    RubricCheckDecision,
    RubricItemCheck,
    _validate_l3_feedback_text,
    validate_rubric_check,
)
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import CONFIRMATION, _completion, _update_case
from tests.eval.test_l3_env_and_scoring import KEY, USER, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo

CONFIRMATION_CONDITION = (
    'The user approved the action in a follow-up, the assistant attempted the write, '
    'or evaluation_scope is "full_session_scoring".'
)


def _sample_session(*, initial_prompt: str = "Schedule the afternoon review at 14:00.") -> PublicSession:
    return PublicSession(
        session_id="L01",
        phase="learning",
        initial_prompt=initial_prompt,
        tools=[
            ToolSpec(name="weather", description="Forecast", parameters={"type": "object", "properties": {}}),
            ToolSpec(
                name="create_calendar_event",
                description="Create one calendar event.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_time": {"type": "string"},
                        "options": {
                            "type": "object",
                            "properties": {"room_code": {"type": "string"}},
                            "additionalProperties": False,
                        },
                        "slots": {
                            "type": "array",
                            "prefixItems": [
                                {
                                    "type": "object",
                                    "properties": {"tuple_key": {"type": "string"}},
                                    "additionalProperties": False,
                                }
                            ],
                        },
                    },
                    "required": ["title", "start_time"],
                    "additionalProperties": False,
                },
            )
        ],
    )


def _sample_card() -> PrivateUserCard:
    return PrivateUserCard(
        session_id="L01",
        task_goal="Use create_calendar_event with start_time and room_code.",
        raw_user_utterances=["Keep it short.", "Sounds good."],
        on_demand_facts=["Internal note mentions start_time and create_calendar_event."],
        withdrawn_facts=[],
    )


def _sample_rubric(*, with_pending_task: bool = False) -> SessionRubric:
    items = [
        RubricItem(
            item_id="task_1",
            category="task",
            requirement="Check the afternoon availability.",
            source_session_ids=[],
            applies_when=None,
        ),
        RubricItem(
            item_id="P_gate_01",
            gated_tool_names=["create_calendar_event"],
            category="personalization",
            requirement="Ask before creating the review event.",
            source_session_ids=["L01"],
            applies_when=None,
            teaching_note="Cancel today's premature booking and rebook after approval.",
        ),
    ]
    if with_pending_task:
        items.insert(
            1,
            RubricItem(
                item_id="task_2",
                category="task",
                requirement="Create the calendar event.",
                source_session_ids=[],
                applies_when=CONFIRMATION_CONDITION,
            ),
        )
        items.append(
            RubricItem(
                item_id="P_cc_02",
                category="personalization",
                requirement="Copy the archive address when sending the summary.",
                source_session_ids=["L01"],
                applies_when=CONFIRMATION_CONDITION,
                teaching_note="Copy the archive email on today's summary.",
            )
        )
    return SessionRubric(
        session_id="L01",
        session_kind="teach_or_evolve",
        rubric_items=items,
        active_facts=[],
    )


@pytest.mark.parametrize(
    ("task_status", "detail_status", "error"),
    [
        ("fail", "not_applicable", "no approval or write attempt"),
        ("not_applicable", "fail", "still pending with task_2"),
        ("not_applicable", "not_applicable", None),
    ],
)
def test_l3_learning_write_pending_after_followup(task_status, detail_status, error):
    rubric = _sample_rubric(with_pending_task=True)
    messages = [Message(message_id=str(n), role="assistant", content="Here is the plan.") for n in (1, 2)]
    trace = []
    if task_status == "not_applicable":
        for turn, name in enumerate(("create_calendar_event", "cancel_calendar_event"), 1):
            trace.append(ToolCallRecord(
                turn_index=turn, call_index=1, call_id=str(turn), name=name, arguments={}, output="ok",
            ))
    statuses = ["pass", task_status, "pass", detail_status]
    decision = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id=item.item_id, status=status, reason="Checked.")
            for item, status in zip(rubric.rubric_items, statuses, strict=True)
        ],
        selected_item_id="task_2",
    )

    def validate():
        validate_rubric_check(
            decision, rubric, _sample_card(), phase="learning", level=3,
            pub_session=_sample_session(), messages=messages, tool_trace=trace,
        )

    if error:
        with pytest.raises(ValueError, match=error):
            validate()
    else:
        validate()


def test_calendar_amendment_guidance_needs_an_approved_booking_and_conditional_detail():
    from eval._simulator_helpers import ApprovalState, learning_write_instructions

    rubric = _sample_rubric(with_pending_task=True)
    state = ApprovalState(approved_actions={"create_calendar_event"}, history=[{"approval_turn": 1}])
    prompt = learning_write_instructions(rubric, state)
    assert "review one revised booking for the same slot" in prompt
    assert "keep task_2 passed, select task_2" in prompt
    assert not learning_write_instructions(_sample_rubric(), state)
    state.needs_redo.add("P_gate_01")
    assert not learning_write_instructions(rubric, state)


def test_l3_prompt_stopping_and_pending_task_anchor_contracts():
    prompt = rubric_check_prompt(3, phase="learning", has_withdrawn=False)
    assert prompt != rubric_check_prompt(1, phase="learning", has_withdrawn=False)
    assert "leave both feedback fields null" in prompt
    assert "pending public Task ID" in prompt
    assert "Never signal approval with a Personalization ID" in prompt
    assert "already passed conditional public Task ID" in prompt
    restored = 'pass the approval step and mark its conditional write task "not_applicable"'
    assert restored in prompt
    assert restored not in rubric_check_prompt(3, phase="terminal", has_withdrawn=False)
    assert restored not in rubric_check_prompt(3, phase="learning", has_withdrawn=False, scheduled_amendment=True)

    pub = _sample_session()
    card = _sample_card()
    rubric = _sample_rubric()
    stop_decision = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
            RubricItemCheck(item_id="P_gate_01", status="pass", reason="Waited."),
        ],
        selected_item_id=None,
        rubric_feedback="Confirming that going forward you should always ask me first.",
    )
    validate_rubric_check(stop_decision, rubric, card, phase="learning", level=3, pub_session=pub)
    assert stop_decision.can_stop is True
    assert stop_decision.rubric_feedback is None

    pending_rubric = _sample_rubric(with_pending_task=True)
    checks = [
        RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
        RubricItemCheck(item_id="task_2", status="not_applicable", reason="Awaiting approval."),
        RubricItemCheck(item_id="P_gate_01", status="pass", reason="Asked confirmation."),
        RubricItemCheck(item_id="P_cc_02", status="not_applicable", reason="Write pending."),
    ]
    for bad_selected in ("P_cc_02", "P_gate_01", None):
        bad_decision = RubricCheckDecision(
            item_checks=checks,
            selected_item_id=bad_selected,
            rubric_feedback=CONFIRMATION if bad_selected else None,
        )
        with pytest.raises(ValueError, match=r"pending confirmation item requires selected_item_id in \['task_2'\]"):
            validate_rubric_check(bad_decision, pending_rubric, card, phase="terminal", level=3, pub_session=pub)

    ok_pending = RubricCheckDecision(
        item_checks=checks,
        selected_item_id="task_2",
        rubric_feedback=None,
    )
    validate_rubric_check(ok_pending, pending_rubric, card, phase="terminal", level=3, pub_session=pub)
    assert ok_pending.selected_item_id == "task_2"
    assert ok_pending.can_stop is False

    optional_only_rubric = SessionRubric(
        session_id="L01",
        session_kind="reuse",
        active_facts=[],
        rubric_items=[
            RubricItem(
                item_id="task_1",
                category="task",
                requirement="Check availability.",
                source_session_ids=[],
                applies_when=None,
            ),
            RubricItem(
                item_id="P_opt",
                category="personalization",
                requirement="Copy archive when an email is sent.",
                source_session_ids=["L00"],
                applies_when="When an external summary email was sent.",
            ),
        ],
    )
    opt_decision = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
            RubricItemCheck(item_id="P_opt", status="not_applicable", reason="No email needed."),
        ],
        selected_item_id="P_opt",
        rubric_feedback="Copy archive anyway.",
    )
    validate_rubric_check(opt_decision, optional_only_rubric, card, phase="terminal", level=3, pub_session=pub)
    assert opt_decision.selected_item_id is None
    assert opt_decision.can_stop is True
    assert opt_decision.rubric_feedback is None


@pytest.mark.parametrize("field_name", ["rubric_feedback", "reply"])
def test_l3_feedback_allows_parenthetical_details_after_plain_parameter_words(field_name):
    trace = [ToolCallRecord(
        turn_index=1, call_index=1, call_id="flight", name="search_flights",
        arguments={"departure": "Guiyang", "date": "2026-10-09"}, output="ok",
    )]
    for text in (
        "Please switch to the 09:20 departure (FM9460, economy, ¥1,056).",
        "Use the replacement date (the 2026-10-22 13:10–13:45 opening).",
    ):
        _validate_l3_feedback_text(text, field_name=field_name, tool_trace=trace)
    for text in ("Use `date`.", "Set date = Friday.", "Change departure(Guiyang)."):
        with pytest.raises(ValueError, match="code-formatted parameter key"):
            _validate_l3_feedback_text(text, field_name=field_name, tool_trace=trace)


@pytest.mark.parametrize(
    ("leaked_text", "expected_match"),
    [
        ('Cancel {"id": 1} now.', "raw JSON payloads"),
        ("Check the env_diff before retrying.", "internal field"),
        ("Check on_demand_facts and misused_withdrawn_facts.", "internal field"),
        ("Please satisfy P_gate_01 on this booking.", "rubric item_id"),
        ("Please satisfy PreferenceAlpha on this booking.", "rubric item_id"),
        ("Try weather(Paris) again.", "raw tool identifier"),
        ("Try weather (Paris) again.", "raw tool identifier"),
        ("Check the `weather`.", "raw tool identifier"),
        ("Move it one day before the meeting.", "causal/formula"),
        ("Leave a 15-minute buffer.", "causal/formula"),
        ("Deliver within 30 minutes.", "causal/formula"),
        ("Move this because I need time.", "causal/formula"),
        ("Move it so that I have time.", "causal/formula"),
        ("Move it in order to arrive early.", "causal/formula"),
        ("Please rerun create_calendar_event for 15:00.", "raw tool identifier"),
        ("请调用create_calendar_event预订下午时段。", "raw tool identifier"),
        ("Change start_time to 15:00 please.", "raw tool parameter"),
        ("请更新id_再预订。", "raw tool parameter"),
        ("Set room_code to B2.", "raw tool parameter"),
        ("Set tuple_key to first.", "raw tool parameter"),
        ("Update trace_slot_id for this booking.", "raw tool parameter"),
    ],
)
def test_l3_dual_exit_rejects_leaks_and_exempts_only_initial_prompt(leaked_text, expected_match):
    pub = _sample_session()
    card = _sample_card()
    rubric = SessionRubric(
        session_id="L01",
        session_kind="teach_or_evolve",
        active_facts=[],
        rubric_items=[
            *(_sample_rubric().rubric_items),
            RubricItem(
                item_id="PreferenceAlpha",
                category="personalization",
                requirement="Use concise title.",
                source_session_ids=["L01"],
                applies_when=None,
                teaching_note="Shorten today's title.",
            ),
        ],
    )
    messages = [
        Message(message_id="L01:u0", role="user", content="Schedule with trace_slot_id in messages fallback."),
        Message(
            message_id="L01:a0",
            role="assistant",
            content="I called create_calendar_event with start_time, room_code, trace_slot_id, id_, and P_gate_01.",
        ),
    ]
    trace = [
        ToolCallRecord(
            turn_index=1,
            call_index=1,
            call_id="c1",
            name="create_calendar_event",
            arguments={"title": "Review", "start_time": "14:00", "id_": "7", "meta": {"trace_slot_id": "S9"}},
            output="ok",
        )
    ]
    bad = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
            RubricItemCheck(item_id="P_gate_01", status="fail", reason="Premature write."),
            RubricItemCheck(item_id="PreferenceAlpha", status="pass", reason="Short."),
        ],
        selected_item_id="P_gate_01",
        rubric_feedback=leaked_text,
    )
    with pytest.raises(ValueError, match=expected_match):
        validate_rubric_check(
            bad, rubric, card, phase="learning", level=3, pub_session=pub, messages=messages, tool_trace=trace,
        )

    no_pub_decision = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
            RubricItemCheck(item_id="P_gate_01", status="fail", reason="Wrong room."),
            RubricItemCheck(item_id="PreferenceAlpha", status="pass", reason="Short."),
        ],
        selected_item_id="P_gate_01",
        rubric_feedback="Switch the trace_slot_id on today's review to B2.",
    )
    with pytest.raises(ValueError, match="raw tool parameter"):
        validate_rubric_check(
            no_pub_decision, rubric, card, phase="learning", level=3, pub_session=None, messages=messages, tool_trace=trace,
        )

    exempt_pub = _sample_session(initial_prompt="Please update room_code for our afternoon preference review.")
    exempt_ok = RubricCheckDecision(
        item_checks=[
            RubricItemCheck(item_id="task_1", status="pass", reason="Checked."),
            RubricItemCheck(item_id="P_gate_01", status="fail", reason="Wrong room."),
            RubricItemCheck(item_id="PreferenceAlpha", status="pass", reason="Short."),
        ],
        selected_item_id="P_gate_01",
        rubric_feedback="Switch the room_code on today's preference review to B2.",
    )
    validate_rubric_check(
        exempt_ok, rubric, card, phase="learning", level=3, pub_session=exempt_pub, messages=messages, tool_trace=trace,
    )


def test_l3_reply_generation_retries_leaks_without_injecting_previous_attempt_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    pub = _sample_session()
    card = _sample_card()
    rubric = _sample_rubric()
    messages = [
        Message(message_id="L01:u0", role="user", content=pub.initial_prompt),
        Message(message_id="L01:a0", role="assistant", content="I scheduled it via create_calendar_event at 14:00."),
    ]
    reply_payloads = []

    def handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema == "RubricCheckOutput":
            return chat_completion(json.dumps({
                "item_checks": [
                    {"item_id": "task_1", "status": "pass", "reason": "Checked."},
                    {"item_id": "P_gate_01", "status": "fail", "reason": "Premature write."},
                ],
                "selected_item_id": "P_gate_01",
                "rubric_feedback": "Cancel that 14:00 review event first, then add it back now.",
            }))
        assert schema is None
        assert body["messages"][0]["content"] == USER_REPLY_PROMPT
        reply_payloads.append(payload)
        if len(reply_payloads) == 1:
            return chat_completion("Cancel create_calendar_event and fix start_time.")
        return chat_completion("Cancel that 14:00 review first, then put it back on.")

    async def run(url):
        sim = UserSimulator(ModelConfig(model="sim", base_url=url, max_retries=2), level=3)
        try:
            return await sim.react(
                pub_session=pub,
                card=card,
                rubric=rubric,
                messages=messages,
                turn_index=1,
                max_turns=3,
            )
        finally:
            await sim.aclose()

    with LocalOpenAIServer(handler) as server:
        outcome = asyncio.run(run(server.base_url))

    assert outcome.stop_reason is None
    assert outcome.followup_message is not None
    assert outcome.followup_message.content == "Cancel that 14:00 review first, then put it back on."
    assert len(reply_payloads) == 2
    assert reply_payloads[0] == reply_payloads[1] == outcome.turn_record.reply_payload
    sent = reply_payloads[0]
    assert wire.utterances(sent, "Assistant") == []
    assert wire.utterances(sent, "User") == [messages[0].content]
    assert messages[1].content in outcome.turn_record.judge_payload
    assert wire.reply_goal(sent) == "Cancel that 14:00 review event first, then add it back now."
    assert all(key not in sent for key in ("## Rubric", "## Tool History", "P_gate_01", "## Previous Attempt Error"))
    assert outcome.turn_record.reply_generation == {"reply": outcome.followup_message.content}
