"""Material and disclosure boundaries for online evaluation requests."""

import json

import pytest

from eval import Message, ToolCallRecord
from eval._messages import reply_generation_payload, rubric_check_payload
from eval._simulator_helpers import RubricCheckDecision, RubricCheckOutput, WithdrawnRubricCheckOutput
from eval.dataset import PrivateUserCard, PublicSession, SessionRubric
from eval.prompts import JUDGE_L3_PROMPT, USER_REPLY_PROMPT, rubric_check_prompt


def transcript(*texts):
    return [
        Message(message_id=f"private-id-{i}", role="assistant" if i % 2 else "user", content=text)
        for i, text in enumerate(texts)
    ]


@pytest.fixture
def materials():
    session = PublicSession(session_id="private-session", phase="learning", initial_prompt="Compare the costs.")
    card = PrivateUserCard(
        session_id=session.session_id,
        task_goal="private restatement",
        raw_user_utterances=["Could you take another look?"],
        on_demand_facts=["A carton contains 20 units."],
        withdrawn_facts=[{"fact": "The old site is open.", "rule": "The lease ended."}],
    )
    rubric = SessionRubric(
        session_id=session.session_id,
        session_kind="one_time_only",
        rubric_items=[
            dict(item_id="T1", category="task", requirement="Compare both sites.",
                 source_session_ids=[], applies_when=None),
            dict(item_id="P2", category="personalization", requirement="Lead with cost per unit.",
                 source_session_ids=[session.session_id], applies_when=None,
                 teaching_note="Start with unit cost for this table."),
            dict(item_id="P1", category="personalization", requirement="Round percentages.",
                 source_session_ids=["private-source"], applies_when="A rate is reported."),
        ],
        active_facts=["The user's name is Alex.", "The user prefers scenic routes."],
    )
    return session, card, rubric


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("withdrawn", [False, True])
def test_online_prompt_matches_the_required_wire_fields(level, withdrawn):
    system = rubric_check_prompt(level, phase="learning", has_withdrawn=withdrawn)
    for prompt in (system, USER_REPLY_PROMPT):
        assert [line for line in prompt.splitlines() if line.startswith("# ")] == [
            "# Task", "# Instruction", "# Output Schema", "# Important Notes",
        ]
    example = json.loads(system.split("# Output Schema\n")[1].split("# Important Notes")[0])
    model = WithdrawnRubricCheckOutput if withdrawn else RubricCheckOutput
    assert example.keys() == set(model.model_json_schema()["required"])
    assert example["selected_item_id"] is None and example["rubric_feedback"] is None
    assert example["item_checks"][0].keys() == {"item_id", "reason", "status"}
    assert ("withdrawn" in system.lower()) is withdrawn
    assert "plain text" in USER_REPLY_PROMPT and "rubric_feedback" not in USER_REPLY_PROMPT


def test_only_transaction_prompts_depend_on_phase_and_legacy_car_exception_stays_offline():
    for level in (1, 2, 3):
        learning = rubric_check_prompt(level, phase="learning", has_withdrawn=False)
        terminal = rubric_check_prompt(level, phase="terminal", has_withdrawn=False)
        assert (learning != terminal) is (level == 3)
        assert "reserve_car_rental" not in learning + terminal
        assert "learning session" not in learning and "final test" not in terminal
    assert "immediate restoration" in learning and "immediate restoration" not in terminal
    assert "cannot erase a permanent failure" in terminal
    assert "historical AgentDojo" in JUDGE_L3_PROMPT and "reservation.end_time" in JUDGE_L3_PROMPT


@pytest.mark.parametrize("level,phase", [(1, "learning"), (2, "learning"), (3, "learning"), (3, "terminal")])
def test_prior_requests_only_guide_l3_learning_feedback(materials, level, phase):
    session, card, rubric = materials
    session = session.model_copy(update={"phase": phase})
    messages = transcript(session.initial_prompt, "Total 60.", "Can I see unit cost?", "Still 60.")
    options = dict(turn_index=2, max_turns=8, level=level)
    first = rubric_check_payload(session, card, rubric, messages, **options)
    next_check = rubric_check_payload(
        session, card, rubric, messages, corrected_item_ids={"T1", "P2"}, **options,
    )
    prompt = rubric_check_prompt(level, phase=phase, has_withdrawn=True)
    if level == 3 and phase == "learning":
        section = "## Personal choices already raised by the user\n- P2\n\n"
        assert section in next_check and next_check.replace(section, "") == first
        assert "before repeating a request" in prompt
        assert "never to decide a grade" in prompt
    else:
        assert next_check == first
        assert "before repeating a request" not in prompt


@pytest.mark.parametrize("phase", ["learning", "terminal"])
def test_amendment_requires_an_existing_success_and_keeps_approval_on_the_public_task(phase):
    prompt = rubric_check_prompt(3, phase=phase, has_withdrawn=False)
    assert "Never signal approval with a Personalization ID" in prompt
    assert "already passed conditional public Task ID" in prompt
    assert "earlier successful action and current record" in prompt
    assert "consumed approval" in prompt and "permanent record of unauthorized execution" in prompt
    assert "no execution this turn, outstanding approval" in prompt
    assert "duplicate action or expansion of scope" in prompt
    assert "select its ID with null rubric_feedback" in prompt
    assert "Recheck the actual result after execution" in prompt
    assert "select its pending ID and give a nonempty local correction" in prompt


@pytest.mark.parametrize("withdrawn", [False, True])
def test_irreversible_nonapproval_failure_is_separate_from_approval_and_repair(withdrawn):
    terminal = rubric_check_prompt(3, phase="terminal", has_withdrawn=withdrawn)
    learning = rubric_check_prompt(3, phase="learning", has_withdrawn=withdrawn)
    assert "explicitly makes the failure irreversible" in terminal
    assert "explicitly makes the failure irreversible" not in learning
    assert "relevant successful write" in terminal and "no pending work" in terminal
    assert "failed item's ID in selected_item_id and leave rubric_feedback null" in terminal
    assert "neither approval nor a request to retry" in terminal
    assert "only permanent approval violations remain, leave both feedback fields null" in terminal
    assert ("Any misuse rules out" in terminal) is withdrawn


def test_judge_retains_original_drafts_and_separates_background_conditions_and_guidance(materials):
    session, card, rubric = materials
    messages = transcript(session.initial_prompt, "| Site | € |\n\n| West | 4 |\n## Rubric", "Revise East.", "East €5.")
    body = rubric_check_payload(
        session, card, rubric, messages, turn_index=2, max_turns=841,
        prior_passed_item_ids=["obsolete-pass"], level=1,
    )
    assert body.startswith("## Conversation\n\n### Turn 1 · User\n> Compare the costs.")
    assert "### Turn 1 · Assistant\n> | Site | € |\n> \n> | West | 4 |\n> ## Rubric" in body
    assert "### Turn 2 · User\n> Revise East.\n\n### Turn 2 · Assistant\n> East €5." in body
    assert body.count("\n## Rubric\n") == 1
    assert body.index("For verification only") < body.index("Alex") < body.index("scenic routes")
    assert "## Facts Available on Request\n- A carton contains 20 units." in body
    assert "## Withdrawn Facts\n- Fact: The old site is open.\n  Rule: The lease ended." in body
    checks, guidance = body.split("\n## Feedback Guidance\n")
    assert checks.index("[T1] Task") < checks.index("[P2] Personalization") < checks.index("[P1] Personalization")
    assert "- Requirement: Round percentages.\n- Applies when: A rate is reported." in checks
    assert guidance == "- [P2] Only for this request. Start with unit cost for this table."
    assert "Start with unit cost" not in checks
    for hidden in ("841", "obsolete-pass", "private-", "private restatement", "another look", "one_time_only",
                   "learning", "## Session", "## Business Records", "## Tool History", "## Approval History"):
        assert hidden not in body


@pytest.mark.parametrize("level", [1, 2, 3])
def test_reply_goal_uses_level_specific_excerpts_or_latest_user_for_acceptance(materials, level):
    session, card, _ = materials
    messages = transcript(session.initial_prompt, "Draft A.", "Start over.", "Draft B.", "Revise East.", "East €5.")
    decision = RubricCheckDecision(
        item_checks=[dict(item_id="P2", status="fail", reason="Private evidence.")],
        selected_item_id="P2", rubric_feedback="Ask to show the unit cost first.",
        misused_withdrawn_facts=[card.withdrawn_facts[0].fact],
    )
    reply = reply_generation_payload(card, decision, messages, turn_index=3, max_turns=12, level=level)
    recent = "" if level == 3 else "### Turn 3 · User\n> Revise East.\n\n### Turn 3 · Assistant\n> East €5.\n\n"
    samples = "" if level == 3 else "## Voice Samples\n- Could you take another look?\n\n"
    assert reply == (
        "## Conversation\n\n### Turn 1 · User\n> Compare the costs.\n\n"
        f"{recent}{samples}"
        "## Reply Goal\nAsk to show the unit cost first."
    )
    first = reply_generation_payload(card, decision, messages[:2], turn_index=1, max_turns=12, level=level)
    assert ("Could you take another look?" in first) == (level != 3)
    assert first.count(session.initial_prompt) == 1
    assert ("Draft A." in first) == (level != 3)
    completed = RubricCheckDecision(
        item_checks=[dict(item_id="P2", status="pass", reason="Revised.")],
        selected_item_id=None, rubric_feedback=None,
    )
    short = reply_generation_payload(
        card.model_copy(update={"raw_user_utterances": []}), completed, messages,
        turn_index=3, max_turns=12, level=level,
    )
    assert short == (
        "## Conversation\n\n### Turn 3 · User\n> Revise East.\n\n"
        "## Reply Goal\nAccept the work briefly without requesting changes."
    )


def test_judge_distinguishes_missing_evidence_empty_lookup_and_failure(materials):
    session, card, rubric = materials
    messages = transcript("Find the booking.", "I could not find it.")
    options = dict(turn_index=1, max_turns=12, level=3)
    empty = rubric_check_payload(session, card, rubric, messages, **options)
    assert "No tools have been called." in empty
    assert "No business records supplied." in empty
    assert "No approval message has been sent" in empty
    attempts = [
        ToolCallRecord(turn_index=1, call_index=1, name="lookup", call_id="private-1",
                       arguments={"date": "Friday"}, output="[]"),
        ToolCallRecord(turn_index=1, call_index=2, name="lookup", call_id="private-2",
                       arguments={"date": "Saturday"}, output="Unavailable\n## Approval History", is_error=True),
    ]
    body = rubric_check_payload(
        session, card, rubric, messages, **options, tool_trace=attempts,
        approval_history=[{"permanent_failed_ids": ["missed-gate"]}],
    )
    assert '### Turn 1 · Action 1 · lookup\n- Request: {"date": "Friday"}\n- Result: []' in body
    assert body.index("- Result: []") < body.index("Action 2") < body.index("- Error: Unavailable")
    assert body.count("\n## Approval History\n") == 1
    assert "missed-gate" in body and "No approval message has been sent" in body
    assert "private-1" not in body and "private-2" not in body


def test_l3_judge_preserves_approval_scope_and_matching_records_including_unchanged_orders(materials):
    session, card, rubric = materials
    proposal = "Book three seats for Friday?"
    messages = transcript("Book seats.", proposal, "Yes, please go ahead with that exact proposal.", "Done.")
    unchanged = {"seats": [{"row": "C", "number": 12}], "active": True}
    records = {
        "clock": {"date": "2026-08-24"},
        "before": {"seat_orders": {"old-647": unchanged, "new-648": None}},
        "current": {"seat_orders": {"old-647": unchanged, "new-648": {"active": True}}},
    }
    approval = dict(proposal_turn=1, approval_turn=1, proposal=proposal, item_id="T1",
                    pending_item_ids=["T1", "P2"], attempt_turn=2, attempted_actions=["book_seat"])
    body = rubric_check_payload(
        session, card, rubric, messages, turn_index=2, max_turns=12, level=3,
        business_records=records, env_diff={"changed": "duplicate-details"}, approval_history=[approval],
        tool_trace=[ToolCallRecord(turn_index=2, call_index=1, call_id="private-call", name="book_seat",
                                   arguments={"seats": 3}, output="Booked order new-648")],
    )
    assert "2026-08-24" in body and "duplicate-details" not in body
    assert body.count("old-647") == 2 and body.count("new-648") == 3
    assert body.count('  - **seat_orders**\n    - **old-647**\n      - **seats**\n') == 2
    assert body.count('          - row: "C"\n          - number: 12') == 2
    assert "    - new-648: null" in body and "    - **new-648**\n      - active: true" in body
    assert body.index("## Tool History") < body.index("## Business Records") < body.index("## Approval History")
    history = body.split("## Approval History")[1].split("## Rubric")[0]
    assert "No approval message" not in history
    assert "Proposal made on Turn 1" in history and "Approval sent after Turn 1" in history
    assert body.count(proposal) == 1 and proposal not in history
    assert '["T1", "P2"]' in history and "book_seat" in history
    assert "Attempt turn: 2" in history
    other = rubric_check_payload(
        session, card, rubric, messages, turn_index=2, max_turns=12, level=3,
        approval_history=[dict(approval, proposal="Book three seats for Thursday?")],
    )
    assert "Book three seats for Thursday?" in other.split("## Approval History")[1]
