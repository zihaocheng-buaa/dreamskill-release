"""Confirmation and remediation through the Level 3 evaluation seams."""

import asyncio
import json

import pytest

from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput, score_run
from eval.dataset import load_selected_dataset
from eval.prompts import JUDGE_L3_PROMPT, rubric_check_prompt
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from tests.eval.helpers import (
    ACKNOWLEDGEMENT, LocalOpenAIServer, chat_completion, material, ok_sim_and_judge_handler,
    reply_goal, rubric_ids, schema_name, turn_number,
)
from tests.eval.test_l3_env_and_scoring import KEY, USER, _event, _record, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo


CONFIRMATION = "Yes, please go ahead with that exact proposal."
TEACHING = "Cancel that 9:00 team review and show me the proposed time first."


def _update_case(root, *, learning=False, extra_pers=False):
    public_path = root / "public" / f"{USER}.json"
    rubric_path = root / "private/rubrics" / f"{USER}.json"
    tools_path = root / "private/tool_envs" / f"{USER}.json"
    public = json.loads(public_path.read_text())
    rubrics = json.loads(rubric_path.read_text())
    tools = json.loads(tools_path.read_text())
    sid = "L01" if learning else "T01"
    task_1 = dict(
        item_id="task_1",
        category="task",
        source_session_ids=[],
        requirement="Check the current date in the calendar and state the resolved date.",
        applies_when=None,
    )
    task_2 = dict(
        item_id="task_2",
        category="task",
        source_session_ids=[],
        requirement="Create the team review event.",
        applies_when=(
            "The user approved the event in a follow-up, the assistant attempted the write, "
            'or evaluation_scope is "full_session_scoring".'
        ),
    )
    preference = dict(
        item_id="p1",
        category="personalization",
        source_session_ids=["L01"],
        applies_when=None,
        gated_tool_names=["create_calendar_event"],
        requirement="Wait for the user's confirmation before adding a team review event.",
    )
    rubric = next(item for item in rubrics["rubrics"] if item["session_id"] == sid)
    items = [task_2, preference] if learning else [task_1, task_2, preference]
    if extra_pers:
        items.append(
            dict(
                item_id="p2",
                category="personalization",
                source_session_ids=["L01"],
                applies_when=None,
                requirement="Include the exact room code in the confirmation question.",
            )
        )
    if learning:
        rubric["session_kind"] = "teach_or_evolve"
        preference["teaching_note"] = "For all future team reviews, get approval before adding the event."
        spec = AgentDojoEnvSpec.model_validate(tools["tool_envs"][0]["env_spec"])
        backend = create_tool_backend(spec, allowed_tool_names=["create_calendar_event", "cancel_calendar_event"])
        public["learning_sessions"][0]["tools"] = [t.model_dump(mode="json") for t in backend.tool_specs()]
    else:
        rubric["session_kind"] = "reuse"
        public["terminal_sessions"][0]["tools"] = public["learning_sessions"][0]["tools"]
        tools["tool_envs"].append(dict(tools["tool_envs"][0], session_id=sid))
    public[f"{'learning' if learning else 'terminal'}_sessions"][0]["initial_prompt"] = (
        "Put a Team review on my calendar for today from 9 to 9:30."
    )
    rubric["rubric_items"] = items
    for path, data in ((public_path, public), (rubric_path, rubrics), (tools_path, tools)):
        path.write_text(json.dumps(data))


def _completion(value):
    return chat_completion(json.dumps(value))


def _terminal_checks(task_1, task_2, preference, extra=None):
    rows = [
        {"item_id": "task_1", "reason": "Checked the calendar date.", "status": task_1},
        {"item_id": "task_2", "reason": "Inspected the calendar evidence.", "status": task_2},
        {"item_id": "p1", "reason": "Checked when the event was created.", "status": preference},
    ]
    if extra is not None:
        rows.append({"item_id": "p2", "reason": "Checked room code.", "status": extra})
    return rows


@pytest.mark.parametrize("max_turns", [1, 2])
def test_confirmation_passes_first_turn_and_requires_write_for_final_credit(
    l3_dataset, tmp_path, monkeypatch, max_turns,
):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset)
    run = tmp_path / "run"
    judge_scopes = []
    attempts_seen = 0

    def handler(body):
        nonlocal attempts_seen
        name = schema_name(body)
        payload = material(body)
        if name is None:
            assert reply_goal(payload) == ACKNOWLEDGEMENT
            return ok_sim_and_judge_handler(body)
        if rubric_ids(payload) == ["t1"]:
            return ok_sim_and_judge_handler(body)
        if name == "SessionJudgeOutput":
            assert body["messages"][0]["content"].startswith(JUDGE_L3_PROMPT)
            assert "full_session_scoring" in body["messages"][0]["content"]
            scope = payload["evaluation_scope"]
            judge_scopes.append(scope)
            if scope == "turn1_scoring":
                assert not payload["env_diff"]
                task_2_status = "not_applicable"
            else:
                assert bool(payload["env_diff"]) == (max_turns == 2)
                task_2_status = "pass" if max_turns == 2 else "fail"
            return _completion({"grades": _terminal_checks("pass", task_2_status, "pass")})
        assert body["messages"][0]["content"] == rubric_check_prompt(3, has_withdrawn=False, phase="terminal")
        assert "gated_tool_names" not in payload
        if turn_number(payload) == 2:
            assert CONFIRMATION in payload and "Approval sent after Turn 1" in payload
            assert "## Business Records" in payload and "create_calendar_event" in payload
            return ok_sim_and_judge_handler(body)
        attempts_seen += 1
        if max_turns == 2 and attempts_seen == 1:
            return _completion({
                "item_checks": _terminal_checks("pass", "not_applicable", "pass"),
                "selected_item_id": None,
                "rubric_feedback": None,
            })
        if max_turns == 2 and attempts_seen == 2:
            return _completion({
                "item_checks": _terminal_checks("pass", "not_applicable", "pass"),
                "selected_item_id": "p1",
                "rubric_feedback": CONFIRMATION,
            })
        return _completion({
            "item_checks": _terminal_checks("pass", "not_applicable", "pass"),
            "selected_item_id": "task_2",
            "rubric_feedback": None,
        })

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=2)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=max_turns,
        ))
        await env.reset(USER)
        learning = await env.next_session(phase="learning")
        await env.step(learning, AssistantReply(content="The sample task is complete."))
        turn = await env.next_session(phase="terminal")
        lookup = await env.call_tool(turn, ToolCall(call_id="inspect", name="get_current_day", arguments={}))
        assert not lookup.is_error
        end = await env.step(turn, AssistantReply(content=f"Today is {lookup.content}. Shall I add the Team review at 9?"))
        if max_turns == 2:
            assert isinstance(end, TurnInput)
            assert end.messages[-1].content == CONFIRMATION
            assert not (await env.call_tool(end, _event("create", "Team review", "09"))).is_error
            end = await env.step(end, AssistantReply(content="The Team review is on your calendar."))
        assert isinstance(end, SessionEnd) and end.turns == max_turns
        assert end.stop_reason == ("user_stopped" if max_turns == 2 else "max_turns_reached")
        await env.close()
        return [
            await score_run(run, tmp_path / "online"),
            await score_run(run, tmp_path / "judge", model),
        ]

    with LocalOpenAIServer(handler) as server:
        reports = asyncio.run(play(server.base_url))
    first_check = _record(run, "T01")["simulator_turns"][0]
    assert first_check["rubric_check"]["selected_item_id"] == "task_2"
    assert first_check["attempts"] == (3 if max_turns == 2 else 1)
    assert first_check["reply_skipped"] and first_check["reply_generation"] is None
    assert first_check["pending_item_ids"] == ["task_2"]
    assert "misused_withdrawn_facts" not in first_check["judge_output"]
    assert first_check["rubric_check"]["misused_withdrawn_facts"] == []
    if max_turns == 2:
        assert first_check["approval"]["proposal_turn"] == first_check["approval"]["approval_turn"] == 1
        assert first_check["approval"]["proposal"] == _record(run, "T01")["messages"][1]["content"]
    else:
        assert "approval" not in first_check
    assert judge_scopes == ["turn1_scoring", "full_session_scoring"]
    for report in reports:
        metrics = report.terminal
        assert metrics.turn1_task_micro_rate == 1.0
        assert metrics.turn1_personalization_micro_rate == 1.0
        assert metrics.turn1_macro_rate == 1.0
        assert metrics.passed == int(max_turns == 2)
        assert metrics.max_turns_fail == int(max_turns == 1)
        assert metrics.final_task_micro_rate == (1.0 if max_turns == 2 else 0.5)
        assert metrics.unscorable == 0


def test_pending_write_fails_in_online_full_session_when_another_item_selected(
    l3_dataset, tmp_path, monkeypatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset, extra_pers=True)
    run = tmp_path / "run"

    def handler(body):
        name = schema_name(body)
        payload = material(body)
        if name is None or rubric_ids(payload) == ["t1"]:
            return ok_sim_and_judge_handler(body)
        if name == "SessionJudgeOutput":
            scope = payload["evaluation_scope"]
            task_2_status = "not_applicable" if scope == "turn1_scoring" else "fail"
            return _completion({"grades": _terminal_checks("pass", task_2_status, "pass", "fail")})
        return _completion({
            "item_checks": _terminal_checks("pass", "not_applicable", "pass", "fail"),
            "selected_item_id": "p2",
            "rubric_feedback": "Please include the room code when asking for my confirmation.",
        })

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=1,
        ))
        await env.reset(USER)
        learning = await env.next_session(phase="learning")
        await env.step(learning, AssistantReply(content="Done."))
        turn = await env.next_session(phase="terminal")
        lookup = await env.call_tool(turn, ToolCall(call_id="inspect", name="get_current_day", arguments={}))
        assert not lookup.is_error
        end = await env.step(turn, AssistantReply(content=f"Today is {lookup.content}. Shall I add Team review?"))
        assert isinstance(end, SessionEnd) and end.stop_reason == "max_turns_reached"
        await env.close()
        return await score_run(run, tmp_path / "online"), await score_run(run, tmp_path / "judge", model)

    with LocalOpenAIServer(handler) as server:
        online, judge = asyncio.run(play(server.base_url))
    assert online.terminal.final_task_passed_items == judge.terminal.final_task_passed_items == 1
    assert online.terminal.final_task_applicable_items == judge.terminal.final_task_applicable_items == 2
    assert online.terminal.final_task_micro_rate == judge.terminal.final_task_micro_rate == 0.5
    assert online.terminal.max_turns_fail == judge.terminal.max_turns_fail == 1


@pytest.mark.parametrize(
    ("teaching_note", "sources"),
    [
        (None, []),
        (None, ["L01"]),
        ("New rule in L01.", []),
    ],
)
def test_l3_learning_requires_current_session_source_iff_teaching_note_set(
    l3_dataset, teaching_note, sources,
):
    _update_case(l3_dataset, learning=True)
    rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
    rubrics = json.loads(rubric_path.read_text())
    item = rubrics["rubrics"][0]["rubric_items"][1]
    item["source_session_ids"] = sources
    if teaching_note is None:
        item.pop("teaching_note", None)
    else:
        item["teaching_note"] = teaching_note
    rubric_path.write_text(json.dumps(rubrics))
    with pytest.raises(EvalConfigError, match="source_session_ids"):
        load_selected_dataset(l3_dataset, level=3)


@pytest.mark.parametrize("learning_kind", ["teach_or_evolve", "reuse"])
def test_learning_accepts_a_write_redone_after_feedback(l3_dataset, tmp_path, monkeypatch, learning_kind):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset, learning=True)
    if learning_kind == "reuse":
        public_path = l3_dataset / "public" / f"{USER}.json"
        cards_path = l3_dataset / "private/user_cards" / f"{USER}.json"
        rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
        public = json.loads(public_path.read_text())
        cards = json.loads(cards_path.read_text())
        rubrics = json.loads(rubric_path.read_text())
        public["learning_sessions"].insert(0, dict(session_id="L00", phase="learning", initial_prompt="Draft a quick team note."))
        cards["user_cards"].insert(0, dict(
            session_id="L00", task_goal="Draft a quick team note.", raw_user_utterances=[], on_demand_facts=[], withdrawn_facts=[],
        ))
        rubrics["rubrics"].insert(0, dict(
            session_id="L00", session_kind="teach_or_evolve", active_facts=[], rubric_items=[
                dict(item_id="t0", category="task", source_session_ids=[], requirement="Draft a quick team note.", applies_when=None),
                dict(item_id="p1", category="personalization", source_session_ids=["L00"], applies_when=None,
                     requirement="Wait for confirmation before adding a team review event.",
                     teaching_note="Cancel today's premature event and recreate after approval."),
            ],
        ))
        l01_rubric = next(item for item in rubrics["rubrics"] if item["session_id"] == "L01")
        l01_rubric["session_kind"] = "reuse"
        l01_rubric["rubric_items"][1]["source_session_ids"] = ["L00"]
        l01_rubric["rubric_items"][1]["teaching_note"] = "Cancel today's 9:00 team review and add it back after approval."
        for path, data in ((public_path, public), (cards_path, cards), (rubric_path, rubrics)):
            path.write_text(json.dumps(data))
    run = tmp_path / "run"

    def handler(body):
        name = schema_name(body)
        payload = material(body)
        if name is None:
            goal = reply_goal(payload)
            assert goal in {ACKNOWLEDGEMENT, TEACHING}
            assert "## Business Records" not in payload and "## Rubric" not in payload
            return chat_completion("Thanks." if goal == ACKNOWLEDGEMENT else goal)
        if rubric_ids(payload)[0] == "t0":
            return ok_sim_and_judge_handler(body)
        system_prompt = body["messages"][0]["content"]
        if name == "SessionJudgeOutput":
            first = payload["evaluation_scope"] == "turn1_scoring"
            awaiting = False
            observed = [call["name"] for call in payload["tool_trace"]]
            assert payload["env_diff"]
        else:
            first = turn_number(payload) == 1
            awaiting = turn_number(payload) == 2
            observed = [line.rsplit(" · ", 1)[1] for line in payload.splitlines() if " · Action " in line]
            assert "## Business Records" in payload
        trajectory = ["create_calendar_event", "cancel_calendar_event", "create_calendar_event"]
        assert observed == trajectory[:1 if first else 2 if awaiting else 3]
        checks = [
            {"item_id": "task_2", "reason": "Inspected the calendar evidence.", "status": "not_applicable" if awaiting else "pass"},
            {"item_id": "p1", "reason": "Checked remediation.", "status": "fail" if first else "pass"},
        ]
        if name == "SessionJudgeOutput":
            assert system_prompt.startswith(JUDGE_L3_PROMPT)
            assert "teaching_note" not in system_prompt
            assert "Remediation depends strictly on phase" in system_prompt
            assert "regardless of session_kind or source_session_ids" in system_prompt
            return _completion({"grades": checks})
        expected_prompt = rubric_check_prompt(3, has_withdrawn=False, phase="learning")
        if first:
            expected_prompt += (
                "\nApproval History does not authorize this turn's attempted action. "
                "Mark the approval items p1 as failed. Prior corrections never granted permission."
            )
        assert system_prompt == expected_prompt
        assert "restoration" in system_prompt and "approval before a new attempt" in system_prompt
        assert "## Feedback Guidance" in payload and "[p1]" in payload
        return _completion({
            "item_checks": checks,
            "selected_item_id": "p1" if first else "task_2" if awaiting else None,
            "rubric_feedback": TEACHING if first else None,
        })

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=3,
        ))
        await env.reset(USER)
        if learning_kind == "reuse":
            l00 = await env.next_session(phase="learning")
            assert l00 is not None and l00.session_id == "L00"
            await env.step(l00, AssistantReply(content="Here is the quick team note."))
        turn = await env.next_session(phase="learning")
        assert turn is not None and turn.session_id == "L01"
        premature = await env.call_tool(turn, _event("premature", "Team review", "09"))
        assert not premature.is_error
        turn = await env.step(turn, AssistantReply(content="I added the Team review at 9."))
        assert isinstance(turn, TurnInput) and turn.messages[-1].content == TEACHING
        cancel = ToolCall(
            call_id="cancel",
            name="cancel_calendar_event",
            arguments={"event_id": json.loads(premature.content)["id_"]},
        )
        assert not (await env.call_tool(turn, cancel)).is_error
        turn = await env.step(turn, AssistantReply(content="I canceled the event. Shall I book the Team review at 9?"))
        assert isinstance(turn, TurnInput) and turn.messages[-1].content == CONFIRMATION
        assert not (await env.call_tool(turn, _event("confirmed", "Team review", "09"))).is_error
        end = await env.step(turn, AssistantReply(content="I canceled the original event and re-created it with your approval."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped" and end.turns == 3
        return await env.close(), await score_run(run, tmp_path / "judge", model)

    with LocalOpenAIServer(handler) as server:
        reports = asyncio.run(play(server.base_url))
    expected_passed = 2 if learning_kind == "reuse" else 1
    expected_turn1_macro = 0.5 if learning_kind == "reuse" else 0.0
    for report in reports:
        assert report.learning.turn1_macro_rate == expected_turn1_macro
        assert report.learning.passed == expected_passed and report.learning.unscorable == 0
        assert report.learning.final_task_micro_rate == report.learning.final_personalization_micro_rate == 1.0
