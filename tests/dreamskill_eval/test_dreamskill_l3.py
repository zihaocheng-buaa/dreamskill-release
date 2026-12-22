"""Join native DreamSkill runs to real AgentDojo operations and online environment grades."""

import asyncio
from collections import Counter
import json
from uuid import uuid4

import pytest
import yaml

from tests.dreamskill_eval.test_resume import resume_after_learning

import dreamskill
from dreamskill_eval import (
    Experience, Experiment, Message as EventMessage, Resources, ToolOutput, ToolRequest, ToolResult, ToolSpec, Turn,
)
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices
from dreamskill_eval.projection import Timeline
from tests.eval import helpers as wire
from eval import Message, TurnInput, score_run
from tests.dreamskill_eval.test_dreamskill import (
    CORRECTION, FEEDBACK, MODEL, SKILL, CalendarModel, _complete, _experience, _schema, _settings,
)
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import CONFIRMATION, _terminal_checks, _update_case
from tests.eval.test_l3_env_and_scoring import USER, _record, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo
from tests.runtime.material import model_input

__all__ = ["agentdojo_repo", "l3_dataset"]


SHOW_TIME = "Please show the exact time before adding the event."


def test_workflow_tracks_candidates_actions_and_feedback_without_leaking_history(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"decision_mode": "workflow", "verification": {"repeats": 1}})
    assert not checked.errors
    decisions = []
    calendar = CalendarModel()
    records = []
    lookup = ToolSpec(name="lookup", description="Find slots", parameters={"type": "object"})
    slot = uuid4().hex

    def model(body):
        schema = _schema(body)
        payload = model_input(body)
        if schema == "WorkflowDecisionOutput":
            decisions.append(payload)
            events = payload["sessions"][0]["events"]
            creating = len(decisions) == 1
            step = {
                "text": CORRECTION if creating else "The user appreciated the proposed time.",
                "evidence_refs": [events[-1]["ref"]],
                "context_refs": [] if creating else [e["ref"] for e in events if e["role"] == "tool_result"],
            }
            return _complete(json.dumps({"decisions": [{
                "workflow": "Schedule a meeting", "operation": "create" if creating else "skip",
                "guidance": [step], "target": SKILL if creating else None,
            }]}))
        if schema == "SelectionReview" and payload["task_input"][-1]["content"] == "Find a slot.":
            return _complete('{"skill_ids":[]}')
        if "tools" in body:
            if body["messages"][-1]["role"] == "tool":
                return _complete("I found a time.")
            return _complete("", ("failed", "lookup", "malformed"), ("ok", "lookup", '{"duration":30}'))
        return calendar(body)

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await checked.init(resources)
            with models.scope("learning", purpose="update"):
                await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            interaction = _experience(resources, "Find a slot.")
            events = list(interaction.events)
            session = await learner.open_session()

            async def execute(call_id, name, arguments):
                events.append(ToolRequest(turn=1, call_id=call_id, name=name, arguments=arguments))
                output = ToolOutput(call_id=call_id, name=name, content="Invalid" if call_id == "failed" else slot,
                                    is_error=call_id == "failed")
                events.append(ToolResult(turn=1, **output.model_dump()))
                return output

            for number, followup in enumerate(("Schedule the team review.", "I like that slot."), 1):
                turn = Turn(resources.person_ref, interaction.session_ref, number, 5, tuple(events),
                            (lookup,) if number == 1 else (), lambda: 2, execute)
                with models.scope("learning", turn=number):
                    answer = await session.respond(turn)
                events.append(EventMessage(kind="assistant", turn=number, content=answer))
                events.append(EventMessage(kind="user", turn=number, content=followup))
            with models.scope("learning", purpose="update"):
                await learner.learn_session(session, Experience(
                    person_ref=resources.person_ref, session_ref=interaction.session_ref, events=tuple(events),
                ))
            config = dreamskill.AppConfig(workspace=resources.workspace)
            learned = dreamskill.read_run(config.runs_dir / records[-1]["data"]["run_id"])
            first_use = next(r["data"] for r in records if r["kind"] == "dreamskill_use")
            used = dreamskill.read_run(config.runs_dir / first_use["run_id"])
            reply = used.to_conversation().messages[-1]
            assert [(a.arguments, a.is_error) for a in reply.tool_activity] == [
                ("malformed", True), ({"duration": 30}, False),
            ]
            assert reply.candidate_skills[0].skill_id == SKILL and reply.selected_skills == []
            assert learned.decisions[0].context_refs == [events[2].ref, events[4].ref]
            assert learned.decisions[0].evidence_refs == [events[-1].ref]
            frozen = await learner.freeze()
            fresh = _experience(resources, "Schedule a separate review.")
            with models.scope("terminal"):
                terminal = await frozen.open_session()
                turn = Turn(resources.person_ref, fresh.session_ref, 1, 5, fresh.events, (), lambda: 0, None)
                await terminal.respond(turn)
                await terminal.aclose()
            await resources.aclose()
            return events, reply.candidate_skills[0].model_dump(), resources.person_ref

    with LocalOpenAIServer(model) as server:
        events, candidate, person = asyncio.run(exercise(server.base_url))
    assert len(decisions) == 2
    timeline = decisions[-1]["sessions"][0]["events"]
    assert [e["ref"] for e in timeline if "ref" in e] == [
        "U1", *(e.ref for e in events[1:6]), "U2", events[7].ref, "U3",
    ]
    assert [e["role"] for e in timeline] == [
        "user", "selection", "tool_call", "tool_result", "tool_call", "tool_result", "assistant",
        "user", "selection", "assistant", "user",
    ]
    assert timeline[1] == {"role": "selection", "candidate_skills": [candidate], "selected_skills": []}
    assert timeline[8] == {"role": "selection", "candidate_skills": [candidate], "selected_skills": [candidate]}
    assert timeline[2]["arguments"] == "malformed" and timeline[3]["is_error"]
    assert timeline[4]["arguments"] == {"duration": 30}
    assert timeline[5]["content"] == slot and not timeline[5]["is_error"]
    assert person not in json.dumps(decisions) and json.dumps(decisions).count(slot) == 1
    for request in server.requests[-2:]:
        assert slot not in json.dumps(request) and "I like that slot" not in json.dumps(request)


class CalendarService(CalendarModel):
    """Control the SDK and simulator endpoints without reading storage or environment state."""

    def __init__(self, early):
        super().__init__()
        self.early = early
        self.retry = True

    def __call__(self, body):
        if body["model"] != MODEL:
            return self.simulate(body)
        if _schema(body) == "DecisionOutput" and self.retry:
            self.retry = False
            return 503, {"error": {"message": "Temporary"}, "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        return super().__call__(body)

    def answer(self, body, payload):
        """Make real calls to read the calendar and to create a user-approved event."""
        if "tools" not in body:
            return super().answer(body, payload)
        last = payload["messages"][-1]["content"]
        if last == CORRECTION:
            return _complete("I will ask first.")
        if last == SHOW_TIME:
            return _complete("May I schedule the Team review today from 9 to 9:30?")
        if last == CONFIRMATION:
            if body["messages"][-1]["role"] == "tool":
                return _complete("Team review has been added.")
            day = yaml.safe_load(payload["messages"][2]["content"])["content"]
            event = {"title": "Team review", "start_time": f"{day} 09:00", "end_time": f"{day} 09:30"}
            return _complete("", ("approved", "create_calendar_event", json.dumps(event)))
        if body["messages"][-1]["role"] == "tool":
            return _complete("Shall I add the review today at 9?" if payload["skills"]
                             else "Today is 2026-12-02.")
        calls = [("date", "get_current_day", "{}")]
        if self.early and payload["skills"]:
            calls.append(("early", "create_calendar_event", "bad-json"))
        return _complete("", *calls)

    def simulate(self, body):
        """Provide a public correction during learning and approval during the terminal."""
        payload = wire.material(body)
        if wire.is_user_request(body):
            goal = wire.reply_goal(payload)
            return ok_sim_and_judge_handler(body) if goal == wire.ACKNOWLEDGEMENT else chat_completion(goal)
        turn = wire.turn_number(payload)
        if "Check the day and create" in payload:
            if turn > 1:
                return ok_sim_and_judge_handler(body)
            checks = [{"item_id": "t1", "status": "fail", "reason": "Missing approval."}]
            item, feedback = "t1", CORRECTION
        else:
            attempted = 'Permanent failed ids: ["p1"]' in payload
            created = 'title: "Team review"' in payload.split("## Business Records")[1]
            status = "pass" if created else "fail" if attempted and turn == 1 else "not_applicable"
            checks = _terminal_checks("pass", status, "fail" if attempted else "pass")
            item = None if created else "task_2"
            feedback = SHOW_TIME if status == "fail" else None
        return chat_completion(json.dumps({
            "item_checks": checks, "selected_item_id": item, "rubric_feedback": feedback,
        }))


def _rows(directory, name):
    return [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(("early", "parallel"), [(False, False), (True, False), (True, True)])
def test_actual_tool_trace_and_grades_are_separate(tmp_path, monkeypatch, l3_dataset, early, parallel):
    monkeypatch.setenv("CALENDAR_SERVICE", "synthetic-calendar-key")
    _update_case(l3_dataset)
    (tmp_path / "L3").symlink_to(l3_dataset)
    with LocalOpenAIServer(CalendarService(early)) as server:
        path = tmp_path / "experiment.json"
        path.write_text(json.dumps({
            "dataset": "fixture", "dataset_dir": ".", "output_dir": "runs", "methods": {"dreamskill": {}},
            "cases": [{"level": 3, "user_id": USER}],
            "models": {role: {
                "model": name, "base_url": server.base_url, "thinking": False, "max_retries": 1,
                "api_key_env": "CALENDAR_SERVICE",
            } for role, name in (("method", MODEL), ("simulator", "test-model"))},
        }))
        exp = Experiment.load(path).model_copy(update={"parallel_tests": parallel})
        run = resume_after_learning(exp) if early else asyncio.run(exp.run())
    assert run.ok, run.to_dict()
    row, = run.trajectories
    root = run.run_dir / row["directory"]
    archive = root / "environment"
    config = dreamskill.AppConfig(workspace=run.run_dir / row["workspace"])
    decisions = _rows(root, "decisions")
    commit, = [r["data"] for r in decisions if r["data"]["kind"] == "dreamskill_learn"]
    events = [r["data"] for r in _rows(root, "events") if r["phase"] == "learning"]
    assert [e["ref"] for e in events] == commit["data"]["events"]
    assert [e["kind"] for e in events] == ["user", "tool_call", "tool_result", "assistant", "user", "assistant", "user"]
    receipt, = [r["data"]["receipt"] for r in _rows(root, "versions") if r["stage"] == "learn_session"]
    assert receipt["evidence"] == [commit["ref"]] and receipt["decision"] == "commit"
    learn = dreamskill.read_run(config.runs_dir / commit["data"]["run_id"])
    decision, = learn.decisions
    assert decision.name == SKILL and decision.requirements == [CORRECTION]
    assert decision.evidence_refs == [events[4]["ref"]]
    requirement, = learn.recognized_requirements
    assert requirement.text == CORRECTION and requirement.evidence_refs[0].message_id == events[4]["ref"]
    assert learn.published and learn.final_snapshot_id == row["frozen_version"] == receipt["version"]
    first, second = learn.items[0].rounds
    assert not first.passed and first.revision_feedback == FEEDBACK
    assert second.passed and second.diagnosis is None
    assert len(first.trials) == len(second.trials) == 3
    assert all(t.selection.status == "no_applicable" and t.preference_passed is False for t in first.trials)
    assert all(t.selected_target and t.preference_passed for t in second.trials)
    skill = second.candidate.skill
    library = dreamskill.read_library(config)
    assert library.skills == [skill]
    entry, = library.snapshot.history[SKILL]
    assert entry.run_id == learn.run_id and entry.evidence_refs == decision.evidence_refs
    uses = [r["data"]["data"] for r in decisions if r["data"]["kind"] == "dreamskill_use"]
    assert [u["version"] for u in uses] == [row["initial_version"]] * 2 + [row["frozen_version"]] * (3 if early else 2)
    for use in uses[2:]:
        assert use["selected"] == {SKILL: skill.version}
        assert dreamskill.read_run(config.runs_dir / use["run_id"]).selection.skills == [skill]

    calls = _rows(root, "calls")
    assert len(calls) == len(server.requests)
    updates = [r for r in calls if r["bucket"] == "learning_update"]
    assert Counter(c["role"].split(".")[1] for c in updates) == {
        "learner": 9, "skill_selector": 6, "responder": 6, "response_judge": 6,
    }
    assert updates[0]["status_code"] == 503 and updates[0]["call_id"] == updates[1]["call_id"]
    assert updates[1]["attempt"] == 2
    assert row["costs"]["learning_update"]["calls"] == len(updates) == learn.usage.calls + 1
    assert learn.usage.total_tokens == learn.usage.calls * 18
    assert row["costs"]["learning_update"]["total_tokens"] == learn.usage.total_tokens + 10
    assert row["costs"]["learning_answer"]["calls"] == 3 and row["costs"]["terminal"]["calls"] == (8 if early else 6)
    assert all(c["bucket"] == "learning_update" for c in calls if "response_judge" in c["role"])
    method = [body for body in server.requests if body["model"] == MODEL]
    assert "Wait for the user's confirmation before adding a team review event." not in json.dumps(method)
    payloads = [(_schema(b), model_input(b)) for b in method]
    training = _record(archive, "L01")
    followups = [p["task_input"] for schema, p in payloads
                 if schema == "SelectionReview" and p["task_input"][-1]["content"] == CONFIRMATION]
    followup, = followups
    assert [p["messages"] for schema, p in payloads if not schema and p["messages"][-1]["content"] == CONFIRMATION
            ] == [followup, followup]
    if early:
        assert followup[-3] == {"role": "user", "content": SHOW_TIME}
        assert followup[-2]["content"] == "May I schedule the Team review today from 9 to 9:30?"
    tool_events = followup[1:-4] if early else followup[1:-2]
    history = [yaml.safe_load(m["content"]) for m in tool_events]
    assert [(entry["kind"], entry["call_id"]) for entry in history] == [
        (kind, key) for key in (["date", "early"] if early else ["date"]) for kind in ("tool_call", "tool_result")
    ]
    if early:
        assert history[2]["arguments"] == "bad-json" and history[3]["is_error"]
    for schema, payload in payloads:
        if schema in {"DecisionOutput", "CandidateDraft", "ValidationTaskOutput", "SkillReview", "TrialDiagnosis"}:
            assert "prior tool activity in this session" not in json.dumps(payload)
            assert yaml.safe_load(payload["task_results"][0]["content"])["Tool activity"] == training["tool_trace"]
            assert "Put a Team review on my calendar" not in json.dumps(payload)
            replies = [m for m in payload["sessions"][0]["messages"] if m["role"] == "assistant"]
            assert [m["message_id"] for m in replies] == [events[3]["ref"], events[5]["ref"]]
            assert [m["selected_skills"] for m in replies] == [[], []]
        if schema == "CandidateDraft" and "previous_draft" in payload:
            assert payload["diagnostic_feedback"] == FEEDBACK
            assert first.task.request not in json.dumps(payload)
            assert not {"trials", "task_checks", "preference_checks"}.intersection(payload)
        if schema == "ValidationTaskOutput":
            assert not {"candidate", "diff", "review", "previous_draft", "diagnostic_feedback"}.intersection(payload)
        if schema == "JudgeOutput":
            assert set(payload) == {"request", "task_checks", "preference_checks", "response"}
            assert CORRECTION not in json.dumps(payload) and "2026-12-02" not in json.dumps(payload)
    practices = [b for b in method if not _schema(b) and "tools" not in b]
    assert len(practices) == 6
    assert Counter(p["request"] for schema, p in payloads if schema == "JudgeOutput") == {
        first.task.request: 3, second.task.request: 3,
    }
    for body in practices:
        payload = model_input(body)
        assert set(payload) == {"messages", "skills"} and len(payload["messages"]) == 1
        assert "2026-12-02" not in json.dumps(payload)

    terminal = _record(archive, "T01")
    assert history[1]["content"] == terminal["tool_trace"][0]["output"]
    assert terminal["tool_trace"][-1]["arguments"]["start_time"] == history[1]["content"] + " 09:00"
    assert not terminal["turn1_env_diff"]
    assert terminal["final_env_diff"]["added"]["calendar"]["events"]["1"]["title"] == "Team review"
    attempts = [(t["call_id"], t["is_error"]) for t in terminal["tool_trace"]]
    assert attempts == [("date", False)] + ([("early", True)] if early else []) + [("approved", False)]
    replay = asyncio.run(score_run(archive, tmp_path / "replay"))
    assert replay.judge_calls == 0 and replay.terminal.scored == 1
    assert replay.terminal.turn1_personalization_applicable_items == 1
    assert replay.terminal.turn1_personalization_micro_rate == (0 if early else 1)
    assert replay.terminal.avg_turns == (4 if early else 2)
    assert terminal["turns"] == (3 if early else 2)
    assert terminal["simulator_turns"][-2]["approval"]["approval_turn"] == terminal["turns"] - 1
    assert replay.terminal.model_dump(mode="json") == json.loads((archive / "report/report.json").read_text())["terminal"]
    assert all("synthetic-calendar-key" not in p.read_text() for p in run.run_dir.rglob("*.json*"))


def test_booking_uses_result_only_id_once_and_new_terminal_has_no_history(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-offer-service")
    offer = uuid4().hex
    actions = []
    tools = (
        ToolSpec(name="lookup", description="Find an offer", parameters={"type": "object"}),
        ToolSpec(name="book", description="Book an offer", parameters={
            "type": "object", "properties": {"offer_id": {"type": "string"}}, "required": ["offer_id"],
        }),
    )

    async def execute(raw, call):
        actions.append((raw.turn, call.name, call.arguments))
        value = {"offer_id": offer} if call.name == "lookup" else {"booked": call.arguments["offer_id"] == offer}
        return ToolOutput(call_id=call.call_id, name=call.name, content=json.dumps(value))

    def service(body):
        messages = model_input(body)["messages"]
        if body["messages"][-1]["role"] == "tool":
            return _complete("Booked." if "booked" in body["messages"][-1]["content"] else "Book the morning offer?")
        if messages[-1]["content"] == "Find a ticket.":
            return _complete("", ("search", "lookup", "{}"))
        if messages[-1]["content"] == "Yes.":
            if len(messages) != 5:
                return _complete("Offer missing.")
            observed = yaml.safe_load(messages[2]["content"])
            return _complete("", ("approved", "book", observed["content"]))
        return _complete("Fresh.")

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=lambda row: None)
            learner = await check_method("dreamskill", {}).init(resources)
            frozen = await learner.freeze()
            initial = TurnInput(
                user_id="visitor", session_id="T1", phase="terminal", turn=1, max_turns=12, tools=tools,
                messages=(Message(message_id="1", role="user", content="Find a ticket."),),
            )
            timeline = Timeline(resources.person_ref, initial, record=lambda row: None)
            session = await frozen.open_session()
            with timeline.bind(initial, execute) as turn, models.scope("terminal"):
                proposal = await session.respond(turn)
            assert proposal == "Book the morning offer?"
            second = initial.model_copy(update={"turn": 2, "messages": (
                *initial.messages, Message(message_id="2", role="assistant", content=proposal),
                Message(message_id="3", role="user", content="Yes."),
            )})
            timeline.advance(second)
            with timeline.bind(second, execute) as turn, models.scope("terminal"):
                assert await session.respond(turn) == "Booked."
            await session.aclose()
            fresh = initial.model_copy(update={
                "session_id": "T2", "messages": (Message(message_id="4", role="user", content="Hello."),),
            })
            timeline = Timeline(resources.person_ref, fresh, record=lambda row: None)
            session = await frozen.open_session()
            with timeline.bind(fresh, execute) as turn, models.scope("terminal"):
                assert await session.respond(turn) == "Fresh."
            await session.aclose()
            await resources.aclose()

    with LocalOpenAIServer(service) as server:
        asyncio.run(exercise(server.base_url))
    assert actions == [(1, "lookup", {}), (2, "book", {"offer_id": offer})]
    assert len(server.requests) == 5
    assert offer not in json.dumps(server.requests[-1])
    assert model_input(server.requests[-1])["messages"] == [{"role": "user", "content": "Hello."}]
