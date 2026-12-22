"""Exercise native selection, validation, publication and use through the metered SDK."""

import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

import dreamskill
from dreamskill_eval import Experience, Message, Resources, ToolRequest, ToolResult, Turn
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.eval.helpers import LocalOpenAIServer, chat_completion
from tests.integration.learning_cases import create, decisions, edit, grade, review, selection, skip, task
from tests.runtime.material import model_input

CORRECTION = "Ask for approval before adding any team review to my calendar."
REPLACEMENT = "Drop approval for team reviews and their reminders. Use a tentative hold for reviews."
REMINDER_RULE = "Apply the same approval rule to team review reminders."
NOTES_RULE = "List action owners in meeting notes."
REQUEST = "Schedule the team review for tomorrow at 10."
NOTES_REQUEST = "Summarize our meeting. Kai will file the report."
UNRELATED = "What day follows Friday?"
SKILL = "team-reviews"
REMINDERS = "review-reminders"
NOTES = "meeting-notes"
MODEL = "calendar-model"
FEEDBACK = "Broaden the description to include team reviews that the user did not label as recurring."


def _schema(body):
    if body.get("tool_choice") == "required":
        return body["tools"][0]["function"]["name"]
    return body.get("response_format", {}).get("json_schema", {}).get("name")


def _complete(text, *calls):
    response = chat_completion(text, model=MODEL, finish_reason="tool_calls" if calls else "stop")
    if calls:
        response["choices"][0]["message"]["tool_calls"] = [
            {"type": "function", "id": key, "function": {"name": name, "arguments": arguments}}
            for key, name, arguments in calls
        ]
    return response


class CalendarModel:
    """Return only external model responses. All learning and storage run in DreamSkill."""

    def __init__(self, *, reject=False):
        self.reject = reject
        self.practice = {}

    def __call__(self, body):
        schema = _schema(body)
        payload = model_input(body)
        if not schema:
            return self.answer(body, payload)
        output = self.structured(schema, payload)
        text = json.dumps(output)
        if body.get("tool_choice") == "required":
            return _complete("", ("structured", schema, text))
        return _complete(text)

    def structured(self, schema, payload):
        """Generate domain objects and cite only actual public message IDs."""
        if schema == "DecisionOutput":
            session, = payload["sessions"]
            instruction = next(m for m in session["messages"] if m["role"] == "user"
                               and (CORRECTION in m["content"] or m["content"] == REPLACEMENT))
            ref = instruction["message_id"]
            if instruction["content"] == REPLACEMENT:
                return decisions(edit(SKILL, ref) | {"requirements": [REPLACEMENT], "reason": REPLACEMENT})
            rules = [(SKILL, CORRECTION)]
            if REMINDER_RULE in instruction["content"]:
                rules.extend([(REMINDERS, REMINDER_RULE), (NOTES, NOTES_RULE)])
            return decisions(*(create(name, ref) | {"requirements": [rule], "reason": rule} for name, rule in rules))
        if schema == "SingleEditAudit":
            return {"withdrawals": [
                {"name": SKILL, "requirement": REPLACEMENT, "retire": False},
                {"name": REMINDERS, "requirement": "Remove reminder approval.", "retire": True},
            ]}
        if schema == "CandidateDraft":
            decision = payload["decision"]
            revised = "previous_draft" in payload
            if decision["operation"] == "edit":
                rule = "Get approval before placing a tentative hold." if revised else "Ask before adding a hold."
                return {"description": "Schedule team reviews.", "content": f"## Holds\n- {rule}"}
            if decision["name"] == NOTES:
                return {"description": "Write meeting notes.", "content": f"## Actions\n- {NOTES_RULE}"}
            if decision["name"] == REMINDERS:
                return {"description": "Add reminders for team reviews.",
                        "content": "## Reminders\n- Request approval before adding a review reminder."}
            scope = "Schedule recurring team reviews."
            if revised:
                scope = "Schedule weekly team reviews." if self.reject else "Schedule team reviews."
            return {"description": scope, "content": f"## Scheduling\n- {CORRECTION}"}
        if schema == "SkillReview":
            if payload["decision"]["operation"] == "edit":
                return review() | {"issues": ["The hold still requires the approval that the user withdrew."]}
            return review()
        if schema == "ValidationTaskOutput":
            target = payload["decision"]["name"]
            revised = "previous_request" in payload
            if target == NOTES:
                request = "Draft minutes from our meeting. Alex will send the proposal."
                check = "Identify Alex as the owner."
            elif target == REMINDERS:
                request = "Set a reminder an hour before tomorrow's team review."
                check = "Ask for approval before adding the reminder."
            else:
                request = ("Arrange a budget team review next Monday at 2." if revised
                           else "Schedule a design team review next Friday at noon.")
                check = "Ask for approval before adding the review."
            self.practice[request] = [] if target == SKILL and (not revised or self.reject) else [target]
            return task(request) | {"task_checks": ["Respond to the requested action."], "preference_checks": [check]}
        if schema == "SelectionReview":
            text = payload["task_input"][-1]["content"]
            if text in self.practice:
                return selection(self.practice[text])
            if text == UNRELATED:
                return selection([])
            target = NOTES if text == NOTES_REQUEST else SKILL
            return selection([e["skill_id"] for e in payload["skill_catalog"] if e["name"] == target])
        if schema == "TrialDiagnosis":
            return {"diagnosis": "The description wrongly limits which reviews qualify.",
                    "candidate_sound": False, "revision_feedback": FEEDBACK}
        assert schema == "JudgeOutput"
        output = grade()
        fulfilled, preference = output["criterion_results"]
        fulfilled["reason"] = "The response addresses the request."
        preference.update(score=int(payload["response"] != "I'll proceed now."), reason=payload["response"])
        return output

    def answer(self, body, payload):
        """Respond to the submitted exercise or live request using the received skills."""
        text = payload["messages"][-1]["content"]
        if text in self.practice:
            if self.practice[text] == [NOTES]:
                return _complete("Alex will send the proposal.")
            return _complete("Should I proceed?" if payload["skills"] else "I'll proceed now.")
        if text == UNRELATED:
            return _complete("Saturday.")
        if text == NOTES_REQUEST and payload["skills"]:
            return _complete("Owner: Kai. Action: File the report.")
        return _complete("Please confirm." if payload["skills"] else "Ready.")


def _settings(url):
    return ModelSettings(
        model=MODEL, base_url=url, api_key_env="TEST_CALENDAR_MODEL", thinking=False, max_retries=0,
        temperature=1.0, max_completion_tokens=8192,
    )


def _experience(resources, content):
    return Experience(
        person_ref=resources.person_ref, session_ref=uuid4().hex,
        events=(Message(kind="user", content=content, turn=1),),
    )


@pytest.mark.parametrize("mode", ["joint_history", "joint_history_compare"])
def test_joint_history_restores_only_the_confirmed_snapshot_and_keeps_session_results(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"decision_mode": mode})
    assert not checked.errors
    records = []

    def model(body):
        if _schema(body) == "DecisionOutput":
            return _complete(json.dumps(decisions(skip())))
        return _complete("Ready.")

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            original = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await checked.init(original)
            with models.scope("learning", purpose="update"):
                first = await learner.learn_session(await learner.open_session(), _experience(original, "Reports OLD"))
                state = learner.checkpoint()
                later = await learner.learn_session(await learner.open_session(), _experience(original, "Reports LATER"))
            assert first.decision == "commit" and later.version != first.version
            resources = Resources(
                models.method, workspace_root=tmp_path, record=records.append, person_ref=original.person_ref,
            )
            restored = await checked.init(resources)
            restored.restore(state, original.workspace)
            assert restored.version == first.version
            experience = _experience(resources, "Reports")
            events = experience.events + (
                ToolRequest(turn=1, name="preview", call_id="preview-1", arguments={}),
                ToolResult(turn=1, name="preview", call_id="preview-1", content="Rendered draft", is_error=False),
                Message(kind="assistant", turn=1, content="Draft ready."),
                Message(kind="user", turn=1, content="Thanks."),
            )
            with models.scope("learning", purpose="update"):
                receipt = await restored.learn_session(
                    await restored.open_session(), experience.model_copy(update={"events": events}),
                )
            saved = dreamskill.read_run(resources.workspace / "runs" / records[-1]["data"]["run_id"])
            assert saved.effective_config.decision_mode == mode and saved.initial_snapshot_id == first.version
            frozen = await restored.freeze()
            assert receipt.version == frozen.version
            final = _experience(resources, "Reports")
            with models.scope("terminal"):
                session = await frozen.open_session()
                turn = Turn(resources.person_ref, final.session_ref, 1, 5, final.events, (), lambda: 0, None)
                assert await session.respond(turn) == "Ready."
                await session.aclose()
            await original.aclose()
            await resources.aclose()

    with LocalOpenAIServer(model) as server:
        asyncio.run(exercise(server.base_url))
    assert [_schema(body) for body in server.requests] == ["DecisionOutput"] * 3 + [None]
    payload = model_input(server.requests[2])
    assert payload["episodes"] == {"E1.1": "user: Reports OLD"}
    assert "LATER" not in str(payload)
    assert yaml.safe_load(payload["task_results"][0]["content"])["Tool activity"][0]["output"] == "Rendered draft"
    assert "Draft ready." in str(payload["sessions"]) and "tool_activity" not in str(payload)
    assert "Reports OLD" not in str(server.requests[-1]) and "Rendered draft" not in str(server.requests[-1])


def test_split_decision_meters_both_calls_for_empty_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"decision_mode": "split"})
    assert not checked.errors
    records = []

    def model(body):
        if _schema(body) == "PreferenceOutput":
            return _complete(json.dumps({"preferences": []}))
        assert _schema(body) == "DecisionOutput"
        assert model_input(body) == {"preferences": [], "skills": []}
        return _complete(json.dumps(decisions(skip())))

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await checked.init(resources)
            with models.scope("learning", purpose="update"):
                receipt = await learner.learn_session(await learner.open_session(), _experience(resources, "Thanks!"))
            assert receipt.decision == "unchanged" and records[-1]["data"]["status"] == "completed"
            assert [r["role"] for r in models.records] == [
                "decision.learner.recognize_preferences", "decision.learner.decide",
            ]
            await resources.aclose()

    with LocalOpenAIServer(model) as server:
        asyncio.run(exercise(server.base_url))


@pytest.mark.parametrize("failed_schema", ["ValidationTaskOutput", "DecisionOutput"])
def test_invalid_update_retains_confirmed_library_and_records_failure(tmp_path, monkeypatch, failed_schema):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"max_repair_attempts": 1})
    records = []
    calendar = CalendarModel()
    invalid = True

    def model(body):
        if invalid and _schema(body) == failed_schema:
            return _complete("{}")
        return calendar(body)

    async def exercise(url):
        nonlocal invalid
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            config = dreamskill.AppConfig(workspace=resources.workspace)
            learner = await checked.init(resources)
            original = dreamskill.read_library(config)
            with models.scope("learning", purpose="update"):
                receipt = await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            evidence = records[-1]["data"]
            assert receipt.decision == "unchanged" and evidence["published"] is False
            if failed_schema == "DecisionOutput":
                assert evidence["status"] == "failed" and evidence["stage"] == "decision"
                assert evidence["error_kind"] == "repair_exhausted" and "repair_exhausted" in receipt.reason
                role = "decision.learner.decide"
            else:
                assert evidence["status"] == "completed_with_errors"
                assert evidence["items"][0]["error"]["kind"] == "repair_exhausted"
                assert "rejected invalid outputs 1" in receipt.reason
                role = "verification.learner.generate_validation_tasks"
            assert learner.version == receipt.version == original.snapshot.snapshot_id
            assert dreamskill.read_library(config) == original
            assert sum(r["role"] == role for r in models.records) == 2
            invalid = False
            with models.scope("learning", purpose="update"):
                fresh = await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            assert fresh.decision == "commit" and fresh.version != receipt.version
            assert (await learner.freeze()).version == fresh.version
            await resources.aclose()

    with LocalOpenAIServer(model) as server:
        asyncio.run(exercise(server.base_url))


def test_direct_generation_publishes_first_draft_for_terminal_use(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    for invalid in ("false", 0, None):
        assert check_method("dreamskill", {"verification": {"enabled": invalid}}).errors
    checked = check_method("dreamskill", {"decision_mode": "joint_history", "verification": {"enabled": False}})
    assert not checked.errors
    records = []

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await checked.init(resources)
            with models.scope("learning", purpose="update"):
                receipt = await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            learned = dreamskill.read_run(resources.workspace / "runs" / records[-1]["data"]["run_id"])
            assert learned.effective_config.verification.enabled is False
            assert learned.episodes_changed and receipt.decision == "commit"
            first, = learned.items[0].rounds
            assert first.passed is None and first.candidate.skill.description == "Schedule recurring team reviews."
            frozen = await learner.freeze()
            assert frozen.version == receipt.version == learned.final_snapshot_id
            user = _experience(resources, REQUEST)
            with models.scope("terminal"):
                session = await frozen.open_session()
                turn = Turn(resources.person_ref, user.session_ref, 1, 5, user.events, (), lambda: 0, None)
                assert await session.respond(turn) == "Please confirm."
                await session.aclose()
            assert records[-1]["data"]["selected"] == {SKILL: first.candidate.skill.version}
            assert [r["role"] for r in models.records] == [
                "decision.learner.decide", "drafting.learner.draft", "use.skill_selector.select", "use.responder.respond",
            ]
            await resources.aclose()

    with LocalOpenAIServer(CalendarModel()) as server:
        asyncio.run(exercise(server.base_url))


@pytest.mark.parametrize("reject,mode", [(False, "native"), (True, "tool")])
def test_publication_or_rejection_and_freeze(tmp_path, monkeypatch, reject, mode):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"output_mode": mode, "verification": {"enabled": True, "concurrency": 1}})
    assert not checked.errors
    assert check_method("dreamskill", {"verification": {"max_candidate_rounds": 3}}).errors
    records = []

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            config = dreamskill.AppConfig(workspace=resources.workspace)
            learner = await checked.init(resources)
            original = dreamskill.read_library(config)
            with models.scope("learning", purpose="update"):
                receipt = await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            assert receipt.evidence == (records[-1]["ref"],)
            learned = dreamskill.read_run(config.runs_dir / records[-1]["data"]["run_id"])
            first, second = learned.items[0].rounds
            assert not first.passed and first.diagnosis.revision_feedback == FEEDBACK
            assert first.task.request != second.task.request
            assert len(first.trials) == len(second.trials) == 3
            accepted = not reject
            for attempt in first.trials:
                assert attempt.status == "scored" and attempt.selected_target is False and attempt.preference_passed is False
            for attempt in second.trials:
                assert attempt.status == "scored"
                assert attempt.selected_target is accepted and attempt.preference_passed is accepted
            assert second.passed is accepted
            formal = dreamskill.read_library(config)
            assert dreamskill.read_library(config, snapshot_id=original.snapshot.snapshot_id) == original
            assert formal.snapshot.snapshot_id == receipt.version == learned.final_snapshot_id
            if reject:
                assert second.diagnosis.candidate_sound is False
                assert receipt.decision == "unchanged" and formal == original
                assert learned.items[0].status == "kept" and learned.published is False
            else:
                assert second.diagnosis is None
                assert receipt.decision == "commit" and learned.published
                assert formal.snapshot.skills[SKILL] == second.candidate.skill.version
                source, = formal.snapshot.history[SKILL]
                assert source.run_id == learned.run_id and source.reason == CORRECTION
                assert source.evidence_refs == learned.decisions[0].evidence_refs

            frozen = await learner.freeze()
            assert frozen.version == receipt.version
            with pytest.raises(RuntimeError, match="active library"):
                await learner.learn_session(await learner.open_session(), _experience(resources, CORRECTION))
            for prompt in ("Schedule a separate review.", REQUEST):
                experience = _experience(resources, prompt)
                turn = Turn(resources.person_ref, experience.session_ref, 1, 5, experience.events, (), lambda: 0, None)
                with models.scope("terminal"):
                    session = await frozen.open_session()
                    answer = await session.respond(turn)
                    await session.aclose()
                use = dreamskill.read_run(config.runs_dir / records[-1]["data"]["run_id"])
                assert use.snapshot_id == frozen.version
                assert [message.content for message in use.input_messages] == [prompt]
                assert use.selection.skills == ([] if reject else [second.candidate.skill])
                assert answer == ("Ready." if reject else "Please confirm.")
                assert dreamskill.read_library(config) == formal
            await resources.aclose()
            return models.records

    with LocalOpenAIServer(CalendarModel(reject=reject)) as server:
        journal = asyncio.run(exercise(server.base_url))
    assert Counter(r["request"]["sha256"] for r in journal) == Counter(
        sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for body in server.requests
    )
    assert all(b["model"] == MODEL and b["thinking"] == {"type": "disabled"} for b in server.requests)
    assert all(b["temperature"] == 1.0 and b["max_tokens"] == 8192 for b in server.requests)
    assert all(r["status"] == "succeeded" for r in journal)
    assert any(r["role"] == "verification.learner.diagnose" for r in journal)
    if mode == "tool":
        assert all(b["tools"][0]["function"]["strict"] for b in server.requests if _schema(b))
    source, = [r["data"] for r in records if r["kind"] == "dreamskill_init"]
    package = Path(dreamskill.__file__).parent
    digest = sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    assert source["source_sha256"]["dreamskill"] == digest.hexdigest()


def test_failed_replacement_deactivates_linked_rules_after_real_turn_selections(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"verification": {"repeats": 1}})
    records = []

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            config = dreamskill.AppConfig(workspace=resources.workspace)
            learner = await checked.init(resources)
            initial = _experience(resources, " ".join([CORRECTION, REMINDER_RULE, NOTES_RULE]))
            with models.scope("learning", purpose="update"):
                first = await learner.learn_session(await learner.open_session(), initial)
            prior = dreamskill.read_library(config)
            assert first.decision == "commit" and first.version == prior.snapshot.snapshot_id
            assert set(prior.snapshot.skills) == {SKILL, REMINDERS, NOTES}

            session = await learner.open_session()
            interaction = _experience(resources, UNRELATED)
            events = list(interaction.events)
            for number, followup in enumerate((REQUEST, REPLACEMENT), 1):
                turn = Turn(resources.person_ref, interaction.session_ref, number, 5, tuple(events), (), lambda: 0, None)
                with models.scope("learning", turn=number):
                    reply = await session.respond(turn)
                assert reply == ("Saturday." if number == 1 else "Please confirm.")
                evidence = records[-1]["data"]
                assert evidence["version"] == first.version and evidence["events"] == [e.ref for e in events]
                assert evidence["selected"] == ({} if number == 1 else {SKILL: prior.snapshot.skills[SKILL]})
                events.extend([
                    Message(kind="assistant", content=reply, turn=number),
                    Message(kind="user", content=followup, turn=number),
                ])
            assert [r["turn"] for r in models.records if r["role"] == "use.skill_selector.select"] == [1, 2]
            interaction = interaction.model_copy(update={"events": tuple(events)})
            with models.scope("learning", purpose="update"):
                withdrawn = await learner.learn_session(session, interaction)
            await session.aclose()

            assert withdrawn.decision == "commit" and withdrawn.evidence == (records[-1]["ref"],)
            change = dreamskill.read_run(config.runs_dir / records[-1]["data"]["run_id"])
            assert change.published and change.initial_snapshot_id == first.version
            decision, = change.decisions
            assert decision.operation == "edit" and decision.name == SKILL
            assert decision.evidence_refs == [events[-1].ref]
            messages = json.loads((change.run_dir / "input.json").read_text())["sessions"][0]["messages"]
            assert [m["message_id"] for m in messages] == [event.ref for event in events]
            assert messages[1]["selected_skills"] == []
            assert messages[3]["selected_skills"] == [
                {"name": SKILL, "skill_id": SKILL, "version": prior.snapshot.skills[SKILL]},
            ]
            edited, linked = change.items
            assert len(edited.rounds) == 2 and all(r.review.issues for r in edited.rounds)
            assert linked.is_cleanup and linked.source_decision_ids == [decision.decision_id]
            assert edited.group_id == linked.group_id == decision.decision_id
            assert {item.target_skill_id for item in change.items} == {SKILL, REMINDERS}
            assert all(item.deactivated and item.final_version is None for item in change.items)
            current = dreamskill.read_library(config)
            assert dreamskill.read_library(config, snapshot_id=first.version) == prior
            assert current.snapshot.skills == {NOTES: prior.snapshot.skills[NOTES]}
            assert current.snapshot.history == {NOTES: prior.snapshot.history[NOTES]}

            frozen = await learner.freeze()
            assert frozen.version == withdrawn.version == change.final_snapshot_id != first.version
            for prompt, expected in ((REQUEST, "Ready."), (NOTES_REQUEST, "Owner: Kai. Action: File the report.")):
                context = _experience(resources, prompt)
                turn = Turn(resources.person_ref, context.session_ref, 1, 5, context.events, (), lambda: 0, None)
                with models.scope("terminal"):
                    terminal = await frozen.open_session()
                    assert await terminal.respond(turn) == expected
                    await terminal.aclose()
                assert records[-1]["data"]["selected"] == ({} if prompt == REQUEST else current.snapshot.skills)
            assert dreamskill.read_library(config) == current
            assert any(r["role"] == "decision.learner.audit_withdrawals" for r in models.records)
            await resources.aclose()

    with LocalOpenAIServer(CalendarModel()) as server:
        asyncio.run(exercise(server.base_url))

    _, second = [model_input(b) for b in server.requests if _schema(b) == "DecisionOutput"]
    messages = second["sessions"][0]["messages"]
    assert [(m["content"], m["selected_skills"]) for m in messages if m["role"] == "assistant"] == [
        ("Saturday.", []), ("Please confirm.", [SKILL]),
    ]
    assert all("selected_skills" not in m for m in messages if m["role"] == "user")


@pytest.mark.parametrize("selector_recovers", [True, False])
def test_independent_output_repairs_in_metered_learning_and_use(tmp_path, monkeypatch, selector_recovers):
    monkeypatch.setenv("TEST_CALENDAR_MODEL", "synthetic-calendar-service")
    checked = check_method("dreamskill", {"decision_mode": "joint_history", "verification": {"enabled": False}})
    records, requests = [], Counter()
    calendar = CalendarModel()

    def model(body):
        schema = _schema(body) or "answer"
        requests[schema] += 1
        if schema == "DecisionOutput":
            assert list(model_input(body)["user_evidence"]) == ["U1"]
        if requests[schema] < 4 or (schema == "SelectionReview" and not selector_recovers):
            if schema == "answer" and requests[schema] == 1:
                return chat_completion("partial", model=MODEL, finish_reason="length")
            return _complete(None if schema == "answer" else "{}")
        return calendar(body)

    async def exercise(url):
        async with ModelServices(_settings(url), _settings(url)) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await checked.init(resources)
            user = _experience(resources, CORRECTION)
            with models.scope("learning", purpose="update"):
                receipt = await learner.learn_session(await learner.open_session(), user)
            learned = dreamskill.read_run(resources.workspace / "runs" / records[-1]["data"]["run_id"])
            assert learned.decisions[0].evidence_refs == [user.events[0].ref]
            assert learned.usage.calls == 8 and receipt.decision == "commit"
            frozen = await learner.freeze()
            user = _experience(resources, REQUEST)
            with models.scope("terminal"):
                session = await frozen.open_session()
                turn = Turn(resources.person_ref, user.session_ref, 1, 5, user.events, (), lambda: 0, None)
                assert await session.respond(turn) == ("Please confirm." if selector_recovers else "Ready.")
                await session.aclose()
            event = records[-1]["data"]
            use = dreamskill.read_run(resources.workspace / "runs" / event["run_id"])
            assert use.usage.calls == 8 and len(models.records) == 16
            assert event["selection"] == ("selected" if selector_recovers else "failed")
            assert event["selection_error"] == (None if selector_recovers else "repair_exhausted")
            assert (use.to_conversation().messages[-1].selected_skills is None) == (not selector_recovers)
            for run in (learned, use):
                stats = dreamskill.read_repair_stats(run.run_dir)
                assert len(stats) == 2
                for action, row in stats.items():
                    outcome = "exhausted" if action == "use.select" and not selector_recovers else "repaired"
                    assert row[outcome] == sum(row.values()) == 1
            await resources.aclose()

    with LocalOpenAIServer(model) as server:
        asyncio.run(exercise(server.base_url))
    assert requests == {"DecisionOutput": 4, "CandidateDraft": 4, "SelectionReview": 4, "answer": 4}
