"""Exercise the optional Sleep SDK and shared assistant over a controlled HTTP boundary."""

import asyncio
from dataclasses import FrozenInstanceError
from importlib.util import find_spec
import json

import pytest

from dreamskill_eval import Experience, Message, Resources, ToolOutput, ToolSpec
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings, summarize_calls
from dreamskill_eval.projection import Timeline
from eval import Message as RawMessage, SessionEnd, TurnInput
from tests.eval.helpers import LocalOpenAIServer, chat_completion


SKILL = "State the new date in the first sentence of external notices."
MEMORY = "Omit internal scheduling causes in external notices."
TOOL_VALUE = "SYNTHETIC_TOOL_ONLY_731"
CEDAR = "Write a customer delivery rescheduling notice: Cedar delivery is Thursday."
BIRCH = "Write a supplier inspection rescheduling notice: Birch inspection is Monday."
BRIDGE = "Draft an external schedule notice."
DATE_FIRST = "Please revise the notice. Put the new delivery date in the first sentence."
OMIT = "Please also omit the internal cause in external notices."
LOOKUP = ToolSpec(name="lookup_delivery", description="Read a delivery", parameters={"type": "object"})


def test_declaration_without_optional_import():
    checked = check_method("skillopt_sleep", {})
    assert checked.settings.edit_budget == 4 and checked.settings.max_tasks == 40
    assert checked.requires == ("skillopt_sleep",)
    if find_spec("skillopt_sleep") is None:
        assert checked.errors == ("missing dependency skillopt_sleep",)
    for options in ({"max_tasks": 0}, {"edit_budget": 0}, {"edit_budget": True}, {"gate": False}):
        assert check_method("skillopt_sleep", options).settings is None


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    pytest.importorskip("skillopt_sleep")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("SLEEP_TEST_KEY", "local-only-sleep-fixture")
    overrides = tmp_path / "local.json"
    overrides.write_text(json.dumps({"miner": "UNRELATED_HOME_PROMPT"}))
    monkeypatch.setenv("SKILLOPT_SLEEP_PROMPTS_PATH", str(overrides))
    method = check_method("skillopt_sleep", {})
    assert not method.errors
    return method


def mined(prompt, scenario):
    if scenario == "empty":
        return "[]"
    if scenario == "invalid_miner":
        return "malformed miner reply"
    if scenario == "tool_only" or (scenario == "many" and "ToolOnly" in prompt):
        return json.dumps([{"intent": CEDAR, "checks": [{"op": "tool_called", "arg": "lookup_delivery"}]}])
    if scenario == "many":
        source = prompt.partition("Reschedule for ")[2].split()[0]
        intents = [f"Draft schedule notice {source} for contact {i}." for i in range(3)]
    elif "Maple" in prompt:
        intents = ["Send the new Maple date to supplier contacts."]
    else:
        intents = [BIRCH if "Birch" in prompt else CEDAR]
        if scenario in ("same_source", "merged"):
            intents.append(BRIDGE)
    return json.dumps([{
        "intent": intent, "satisfied": True,
        "rubric": f"Put the new {intent.split(':')[0]} date first and omit the internal cause.",
        "checks": [{"op": "tool_called", "arg": "lookup_delivery"}],
    } for intent in intents])


class Service:
    """Provide model completions only. The SDK drives every learning step."""

    def __init__(self, scenario):
        self.scenario = scenario
        self.judgments = 0

    def __call__(self, body):
        messages = body["messages"]
        if messages[0]["role"] == "system":
            if body.get("tools") and len(messages) == 2:
                result = chat_completion("", model="test-pa", finish_reason="tool_calls")
                result["choices"][0]["message"]["tool_calls"] = [{
                    "id": "delivery", "type": "function",
                    "function": {"name": "lookup_delivery", "arguments": '{"project":"Cedar"}'},
                }]
                return result
            text = json.dumps(messages)
            if MEMORY in text and SKILL in text:
                reply = "New date: Tuesday."
            elif "Birch" in text:
                reply = "The inspection is now Monday." if "omit" in text else "An internal issue delayed inspection."
            elif OMIT in text:
                reply = "Delivery is now Thursday."
            elif DATE_FIRST in text:
                reply = "Delivery is now Thursday because a machine broke."
            else:
                reply = "We moved the delivery because a machine broke. The new date is Thursday."
        else:
            reply = self.sleep(messages[0]["content"])
        return chat_completion(reply, model="test-pa", prompt_tokens=17, completion_tokens=6)

    def sleep(self, prompt):
        if prompt.startswith("You are mining"):
            if self.scenario == "bad_rule" and "Cedar" in prompt:
                return json.dumps([{"intent": CEDAR, "checks": [{"op": "regex", "arg": "("}]}])
            if self.scenario == "bad_first" and "Cedar" in prompt:
                return "malformed miner reply"
            return mined(prompt, self.scenario)
        if prompt.startswith("Complete the following task"):
            date = "Monday" if "Birch" in prompt else "Thursday"
            if SKILL in prompt and MEMORY in prompt:
                return f"New date: {date}."
            if SKILL in prompt and "Include internal causes." not in prompt:
                return f"New date: {date}. Internal causes: staffing."
            return f"Internal causes: staffing. New date: {date}."
        if prompt.startswith("Score how well"):
            self.judgments += 1
            if self.scenario == "missing_old" and self.judgments == 1:
                return '{"reason":"missing score"}'
            if self.scenario == "bad_old" and self.judgments == 1:
                return "malformed judge reply"
            if self.scenario == "invalid_skill" and self.judgments == 3:
                return '{"score":true}'
            if self.scenario == "invalid_memory" and self.judgments == 5:
                return '{"score":5}'
            if self.scenario == "nonfinite" and self.judgments == 5:
                return '{"score":NaN}'
            answer = prompt.partition("# Response\n")[2]
            score = 1 if "Internal causes:" not in answer else 0.6 if answer.startswith("New date:") else 0.2
            return json.dumps({"score": score, "reason": "controlled textual check"})
        if prompt.startswith("You are SkillOpt's optimizer"):
            if self.scenario == "invalid_reflect":
                return "invalid optimizer reply"
            rule = SKILL if "# Current skill" in prompt else MEMORY
            if self.scenario == "reject":
                rule = "Use a formal tone."
            if self.scenario == "regression" and rule == MEMORY:
                rule = "Include internal causes."
            return json.dumps([{"op": "add", "content": rule, "rationale": "Public corrections"}])
        raise AssertionError("unexpected model request")


async def conversation(owner, resources, models, text, feedback=(), tools=()):
    """Drive a raw public timeline with actual tool binding and closing user feedback."""
    phase = "learning" if feedback else "terminal"
    session = await owner.open_session()
    raw = TurnInput(
        user_id="hidden_person", session_id="hidden_session", phase=phase, turn=1, max_turns=12, tools=tools,
        messages=(RawMessage(message_id="hidden_prompt", role="user", content=text),),
    )
    timeline = Timeline(resources.person_ref, raw, record=lambda event: None)

    async def execute(current, call):
        assert current is raw and call.name == "lookup_delivery" and call.arguments == {"project": "Cedar"}
        return ToolOutput(call_id=call.call_id, name=call.name, content=f"Thursday, {TOOL_VALUE}")

    try:
        while True:
            with timeline.bind(raw, execute) as turn, models.scope(phase):
                answer = await session.respond(turn)
            if not feedback:
                return answer
            messages = (
                *raw.messages, RawMessage(message_id=f"a{raw.turn}", role="assistant", content=answer),
                RawMessage(message_id=f"u{raw.turn}", role="user", content=feedback[raw.turn - 1]),
            )
            if raw.turn == len(feedback):
                end = SessionEnd(
                    user_id=raw.user_id, session_id=raw.session_id, phase=phase, turns=raw.turn,
                    max_turns=12, stop_reason="user_stopped", public_transcript=messages,
                )
                await session.learn_turn(timeline.advance(end))
                return await owner.learn_session(session, timeline.experience())
            raw = raw.model_copy(update={"turn": raw.turn + 1, "messages": messages})
            await session.learn_turn(timeline.advance(raw))
    finally:
        await session.aclose()


async def exercise(path, method, scenario, retries=0):
    records = []
    with LocalOpenAIServer(Service(scenario)) as server:
        config = ModelSettings(
            model="test-pa", base_url=server.base_url, api_key_env="SLEEP_TEST_KEY",
            thinking=False, max_retries=retries,
        )
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=path, record=records.append)
            learner = await method.init(resources)
            before = learner.version
            if scenario == "good":
                first = await conversation(
                    learner, resources, models, "Draft a client-side rescheduling notice for Cedar's delivery.",
                    (DATE_FIRST, OMIT, "Looks good, thanks."), (LOOKUP,),
                )
                state = json.loads(json.dumps(learner.checkpoint()))
                prior = resources
                resources = Resources(models.method, workspace_root=path, person_ref=prior.person_ref, record=records.append)
                learner = await method.init(resources)
                learner.restore(state, prior.workspace)
                await prior.aclose()
                second = await conversation(
                    learner, resources, models, "Draft a supplier-facing notice for Birch's inspection, now Monday.",
                    ("Please put Monday first and omit the reason in that external notice.", "Looks good, thanks."),
                )
                assert first.decision == second.decision == "pending"
                assert first.version == second.version == before
                with pytest.raises(RuntimeError, match="settle"):
                    await learner.freeze()
            else:
                sources = ["Cedar", "Birch"]
                if scenario in ("same_source", "empty", "invalid_miner", "tool_only", "single"):
                    sources = ["Cedar"]
                if scenario == "many":
                    sources = ["ToolOnly", *(f"Customer{i}" for i in range(15))]
                if scenario == "merged":
                    sources.append("Maple")
                for name in sources:
                    session = await learner.open_session()
                    experience = Experience(
                        person_ref=resources.person_ref, session_ref=name,
                        events=(Message(kind="user", turn=1, content=f"Reschedule for {name}"),),
                    )
                    receipt = await learner.learn_session(session, experience)
                    assert receipt.decision == "pending"
                    await session.aclose()
            with models.scope("learning", purpose="update"):
                receipt = await learner.settle()
                frozen = await learner.freeze()
            assert frozen.version == receipt.version == learner.version
            assert (before != frozen.version) == (receipt.decision == "commit")
            if scenario == "good":
                with pytest.raises(FrozenInstanceError):
                    frozen.skill = "other"
                for text in ("Larch on Tuesday", "Oak on Tuesday"):
                    assert await conversation(frozen, resources, models, text) == "New date: Tuesday."
                    assert frozen.version == learner.version == receipt.version
                other = Resources(models.method, workspace_root=path, record=records.append)
                fresh = await method.init(other)
                assert (await fresh.freeze()).version == before
                await other.aclose()
            await resources.aclose()
            calls = models.records
    grouped = {}
    for row in records:
        grouped.setdefault(row["kind"], []).append(row["data"])
    results = {"wire": server.requests, "calls": calls, "records": records, "cost": summarize_calls(calls)}
    (path / "observed.json").write_text(json.dumps(results, indent=2))
    assert len(calls) == len(server.requests)
    assert all(r["model"] == "test-pa" and r["thinking"] == {"type": "disabled"} for r in server.requests)
    assert "hidden_" not in json.dumps(server.requests)
    assert "UNRELATED_HOME_PROMPT" not in json.dumps(server.requests)
    assert "local-only-sleep-fixture" not in json.dumps(results)
    assert results["cost"]["environment"]["calls"] == 0
    assert receipt.evidence == tuple(row["ref"] for row in records if row["kind"] == "sleep_decision")
    return grouped, results, receipt


def test_real_sleep_learns_and_uses_both_documents(tmp_path, sdk):
    grouped, observed, receipt = asyncio.run(exercise(tmp_path, sdk, "good"))
    decision, = grouped["sleep_decision"]
    assert receipt.decision == "commit" and decision["accepted"]
    assert decision["baseline_score"] == 0.1 and decision["candidate_score"] == 1.0
    trials = decision["gate_trials"]
    assert [(t["target"], t["candidate_score"]) for t in trials] == [("skill", 0.3), ("memory", 1), ("final", 1)]
    tasks = grouped["sleep_split"][0]["tasks"]
    train, = [task for task in tasks if task["split"] == "train"]
    val, = [task for task in tasks if task["split"] == "val"]
    for reflection in grouped["sleep_reflect"]:
        assert train["intent"] in reflection["prompt"] and val["intent"] not in reflection["prompt"]
    for edit in decision["applied_edits"]:
        assert edit["source_task_ids"] == [train["id"]]
    paired = [r for r in grouped["sleep_replay"] if r["split"] == "val"]
    assert [r["phase"] for r in paired] == ["baseline_val", "gate_trial:skill", "gate_trial:memory", "final_val"]
    assert all(r["task_id"] == val["id"] and r["valid"] for r in paired)
    assert [r["soft"] for r in paired] == [0.2, 0.6, 1, 1]
    assert paired[-1]["cache_hits"] == {"attempt": True, "judge": True}
    assert paired[0]["documents"] == decision["before"]
    assert paired[-1]["documents"] == decision["after"] == grouped["sleep_use"][-1]["documents"]
    assert observed["cost"]["learning_answer"]["calls"] == 6
    assert observed["cost"]["learning_update"]["total_tokens"] == 14 * 23
    assert observed["cost"]["terminal"]["calls"] == 2
    roles = [row["role"].removeprefix("sleep_") for row in observed["calls"] if row["bucket"] == "learning_update"]
    assert roles == ["miner", "miner", "attempt", "judge", "attempt", "judge", "reflect",
                     "attempt", "judge", "attempt", "judge", "reflect", "attempt", "judge"]
    wire = observed["wire"]
    miner = wire[6]["messages"][0]["content"]
    assert all(text in miner for text in (TOOL_VALUE, DATE_FIRST, OMIT, "Looks good, thanks."))
    assert all("tools" not in r for r in wire[6:])
    assert "Larch" not in json.dumps(wire[:-2] + wire[-1:])
    for request in wire[-2:]:
        text = json.dumps(request["messages"])
        assert SKILL in text and MEMORY in text and TOOL_VALUE not in text and "Cedar" not in text


@pytest.mark.parametrize("scenario", ["merged", "same_source"])
def test_official_task_split_even_with_shared_sources(tmp_path, sdk, scenario):
    from skillopt_sleep.mine import assign_splits
    from skillopt_sleep.types import TaskRecord

    grouped, _, _ = asyncio.run(exercise(tmp_path, sdk, scenario))
    split, = grouped["sleep_split"]
    tasks = split["tasks"]
    assert len(tasks) == (4 if scenario == "merged" else 2)
    bridge, = [t for t in tasks if t["intent"] == BRIDGE]
    assert set(bridge["source_sessions"]) == ({"Cedar", "Birch"} if scenario == "merged" else {"Cedar"})
    expected = assign_splits([TaskRecord.from_dict({**task, "split": ""}) for task in tasks])
    assert [t.to_dict() for t in expected] == tasks
    assert {t["split"] for t in tasks} == {"train", "val"}


@pytest.mark.parametrize("limit", [3, 40])
def test_sleep_limits_eligible_tasks_before_official_split(tmp_path, sdk, limit):
    from skillopt_sleep.mine import assign_splits
    from skillopt_sleep.types import TaskRecord

    method = sdk if limit == 40 else check_method("skillopt_sleep", {"max_tasks": limit})
    grouped, _, _ = asyncio.run(exercise(tmp_path, method, "many"))
    split, = grouped["sleep_split"]
    assert split["eligible"] == 45 and split["max_tasks"] == limit
    mined = [task for row in grouped["sleep_mine"] for task in row["tasks"]]
    assert split["requires_tool_execution"] == [mined[0]["id"]]
    expected = assign_splits([TaskRecord.from_dict(t) for t in mined[1:limit + 1]])
    assert split["tasks"] == [t.to_dict() for t in expected]
    assert {r["task_id"] for r in grouped["sleep_replay"]} == {t.id for t in expected}


@pytest.mark.parametrize(("scenario", "reason", "calls"), [
    ("empty", "no_tasks_mined", 1),
    ("invalid_miner", "miner_parse_failed", 1),
    ("single", "insufficient_tasks", 1),
    ("tool_only", "no_text_replay", 1),
    ("missing_old", "invalid_judge:baseline_val", 4),
    ("bad_old", "invalid_judge:baseline_val", 4),
    ("invalid_skill", "invalid_judge:gate_trial:skill", 9),
    ("invalid_memory", "invalid_judge:gate_trial:memory", 14),
    ("nonfinite", "invalid_judge:gate_trial:memory", 14),
    ("invalid_reflect", "reflection_parse_failed", 7),
    ("reject", "no_improvement", 10),
])
def test_no_publication_on_missing_invalid_or_tied_evidence(tmp_path, sdk, scenario, reason, calls):
    grouped, observed, receipt = asyncio.run(exercise(tmp_path, sdk, scenario))
    decision, = grouped["sleep_decision"]
    assert receipt.decision == "unchanged" and not decision["accepted"]
    assert receipt.reason.startswith(reason) and decision["before"] == decision["after"]
    assert observed["cost"]["learning_update"]["calls"] == calls
    if reason.startswith("invalid_judge"):
        last = grouped["sleep_replay"][-1]
        assert not last["valid"] and last["soft"] is None and last["hard"] is None
    if scenario == "reject":
        assert len(decision["rejected_edits"]) == 2
        assert decision["baseline_score"] == decision["candidate_score"]


def test_memory_regression_keeps_only_improved_skill(tmp_path, sdk):
    grouped, observed, receipt = asyncio.run(exercise(tmp_path, sdk, "regression"))
    decision, = grouped["sleep_decision"]
    assert receipt.decision == "commit" and decision["accepted"]
    assert SKILL in decision["skill"] and not decision["memory"]
    assert decision["gate_trials"][1]["accepted"] is False
    assert decision["candidate_score"] == 0.3
    assert observed["cost"]["learning_update"]["calls"] == 13


@pytest.mark.parametrize("scenario", ["bad_first", "bad_rule"])
def test_invalid_miner_does_not_drop_next_session(tmp_path, sdk, scenario):
    grouped, observed, receipt = asyncio.run(exercise(tmp_path, sdk, scenario, retries=3))
    assert [r["parse_ok"] for r in grouped["sleep_mine"]] == [False, True]
    assert [r["attempt"] for r in observed["calls"]] == [1, 2, 3, 4, 1]
    assert receipt.reason == "insufficient_tasks"


def test_retry_failed_grade_before_gate(tmp_path, sdk):
    grouped, observed, receipt = asyncio.run(exercise(tmp_path, sdk, "bad_old", retries=3))
    assert receipt.decision == "commit"
    assert all(r["valid"] for r in grouped["sleep_replay"])
    assert [r["attempt"] for r in observed["calls"] if r["role"] == "sleep_judge"][:2] == [1, 2]
