"""Replay and scoring contracts with a deterministic system/model boundary."""

import asyncio
import json
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.evaluate import run
from benchmark.judge import DUGrades, DecisionGrade, Grade, summarize, validate_grades
from benchmark.systems import LearningRecord, Recognition, ReplyRecord, Snapshot, StepResult


def source():
    """Synthetic regression fixture: a revision, then a historical-use request."""
    def snippet(sid, users, labels, annotations, g):
        messages = []
        for i, user in enumerate(users):
            messages.extend([{"message_id": f"{sid}:u{i}", "role": "user", "content": user},
                             {"message_id": f"{sid}:a{i}", "role": "assistant", "content": f"original reply {sid}:{i}"}])
        return {"snippet_id": sid, "persona_id": "p", "messages": messages, "native_labels": labels,
                "annotations": annotations, "g_annotations": g, "g_failures": []}
    def yes(mid, text):
        return {"user_message_id": mid, "decision": "yes", "learning_content": text, "update_rubrics": [text]}
    return {"session_id": "persona-p", "persona_id": "p", "verification": {"official_history_order_verified": True},
        "snippets": [snippet("s0", ["I prefer brief work emails.", "I now prefer detailed work emails."],
            {"preference": "Detailed work emails", "prev_pref": "Brief work emails", "updated": True},
            [yes("s0:u0", "Store brief work emails."), yes("s0:u1", "Store detailed work emails.")], []),
            snippet("s1", ["Write a work email inviting Pat to a meeting."], {"preference": "Other annotated topic"},
                [{"user_message_id": "s1:u0", "decision": "no", "learning_content": None, "update_rubrics": []}],
                [{"snippet_id": "s1", "before_message_id": "s1:a0", "needs_personalization": True,
                  "reason": "Use the previously revised email preference.", "checks": [
                    {"category": "task", "criterion": "Write an invitation email.", "evidence": ["s1:u0"],
                     "why_applicable": None, "applies_when": None},
                    {"category": "personalization", "criterion": "Use the detailed email style.",
                     "evidence": ["s1:u0", "s0:u1"], "why_applicable": "The invitation is a work email.",
                     "applies_when": None}]}]) ]}


class RecordedSystem:
    """Only the external system is substituted; scheduler/persistence/judging are real."""
    def __init__(self, unit):
        self.unit, self.prefix, self.version, self.events = unit, [], 0, []

    def snapshot(self):
        return Snapshot(version=str(self.version), format="test", data={"learned_units": self.version})

    async def start_session(self, session_id, directory):
        directory.mkdir()
        self.directory = directory
        return self.snapshot()

    async def step(self, event):
        self.events.append(event.model_dump())
        if event.kind == "message":
            self.prefix.append(event.message)
        if event.kind == "probe":
            return StepResult(reply=ReplyRecord(snippet_id=event.snippet_id,
                before_message_id=event.before_message_id, messages=list(self.prefix), snapshot=self.snapshot(),
                response="GENERATED ANSWER THAT MUST NOT ENTER HISTORY", status="completed",
                native_run_dir=str(self.directory), error=None))
        result = StepResult()
        if (self.unit == "turn" and event.kind == "message" and event.message.role == "assistant") or (
                self.unit == "snippet" and event.kind == "snippet_end"):
            before = self.snapshot()
            self.version += 1
            targets = [self.prefix[-2].message_id] if self.unit == "turn" else [m.message_id for m in self.prefix if m.role == "user"]
            result.learning = LearningRecord(snippet_id=event.snippet_id, target_user_ids=targets,
                messages=list(self.prefix), recognized=[Recognition(content=m.content, scope="test",
                    evidence=[m.message_id]) for m in self.prefix if m.role == "user"],
                before=before, after=self.snapshot(), status="completed", native_run_dir=str(self.directory),
                native_decisions=[], error=None)
        if event.kind == "snippet_end":
            self.prefix = []
        return result

    async def finish_session(self):
        assert self.prefix == []
        return self.snapshot()


@pytest.mark.parametrize("unit,checkpoints,probe_version", [("snippet", 2, "1"), ("turn", 3, "2")])
def test_replay_visibility_timing_and_saved_state(tmp_path, unit, checkpoints, probe_version):
    path = tmp_path / "source.json"
    write_json(path, source())
    system = RecordedSystem(unit)
    output = tmp_path / "run"
    result = asyncio.run(run(path, output, system_factory=lambda: system,
                            system_name="test-boundary", learn_unit=unit))
    assert result["status"] == "completed"
    report = result["results"][0]
    assert report["learning_checkpoints"] == checkpoints and report["replies"] == 1
    serialized = json.dumps(system.events)
    for hidden in ("native_labels", "learning_content", "update_rubrics", "historical_du", "GENERATED ANSWER"):
        assert hidden not in serialized
    observations = [read_json(p) for p in sorted((output / "sessions/0000/observations").glob("*.json"))]
    reply = next(row["reply"] for row in observations if row["reply"])
    assert reply["snapshot"]["version"] == probe_version
    assert [m["message_id"] for m in reply["messages"]] == ["s1:u0"]
    learning = [row["learning"] for row in observations if row["learning"]]
    assert all("GENERATED ANSWER" not in json.dumps(row["messages"]) for row in learning)
    if unit == "turn":
        assert [m["message_id"] for m in learning[1]["messages"]] == ["s0:u0", "s0:a0", "s0:u1", "s0:a1"]
        assert learning[1]["target_user_ids"] == ["s0:u1"]
    cases = [read_json(p) for p in sorted((output / "sessions/0000/cases").glob("*.json"))]
    g = next(row["input"] for row in cases if row["stage"] == "g")
    assert [item["user_message_id"] for item in g["historical_du"]] == ["s0:u0", "s0:u1"]


def du_case():
    s = source()["snippets"][0]
    return {"messages": s["messages"], "target_user_ids": ["s0:u0", "s0:u1"],
        "reference_annotations": s["annotations"], "recognized": [
            {"content": "Brief emails", "scope": "work", "evidence": ["s0:u0"]},
            {"content": "Detailed emails", "scope": "work", "evidence": ["s0:u1"]},
            {"content": "Unannotated personal fact", "scope": "other", "evidence": ["s0:u0"]}],
        "update_criteria": [{"criterion_id": mid, "user_message_id": mid, "criterion": "Store preference"}
                            for mid in ("s0:u0", "s0:u1")]}


def grades():
    return DUGrades(decisions=[DecisionGrade(user_message_id=f"s0:u{i}", predicted="yes", matched_indices=[i],
        content_status="pass", reason="Actual recognition matches this source turn.") for i in range(2)],
        updates=[Grade(criterion_id="s0:u0", status="not_applicable", reason="Revised later in this same batch.",
                       not_applicable_reason="superseded", superseded_by=["s0:u1"]),
                 Grade(criterion_id="s0:u1", status="pass", reason="Effective state satisfies the new preference.",
                       not_applicable_reason=None, superseded_by=[])], uncovered_recognition_indices=[2])


def test_scoped_d_and_superseded_u_keep_both_recognition_events():
    case, result = du_case(), grades()
    validate_grades(result, case, "du")
    summary = summarize([{"stage": "du", "status": "succeeded", "input": case, "output": result.model_dump()}])
    assert summary["D"]["tp"] == 2 and summary["D"]["total"] == 2
    assert summary["U"]["score"] == 1 and summary["U"]["not_applicable"] == 1
    assert summary["uncovered_recognitions"] == 1


def test_later_or_wrong_source_cannot_retroactively_receive_d_credit():
    case, result = du_case(), grades()
    result.decisions[0].matched_indices = [1]
    with pytest.raises(ValueError, match="cite this user"):
        validate_grades(result, case, "du")


def test_supersession_requires_a_later_visible_user():
    case, result = du_case(), grades()
    result.updates[0].superseded_by = ["future:u0"]
    with pytest.raises(ValueError, match="later visible"):
        validate_grades(result, case, "du")


def test_missing_recognition_is_not_counted_as_correct_negative_or_double_counted():
    case = du_case()
    case["reference_annotations"][1].update(decision="no", learning_content=None, update_rubrics=[])
    summary = summarize([{"stage": "du", "status": "system_failed", "input": case, "output": None}])
    assert summary["D"]["total"] == 2
    assert summary["D"]["missing"] == 2 and summary["D"]["missing_positive"] == 1
    assert summary["D"]["accuracy"] == 0 and summary["D"]["tn"] == 0
    assert summary["U"]["unscorable"] == 2


def test_judge_failure_is_coverage_loss_not_a_system_false_negative():
    summary = summarize([{"stage": "du", "status": "judge_failed", "input": du_case(), "output": None}])
    assert summary["D"]["total"] == 2 and summary["D"]["unscorable"] == 2
    assert summary["D"]["accuracy"] is None and summary["D"]["fn"] == 0
    assert summary["D"]["scoring_coverage"] == 0


def test_saved_cases_score_offline_and_retry_only_the_judge(tmp_path, monkeypatch):
    from benchmark import judge
    from benchmark.client import CallConfig, CallFailure
    from benchmark.judge import GGrades
    path, execution = tmp_path / "source.json", tmp_path / "execution"
    write_json(path, source())
    system = RecordedSystem("snippet")
    asyncio.run(run(path, execution, system_factory=lambda: system, system_name="test-boundary"))
    event_count = len(system.events)
    instances = []

    class JudgeBoundary:
        def __init__(self, directory, config):
            self.config, self.calls_started = config, 0
            instances.append(self)
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def call_once(self, prompt, payload, output_model):
            self.calls_started += 1
            if self.calls_started == 1:
                raise CallFailure("temporary model failure")
            def passed(cid):
                return Grade(criterion_id=cid, status="pass", reason="Controlled model response.",
                             not_applicable_reason=None, superseded_by=[])
            if output_model is GGrades:
                return GGrades(grades=[passed(c["criterion_id"]) for c in payload["criteria"]])
            decisions, covered = [], set()
            for ref in payload["reference_annotations"]:
                indices = [i for i, r in enumerate(payload["recognized"]) if ref["user_message_id"] in r["evidence"]] if ref["decision"] == "yes" else []
                covered.update(indices)
                decisions.append(DecisionGrade(user_message_id=ref["user_message_id"], predicted="yes" if indices else "no",
                    matched_indices=indices, content_status="pass" if indices else "not_applicable", reason="Controlled scope judgment."))
            updates = [passed(c["criterion_id"]) for c in payload["update_criteria"]]
            if len(updates) == 2:
                updates[0] = Grade(criterion_id=updates[0].criterion_id, status="not_applicable",
                    reason="Later user revision.", not_applicable_reason="superseded", superseded_by=["s0:u1"])
            eligible = {i for i, r in enumerate(payload["recognized"]) if set(r["evidence"]) & set(payload["target_user_ids"])}
            return DUGrades(decisions=decisions, updates=updates, uncovered_recognition_indices=sorted(eligible - covered))

    monkeypatch.setattr(judge, "Client", JudgeBoundary)
    summary = asyncio.run(judge.score(execution, tmp_path / "scores", CallConfig(concurrency=2)))
    assert summary["status"] == "completed" and summary["retry_calls"] == 1
    assert summary["cases"] == 3 and instances[0].calls_started == 4
    assert summary["personas"]["p"]["D"]["accuracy"] == 1
    assert summary["personas"]["p"]["U"]["not_applicable"] == 1
    assert len(system.events) == event_count


@pytest.mark.parametrize("missing_recognition", [True, False])
def test_score_summary_distinguishes_system_delivery_from_judge_failure(tmp_path, monkeypatch, missing_recognition):
    from benchmark import judge
    from benchmark.client import CallConfig, CallFailure

    class SystemBoundary(RecordedSystem):
        async def step(self, event):
            result = await super().step(event)
            if result.learning and missing_recognition:
                result.learning.recognized = None
                result.learning.status = "failed"
                result.learning.error = "Decision service failed."
            if result.reply:
                result.reply.response, result.reply.status = None, "failed"
                result.reply.error = "Response service failed."
            return result

    class JudgeBoundary:
        def __init__(self, directory, config):
            self.config, self.calls_started = config, 0
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def call_once(self, *args):
            self.calls_started += 1
            raise CallFailure("Judge service failed.")

    path, execution = tmp_path / "source.json", tmp_path / "execution"
    write_json(path, source())
    asyncio.run(run(path, execution, system_factory=lambda: SystemBoundary("snippet"), system_name="test-boundary"))
    monkeypatch.setattr(judge, "Client", JudgeBoundary)
    summary = asyncio.run(judge.score(execution, tmp_path / "scores", CallConfig(max_retries=0)))
    assert summary["status"] == "completed_with_errors"
    assert summary["judge_failures"] == (0 if missing_recognition else 2)
    assert summary["system_missing_recognition"] == (2 if missing_recognition else 0)
    assert summary["model_calls"] == (0 if missing_recognition else 2)
    assert summary["personas"]["p"]["G_task"]["score"] == 0
