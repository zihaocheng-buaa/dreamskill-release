"""Compare public model inputs, temporary notes and frozen reads through Experiment.run."""

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json

import yaml

from dreamskill_eval import Experiment, Message, MethodSettings, Receipt, Resources, Session, respond
from tests.eval import helpers as wire
from tests.eval.helpers import LocalOpenAIServer, chat_completion
from tests.eval.test_l2_implicit_protocol import _write_l2_dataset


@dataclass(frozen=True)
class NoteSnapshot:
    resources: Resources
    notes: tuple[Message, ...] = ()

    @property
    def version(self):
        return f"notes-{len(self.notes)}"

    async def open_session(self):
        return NoteSession(self)


class NoteSession(Session):
    def __init__(self, snapshot):
        self.resources = snapshot.resources
        self.notes = list(snapshot.notes)

    async def respond(self, turn):
        self.resources.record("read_notes", events=[note.ref for note in self.notes])
        context = [{"role": "system", "content": json.dumps([note.content for note in self.notes])}]
        return await respond(turn, self.resources.model, extra_messages=context)

    async def learn_turn(self, exchange):
        if exchange.feedback:
            self.notes.append(exchange.feedback)
        self.resources.record("note_update", feedback=exchange.feedback.ref if exchange.feedback else None)


class Notes:
    Settings = MethodSettings
    version = "test"

    @staticmethod
    async def init(settings, resources):
        return NoteLearner(resources)


class NoteLearner:
    def __init__(self, resources):
        self.state = NoteSnapshot(resources)

    @property
    def version(self):
        return self.state.version

    async def open_session(self):
        return await self.state.open_session()

    async def learn_session(self, session, experience):
        added = session.notes[len(self.state.notes):]
        assert added == [event for event in experience.events[1:] if event.kind == "user"]
        self.state = NoteSnapshot(self.state.resources, tuple(session.notes))
        ref = self.state.resources.record("commit_notes", events=[note.ref for note in added])
        return Receipt(decision="commit", version=self.version, reason="Saved feedback once", evidence=(ref,))

    async def freeze(self):
        return self.state


def fixture(root, user):
    _write_l2_dataset(root, user_id=user)
    topics = ("design", "finance", "travel", "supplies", "hiring")
    for directory, key in (("public", "terminal_sessions"), ("private/user_cards", "user_cards"),
                           ("private/rubrics", "rubrics")):
        path = root / directory / f"{user}.json"
        data = json.loads(path.read_text())
        terminal = data[key].pop()
        data[key].extend(dict(terminal, session_id=f"{user}:{sid}") for sid in ("T02", "T04", "T06"))
        if key == "terminal_sessions":
            for session, topic in zip(data["learning_sessions"] + data[key], topics, strict=True):
                session["initial_prompt"] = f"{user} {topic}"
        path.write_text(json.dumps(data))


def service(body):
    if body["model"] == "test-pa":
        return chat_completion("Draft", model="test-pa")
    payload = wire.material(body)
    if wire.schema_name(body) is None:
        goal = wire.reply_goal(payload)
        return chat_completion("Thanks." if goal == wire.ACKNOWLEDGEMENT else goal)
    turn = wire.turn_number(payload)
    topic = wire.utterances(payload, "User")[0]
    focus = wire.rubric_ids(payload)[0] if turn < 3 else None
    return chat_completion(json.dumps({
        "item_checks": [
            {"item_id": item["item_id"], "status": "fail" if item["item_id"] == focus else "pass",
             "reason": "Controlled response."} for item in wire.rubric_items(payload)
        ],
        "selected_item_id": focus, "rubric_feedback": f"{topic} edit {turn}" if focus else None,
    }))


def rows(directory, name):
    return [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]


def run_scenario(tmp_path, server, terminals, users):
    config = {
        "dataset": "fixture", "dataset_dir": ".", "output_dir": "results",
        "cases": [{"level": 2, "user_id": user, "terminal_session_ids": [f"{user}:{s}" for s in terminals]}
                  for user in users],
        "models": {role: {"model": model, "thinking": False, "api_key_env": "LOCAL_HISTORY_KEY",
                          "base_url": server.base_url, "max_retries": 0}
                   for role, model in (("method", "test-pa"), ("simulator", "test-model"))},
        "methods": {"full_history": {}, "notes": {"entry": f"{__name__}:Notes"}},
    }
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(config))
    start = len(server.requests)
    result = asyncio.run(Experiment.load(path).run(concurrency=1))
    assert result.ok, result.to_dict()
    bodies = iter(body for body in server.requests[start:] if body["model"] == "test-pa")
    t06 = {}
    for row in result.trajectories:
        user = row["user_id"]
        notes = row["method"] == "notes"
        directory = result.run_dir / row["directory"]
        versions = rows(directory, "versions")
        assert row["initial_version"] == ("notes-0" if notes else "empty")
        assert [v["stage"] for v in versions] == [
            "init", "open_session", "learn_session", "open_session", "learn_session", "freeze",
            *(["open_session"] * len(terminals)),
        ]
        assert versions[4]["data"]["receipt"]["version"] == versions[5]["data"]["version"] == row["frozen_version"]
        assert all(v["data"]["version"] == row["frozen_version"] for v in versions[6:])
        events = rows(directory, "events")
        links = {e["data"]["ref"]: (e["session_id"], e["data"]["message_id"]) for e in events}
        decisions = rows(directory, "decisions")
        reads = [d for d in decisions if d["data"]["kind"] == ("read_notes" if notes else "full_history")]
        commits = [d for d in decisions if d["data"]["kind"] == ("commit_notes" if notes else "history_commit")]
        assert len(commits) == 2 and all(d["phase"] == "learning" for d in commits)
        stored = [ref for d in commits for ref in d["data"]["data"]["events"]]
        assert len(set(stored)) == len(stored) == (6 if notes else 14)
        if notes:
            updates = [d["data"]["data"]["feedback"] for d in decisions if d["data"]["kind"] == "note_update"]
            assert updates[:6] == stored and updates[8::3] == [None] * len(terminals)
        calls = [c for c in rows(directory, "calls") if c["role"] == "answer"]
        assert len(calls) == 3 * (2 + len(terminals))
        question = []
        for index, (decision, call) in enumerate(zip(reads, calls, strict=True)):
            body = next(bodies)
            raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
            assert sha256(raw.encode()).hexdigest() == call["request"]["sha256"]
            assert body["thinking"] == {"type": "disabled"}
            messages = body["messages"]
            data = decision["data"]["data"]
            sources = data["events"]
            if index == 0:
                assert not sources
            if decision["phase"] == "terminal":
                if notes:
                    assert sources == stored + updates[index - index % 3:index]
                else:
                    assert sources == stored and data["version"] == row["frozen_version"]
                    assert data["original_chars"] == data["retained_chars"] > 0
                if decision["session_id"].endswith("T06"):
                    question.append((body, [links[ref] for ref in sources], row["frozen_version"]))
            if notes:
                visible = json.loads(messages[1]["content"])
                assert len(visible) == len(sources)
                if index % 3 == 2:
                    assert visible[-2:] == [messages[-3]["content"], messages[-1]["content"]]
            elif index >= 3:
                assert sum(m["content"] == f"{user} design edit 1" for m in messages) == 1
        assert len(question) == 3
        first = json.dumps(question[0][0]["messages"])
        assert f"{user} design edit 1" in first and f"{user} finance edit 2" in first
        assert "travel" not in first and "supplies" not in first
        assert all(other not in first for other in users if other != user)
        t06[user, row["method"]] = question
    assert next(bodies, None) is None
    return t06


def test_l2_t06_alone_and_after_t02_t04_read_identical_sources_and_request(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_HISTORY_KEY", "isolated-history-test-key")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    for user in ("Avery", "Blake"):
        fixture(tmp_path / "L2", user)
    with LocalOpenAIServer(service) as server:
        alone = run_scenario(tmp_path, server, ["T06"], ["Avery"])
        after = run_scenario(tmp_path, server, ["T02", "T04", "T06"], ["Blake", "Avery"])
    for key, question in alone.items():
        assert question == after[key]
