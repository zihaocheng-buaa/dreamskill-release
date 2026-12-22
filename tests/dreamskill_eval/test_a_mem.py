"""Exercise A-MEM through Experiment.run, with controlled ranking or an offline MiniLM."""

import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
import re

import pytest

from tests.dreamskill_eval.test_resume import resume_after_learning
import yaml

from dreamskill_eval import Exchange, Experiment, Message, Resources, ToolRequest, ToolResult, Turn
from dreamskill_eval.discovery import check_method
from dreamskill_eval.methods import a_mem
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.eval import helpers as wire
from tests.eval.helpers import LocalOpenAIServer, chat_completion, l1_user_card, write_l1_dataset


CORRECTION = "Use an HTML link instead of a PDF attachment for every observatory report. Stop SMS alerts."
UNRELATED = "Pistachios are a snack."
OLD = "send PDF files and SMS alerts for observatory reports."
QUESTION = "How should I share the new observatory report?"
USERS = ("Avery", "Blake")


def _dataset(root, user):
    sessions = [
        {"session_id": f"{user}:one", "phase": "learning", "initial_prompt": f"{user}, {OLD}"},
        {"session_id": f"{user}:two", "phase": "terminal", "initial_prompt": QUESTION + " For Monday."},
        {"session_id": f"{user}:three", "phase": "terminal", "initial_prompt": QUESTION + " For Tuesday."},
    ]
    write_l1_dataset(
        root, user_id=user, learning_sessions=sessions[:1], terminal_sessions=sessions[1:],
        user_cards=[l1_user_card(s["session_id"]) for s in sessions],
        rubrics=[{
            "session_id": s["session_id"], "active_facts": [],
            "session_kind": "teach_or_evolve" if s["phase"] == "learning" else "reuse",
            "rubric_items": [
                {"item_id": "task", "category": "task", "source_session_ids": [],
                 "applies_when": None, "requirement": "Private task check."},
                {"item_id": "item", "category": "personalization", "source_session_ids": [sessions[0]["session_id"]],
                 "applies_when": None, "requirement": "Private preference check."},
            ],
        } for s in sessions],
    )


def _environment(body):
    data = wire.material(body)
    if wire.schema_name(body) is None:
        goal = wire.reply_goal(data)
        return chat_completion("Thank you." if goal == wire.ACKNOWLEDGEMENT else goal)
    correct = OLD in wire.utterances(data, "User")[0] and wire.turn_number(data) == 1
    return chat_completion(json.dumps({
        "item_checks": [
            {"item_id": "task", "status": "pass", "reason": "Checked."},
            {"item_id": "item", "status": "fail" if correct else "pass", "reason": "Checked."},
        ],
        "selected_item_id": "item" if correct else None, "rubric_feedback": CORRECTION if correct else None,
    }))


def _generation(body):
    prompt = body["messages"][-1]["content"]
    if "response_format" not in body:
        return UNRELATED if OLD in prompt else "Acknowledged."
    fields = body["response_format"]["json_schema"]["schema"]["properties"]
    if "context" in fields:
        return json.dumps({"context": "Recorded statement.", "tags": ["public"], "keywords": ["message"]})
    if "should_evolve" not in fields:
        return json.dumps({"keywords": CORRECTION})
    new, _, neighbors = prompt.partition("The nearest neighbors memories:")
    indices = [int(i) for i in re.findall(r"memory index:(\d+)\t", neighbors)]
    update = CORRECTION in new or QUESTION in new
    context = "Superseded preference." if CORRECTION in new else "Temporary revision."
    return json.dumps({
        "should_evolve": update, "actions": ["strengthen", "update_neighbor"] if update else [],
        "suggested_connections": [0] if update else [], "tags_to_update": ["current"] if update else [],
        "new_context_neighborhood": [context if i == 0 else "" for i in indices] if update else [],
        "new_tags_neighborhood": [["outdated"] if i == 0 else [] for i in indices] if update else [],
    })


def _handler(body):
    if body["model"] == "test-model":
        return _environment(body)
    return chat_completion(_generation(body), model="controlled-generation")


class _ControlledEncoder:
    def __init__(self, variable, resources):
        pass

    def encode(self, text, operation, source):
        return text

    def rank(self, query, documents, k):
        order = list(reversed(range(len(documents))))
        if query == CORRECTION:
            order.sort(key=lambda i: CORRECTION in documents[i], reverse=True)
        return [(i, 1.0 / (j + 1)) for j, i in enumerate(order[:k])]


@pytest.fixture(autouse=True)
def _local(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("AMEM_TEST_ENDPOINT", "synthetic-loopback-placeholder")


def _controlled(monkeypatch):
    monkeypatch.setattr(a_mem, "Encoder", _ControlledEncoder)
    monkeypatch.setattr(a_mem.Method, "requires", ())
    monkeypatch.setattr(a_mem.Method, "preflight", staticmethod(lambda settings: ()))


def _experiment(root, url, expand, users, refresh=False, retries=0, **options):
    config = {
        "dataset": "fixture", "dataset_dir": ".", "output_dir": "results",
        "cases": [{"level": 1, "user_id": user} for user in users],
        "methods": {"a_mem": {"retrieve_k": 1, "expand_links": expand, "evo_threshold": 2,
                              "refresh_index": refresh, **options}},
        "models": {
            key: {"model": name, "thinking": False, "base_url": url, "max_retries": retries, "api_key_env": "AMEM_TEST_ENDPOINT"}
            for key, name in (("method", "controlled-generation"), ("simulator", "test-model"))
        },
    }
    path = root / f"experiment-{expand}.yaml"
    path.write_text(yaml.safe_dump(config))
    return Experiment.load(path)


def _rows(directory, name):
    return [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]


def _verify(root, row, wire, expand, real, refresh):
    user = row["user_id"]
    folder = root / row["directory"]
    assert row["completed"] == [f"{user}:{part}" for part in ("one", "two", "three")]
    versions = _rows(folder, "versions")
    assert [v["stage"] for v in versions] == [
        "init", "open_session", "learn_session", "freeze", "open_session", "open_session",
    ]
    assert row["initial_version"] == "empty" and row["frozen_version"] != "empty"
    assert versions[2]["data"]["receipt"]["version"] == row["frozen_version"]
    assert all(v["data"]["version"] == row["frozen_version"] for v in versions[3:])
    decisions = _rows(folder, "decisions")

    def select(kind):
        return [d["data"]["data"] for d in decisions if d["data"]["kind"] == kind]

    notes = select("a_mem_note")
    sources = [e["data"]["ref"] for e in _rows(folder, "events")]
    assert [n["note"]["id"] for n in notes] == sources
    assert len(set(sources)) == len(notes) == 9
    assert [n["index"] for n in notes] == [0, 1, 2, 3, 4, 5, 6, 5, 6]
    assert [n["note"]["role"] for n in notes[:3]] == ["user", "assistant", "user"]
    assert notes[1]["note"]["content"] == "assistant: " + UNRELATED
    commit, = select("a_mem_commit")
    assert commit["events"] == sources[:5] and commit["evolutions"] == 1
    assert not notes[0]["neighbors"] and notes[2]["note"]["links"] == [0]
    assert {n["index"] for n in notes[2]["neighbors"]} == {0, 1}
    change, = notes[2]["revisions"]
    assert change["before"] == notes[0]["note"]
    assert change["before"]["content"] == change["after"]["content"] == f"user: {user}, {OLD}"
    assert change["after"]["context"] == "Superseded preference." and change["after"]["tags"] == ["outdated"]
    assert (change["indexed_before"] != change["indexed_after"]) == refresh
    for position in (5, 7):
        assert notes[position]["rebuilt"] and len(notes[position]["neighbors"]) == 5
        assert notes[position]["revisions"][0]["before"] == change["after"]
        assert notes[position]["revisions"][0]["after"]["context"] == "Temporary revision."

    calls = _rows(folder, "calls")
    work = {"learning_answer": 4, "learning_update": 10, "terminal": 12, "environment": 5}
    assert Counter(call["bucket"] for call in calls) == work
    for bucket, count in work.items():
        assert row["costs"][bucket]["calls"] == count
        assert row["costs"][bucket]["total_tokens"] == count * 18
    if real:
        encodings = select("a_mem_embedding")
        assert all(e["dimensions"] == 384 and e["input_tokens"] > 0 and e["status"] == "succeeded" for e in encodings)
        expected = Counter(add=9, neighbors=8, query=3, rebuild=12)
        if refresh:
            expected["refresh"] = 12
        assert Counter(e["operation"] for e in encodings) == expected
    answers = []
    for call in calls:
        body = next(wire)
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        assert sha256(raw).hexdigest() == call["request"]["sha256"]
        if call["bucket"] == "environment":
            continue
        assert body["model"] == "controlled-generation" and body["thinking"] == {"type": "disabled"}
        assert body["max_tokens"] == 12000 and body["temperature"] == 0.0
        assert b"Private" not in raw and all(f"{u}:".encode() not in raw for u in USERS)
        if call["role"] == "answer":
            answers.append(body["messages"])
        else:
            assert body["response_format"]["json_schema"]["strict"] is True
    reads = select("a_mem_retrieval")
    assert [r["size"] for r in reads] == [0, 3, 5, 5]
    assert not reads[0]["messages"] and len(answers[0]) == 2
    assert reads[2]["direct"] == reads[3]["direct"]
    assert reads[2]["messages"] == reads[3]["messages"]
    for read, messages in zip(reads[1:], answers[1:], strict=True):
        assert [d["id"] for d in read["direct"]] == [sources[2]]
        assert read["linked"] == ([{"from": sources[2], "id": sources[0], "index": 0}] if expand else [])
        assert read["messages"] == messages[1:2]
        context = messages[1]["content"]
        assert CORRECTION in context and UNRELATED not in context and "Temporary revision." not in context
        assert (OLD in context) == (user in context) == ("Superseded preference." in context) == expand
        assert all(other not in context for other in USERS if other != user)
    assert "For Monday" not in json.dumps(answers[-1])


@pytest.mark.parametrize("real,refresh", [(False, False), (False, True), (True, False), (True, True)])
def test_evolution_injection_isolation_and_costs(tmp_path, monkeypatch, real, refresh):
    if real:
        if not os.environ.get("DREAMSKILL_MINILM_DIR"):
            pytest.skip("Set DREAMSKILL_MINILM_DIR in the optional MiniLM SDK environment")
    else:
        _controlled(monkeypatch)
    for user in USERS:
        _dataset(tmp_path / "L1", user)
    with LocalOpenAIServer(_handler) as server:
        for expand in (True, False):
            start = len(server.requests)
            exp = _experiment(tmp_path, server.base_url, expand, USERS, refresh)
            assert exp.check().ok, exp.check().errors
            result = asyncio.run(exp.run(concurrency=1))
            assert result.ok, result.to_dict()
            wire = iter(server.requests[start:])
            assert len(result.trajectories) == len(USERS)
            for row in result.trajectories:
                _verify(result.run_dir, row, wire, expand, real, refresh)
            assert next(wire, None) is None


def test_offline_settings_and_missing_assets(monkeypatch):
    result = check_method("a_mem", {})
    assert result.settings.retrieve_k == 10 and result.settings.evo_threshold == 100
    assert result.settings.expand_links and not result.settings.refresh_index
    for options in ({"retrieve_k": 0}, {"evo_threshold": -1}, {"expand_links": "yes"}, {"refresh_indx": False}):
        assert check_method("a_mem", options).errors
    monkeypatch.delenv("DREAMSKILL_MINILM_DIR", raising=False)
    assert "DREAMSKILL_MINILM_DIR" in a_mem.Method.preflight(result.settings)[0]


@pytest.mark.parametrize("role", ["a_mem_query", "a_mem_analysis", "a_mem_evolution"])
def test_exhausted_output_retains_raw_query_and_notes(tmp_path, monkeypatch, role):
    _controlled(monkeypatch)
    _dataset(tmp_path / "L1", USERS[0])

    def invalid(body):
        if body["model"] == "controlled-generation" and "response_format" in body:
            fields = body["response_format"]["json_schema"]["schema"]["properties"]
            actual = "a_mem_analysis" if "context" in fields else "a_mem_evolution" if "actions" in fields else "a_mem_query"
            if actual == role:
                return chat_completion("{}", model=body["model"])
        return _handler(body)

    with LocalOpenAIServer(invalid) as server:
        exp = _experiment(tmp_path, server.base_url, True, USERS[:1], retries=3)
        result = asyncio.run(exp.run())
    row, = result.trajectories
    assert result.ok and not row["unexecuted"], row["errors"]
    directory = result.run_dir / row["directory"]
    assert not _rows(directory, "failures")
    traces = [r for r in _rows(directory, "model_io") if r["role"] == role]
    assert traces and len(traces) % 4 == 0
    assert all(t["usage"]["total_tokens"] == 18 and "required property" in t["detail"] for t in traces)
    for i in range(0, len(traces), 4):
        group = traces[i:i + 4]
        assert [t["attempt"] for t in group] == [1, 2, 3, 4]
        assert all(t["call_id"] == group[0]["call_id"] and t["request"] == group[0]["request"] for t in group)
        assert all(t["response"]["choices"][0]["message"]["content"] == "{}" for t in group)
    kinds = {"a_mem_query": "a_mem_retrieval", "a_mem_analysis": "a_mem_analysis_fallback",
             "a_mem_evolution": "a_mem_evolution_failed"}
    skipped = [d for d in _rows(directory, "decisions") if d["data"]["kind"] == kinds[role]]
    assert [d["last_call"]["call_id"] for d in skipped] == [r["call_id"] for r in traces[::4]]
    if role == "a_mem_analysis":
        assert row["initial_version"] != row["frozen_version"]
        notes = [d["data"]["data"] for d in _rows(directory, "decisions") if d["data"]["kind"] == "a_mem_note"]
        assert len(notes) == len(skipped)
        assert all(n["analysis"] == {"context": "General", "keywords": [], "tags": []} for n in notes)
        assert all(n["note"]["content"] and n["decision"] is not None for n in notes)
    elif role == "a_mem_query":
        queries = [d["data"]["data"] for d in skipped]
        assert all(q["query"] == "{}" and q["status"] == "raw_text" for q in queries)
        assert any(q["direct"] and q["messages"] for q in queries)
        assert sum(c["role"] == "answer" for c in _rows(directory, "calls")) == len(skipped)


def test_truncated_final_query_never_reuses_an_earlier_rejected_reply(tmp_path, monkeypatch):
    _controlled(monkeypatch)
    _dataset(tmp_path / "L1", USERS[0])
    queries = 0

    def invalid(body):
        nonlocal queries
        if body["model"] == "controlled-generation" and "response_format" in body:
            fields = body["response_format"]["json_schema"]["schema"]["properties"]
            if "context" not in fields and "actions" not in fields:
                queries += 1
                finish = "length" if queries % 4 == 0 else "stop"
                return chat_completion("incomplete query", model=body["model"], finish_reason=finish)
        return _handler(body)

    with LocalOpenAIServer(invalid) as server:
        exp = _experiment(tmp_path, server.base_url, True, USERS[:1], retries=3)
        result = asyncio.run(exp.run())
    assert result.ok
    directory = result.run_dir / result.trajectories[0]["directory"]
    rows = [r["data"]["data"] for r in _rows(directory, "decisions") if r["data"]["kind"] == "a_mem_retrieval"]
    assert queries == 4 * len(rows) > 0
    assert all(row["status"] == "skipped" and row["query"] is None and not row["messages"] for row in rows)


def test_retry_real_link_type_error_before_committing_once(tmp_path, monkeypatch):
    _controlled(monkeypatch)
    _dataset(tmp_path / "L1", USERS[0])
    remaining = 3

    def invalid(body):
        nonlocal remaining
        fields = body.get("response_format", {}).get("json_schema", {}).get("schema", {}).get("properties", {})
        if "actions" in fields and remaining:
            remaining -= 1
            return chat_completion(json.dumps({
                "should_evolve": True, "actions": ["strengthen"], "suggested_connections": ["memory index:15"],
                "tags_to_update": [],
            }), model=body["model"])
        return _handler(body)

    with LocalOpenAIServer(invalid) as server:
        result = asyncio.run(_experiment(tmp_path, server.base_url, True, USERS[:1], retries=3).run())
    assert result.ok and remaining == 0
    directory = result.run_dir / result.trajectories[0]["directory"]
    calls = [r for r in _rows(directory, "calls") if r["role"] == "a_mem_evolution"]
    assert [c["status"] for c in calls[:4]] == ["failed"] * 3 + ["succeeded"]
    assert len({c["call_id"] for c in calls[:4]}) == 1
    notes = [d for d in _rows(directory, "decisions") if d["data"]["kind"] == "a_mem_note"]
    assert len(calls) == len(notes) + 3


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_unevolved_note_is_retrievable_and_failed_decision_is_visible(tmp_path, monkeypatch, finish):
    _controlled(monkeypatch)
    _dataset(tmp_path / "L1", USERS[0])

    def invalid_evolution(body):
        if body["model"] == "controlled-generation" and "response_format" in body:
            fields = body["response_format"]["json_schema"]["schema"]["properties"]
            if "actions" in fields:
                assert body["max_tokens"] == 12000
                return chat_completion("{}", model=body["model"], finish_reason=finish)
        return _handler(body)

    with LocalOpenAIServer(invalid_evolution) as server:
        exp = _experiment(tmp_path, server.base_url, True, USERS[:1], on_invalid_evolution="store_unevolved")
        result = asyncio.run(exp.run())
    assert result.ok
    directory = result.run_dir / result.trajectories[0]["directory"]
    records = _rows(directory, "decisions")
    notes = [r["data"]["data"] for r in records if r["data"]["kind"] == "a_mem_note"]
    failures = [r["data"]["data"] for r in records if r["data"]["kind"] == "a_mem_evolution_failed"]
    assert notes and [f["source"] for f in failures] == [n["source"] for n in notes]
    assert all(n["decision"] is None and not n["revisions"] and n["evolutions"] == 0 for n in notes)
    assert all(n["note"]["links"] == [] and not n["rebuilt"] for n in notes)
    assert any(r["data"]["data"]["direct"] for r in records
               if r["phase"] == "terminal" and r["data"]["kind"] == "a_mem_retrieval")
    attempts = [r for r in _rows(directory, "calls") if r["role"] == "a_mem_evolution"]
    traces = [r for r in _rows(directory, "model_io") if r["role"] == "a_mem_evolution"]
    failed = [r for r in records if r["data"]["kind"] == "a_mem_evolution_failed"]
    assert [r["last_call"]["call_id"] for r in failed] == [t["call_id"] for t in traces]
    assert all(t["response"]["choices"][0]["message"]["content"] == "{}" for t in traces)
    assert all(t["request"]["messages"][1]["content"] for t in traces)
    assert all(("should_evolve" if finish == "stop" else "token limit") in f["reason"] for f in failures)
    assert len(attempts) == len(notes)
    assert all(c["response"]["finish_reason"] == finish and c["usage"]["total_tokens"] == 18 for c in attempts)


def test_direct_hit_expands_to_two_valid_links_and_discards_uncommitted_events(tmp_path, monkeypatch):
    _controlled(monkeypatch)

    def link_tools(body):
        if "response_format" not in body:
            return _handler(body)
        reply = json.loads(_generation(body))
        if reply.get("should_evolve"):
            reply["suggested_connections"] = [0, 99, 2, 1]
        return chat_completion(json.dumps(reply), model=body["model"])

    async def run(url):
        config = ModelSettings(
            model="controlled-generation", thinking=False, api_key_env="AMEM_TEST_ENDPOINT", base_url=url, max_retries=0,
        )
        records = []
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            learner = await a_mem.Method.init(a_mem.Method.Settings(retrieve_k=1), resources)
            session = await learner.open_session()
            user = Message(turn=1, kind="user", content=OLD)
            request = ToolRequest(turn=1, name="delivery", call_id="lookup", arguments={"id": "A01"})
            result = ToolResult(turn=1, name="delivery", call_id="lookup", content="Delivery offline.", is_error=True)
            feedback = Message(turn=1, kind="user", content=CORRECTION)
            exchange = Exchange(
                person_ref=resources.person_ref, session_ref="example", prompt=user, turn=1,
                tools=(request, result), answer=Message(turn=1, kind="assistant", content=UNRELATED), feedback=feedback,
            )
            with models.scope("learning", purpose="update"):
                await session.learn_turn(exchange)
            turn = Turn(
                resources.person_ref, "example", 2, 5, (user, request, result, exchange.answer, feedback), (), lambda: 0, None,
            )
            with models.scope("learning"):
                await session.respond(turn)
            await session.aclose()
            fresh = await learner.open_session()
            with models.scope("learning"):
                await fresh.respond(Turn(resources.person_ref, "fresh", 1, 5, (user,), (), lambda: 0, None))
            await fresh.aclose()
            await resources.aclose()
        return records

    with LocalOpenAIServer(link_tools) as server:
        records = asyncio.run(run(server.base_url))
    notes = [d["data"] for d in records if d["kind"] == "a_mem_note"]
    assert [d["note"]["role"] for d in notes] == ["user", "tool_call", "tool_result", "assistant", "user"]
    assert "A01" in notes[1]["note"]["content"]
    assert notes[-1]["rejected_links"] == [99] and notes[-1]["note"]["links"] == [0, 2, 1]
    read, fresh = [d["data"] for d in records if d["kind"] == "a_mem_retrieval"]
    assert [h["index"] for h in read["direct"] + read["linked"]] == [4, 0, 2]
    assert "tool [name=delivery id=lookup error]: Delivery offline." in read["messages"][0]["content"]
    assert fresh["size"] == 0 and not fresh["messages"]

def test_resumed_notes_keep_original_index_and_configured_temperature(tmp_path, monkeypatch):
    if not os.environ.get("DREAMSKILL_MINILM_DIR"):
        pytest.skip("requires local MiniLM")
    user = USERS[0]
    _dataset(tmp_path / "L1", user)
    with LocalOpenAIServer(_handler) as server:
        _experiment(tmp_path, server.base_url, True, [user])
        path = tmp_path / "experiment-True.yaml"
        data = yaml.safe_load(path.read_text())
        data["models"]["method"]["temperature"] = 0.35
        data["models"]["method"]["max_completion_tokens"] = 4096
        path.write_text(yaml.safe_dump(data))
        result = resume_after_learning(Experiment.load(path))
        for body in server.requests:
            if body["model"] == "controlled-generation":
                assert body["temperature"] == 0.35 and body["max_tokens"] == 4096
        row, = result.trajectories
        decisions = _rows(result.run_dir / row["directory"], "decisions")
        reads = [d["data"]["data"] for d in decisions if d["data"]["kind"] == "a_mem_retrieval"]
        assert [r["size"] for r in reads] == [0, 3, 5, 5]
        assert reads[-1]["messages"] == reads[-2]["messages"]
