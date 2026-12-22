"""Exercise the optional pinned SkillNet plugin and SDK through real loopback requests."""

import asyncio
from hashlib import sha256
from importlib.util import find_spec
import json
import os

import httpx
import pytest

from tests.dreamskill_eval.test_resume import resume_after_learning
import yaml

from dreamskill_eval import Experiment, Experience, Message, Resources, ToolRequest, ToolResult, Turn
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l2_implicit_protocol import _write_l2_dataset

NAME = "slot-check"
DESCRIPTION = "Before suggesting a meeting time, check availability."
V1 = "Ask the chair first."
V2 = "Confirm the room first."
SELECTION = json.dumps({"skills": [{"skill_id": NAME, "reason": "Check the proposed meeting time."}]})
MODEL = "local-skillnet"


def metadata(*names):
    rows = [{"name": name, "description": DESCRIPTION} for name in names]
    return f"<Skill_Candidate_Metadata>{json.dumps(rows)}</Skill_Candidate_Metadata>"


def markdown(body, name=NAME):
    return f"---\nname: {name}\ndescription: {DESCRIPTION}\n---\n\n{body}\n"


def package(body, name=NAME):
    return f"## FILE: {name}/SKILL.md\n```markdown\n{markdown(body, name)}```\n"


@pytest.fixture
def upstream(monkeypatch):
    if find_spec("skillnet_ai") is None:
        pytest.skip("Requires skillnet-ai==0.1.5")
    if not os.environ.get("SKILLNET_DSH_REPO") and find_spec("host_adapter") is None:
        pytest.skip("Requires SkillNet-dsh 1.0.0 via SKILLNET_DSH_REPO or Python path")
    monkeypatch.setenv("SKILLNET_LOCAL_KEY", "synthetic-skillnet-loopback")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    checked = check_method("skillnet_dsh", {"source": "trajectory", "on_invalid_metadata": "error"})
    assert not checked.errors
    return checked


def test_offline_declaration_without_plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILLNET_DSH_REPO", str(tmp_path))
    checked = check_method("skillnet_dsh", {})
    assert checked.settings.source == "trajectory"
    assert "skillnet_ai" in str(checked.errors) or "SKILLNET_DSH_REPO" in str(checked.errors)
    assert "source" in str(check_method("skillnet_dsh", {"source": "conversation"}).errors)


def settings(server):
    return ModelSettings(model=MODEL, base_url=server.base_url, api_key_env="SKILLNET_LOCAL_KEY",
                         thinking=False, max_retries=0, concurrency=1)


async def learn(learner, resources, events):
    experience = Experience(person_ref=resources.person_ref, session_ref="sample", events=events)
    session = await learner.open_session()
    try:
        return await learner.learn_session(session, experience)
    finally:
        await session.aclose()


def test_skip_invalid_metadata_preserves_the_last_valid_package(tmp_path, upstream):
    replies = iter([metadata(NAME), package(V1), "[]\ntrailing prose"])
    evidence = []
    checked = check_method("skillnet_dsh", {"on_invalid_metadata": "skip"})

    async def run(server):
        config = settings(server)
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await checked.init(resources)
            with models.scope("learning", purpose="update"):
                events = (Message(turn=1, kind="user", content="Check availability."),)
                first = await learn(learner, resources, events)
                second = await learn(learner, resources, events)
            assert first.decision == "commit"
            assert second.decision == "unchanged" and second.reason == "invalid"
            assert learner.version == first.version == second.version
            await resources.aclose()
            return models.records

    with LocalOpenAIServer(lambda body: chat_completion(next(replies), model=MODEL)) as server:
        calls = asyncio.run(run(server))
    assert [r["role"] for r in calls] == ["skillnet.metadata", "skillnet.generate", "skillnet.metadata"]
    extracts = [r["data"] for r in evidence if r["kind"] == "skillnet_extraction"]
    assert [r["status"] for r in extracts] == ["complete", "invalid"]
    assert not extracts[-1]["candidates"]


def test_long_description_survives_validation_and_routing(tmp_path, upstream):
    description = "保留首尾完整说明。" * 180 + "Final trigger."
    source = package(V1).replace(DESCRIPTION, description)
    replies = iter([
        metadata(NAME).replace(DESCRIPTION, description), source,
        metadata(NAME), source.replace("name: slot-check", "name: wrong"),
        metadata(NAME), package(V2).replace(DESCRIPTION, "''"),
        SELECTION, "Done",
    ])
    evidence = []

    async def run(server):
        config = settings(server)
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await upstream.init(resources)
            events = (Message(turn=1, kind="user", content="Check availability."),)
            with models.scope("learning", purpose="update"):
                accepted = await learn(learner, resources, events)
                assert accepted.reason == "complete"
                for _ in range(2):
                    rejected = await learn(learner, resources, events)
                    assert rejected.reason == "no_valid_draft" and learner.version == accepted.version
            snapshot = await learner.freeze()
            path = resources.workspace / snapshot.skills[NAME]["path"] / "SKILL.md"
            assert path.read_text() == markdown(V1).replace(DESCRIPTION, description)
            with models.scope("terminal"):
                turn = Turn(resources.person_ref, "test", 1, 5, events, (), lambda: 0, None)
                assert await (await snapshot.open_session()).respond(turn) == "Done"
            await resources.aclose()

    with LocalOpenAIServer(lambda body: chat_completion(next(replies), model=MODEL)) as server:
        asyncio.run(run(server))
    assert description in server.requests[1]["messages"][1]["content"]
    assert description in server.requests[-1]["messages"][1]["content"]
    results = [r["data"]["candidates"][0]["validation"] for r in evidence if r["kind"] == "skillnet_extraction"]
    assert results[0]["valid"] and not results[0]["errors"]
    assert "name must match" in str(results[1]["errors"])
    assert "nonempty" in str(results[2]["errors"])


def test_description_repair_preserves_other_yaml_and_previous_revision(tmp_path, upstream):
    valid = package(V1).replace("description: ", "description ")
    ambiguous = package(V2).replace("description: ", "description different: ")
    quoted = package(V2, "other").replace(DESCRIPTION, '"When asked: keep the original YAML."')
    replies = iter([metadata(NAME), valid, metadata(NAME, "other"), ambiguous, quoted])
    decisions = []

    async def run(server):
        config = settings(server)
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=decisions.append)
            learner = await upstream.init(resources)
            with models.scope("learning", purpose="update"):
                events = (Message(turn=1, kind="user", content="Check availability."),)
                first = await learn(learner, resources, events)
                second = await learn(learner, resources, events)
            assert first.reason == "complete" and second.reason == "partial"
            snapshot = await learner.freeze()
            assert set(snapshot.skills) == {NAME, "other"}
            original = resources.workspace / snapshot.skills[NAME]["path"] / "SKILL.md"
            assert original.read_text() == markdown(V1).replace(DESCRIPTION, json.dumps(DESCRIPTION))
            unchanged = resources.workspace / snapshot.skills["other"]["path"] / "SKILL.md"
            assert unchanged.read_text() == markdown(V2, "other").replace(DESCRIPTION, '"When asked: keep the original YAML."')
            await resources.aclose()

    with LocalOpenAIServer(lambda body: chat_completion(next(replies), model=MODEL)) as server:
        asyncio.run(run(server))
    first, second = [r["data"] for r in decisions if r["kind"] == "skillnet_extraction"]
    assert first["candidates"][0]["repair"] == "quoted_description"
    assert not second["candidates"][0]["validation"]["valid"]
    assert all("repair" not in c for c in second["candidates"])


def test_full_trajectory_empty_invalid_partial_and_truncated(tmp_path, upstream):
    events = [
        Message(turn=1, kind="user", content="Check the conference room."),
        ToolRequest(turn=1, name="lookup", call_id="first", arguments={"room": "A"}),
        ToolResult(turn=1, name="lookup", call_id="first", content="Room A is unavailable", is_error=True),
        ToolRequest(turn=1, name="lookup", call_id="second", arguments={"room": "B"}),
        ToolResult(turn=1, name="lookup", call_id="second", content="Room B available", is_error=False),
        Message(turn=1, kind="assistant", content="B is available."),
    ]
    for turn in range(2, 15):
        events.extend((Message(turn=turn, kind="user", content=f"Edit {turn}"),
                       Message(turn=turn, kind="assistant", content="Draft " + "x" * 6400)))
    events.append(Message(turn=14, kind="user", content="Approved."))
    events = tuple(events)
    replies = iter([
        metadata(), "<Skill_Candidate_Metadata>not JSON</Skill_Candidate_Metadata>",
        metadata(NAME, "backup", "last"), package(V1), "## FILE: backup/SKILL.md\n```markdown\nunfinished",
        package(V2, "last").replace(DESCRIPTION, "When requested: check availability."),
        metadata(NAME), chat_completion(package(V2), model=MODEL, finish_reason="length"),
    ])
    evidence = []

    def control(body):
        answer = next(replies)
        return chat_completion(answer, model=MODEL) if isinstance(answer, str) else answer

    async def run(server):
        config = settings(server)
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await upstream.init(resources)
            with models.scope("learning", purpose="update"):
                assert (await learn(learner, resources, ())).reason == "no_input"
                assert not server.requests
                assert (await learn(learner, resources, events)).reason == "empty"
                with pytest.raises(ValueError, match="metadata"):
                    await learn(learner, resources, events)
                assert learner.version == "empty"
                receipt = await learn(learner, resources, events)
                assert receipt.decision == "commit" and receipt.reason == "partial"
                assert (await learn(learner, resources, events)).reason == "no_valid_draft"
                assert learner.version == receipt.version
            await resources.aclose()
            return models.records

    with LocalOpenAIServer(control) as server:
        calls = asyncio.run(run(server))
    assert len(calls) == len(server.requests) == 8
    assert calls[-1]["status"] == "failed" and calls[-1]["response"]["finish_reason"] == "length"
    trajectory = "\n".join(event.model_dump_json(exclude={"ref"}) for event in events)
    for body in server.requests:
        assert trajectory in body["messages"][1]["content"]
    extracts = [r["data"] for r in evidence if r["kind"] == "skillnet_extraction"]
    assert [e["status"] for e in extracts] == ["no_input", "empty", "invalid", "partial", "no_valid_draft"]
    first, broken, last = extracts[3]["candidates"]
    assert first["status"] == last["status"] == "generated"
    assert broken["status"] == "generation_failed" and "fences" in broken["error"]
    assert last["validation"]["valid"] and last["repair"] == "quoted_description"
    assert extracts[3]["events"] == [e.ref for e in events]
    assert {f.read_text() for f in tmp_path.rglob("SKILL.md")} == {
        markdown(V1), markdown(V2, "last").replace(DESCRIPTION, '"When requested: check availability."'),
    }


def test_only_local_packages_and_official_selection(tmp_path, upstream):
    marker = tmp_path / "executed"
    script = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    replies = iter([
        metadata(NAME), package(V1) + f"## FILE: {NAME}/scripts/run.py\n```python\n{script}```\n",
        metadata(NAME), package(V2) + f"## FILE: {NAME}/../../escape\n```text\nunsafe\n```\n",
        metadata(NAME), package(V2) + f"## FILE: {tmp_path}/escape\n```text\nunsafe\n```\n",
        SELECTION.replace(NAME, "unknown"), "Invalid selection skipped", '{"skills": []}', "No skill used", "Another user",
    ])
    evidence = []

    async def run(server):
        config = settings(server)
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await upstream.init(resources)
            events = (Message(kind="user", content="Plan a meeting", turn=1),)
            with models.scope("learning", purpose="update"):
                receipt = await learn(learner, resources, events)
                for _ in range(2):
                    rejected = await learn(learner, resources, events)
                    assert rejected.decision == "unchanged" and rejected.version == receipt.version
            frozen = await learner.freeze()
            with models.scope("terminal"):
                turn = Turn(resources.person_ref, "test", 1, 5, events, (), lambda: 0, None)
                assert await (await frozen.open_session()).respond(turn) == "Invalid selection skipped"
                assert await (await frozen.open_session()).respond(turn) == "No skill used"
                other = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
                fresh = await upstream.init(other)
                turn = Turn(other.person_ref, "test", 1, 5, events, (), lambda: 0, None)
                assert await (await fresh.open_session()).respond(turn) == "Another user"
            await resources.aclose()
            await other.aclose()

    with LocalOpenAIServer(lambda _: chat_completion(next(replies), model=MODEL)) as server:
        asyncio.run(run(server))
    assert not marker.exists() and not list(tmp_path.rglob("escape"))
    assert [f.read_text() for f in tmp_path.rglob("run.py")] == [script]
    assert server.requests[-1] == server.requests[-2]
    assert V1 not in json.dumps(server.requests[-1])
    routes = [r["data"] for r in evidence if r["kind"] == "skillnet_route"]
    assert routes[-3]["status"] == "skipped" and routes[-3]["selected"] == []
    assert routes[-2]["selected"] == [] and routes[-1]["status"] == "empty_library"


def wiki_request():
    response = chat_completion("", model=MODEL, finish_reason="tool_calls")
    response["choices"][0]["message"]["tool_calls"] = [
        {"id": f"wiki-{i}", "type": "function", "function": {
            "name": name, "arguments": json.dumps({"path": path}),
        }}
        for i, (name, path) in enumerate([
            ("list_wiki", "."), ("read_wiki", f"sources/{NAME}.md"),
            ("read_wiki", "relations.json"), ("read_wiki", "../outside"),
        ])
    ]
    return response


@pytest.mark.parametrize("resume", [True, False])
def test_runner_uses_latest_complete_package_in_independent_terminals(tmp_path, upstream, monkeypatch, resume):
    root = _write_l2_dataset(tmp_path / "L2")
    for directory, key in (("public", "terminal_sessions"), ("private/user_cards", "user_cards"),
                           ("private/rubrics", "rubrics")):
        file = root / directory / "u_sched.json"
        data = json.loads(file.read_text())
        data[key].append(dict(data[key][-1], session_id="u_sched:T02"))
        file.write_text(json.dumps(data))

    answers = iter([
        "Initial", metadata(NAME, "unrelated"), package(V1), package("Unselected text", "unrelated"),
        SELECTION, "Second", metadata(NAME, NAME, "backup"), package(V2), package(""), "No files",
        wiki_request(), SELECTION, "First test only", wiki_request(), SELECTION, "Last answer",
    ])

    def control(body):
        if body["model"] != MODEL:
            return ok_sim_and_judge_handler(body)
        answer = next(answers)
        return chat_completion(answer, model=MODEL) if isinstance(answer, str) else answer

    monkeypatch.chdir(tmp_path)
    with LocalOpenAIServer(control) as server:
        config = {
            "dataset": "local", "dataset_dir": ".", "output_dir": "runs",
            "cases": [{"level": 2, "user_id": "u_sched"}],
            "models": {
                "method": settings(server).model_dump(mode="json", exclude_none=True),
                "simulator": {"model": "test-model", "base_url": server.base_url, "api_key_env": "SKILLNET_LOCAL_KEY",
                              "thinking": False, "max_retries": 0},
            },
            "methods": {"skillnet_dsh": {"source": "trajectory"}},
        }
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump(config))
        exp = Experiment.load(path)
        result = resume_after_learning(exp) if resume else asyncio.run(exp.run())
    assert result.ok, result.to_dict()
    row, = result.trajectories
    assert row["completed"] == [f"u_sched:{s}" for s in ("L01", "L02", "T01", "T02")]
    directory = result.run_dir / row["directory"]
    workspace = result.run_dir / row["workspace"]
    decisions = [json.loads(line)["data"] for line in (directory / "decisions.jsonl").read_text().splitlines()]
    extracts = [d["data"] for d in decisions if d["kind"] == "skillnet_extraction"]
    assert [e["status"] for e in extracts] == ["complete", "partial"]
    valid, invalid, failed = extracts[1]["candidates"]
    assert valid["validation"]["valid"] and not invalid["validation"]["valid"]
    assert failed["status"] == "generation_failed"
    adoptions = [d["data"] for d in decisions if d["kind"] == "skillnet_adoption"]
    assert row["initial_version"] == adoptions[0]["previous"] == "empty"
    assert row["frozen_version"] == adoptions[1]["version"] != adoptions[0]["version"]
    change, = adoptions[1]["changes"]
    assert change["previous"] == adoptions[0]["changes"][0]["current"]
    assert change["current"]["source"] == extracts[1]["source"]
    assert (workspace / change["previous"]["path"] / "SKILL.md").read_text() == markdown(V1)
    assert (workspace / change["current"]["path"] / "SKILL.md").read_text() == markdown(V2)
    assert (workspace / invalid["path"] / "SKILL.md").read_text() == markdown("")
    routes = [d["data"] for d in decisions if d["kind"] == "skillnet_route"]
    assert [r["version"] for r in routes] == ["empty", adoptions[0]["version"], *[row["frozen_version"]] * 2]
    assert routes[1]["selected"][0]["path"] == change["previous"]["path"]
    for route in routes[2:]:
        selected, = route["selected"]
        assert selected["path"] == valid["path"]
        assert selected["sha256"] == sha256(markdown(V2).encode()).hexdigest()
        assert set(route["source_versions"]) == {NAME, "unrelated"}

    calls = [json.loads(line) for line in (directory / "calls.jsonl").read_text().splitlines()]
    assert len(server.requests) == len(calls)
    for request, call in zip(server.requests, calls, strict=True):
        raw = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        assert call["request"]["sha256"] == sha256(raw).hexdigest()
        assert request["thinking"] == {"type": "disabled"}
    roles = [c["role"] for c in calls if c["bucket"] != "environment"]
    assert roles == [
        "answer", "skillnet.metadata", "skillnet.generate", "skillnet.generate",
        "skillnet.route", "answer", "skillnet.metadata", "skillnet.generate", "skillnet.generate", "skillnet.generate",
        "skillnet.route", "skillnet.route", "answer", "skillnet.route", "skillnet.route", "answer",
    ]
    for bucket, count in (("learning_answer", 3), ("learning_update", 7), ("terminal", 6)):
        assert row["costs"][bucket]["calls"] == count
        assert row["costs"][bucket]["total_tokens"] == count * 18
    requests = [body for body in server.requests if body["model"] == MODEL]
    assert len(requests[0]["messages"]) == 2
    assert requests[5]["messages"][1]["content"] == markdown(V1)
    assert requests[-6:-3] == requests[-3:]
    catalog = json.loads(requests[-3]["messages"][1]["content"])["candidates"]
    assert [item["id"] for item in catalog] == [NAME, "unrelated"]
    listing, source, relations, denied = requests[-2]["messages"][-4:]
    assert "index.md" in listing["content"] and V2 in source["content"]
    assert relations["content"] == "[]" and denied["content"].startswith("Error:")
    assert requests[-1]["messages"][1]["content"] == markdown(V2)
    assert "Unselected text" not in json.dumps(requests[-1])
    for text in ("private", "u_sched:", "The room fits eight.", "First test only"):
        assert text not in json.dumps(requests, ensure_ascii=False)


def test_retries_do_not_restart_generation_or_publish_failed_files(tmp_path, upstream):
    replies = iter([
        "{}", metadata(NAME, "backup"), package(""), "missing file",
        chat_completion("", model=MODEL, finish_reason="length"), package(V1),
        *["broken"] * 4, SELECTION.replace(NAME, "unknown"), SELECTION, "Done",
    ])
    evidence = []

    def control(body):
        answer = next(replies)
        return chat_completion(answer, model=MODEL) if isinstance(answer, str) else answer

    async def run(server):
        config = settings(server).model_copy(update={"max_retries": 3})
        async with ModelServices(config, config) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await upstream.init(resources)
            events = (Message(kind="user", content="Plan a meeting", turn=1),)
            with models.scope("learning", purpose="update"):
                receipt = await learn(learner, resources, events)
                assert receipt.reason == "partial"
            frozen = await learner.freeze()
            with models.scope("terminal"):
                turn = Turn(resources.person_ref, "test", 1, 5, events, (), lambda: 0, None)
                assert await (await frozen.open_session()).respond(turn) == "Done"
            await resources.aclose()
            return models.records

    with LocalOpenAIServer(control) as server:
        calls = asyncio.run(run(server))
    assert [c["attempt"] for c in calls] == [1, 2, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 1]
    prompts = [r["messages"][-1]["content"] for r in server.requests]
    assert "previous metadata was invalid" not in prompts[0] and "previous metadata was invalid" in prompts[1]
    assert "no instructions" in prompts[3] and "no instructions" not in prompts[4]
    assert "No FILE blocks" in prompts[4] and prompts[4] == prompts[5]
    assert "previous package" not in prompts[6]
    assert all(prompt.count("No FILE blocks") == 1 for prompt in prompts[7:10])
    assert V1 in str(server.requests[-1]["messages"])
    assert [r["data"]["role"] for r in evidence if r["kind"] == "method_output_skipped"] == ["skillnet.generate"]


def test_concurrent_packages_keep_metadata_order_and_retry_independently(tmp_path, upstream, monkeypatch):
    started = asyncio.Barrier(3)
    second_done = asyncio.Event()
    send = httpx.AsyncHTTPTransport.handle_async_request
    first_attempts = 0
    evidence = []

    async def overlap(transport, request):
        if request.headers["X-DreamSkill-Attempt"] == "1" and b"**Skill Name:**" in request.content:
            await asyncio.wait_for(started.wait(), timeout=5)
            if b"Original instruction" in request.content:
                await asyncio.wait_for(second_done.wait(), timeout=5)
        return await send(transport, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", overlap)

    def control(body):
        nonlocal first_attempts
        text = body["messages"][1]["content"]
        if "**Skill Name:**" not in text:
            answer = metadata(NAME, NAME, "backup").replace(DESCRIPTION, "Original instruction", 1)
        elif "Original instruction" in text:
            first_attempts += 1
            answer = "invalid" if first_attempts == 1 else package(V1)
        elif "**Skill Name:** backup" in text:
            return chat_completion(package("Truncated", "backup"), model=MODEL, finish_reason="length")
        else:
            answer = package(V2)
        return chat_completion(answer, model=MODEL)

    def record(call):
        if call["role"] == "skillnet.generate" and call["status"] == "succeeded":
            second_done.set()

    async def run(server):
        config = settings(server).model_copy(update={
            "concurrency": 8, "max_retries": 3, "max_completion_tokens": 32768,
            "loopback_attempt_headers": True, "trust_env": False,
        })
        async with ModelServices(config, config, record=record) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=evidence.append)
            learner = await upstream.init(resources)
            with models.scope("learning", purpose="update"):
                receipt = await learn(learner, resources, (Message(kind="user", content="Plan a meeting", turn=1),))
            assert receipt.reason == "partial"
            snapshot = await learner.freeze()
            assert set(snapshot.skills) == {NAME}
            assert (resources.workspace / snapshot.skills[NAME]["path"] / "SKILL.md").read_text() == markdown(V2)
            await resources.aclose()
            return models.records

    with LocalOpenAIServer(control) as server:
        calls = asyncio.run(run(server))
    assert len(server.requests) == len(calls) == 8
    assert all(body["max_tokens"] == 32768 for body in server.requests)
    originals = [b["messages"] for b in server.requests if "Original instruction" in b["messages"][1]["content"]]
    assert len(originals) == 2
    assert "No FILE blocks" not in str(originals[0]) and "No FILE blocks" in str(originals[1])
    assert all("No FILE blocks" not in str(b) for b in server.requests if b["messages"] != originals[1])
    drafts = [c for c in calls if c["role"] == "skillnet.generate"]
    assert sorted([c["attempt"] for c in drafts if c["call_id"] == key]
                  for key in {c["call_id"] for c in drafts}) == [[1], [1, 2], [1, 2, 3, 4]]
    first, second, failed = next(e["data"]["candidates"] for e in evidence if e["kind"] == "skillnet_extraction")
    assert "/1/2/" in first["path"] and "/2/1/" in second["path"]
    assert failed["status"] == "generation_failed" and failed["error"] == "No complete output"
