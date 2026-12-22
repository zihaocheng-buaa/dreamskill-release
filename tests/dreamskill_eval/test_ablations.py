"""Synthetic public conversations through the normal SDK and a loopback model."""

import asyncio
from contextlib import asynccontextmanager
import json
from uuid import uuid4

import pytest

import dreamskill
from dreamskill.contracts.types import Ablation
from dreamskill.prompts.ablation import CONTEXT_APPLICATION, MEMORY_GENERATION
from dreamskill.prompts.decision import DECISION_PROMPT
from dreamskill.prompts.execution import tool_prompt
from dreamskill_eval import Experience, Message, Resources, ToolSpec, Turn
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.eval.helpers import LocalOpenAIServer, chat_completion
from tests.integration.learning_cases import create, decisions, edit, skip


def checked(variant):
    return check_method("dreamskill", {
        "decision_mode": "joint_history", "verification": {"enabled": False},
        "ablation": {"variant": variant},
    })


def entry(name, text):
    return {"description": name, "content": "## Preferences\n- " + text}


def experience(resources, content, ref):
    return Experience(
        person_ref=resources.person_ref, session_ref=uuid4().hex,
        events=(Message(kind="user", turn=1, content=content, ref=ref),),
    )


async def learn(owner, resources, content, ref="user1"):
    session = await owner.open_session()
    try:
        return await owner.learn_session(session, experience(resources, content, ref))
    finally:
        await session.aclose()


async def answer(frozen, resources, text):
    request = experience(resources, text, "query")
    session = await frozen.open_session()
    try:
        turn = Turn(resources.person_ref, request.session_ref, 1, 5, request.events, (), lambda: 0, None)
        assert await session.respond(turn) == "Done"
    finally:
        await session.aclose()


@asynccontextmanager
async def scripted(tmp_path, monkeypatch, arm, replies):
    pending, requests, records = list(replies), [], []
    monkeypatch.setenv("STUDY_FIXTURE_KEY", "offline")

    def handle(body):
        name = body.get("response_format", {}).get("json_schema", {}).get("name")
        requests.append((name, body["messages"]))
        value = pending.pop(0)
        return chat_completion(value if isinstance(value, str) else json.dumps(value), model="fixture")

    with LocalOpenAIServer(handle) as server:
        settings = ModelSettings(
            model="fixture", base_url=server.base_url, api_key_env="STUDY_FIXTURE_KEY",
            max_retries=0, temperature=1.0, thinking=False, max_completion_tokens=8192,
        )
        async with ModelServices(settings, settings) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=records.append)
            assert not checked(arm).errors
            learner = await checked(arm).init(resources)
            yield models, resources, learner, requests, records
            await resources.aclose()
    assert not pending and len(requests) == len(replies)


def test_full_frozen_bm25_pair(tmp_path, monkeypatch):
    replies = [
        decisions(create("Tickets", "user1"), create("Orchids", "user1")),
        entry("Tickets", "Book an aisle seat."), entry("Orchids", "Use filtered water."),
        {"skill_ids": ["orchids"]}, "Done", "Done", "Done", "Done",
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "full", replies) as (models, r, owner, req, records):
            with pytest.raises(RuntimeError):
                owner.paired_bm25(top_k=1, min_score=0)
            with models.scope("learning", purpose="update"):
                await learn(owner, r, "Book aisle seats. Water orchids with filtered water.")
            frozen = await owner.freeze()
            paired = owner.paired_bm25(top_k=1, min_score=0)
            assert paired.version == frozen.version and paired.library is frozen.library
            assert frozen.library.skills[0].name == "Tickets"
            with models.scope("terminal"):
                await answer(frozen, r, "Orchids")
                await answer(paired, r, "Orchids")
                assert req[-2][1] == req[-1][1] and "filtered water" in str(req[-1][1])
                assert req[-1][1][1]["content"] == CONTEXT_APPLICATION
                await answer(paired, r, "Craters")
                assert records[-1]["data"]["selected"] == {}
                await answer(owner.paired_bm25(top_k=1, min_score=1000), r, "Orchids")
                assert records[-1]["data"]["selected"] == {}
            assert [name for name, _ in req].count("SelectionReview") == 1
            isolated = Resources(models.method, workspace_root=tmp_path, record=records.append, person_ref=r.person_ref)
            restored = await checked("full").init(isolated)
            restored.restore(owner.checkpoint(), r.workspace)
            clone = restored.paired_bm25(top_k=2, min_score=0)
            assert clone.library == frozen.library and clone.resources.workspace != frozen.resources.workspace
            with pytest.raises(RuntimeError):
                await learn(restored, isolated, "Add a rule.")
            await isolated.aclose()
            assert all(v["data"]["version"] == frozen.version for v in records if v["kind"] == "dreamskill_use")

    asyncio.run(exercise())


def test_only_the_writer_changes_on_identical_evidence_and_published_text(tmp_path, monkeypatch):
    plan = create("Reports", "user1") | {"requirements": ["PLAN_ONLY"], "reason": "REASON_ONLY"}
    replies = [
        decisions(plan), entry("Reports", "The user wants a short opening."),
        {"skill_ids": ["reports"]}, "Done",
    ]

    async def run(arm):
        async with scripted(tmp_path, monkeypatch, arm, replies) as (models, resources, owner, req, _):
            with models.scope("learning", purpose="update"):
                await learn(owner, resources, "Keep the introduction to each report short.")
            frozen = await owner.freeze()
            query = experience(resources, "Find today's report.", "query")
            tool = ToolSpec(name="lookup", description="Find a report", parameters={"type": "object"})
            turn = Turn(resources.person_ref, query.session_ref, 1, 5, query.events, (tool,), lambda: 2, None)
            session = await frozen.open_session()
            with models.scope("terminal"):
                assert await session.respond(turn) == "Done"
            await session.aclose()
            return req

    full, memory = asyncio.run(run("full")), asyncio.run(run("memory"))
    assert full[0] == memory[0] and full[2:] == memory[2:]
    assert full[1][0] == memory[1][0] == "CandidateDraft"
    for label in ("PLAN_ONLY", "REASON_ONLY"):
        assert label in str(full[1]) and label not in str(memory[1])
    assert "Keep the introduction" in str(memory[1])
    assert memory[3][1][0]["content"] == tool_prompt(2)
    assert memory[3][1][1]["content"] == CONTEXT_APPLICATION


def test_declarative_memory_filters_plans_and_keeps_evidence(tmp_path, monkeypatch):
    observation = "The user moved the subject before the meeting name in that invitation."
    general = "The user wants subject first for all invitations except renewals."
    choice = create("Invitations", "user1") | {"requirements": ["PLAN_ONLY"], "reason": "HISTORY_ONLY"}
    change = edit("Invitations", "user2") | {"requirements": ["NEW_PLAN"], "reason": "NEW_REASON"}
    replies = [
        decisions(choice), entry("Invitations", observation), decisions(change),
        {"withdrawals": []}, entry("Invitations", general), {"skill_ids": ["invitations"]}, "Done",
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "memory", replies) as (models, r, owner, req, records):
            with models.scope("learning", purpose="update"):
                await learn(owner, r, "In this invitation move the subject before the meeting name.")
                await learn(owner, r, "From now on, subject first in every invitation except renewals.", "user2")
            frozen = await owner.freeze()
            assert general in frozen.library.skills[0].content
            assert req[0][1][0]["content"].startswith(DECISION_PROMPT)
            assert req[2][1][0]["content"].startswith(DECISION_PROMPT)
            assert "In this invitation move" in str(req[4])
            for index in (1, 4):
                name, messages = req[index]
                assert name == "CandidateDraft" and messages[0]["content"].startswith(MEMORY_GENERATION)
                assert all(s not in str(messages) for s in ("PLAN_ONLY", "HISTORY_ONLY", "NEW_PLAN", "NEW_REASON"))
            assert observation in str(req[4]) and "From now on" in str(req[4])
            with models.scope("terminal"):
                await answer(frozen, r, "Draft a new invitation")
            assert req[-1][1][1]["content"] == CONTEXT_APPLICATION
            assert general in str(req[-1]) and "From now on" not in str(req[-1])
            assert "HISTORY_ONLY" not in str(req[-1])
            assert records[-1]["data"]["ablation"] == "memory"

    asyncio.run(exercise())


def test_direct_combines_writes_and_preserves_edit_audit(tmp_path, monkeypatch):
    def update(name, op, text, ref):
        return dict(name=name, operation=op, draft=entry(name, text), reason=text, evidence_refs=[ref])

    replies = [
        {"updates": [update("Tickets", "create", "Aisle.", "user1"),
                     update("News", "create", "Local first.", "user1")]},
        {"updates": [update("Tickets", "edit", "Window.", "user2")]},
        {"withdrawals": []},
        {"updates": [dict(operation="skip", name=None, evidence_refs=[], reason=None, draft=None)]},
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "direct", replies) as (models, r, owner, req, records):
            with models.scope("learning", purpose="update"):
                await learn(owner, r, "Aisle seats, and local news first.")
                run = dreamskill.read_run(r.workspace / "runs" / records[-1]["data"]["run_id"])
                assert run.adopted_count == 2 and run.decision_call_id == "write"
                assert all(i.rounds[0].draft_call_id == "write" for i in run.items)
                await learn(owner, r, "Switch to window seats.", "user2")
                await learn(owner, r, "Thanks.", "user3")
            assert [name for name, _ in req] == ["DirectOutput", "DirectOutput", "SingleEditAudit", "DirectOutput"]
            library = (await owner.freeze()).library
            assert {skill.name for skill in library.skills} == {"Tickets", "News"}
            assert "Window." in next(s.content for s in library.skills if s.name == "Tickets")

    asyncio.run(exercise())


def test_create_only_rejects_edits_and_duplicate_targets(tmp_path, monkeypatch):
    replies = [
        decisions(create("Seats", "user1")), entry("Seats", "Aisle."),
        decisions(edit("Seats", "user2")), decisions(create("Seats", "user2")),
        decisions(create("Meals", "user2")), entry("Meals", "Vegetarian."),
        decisions(skip()),
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "create_only", replies) as (models, r, owner, req, _):
            with models.scope("learning", purpose="update"):
                await learn(owner, r, "Choose aisle seats.")
                original = dreamskill.read_library(owner._snapshot.config).skills[0]
                await learn(owner, r, "Add vegetarian meals.", "user2")
                await learn(owner, r, "Okay.", "user3")
            library = (await owner.freeze()).library
            assert len(library.skills) == 2 and original in library.skills
            assert req[3][0] == "AdditionsOnly" and "new skill name" in str(req[4])
            assert "create" in req[3][1][-1]["content"] and "skip" in req[3][1][-1]["content"]
            assert "SingleEditAudit" not in [name for name, _ in req]

    asyncio.run(exercise())


def test_one_shot_buffers_and_resumes_before_single_settlement(tmp_path, monkeypatch):
    replies = [
        "Done", decisions(create("Letters", "user1"), create("Notes", "user2")),
        entry("Letters", "Sign off."), entry("Notes", "Be brief."),
        {"skill_ids": ["letters", "notes"]}, "Done",
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "one_shot", replies) as (models, r, owner, req, records):
            with models.scope("learning"):
                await answer(owner, r, "Draft a letter")
            with models.scope("learning", purpose="update"):
                receipt = await learn(owner, r, "Sign off my letters.")
                assert receipt.decision == "pending" and len(req) == 1
                with pytest.raises(RuntimeError):
                    await owner.freeze()
                saved = json.loads(json.dumps(owner.checkpoint()))
                r2 = Resources(models.method, workspace_root=tmp_path, record=records.append, person_ref=r.person_ref)
                restored = await checked("one_shot").init(r2)
                restored.restore(saved, r.workspace)
                assert (await learn(restored, r2, "Keep notes brief.", "user2")).decision == "pending"
                assert len(req) == 1 and owner.version == restored.version
                assert (await restored.settle()).decision == "commit"
                with pytest.raises(RuntimeError):
                    await restored.settle()
            for _, messages in req[1:4]:
                body = messages[1]["content"]
                assert body.index("Sign off my letters") < body.index("Keep notes brief")
            frozen = await restored.freeze()
            assert len(frozen.library.skills) == 2
            with models.scope("terminal"):
                await answer(frozen, r2, "Write a short letter")
            assert "Keep notes brief" not in str(req[-1]) and "Sign off." in str(req[-1])
            await r2.aclose()

    asyncio.run(exercise())


def test_study_scope_and_defaults():
    assert "ablation" not in check_method("dreamskill", {}).settings.model_dump()
    assert check_method("dreamskill", {"ablation": {"variant": "memory"}}).errors
    assert checked("bm25").errors and checked("unknown").errors
    for args in ({}, {"top_k": 0, "min_score": 0}, {"top_k": 1, "min_score": -1}):
        with pytest.raises(ValueError):
            Ablation(variant="bm25", **args)
    with pytest.raises(ValueError):
        Ablation(variant="full", top_k=1, min_score=0)


def test_one_shot_repair_exhaustion_cannot_become_empty_success(tmp_path, monkeypatch):
    replies = [decisions(create("Letters", "missing"))] * 4

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "one_shot", replies) as (models, r, owner, req, _):
            with models.scope("learning", purpose="update"):
                await learn(owner, r, "Sign my letters.")
                with pytest.raises(dreamskill.LearningRunError):
                    await owner.settle()
                assert len(owner.checkpoint()["pending"]) == 1
                with pytest.raises(RuntimeError):
                    await owner.freeze()
            assert [name for name, _ in req] == ["DecisionOutput"] * 4

    asyncio.run(exercise())


def test_direct_repairs_malformed_draft_and_citation_before_publication(tmp_path, monkeypatch):
    good = dict(operation="create", name="News", reason="Local news first.", evidence_refs=["user1"],
                draft=entry("News", "Start with local news."))
    bad = good | {"draft": {"description": "News", "content": "unstructured"}}
    replies = [
        {"updates": [bad]}, {"updates": [good | {"evidence_refs": ["not-user"]}]},
        {"updates": [good]},
    ]

    async def exercise():
        async with scripted(tmp_path, monkeypatch, "direct", replies) as (models, r, owner, req, _):
            with models.scope("learning", purpose="update"):
                result = await learn(owner, r, "Local news first.")
            assert result.decision == "commit" and len((await owner.freeze()).library.skills) == 1
            assert "heading" in str(req[1]) and "not-user" in str(req[2])
            assert {name for name, _ in req} == {"DirectOutput"}

    asyncio.run(exercise())


def test_cannot_resume_memory_from_a_skill_arm(tmp_path, monkeypatch):
    async def exercise():
        async with scripted(tmp_path, monkeypatch, "full", []) as (models, r, owner, req, _):
            r2 = Resources(models.method, workspace_root=tmp_path, record=lambda row: None, person_ref=r.person_ref)
            memory = await checked("memory").init(r2)
            with pytest.raises(ValueError, match="another study arm"):
                memory.restore(owner.checkpoint(), r.workspace)
            with pytest.raises(RuntimeError, match="Full"):
                await memory.freeze()
                memory.paired_bm25(top_k=2, min_score=0)
            assert not req
            await r2.aclose()

    asyncio.run(exercise())


def test_ablation_prompt_format():
    from dreamskill.prompts.ablation import (
        CONTEXT_SELECTION, CREATE_ONLY, DIRECT_GENERATION, MEMORY_GENERATION,
    )

    for prompt in (CONTEXT_SELECTION, CREATE_ONLY, DIRECT_GENERATION, MEMORY_GENERATION):
        assert [row for row in prompt.splitlines() if row.startswith("# ")] == [
            "# Task", "# Instruction", "# Output Schema", "# Important Notes",
        ]
