"""Replay original static messages through the production learner and responder over HTTP."""

import asyncio

import pytest

from benchmark.data import Message
from benchmark.systems import DreamSkill, Event
from dreamskill import AppConfig, TokenUsage, read_run
from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import create, decisions, draft, review, skip
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.mark.parametrize("unit,calls", [("snippet", 1), ("turn", 2)])
@pytest.mark.parametrize("recognition", ["evidence", "empty", "failed"])
def test_adapter_runs_native_learning_and_answering_with_original_prefix(tmp_path, monkeypatch, unit, calls, recognition):
    monkeypatch.setenv("STATIC_KEY", "static-loopback-key")
    source = [
        Message(message_id="u0", role="user", content="  A source request  "),
        Message(message_id="a0", role="assistant", content="An original answer"),
        Message(message_id="u1", role="user", content="Revise that answer\n"),
        Message(message_id="a1", role="assistant", content="An original revision"),
    ]

    def handler(request):
        body = request.body
        if body["model"] == "responder":
            return JsonResponse(body=chat_completion("isolated evaluation answer", model="responder"))
        if recognition == "failed":
            return JsonResponse(body={"error": {"message": "Decision unavailable"}}, status=503)
        kind = body["response_format"]["json_schema"]["name"]
        if kind == "DecisionOutput":
            session = model_input(body)["sessions"][0]
            refs = [m["message_id"] for m in session["messages"] if m["role"] == "user"]
            changes = [create(f"Topic {ref}", ref) for ref in refs] if recognition == "evidence" else [skip()]
            output = decisions(*changes)
        elif kind == "CandidateDraft":
            output = draft()
        else:
            assert kind == "SkillReview"
            output = review() | {"no_learning_reason": "The request has no lasting preference."}
        return JsonResponse(body=chat_completion(output, model="learner"))

    async def exercise():
        initial = await adapter.start_session("p", tmp_path / "adapter")
        records = []
        for msg in source:
            if msg.message_id == "a1":
                reply = (await adapter.step(Event(kind="probe", snippet_id="s", before_message_id="a1"))).reply
                assert reply.response == "isolated evaluation answer"
                assert reply.snapshot == initial
                use_run = read_run(reply.native_run_dir)
                assert use_run.usage.status == "complete"
                assert use_run.snapshot_id == initial.version
            result = await adapter.step(Event(kind="message", snippet_id="s", message=msg))
            if result.learning:
                records.append(result.learning)
        result = await adapter.step(Event(kind="snippet_end", snippet_id="s"))
        if result.learning:
            records.append(result.learning)
        assert await adapter.finish_session() == initial
        assert len(records) == calls
        assert all(r.before == r.after == initial for r in records)
        for index, record in enumerate(records):
            prefix = source[:2] if unit == "turn" and index == 0 else source
            assert record.messages == prefix
            assert record.target_user_ids == (
                [prefix[-2].message_id] if unit == "turn" else ["u0", "u1"]
            )
            native = read_run(record.native_run_dir)
            assert native.published is False
            assert record.native_decisions == [d.model_dump(mode="json") for d in native.decisions]
            if recognition == "failed":
                assert not native.decisions
                assert record.status == "failed" and record.recognized is None
                assert native.usage.status == "missing"
            else:
                assert record.status == "completed" and native.usage.status == "complete"
                expected = [[m.message_id] for m in prefix if m.role == "user"] if recognition == "evidence" else []
                assert [d.operation for d in native.decisions] == (["create"] * len(expected) if expected else ["skip"])
                assert [r.evidence for r in record.recognized] == expected
            usage = sum((read_call(path).usage for path in (native.run_dir / "calls").glob("*.json")), TokenUsage())
            assert usage == native.usage
        return records

    with local_openai_server(handler) as (url, requests):
        config = AppConfig.model_validate({
            "workspace": tmp_path / "global",
            "defaults": {"model": "learner", "base_url": url, "api_key_env": "STATIC_KEY",
                         "max_retries": 0, "max_repair_attempts": 0},
            "roles": {"responder": {"model": "responder"}},
        })
        adapter = DreamSkill(config, learn_unit=unit)
        asyncio.run(exercise())

    def stages(count):
        if recognition == "evidence":
            return ["DecisionOutput"] + ["CandidateDraft"] * count + ["SkillReview"] * count
        return ["DecisionOutput"]

    expected_stages = stages(1) + ["responder"] + stages(2) if unit == "turn" else ["responder"] + stages(2)
    assert len(requests) == len(expected_stages)
    for index, (req, stage) in enumerate(zip(requests, expected_stages, strict=True)):
        payload = model_input(req.body)
        if stage == "responder":
            assert req.body["model"] == "responder"
            assert payload == {"skills": [], "messages": [
                m.model_dump(exclude={"message_id"}) for m in source[:3]
            ]}
            continue
        assert req.body["model"] == "learner"
        assert req.body["response_format"]["json_schema"]["name"] == stage
        if stage == "DecisionOutput":
            original = source[:2] if unit == "turn" and index == 0 else source
            assert payload["sessions"][0]["messages"] == [
                m.model_dump() | ({"selected_skills": None} if m.role == "assistant" else {}) for m in original
            ]
    assert not config.workspace.exists()
