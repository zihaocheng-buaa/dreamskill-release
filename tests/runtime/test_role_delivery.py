"""Real loopback verification and seam tests for 4-role delivery, retries, repairs, usage, and concurrency."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
import pytest
import yaml

from dreamskill import (
    DataError,
    InputMessage,
    JudgeOutput,
    RoleConfig,
    SelectionReview,
    TokenUsage,
    load_config,
)
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from dreamskill.storage.runs import RunArchive, read_call
from tests.runtime.local_openai import (
    JsonResponse,
    RecordedHTTPRequest,
    SseResponse,
    chat_completion,
    local_openai_server,
    sse_chunk,
    sse_usage_chunk,
)


class TargetDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_id: str
    rationale: str


def _write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_two_endpoints_retry_and_archive(tmp_path, monkeypatch):
    """Live #62 verification: two loopback endpoints, 429 retry vs business repair, usage, and secret-free archive."""
    learner_secret = "sk-live-learner-secret-1111"
    responder_secret = "sk-live-responder-secret-2222"
    monkeypatch.setenv("LEARNER_ENDPOINT_KEY", learner_secret)
    monkeypatch.setenv("RESPONDER_ENDPOINT_KEY", responder_secret)

    learner_calls = 0

    def learner_handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        nonlocal learner_calls
        learner_calls += 1
        model = req.body["model"]
        if learner_calls == 1:
            return JsonResponse(
                body={"error": {"message": f"rate limited for {learner_secret}", "type": "rate_limit_error"}},
                status=429,
                headers={"retry-after-ms": "1"},
            )
        if learner_calls == 2:
            return SseResponse(chunks=[
                sse_chunk(model=model, completion_id="lr-1", role="assistant", reasoning_content="Initial "),
                sse_chunk(model=model, completion_id="lr-1", reasoning_content="guess."),
                sse_chunk(model=model, completion_id="lr-1", content='{"target_id": "skill-missing", '),
                sse_chunk(model=model, completion_id="lr-1", content='"rationale": "first pass"}'),
                sse_chunk(model=model, completion_id="lr-1", finish_reason="stop"),
            ])
        return SseResponse(chunks=[
            sse_chunk(model=model, completion_id="lr-2", role="assistant", reasoning_content="Corrected "),
            sse_chunk(model=model, completion_id="lr-2", reasoning_content=f"using {responder_secret}."),
            sse_chunk(model=model, completion_id="lr-2", content='{"target_id": "skill-alpha", '),
            sse_chunk(model=model, completion_id="lr-2", content='"rationale": "valid target"}'),
            sse_chunk(model=model, completion_id="lr-2", finish_reason="stop"),
            sse_usage_chunk(model=model, completion_id="lr-2", prompt_tokens=50, completion_tokens=16, total_tokens=66),
        ])

    def responder_handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(
            "Concise summary delivered.",
            model=req.body["model"],
            reasoning_content=f"hidden reasoning echoing {learner_secret}",
            usage={"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        ))

    with (
        local_openai_server(learner_handler, base_path="/ep-a/v1") as (url_a, reqs_a),
        local_openai_server(responder_handler, base_path="/ep-b/v1") as (url_b, reqs_b),
    ):
        cfg_path = _write_config(
            tmp_path,
            {
                "workspace": "ws",
                "defaults": {
                    "base_url": url_a,
                    "api_key_env": "LEARNER_ENDPOINT_KEY",
                    "model": "model-learner",
                    "stream": True,
                    "reasoning_effort": "low",
                    "output_mode": "native",
                    "timeout_seconds": 15,
                    "max_retries": 1,
                    "max_repair_attempts": 2,
                },
                "roles": {
                    "learner": {},
                    "responder": {
                        "base_url": url_b,
                        "api_key_env": "RESPONDER_ENDPOINT_KEY",
                        "model": "model-responder",
                        "stream": False,
                        "temperature": 0.2,
                        "reasoning_effort": "medium",
                        "max_retries": 0,
                        "max_repair_attempts": 0,
                    },
                },
            },
        )
        config = load_config(cfg_path)
        archive = RunArchive.create(config.runs_dir, run_id="run-two-endpoints")

        allowed = {"skill-alpha", "skill-beta"}

        def validate_target(value: TargetDecision) -> None:
            if value.target_id not in allowed:
                raise DataError(f"Unknown target_id {value.target_id!r}; allowed: {', '.join(sorted(allowed))}")

        async def execute() -> tuple[TargetDecision, str, TokenUsage, dict[str, RoleConfig]]:
            async with ModelRuntime(config, archive=archive) as runtime:
                decision = await runtime.structured(
                    "learner",
                    [
                        ChatMessage(role="system", content="Return a TargetDecision referencing an existing skill."),
                        ChatMessage(role="user", content="Pick a skill for weekly summaries."),
                    ],
                    TargetDecision,
                    validate=validate_target,
                    call=CallSpec(call_id="call-learner", kind="learn", stage="decision", action="decide"),
                )
                reply = await runtime.text(
                    "responder",
                    [
                        ChatMessage(role="system", content="Answer concisely."),
                        InputMessage(role="user", content="Context question."),
                        InputMessage(role="assistant", content="Context answer."),
                        InputMessage(role="user", content="Final request."),
                    ],
                    call=CallSpec(call_id="call-responder", kind="use", stage="use", action="respond"),
                )
                return decision, reply, runtime.usage, runtime.effective_roles

        decision, reply, total_usage, effective_roles = asyncio.run(execute())

    assert len(reqs_a) == 3
    assert all(r.path == "/ep-a/v1/chat/completions" for r in reqs_a)
    assert all(r.headers["authorization"] == f"Bearer {learner_secret}" for r in reqs_a)
    assert all(r.body["model"] == "model-learner" for r in reqs_a)
    assert all(r.body["stream"] is True and r.body["stream_options"] == {"include_usage": True} for r in reqs_a)
    assert all(r.body["reasoning_effort"] == "low" and "temperature" not in r.body for r in reqs_a)
    assert all(r.body["response_format"]["type"] == "json_schema" for r in reqs_a)
    assert reqs_a[0].body["response_format"]["json_schema"]["strict"] is True

    repair_messages = reqs_a[2].body["messages"]
    assert any(m["role"] == "assistant" and "skill-missing" in (m.get("content") or "") for m in repair_messages)
    assert any(
        m["role"] == "user" and "skill-missing" in str(m.get("content")) and "skill-alpha" in str(m.get("content"))
        for m in repair_messages
    )
    assert decision == TargetDecision(target_id="skill-alpha", rationale="valid target")

    assert len(reqs_b) == 1
    req_b = reqs_b[0]
    assert req_b.path == "/ep-b/v1/chat/completions"
    assert req_b.headers["authorization"] == f"Bearer {responder_secret}"
    assert req_b.body["model"] == "model-responder"
    assert req_b.body["stream"] is False and "stream_options" not in req_b.body
    assert req_b.body["temperature"] == 0.2 and req_b.body["reasoning_effort"] == "medium"
    assert "response_format" not in req_b.body and "tools" not in req_b.body
    assert [m["role"] for m in req_b.body["messages"]] == ["system", "user", "assistant", "user"]
    assert reply == "Concise summary delivered."

    learner_path = archive.run_dir / "calls" / "call-learner.json"
    responder_path = archive.run_dir / "calls" / "call-responder.json"
    learner_raw = learner_path.read_text(encoding="utf-8")
    responder_raw = responder_path.read_text(encoding="utf-8")
    for raw_text in (learner_raw, responder_raw):
        assert learner_secret not in raw_text
        assert responder_secret not in raw_text

    learner_rec = read_call(learner_path)
    assert learner_rec.status == "succeeded"
    assert learner_rec.role == "learner" and learner_rec.stage == "decision" and learner_rec.action == "decide"
    assert learner_rec.result == {"target_id": "skill-alpha", "rationale": "valid target"}
    assert len(learner_rec.attempts) == 2

    first_attempt, second_attempt = learner_rec.attempts
    assert first_attempt.attempt_number == 1 and first_attempt.http_attempts == 2
    assert [(h.retry_count, h.status_code, h.usage.status) for h in first_attempt.transport_attempts] == [
        (0, 429, "missing"),
        (1, 200, "missing"),
    ]
    assert first_attempt.status == "failed" and first_attempt.error is not None
    assert first_attempt.error.kind == "invalid_output" and "skill-missing" in first_attempt.error.message
    assert first_attempt.parsed_output == {"target_id": "skill-missing", "rationale": "first pass"}
    assert first_attempt.reasoning_provided is True and first_attempt.reasoning_content == "Initial guess."
    assert first_attempt.usage == TokenUsage(calls=2, missing_usage_calls=2)

    assert second_attempt.attempt_number == 2 and second_attempt.http_attempts == 1
    assert [(h.retry_count, h.status_code, h.usage.status) for h in second_attempt.transport_attempts] == [
        (0, 200, "complete"),
    ]
    assert second_attempt.status == "succeeded" and second_attempt.error is None
    assert second_attempt.repair_feedback is not None and "skill-missing" in second_attempt.repair_feedback
    assert second_attempt.reasoning_provided is True and "[REDACTED]" in (second_attempt.reasoning_content or "")
    assert second_attempt.usage == TokenUsage(
        calls=1, missing_usage_calls=0, input_tokens=50, output_tokens=16, total_tokens=66
    )
    assert learner_rec.usage == TokenUsage(
        calls=3, missing_usage_calls=2, input_tokens=50, output_tokens=16, total_tokens=66
    )
    assert learner_rec.usage.status == "partial"

    responder_rec = read_call(responder_path)
    assert responder_rec.status == "succeeded" and responder_rec.result == "Concise summary delivered."
    assert len(responder_rec.attempts) == 1 and responder_rec.attempts[0].http_attempts == 1
    assert responder_rec.attempts[0].reasoning_provided is True
    assert "[REDACTED]" in (responder_rec.attempts[0].reasoning_content or "")
    assert responder_rec.usage == TokenUsage(
        calls=1, missing_usage_calls=0, input_tokens=12, output_tokens=6, total_tokens=18
    )
    assert responder_rec.usage.status == "complete"

    assert total_usage == TokenUsage(calls=4, missing_usage_calls=2, input_tokens=62, output_tokens=22, total_tokens=84)
    assert set(effective_roles) == {"learner", "responder"}


def test_all_four_roles_tool_streaming_nonstream_and_profile_forwarding(tmp_path, monkeypatch):
    """Verify tool SSE fragment assembly + repair, non-stream tool & native, explicit effort='none'/temp=0, and all 4 roles."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shared-role-key")
    tool_turn = 0

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        nonlocal tool_turn
        model = req.body["model"]
        if model == "model-selector-tool-stream":
            tool_turn += 1
            if tool_turn == 1:
                return SseResponse(chunks=[
                    sse_chunk(model=model, completion_id="ts-1", role="assistant", tool_calls=[
                        {"index": 0, "id": "call_t1", "type": "function", "function": {"name": "Selection", "arguments": ""}},
                    ]),
                    sse_chunk(model=model, completion_id="ts-1", tool_calls=[
                        {"index": 0, "function": {"name": "Review", "arguments": '{"skill_ids":["unknown-'}},
                    ]),
                    sse_chunk(model=model, completion_id="ts-1", tool_calls=[
                        {"index": 0, "function": {"arguments": 'name"]}'}},
                    ]),
                    sse_chunk(model=model, completion_id="ts-1", finish_reason="tool_calls"),
                    sse_usage_chunk(model=model, completion_id="ts-1", prompt_tokens=20, completion_tokens=10),
                ])
            if tool_turn == 2:
                return SseResponse(chunks=[
                    sse_chunk(model=model, completion_id="ts-2", role="assistant", tool_calls=[
                        {"index": 0, "id": "call_t2", "type": "function", "function": {"name": "SelectionReview", "arguments": '{"skill_ids": BROKEN'}},
                    ]),
                    sse_chunk(model=model, completion_id="ts-2", finish_reason="tool_calls"),
                ])
            if tool_turn == 3:
                return SseResponse(chunks=[
                    sse_chunk(model=model, completion_id="ts-3", role="assistant", content="Forgot to invoke tool."),
                    sse_chunk(model=model, completion_id="ts-3", finish_reason="stop"),
                ])
            return SseResponse(chunks=[
                sse_chunk(model=model, completion_id="ts-4", role="assistant", tool_calls=[
                    {"index": 0, "id": "call_t4", "type": "function", "function": {
                        "name": "SelectionReview",
                        "arguments": json.dumps({"skill_ids": ["weekly"]}),
                    }},
                ]),
                sse_chunk(model=model, completion_id="ts-4", finish_reason="tool_calls"),
                sse_usage_chunk(model=model, completion_id="ts-4", prompt_tokens=40, completion_tokens=14, total_tokens=54),
            ])
        if model == "model-judge-tool-ns":
            return JsonResponse(body=chat_completion(
                None,
                model=model,
                finish_reason="tool_calls",
                tool_calls=[{
                    "id": "call_j1",
                    "type": "function",
                    "function": {
                        "name": "JudgeOutput",
                        "arguments": json.dumps({
                            "status": "scored",
                            "criterion_results": [{"criterion_id": "c1", "score": 1, "reason": "met"}],
                            "reason": None,
                        }),
                    },
                }],
                usage={"prompt_tokens": 18, "completion_tokens": 9, "total_tokens": 27},
            ))
        if model == "gpt-5":
            return JsonResponse(body=chat_completion(
                {"target_id": "weekly", "rationale": "nonstream native"},
                model=model,
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ))
        return SseResponse(chunks=[
            sse_chunk(model=model, role="assistant", reasoning_content="PRIVATE_COT"),
            sse_chunk(model=model, content="Visible "),
            sse_chunk(model=model, content="answer."),
            sse_chunk(model=model, finish_reason="stop"),
            sse_usage_chunk(model=model, prompt_tokens=8, completion_tokens=4, total_tokens=12),
        ])

    with local_openai_server(handler) as (url, requests):
        cfg_path = _write_config(
            tmp_path,
            {
                "workspace": "ws",
                "defaults": {"base_url": url, "timeout_seconds": 15, "max_retries": 0},
                "roles": {
                    "learner": {
                        "model": "gpt-5",
                        "stream": False,
                        "output_mode": "native",
                        "temperature": 0.0,
                        "reasoning_effort": "none",
                    },
                    "skill_selector": {
                        "model": "model-selector-tool-stream",
                        "stream": True,
                        "output_mode": "tool",
                        "max_repair_attempts": 4,
                    },
                    "responder": {"model": "model-responder-stream", "stream": True},
                    "response_judge": {
                        "model": "model-judge-tool-ns",
                        "stream": False,
                        "output_mode": "tool",
                    },
                },
            },
        )
        config = load_config(cfg_path)
        archive = RunArchive.create(config.runs_dir, run_id="run-four-roles")

        def validate_selection(review: SelectionReview) -> None:
            if review.skill_ids != ["weekly"]:
                raise ValueError(f"expected ['weekly'], got {review.skill_ids!r}")

        async def run_all():
            async with ModelRuntime(config, archive=archive) as runtime:
                with pytest.raises(DataError, match="responder"):
                    await runtime.structured(
                        "responder",
                        [{"role": "user", "content": "hi"}],
                        TargetDecision,
                        call=CallSpec(call_id="bad-resp", kind="use", stage="use", action="respond"),
                    )
                dec = await runtime.structured(
                    "learner",
                    [{"role": "system", "content": "Decide."}, {"role": "user", "content": "Pick."}],
                    TargetDecision,
                    call=CallSpec(call_id="c-learner", kind="learn", stage="decision", action="decide"),
                )
                sel = await runtime.structured(
                    "skill_selector",
                    [{"role": "system", "content": "Select."}, {"role": "user", "content": "Catalog."}],
                    SelectionReview,
                    validate=validate_selection,
                    call=CallSpec(call_id="c-select", kind="use", stage="use", action="select"),
                )
                resp = await runtime.text(
                    "responder",
                    [{"role": "system", "content": "Reply."}, {"role": "user", "content": "Hello."}],
                    call=CallSpec(call_id="c-resp", kind="use", stage="use", action="respond"),
                )
                judge = await runtime.structured(
                    "response_judge",
                    [{"role": "system", "content": "Judge."}, {"role": "user", "content": "Score."}],
                    JudgeOutput,
                    call=CallSpec(
                        call_id="c-judge",
                        kind="learn",
                        stage="verification",
                        action="judge",
                        decision_id="d0",
                        round_number=1,
                        task_id="q-pos",
                        repeat_index=0,
                    ),
                )
                return dec, sel, resp, judge

        dec, sel, resp, judge = asyncio.run(run_all())

    assert dec == TargetDecision(target_id="weekly", rationale="nonstream native")
    assert sel.skill_ids == ["weekly"]
    assert resp == "Visible answer." and "PRIVATE_COT" not in resp
    assert judge.status == "scored" and judge.criterion_results[0].score == 1

    learner_req = requests[0].body
    assert learner_req["model"] == "gpt-5" and learner_req["temperature"] == 0.0
    assert learner_req["reasoning_effort"] == "none" and learner_req["stream"] is False

    sel_reqs = [r for r in requests if r.body["model"] == "model-selector-tool-stream"]
    assert len(sel_reqs) == 4
    assert "response_format" not in sel_reqs[0].body
    assert sel_reqs[0].body["tools"][0]["function"]["name"] == "SelectionReview"
    assert sel_reqs[0].body["tools"][0]["function"]["strict"] is True
    parameters = sel_reqs[0].body["tools"][0]["function"]["parameters"]
    assert parameters["type"] == "object" and parameters["required"] == ["skill_ids"]
    assert sel_reqs[0].body["tool_choice"] == "required"
    sel_rec = read_call(archive.run_dir / "calls" / "c-select.json")
    assert len(sel_rec.attempts) == 4
    assert sel_rec.attempts[0].tool_calls[0]["name"] == "SelectionReview"
    assert sel_rec.attempts[0].usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=20, output_tokens=10, total_tokens=30)
    assert sel_rec.attempts[1].usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert sel_rec.attempts[2].usage == TokenUsage(calls=1, missing_usage_calls=1)
    assert sel_rec.attempts[3].usage == TokenUsage(calls=1, missing_usage_calls=0, input_tokens=40, output_tokens=14, total_tokens=54)
    assert sel_rec.usage == TokenUsage(calls=4, missing_usage_calls=2, input_tokens=60, output_tokens=24, total_tokens=84)

    judge_rec = read_call(archive.run_dir / "calls" / "c-judge.json")
    assert judge_rec.decision_id == "d0" and judge_rec.round_number == 1
    assert judge_rec.task_id == "q-pos" and judge_rec.repeat_index == 0
    assert judge_rec.attempts[0].reasoning_provided is False and judge_rec.attempts[0].reasoning_content is None
