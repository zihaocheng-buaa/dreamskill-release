"""Controlled model responses for testing learn through real HTTP and storage."""

import json
from typing import Any

from tests.runtime.local_openai import (
    JsonResponse, RecordedHTTPRequest, SseResponse, chat_completion, sse_chunk, sse_usage_chunk,
)
from tests.runtime.material import model_input


CONVERSATION = {
    "conversation_id": "scope-training",
    "messages": [{
        "message_id": "m0", "role": "user",
        "content": "  TRAINING_USER: Prefer a short executive takeaway.  ",
    }],
    "feedback": [],
    "task_results": [],
}


def create(name: str = "example", ref: str = "m0") -> dict[str, Any]:
    return {
        "operation": "create", "name": name,
        "requirements": ["Use a short executive takeaway."],
        "reason": "The user asked for a short executive takeaway.",
        "evidence_refs": [ref],
    }


def edit(name: str = "example", ref: str = "m0") -> dict[str, Any]:
    return create(name, ref) | {"operation": "edit"}


def skip(name: str | None = None, ref: str = "m0") -> dict[str, Any]:
    return {
        "operation": "skip", "name": name, "requirements": [],
        "reason": "The user reads the takeaway on a phone." if name else None,
        "evidence_refs": [ref] if name else [],
    }


def decisions(*items: dict[str, Any]) -> dict[str, Any]:
    return {"decisions": list(items)}


def draft() -> dict[str, str]:
    return {
        "description": "Use when preparing executive reports.",
        "content": "## Summary\n- Open with a short executive takeaway.",
    }


def review() -> dict[str, Any]:
    return {"issues": [], "no_learning_reason": None}


def task(request: str = "Draft a quarterly report.") -> dict[str, Any]:
    return {
        "request": request, "selection_expected": True,
        "task_checks": ["Deliver a report."],
        "preference_checks": ["Open with a concise takeaway."],
        "untested": [], "limitation": None,
    }


def grade() -> dict[str, Any]:
    return {"criterion_results": [
        {"criterion_id": "T1", "score": 1, "reason": "The response delivers a report."},
        {"criterion_id": "P1", "score": 1, "reason": "It opens with a brief takeaway."},
    ]}


def diagnosis() -> dict[str, Any]:
    return {
        "diagnosis": "The candidate clearly requires a short takeaway. The agent missed it.",
        "candidate_sound": True, "revision_feedback": None,
    }


def selection(skill_ids: list[str]) -> dict[str, list[str]]:
    return {"skill_ids": skill_ids}


class LearningService:
    def __init__(self, *changes: dict[str, Any]):
        self.changes = changes
        self.decision_fails = False
        self.failed_tasks: set[str] = set()
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: RecordedHTTPRequest) -> JsonResponse:
        model = request.body["model"]
        fmt = request.body.get("response_format")
        kind = fmt["json_schema"]["name"] if fmt else "text"
        payload = model_input(request.body)
        self.requests.append((kind, payload))
        if kind == "DecisionOutput":
            if self.decision_fails:
                return JsonResponse(body={"error": {"message": "Decision service unavailable"}}, status=503)
            output = decisions(*self.changes)
        elif kind in {"WithdrawalAudit", "SingleEditAudit"}:
            output = {"withdrawals": []}
        elif kind == "CandidateDraft":
            output = draft()
        elif kind == "SkillReview":
            output = review()
        elif kind == "ValidationTaskOutput":
            if payload["decision"]["name"] in self.failed_tasks:
                return JsonResponse(body={"error": {"message": "Task service unavailable"}}, status=503)
            output = task("Summarize this week's operations.") if payload.get("previous_request") else task()
        elif kind == "SelectionReview":
            names = {change["name"] for change in self.changes}
            output = selection([entry["skill_id"] for entry in payload["skill_catalog"] if entry["name"] in names])
        elif kind == "text":
            output = "VALIDATION_ANSWER: Executive takeaway."
        elif kind == "JudgeOutput":
            output = grade()
        elif kind == "TrialDiagnosis":
            output = diagnosis()
        else:
            raise AssertionError(f"Unexpected model output type {kind}")
        return JsonResponse(body=chat_completion(output, model=model, reasoning_content="PROVIDER_REASONING"))


def sse_json(payload: dict[str, Any], *, model: str, completion_id: str) -> SseResponse:
    encoded = json.dumps(payload, ensure_ascii=False)
    mid = len(encoded) // 2
    return SseResponse(
        chunks=[
            sse_chunk(model=model, completion_id=completion_id, role="assistant", content=encoded[:mid]),
            sse_chunk(model=model, completion_id=completion_id, content=encoded[mid:]),
            sse_chunk(model=model, completion_id=completion_id, finish_reason="stop"),
            sse_usage_chunk(model=model, completion_id=completion_id, prompt_tokens=100, completion_tokens=50),
        ]
    )
