"""Review a candidate, then prepare a single trial from the original user evidence."""

from __future__ import annotations

from typing import Any

from dreamskill.contracts.conversation import LearningBatch
from dreamskill.contracts.evolution import ValidationTaskOutput
from dreamskill.contracts.types import Candidate
from dreamskill.drafting import DraftInput, build_draft_payload
from dreamskill.presentation import format_material
from dreamskill.prompts.verification import VERIFICATION_PROMPT
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime


def learner_messages(prompt: str, payload: dict[str, Any], batch: LearningBatch) -> tuple[ChatMessage, ChatMessage]:
    return (
        ChatMessage(role="system", content=prompt),
        ChatMessage(role="user", content=format_material(payload, batch=batch)),
    )


def candidate_payload(inputs: DraftInput, candidate: Candidate) -> dict[str, Any]:
    payload = build_draft_payload(inputs, include_revision=False)
    payload["candidate"] = candidate.skill.model_dump(
        mode="json", include={"name", "description", "content"},
    )
    if inputs.prior_skill is not None:
        payload["diff"] = candidate.change_summary
    return payload


def _normalized(request: str) -> str:
    return " ".join(request.split()).casefold()


async def generate_validation_task(
    inputs: DraftInput, runtime: ModelRuntime, *, previous_request: str | None, call: CallSpec,
) -> ValidationTaskOutput:
    payload = build_draft_payload(inputs, include_revision=False)
    if previous_request is not None:
        payload["previous_request"] = previous_request

    def check_freshness(task: ValidationTaskOutput) -> None:
        if task.request is None:
            return
        request = _normalized(task.request)
        if previous_request is not None and request == _normalized(previous_request):
            raise ValueError("the request repeats the previous trial, use a fresh situation or materials")
        if any(
            message["role"] == "user" and request == _normalized(message["content"])
            for session in payload["sessions"]
            for message in session["events" if inputs.decision.workflows else "messages"]
        ):
            raise ValueError("the request repeats a user message, use a fresh situation or materials")

    return await runtime.structured(
        "learner",
        learner_messages(VERIFICATION_PROMPT, payload, inputs.training_batch),
        ValidationTaskOutput,
        validate=check_freshness,
        call=call,
    )
