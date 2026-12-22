"""Review the text before testing behavior through independent production use calls."""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any

from dreamskill.config import DataError, VerificationConfig
from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.evolution import EvolutionRound, EvolutionTrial, SkillReview
from dreamskill.contracts.library import LibraryState
from dreamskill.contracts.runs import CallAction
from dreamskill.contracts.types import Candidate
from dreamskill.drafting import DraftInput
from dreamskill.execution import respond
from dreamskill.judge import judge
from dreamskill.prompts.verification import REVIEW_PROMPT
from dreamskill.runtime import CallSpec, ModelCallError, ModelRuntime
from dreamskill.selection import select
from dreamskill.verification.tasks import candidate_payload, generate_validation_task, learner_messages
from dreamskill.verification.verdict import diagnose, preference_passed


async def verify_round(
    inputs: DraftInput,
    candidate: Candidate,
    library: LibraryState,
    runtime: ModelRuntime,
    verification: VerificationConfig,
    *,
    previous: EvolutionRound | None = None,
) -> EvolutionRound:
    if candidate.decision_id != inputs.decision.decision_id or candidate.round_number != inputs.round_number:
        raise DataError("candidate must match the decision and round being reviewed")
    if (candidate.skill.skill_id != inputs.target_skill_id or candidate.skill.name != inputs.decision.name
            or candidate.skill not in library.skills):
        raise DataError("trial library must contain the exact candidate for the decision target")
    prior = inputs.prior_skill
    if candidate.parent_version != (prior.version if prior is not None else None):
        raise DataError("candidate parent must match the reviewed prior version")
    if prior is not None and candidate.skill.version == prior.version:
        raise DataError("an edit must advance the candidate version")
    if (previous.candidate if previous else None) != inputs.previous_draft:
        raise DataError("revision must follow the previous round for this draft")
    if not verification.enabled:
        return EvolutionRound(
            round_number=candidate.round_number, draft_call_id=candidate.call_id, candidate=candidate,
            passed=None, reason="First draft structurally valid. Internal optimization disabled.",
        )

    prefix = f"{candidate.decision_id}-r{candidate.round_number}"
    if len(prefix) > 80:
        prefix = f"{prefix[:68]}-{hashlib.sha256(prefix.encode()).hexdigest()[:10]}"

    def call(action: CallAction, index: int | None = None) -> CallSpec:
        return CallSpec(
            call_id=f"{prefix}-{action}" + (f"-{index}" if index is not None else ""),
            kind="learn",
            stage="verification",
            action=action,
            decision_id=candidate.decision_id,
            round_number=candidate.round_number,
            task_id=f"{prefix}-task" if index is not None else None,
            repeat_index=index,
        )

    review_call = call("review")
    evidence: dict[str, Any] = {
        "round_number": candidate.round_number,
        "candidate": candidate,
        "draft_call_id": candidate.call_id,
        "review_call_id": review_call.call_id,
    }
    try:
        review = await runtime.structured(
            "learner",
            learner_messages(REVIEW_PROMPT, candidate_payload(inputs, candidate), inputs.training_batch),
            SkillReview,
            call=review_call,
        )
        evidence["review"] = review
        if review.no_learning_reason is not None:
            return EvolutionRound(**evidence, reason=review.no_learning_reason)
        if review.issues:
            return EvolutionRound(
                **evidence,
                reason="Review identified a defect in the candidate.",
                revision_feedback="\n".join(review.issues),
            )

        task_call = call("generate_validation_tasks")
        evidence["task_generation_call_id"] = task_call.call_id
        task = await generate_validation_task(
            inputs,
            runtime,
            previous_request=previous.task.request if previous and previous.task else None,
            call=task_call,
        )
        evidence["task"] = task
    except ModelCallError as exc:
        reason = "Task generation failed." if "review" in evidence else "Review failed."
        return EvolutionRound(**evidence, error=exc.failure, reason=reason)

    if task.request is None:
        assert task.limitation is not None
        return EvolutionRound(**evidence, reason=task.limitation)

    messages = (InputMessage(role="user", content=task.request),)
    semaphore = asyncio.Semaphore(verification.concurrency)

    async def attempt(index: int) -> EvolutionTrial:
        async with semaphore:
            selection = await select(messages, library, runtime, call=call("select", index))
            fields: dict[str, Any] = {"repeat_index": index, "selection": selection}
            if selection.status == "failed":
                return EvolutionTrial(**fields, status="selection_failed", error=selection.error)

            selected = candidate.skill in selection.skills
            fields["selected_target"] = selected
            if task.selection_expected is not None:
                fields["selection_matched"] = selected == task.selection_expected
            response_call = call("respond", index)
            fields["respond_call_id"] = response_call.call_id
            try:
                answer = await respond(messages, selection.skills, runtime, call=response_call)
            except ModelCallError as exc:
                return EvolutionTrial(**fields, status="execution_failed", error=exc.failure)

            judge_call = call("judge", index)
            fields.update(response=answer, judge_call_id=judge_call.call_id)
            try:
                judgment = await judge(task, answer, runtime, call=judge_call)
            except ModelCallError as exc:
                invalid = exc.kind in {"invalid_output", "repair_exhausted"}
                return EvolutionTrial(
                    **fields, status="invalid_score" if invalid else "judge_failed", error=exc.failure,
                )
            passed = preference_passed(judgment)
            return EvolutionTrial(
                **fields, status="unscorable" if passed is None else "scored",
                judge=judgment, preference_passed=passed,
            )

    running = [asyncio.create_task(attempt(index)) for index in range(verification.repeats)]
    try:
        trials = list(await asyncio.gather(*running))
    except BaseException:
        for future in running:
            future.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        raise

    evidence["trials"] = trials
    failures = [trial.error for trial in trials if trial.error is not None]
    if failures:
        failure = next(
            (error for error in failures if error.kind not in {"invalid_output", "repair_exhausted"}),
            failures[0],
        )
        return EvolutionRound(**evidence, error=failure, reason="A trial call failed. Verification incomplete.")
    if any(trial.preference_passed is None for trial in trials):
        return EvolutionRound(**evidence, reason="At least one trial lacked evidence to judge a preference.")
    if all(trial.preference_passed and trial.selection_matched is not False for trial in trials):
        return EvolutionRound(
            **evidence, passed=True, reason="All trials met the tested preferences and selection expectations.",
        )

    diagnosis_call = call("diagnose")
    evidence["diagnosis_call_id"] = diagnosis_call.call_id
    try:
        diagnosis = await diagnose(
            inputs, candidate, library, task, trials, runtime, call=diagnosis_call,
        )
    except ModelCallError as exc:
        return EvolutionRound(**evidence, error=exc.failure, reason="Diagnosis failed.")
    evidence["diagnosis"] = diagnosis
    return EvolutionRound(
        **evidence,
        passed=diagnosis.candidate_sound,
        reason=diagnosis.diagnosis,
        revision_feedback=diagnosis.revision_feedback,
    )
