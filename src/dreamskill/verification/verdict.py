"""Separate observed preference outcomes from evidence about candidate defects."""

from __future__ import annotations

from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.evolution import EvolutionTrial, JudgeOutput, TrialDiagnosis, ValidationTaskOutput
from dreamskill.contracts.library import LibraryState
from dreamskill.contracts.types import Candidate
from dreamskill.drafting import DraftInput
from dreamskill.judge import numbered_checks
from dreamskill.prompts.verification import DIAGNOSIS_PROMPT
from dreamskill.retrieval import recalled_skills
from dreamskill.runtime import CallSpec, ModelRuntime
from dreamskill.selection import selection_payload
from dreamskill.verification.tasks import candidate_payload, learner_messages


def preference_passed(output: JudgeOutput) -> bool | None:
    scores = [
        item.score for item in output.criterion_results if item.criterion_id.startswith("P")
    ]
    if 0 in scores:
        return False
    if not scores or None in scores:
        return None
    return True


async def diagnose(
    inputs: DraftInput, candidate: Candidate, library: LibraryState, task: ValidationTaskOutput,
    trials: list[EvolutionTrial], runtime: ModelRuntime, *, call: CallSpec,
) -> TrialDiagnosis:
    assert task.request is not None
    messages = [InputMessage(role="user", content=task.request)]
    payload = candidate_payload(inputs, candidate)
    payload["task"] = {**task.model_dump(mode="json"), **numbered_checks(task)}
    attempts = []
    for trial in trials:
        selection = trial.selection
        assert selection.retrieval is not None and trial.judge is not None
        recalled = recalled_skills(selection.retrieval, library.skills)
        attempts.append({
            "skill_catalog": selection_payload(messages, recalled)["skill_catalog"],
            "loaded_skills": [
                skill.model_dump(include={"name", "description", "content"}) for skill in selection.skills
            ],
            "selected_target": trial.selected_target,
            "selection_matched": trial.selection_matched,
            "response": trial.response,
            "criterion_results": trial.judge.model_dump(mode="json")["criterion_results"],
        })
    payload["trials"] = attempts
    return await runtime.structured(
        "learner", learner_messages(DIAGNOSIS_PROMPT, payload, inputs.training_batch), TrialDiagnosis, call=call,
    )
