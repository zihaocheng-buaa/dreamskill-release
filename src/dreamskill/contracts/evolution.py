"""Evidence from a draft and any subsequent review and behavioral trials."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from dreamskill.config import PositiveInt, StrictBool
from dreamskill.contracts.conversation import Contract, Identifier, NonnegativeInt
from dreamskill.contracts.library import StorageID
from dreamskill.contracts.types import Candidate, RunFailure, SkillSelection


class SkillReview(Contract):
    issues: list[Identifier]
    no_learning_reason: Identifier | None


class ValidationTaskOutput(Contract):
    request: Identifier | None
    selection_expected: StrictBool | None
    task_checks: list[Identifier]
    preference_checks: list[Identifier]
    untested: list[Identifier]
    limitation: Identifier | None

    @model_validator(mode="after")
    def check_task(self) -> Self:
        if self.request is None:
            if self.limitation is None:
                raise ValueError("explain why no supported choice can be tested")
            if self.selection_expected is not None or self.task_checks or self.preference_checks:
                raise ValueError("a missing request cannot have selection expectations or checks")
        elif self.limitation is not None or not self.task_checks or not self.preference_checks:
            raise ValueError("a request requires task and preference checks and a null limitation")
        return self


class CriterionResult(Contract):
    criterion_id: Identifier
    score: Annotated[int, Field(strict=True, ge=0, le=1)] | None
    reason: Identifier


class JudgeOutput(Contract):
    criterion_results: Annotated[list[CriterionResult], Field(min_length=1)]


class TrialDiagnosis(Contract):
    diagnosis: Identifier
    candidate_sound: StrictBool
    revision_feedback: Identifier | None

    @model_validator(mode="after")
    def check_feedback(self) -> Self:
        if self.candidate_sound and self.revision_feedback is not None:
            raise ValueError("a sound candidate must have null revision_feedback")
        return self


class EvolutionTrial(Contract):
    repeat_index: NonnegativeInt
    selection: SkillSelection
    selected_target: StrictBool | None = None
    selection_matched: StrictBool | None = None
    respond_call_id: StorageID | None = None
    response: str | None = None
    judge_call_id: StorageID | None = None
    judge: JudgeOutput | None = None
    preference_passed: StrictBool | None = None
    status: Literal["selection_failed", "execution_failed", "judge_failed", "invalid_score", "unscorable", "scored"]
    error: RunFailure | None = None

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        if (self.selection.status == "failed") != (self.status == "selection_failed"):
            raise ValueError("trial status differs from selection outcome")
        executed = self.status not in {"selection_failed", "execution_failed"}
        if executed != (self.response is not None):
            raise ValueError("a response is required exactly when execution succeeded")
        judged = self.status in {"scored", "unscorable"}
        if judged != (self.judge is not None) or judged == (self.error is not None):
            raise ValueError("judge/error fields differ from trial status")
        if (self.status == "scored") != (self.preference_passed is not None):
            raise ValueError("a preference result is required exactly when the trial is scored")
        return self


class EvolutionRound(Contract):
    round_number: PositiveInt
    draft_call_id: StorageID | None = None
    candidate: Candidate | None = None
    review_call_id: StorageID | None = None
    review: SkillReview | None = None
    task_generation_call_id: StorageID | None = None
    task: ValidationTaskOutput | None = None
    trials: list[EvolutionTrial] = []
    diagnosis_call_id: StorageID | None = None
    diagnosis: TrialDiagnosis | None = None
    passed: StrictBool | None = False
    reason: Identifier = "Verification incomplete."
    revision_feedback: Identifier | None = None
    error: RunFailure | None = None
