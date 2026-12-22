"""Closed-book validation tasks and permitted judge evidence."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from dreamskill.contracts.conversation import Contract, Identifier, InputMessage, NonnegativeInt
from dreamskill.contracts.decision import EvidenceRef, MessageRef


class LearningCriterion(Contract):
    criterion_id: Identifier
    criterion: Identifier
    category: Literal["task_quality", "learned_requirement"]
    source_refs: list[EvidenceRef]
    requirement_indices: list[NonnegativeInt]
    critical: bool
    retained_rule: bool = False

    @model_validator(mode="after")
    def category_fields(self) -> Self:
        if bool(self.requirement_indices) != (self.category == "learned_requirement"):
            raise ValueError("only learned_requirement criteria need nonempty requirement_indices")
        if len(set(self.requirement_indices)) != len(self.requirement_indices):
            raise ValueError("duplicate requirement index")
        if self.category == "learned_requirement" and not self.source_refs:
            raise ValueError("learned_requirement criteria need user evidence")
        if self.retained_rule and self.category != "task_quality":
            raise ValueError("retained_rule criteria must use category='task_quality'")
        return self


def ref_key(ref: EvidenceRef) -> tuple[str, str, str]:
    if isinstance(ref, MessageRef):
        return ("message", ref.session_id, ref.message_id)
    return ("feedback", ref.session_id, ref.feedback_id)


TaskRole = Literal["positive", "restraint"]


class ScenarioTask(Contract):
    """One unprompted target-scenario positive (q+) or adjacent restraint (q-) task."""

    task_id: Identifier
    task_role: TaskRole = "positive"
    scenario_note: Identifier
    input_messages: Annotated[list[InputMessage], Field(min_length=1)]
    rubric: Annotated[list[LearningCriterion], Field(min_length=1)]

    @model_validator(mode="after")
    def valid_scenario_task(self) -> Self:
        request = self.input_messages[-1]
        if request.role != "user" or not request.content.strip():
            raise ValueError("scenario input_messages must end with a nonempty user message")
        ids = [c.criterion_id for c in self.rubric]
        if len(ids) != len(set(ids)):
            raise ValueError("criterion_id must be unique within a task")
        categories = {c.category for c in self.rubric}
        if "task_quality" not in categories:
            raise ValueError("each scenario task needs at least one task_quality criterion")
        if self.task_role == "positive" and "learned_requirement" not in categories:
            raise ValueError("positive scenario task needs at least one learned_requirement criterion")
        if self.task_role == "restraint" and "learned_requirement" in categories:
            raise ValueError("restraint scenario task must have zero learned_requirement criteria")
        for c in self.rubric:
            if c.category == "task_quality" and c.source_refs:
                raise ValueError("task_quality criteria on scenario tasks must have empty source_refs")
            if self.task_role == "restraint" and c.retained_rule:
                raise ValueError("restraint scenario task must not mark retained_rule criteria")
        return self


class JudgeRequirement(Contract):
    requirement_index: NonnegativeInt
    text: Identifier
    scope: Identifier
    evidence_refs: Annotated[list[EvidenceRef], Field(min_length=1)]


class JudgeSource(Contract):
    ref: EvidenceRef
    content: str


class JudgeContext(Contract):
    requirements: Annotated[list[JudgeRequirement], Field(min_length=1)]
    sources: Annotated[list[JudgeSource], Field(min_length=1)]
