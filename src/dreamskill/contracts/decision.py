"""Model-owned decision fields and validation of user evidence."""

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from dreamskill.config import DataError
from dreamskill.contracts.conversation import Contract, Identifier, LearningBatch
from dreamskill.contracts.library import LibraryState, SkillVersion


class MessageRef(Contract):
    session_id: Identifier
    message_id: Identifier


class FeedbackRef(Contract):
    session_id: Identifier
    feedback_id: Identifier


EvidenceRef = MessageRef | FeedbackRef


RequirementKind = Literal["rule", "background_context"]


class _RequirementEvidence(Contract):
    text: Identifier
    scope: Identifier
    kind: RequirementKind = "rule"
    evidence_refs: Annotated[list[EvidenceRef], Field(min_length=1)]


class RecognizedRequirement(_RequirementEvidence):
    """Archived recognition, derived from each actionable requirement in current runs."""

    context_refs: list[Identifier] = []


class Requirement(_RequirementEvidence):
    """Actionable conditional guidance: scope (when applicable) + text (how to act) + kind + user evidence."""


class DeferredRequirement(Contract):
    description: Identifier
    reason: Identifier
    evidence_refs: Annotated[list[EvidenceRef], Field(min_length=1)]


class LegacyDecision(Contract):
    """The original decision format retained for reading archived runs."""

    operation: Literal["skip", "create", "refine", "delete"]
    target_skill_id: Identifier | None
    skill_topic: Identifier
    requirements: list[Requirement]
    context_refs: Annotated[list[MessageRef], Field(min_length=1)]
    deferred_requirements: list[DeferredRequirement]
    reason: Identifier
    group_id: Identifier | None = None
    withdrawn_topics: list[Identifier] = []

    @model_validator(mode="after")
    def operation_fields(self) -> Self:
        if self.operation in {"refine", "delete"} and self.target_skill_id is None:
            raise ValueError(f"{self.operation} requires an existing target_skill_id")
        if self.operation in {"skip", "create"} and self.target_skill_id is not None:
            raise ValueError("only refine and delete may have a target_skill_id")
        if self.operation in {"skip", "delete"} and self.requirements:
            raise ValueError(f"{self.operation} requirements must be empty")
        if self.operation in {"create", "refine"} and not self.requirements:
            raise ValueError("create/refine requirements must be nonempty")
        if self.operation == "skip" and self.group_id is not None:
            raise ValueError("skip decision must have group_id=None")
        if self.operation == "skip" and self.withdrawn_topics:
            raise ValueError("skip decision must have empty withdrawn_topics")
        if self.operation in {"create", "refine"} and self.group_id is not None and not self.withdrawn_topics:
            raise ValueError(f"{self.operation} decision with non-null group_id must have nonempty withdrawn_topics")
        return self


class Preference(Contract):
    activity: Identifier
    evidence_refs: Annotated[list[Identifier], Field(min_length=1)]
    context: Identifier
    choice: Identifier


class PreferenceOutput(Contract):
    preferences: list[Preference]


class WorkflowGuidance(Contract):
    text: Identifier
    evidence_refs: Annotated[list[Identifier], Field(min_length=1)]
    context_refs: list[Identifier]

    @model_validator(mode="after")
    def distinct_refs(self) -> Self:
        refs = self.evidence_refs + self.context_refs
        if len(set(refs)) != len(refs):
            raise ValueError("cite each reference only once per step")
        return self


class WorkflowDecision(Contract):
    workflow: Identifier
    guidance: Annotated[list[WorkflowGuidance], Field(min_length=1)]
    operation: Literal["create", "edit", "skip"]
    target: Identifier | None

    @model_validator(mode="after")
    def target_required(self) -> Self:
        if self.operation != "skip" and self.target is None:
            raise ValueError(f"{self.operation} requires a target")
        return self


class WorkflowDecisionOutput(Contract):
    decisions: list[WorkflowDecision]

    @field_validator("decisions")
    @classmethod
    def trim_new_topics(cls, decisions: list[WorkflowDecision]) -> list[WorkflowDecision]:
        return [
            flow.model_copy(update={"target": flow.target.strip()})
            if flow.operation == "create" and flow.target is not None else flow
            for flow in decisions
        ]


class Decision(Contract):
    operation: Literal["create", "edit", "skip"]
    name: Identifier | None
    requirements: list[Identifier]
    reason: Identifier | None
    evidence_refs: list[Identifier]

    @model_validator(mode="after")
    def operation_fields(self) -> Self:
        if self.operation == "skip":
            if self.requirements:
                raise ValueError("skip requires empty requirements")
            if self.name is None:
                if self.reason is not None:
                    raise ValueError("a skip without a name requires null reason and empty evidence_refs")
                if not self.evidence_refs:
                    return self
                if len(self.evidence_refs) < 2 or not any(ref.startswith("withdraw:") for ref in self.evidence_refs):
                    raise ValueError("an unnamed skip can cite only a correction and its withdrawals")
        elif self.name is None or not self.requirements:
            raise ValueError(f"{self.operation} requires a name and nonempty requirements")
        if self.name is not None and (self.reason is None or not self.evidence_refs):
            raise ValueError("a named decision requires a reason and supporting evidence_refs")
        if len(self.evidence_refs) != len(set(self.evidence_refs)):
            raise ValueError("duplicate evidence_refs within a decision")
        return self


class DecisionOutput(Contract):
    decisions: Annotated[list[Decision], Field(min_length=1)]

    @field_validator("decisions", mode="before")
    @classmethod
    def distinct_citations(cls, values):
        if not isinstance(values, list):
            return values
        result = []
        for value in values:
            refs = value.get("evidence_refs") if isinstance(value, dict) else None
            if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs):
                value = dict(value, evidence_refs=list(dict.fromkeys(refs)))
            result.append(value)
        return result

    @field_validator("decisions")
    @classmethod
    def trim_new_topics(cls, decisions: list[Decision]) -> list[Decision]:
        return [
            item.model_copy(update={"name": item.name.strip()})
            if item.operation == "create" and item.name is not None else item
            for item in decisions
        ]

    @model_validator(mode="after")
    def one_decision_per_topic(self) -> Self:
        names = [decision.name for decision in self.decisions]
        if len(names) != 1 and any(d.name is None and not d.evidence_refs for d in self.decisions):
            raise ValueError("a skip without a name must be the only decision")
        if len(set(names)) != len(names):
            raise ValueError("combine all changes and explanations for the same skill into one decision")
        return self


class Addition(Decision):
    operation: Literal["create", "skip"]


class AdditionsOnly(DecisionOutput):
    decisions: Annotated[list[Addition], Field(min_length=1)]


def skills_by_name(library: LibraryState) -> dict[str, SkillVersion]:
    skills = {}
    for skill in library.skills:
        if skill.name in skills:
            raise DataError(f"ambiguous skill name in the current library: {skill.name!r}")
        skills[skill.name] = skill
    return skills


def session_reference_ids(batch: LearningBatch) -> dict[tuple[str, str, str], str]:
    """Keep unique source IDs verbatim and qualify collisions by session and role."""
    positions = {session.session_id: i for i, session in enumerate(batch.sessions, 1)}
    keys = [
        (session.session_id, message.role, message.message_id)
        for session in batch.sessions
        for message in session.messages
    ]
    keys.extend((item.session_id, "feedback", item.feedback_id) for item in batch.feedback or [])
    counts = Counter(key[2] for key in keys)
    references = {}
    for session_id, role, source_id in keys:
        ref = source_id
        if counts[ref] > 1:
            ref = f"s{positions[session_id]}:{role}:{source_id}"
            while ref in counts:
                ref = "_" + ref
        references[session_id, role, source_id] = ref
    return references


def user_references(batch: LearningBatch) -> dict[str, EvidenceRef]:
    return {
        ref: MessageRef(session_id=sid, message_id=source_id) if role == "user"
        else FeedbackRef(session_id=sid, feedback_id=source_id)
        for (sid, role, source_id), ref in session_reference_ids(batch).items()
        if role in {"user", "feedback"}
    }


def evidence_labels(batch: LearningBatch) -> dict[str, str]:
    """Shorten opaque source UUIDs only for Decision, preserving readable IDs and archive keys."""
    refs = session_reference_ids(batch)
    reserved = set(refs.values())
    reserved.update(
        ref for session in batch.sessions for message in session.messages
        for tool in message.tool_activity or () for ref in (tool.call_ref, tool.result_ref) if ref
    )
    labels = {}
    indexes = Counter()
    for (_, role, _), ref in refs.items():
        if role not in {"user", "feedback"}:
            continue
        try:
            UUID(ref)
        except ValueError:
            labels[ref] = ref
            continue
        prefix = "U" if role == "user" else "F"
        indexes[prefix] += 1
        while f"{prefix}{indexes[prefix]}" in reserved:
            indexes[prefix] += 1
        labels[f"{prefix}{indexes[prefix]}"] = ref
    return labels


def evidence_session_ids(
    references: dict[tuple[str, str, str], str], evidence_refs: Iterable[str],
) -> set[str]:
    sessions = {ref: sid for (sid, role, _), ref in references.items() if role in {"user", "feedback"}}
    try:
        return {sessions[ref] for ref in evidence_refs}
    except KeyError as exc:
        raise DataError(f"evidence must cite a user message or feedback item in this batch: {exc}") from exc


def validate_decisions(
    output: DecisionOutput, batch: LearningBatch, library: LibraryState, *, episodes: Iterable[str] = (),
) -> None:
    skills = skills_by_name(library)
    existing_names = {name.strip() for name in skills}
    context = set(episodes)
    withdrawals = {"withdraw:" + ref for ref in context}
    cited = set()
    for decision in output.decisions:
        if decision.operation == "create":
            if decision.name in existing_names:
                raise DataError(f"create requires a new skill name, already present: {decision.name!r}")
        elif decision.name is not None and decision.name not in skills:
            raise DataError(f"{decision.operation} must copy an existing skill name exactly: {decision.name!r}")
        refs = set(decision.evidence_refs)
        if decision.name is None and refs and (not refs.intersection(withdrawals) or refs.intersection(context)):
            raise DataError("an unnamed skip can cite only a current correction and withdrawn episodes")
        if refs and not refs - context - withdrawals:
            raise DataError("include a current user message or feedback item in evidence_refs")
        cited.update(refs)
    for ref in context:
        if ref in cited and "withdraw:" + ref in cited:
            raise DataError(f"cannot both rely on and withdraw episode {ref!r}")
    evidence_session_ids(session_reference_ids(batch), (
        ref for decision in output.decisions for ref in decision.evidence_refs
        if ref not in context and ref not in withdrawals
    ))
