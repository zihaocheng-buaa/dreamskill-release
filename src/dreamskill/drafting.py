"""Generate one complete skill from public evidence and optionally revise it."""

from __future__ import annotations

from collections.abc import Sequence
from difflib import unified_diff
import re
from typing import Annotated, Any, Literal, Self
import uuid

from pydantic import Field, model_validator

from dreamskill.config import DataError
from dreamskill.contracts.conversation import Contract, Identifier, LearningBatch
from dreamskill.contracts.decision import Decision
from dreamskill.contracts.library import LibraryState, SkillHistoryEntry, SkillVersion, StorageID
from dreamskill.contracts.runs import CallStage
from dreamskill.contracts.types import Candidate, CandidateDraft, DecisionRecord
from dreamskill.decision import session_payload
from dreamskill.draft_text import validate_text
from dreamskill.presentation import format_material
from dreamskill.prompts.ablation import MEMORY_GENERATION
from dreamskill.prompts.drafting import DRAFTING_PROMPT, WORKFLOW_DRAFTING_NOTES
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from dreamskill.storage.library import render_skill
from dreamskill.timeline import public_sessions


def derive_new_skill_id(topic: str, existing: set[str], fallback_seed: str) -> str:
    """Derive a deterministic unique StorageID slug from a skill topic."""
    words = [word for word in re.split(r"[^a-z0-9]+", topic.casefold()) if word]
    parts: list[str] = []
    length = 0
    for word in words:
        added = len(word) + (1 if parts else 0)
        if parts and length + added > 40:
            break
        parts.append(word[:40] if not parts else word)
        length += added
    slug = "-".join(parts)
    seed = re.sub(r"[^a-z0-9]+", "", fallback_seed.casefold())[-8:] or "new"
    base = slug if slug and slug[0].isalnum() else f"skill-{seed}"
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def assign_target_skill_ids(
    decisions: Sequence[DecisionRecord],
    initial: LibraryState,
) -> dict[str, str | None]:
    """Reserve IDs for new skills and retain existing targets, including history-only skips."""
    existing_ids = set(initial.snapshot.skills)
    targets: dict[str, str | None] = {}
    for decision in decisions:
        skill_id = decision.target_skill_id
        if decision.operation == "create":
            assert decision.name is not None
            skill_id = derive_new_skill_id(decision.name, existing_ids, decision.decision_id)
            existing_ids.add(skill_id)
        targets[decision.decision_id] = skill_id
    return targets


class DraftInput(Contract):
    """The original evidence plus, solely on revision, the prior attempt and feedback."""

    decision: DecisionRecord
    training_batch: LearningBatch
    representation: Literal["skill", "memory", "one_shot"] = "skill"
    observations: list[str] = []
    target_skill_id: StorageID
    prior_skill: SkillVersion | None = None
    history: list[SkillHistoryEntry] = []
    episodes: dict[Identifier, str] = {}
    round_number: Annotated[int, Field(strict=True, ge=1, le=2)] = 1
    previous_draft: Candidate | None = None
    diagnostic_feedback: Identifier | None = None

    @model_validator(mode="after")
    def validate_draft_boundaries(self) -> Self:
        decision = self.decision
        prior = self.prior_skill
        if decision.operation == "skip":
            raise ValueError("generation applies only to create and edit decisions")
        if self.episodes.keys() - set(decision.context_refs):
            raise ValueError("draft episodes must be cited by this decision")
        if decision.operation == "create":
            if prior is not None or self.history:
                raise ValueError("create cannot receive a prior skill or its history")
        else:
            if prior is None:
                raise ValueError("edit requires prior_skill")
            if prior.skill_id != self.target_skill_id or prior.skill_id != decision.target_skill_id:
                raise ValueError("prior_skill must match target_skill_id and the decision target")
            if prior.name != decision.name or prior.version != decision.target_skill_version:
                raise ValueError("prior_skill must match the decision name and target version")

        previous = self.previous_draft
        if self.round_number == 1:
            if previous is not None or self.diagnostic_feedback is not None:
                raise ValueError("first draft cannot receive previous_draft or diagnostic_feedback")
        else:
            if previous is None or self.diagnostic_feedback is None:
                raise ValueError("revision requires previous_draft and diagnostic_feedback")
            if previous.decision_id != decision.decision_id or previous.round_number != 1:
                raise ValueError("previous_draft must be the first attempt for this decision")
            if previous.skill.skill_id != self.target_skill_id or previous.skill.name != decision.name:
                raise ValueError("previous_draft must target the same skill")
            if previous.parent_version != (prior.version if prior else None):
                raise ValueError("previous_draft must have the same parent version")
        return self


def prior_observations(library: LibraryState, target: str) -> list[str]:
    """Recover only surviving public excerpts cited in this entry's own history."""
    cited = {
        (item.run_id, ref)
        for item in library.snapshot.history.get(target, []) for ref in item.evidence_refs
    }
    return [
        turn.excerpt for episode in library.snapshot.episodes for turn in episode.turns
        if turn is not None and (episode.run_id, turn.evidence_ref) in cited and target in turn.skill_ids
    ]


def build_draft_payload(inputs: DraftInput, *, include_revision: bool = True) -> dict[str, Any]:
    """Share the original evidence with internal optimization without exposing a draft or its diagnostics."""
    decision = inputs.decision
    payload: dict[str, Any]
    if decision.workflows:
        refs = set(decision.evidence_refs + decision.context_refs)
        sessions = [
            session for session in public_sessions(inputs.training_batch)
            if any(event.get("ref") in refs for event in session["events"])
        ]
        payload = {
            "decision": decision.model_dump(mode="json", include={"operation", "name", "workflows"}),
            "sessions": sessions,
            "episodes": inputs.episodes,
        }
    else:
        payload = {
            "decision": decision.model_dump(
                mode="json",
                include=(
                    {"operation", "name", "evidence_refs"}
                    if inputs.representation == "memory" else set(Decision.model_fields)
                ),
            ),
            **session_payload(
                inputs.training_batch, evidence_refs=None if inputs.representation == "one_shot" else decision.evidence_refs,
            ),
        }
        if inputs.episodes:
            payload["episodes"] = inputs.episodes
    if inputs.prior_skill is not None:
        prior = inputs.prior_skill.model_dump(mode="json", include={"name", "description", "content"})
        if inputs.representation == "memory":
            payload["current_record"] = prior
            if inputs.observations:
                payload["earlier_observations"] = [{"excerpt": text} for text in inputs.observations]
        else:
            payload["prior_skill"] = prior
            payload["history"] = [
                entry.model_dump(mode="json", include={"reason", "evidence_refs"}) for entry in inputs.history
            ]
    if include_revision and inputs.previous_draft is not None:
        payload["previous_draft"] = inputs.previous_draft.skill.model_dump(
            mode="json", include={"description", "content"},
        )
        payload["diagnostic_feedback"] = inputs.diagnostic_feedback
    return payload


def validate_candidate_draft(proposal: CandidateDraft, inputs: DraftInput) -> None:
    """Request a structured-output repair for unchanged drafts or malformed skill sections."""
    previous = inputs.previous_draft.skill if inputs.previous_draft else None
    validate_text(proposal, inputs.prior_skill, previous)


async def draft(
    inputs: DraftInput,
    model: ModelRuntime,
    *,
    call_id: str | None = None,
    stage: CallStage = "drafting",
    deadline: float | None = None,
) -> Candidate:
    """Generate a candidate against the same published version on both attempts."""
    if not isinstance(inputs, DraftInput):
        raise DataError("inputs must be a DraftInput instance")
    inputs = inputs.model_copy(deep=True)
    decision = inputs.decision
    call_id = call_id or f"call-draft-{decision.decision_id[:48]}-r{inputs.round_number}-{uuid.uuid4().hex[:8]}"
    prompt = MEMORY_GENERATION if inputs.representation == "memory" else DRAFTING_PROMPT
    messages = (
        ChatMessage(role="system", content=prompt + (WORKFLOW_DRAFTING_NOTES if decision.workflows else "")),
        ChatMessage(role="user", content=format_material(build_draft_payload(inputs), batch=inputs.training_batch)),
    )
    proposal = await model.structured(
        "learner",
        messages,
        CandidateDraft,
        tool_name="CandidateDraft",
        validate=lambda output: validate_candidate_draft(output, inputs),
        call=CallSpec(
            call_id=call_id,
            kind="learn",
            stage=stage,
            action="draft",
            decision_id=decision.decision_id,
            round_number=inputs.round_number,
        ),
        deadline=deadline,
    )

    return build_candidate(inputs, proposal, call_id)


def build_candidate(inputs: DraftInput, proposal: CandidateDraft, call_id: str) -> Candidate:
    """Record the exact draft, its provenance and the diff against the published parent."""
    decision = inputs.decision
    assert decision.name is not None
    skill = SkillVersion(
        skill_id=inputs.target_skill_id,
        version=f"cand-{decision.decision_id[:64]}-r{inputs.round_number}-{uuid.uuid4().hex}",
        name=decision.name,
        description=proposal.description,
        content=proposal.content.strip(),
    )
    prior = inputs.prior_skill
    diff = unified_diff(
        render_skill(prior).splitlines(keepends=True) if prior else [],
        render_skill(skill).splitlines(keepends=True),
        fromfile=f"a/{skill.skill_id}/SKILL.md" if prior else "/dev/null",
        tofile=f"b/{skill.skill_id}/SKILL.md",
    )
    return Candidate(
        decision_id=decision.decision_id,
        round_number=inputs.round_number,
        call_id=call_id,
        skill=skill,
        parent_version=prior.version if prior else None,
        change_summary="".join(diff),
    )
