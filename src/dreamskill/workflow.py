"""Validate step citations and group related changes before the withdrawal check."""

from collections.abc import Sequence
from typing import Any

from dreamskill.config import DataError
from dreamskill.contracts.conversation import LearningBatch
from dreamskill.contracts.decision import (
    RecognizedRequirement,
    WorkflowDecision,
    WorkflowDecisionOutput,
    user_references,
)
from dreamskill.contracts.library import LibraryState, SkillVersion
from dreamskill.contracts.types import DecisionRecord
from dreamskill.presentation import format_material


def skill_bodies(skills: Sequence[SkillVersion], library: LibraryState) -> list[dict[str, Any]]:
    return [
        {
            **skill.model_dump(mode="json", include={"skill_id", "version", "name", "content"}),
            "history": [
                entry.model_dump(mode="json", include={"reason", "evidence_refs"})
                for entry in library.snapshot.history.get(skill.skill_id, [])
            ],
        }
        for skill in skills
    ]


def missing_bodies(
    output: WorkflowDecisionOutput, library: LibraryState, inspected: list[str],
) -> list[SkillVersion]:
    requested = {flow.target for flow in output.decisions if flow.operation == "edit"}
    return [skill for skill in library.skills if skill.skill_id in requested and skill.skill_id not in inspected]


def validate_workflows(
    output: WorkflowDecisionOutput, library: LibraryState, payload: dict[str, Any], inspected: list[str],
) -> None:
    missing = missing_bodies(output, library, inspected)
    if missing:
        inspected.extend(skill.skill_id for skill in missing)
        raise DataError(
            "Review these additional skills before deciding. Return all decisions again. "
            + format_material({"skills": skill_bodies(missing, library)})
        )
    names = {skill.name.strip() for skill in library.skills}
    evidence = set()
    context = set()
    for session in payload["sessions"]:
        for event in session["events"]:
            if "ref" in event:
                refs = evidence if event["role"] in {"user", "feedback"} else context
                refs.add(event["ref"])
    episodes = payload["episodes"]
    context.update(episodes)
    context.update("withdraw:" + ref for ref in episodes)
    cited = set()
    for flow in output.decisions:
        if flow.operation == "create":
            if flow.target in names or flow.target in library.snapshot.skills:
                raise DataError(f"create requires a new topic name, already present: {flow.target!r}")
        elif flow.target is not None and flow.target not in library.snapshot.skills:
            raise DataError(f"{flow.operation} must target an existing skill_id: {flow.target!r}")
        for step in flow.guidance:
            for ref in step.evidence_refs:
                if ref not in evidence:
                    raise DataError(f"evidence must cite a current user message or feedback item: {ref!r}")
            for ref in step.context_refs:
                if ref not in context:
                    raise DataError(f"context must cite a supplied reply, action, result or earlier episode: {ref!r}")
                cited.add(ref)
    for ref in episodes:
        if ref in cited and "withdraw:" + ref in cited:
            raise DataError(f"cannot both rely on and withdraw episode {ref!r}")


def group_workflows(
    output: WorkflowDecisionOutput, batch: LearningBatch, library: LibraryState,
) -> tuple[list[DecisionRecord], list[RecognizedRequirement]]:
    skills = {skill.skill_id: skill for skill in library.skills}
    references = user_references(batch)
    groups: dict[tuple[str, str | None], list[WorkflowDecision]] = {}
    recognized = []
    for flow in output.decisions:
        groups.setdefault((flow.operation, flow.target), []).append(flow)
        if flow.operation != "skip":
            for step in flow.guidance:
                recognized.append(RecognizedRequirement(
                    text=step.text, scope=flow.workflow, context_refs=step.context_refs,
                    evidence_refs=[references[ref] for ref in step.evidence_refs],
                ))
    records = []
    for (operation, target), flows in groups.items():
        skill = skills[target] if target is not None and operation != "create" else None
        steps = [step for flow in flows for step in flow.guidance]
        records.append(DecisionRecord(
            decision_id=f"d{len(records)}", operation=operation, name=skill.name if skill else target,
            target_skill_id=skill.skill_id if skill else None, target_skill_version=skill.version if skill else None,
            requirements=[] if operation == "skip" else [step.text for step in steps],
            evidence_refs=list(dict.fromkeys(ref for step in steps for ref in step.evidence_refs)),
            reason="\n".join(f"{flow.workflow}\n" + "\n".join(step.text for step in flow.guidance) for flow in flows),
            workflows=flows,
        ))
    if not records:
        records.append(DecisionRecord(
            decision_id="d0", operation="skip", name=None, requirements=[], evidence_refs=[], reason=None,
        ))
    return records, recognized
