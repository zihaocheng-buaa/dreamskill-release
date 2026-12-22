"""Run one revision at most, settle linked changes, and attach real user evidence."""

from collections.abc import Sequence

from dreamskill.config import VerificationConfig
from dreamskill.contracts.evolution import EvolutionRound
from dreamskill.contracts.library import LibraryState, SkillHistoryEntry, SkillVersion
from dreamskill.contracts.runs import LearnItem
from dreamskill.contracts.types import DecisionRecord
from dreamskill.drafting import DraftInput, draft
from dreamskill.runtime import ModelCallError, ModelRuntime
from dreamskill.verification.round import verify_round
from dreamskill.verification.withdrawal import AuditResult


def execution_units(audit: AuditResult) -> list[list[DecisionRecord]]:
    groups = {}
    for target, sources in audit.sources.items():
        linked = {target, *sources}
        for key in tuple(linked):
            linked.update(groups.get(key, ()))
        for key in linked:
            groups[key] = linked
    units = {}
    for item in audit.decisions:
        key = min(groups.get(item.decision_id, {item.decision_id}))
        units.setdefault(key, []).append(item)
    return list(units.values())


def with_skills(library: LibraryState, skills: dict[str, SkillVersion]) -> LibraryState:
    versions = {sid: skill.version for sid, skill in skills.items()}
    return LibraryState(
        snapshot=library.snapshot.model_copy(update={"skills": versions}), skills=list(skills.values()),
    )


async def draft_round(inputs: DraftInput, runtime: ModelRuntime) -> EvolutionRound:
    call_id = f"draft-{inputs.decision.decision_id}-r{inputs.round_number}"
    try:
        candidate = await draft(
            inputs, runtime, call_id=call_id, stage="drafting" if inputs.round_number == 1 else "verification",
        )
    except ModelCallError as exc:
        return EvolutionRound(
            round_number=inputs.round_number, draft_call_id=call_id, error=exc.failure, reason=exc.failure.message,
        )
    return EvolutionRound(round_number=inputs.round_number, draft_call_id=call_id, candidate=candidate)


async def verify_candidate(
    inputs: DraftInput, current: EvolutionRound, library: LibraryState,
    runtime: ModelRuntime, verification: VerificationConfig,
) -> list[EvolutionRound]:
    if not verification.enabled and current.error is not None:
        return [current.model_copy(update={"passed": None})]
    rounds = []
    while current.candidate is not None:
        candidate = current.candidate
        current = await verify_round(
            inputs, candidate, library, runtime, verification, previous=rounds[-1] if rounds else None,
        )
        if (current.error or current.passed or not current.revision_feedback
                or current.round_number >= verification.max_candidate_rounds):
            break
        rounds.append(current)
        inputs = inputs.model_copy(update={
            "round_number": 2, "previous_draft": candidate, "diagnostic_feedback": current.revision_feedback,
        })
        current = await draft_round(inputs, runtime)
        if current.candidate:
            skills = {s.skill_id: s for s in library.skills}
            skills[inputs.target_skill_id] = current.candidate.skill
            library = with_skills(library, skills)
    return [*rounds, current]


async def verify_unit(
    settled: LibraryState, members: Sequence[DecisionRecord], audit: AuditResult,
    targets: dict[str, str | None], inputs: dict[str, DraftInput], drafts: dict[str, EvolutionRound],
    runtime: ModelRuntime, verification: VerificationConfig, run_id: str,
    *, replayed_refs: set[str],
) -> tuple[LibraryState, list[LearnItem]]:
    skills = {s.skill_id: s for s in settled.skills}
    for member in members:
        key = member.decision_id
        if key in audit.retire:
            skills.pop(targets[key])
        elif key in drafts and drafts[key].candidate is not None:
            skills[targets[key]] = drafts[key].candidate.skill

    items = []
    for member in members:
        key = member.decision_id
        target = targets[key]
        initial = member.target_skill_version
        final = initial
        rounds = []
        error = None
        if member.operation == "skip":
            status = "skipped"
            reason = member.reason or "No reusable change."
        elif member.operation == "edit" and audit.record.error:
            error = audit.record.error
            status, reason = "failed", error.message
        elif key in audit.retire:
            status, reason, final = "adopted", "All guidance withdrawn.", None
        else:
            rounds = await verify_candidate(
                inputs[key], drafts[key], with_skills(settled, skills), runtime, verification,
            )
            last = rounds[-1]
            error, reason = last.error, last.reason
            if last.passed or (not verification.enabled and last.candidate is not None and error is None):
                status = "adopted"
                skills[target] = last.candidate.skill
                final = last.candidate.skill.version
            else:
                status = "failed" if error else "kept"
        items.append(LearnItem(
            decision_id=key, operation=member.operation, target_skill_id=target,
            group_id=members[0].decision_id if key in audit.sources else None,
            source_decision_ids=audit.sources.get(key, []), is_cleanup=key in audit.record.cleanup_decision_ids,
            initial_version=initial, final_version=final, status=status, reason=reason, rounds=rounds, error=error,
        ))

    if members[0].decision_id in audit.sources and any(i.status != "adopted" for i in items):
        for item in items:
            skills.pop(item.target_skill_id, None)
        items = [item.model_copy(update={
            "final_version": None, "deactivated": True,
            "reason": "Withheld linked changes and disabled withdrawn guidance. " + item.reason,
            "status": "failed" if item.error else "kept",
        }) for item in items]
    elif items[0].status in {"failed", "kept"}:
        return settled, items

    history = {sid: entries for sid, entries in settled.snapshot.history.items() if sid in skills}
    for index, (item, member) in enumerate(zip(items, members, strict=True)):
        target = item.target_skill_id
        if target not in skills or member.reason is None:
            continue
        reason, refs = member.reason, member.evidence_refs
        if replayed_refs and not replayed_refs.isdisjoint(refs + member.context_refs):
            lines = []
            refs = []
            for flow in member.workflows:
                fresh = [
                    step for step in flow.guidance
                    if replayed_refs.isdisjoint(step.evidence_refs + step.context_refs)
                ]
                if fresh:
                    lines.append(flow.workflow)
                    lines.extend(step.text for step in fresh)
                    refs.extend(ref for step in fresh for ref in step.evidence_refs)
            if not refs:
                continue
            reason, refs = "\n".join(lines), list(dict.fromkeys(refs))
        entry = SkillHistoryEntry(run_id=run_id, reason=reason, evidence_refs=refs)
        history[target] = [*history.get(target, []), entry]
        items[index] = item.model_copy(update={"history_added": True})
    state = with_skills(settled, skills)
    return state.model_copy(update={"snapshot": state.snapshot.model_copy(update={"history": history})}), items
