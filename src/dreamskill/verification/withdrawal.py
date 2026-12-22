"""Apply explicit withdrawals across topics, including those missed by the initial decisions."""

from dataclasses import dataclass
import json

from dreamskill.contracts.conversation import LearningBatch
from dreamskill.contracts.decision import Decision, WorkflowDecision, WorkflowGuidance, skills_by_name
from dreamskill.contracts.library import LibraryState
from dreamskill.contracts.types import (
    DecisionRecord, SingleEditAudit, SingleWorkflowAudit, WithdrawalAudit, WithdrawalRecord,
    WorkflowWithdrawal, WorkflowWithdrawalAudit,
)
from dreamskill.decision import session_payload
from dreamskill.presentation import format_material
from dreamskill.prompts.residual_audit import audit_prompt
from dreamskill.runtime import CallSpec, ChatMessage, ModelCallError, ModelRuntime
from dreamskill.timeline import public_sessions


@dataclass
class AuditResult:
    record: WithdrawalRecord
    decisions: list[DecisionRecord]
    retire: set[str]
    sources: dict[str, list[str]]


def apply_withdrawals(
    audit: WithdrawalRecord, decisions: list[DecisionRecord], library: LibraryState,
) -> AuditResult:
    planned = {item.decision_id: item for item in decisions}
    by_name = {d.name: d for d in decisions if d.operation != "skip" or not d.workflows}
    source_edits = {d.name: d for d in decisions if d.operation == "edit"}
    skills = skills_by_name(library)
    retire = set()
    sources = {}
    cleanup = []
    for finding in audit.withdrawals:
        name = finding.name
        current = by_name.get(name)
        skill = skills[name]
        requirements = list(current.requirements) if current else []
        workflows = list(current.workflows) if current else []
        linked = [source_edits[key] for key in finding.source_names]
        additional = any(source != name for source in finding.source_names) and finding.requirement not in requirements
        if additional:
            requirements.append(finding.requirement)
        if isinstance(finding, WorkflowWithdrawal):
            refs = list(current.evidence_refs) if current else []
            reasons = [current.reason] if current else []
            if additional:
                reasons.append(finding.requirement)
                refs.extend(ref for ref in finding.evidence_refs if ref not in refs)
                context = dict.fromkeys(
                    ref for edit in linked for flow in edit.workflows for step in flow.guidance
                    if set(step.evidence_refs).intersection(finding.evidence_refs) for ref in step.context_refs
                )
                workflows.append(WorkflowDecision(
                    workflow=skill.name, operation="edit", target=skill.skill_id,
                    guidance=[WorkflowGuidance(
                        text=finding.requirement, evidence_refs=finding.evidence_refs, context_refs=list(context),
                    )],
                ))
        else:
            if current and current not in linked:
                linked.append(current)
            refs = list(dict.fromkeys(ref for d in linked for ref in d.evidence_refs))
            reasons = list(dict.fromkeys(d.reason for d in linked))
        decision_id = current.decision_id if current else f"cleanup-{len(cleanup)}"
        if not current:
            cleanup.append(decision_id)
        planned[decision_id] = DecisionRecord(
            operation="edit", name=name, requirements=requirements, evidence_refs=refs,
            workflows=workflows, episode_refs=current.episode_refs if current else [],
            reason=" ".join(reasons),
            decision_id=decision_id, target_skill_id=skill.skill_id, target_skill_version=skill.version,
        )
        sources[decision_id] = [source_edits[key].decision_id for key in finding.source_names]
        if finding.retire:
            retire.add(decision_id)
    return AuditResult(
        audit.model_copy(update={"cleanup_decision_ids": cleanup}), list(planned.values()), retire, sources,
    )


async def audit_withdrawals(
    batch: LearningBatch, library: LibraryState, decisions: list[DecisionRecord],
    runtime: ModelRuntime, *, call_id: str = "audit",
) -> AuditResult:
    edits = {d.name: d for d in decisions if d.operation == "edit"}
    if not edits:
        return AuditResult(WithdrawalRecord(status="skipped_no_edit", withdrawals=[]), decisions, set(), {})

    skills = skills_by_name(library)
    workflow = any(edit.workflows for edit in edits.values())
    payload = {
        **({"sessions": public_sessions(batch)} if workflow else session_payload(batch)),
        "edits": [
            d.model_dump(include={"operation", "name", "workflows"} if workflow else set(Decision.model_fields))
            for d in edits.values()
        ],
        "active_skills": [s.model_dump(include={"name", "description", "content"}) for s in library.skills],
    }

    single = len(edits) == 1
    schema = WorkflowWithdrawalAudit if workflow else WithdrawalAudit
    output_type = (SingleWorkflowAudit if workflow else SingleEditAudit) if single else schema

    def resolve(output):
        if not single:
            return output
        return schema(withdrawals=[
            dict(item.model_dump(), source_names=list(edits)) for item in output.withdrawals
        ])

    def validate(output):
        result = resolve(output)
        seen = set()
        for finding in result.withdrawals:
            if finding.name not in skills or finding.name in seen:
                raise ValueError(f"each affected skill must name a distinct active skill from {list(skills)!r}")
            seen.add(finding.name)
            if not set(finding.source_names) <= edits.keys():
                raise ValueError(
                    "source_names must reference the supplied edits. Copy only the relevant names "
                    f"from this list exactly: {json.dumps(list(edits), ensure_ascii=False)}"
                )
            if isinstance(finding, WorkflowWithdrawal):
                cited = set(finding.evidence_refs)
                sources = [set(edits[name].evidence_refs) for name in finding.source_names]
                if len(cited) != len(finding.evidence_refs) or not cited <= set.union(*sources):
                    raise ValueError("cite only user evidence from the source edits, once per ref")
                if any(not cited.intersection(refs) for refs in sources):
                    raise ValueError("include evidence from each source edit")
            if finding.retire and finding.name in edits and finding.name not in finding.source_names:
                raise ValueError("review the edit of this skill before retiring it")
        if any(name not in seen for item in result.withdrawals for name in item.source_names):
            raise ValueError(f"include each source skill in the affected skills. Proposed edits: {list(edits)!r}")

    try:
        result = await runtime.structured(
            "learner",
            (ChatMessage(role="system", content=audit_prompt(workflow=workflow, single=single)),
             ChatMessage(role="user", content=format_material(payload))),
            output_type, validate=validate,
            call=CallSpec(call_id=call_id, kind="learn", stage="decision", action="audit_withdrawals"),
        )
    except ModelCallError as exc:
        failed = WithdrawalRecord(status="failed", call_id=call_id, withdrawals=[], error=exc.failure)
        return AuditResult(failed, decisions, set(), {})
    result = resolve(result)
    record = WithdrawalRecord(
        status="withdrawals_found" if result.withdrawals else "clean",
        call_id=call_id, withdrawals=result.withdrawals,
    )
    return apply_withdrawals(record, decisions, library)
