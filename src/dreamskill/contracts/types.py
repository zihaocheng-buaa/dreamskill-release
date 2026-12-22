"""Shared domain types exchanged across Decision, Drafting, Verification, Use, and Archiving."""

from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from dreamskill.config import PositiveInt
from dreamskill.contracts.conversation import Contract, Identifier, InputMessage, NonnegativeInt
from dreamskill.contracts.decision import (
    Decision,
    DeferredRequirement,
    EvidenceRef,
    FeedbackRef,
    LegacyDecision,
    MessageRef,
    RecognizedRequirement,
    Requirement,
    RequirementKind,
    WorkflowDecision,
)
from dreamskill.contracts.library import RankedSkill, RetrievalEvidence, SkillVersion, StorageID
from dreamskill.contracts.verification import JudgeContext, LearningCriterion, ScenarioTask


def check_ranked_skills(skills: list[RankedSkill], *, label: str) -> None:
    """Validate unique skill_ids and sequential 1-based ranks for retrieval score lists."""
    ids = [skill.skill_id for skill in skills]
    if len(ids) != len(set(ids)):
        raise ValueError(f"skill_id must be unique across {label}")
    if [skill.rank for skill in skills] != list(range(1, len(skills) + 1)):
        raise ValueError(f"ranks in {label} must be sequential starting at 1")


class Ablation(Contract):
    """Explicit study arm. Retrieval settings must be fixed before a paired Test."""

    variant: Literal["full", "direct", "memory", "bm25", "create_only", "one_shot"]
    top_k: int | None = Field(default=None, strict=True, ge=1, le=30)
    min_score: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_retrieval(self) -> Self:
        if self.variant == "bm25":
            if self.top_k is None or self.min_score is None:
                raise ValueError("paired BM25 requires a prespecified top_k and min_score")
        elif self.top_k is not None or self.min_score is not None:
            raise ValueError("retrieval overrides apply only to BM25")
        return self


class TokenUsage(Contract):
    """Exact HTTP attempt and token accounting with explicit 4-state coverage status."""

    calls: NonnegativeInt = 0
    missing_usage_calls: NonnegativeInt = 0
    input_tokens: NonnegativeInt = 0
    output_tokens: NonnegativeInt = 0
    total_tokens: NonnegativeInt = 0

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        if self.missing_usage_calls > self.calls:
            raise ValueError("missing_usage_calls cannot exceed calls")
        if (self.calls == 0 or self.missing_usage_calls == self.calls) and (
            self.input_tokens or self.output_tokens or self.total_tokens
        ):
            raise ValueError("token counts must be zero when no call reported usage")
        return self

    @property
    def status(self) -> Literal["none", "complete", "partial", "missing"]:
        if self.calls == 0:
            return "none"
        if self.missing_usage_calls == 0:
            return "complete"
        if self.missing_usage_calls < self.calls:
            return "partial"
        return "missing"

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            calls=self.calls + other.calls,
            missing_usage_calls=self.missing_usage_calls + other.missing_usage_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )

    @classmethod
    def from_counts(
        cls,
        *,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None = None,
    ) -> "TokenUsage":
        if (
            type(input_tokens) is int
            and type(output_tokens) is int
            and input_tokens >= 0
            and output_tokens >= 0
        ):
            resolved_total = (
                total_tokens
                if type(total_tokens) is int and total_tokens >= 0
                else input_tokens + output_tokens
            )
            return cls(
                calls=1,
                missing_usage_calls=0,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=resolved_total,
            )
        return cls(calls=1, missing_usage_calls=1)


class RunFailure(Contract):
    """Typed failure record carried by runs, items, trials, calls, and exceptions."""

    kind: Identifier
    message: str
    stage: Identifier | None = None
    call_id: StorageID | None = None


class ArchivedDecisionRecord(LegacyDecision):
    decision_id: StorageID
    target_skill_version: StorageID | None = None
    is_cleanup: bool = False


class DecisionRecord(Decision):
    """One batch decision enriched with program-assigned identity and initial target version."""

    decision_id: StorageID
    target_skill_id: StorageID | None = None
    target_skill_version: StorageID | None = None
    workflows: list[WorkflowDecision] = []
    episode_refs: list[Identifier] = []

    @model_validator(mode="after")
    def operation_fields(self) -> Self:
        if self.operation == "skip" and self.name is None and self.episode_refs:
            if (self.requirements or self.reason is not None or self.workflows or not self.evidence_refs
                    or any(not ref.startswith("withdraw:") for ref in self.episode_refs)):
                raise ValueError("an unnamed withdrawal requires current evidence and withdrawn episodes")
            return self
        if self.operation == "skip" and self.name is None and self.workflows:
            refs = dict.fromkeys(
                ref for flow in self.workflows for step in flow.guidance for ref in step.evidence_refs
            )
            if self.requirements or self.reason is None or list(refs) != self.evidence_refs:
                raise ValueError("an observation requires its original evidence and no writing instructions")
            if any(flow.operation != "skip" or flow.target is not None for flow in self.workflows):
                raise ValueError("a skip without a topic may contain only untargeted observations")
            return self
        return super().operation_fields()

    @property
    def context_refs(self) -> list[str]:
        if self.episode_refs:
            return self.episode_refs
        return list(dict.fromkeys(
            ref for flow in self.workflows for step in flow.guidance for ref in step.context_refs
        ))


class DecisionSet(Contract):
    """In-memory output of Stage 1 Decision."""

    call_id: StorageID | None = None
    recall_mode: Literal["full_library", "catalog_plus_bm25_top10"] = "full_library"
    inspected_skill_ids: list[StorageID] = []
    retrieved_skills: list[RankedSkill] = []
    episodes: dict[str, str] = {}
    recognized_requirements: list[RecognizedRequirement] = []
    decisions: Annotated[list[DecisionRecord], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_decision_ids(self) -> Self:
        ids = [d.decision_id for d in self.decisions]
        if len(ids) != len(set(ids)):
            raise ValueError("decision_id must be unique within DecisionSet")
        check_ranked_skills(self.retrieved_skills, label="retrieved_skills")
        return self


DiagnosticStage = Literal[
    "selection_missed",
    "restraint_violated",
    "requirement_unmet",
    "retained_rule_regressed",
]


class DiagnosticIssue(Contract):
    stage: DiagnosticStage
    reason: Identifier


class DiagnosticFeedback(Contract):
    """Abstract verification failure feedback excluding validation prompts and responses."""

    issues: Annotated[list[DiagnosticIssue], Field(min_length=1)]


class CandidateDraft(Contract):
    """Structured model output for drafting or revising one candidate skill."""

    description: Identifier
    content: Identifier


class Candidate(Contract):
    """Validated candidate skill ready for closed-book verification."""

    decision_id: StorageID
    round_number: PositiveInt
    call_id: StorageID | None = None
    skill: SkillVersion
    parent_version: StorageID | None = None
    change_summary: str = ""


class ResidualFinding(Contract):
    skill_id: StorageID
    source_decision_ids: Annotated[list[StorageID], Field(min_length=1)]
    operation: Literal["refine", "delete"]
    residual_summary: Identifier
    cleanup_requirement: Identifier
    cleanup_scope: Identifier

    @model_validator(mode="after")
    def unique_sources(self) -> Self:
        if len(self.source_decision_ids) != len(set(self.source_decision_ids)):
            raise ValueError("source_decision_ids must be unique within a residual finding")
        return self


class ResidualAuditOutput(Contract):
    status: Literal["clean", "residuals_found"]
    findings: list[ResidualFinding]

    @model_validator(mode="after")
    def consistent_findings(self) -> Self:
        if self.status == "clean" and self.findings:
            raise ValueError("clean residual audit must have empty findings")
        if self.status == "residuals_found" and not self.findings:
            raise ValueError("residuals_found requires at least one finding")
        ids = [f.skill_id for f in self.findings]
        if len(ids) != len(set(ids)):
            raise ValueError("residual findings must reference unique skill_ids")
        return self


class ResidualAuditRecord(Contract):
    status: Literal[
        "skipped_no_withdrawal",
        "skipped_no_untargeted_skills",
        "clean",
        "residuals_found",
        "failed",
    ]
    call_id: StorageID | None = None
    recall_mode: Literal["full_library", "catalog_plus_bm25_top10"] | None = None
    inspected_skill_ids: list[StorageID] = []
    retrieved_skills: list[RankedSkill] = []
    findings: list[ResidualFinding] = []
    cleanup_decision_ids: list[StorageID] = []
    error: RunFailure | None = None

    @model_validator(mode="after")
    def valid_retrieved_skills(self) -> Self:
        check_ranked_skills(self.retrieved_skills, label="retrieved_skills")
        if (self.retrieved_skills or self.inspected_skill_ids) and self.recall_mode is None:
            raise ValueError("recall_mode is required when residual audit retrieval or inspection evidence is recorded")
        return self


class SingleEditWithdrawal(Contract):
    name: Identifier
    requirement: Identifier
    retire: bool


class SingleEditAudit(Contract):
    withdrawals: list[SingleEditWithdrawal]


class SingleWorkflowWithdrawal(SingleEditWithdrawal):
    evidence_refs: Annotated[list[Identifier], Field(min_length=1)]


class SingleWorkflowAudit(Contract):
    withdrawals: list[SingleWorkflowWithdrawal]


class Withdrawal(SingleEditWithdrawal):
    source_names: Annotated[list[Identifier], Field(min_length=1)]


class WithdrawalAudit(Contract):
    withdrawals: list[Withdrawal]


class WorkflowWithdrawal(Withdrawal):
    evidence_refs: Annotated[list[Identifier], Field(min_length=1)]


class WorkflowWithdrawalAudit(Contract):
    withdrawals: list[WorkflowWithdrawal]


class WithdrawalRecord(WithdrawalAudit):
    withdrawals: list[WorkflowWithdrawal | Withdrawal]
    status: Literal["skipped_no_edit", "clean", "withdrawals_found", "failed"]
    call_id: StorageID | None = None
    cleanup_decision_ids: list[StorageID] = []
    error: RunFailure | None = None


class SelectionReview(Contract):
    skill_ids: list[str]

    @field_validator("skill_ids")
    @classmethod
    def distinct_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values))


class SkillSelection(Contract):
    status: Literal["selected", "no_applicable", "failed"]
    skills: list[SkillVersion] = []
    reason: Identifier
    call_id: StorageID | None = None
    retrieval: RetrievalEvidence | None = None
    error: RunFailure | None = None

    @property
    def blocks_response(self) -> bool:
        return self.status == "failed" and (
            self.error is None or self.error.kind not in {"invalid_output", "repair_exhausted", "truncated"}
        )

    @model_validator(mode="after")
    def status_consistency(self) -> Self:
        if self.status == "selected":
            if not self.skills or self.error is not None:
                raise ValueError("selected requires skills and no error")
        elif self.status == "no_applicable":
            if self.skills or self.error is not None:
                raise ValueError("no_applicable requires empty skills and no error")
        elif self.skills or self.error is None:
            raise ValueError("failed selection requires empty skills and an error")
        return self


class CriterionResult(Contract):
    criterion_id: Identifier
    score: Annotated[int, Field(strict=True, ge=0, le=1)]
    reason: Identifier


class JudgeOutput(Contract):
    status: Literal["scored", "unscorable"]
    criterion_results: list[CriterionResult]
    reason: Identifier | None

    @model_validator(mode="after")
    def status_fields(self) -> Self:
        if self.status == "scored":
            if not self.criterion_results or self.reason is not None:
                raise ValueError("scored requires criterion_results and null reason")
        elif self.criterion_results or self.reason is None:
            raise ValueError("unscorable requires empty criterion_results and a reason")
        return self


class VerificationVerdict(Contract):
    passed: bool
    positive_task_id: Identifier
    restraint_task_id: Identifier | None = None
    positive_selected_target: bool
    restraint_selected_target: bool | None = None
    positive_passed: bool
    restraint_passed: bool
    diagnostic_feedback: DiagnosticFeedback | None = None
    reason: Identifier


class VerificationTrial(Contract):
    task_id: Identifier
    repeat_index: NonnegativeInt
    status: Literal["selection_failed", "execution_failed", "judge_failed", "invalid_score", "unscorable", "scored"]
    respond_call_id: StorageID | None = None
    judge_call_id: StorageID | None = None
    response: str | None = None
    judge: JudgeOutput | None = None
    error: RunFailure | None = None

    @model_validator(mode="after")
    def actual_result(self) -> Self:
        executed = self.status not in {"selection_failed", "execution_failed"}
        if executed != (self.response is not None):
            raise ValueError("response must exist exactly when execution succeeded")
        judged = self.status in {"scored", "unscorable"}
        if judged != (self.judge is not None) or judged == (self.error is not None):
            raise ValueError("judge/error fields differ from trial status")
        if self.judge is not None and self.judge.status != self.status:
            raise ValueError("trial status differs from judge output")
        return self


class VerificationRoundRecord(Contract):
    round_number: PositiveInt
    draft_call_id: StorageID | None = None
    candidate: Candidate | None = None
    task_generation_call_id: StorageID | None = None
    tasks: list[ScenarioTask] = []
    selections: dict[str, SkillSelection] = {}
    trials: list[VerificationTrial] = []
    verdict: VerificationVerdict | None = None
    diagnostic_feedback: DiagnosticFeedback | None = None
    error: RunFailure | None = None


class UseRequest(Contract):
    request: Identifier
    context: list[InputMessage] = []


__all__ = [
    "Candidate",
    "CandidateDraft",
    "CriterionResult",
    "DecisionRecord",
    "Ablation",
    "DecisionSet",
    "DeferredRequirement",
    "DiagnosticFeedback",
    "DiagnosticIssue",
    "DiagnosticStage",
    "EvidenceRef",
    "FeedbackRef",
    "InputMessage",
    "JudgeContext",
    "JudgeOutput",
    "LearningCriterion",
    "MessageRef",
    "RecognizedRequirement",
    "Requirement",
    "RequirementKind",
    "ResidualAuditOutput",
    "ResidualAuditRecord",
    "ResidualFinding",
    "RunFailure",
    "ScenarioTask",
    "SelectionReview",
    "SkillSelection",
    "TokenUsage",
    "UseRequest",
    "VerificationRoundRecord",
    "VerificationTrial",
    "VerificationVerdict",
]
