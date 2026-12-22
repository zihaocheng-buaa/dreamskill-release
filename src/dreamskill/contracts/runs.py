"""Single-version typed run records and call attempt archives."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from dreamskill.config import DecisionMode, PositiveInt, RoleConfig, RoleName, StrictBool, VerificationConfig
from dreamskill.contracts.conversation import (
    Contract, Identifier, InputMessage, NonnegativeInt, SelectedSkill, TextConversation, TextMessage, ToolActivity,
)
from dreamskill.contracts.decision import RecognizedRequirement
from dreamskill.contracts.evolution import EvolutionRound
from dreamskill.contracts.library import RankedSkill, StorageID
from dreamskill.contracts.types import (
    Ablation,
    ArchivedDecisionRecord,
    DecisionRecord,
    ResidualAuditRecord,
    RunFailure,
    SkillSelection,
    TokenUsage,
    VerificationRoundRecord,
    WithdrawalRecord,
    check_ranked_skills,
)

LearnStage = Literal["decision", "drafting", "verification", "publication"]
CallStage = Literal["decision", "drafting", "verification", "use"]
CallAction = Literal[
    "recognize_preferences",
    "decide",
    "draft",
    "audit_withdrawals",
    "review",
    "diagnose",
    "generate_validation_tasks",
    "select",
    "respond",
    "judge",
]


def check_publication_state(
    *,
    published: bool | None,
    initial_snapshot_id: str | None,
    final_snapshot_id: str | None,
) -> None:
    if published is True:
        if initial_snapshot_id is None or final_snapshot_id is None:
            raise ValueError("published=True requires both initial_snapshot_id and final_snapshot_id")
        if final_snapshot_id == initial_snapshot_id:
            raise ValueError("published=True requires final_snapshot_id to differ from initial_snapshot_id")
    elif published is False:
        if final_snapshot_id != initial_snapshot_id:
            raise ValueError("published=False requires final_snapshot_id to match initial_snapshot_id")
    elif final_snapshot_id is not None:
        raise ValueError("published=None (unknown) requires final_snapshot_id=None")


class EffectiveRunConfig(Contract):
    """Effective non-secret role configurations and verification schedule captured for one run."""

    ablation: Ablation | None = Field(default=None, exclude_if=lambda value: value is None)
    roles: dict[RoleName, RoleConfig] = {}
    decision_mode: DecisionMode | None = None
    verification: VerificationConfig | None = None

    @model_validator(mode="after")
    def matching_role_keys(self) -> Self:
        for role_name, role_cfg in self.roles.items():
            if role_cfg.role != role_name:
                raise ValueError(f"role key {role_name!r} differs from RoleConfig.role {role_cfg.role!r}")
        return self


class LearnItem(Contract):
    decision_id: StorageID
    operation: Literal["skip", "create", "edit", "refine", "delete"]
    target_skill_id: StorageID | None = None
    group_id: Identifier | None = None
    is_cleanup: bool = False
    source_decision_ids: list[StorageID] = []
    initial_version: StorageID | None = None
    final_version: StorageID | None = None
    status: Literal["adopted", "kept", "skipped", "failed"]
    reason: Identifier
    rounds: list[EvolutionRound | VerificationRoundRecord] = []
    history_added: bool = False
    deactivated: bool = False
    error: RunFailure | None = None

    @model_validator(mode="after")
    def status_consistency(self) -> Self:
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("item error must be present if and only if status == 'failed'")
        if self.deactivated:
            if self.operation != "edit" or self.initial_version is None or self.final_version is not None:
                raise ValueError("deactivation must remove an active skill from the new snapshot")
        elif self.status == "skipped":
            if self.operation != "skip" or self.final_version != self.initial_version:
                raise ValueError("skipped item must have operation='skip' and unchanged version")
        elif self.status == "adopted":
            if self.operation == "skip":
                raise ValueError("skip operation cannot be adopted")
            if self.operation in {"create", "refine"}:
                if self.final_version is None or self.final_version == self.initial_version:
                    raise ValueError("adopted create/refine must advance final_version")
            elif self.operation == "edit" and self.initial_version == self.final_version:
                raise ValueError("adopted edit must change or retire the prior version")
            elif self.operation == "delete" and self.final_version is not None:
                raise ValueError("adopted delete must set final_version=None")
        elif self.final_version != self.initial_version:
            raise ValueError(f"{self.status} item must preserve initial_version")
        return self


class LearnRun(Contract):
    """Single-version typed learning run record (Spec §6.2 & §6.3)."""

    schema_version: Literal[1] = 1
    kind: Literal["learn"] = "learn"
    run_id: StorageID
    run_dir: Path
    library_id: StorageID
    batch_id: Identifier
    stage: LearnStage | None = None
    status: Literal["completed", "completed_with_errors", "failed", "cancelled", "running"]
    initial_snapshot_id: StorageID | None = None
    final_snapshot_id: StorageID | None = None
    published: StrictBool | None = None
    decision_call_id: StorageID | None = None
    decision_recall_mode: Literal["full_library", "catalog_plus_bm25_top10"] | None = None
    decision_inspected_skill_ids: list[StorageID] = []
    decision_retrieved_skills: list[RankedSkill] = []
    decisions: list[DecisionRecord | ArchivedDecisionRecord] = []
    recognized_requirements: list[RecognizedRequirement] | None = None
    episodes_changed: StrictBool = False
    residual_audit: WithdrawalRecord | ResidualAuditRecord | None = None
    items: list[LearnItem] = []
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: RunFailure | None = None
    effective_config: EffectiveRunConfig = Field(default_factory=EffectiveRunConfig)
    started_at: Identifier | None = None
    finished_at: Identifier | None = None

    @model_validator(mode="after")
    def state_consistency(self) -> Self:
        check_publication_state(
            published=self.published,
            initial_snapshot_id=self.initial_snapshot_id,
            final_snapshot_id=self.final_snapshot_id,
        )
        decision_ids = [d.decision_id for d in self.decisions]
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("decision_id must be unique across decisions")
        item_ids = [item.decision_id for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("decision_id must be unique across items")
        check_ranked_skills(self.decision_retrieved_skills, label="decision_retrieved_skills")
        if (self.decision_retrieved_skills or self.decision_inspected_skill_ids) and self.decision_recall_mode is None:
            raise ValueError("decision_recall_mode is required when decision retrieval or inspection evidence is recorded")
        if self.usage.calls > 0 and not self.effective_config.roles:
            raise ValueError("effective_config.roles cannot be empty when model calls were recorded")

        if self.decision_call_id is not None and "learner" not in self.effective_config.roles:
            raise ValueError("decision_call_id requires learner in effective_config.roles")

        has_item_failure = any(item.status == "failed" for item in self.items)
        has_audit_failure = self.residual_audit is not None and self.residual_audit.status == "failed"
        has_adopted = any(item.status == "adopted" for item in self.items)

        if self.status in {"completed", "completed_with_errors"}:
            if "learner" not in self.effective_config.roles:
                raise ValueError(f"{self.status} learn run requires 'learner' in effective_config.roles")
            if self.initial_snapshot_id is None or self.published is None or self.final_snapshot_id is None:
                raise ValueError(f"{self.status} learn run requires known snapshots and boolean published")
            if self.recognized_requirements is None:
                raise ValueError(f"{self.status} learn run requires recognized_requirements (may be empty list)")
            changed = has_adopted or self.episodes_changed or any(item.history_added or item.deactivated for item in self.items)
            if self.published != changed:
                raise ValueError("published boolean must match changes to the library or history")
            if self.status == "completed":
                if self.error is not None or has_item_failure or has_audit_failure:
                    raise ValueError("completed learn run cannot contain errors or failed items")
            elif not (has_item_failure or has_audit_failure):
                raise ValueError("completed_with_errors requires at least one failed item or failed residual_audit")
        elif self.status == "failed":
            if self.error is None:
                raise ValueError("failed learn run requires error")
        elif self.status == "running":
            if self.error is not None or self.finished_at is not None:
                raise ValueError("running learn run must have error=None and finished_at=None")
        return self

    @property
    def item_count(self) -> int:
        return len(self.items)

    @property
    def adopted_count(self) -> int:
        return sum(item.status == "adopted" for item in self.items)

    @property
    def kept_count(self) -> int:
        return sum(item.status == "kept" for item in self.items)

    @property
    def skipped_count(self) -> int:
        return sum(item.status == "skipped" for item in self.items)

    @property
    def failed_count(self) -> int:
        return sum(item.status == "failed" for item in self.items)

    @property
    def completed_count(self) -> int:
        return len(self.items) - self.failed_count


class UseRun(Contract):
    """Single-version typed use run record (Spec §6.2 & §6.3)."""

    schema_version: Literal[1] = 1
    kind: Literal["use"] = "use"
    run_id: StorageID
    run_dir: Path
    library_id: StorageID
    snapshot_id: StorageID | None = None
    status: Literal["completed", "selection_failed", "execution_failed", "running", "cancelled", "failed"]
    input_messages: Annotated[list[InputMessage], Field(min_length=1)]
    selection: SkillSelection | None = None
    candidate_skills: list[SelectedSkill] | None = None
    tool_activity: list[ToolActivity] | None = None
    response: str | None = None
    respond_call_id: StorageID | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: RunFailure | None = None
    effective_config: EffectiveRunConfig = Field(default_factory=EffectiveRunConfig)
    started_at: Identifier | None = None
    finished_at: Identifier | None = None

    @model_validator(mode="after")
    def state_consistency(self) -> Self:
        last = self.input_messages[-1]
        if self.candidate_skills is not None:
            retrieval = self.selection.retrieval if self.selection else None
            if retrieval is None or [(s.skill_id, s.version) for s in self.candidate_skills] != [
                (s.skill_id, s.version) for s in retrieval.candidates
            ]:
                raise ValueError("candidate skills must match the recorded retrieval")
        if last.role != "user" or not last.content.strip():
            raise ValueError("use input_messages must end with a nonempty user request")
        if self.usage.calls > 0 and not self.effective_config.roles:
            raise ValueError("effective_config.roles cannot be empty when model calls were recorded")
        if (
            self.selection is not None
            and self.selection.call_id is not None
            and "skill_selector" not in self.effective_config.roles
        ):
            raise ValueError("effective_config.roles must include 'skill_selector' when selection call_id is recorded")
        if (
            self.status in {"completed", "execution_failed"} or self.respond_call_id is not None
        ) and "responder" not in self.effective_config.roles:
            raise ValueError("effective_config.roles must include 'responder' for completed or executed use runs")
        if self.status == "completed":
            if (
                self.snapshot_id is None
                or self.selection is None
                or self.selection.blocks_response
                or self.response is None
                or self.error is not None
            ):
                raise ValueError("completed use run requires snapshot, usable selection state, response, and no error")
        elif self.status == "selection_failed":
            if (
                self.snapshot_id is None
                or self.selection is None
                or self.selection.status != "failed"
                or self.response is not None
                or self.error is None
                or self.error != self.selection.error
            ):
                raise ValueError("selection_failed requires failed selection, matching error, and no response")
        elif self.status == "execution_failed":
            if (
                self.snapshot_id is None
                or self.selection is None
                or self.selection.blocks_response
                or self.response is not None
                or self.error is None
            ):
                raise ValueError("execution_failed requires usable selection state, error, and no response")
        elif self.status == "running":
            if self.response is not None or self.error is not None or self.finished_at is not None:
                raise ValueError("running use run must have response=None, error=None, and finished_at=None")
        elif self.status == "failed":
            if self.response is not None or self.error is None:
                raise ValueError("failed use run requires error and response=None")
        elif self.status == "cancelled":
            if self.response is not None:
                raise ValueError("cancelled use run must have response=None")
        return self

    def to_conversation(self) -> TextConversation:
        if self.status != "completed" or self.response is None:
            raise ValueError("only completed use runs can be converted to a conversation")
        return TextConversation(
            conversation_id=self.run_id,
            messages=[
                *[TextMessage(role=m.role, content=m.content) for m in self.input_messages],
                TextMessage(
                    role="assistant", content=self.response,
                    candidate_skills=self.candidate_skills,
                    tool_activity=self.tool_activity,
                selected_skills=None if self.selection.status == "failed" else [
                        SelectedSkill(skill_id=s.skill_id, version=s.version, name=s.name)
                        for s in self.selection.skills
                    ],
                ),
            ],
        )


class HttpAttemptRecord(Contract):
    """One genuinely sent HTTP request/response attempt within a logical CallAttempt."""

    retry_count: NonnegativeInt = 0
    status_code: PositiveInt | None = None
    usage: TokenUsage = Field(default_factory=lambda: TokenUsage(calls=1, missing_usage_calls=1))

    @model_validator(mode="after")
    def single_call_usage(self) -> Self:
        if self.usage.calls != 1:
            raise ValueError("HttpAttemptRecord.usage must account for exactly one sent HTTP call")
        return self


class CallAttempt(Contract):
    """One logical delivery attempt (initial or repair) recorded under calls/<call_id>.json."""

    attempt_number: PositiveInt
    http_attempts: NonnegativeInt = 0
    transport_attempts: list[HttpAttemptRecord] = []
    request_messages: list[dict[str, JsonValue]] = []
    tool_calls: list[dict[str, JsonValue]] = []
    response_text: str | None = None
    parsed_output: JsonValue = None
    reasoning_provided: bool = False
    reasoning_content: str | None = None
    repair_feedback: str | None = None
    status: Literal["running", "succeeded", "failed", "cancelled"]
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: RunFailure | None = None

    @model_validator(mode="after")
    def attempt_consistency(self) -> Self:
        if not self.reasoning_provided and self.reasoning_content is not None:
            raise ValueError("reasoning_content requires reasoning_provided=True")
        if self.transport_attempts:
            if len(self.transport_attempts) != self.http_attempts:
                raise ValueError("transport_attempts length must match http_attempts when recorded")
            summed = TokenUsage()
            for item in self.transport_attempts:
                summed = summed + item.usage
            if summed != self.usage:
                raise ValueError("CallAttempt.usage must equal the sum of transport_attempts usage")
        return self


class CallRecord(Contract):
    """Complete archive for one logical model call (calls/<call_id>.json)."""

    schema_version: Literal[1] = 1
    call_id: StorageID
    run_id: StorageID
    kind: Literal["learn", "use"]
    stage: CallStage
    action: CallAction
    role: RoleName
    decision_id: StorageID | None = None
    round_number: PositiveInt | None = None
    task_id: Identifier | None = None
    repeat_index: NonnegativeInt | None = None
    effective_config: RoleConfig
    status: Literal["running", "succeeded", "failed", "cancelled"]
    started_at: Identifier
    finished_at: Identifier | None = None
    attempts: list[CallAttempt] = []
    usage: TokenUsage = Field(default_factory=TokenUsage)
    result: JsonValue = None
    error: RunFailure | None = None

    @model_validator(mode="after")
    def matching_role(self) -> Self:
        if self.effective_config.role != self.role:
            raise ValueError("CallRecord.role must match effective_config.role")
        return self
