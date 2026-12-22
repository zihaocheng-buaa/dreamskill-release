"""Shared typed contracts for the DreamSkill dataset and eval archive viewer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ViewerModel(BaseModel):
    """Immutable strict response model shared across viewer loaders, projections, and HTTP handlers."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ViewerError(Exception):
    """Typed boundary error serialized cleanly to HTTP JSON responses."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class DatasetPreset(ViewerModel):
    path: str
    label: str
    level: int | None = None
    user_count: int | None = None
    learning_sessions: int | None = None
    terminal_sessions: int | None = None
    has_tool_envs: bool = False
    description: str = ""
    is_default: bool = False


class RunPreset(ViewerModel):
    path: str
    label: str
    format_version: str
    level: int | None = None
    system_name: str | None = None
    run_status: str
    user_ids: list[str] = Field(default_factory=list)
    has_method: bool = False
    has_report: bool = False
    dataset_dir: str | None = None


class PresetsResponse(ViewerModel):
    default_dataset_path: str | None
    allowed_roots: list[str]
    datasets: list[DatasetPreset]
    runs: list[RunPreset]


class DirectoryEntry(ViewerModel):
    name: str
    path: str
    kind: Literal[
        "dataset", "eval-run-v3", "eval-run-v4", "running-eval-run-v3", "running-eval-run-v4", "unsupported-run", "folder"
    ]
    detail: str = ""


class DirectoryListing(ViewerModel):
    path: str
    parent_path: str | None
    allowed_roots: list[str]
    entries: list[DirectoryEntry]


class MatchingRunRef(ViewerModel):
    path: str
    label: str
    system_name: str | None = None
    run_status: str
    level: int
    completed_session: bool = False
    has_method: bool = False


class DatasetUserSummary(ViewerModel):
    user_id: str
    learning_count: int
    terminal_count: int
    has_tools: bool = False


class DatasetSummary(ViewerModel):
    source_id: str
    path: str
    resolved_level: int
    level_source: Literal["explicit", "declared", "preset", "tool_envs", "inferred"]
    user_count: int
    learning_session_count: int
    terminal_session_count: int
    has_tool_envs: bool
    users: list[DatasetUserSummary]


class DatasetSessionSummary(ViewerModel):
    session_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str
    prompt_preview: str
    rubric_count: int
    personalization_count: int
    tool_count: int = 0
    matching_runs: list[MatchingRunRef] = Field(default_factory=list)


class DatasetUserView(ViewerModel):
    source_id: str
    user_id: str
    resolved_level: int
    learning_sessions: list[DatasetSessionSummary]
    terminal_sessions: list[DatasetSessionSummary]
    matching_runs: list[MatchingRunRef] = Field(default_factory=list)


class SourceSessionLink(ViewerModel):
    session_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str
    prompt_preview: str


class EssentialRubricItem(ViewerModel):
    item_id: str
    category: Literal["task", "personalization"]
    requirement: str
    mode: Literal["apply", "avoid"] | None = None
    applies_when: str | None = None
    source_sessions: list[SourceSessionLink] = Field(default_factory=list)


class EssentialSessionInfo(ViewerModel):
    session_id: str
    user_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str
    initial_prompt: str
    task_goal: str
    rubric_items: list[EssentialRubricItem]
    tool_backend: str | None = None
    tool_names: list[str] = Field(default_factory=list)


class WithdrawnFactView(ViewerModel):
    fact: str
    rule: str


class TeachingNoteView(ViewerModel):
    item_id: str
    requirement: str
    teaching_note: str


class ToolSpecView(ViewerModel):
    name: str
    description: str
    parameters: dict[str, Any]


class SecondarySessionShells(ViewerModel):
    raw_user_utterances: list[str] = Field(default_factory=list)
    on_demand_facts: list[str] = Field(default_factory=list)
    withdrawn_facts: list[WithdrawnFactView] = Field(default_factory=list)
    active_facts: list[str] = Field(default_factory=list)
    teaching_notes: list[TeachingNoteView] = Field(default_factory=list)
    tool_specs: list[ToolSpecView] = Field(default_factory=list)
    tool_env: dict[str, Any] | None = None


class DatasetSessionView(ViewerModel):
    source_id: str
    user_id: str
    resolved_level: int
    essential: EssentialSessionInfo
    secondary_shells: SecondarySessionShells
    matching_runs: list[MatchingRunRef] = Field(default_factory=list)


class RunSessionSummary(ViewerModel):
    session_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str | None = None
    status: Literal["completed", "incomplete", "unexecuted"]
    turns: int = 0
    max_turns: int = 0
    stop_reason: str | None = None
    outcome: str | None = None
    tool_call_count: int = 0
    has_learning_update: bool = False


class RunUserSummary(ViewerModel):
    user_id: str
    planned_learning: int
    completed_learning: int
    planned_terminal: int
    completed_terminal: int
    frozen: bool | None = None
    state_uncertain: bool = False
    sessions: list[RunSessionSummary] = Field(default_factory=list)


class RunSummary(ViewerModel):
    run_id: str
    path: str
    format_version: str
    level: int
    system_name: str | None = None
    run_status: str
    dataset_dir: str
    dataset_bound: bool = False
    dataset_source_path: str | None = None
    dataset_warning: str | None = None
    max_turns: int
    has_method: bool = False
    has_report: bool = False
    judge_mode: Literal["online_checks", "independent_judge", "unscored"] = "unscored"
    started_at: str | None = None
    closed_at: str | None = None
    error: str | None = None
    users: list[RunUserSummary] = Field(default_factory=list)


class TimelineEvent(ViewerModel):
    index: int
    kind: Literal[
        "session_open",
        "tool_call",
        "assistant_reply",
        "rubric_check",
        "user_reply",
        "session_end",
        "post_session_learn",
        "freeze",
    ]
    turn: int
    title: str
    summary: str
    actor: Literal["system", "pa", "user", "evaluator"]
    status: Literal["neutral", "pass", "fail", "warn"] = "neutral"
    call_id: str | None = None
    ref_id: str | None = None


class SessionTimeline(ViewerModel):
    run_id: str
    user_id: str
    session_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str | None = None
    level: int
    status: Literal["completed", "incomplete", "unexecuted"]
    stop_reason: str | None = None
    outcome: str | None = None
    dataset_bound: bool = False
    dataset_source_path: str | None = None
    dataset_warning: str | None = None
    events: list[TimelineEvent] = Field(default_factory=list)


class ConversationMessageView(ViewerModel):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    turn: int
    is_current: bool = False


class ConversationToolCapsule(ViewerModel):
    event_index: int
    turn: int
    call_index: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool = False
    is_current: bool = False


class ConversationRubricCapsule(ViewerModel):
    event_index: int
    turn: int
    status: Literal["pass", "fail", "error"]
    passed_count: int = 0
    failed_count: int = 0
    na_count: int = 0
    total_count: int = 0
    selected_item_id: str | None = None
    rubric_feedback: str | None = None
    misused_withdrawn_facts: list[str] = Field(default_factory=list)
    error: str | None = None
    is_current: bool = False


class PAWorkspaceView(ViewerModel):
    role: Literal["personal_agent"] = "personal_agent"
    visibility_note: str
    delivered_messages: list[ConversationMessageView] = Field(default_factory=list)
    available_tools: list[ToolSpecView] = Field(default_factory=list)
    tool_calls: list[ConversationToolCapsule] = Field(default_factory=list)
    method_name: str | None = None
    method_state: dict[str, Any] = Field(default_factory=dict)
    learning_update: dict[str, Any] | None = None
    frozen_state: dict[str, Any] | None = None


class RubricItemCheckView(ViewerModel):
    item_id: str
    category: str | None = None
    requirement: str | None = None
    mode: str | None = None
    applies_when: str | None = None
    status: str
    reason: str
    is_selected: bool = False


class RubricCheckPanelView(ViewerModel):
    source_label: str
    turn: int | None = None
    status: Literal["pending", "succeeded", "failed"] = "pending"
    reconstructed_input: dict[str, Any] | None = None
    recorded_input: dict[str, Any] | None = None
    judge_output: dict[str, Any] | None = None
    item_checks: list[RubricItemCheckView] = Field(default_factory=list)
    selected_item_id: str | None = None
    rubric_feedback: str | None = None
    misused_withdrawn_facts: list[str] = Field(default_factory=list)
    can_stop: bool | None = None
    env_diff_note: str | None = None
    env_diff: dict[str, Any] | None = None
    raw_error: str | None = None


class ReplyGenerationPanelView(ViewerModel):
    source_label: str
    turn: int | None = None
    level: int
    protocol_note: str
    reconstructed_input: dict[str, Any] | None = None
    recorded_input: dict[str, Any] | None = None
    recorded_reply: str | None = None
    reply_skipped: bool = False
    raw_error: str | None = None


class ScoringSliceView(ViewerModel):
    slice_name: Literal["turn1", "full_session"]
    status: str
    passed_items: int | None = None
    applicable_items: int | None = None
    all_passed: bool | None = None
    grades: list[RubricItemCheckView] = Field(default_factory=list)
    unscorable_reason: str | None = None
    error: str | None = None


class ScoringPanelView(ViewerModel):
    available: bool = False
    judge_mode: Literal["online_checks", "independent_judge", "unscored"] = "unscored"
    outcome: str | None = None
    penalized_turns: int | None = None
    q7_failed_ids: list[str] = Field(default_factory=list)
    turn1: ScoringSliceView | None = None
    full_session: ScoringSliceView | None = None
    note: str = ""


class PrivateMaterialsShell(ViewerModel):
    dataset_bound: bool = False
    source_label: str
    task_goal: str | None = None
    raw_user_utterances: list[str] = Field(default_factory=list)
    on_demand_facts: list[str] = Field(default_factory=list)
    withdrawn_facts: list[WithdrawnFactView] = Field(default_factory=list)
    active_facts: list[str] = Field(default_factory=list)
    rubric_items: list[EssentialRubricItem] = Field(default_factory=list)
    tool_env: dict[str, Any] | None = None


class UserWorkspaceView(ViewerModel):
    rubric_check: RubricCheckPanelView
    reply_generation: ReplyGenerationPanelView
    scoring: ScoringPanelView
    private_materials: PrivateMaterialsShell


class SessionCursorState(ViewerModel):
    run_id: str
    user_id: str
    session_id: str
    phase: Literal["learning", "terminal"]
    session_kind: str | None = None
    level: int
    status: Literal["completed", "incomplete", "unexecuted"]
    stop_reason: str | None = None
    cursor: int
    total_events: int
    current_event: TimelineEvent | None = None
    pa_workspace: PAWorkspaceView
    conversation_messages: list[ConversationMessageView] = Field(default_factory=list)
    conversation_tools: list[ConversationToolCapsule] = Field(default_factory=list)
    conversation_rubric_checks: list[ConversationRubricCapsule] = Field(default_factory=list)
    user_workspace: UserWorkspaceView
