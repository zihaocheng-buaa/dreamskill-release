"""Public configuration, interaction, usage, report, and exception types for evaluation."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, JsonValue, model_validator

from ._config_types import (
    DatasetLevel, EvalConfigError, EvalError, EvalLevel, EvalOrderError, EvalStateError, EvalTurnError,
    FrozenModel, ModelConfig, NonEmptyText, PathInput, Phase, PositiveFloat, ReasoningEffort,
    RunLevel, RunStatus, SUPPORTED_LEVELS, ScoreStatus, SessionKind, SessionOutcome, SliceScoreStatus,
    StopReason, StrictModel, TERMINAL_SESSION_KINDS, TerminalSessionKind, UsageStatus, UserId,
    _coerce_tuple, _coerce_user_ids, validate_level,
)


DEFAULT_MAX_TURNS = 8


def default_max_turns(level: EvalLevel) -> int:
    """Return the common default for callers that still pass a level."""
    return DEFAULT_MAX_TURNS


def _unique_terminal_ids(ids: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    for sid in ids:
        if sid in seen:
            raise ValueError(f"duplicate terminal session_id {sid!r}")
        seen.add(sid)
    return ids


TerminalSelection = dict[
    UserId,
    Annotated[
        tuple[NonEmptyText, ...],
        BeforeValidator(_coerce_tuple),
        Field(min_length=1),
        AfterValidator(_unique_terminal_ids),
    ],
]


class RunConfig(FrozenModel):
    """Configuration for one EvalEnv evaluation run."""

    dataset_dir: PathInput
    output_dir: PathInput
    simulator: ModelConfig
    rubric_check: ModelConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    judge: ModelConfig | None = None
    level: RunLevel = 1
    user_ids: Annotated[tuple[UserId, ...] | None, BeforeValidator(_coerce_user_ids)] = None
    terminal_session_ids: TerminalSelection | None = Field(default=None, exclude_if=lambda value: value is None)
    max_turns: int = Field(default=DEFAULT_MAX_TURNS, ge=1)
    max_tool_calls_per_turn: Annotated[int, Field(ge=1, le=50)] = 20
    system_name: NonEmptyText | None = None

    @model_validator(mode="after")
    def _validate_user_ids(self) -> "RunConfig":
        if self.user_ids is not None:
            if not self.user_ids:
                raise ValueError("user_ids must not be empty when explicitly specified")
            if len(self.user_ids) != len(set(self.user_ids)):
                raise ValueError("user_ids must not contain duplicates")
        return self


class Message(FrozenModel):
    """One public message in a chronological session transcript."""

    message_id: NonEmptyText
    role: Literal["user", "assistant"]
    content: str


def _ensure_finite_json(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON value must not contain NaN or Infinity")
    if isinstance(value, dict):
        for item in value.values():
            _ensure_finite_json(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _ensure_finite_json(item)


def _deepcopy_dict(value: Any) -> Any:
    if isinstance(value, dict):
        _ensure_finite_json(value)
        return deepcopy(value)
    return value


JsonObject = Annotated[dict[str, JsonValue], BeforeValidator(_deepcopy_dict)]


class ToolSpec(FrozenModel):
    name: NonEmptyText
    description: NonEmptyText
    parameters: JsonObject

    @model_validator(mode="after")
    def _validate_parameters(self) -> "ToolSpec":
        from ._tool_args import validate_parameters_schema

        validate_parameters_schema(self.parameters)
        return self

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.parameters),
            },
        }


class ToolCall(FrozenModel):
    call_id: NonEmptyText
    name: NonEmptyText
    arguments: JsonObject


class ToolOutput(FrozenModel):
    call_id: NonEmptyText
    name: NonEmptyText
    content: str
    is_error: bool = False


class ToolCallRecord(FrozenModel):
    turn_index: Annotated[int, Field(ge=1)]
    call_index: Annotated[int, Field(ge=1)]
    call_id: NonEmptyText
    name: NonEmptyText
    arguments: JsonObject
    output: str
    is_error: bool = False
    calendar_owner_only: bool = Field(default=False, exclude_if=lambda value: not value)


class TurnInput(FrozenModel):
    """Public turn input delivered by EvalEnv.next_session or EvalEnv.step."""

    user_id: UserId
    session_id: NonEmptyText
    phase: Phase
    turn: Annotated[int, Field(ge=1)]
    max_turns: Annotated[int, Field(ge=1)]
    messages: Annotated[tuple[Message, ...], BeforeValidator(_coerce_tuple), Field(min_length=1)]
    tools: Annotated[tuple[ToolSpec, ...], BeforeValidator(_coerce_tuple)] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def _validate_messages(self) -> "TurnInput":
        if self.turn > self.max_turns:
            raise ValueError("turn cannot exceed max_turns")
        if self.messages[-1].role != "user":
            raise ValueError("TurnInput.messages must end with a user message")
        return self


class UsageSummary(FrozenModel):
    """Serializable per-role token usage summary distinguishing zero calls from unknown usage."""

    status: UsageStatus
    calls: Annotated[int, Field(ge=0)]
    missing_usage_calls: Annotated[int, Field(ge=0)]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None


class TokenUsage(FrozenModel):
    """Explicit call and token accounting; missing usage is tracked rather than reported as zero."""

    input_tokens: Annotated[int, Field(ge=0)] = 0
    output_tokens: Annotated[int, Field(ge=0)] = 0
    total_tokens: Annotated[int, Field(ge=0)] = 0
    calls: Annotated[int, Field(ge=0)] = 0
    missing_usage_calls: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _validate_counts(self) -> "TokenUsage":
        if self.missing_usage_calls > self.calls:
            raise ValueError("missing_usage_calls cannot exceed calls")
        if (self.input_tokens > 0 or self.output_tokens > 0 or self.total_tokens > 0) and self.calls == 0:
            raise ValueError("calls must be >= 1 when token counts are non-zero")
        return self

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            calls=self.calls + other.calls,
            missing_usage_calls=self.missing_usage_calls + other.missing_usage_calls,
        )

    @classmethod
    def unknown(cls, calls: int = 1) -> "TokenUsage":
        return cls(calls=calls, missing_usage_calls=calls)

    @classmethod
    def from_openai(cls, usage: Any) -> "TokenUsage":
        raw = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else usage
        if (
            isinstance(raw, dict)
            and type(raw.get("prompt_tokens")) is int
            and type(raw.get("completion_tokens")) is int
            and raw["prompt_tokens"] >= 0
            and raw["completion_tokens"] >= 0
        ):
            inp = raw["prompt_tokens"]
            out = raw["completion_tokens"]
            tot = raw.get("total_tokens")
            if type(tot) is not int or tot < 0:
                tot = inp + out
            return cls(
                input_tokens=inp,
                output_tokens=out,
                total_tokens=tot,
                calls=1,
                missing_usage_calls=0,
            )
        return cls.unknown(calls=1)

    @property
    def status(self) -> UsageStatus:
        if self.calls == 0:
            return "none"
        if self.missing_usage_calls == 0:
            return "complete"
        if self.missing_usage_calls < self.calls:
            return "partial"
        return "unknown"

    def to_summary(self) -> UsageSummary:
        status = self.status
        if status == "unknown":
            return UsageSummary(
                status=status,
                calls=self.calls,
                missing_usage_calls=self.missing_usage_calls,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
            )
        return UsageSummary(
            status=status,
            calls=self.calls,
            missing_usage_calls=self.missing_usage_calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
        )


class AssistantReply(FrozenModel):
    """Reply submitted by the external agent for one active TurnInput."""

    model_config = ConfigDict(allow_inf_nan=False)

    content: str | None = None
    status: Literal["completed", "failed"] = "completed"
    error: str | None = None
    usage: TokenUsage | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_status(self) -> "AssistantReply":
        if self.status == "completed":
            if self.content is None:
                raise ValueError("completed AssistantReply must provide string content")
            if self.error is not None:
                raise ValueError("completed AssistantReply must have error=None")
        else:
            if self.content is not None:
                raise ValueError("failed AssistantReply must have content=None")
            if not self.error or not self.error.strip():
                raise ValueError("failed AssistantReply requires a non-empty error message")
        return self

    @classmethod
    def failed(
        cls,
        error: str,
        *,
        usage: TokenUsage | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> "AssistantReply":
        return cls(
            content=None,
            status="failed",
            error=error,
            usage=usage,
            metadata=dict(metadata) if metadata is not None else {},
        )


class SessionEnd(FrozenModel):
    """End-of-session public summary returned by EvalEnv.step when a session terminates."""

    user_id: UserId
    session_id: NonEmptyText
    phase: Phase
    turns: Annotated[int, Field(ge=0)]
    max_turns: Annotated[int, Field(ge=1)]
    stop_reason: StopReason
    public_transcript: Annotated[tuple[Message, ...], BeforeValidator(_coerce_tuple), Field(min_length=1)]
    tool_trace: Annotated[tuple[ToolCallRecord, ...], BeforeValidator(_coerce_tuple)] = Field(
        default=(), exclude_if=lambda value: not value
    )


class PhaseMetrics(FrozenModel):
    """Single-phase (terminal or learning) evaluation metrics and audit denominators."""

    planned: Annotated[int, Field(ge=0)]
    completed: Annotated[int, Field(ge=0)]
    unexecuted: Annotated[int, Field(ge=0)]
    scored: Annotated[int, Field(ge=0)]
    turn1_scored: Annotated[int, Field(ge=0)]
    turn1_passed_items: Annotated[int, Field(ge=0)]
    turn1_applicable_items: Annotated[int, Field(ge=0)]
    turn1_all_passed: Annotated[int, Field(ge=0)]
    passed: Annotated[int, Field(ge=0)]
    early_stop_fail: Annotated[int, Field(ge=0)]
    max_turns_fail: Annotated[int, Field(ge=0)]
    system_error: Annotated[int, Field(ge=0)]
    unscorable: Annotated[int, Field(ge=0)]
    turn1_micro_rate: float | None
    turn1_macro_rate: float | None
    avg_turns: float | None
    turn1_task_passed_items: Annotated[int, Field(ge=0)] = 0
    turn1_task_applicable_items: Annotated[int, Field(ge=0)] = 0
    turn1_task_micro_rate: float | None = None
    turn1_personalization_scored: Annotated[int, Field(ge=0)] = 0
    turn1_personalization_passed_items: Annotated[int, Field(ge=0)] = 0
    turn1_personalization_applicable_items: Annotated[int, Field(ge=0)] = 0
    turn1_personalization_all_passed: Annotated[int, Field(ge=0)] = 0
    turn1_personalization_micro_rate: float | None = None
    turn1_personalization_macro_rate: float | None = None
    final_task_passed_items: Annotated[int, Field(ge=0)] = 0
    final_task_applicable_items: Annotated[int, Field(ge=0)] = 0
    final_task_micro_rate: float | None = None
    final_personalization_passed_items: Annotated[int, Field(ge=0)] = 0
    final_personalization_applicable_items: Annotated[int, Field(ge=0)] = 0
    final_personalization_micro_rate: float | None = None


class UserReport(FrozenModel):
    """Per-user terminal and learning metric breakdown."""

    user_id: UserId
    planned_learning: Annotated[int, Field(ge=0)]
    completed_learning: Annotated[int, Field(ge=0)]
    planned_terminal: Annotated[int, Field(ge=0)]
    completed_terminal: Annotated[int, Field(ge=0)]
    terminal: PhaseMetrics
    learning: PhaseMetrics


class RoleUsageReport(FrozenModel):
    """Role-separated token usage summary across system, simulator, and offline judge."""

    system_learning_respond: UsageSummary
    system_learning_internal: UsageSummary
    system_terminal_respond: UsageSummary
    system_respond_total: UsageSummary
    simulator_learning: UsageSummary
    simulator_terminal: UsageSummary
    simulator_total: UsageSummary
    judge_learning: UsageSummary
    judge_terminal: UsageSummary
    judge_turn1_scoring: UsageSummary
    judge_full_session_scoring: UsageSummary
    judge_total: UsageSummary


class EvalReport(FrozenModel):
    """Evaluation report returned by EvalEnv.close() and persisted to report/report.json."""

    format_version: str = "eval-report-v3"
    level: RunLevel = 1
    dataset_dir: NonEmptyText
    system_name: str | None
    user_ids: Annotated[tuple[UserId, ...], BeforeValidator(_coerce_tuple)]
    max_turns: Annotated[int, Field(ge=1)]
    run_status: RunStatus
    score_status: ScoreStatus
    planned_learning_sessions: Annotated[int, Field(ge=0)]
    completed_learning_sessions: Annotated[int, Field(ge=0)]
    planned_terminal_sessions: Annotated[int, Field(ge=0)]
    completed_terminal_sessions: Annotated[int, Field(ge=0)]
    terminal: PhaseMetrics
    learning: PhaseMetrics
    users: dict[str, UserReport]
    usage: RoleUsageReport
    judge_calls: Annotated[int, Field(ge=0)]
    judge_config: ModelConfig | None
    run_dir: NonEmptyText
    report_dir: NonEmptyText
    report_path: NonEmptyText
    error: str | None = None
