"""Public domain-facing types for the DreamSkill model runtime (no SDK types)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, JsonValue, ValidationError, model_validator

from dreamskill.config import DataError, PositiveInt
from dreamskill.contracts.conversation import Contract, Identifier, InputMessage, NonnegativeInt
from dreamskill.contracts.library import StorageID
from dreamskill.contracts.runs import CallAction, CallRecord, CallStage
from dreamskill.contracts.types import RunFailure, TokenUsage


class ChatMessage(Contract):
    """One system, user, or assistant chat message submitted to the model runtime."""

    role: Literal["system", "user", "assistant"]
    content: str


def _copy_json_dict(value: Any) -> Any:
    return deepcopy(value) if isinstance(value, dict) else value


class UseToolSpec(Contract):
    """A function that can be offered to the responder."""

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str | None = None
    parameters: Annotated[dict[str, JsonValue] | None, BeforeValidator(_copy_json_dict)] = None
    strict: bool | None = None

    @model_validator(mode="after")
    def _validate_parameters(self) -> "UseToolSpec":
        if self.parameters is not None:
            from dreamskill.runtime.tool_loop import validate_parameters_schema

            validate_parameters_schema(self.parameters)
        return self

    def to_openai_tool(self) -> dict[str, Any]:
        return {"type": "function", "function": self.model_dump(mode="json", exclude_none=True)}


class UseToolCall(Contract):
    """The parsed arguments for one responder tool call."""

    call_id: Identifier
    name: Identifier
    arguments: dict[str, JsonValue]


class UseToolOutput(Contract):
    """One tool observation, with content ready to send to the responder."""

    call_id: Identifier
    name: Identifier
    content: str
    is_error: bool = False


type ToolExecutor = Callable[[UseToolCall], Awaitable[UseToolOutput]]
type ToolInput = UseToolSpec | Mapping[str, Any]


def normalize_tools(
    tools: Sequence[ToolInput] | None, tool_executor: ToolExecutor | None, max_tool_calls: int
) -> tuple[UseToolSpec, ...]:
    """Validate and snapshot the tools before model delivery."""
    if type(max_tool_calls) is not int or max_tool_calls < 1:
        raise DataError("max_tool_calls must be an integer of at least 1")
    if tools is None:
        return ()
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise DataError("tools must be a sequence of tool definitions or None")
    if tools and not callable(tool_executor):
        raise DataError("non-empty tools require a callable tool_executor")

    normalized = []
    for index, tool in enumerate(tools):
        if isinstance(tool, UseToolSpec):
            normalized.append(tool.model_copy(deep=True))
            continue
        if isinstance(tool, Mapping):
            raw = dict(tool)
            if "type" in raw:
                if raw["type"] != "function" or set(raw) != {"type", "function"}:
                    raise DataError(f"tools[{index}] must be an OpenAI function tool")
                raw = raw["function"]
        else:
            raise DataError(f"tools[{index}] must be a UseToolSpec or mapping")
        try:
            normalized.append(UseToolSpec.model_validate(raw, strict=True))
        except ValidationError as exc:
            raise DataError(f"invalid tools[{index}]: {exc}") from exc
    if len({tool.name for tool in normalized}) != len(normalized):
        raise DataError("tool names must be unique")
    from dreamskill.runtime.tool_loop import validate_parameters_schema

    for index, tool in enumerate(normalized):
        if tool.parameters is not None:
            try:
                validate_parameters_schema(tool.parameters)
            except ValueError as exc:
                raise DataError(f"invalid tools[{index}].parameters: {exc}") from exc
    return tuple(normalized)


class CallSpec(Contract):
    """Logical call identity and archive metadata for one model delivery."""

    call_id: StorageID
    kind: Literal["learn", "use"]
    stage: CallStage
    action: CallAction
    decision_id: StorageID | None = None
    round_number: PositiveInt | None = None
    task_id: Identifier | None = None
    repeat_index: NonnegativeInt | None = None


class ModelCallError(DataError):
    """Typed failure raised when a logical model delivery does not produce a valid result."""

    def __init__(self, failure: RunFailure, call_record: CallRecord) -> None:
        self.kind = failure.kind
        self.failure = failure
        self.call_record = call_record
        super().__init__(failure.message)

    @property
    def call_id(self) -> str:
        return self.call_record.call_id

    @property
    def usage(self) -> TokenUsage:
        return self.call_record.usage


class CallArchiveError(RuntimeError):
    """Fatal error raised when a required CallRecord cannot be persisted to the run archive.

    Distinct from ModelCallError (and DataError) so per-item/selection handlers cannot swallow
    required archive persistence failures as ordinary model failures. Carries the exact known
    usage, in-memory CallRecord, underlying archive exception, and any prior model failure
    diagnostics.
    """

    def __init__(
        self,
        call_record: CallRecord,
        archive_error: Exception,
        *,
        original_error: BaseException | None = None,
        archive_message: str | None = None,
    ) -> None:
        self.call_record = call_record
        self.archive_error = archive_error
        self.original_error = original_error
        self.failure = call_record.error
        self.archive_message = archive_message or str(archive_error) or type(archive_error).__name__
        detail = f"failed to archive call {call_record.call_id!r}: {self.archive_message}"
        if call_record.error is not None:
            detail = f"{detail} (prior {call_record.error.kind}: {call_record.error.message})"
        super().__init__(detail)

    @property
    def call_id(self) -> str:
        return self.call_record.call_id

    @property
    def usage(self) -> TokenUsage:
        return self.call_record.usage


def normalize_messages(
    messages: Sequence[ChatMessage | InputMessage | Mapping[str, Any]],
) -> tuple[ChatMessage, ...]:
    """Validate and copy caller messages into an immutable sequence before model calls."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise DataError("messages must be a nonempty sequence of chat messages")
    normalized: list[ChatMessage] = []
    for index, item in enumerate(messages):
        try:
            if isinstance(item, ChatMessage):
                normalized.append(item.model_copy())
            elif isinstance(item, InputMessage):
                normalized.append(ChatMessage(role=item.role, content=item.content))
            elif isinstance(item, Mapping):
                normalized.append(ChatMessage.model_validate(dict(item), strict=True))
            else:
                raise DataError(f"messages[{index}] must be a ChatMessage, InputMessage, or mapping")
        except ValidationError as exc:
            raise DataError(f"invalid messages[{index}]: {exc}") from exc
    return tuple(normalized)
