"""Conversation identity and complete text learning batches."""

import copy
import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("identifier must contain non-whitespace characters")
    return value


Identifier = Annotated[str, Field(min_length=1), AfterValidator(_non_blank)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


def source_identity(name: str, version: str, method: str, record_id: str) -> str:
    """Never interpret a conversation hash or network identifier as identity."""
    payload = json.dumps([name, version, method, record_id], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class InputMessage(Contract):
    role: Literal["user", "assistant"]
    content: str


class SelectedSkill(Contract):
    skill_id: Identifier
    version: Identifier
    name: Identifier


class ToolActivity(Contract):
    """One public action and its observed result, in order before a reply."""

    call_ref: Identifier | None = None
    result_ref: Identifier | None = None
    call_id: Identifier
    name: str
    arguments: dict[str, JsonValue] | str
    output: str
    is_error: bool = Field(strict=True)


class TextMessage(Contract):
    message_id: Identifier | None = None
    role: Literal["user", "assistant"]
    content: str
    candidate_skills: list[SelectedSkill] | None = None
    selected_skills: list[SelectedSkill] | None = None
    tool_activity: list[ToolActivity] | None = None

    @model_validator(mode="after")
    def selection_belongs_to_reply(self) -> Self:
        if self.role != "assistant" and any(
            value is not None for value in (self.candidate_skills, self.selected_skills, self.tool_activity)
        ):
            raise ValueError("only assistant messages can record skill selection or tool activity")
        if self.candidate_skills is not None:
            candidates = {s.skill_id: s for s in self.candidate_skills}
            if len(candidates) != len(self.candidate_skills):
                raise ValueError("candidate skills must have distinct IDs")
            if any(candidates.get(s.skill_id) != s for s in self.selected_skills or []):
                raise ValueError("selected skills must match the recorded candidates and versions")
        return self


class Message(TextMessage):
    message_id: Identifier


class TextFeedback(Contract):
    feedback_id: Identifier
    content: str


class TextTaskResult(Contract):
    content: str


class TextConversation(Contract):
    """A caller's complete text conversation, before stable references are assigned."""
    conversation_id: Identifier | None = None
    source_name: Identifier = "personal-text"
    source_version: Identifier = "1"
    messages: Annotated[list[TextMessage], Field(min_length=1)]
    feedback: list[TextFeedback] | None = None
    task_results: list[TextTaskResult] | None = None

    def normalized_messages(self) -> list[Message]:
        return [
            Message(**(message.model_dump() | {"message_id": message.message_id or f"m{index}"}))
            for index, message in enumerate(self.messages)
        ]

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        msg_ids = [m.message_id for m in self.normalized_messages()]
        if len(msg_ids) != len(set(msg_ids)):
            raise ValueError("message_id must be unique within a conversation")
        if self.feedback is not None:
            fb_ids = [item.feedback_id for item in self.feedback]
            if len(fb_ids) != len(set(fb_ids)):
                raise ValueError("feedback_id must be unique within a conversation")
        return self


class TextSourceRecord(Contract):
    source_name: Identifier
    source_version: Identifier
    identity_method: Literal["conversation_id"] = "conversation_id"
    record_id: Identifier
    source_id: Digest

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.source_id != source_identity(
            self.source_name, self.source_version, self.identity_method, self.record_id
        ):
            raise ValueError("source_id does not match source name/version/conversation identity")
        return self


class Session(Contract):
    session_id: Identifier
    source: TextSourceRecord
    messages: Annotated[list[Message], Field(min_length=1)]
    raw_record: dict[str, JsonValue]

    @model_validator(mode="after")
    def check_messages(self) -> Self:
        if self.session_id != f"session-{self.source.source_id}":
            raise ValueError("session_id does not match source_id")
        ids = [message.message_id for message in self.messages]
        if len(ids) != len(set(ids)):
            raise ValueError("message_id must be unique within a session")
        raw = TextConversation.model_validate(self.raw_record)
        if (self.messages != raw.normalized_messages()
                or self.source.source_name != raw.source_name
                or self.source.source_version != raw.source_version
                or (raw.conversation_id is not None and self.source.record_id != raw.conversation_id)):
            raise ValueError("session differs from its raw text conversation")
        return self


class Feedback(Contract):
    feedback_id: Identifier
    session_id: Identifier
    content: str


class TaskResult(Contract):
    session_id: Identifier
    content: str


class LearningBatch(Contract):
    batch_id: Identifier
    sessions: Annotated[list[Session], Field(min_length=1)]
    feedback: list[Feedback] | None = None
    task_results: list[TaskResult] | None = None

    @model_validator(mode="after")
    def check_references(self) -> Self:
        ids = [session.session_id for session in self.sessions]
        sources = [session.source.source_id for session in self.sessions]
        if len(set(ids)) != len(ids) or len(set(sources)) != len(sources):
            raise ValueError("learning batch contains duplicate sessions or source identities")
        for item in [*(self.feedback or []), *(self.task_results or [])]:
            if item.session_id not in ids:
                raise ValueError(f"feedback/task result references session outside batch: {item.session_id}")
        feedback_ids = [(item.session_id, item.feedback_id) for item in self.feedback or []]
        if len(set(feedback_ids)) != len(feedback_ids):
            raise ValueError("feedback_id must be unique within its session")
        feedback_content = {(item.session_id, item.feedback_id): item.content for item in self.feedback or []}
        task_results_by_session: dict[str, list[str]] = {}
        for tr in self.task_results or []:
            task_results_by_session.setdefault(tr.session_id, []).append(tr.content)
        for session in self.sessions:
            for item in session.raw_record.get("feedback") or []:
                if feedback_content.get((session.session_id, item["feedback_id"])) != item["content"]:
                    raise ValueError("feedback differs from its raw text conversation")
            if "task_results" in session.raw_record and session.raw_record["task_results"] is not None:
                expected_results = [item["content"] for item in session.raw_record["task_results"]]
                if task_results_by_session.get(session.session_id, []) != expected_results:
                    raise ValueError("task_results differ from raw text conversation")
        return self


def build_learning_batch(
    conversations: TextConversation | Mapping[str, Any] | Sequence[TextConversation | Mapping[str, Any]],
    *,
    batch_id: str | None = None,
) -> LearningBatch:
    """Validate, copy, and normalize caller text conversations into an immutable LearningBatch."""
    from dreamskill.config import DataError

    resolved_batch_id = f"batch-{uuid.uuid4().hex}" if batch_id is None else batch_id
    if isinstance(conversations, (str, bytes)):
        raise DataError("conversations must be a conversation object or sequence of conversations")
    if isinstance(conversations, (TextConversation, Mapping)):
        records: list[Any] = [conversations]
    elif isinstance(conversations, Sequence):
        records = list(conversations)
    else:
        raise DataError("conversations must be a conversation object or sequence of conversations")
    if not records:
        raise DataError("conversations must contain at least one conversation")

    sessions: list[Session] = []
    feedback: list[Feedback] = []
    task_results: list[TaskResult] = []
    has_feedback = False
    has_task_results = False
    try:
        for index, record in enumerate(records):
            if isinstance(record, TextConversation):
                raw = record.model_dump(mode="json", exclude_unset=True)
            elif isinstance(record, Mapping):
                raw = copy.deepcopy(dict(record))
            else:
                raise DataError(f"conversation {index} must be a TextConversation or mapping")
            conversation = TextConversation.model_validate(raw)
            record_id = conversation.conversation_id or f"{resolved_batch_id}:{index}"
            source = TextSourceRecord(
                source_name=conversation.source_name,
                source_version=conversation.source_version,
                record_id=record_id,
                source_id=source_identity(
                    conversation.source_name,
                    conversation.source_version,
                    "conversation_id",
                    record_id,
                ),
            )
            session = Session(
                session_id=f"session-{source.source_id}",
                source=source,
                messages=conversation.normalized_messages(),
                raw_record=raw,
            )
            sessions.append(session)
            if conversation.feedback is not None:
                has_feedback = True
                feedback.extend(
                    Feedback(session_id=session.session_id, feedback_id=item.feedback_id, content=item.content)
                    for item in conversation.feedback
                )
            if conversation.task_results is not None:
                has_task_results = True
                task_results.extend(
                    TaskResult(session_id=session.session_id, content=item.content)
                    for item in conversation.task_results
                )
        return LearningBatch(
            batch_id=resolved_batch_id,
            sessions=sessions,
            feedback=feedback if has_feedback else None,
            task_results=task_results if has_task_results else None,
        )
    except (ValidationError, TypeError, ValueError) as exc:
        if isinstance(exc, DataError):
            raise
        raise DataError(f"text conversations: {exc}") from exc
