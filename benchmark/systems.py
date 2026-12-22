"""Public event interface and the DreamSkill adapter. No reference labels enter here."""

from pathlib import Path
from typing import Callable, Literal, Protocol

from pydantic import Field, JsonValue, model_validator

from dreamskill import (
    AppConfig, DataError, LearnErrorDetails, LearnRun, LearningRunError, MessageRef,
    TokenUsage as NativeTokenUsage, UseRunError,
    init, learn, read_library, use,
)

from .client import TokenUsage
from .data import Contract, Message, Text, write_json


class Event(Contract):
    kind: Literal["message", "probe", "snippet_end"]
    snippet_id: Text
    message: Message | None = None
    before_message_id: Text | None = None

    @model_validator(mode="after")
    def fields_for_kind(self):
        if (self.message is not None) != (self.kind == "message"):
            raise ValueError("only message events contain a message")
        if (self.before_message_id is not None) != (self.kind == "probe"):
            raise ValueError("only probe events name a target response")
        return self


class Snapshot(Contract):
    version: Text
    format: Text
    data: dict[str, JsonValue]


def library_snapshot(
    config: AppConfig, *, snapshot_format: str = "dreamskill.library", snapshot_id: str | None = None,
) -> Snapshot:
    library = read_library(config, snapshot_id=snapshot_id)
    return Snapshot(version=library.snapshot.snapshot_id, format=snapshot_format, data=library.model_dump(mode="json"))


def native_usage(usage: NativeTokenUsage) -> TokenUsage:
    return TokenUsage.model_validate(usage.model_dump())


def run_error_message(exc: LearningRunError | UseRunError) -> str:
    message = str(exc)
    if exc.archive_error and exc.archive_error not in message:
        return f"{message}; archive: {exc.archive_error}"
    return message


def archive_io_failure(exc: LearningRunError | UseRunError) -> bool:
    cause = exc.__cause__
    return exc.archive_error is not None and (
        isinstance(cause, OSError) or isinstance(getattr(cause, "__cause__", None), OSError)
    )


def use_snapshot_after(
    snapshot: Callable[[], Snapshot], before: Snapshot, native_snapshot_id: str | None,
) -> tuple[Snapshot | None, str | None]:
    try:
        after = snapshot()
    except (DataError, OSError) as exc:
        return None, f"formal library reread failed: {exc}"
    if after != before:
        return after, f"formal snapshot changed during use (before={before.version!r}, after={after.version!r})"
    if native_snapshot_id not in {None, before.version}:
        return after, f"use snapshot {native_snapshot_id!r} differs from {before.version!r}"
    return after, None


class LearnPublication(Contract):
    published: bool | None
    stage: str | None
    initial_snapshot_id: str | None
    final_snapshot_id: str | None
    state_error: str | None = None


def _learning_state_error(
    native: LearnRun | LearnErrorDetails,
    before: Snapshot,
    after: Snapshot,
) -> str | None:
    if native.initial_snapshot_id not in {None, before.version}:
        return f"learning initial snapshot {native.initial_snapshot_id!r} differs from {before.version!r}"
    if native.published is None:
        return "learning publication state is unknown"
    if native.final_snapshot_id is not None and native.final_snapshot_id != after.version:
        return f"learning final snapshot {native.final_snapshot_id!r} differs from actual {after.version!r}"
    if isinstance(native, LearnErrorDetails) and native.published:
        return "learning failed after publication"
    if native.published and before.version == after.version:
        return "learning reported publication but the snapshot version stayed the same"
    if not native.published and before != after:
        return "learning reported no publication but the formal snapshot changed"
    return None


def learning_publication(
    native: LearnRun | LearnErrorDetails, before: Snapshot, snapshot: Callable[[], Snapshot],
) -> tuple[Snapshot | None, LearnPublication]:
    try:
        after = snapshot()
    except (DataError, OSError) as exc:
        after = None
        state_error = f"formal library reread failed: {exc}"
    else:
        state_error = _learning_state_error(native, before, after)
    return after, LearnPublication(
        published=native.published, stage=native.stage, initial_snapshot_id=native.initial_snapshot_id,
        final_snapshot_id=native.final_snapshot_id, state_error=state_error,
    )


class Recognition(Contract):
    content: Text
    scope: Text
    evidence: list[Text]


class LearningRecord(Contract):
    snippet_id: Text
    target_user_ids: list[Text]
    messages: list[Message]
    recognized: list[Recognition] | None
    before: Snapshot
    after: Snapshot | None
    status: Literal["completed", "completed_with_errors", "failed"]
    native_run_dir: Text | None
    native_decisions: list[dict[str, JsonValue]]
    error: str | None
    usage: TokenUsage | None = Field(default=None, exclude_if=lambda value: value is None)
    publication: LearnPublication | None = Field(default=None, exclude_if=lambda value: value is None)


class ReplyRecord(Contract):
    snippet_id: Text
    before_message_id: Text
    messages: list[Message]
    snapshot: Snapshot
    response: str | None
    status: Literal["completed", "failed"]
    native_run_dir: Text | None
    error: str | None
    usage: TokenUsage | None = Field(default=None, exclude_if=lambda value: value is None)
    native_snapshot_id: Text | None = None
    after: Snapshot | None = None
    state_error: str | None = None


class StepResult(Contract):
    learning: LearningRecord | None = None
    reply: ReplyRecord | None = None

    @model_validator(mode="after")
    def one_observation(self):
        if self.learning is not None and self.reply is not None:
            raise ValueError("a probe and a learning checkpoint are separate events")
        return self


class System(Protocol):
    async def start_session(self, session_id: str, directory: Path) -> Snapshot: ...
    async def step(self, event: Event) -> StepResult: ...
    async def finish_session(self) -> Snapshot: ...


class DreamSkill:
    """Use isolated personal libraries and the application's real learn/use paths."""

    def __init__(self, config: AppConfig, *, learn_unit: Literal["snippet", "turn"]):
        if learn_unit not in {"snippet", "turn"}:
            raise ValueError("learn_unit must be snippet or turn")
        self.original_config = config
        self.learn_unit = learn_unit
        self.messages: list[Message] = []
        self.snippet_id: str | None = None

    async def start_session(self, session_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self.session_id = session_id
        self.config = self.original_config.model_copy(update={"workspace": directory})
        init(self.config)
        self.messages, self.snippet_id = [], None
        write_json(directory / "config.json", self.config.model_dump(mode="json", exclude_unset=True))
        return self._snapshot()

    def _snapshot(self) -> Snapshot:
        return library_snapshot(self.config)

    async def step(self, event: Event) -> StepResult:
        if self.snippet_id is None:
            self.snippet_id = event.snippet_id
        if event.snippet_id != self.snippet_id:
            raise ValueError("finish the current snippet before starting another")
        if event.kind == "message":
            self.messages.append(event.message)
            if self.learn_unit == "turn" and event.message.role == "assistant":
                return StepResult(learning=await self._learn([self.messages[-2].message_id]))
            return StepResult()
        if event.kind == "probe":
            if not self.messages or self.messages[-1].role != "user":
                raise ValueError("a probe must immediately follow its user request")
            before = self._snapshot()
            try:
                native = await use(self.config, request=self.messages[-1].content,
                                   context=[m.model_dump(include={"role", "content"}) for m in self.messages[:-1]])
                status = "completed" if native.status == "completed" else "failed"
                response = native.response
                error = native.error.message if native.error else None
            except UseRunError as exc:
                if not archive_io_failure(exc):
                    raise
                native, status, response, error = exc.details, "failed", None, run_error_message(exc)
            after, state_error = use_snapshot_after(self._snapshot, before, native.snapshot_id)
            if state_error:
                status, response = "failed", None
            return StepResult(reply=ReplyRecord(
                snippet_id=event.snippet_id, before_message_id=event.before_message_id,
                messages=list(self.messages), snapshot=before, after=after, response=response, status=status,
                native_run_dir=str(native.run_dir) if native.run_dir is not None else None,
                native_snapshot_id=native.snapshot_id, usage=native_usage(native.usage),
                error=error or state_error, state_error=state_error))
        if not self.messages or self.messages[-1].role != "assistant":
            raise ValueError("a learning snippet must end with its original assistant reply")
        result = StepResult()
        if self.learn_unit == "snippet":
            result.learning = await self._learn([m.message_id for m in self.messages if m.role == "user"])
        self.messages, self.snippet_id = [], None
        return result

    async def _learn(self, target_user_ids: list[str]) -> LearningRecord:
        before = self._snapshot()
        conversation = {
            "conversation_id": self.snippet_id, "source_name": "benchmark", "source_version": "evaluation-v1",
            "messages": [m.model_dump() for m in self.messages],
        }
        try:
            native = await learn(self.config, conversations=conversation)
            status = native.status
            errors = [item.reason for item in native.items if item.status == "failed"]
            error = "\n".join(errors) or (native.error.message if native.error else None)
        except LearningRunError as exc:
            if (exc.details.error is not None and exc.details.error.kind in {"archive_error", "run_error"}
                    and not (archive_io_failure(exc) or isinstance(exc.__cause__, OSError))):
                raise
            native, status, error = exc.details, "failed", run_error_message(exc)

        after, publication = learning_publication(native, before, self._snapshot)
        if native.published is None or native.initial_snapshot_id not in {None, before.version}:
            after = None
        elif native.final_snapshot_id is None:
            after = before if after == before else None
        elif after is None or after.version != native.final_snapshot_id:
            try:
                after = library_snapshot(self.config, snapshot_id=native.final_snapshot_id)
            except DataError as exc:
                after = None
                publication.state_error = f"{publication.state_error}; could not read learning snapshot: {exc}"
        recognized = None if native.recognized_requirements is None else [
            Recognition(content=req.text, scope=req.scope,
                        evidence=[ref.message_id for ref in req.evidence_refs if isinstance(ref, MessageRef)])
            for req in native.recognized_requirements
        ]
        decisions = [decision.model_dump(mode="json") for decision in native.decisions]
        return LearningRecord(
            snippet_id=self.snippet_id, target_user_ids=target_user_ids,
            messages=list(self.messages), recognized=recognized, before=before, after=after,
            status="failed" if publication.state_error else status,
            native_run_dir=str(native.run_dir) if native.run_dir is not None else None,
            native_decisions=decisions, error=error or publication.state_error,
            usage=native_usage(native.usage), publication=publication,
        )

    async def finish_session(self) -> Snapshot:
        if self.messages:
            raise ValueError("cannot finish with an incomplete snippet")
        return self._snapshot()
