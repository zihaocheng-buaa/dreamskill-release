"""InteractiveSystem protocol, built-in adapters (DreamSkill, NoSkill, FixedSkill), and system registry."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from pydantic import Field, model_validator

from dreamskill import (
    AppConfig, DataError, LearningRunError, ToolExecutor, UseRunError,
    init, learn, parse_skill, use,
)

from eval.types import EvalLevel, validate_level

from ._tool_chat import TEXT_ONLY_GUIDANCE, validate_tool_trace
from .client import TokenUsage
from .data import Contract, Message, require, write_json
from .interactive_data import NonEmptyText
from .systems import (
    LearnPublication, Snapshot, learning_publication, library_snapshot, native_usage, run_error_message,
    use_snapshot_after,
)

UNIFIED_RESPONDER_BASE_PROMPT: str = (
    "Produce the next assistant response to the supplied ordered conversation. "
    "Use earlier messages in this session when needed to interpret the current request or revise existing text. "
    "Use the language and format appropriate to the request. " + TEXT_ONLY_GUIDANCE
)


@dataclass(frozen=True)
class RespondFailure:
    """Native execution evidence captured when an adapter's respond() raises an exception."""

    session_id: str
    usage: TokenUsage
    native_run_dir: str | None = None
    state_intact: bool | None = None
    snapshot_before: Snapshot | None = None
    snapshot_after: Snapshot | None = None
    state_error: str | None = None


@dataclass(frozen=True)
class LearnFailure:
    """Native execution evidence captured when an adapter's learn_session() raises an exception."""

    session_id: str
    usage: TokenUsage
    native_run_dir: str | None = None


class TurnReply(Contract):
    """Single-turn assistant reply from InteractiveSystem.respond."""

    session_id: NonEmptyText
    response: str | None
    status: Literal["completed", "failed"]
    snapshot: Snapshot
    usage: TokenUsage
    native_run_dir: str | None = None
    error: str | None = None
    native_snapshot_id: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def consistent_status(self):
        if self.status == "completed":
            require(self.response is not None, "completed TurnReply must contain a response")
        else:
            require(self.response is None, "failed TurnReply must have response=null")
            require(bool(self.error and self.error.strip()), "failed TurnReply requires a non-empty error")
        return self


class LearnRecord(Contract):
    """State transition record from InteractiveSystem.learn_session."""

    session_id: NonEmptyText
    before: Snapshot
    after: Snapshot | None
    status: Literal["completed", "completed_with_errors", "failed", "skipped"]
    usage: TokenUsage
    native_run_dir: str | None = None
    error: str | None = None
    publication: LearnPublication | None = Field(default=None, exclude_if=lambda value: value is None)


class InteractiveSystem(Protocol):
    """Four-method public protocol shared by all five interactive evaluation systems."""

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot: ...
    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply: ...
    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord: ...
    async def freeze(self) -> Snapshot: ...


async def _respond_via_use(
    config: AppConfig,
    session_id: str,
    messages: list[Message],
    snapshot_fn: Callable[[], Snapshot],
    *,
    expected_snapshot: Snapshot | None = None,
    report_snapshot: Snapshot | None = None,
    mutation_error: str,
    on_failure: Callable[[RespondFailure], None] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    call_tool: ToolExecutor | None = None,
    max_tool_calls: int = 16,
) -> TurnReply:
    """Shared read-only respond helper delegating to dreamskill.usage.use and verifying snapshot immutability."""
    def _record_failure(failure: RespondFailure) -> None:
        if on_failure is not None:
            on_failure(failure)

    try:
        require(bool(messages) and messages[-1].role == "user", "respond requires messages ending with a user message")
        before = snapshot_fn()
        if expected_snapshot is not None:
            require(before == expected_snapshot, mutation_error)
    except Exception:
        _record_failure(
            RespondFailure(
                session_id=session_id,
                usage=TokenUsage(),
                native_run_dir=None,
                state_intact=False,
            )
        )
        raise

    try:
        tool_options = {}
        if tools:
            if call_tool is None:
                raise DataError("non-empty tools require call_tool")
            tool_options = {"tools": tools, "tool_executor": call_tool, "max_tool_calls": max_tool_calls}
        result = await use(
            config,
            request=messages[-1].content,
            context=[{"role": m.role, "content": m.content} for m in messages[:-1]],
            **tool_options,
        )
    except UseRunError as exc:
        detail = exc.details
        after, state_error = use_snapshot_after(snapshot_fn, before, detail.snapshot_id)
        _record_failure(RespondFailure(
            session_id=session_id, usage=native_usage(detail.usage),
            native_run_dir=str(detail.run_dir) if detail.run_dir is not None else None,
            state_intact=state_error is None, snapshot_before=report_snapshot or before,
            snapshot_after=report_snapshot if report_snapshot is not None and state_error is None else after,
            state_error=state_error,
        ))
        raise
    except Exception as exc:
        detail = getattr(exc, "_dreamskill_use_details", None)
        if detail is not None:
            after, state_error = use_snapshot_after(snapshot_fn, before, detail.snapshot_id)
            _record_failure(RespondFailure(
                session_id=session_id, usage=native_usage(detail.usage),
                native_run_dir=str(detail.run_dir) if detail.run_dir is not None else None,
                state_intact=state_error is None, snapshot_before=report_snapshot or before,
                snapshot_after=report_snapshot if report_snapshot is not None and state_error is None else after,
                state_error=state_error,
            ))
        else:
            _record_failure(RespondFailure(session_id, TokenUsage()))
        raise

    usage = native_usage(result.usage)
    try:
        after = snapshot_fn()
        require(after == before and result.snapshot_id == before.version, mutation_error)
    except (ValueError, OSError):
        _record_failure(RespondFailure(session_id, usage, str(result.run_dir), False))
        raise

    err_msg = (
        (result.error.message.strip() or f"use failed ({result.error.kind})")
        if result.error is not None
        else ("use failed" if result.status != "completed" else None)
    )
    return TurnReply(
        session_id=session_id,
        response=result.response,
        status="completed" if result.status == "completed" else "failed",
        snapshot=report_snapshot or after,
        usage=usage,
        native_run_dir=str(result.run_dir),
        error=err_msg,
    )


class DreamSkillSystem:
    """DreamSkill adapter using isolated per-persona libraries and real use/learn entrypoints."""

    def __init__(self, config: AppConfig, *, level: EvalLevel = 1):
        config.resolve_role("responder").read_api_key()
        self.original_config = config
        self.source_version = f"level-{validate_level(level)}"
        self.config: AppConfig | None = None
        self.persona_id: str | None = None
        self._frozen = False
        self._frozen_snapshot: Snapshot | None = None
        self._last_respond_failure: RespondFailure | None = None
        self._last_learn_failure: LearnFailure | None = None
        self._learning_state_error: str | None = None

    @property
    def last_respond_failure(self) -> RespondFailure | None:
        return self._last_respond_failure

    @property
    def last_learn_failure(self) -> LearnFailure | None:
        return self._last_learn_failure

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self.persona_id = persona_id
        self._frozen = False
        self._frozen_snapshot = None
        self._last_respond_failure = None
        self._last_learn_failure = None
        self._learning_state_error = None
        self.config = self.original_config.model_copy(update={"workspace": directory})
        init(self.config)
        write_json(directory / "config.json", self.config.model_dump(mode="json", exclude_unset=True))
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        require(self.config is not None, "DreamSkillSystem.start_trajectory must be called first")
        return library_snapshot(self.config)

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self._last_respond_failure = None
        require(self.config is not None, "DreamSkillSystem.start_trajectory must be called first")
        require(not self._learning_state_error, self._learning_state_error)
        return await _respond_via_use(
            self.config,
            session_id,
            messages,
            self.snapshot,
            expected_snapshot=self._frozen_snapshot if self._frozen else None,
            mutation_error="DreamSkillSystem.respond mutated persistent library state",
            on_failure=lambda failure: setattr(self, "_last_respond_failure", failure),
            tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
        )

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        self._last_learn_failure = LearnFailure(session_id, TokenUsage())
        require(self.config is not None, "DreamSkillSystem.start_trajectory must be called first")
        require(not self._frozen, "DreamSkillSystem cannot learn after freeze")
        require(not self._learning_state_error, self._learning_state_error)
        before = self.snapshot()
        conversation = {
            "conversation_id": session_id,
            "source_name": "benchmark-interactive",
            "source_version": self.source_version,
            "messages": [m.model_dump() for m in messages],
        }
        if tool_trace:
            trace = validate_tool_trace(tool_trace)
            conversation["task_results"] = [{"content": json.dumps(trace, ensure_ascii=False, sort_keys=True)}]
        try:
            native = await learn(self.config, conversations=conversation)
            status = native.status
            errors = [item.reason for item in native.items if item.status == "failed"]
            error = "\n".join(errors) or (native.error.message if native.error else None)
        except LearningRunError as exc:
            native, status, error = exc.details, "failed", run_error_message(exc)

        self._last_learn_failure = None
        after, publication = learning_publication(native, before, self.snapshot)
        self._learning_state_error = publication.state_error

        return LearnRecord(
            session_id=session_id, before=before, after=after, status=status,
            usage=native_usage(native.usage),
            native_run_dir=str(native.run_dir) if native.run_dir is not None else None,
            error=error,
            publication=publication,
        )

    async def freeze(self) -> Snapshot:
        require(self.config is not None, "DreamSkillSystem.start_trajectory must be called first")
        require(not self._learning_state_error, self._learning_state_error)
        snap = self.snapshot()
        if self._frozen:
            require(snap == self._frozen_snapshot, "DreamSkillSystem state changed after freeze")
            return snap
        self._frozen = True
        self._frozen_snapshot = snap
        return snap


class NoSkillSystem:
    """Baseline using the exact same OpenAI text model without skills; learn_session is a no-op."""

    def __init__(self, config: AppConfig):
        self.text_config = config.resolve_role("responder")
        self.text_config.read_api_key()
        self.original_config = config
        self.config: AppConfig | None = None
        self._frozen = False
        self._snapshot = Snapshot(version="noskill-v0", format="noskill.empty", data={"skills": []})
        self._empty_library: Snapshot | None = None
        self._last_respond_failure: RespondFailure | None = None

    @property
    def last_respond_failure(self) -> RespondFailure | None:
        return self._last_respond_failure

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self.config = self.original_config.model_copy(update={"workspace": directory})
        init(self.config)
        self._empty_library = library_snapshot(self.config)
        self._frozen = False
        self._last_respond_failure = None
        write_json(directory / "config.json", {"persona_id": persona_id, "text": self.text_config.model_dump(mode="json")})
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        return self._snapshot

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self._last_respond_failure = None
        config = self.config
        require(config is not None, "NoSkillSystem.start_trajectory must be called first")
        return await _respond_via_use(
            config,
            session_id,
            messages,
            lambda: library_snapshot(config),
            expected_snapshot=self._empty_library,
            report_snapshot=self.snapshot(),
            mutation_error="NoSkillSystem empty library changed",
            on_failure=lambda failure: setattr(self, "_last_respond_failure", failure),
            tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
        )

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        require(self.config is not None, "NoSkillSystem.start_trajectory must be called first")
        require(not self._frozen, "NoSkillSystem cannot learn after freeze")
        snap = self.snapshot()
        return LearnRecord(
            session_id=session_id,
            before=snap,
            after=snap,
            status="skipped",
            usage=TokenUsage(),
            native_run_dir=None,
            error=None,
        )

    async def freeze(self) -> Snapshot:
        require(self.config is not None, "NoSkillSystem.start_trajectory must be called first")
        require(library_snapshot(self.config) == self._empty_library, "NoSkillSystem empty library changed")
        self._frozen = True
        return self.snapshot()


def _discover_skill_files(skills_path: Path) -> dict[str, Path]:
    path = Path(skills_path).resolve()
    require(path.exists(), f"fixed skills path does not exist: {path}")
    discovered: dict[str, Path] = {}
    if path.is_file():
        skill_id = path.parent.name if path.name == "SKILL.md" else path.stem
        parse_skill(path.read_bytes(), skill_id, "v1")
        discovered[skill_id] = path
        return discovered

    require(path.is_dir(), f"fixed skills path must be a file or directory: {path}")
    if (path / "SKILL.md").is_file() and not any(
        child.is_dir() and (child / "SKILL.md").is_file() for child in path.iterdir()
    ):
        skill_id = path.name
        parse_skill((path / "SKILL.md").read_bytes(), skill_id, "v1")
        return {skill_id: path / "SKILL.md"}

    for child in sorted(path.iterdir()):
        if child.is_dir() and (child / "SKILL.md").is_file():
            skill_id = child.name
            target = child / "SKILL.md"
        elif child.is_file() and child.suffix == ".md" and child.name.upper() != "README.MD":
            skill_id = child.stem
            target = child
        else:
            continue
        require(skill_id not in discovered, f"duplicate fixed skill_id {skill_id!r} in {path}")
        parse_skill(target.read_bytes(), skill_id, "v1")
        discovered[skill_id] = target

    require(bool(discovered), f"no valid static SKILL.md files found under {path}")
    return discovered


class FixedSkillSystem:
    """Baseline mounting a static read-only skill catalog via dreamskill.usage.use; learn_session is a no-op."""

    def __init__(self, config: AppConfig, *, skills_path: Path):
        self.text_config = config.resolve_role("responder")
        self.text_config.read_api_key()
        config.resolve_role("skill_selector").read_api_key()
        self.original_config = config
        self.skills_path = Path(skills_path).resolve()
        self.skill_files = _discover_skill_files(self.skills_path)
        self.config: AppConfig | None = None
        self._frozen = False
        self._initial_snapshot: Snapshot | None = None
        self._last_respond_failure: RespondFailure | None = None

    @property
    def last_respond_failure(self) -> RespondFailure | None:
        return self._last_respond_failure

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self._frozen = False
        self._last_respond_failure = None
        self.config = self.original_config.model_copy(update={"workspace": directory})
        init(self.config, skill_files=self.skill_files)
        write_json(
            directory / "config.json",
            {
                "persona_id": persona_id,
                "fixed_skills_path": str(self.skills_path),
                "skill_ids": sorted(self.skill_files),
                "text": self.text_config.model_dump(mode="json"),
            },
        )
        self._initial_snapshot = self.snapshot()
        return self._initial_snapshot

    def snapshot(self) -> Snapshot:
        require(self.config is not None, "FixedSkillSystem.start_trajectory must be called first")
        return library_snapshot(self.config, snapshot_format="fixed_skill.library")

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self._last_respond_failure = None
        require(self.config is not None, "FixedSkillSystem.start_trajectory must be called first")
        return await _respond_via_use(
            self.config,
            session_id,
            messages,
            self.snapshot,
            expected_snapshot=self._initial_snapshot,
            mutation_error="FixedSkillSystem.respond mutated read-only skill library",
            on_failure=lambda failure: setattr(self, "_last_respond_failure", failure),
            tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
        )

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        require(self.config is not None, "FixedSkillSystem.start_trajectory must be called first")
        require(not self._frozen, "FixedSkillSystem cannot learn after freeze")
        snap = self.snapshot()
        return LearnRecord(
            session_id=session_id,
            before=snap,
            after=snap,
            status="skipped",
            usage=TokenUsage(),
            native_run_dir=None,
            error=None,
        )

    async def freeze(self) -> Snapshot:
        require(self.config is not None, "FixedSkillSystem.start_trajectory must be called first")
        snap = self.snapshot()
        require(snap == self._initial_snapshot, "FixedSkillSystem state changed before freeze")
        self._frozen = True
        return snap



SystemFactory = Callable[[AppConfig, dict[str, Any]], InteractiveSystem]
SYSTEM_REGISTRY: dict[str, SystemFactory] = {}


def register_system(name: str, factory: SystemFactory) -> None:
    require(bool(name and name.strip()), "system name must be non-empty")
    SYSTEM_REGISTRY[name] = factory


def get_system_factory(name: str) -> SystemFactory:
    if name not in SYSTEM_REGISTRY:
        raise ValueError(f"unknown interactive system {name!r}; registered: {sorted(SYSTEM_REGISTRY)}")
    return SYSTEM_REGISTRY[name]


def list_systems() -> list[str]:
    return sorted(SYSTEM_REGISTRY)


def create_system(name: str, config: AppConfig, **options: Any) -> InteractiveSystem:
    factory = get_system_factory(name)
    return factory(config, options)


def _create_dreamskill(config: AppConfig, options: dict[str, Any]) -> InteractiveSystem:
    return DreamSkillSystem(config, level=options.get("level", 1))


def _create_noskill(config: AppConfig, _options: dict[str, Any]) -> InteractiveSystem:
    return NoSkillSystem(config)


def _create_fixed_skill(config: AppConfig, options: dict[str, Any]) -> InteractiveSystem:
    fixed_skills = options.get("fixed_skills")
    if fixed_skills is None:
        raise ValueError("fixed_skill system requires --fixed-skills / fixed_skills path")
    return FixedSkillSystem(config, skills_path=Path(fixed_skills))


def _create_autoskill(config: AppConfig, options: dict[str, Any]) -> InteractiveSystem:
    from .interactive_external import AutoSkillSystem

    repo = options.get("autoskill_repo")
    return AutoSkillSystem(config, repo_path=Path(repo) if repo is not None else None)


def _create_skillopt(config: AppConfig, options: dict[str, Any]) -> InteractiveSystem:
    from .interactive_external import SkillOptSystem

    repo = options.get("skillopt_repo")
    return SkillOptSystem(config, repo_path=Path(repo) if repo is not None else None)


def _create_memory_rag(config: AppConfig, options: dict[str, Any]) -> InteractiveSystem:
    from .memory_rag import MemoryRAGSystem

    top_k = options.get("top_k", 5)
    return MemoryRAGSystem(config, top_k=top_k)


def _create_noskill_full_history(config: AppConfig, _options: dict[str, Any]) -> InteractiveSystem:
    from .memory_rag import FullHistoryNoSkillSystem

    return FullHistoryNoSkillSystem(config)


register_system("dreamskill", _create_dreamskill)
register_system("noskill", _create_noskill)
register_system("noskill_full_history", _create_noskill_full_history)
register_system("memory_rag", _create_memory_rag)
register_system("fixed_skill", _create_fixed_skill)
register_system("autoskill", _create_autoskill)
register_system("skillopt", _create_skillopt)
