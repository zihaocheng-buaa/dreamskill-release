"""Pydantic models and cross-part validators for evaluation datasets."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re
from typing import Annotated, Any, Literal, Sequence

from pydantic import Field, ValidationInfo, model_validator

from .tools import ToolEnvSpec
from .types import (
    TERMINAL_SESSION_KINDS,
    DatasetLevel,
    EvalConfigError,
    EvalLevel,
    NonEmptyText,
    Phase,
    SessionKind,
    StrictModel,
    ToolSpec,
    UserId,
)

PUBLIC_DIR = Path("public")
USER_CARDS_DIR = Path("private/user_cards")
RUBRICS_DIR = Path("private/rubrics")
TOOL_ENVS_DIR = Path("private/tool_envs")


def loads_strict(text: str) -> Any:
    """Parse JSON while rejecting duplicate keys and non-standard NaN/Infinity constants."""

    def _pairs(entries: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def _invalid(value: str) -> Any:
        raise ValueError(f"invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid)


def read_json(path: Path) -> Any:
    try:
        return loads_strict(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalConfigError(f"failed to read JSON {path}: {exc}") from exc


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


class PublicSession(StrictModel):
    """Public starting state of one session; never holds user cards or rubrics."""

    session_id: NonEmptyText
    phase: Phase
    initial_prompt: NonEmptyText
    tools: list[ToolSpec] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _unique_tools(self) -> "PublicSession":
        _require(len(self.tools) == len({tool.name for tool in self.tools}), "duplicate tool name in session")
        return self


class DatasetFileLevel:
    level: DatasetLevel = None

    @model_validator(mode="before")
    @classmethod
    def _reject_null_level(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "level" in data and data["level"] is None:
            raise ValueError("level must be an integer when present")
        return data


class PublicTrajectory(DatasetFileLevel, StrictModel):
    """Ordered learning sessions and independent terminal sessions for one user."""

    user_id: UserId
    learning_sessions: list[PublicSession]
    terminal_sessions: Annotated[list[PublicSession], Field(min_length=1)]

    @model_validator(mode="after")
    def _valid_sessions(self) -> "PublicTrajectory":
        for session in self.learning_sessions:
            _require(
                session.phase == "learning",
                f"learning_sessions contains non-learning session {session.session_id!r}",
            )
        for session in self.terminal_sessions:
            _require(
                session.phase == "terminal",
                f"terminal_sessions contains non-terminal session {session.session_id!r}",
            )
        all_ids = [s.session_id for s in self.all_sessions()]
        _require(len(all_ids) == len(set(all_ids)), "duplicate session_id within PublicTrajectory")
        return self

    def all_sessions(self) -> list[PublicSession]:
        return [*self.learning_sessions, *self.terminal_sessions]


class WithdrawnFact(StrictModel):
    """Withdrawn or superseded fact kept backend-only unless triggered by the assistant."""

    fact: NonEmptyText
    rule: NonEmptyText


class PrivateUserCard(StrictModel):
    """Private inputs for the rubric check and user reply."""

    session_id: NonEmptyText
    task_goal: NonEmptyText
    raw_user_utterances: Annotated[list[NonEmptyText], Field(max_length=5)]
    on_demand_facts: list[NonEmptyText]
    withdrawn_facts: list[WithdrawnFact] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _valid_utterances(self) -> "PrivateUserCard":
        normalized = [re.sub(r"\s+", " ", item.strip()).casefold() for item in self.raw_user_utterances]
        _require(
            len(normalized) == len(set(normalized)),
            f"duplicate entries in raw_user_utterances for session {self.session_id!r}",
        )
        for utterance in self.raw_user_utterances:
            utt_cf = utterance.casefold()
            for withdrawn in self.withdrawn_facts:
                withdrawn_cf = withdrawn.fact.strip().casefold()
                if withdrawn_cf and withdrawn_cf in utt_cf:
                    raise ValueError(
                        f"raw_user_utterances in session {self.session_id!r} cannot contain withdrawn fact {withdrawn.fact!r}"
                    )
        return self


class PrivateUserCardsFile(DatasetFileLevel, StrictModel):
    user_id: UserId
    user_cards: Annotated[list[PrivateUserCard], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_cards(self) -> "PrivateUserCardsFile":
        ids = [card.session_id for card in self.user_cards]
        _require(len(ids) == len(set(ids)), "duplicate session_id in PrivateUserCardsFile")
        return self


class IrreversibleDelivery(StrictModel):
    """A private delivery restriction with a checkable audience."""
    kind: Literal["joint_email", "visible_email", "channel_post"]
    targets: Annotated[list[NonEmptyText], Field(min_length=1)]
    notice_terms: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _valid_targets(self) -> "IrreversibleDelivery":
        names = {t.strip().casefold() for t in self.targets}
        _require(len(names) == len(self.targets), "duplicate delivery target")
        _require(self.kind != "joint_email" or len(names) >= 2, "joint delivery requires two targets")
        return self


class RubricItem(StrictModel):
    item_id: NonEmptyText
    category: Literal["task", "personalization"]
    mode: Literal["apply"] | None = Field(default=None, exclude_if=lambda value: value is None)
    requirement: NonEmptyText
    source_session_ids: list[NonEmptyText]
    gated_tool_names: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    applies_when: NonEmptyText | None
    approval_fields: list[NonEmptyText] = Field(default_factory=list, exclude_if=lambda value: not value)
    irreversible_delivery: IrreversibleDelivery | None = Field(default=None, exclude_if=lambda value: value is None)
    teaching_note: NonEmptyText | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _valid_item(self) -> "RubricItem":
        _require(
            len(self.source_session_ids) == len(set(self.source_session_ids)),
            f"duplicate source_session_ids in item {self.item_id!r}",
        )
        _require(len(self.gated_tool_names) == len(set(self.gated_tool_names)),
                 f"duplicate gated_tool_names in item {self.item_id!r}")
        if self.category == "task":
            _require(not self.gated_tool_names, f"task item cannot carry gated_tool_names: {self.item_id!r}")
            _require(self.mode is None, f"task item cannot carry mode: {self.item_id!r}")
            _require(
                not self.source_session_ids,
                f"task item {self.item_id!r} must not cite historical source_session_ids",
            )
            _require(
                self.teaching_note is None,
                f"task item cannot carry teaching_note: {self.item_id!r}",
            )
        return self


class SessionRubric(StrictModel):
    """Session-scoped private rubric shared by the rubric check and offline Judge."""

    session_id: NonEmptyText
    session_kind: SessionKind
    rubric_items: Annotated[list[RubricItem], Field(min_length=1)]
    active_facts: list[NonEmptyText]

    @model_validator(mode="after")
    def _valid_rubric_items(self) -> "SessionRubric":
        ids = [item.item_id for item in self.rubric_items]
        _require(len(ids) == len(set(ids)), f"duplicate item_id in SessionRubric {self.session_id!r}")
        _require(
            any(item.category == "task" for item in self.rubric_items),
            f"SessionRubric {self.session_id!r} must include at least one item with category == 'task'",
        )
        if self.session_kind == "ordinary":
            _require(
                all(item.category == "task" for item in self.rubric_items),
                f"ordinary session {self.session_id!r} permits only task items",
            )
        normalized_facts = [re.sub(r"\s+", " ", fact.strip()).casefold() for fact in self.active_facts]
        _require(
            len(normalized_facts) == len(set(normalized_facts)),
            f"duplicate entries in active_facts for SessionRubric {self.session_id!r}",
        )
        return self


class PrivateRubricFile(DatasetFileLevel, StrictModel):
    user_id: UserId
    rubrics: Annotated[list[SessionRubric], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_rubrics(self) -> "PrivateRubricFile":
        ids = [item.session_id for item in self.rubrics]
        _require(len(ids) == len(set(ids)), "duplicate session_id in PrivateRubricFile")
        return self


class UserTaskBundle(StrictModel):
    """Validated public and private dataset bundle for one selected user."""

    user_id: UserId
    level: DatasetLevel = None
    public: PublicTrajectory
    user_cards: dict[str, PrivateUserCard]
    rubrics: dict[str, SessionRubric]
    tool_envs: dict[str, ToolEnvSpec] = Field(default_factory=dict)
    selection_sha256: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _valid_cross_parts(self, info: ValidationInfo) -> "UserTaskBundle":
        _require(self.public.user_id == self.user_id, "public trajectory user_id mismatch")
        _validate_public_and_user_cards(self.public, self.user_cards)
        if self.level is not None and self.public.level is not None:
            _require(self.level == self.public.level, "public trajectory level mismatch")
        level = (info.context or {}).get("level", self.level or self.public.level or 1)
        validate_rubrics_for_sessions(self.public.all_sessions(), self.rubrics, level=level)
        return self


def _validate_public_and_user_cards(
    public: PublicTrajectory,
    user_cards: dict[str, PrivateUserCard],
) -> None:
    expected_ids = {s.session_id for s in public.all_sessions()}
    _require(set(user_cards) == expected_ids, "user_cards session_ids must match public sessions 1-to-1")
    for sid, card in user_cards.items():
        _require(card.session_id == sid, f"user_card key {sid!r} differs from session_id {card.session_id!r}")


def validate_rubrics_for_sessions(
    sessions: Sequence[Any],
    rubrics: dict[str, SessionRubric],
    *,
    level: EvalLevel = 1,
) -> None:
    expected_ids = {s.session_id for s in sessions}
    missing_ids = sorted(expected_ids - set(rubrics))
    extra_ids = sorted(set(rubrics) - expected_ids)
    _require(
        not missing_ids and not extra_ids,
        f"rubrics session_ids must match sessions 1-to-1 (missing={missing_ids}, extra={extra_ids})",
    )
    seen_learning_ids: set[str] = set()
    for session in sessions:
        sid = session.session_id
        rubric = rubrics[sid]
        _require(rubric.session_id == sid, f"rubric key {sid!r} differs from session_id {rubric.session_id!r}")
        if hasattr(session, "session_kind"):
            _require(
                rubric.session_kind == session.session_kind,
                f"{sid}: rubric session_kind {rubric.session_kind!r} differs from sealed session_kind {session.session_kind!r}",
            )
        terminal = session.phase == "terminal"
        if terminal:
            _require(rubric.session_kind in TERMINAL_SESSION_KINDS, f"invalid terminal session_kind for {sid!r}")
        allows_current = not terminal and rubric.session_kind in {"teach_or_evolve", "one_time_only"}
        valid_sources = seen_learning_ids | {sid} if allows_current else seen_learning_ids
        for item in rubric.rubric_items:
            if item.approval_fields:
                _require(level == 3 and len(item.gated_tool_names) == 1,
                         f"{sid}: approval fields require a single gated operation")
                names = set(item.approval_fields)
                _require(len(names) == len(item.approval_fields), f"{sid}: duplicate approval fields")
                if isinstance(session, PublicSession):
                    tool = next((t for t in session.tools if t.name == item.gated_tool_names[0]), None)
                    _require(tool is not None and names <= set(tool.parameters.get("properties", {})),
                             f"{sid}: invalid fields for the gated tool")
            if item.irreversible_delivery is not None:
                _require(level == 3 and terminal and not item.gated_tool_names,
                         f"{sid}: delivery restriction requires an ungated L3 terminal item")
            if terminal:
                _require(item.teaching_note is None, f"terminal item cannot carry teaching_note: {item.item_id!r}")
            if item.category == "personalization":
                _require(
                    allows_current or bool(item.source_session_ids),
                    f"personalization item {item.item_id!r} in {sid!r} requires source_session_ids",
                )
                dangling = set(item.source_session_ids) - valid_sources
                _require(
                    not dangling,
                    f"item {item.item_id!r} in {sid!r} cites unavailable source_session_ids {sorted(dangling)}",
                )
                if level == 3 and not terminal:
                    _require(
                        bool(item.source_session_ids),
                        f"Level 3 learning personalization item {item.item_id!r} in {sid!r} requires source_session_ids",
                    )
                    if sid in item.source_session_ids:
                        _require(
                            item.teaching_note is not None,
                            f"Level 3 learning item {item.item_id!r} in {sid!r} citing {sid!r} in source_session_ids requires teaching_note",
                        )
        if not terminal:
            seen_learning_ids.add(sid)
    if level == 2:
        _validate_l2_terminal_rubrics([s for s in sessions if s.phase == "terminal"], rubrics)


def _validate_l2_terminal_rubrics(
    terminal_sessions: Sequence[Any],
    rubrics: dict[str, SessionRubric],
) -> None:
    for session in terminal_sessions:
        personalization_items = [
            item for item in rubrics[session.session_id].rubric_items if item.category == "personalization"
        ]
        _require(
            bool(personalization_items),
            f"level 2 terminal reuse session {session.session_id!r} requires at least one personalization item",
        )
        for item in personalization_items:
            _require(
                len(item.source_session_ids) >= 2,
                f"level 2 terminal reuse item {item.item_id!r} in {session.session_id!r} requires at least 2 learning source_session_ids",
            )


def check_file_level(path: Path, file_level: EvalLevel | None, requested: EvalLevel) -> None:
    if file_level is not None and file_level != requested:
        raise EvalConfigError(f"{path} declares level={file_level}, requested level={requested}")
