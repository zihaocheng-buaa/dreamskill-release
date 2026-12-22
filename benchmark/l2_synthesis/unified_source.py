"""Unified raw-source schema and strict JSON IO for L2 synthesis."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, model_validator

from benchmark.data import Contract, read_json, require, write_json


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must contain non-whitespace text")
    return value


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def _has_non_empty_string(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_has_non_empty_string(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_non_empty_string(item) for item in value)
    return False


NonEmptyText = Annotated[str, Field(min_length=1), AfterValidator(_non_blank)]
UserId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=128)]


class SourceMessage(Contract):
    """Single message turn inside a source episode transcript."""

    role: Literal["user", "assistant"]
    content: NonEmptyText


class SourceEpisode(Contract):
    """One raw interaction episode with optional authentic task materials."""

    ref: NonEmptyText
    domain_hint: NonEmptyText
    is_noise: bool = False
    materials: list[NonEmptyText] = Field(default_factory=list)
    messages: Annotated[list[SourceMessage], Field(min_length=1)]

    @model_validator(mode="after")
    def _has_user_turn(self) -> "SourceEpisode":
        require(
            any(message.role == "user" and message.content.strip() for message in self.messages),
            f"episode {self.ref!r} must include at least one non-blank user message",
        )
        return self


class UnifiedSourceUser(Contract):
    """Normalized multi-domain source user consumed by the L2 synthesis pipeline."""

    schema_version: Literal["unified-source-v1"]
    user_id: UserId
    source_datasets: Annotated[list[NonEmptyText], Field(min_length=1)]
    primary_domain: NonEmptyText
    profile: dict[str, Any]
    episodes: Annotated[list[SourceEpisode], Field(min_length=4)]
    utterance_pool: Annotated[list[NonEmptyText], Field(min_length=3)]

    @model_validator(mode="after")
    def _validate_invariants(self) -> "UnifiedSourceUser":
        require(
            _has_non_empty_string(self.profile),
            "profile must contain at least one non-empty string value",
        )
        refs = [episode.ref for episode in self.episodes]
        require(len(refs) == len(set(refs)), "duplicate episode ref across episodes")
        normalized_utterances = [_normalized(item) for item in self.utterance_pool]
        require(
            len(normalized_utterances) == len(set(normalized_utterances)),
            "utterance_pool must contain unique case-insensitive normalized strings",
        )
        return self

    def sessions_by_ref(self) -> dict[str, list[dict[str, str]]]:
        return {
            episode.ref: [message.model_dump() for message in episode.messages]
            for episode in self.episodes
        }

    def materials_by_ref(self) -> dict[str, list[str]]:
        return {episode.ref: list(episode.materials) for episode in self.episodes}


def load_unified_user(path: Path | str) -> UnifiedSourceUser:
    """Read and strictly validate one UnifiedSourceUser JSON file."""
    return UnifiedSourceUser.model_validate(read_json(Path(path)))


def save_unified_user(user: UnifiedSourceUser, path: Path | str) -> None:
    """Validate and atomically write one UnifiedSourceUser JSON file."""
    validated = user if isinstance(user, UnifiedSourceUser) else UnifiedSourceUser.model_validate(user)
    write_json(Path(path), validated.model_dump(mode="json"))
