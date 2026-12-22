"""Typed run-level exceptions and diagnostic details for learn and use."""

import asyncio
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from dreamskill.config import DataError
from dreamskill.contracts.conversation import Contract, Identifier
from dreamskill.contracts.decision import RecognizedRequirement
from dreamskill.contracts.library import StorageID
from dreamskill.contracts.runs import LearnItem, LearnStage, check_publication_state
from dreamskill.contracts.types import DecisionRecord, RunFailure, SkillSelection, TokenUsage


class LearnErrorDetails(Contract):
    """Typed diagnostic payload attached to LearningRunError and LearningCancelledError."""

    run_id: StorageID
    run_dir: Path | None = None
    library_id: StorageID
    batch_id: Identifier | None = None
    stage: LearnStage | None = None
    initial_snapshot_id: StorageID | None = None
    final_snapshot_id: StorageID | None = None
    published: bool | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    recognized_requirements: list[RecognizedRequirement] | None = None
    decisions: list[DecisionRecord] = []
    items: list[LearnItem] = []
    error: RunFailure | None = None
    archive_error: str | None = None

    @model_validator(mode="after")
    def publication_consistency(self) -> Self:
        check_publication_state(
            published=self.published,
            initial_snapshot_id=self.initial_snapshot_id,
            final_snapshot_id=self.final_snapshot_id,
        )
        return self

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


class UseErrorDetails(Contract):
    """Typed diagnostic payload attached to UseRunError."""

    run_id: StorageID
    run_dir: Path | None = None
    library_id: StorageID
    snapshot_id: StorageID | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    selection: SkillSelection | None = None
    response: str | None = None
    error: RunFailure | None = None
    archive_error: str | None = None


class _LearnExceptionMixin:
    details: LearnErrorDetails

    @property
    def run_id(self) -> str:
        return self.details.run_id

    @property
    def run_dir(self) -> Path | None:
        return self.details.run_dir

    @property
    def stage(self) -> LearnStage | None:
        return self.details.stage

    @property
    def initial_snapshot_id(self) -> str | None:
        return self.details.initial_snapshot_id

    @property
    def final_snapshot_id(self) -> str | None:
        return self.details.final_snapshot_id

    @property
    def published(self) -> bool | None:
        return self.details.published

    @property
    def usage(self) -> TokenUsage:
        return self.details.usage

    @property
    def recognized_requirements(self) -> list[RecognizedRequirement] | None:
        return self.details.recognized_requirements

    @property
    def decisions(self) -> list[DecisionRecord]:
        return self.details.decisions

    @property
    def items(self) -> list[LearnItem]:
        return self.details.items

    @property
    def completed_count(self) -> int:
        return self.details.completed_count

    @property
    def failed_count(self) -> int:
        return self.details.failed_count

    @property
    def adopted_count(self) -> int:
        return self.details.adopted_count

    @property
    def archive_error(self) -> str | None:
        return self.details.archive_error


class LearningRunError(_LearnExceptionMixin, DataError):
    """Raised when a batch learning run fails at the batch level after starting."""

    def __init__(self, details: LearnErrorDetails, message: str | None = None):
        self.details = details
        reason = message or (details.error.message if details.error else "learning run failed")
        location = f"; records: {details.run_dir}" if details.run_dir is not None else ""
        super().__init__(f"learning run {details.run_id} failed at {details.stage}: {reason}{location}")


class LearningCancelledError(_LearnExceptionMixin, asyncio.CancelledError):
    """Raised when a batch learning run is cancelled, preserving publication facts and usage."""

    def __init__(self, details: LearnErrorDetails, message: str | None = None):
        self.details = details
        super().__init__(message or f"learning run {details.run_id} cancelled at {details.stage}")


class UseRunError(DataError):
    """Raised on run-level I/O or infrastructure failures during use."""

    def __init__(self, details: UseErrorDetails, message: str | None = None):
        self.details = details
        reason = message or (details.error.message if details.error else "use run failed")
        location = f"; records: {details.run_dir}" if details.run_dir is not None else ""
        super().__init__(f"use run {details.run_id} failed: {reason}{location}")

    @property
    def run_id(self) -> str:
        return self.details.run_id

    @property
    def run_dir(self) -> Path | None:
        return self.details.run_dir

    @property
    def library_id(self) -> str:
        return self.details.library_id

    @property
    def snapshot_id(self) -> str | None:
        return self.details.snapshot_id

    @property
    def usage(self) -> TokenUsage:
        return self.details.usage

    @property
    def archive_error(self) -> str | None:
        return self.details.archive_error
