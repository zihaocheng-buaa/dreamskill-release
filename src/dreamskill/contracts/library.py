"""Immutable skill versions, retrieval references, and explicit library snapshots."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from dreamskill.contracts.conversation import Contract, Digest, Identifier, NonnegativeInt

StorageID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=128)]


class SkillRef(Contract):
    skill_id: StorageID
    version: StorageID


class RankedSkill(SkillRef):
    rank: int = Field(strict=True, ge=1)
    score: float = Field(strict=True, ge=0, allow_inf_nan=False)


class RetrievalEvidence(Contract):
    protocol: Literal["catalog-v1"]
    mode: Literal["full_catalog", "bm25_top30"]
    limit: Literal[30]
    query: str
    source: list[SkillRef]
    candidates: list[RankedSkill]


class SkillHistoryEntry(Contract):
    run_id: StorageID
    reason: Identifier
    evidence_refs: Annotated[list[Identifier], Field(min_length=1)]


class EpisodeTurn(Contract):
    """One user's words and the public activity they responded to."""

    evidence_ref: Identifier
    excerpt: Identifier
    context_length: NonnegativeInt | None = None
    workflows: list[Identifier]
    skill_ids: list[StorageID]
    cited_by: dict[StorageID, list[StorageID]] = {}
    related_evidence: list[Identifier] = []


class LearningEpisode(Contract):
    """Withdrawn turns leave their position vacant so references remain stable."""

    run_id: StorageID
    source_id: Digest
    turns: list[EpisodeTurn | None]
    turn_digests: list[Digest | None] = Field(default_factory=list, exclude_if=lambda values: not values)

    @model_validator(mode="after")
    def matching_turns(self):
        if self.turn_digests and len(self.turn_digests) != len(self.turns):
            raise ValueError("turn digests must correspond to the original episode turns")
        return self


class LibrarySnapshot(Contract):
    library_id: StorageID
    snapshot_id: StorageID
    parent_snapshot_id: StorageID | None
    source_run_id: StorageID | None
    skills: dict[StorageID, StorageID]
    history: dict[StorageID, list[SkillHistoryEntry]] = {}
    episodes: list[LearningEpisode] = []

    @model_validator(mode="after")
    def distinct_episodes(self):
        if len({item.source_id for item in self.episodes}) != len(self.episodes):
            raise ValueError("a public session can occur only once in a snapshot")
        return self


class CurrentSnapshot(Contract):
    library_id: StorageID
    snapshot_id: StorageID


class SkillMetadata(Contract):
    skill_id: StorageID
    version: StorageID
    parent_version: StorageID | None
    source_run_id: StorageID | None
    skill_sha256: Digest


class SkillVersion(Contract):
    skill_id: StorageID
    version: StorageID
    name: Identifier
    description: Identifier
    content: Identifier


class LibraryState(Contract):
    snapshot: LibrarySnapshot
    skills: list[SkillVersion]

    @model_validator(mode="after")
    def exact_versions(self):
        actual = {skill.skill_id: skill.version for skill in self.skills}
        if len(actual) != len(self.skills) or actual != self.snapshot.skills:
            raise ValueError("loaded skills must exactly match snapshot version references")
        return self
