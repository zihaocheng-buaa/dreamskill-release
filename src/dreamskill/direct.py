"""Validate complete updates returned in one writing call. No extra planning call."""

from typing import Annotated, Literal

from pydantic import Field

from dreamskill.config import DataError
from dreamskill.contracts.conversation import Contract, Identifier
from dreamskill.contracts.decision import Decision, DecisionOutput, skills_by_name
from dreamskill.contracts.library import LibraryState
from dreamskill.contracts.types import CandidateDraft, DecisionSet
from dreamskill.draft_text import validate_text


class DirectUpdate(Contract):
    operation: Literal["create", "edit", "skip"]
    name: Identifier | None
    reason: Identifier | None
    evidence_refs: list[Identifier]
    draft: CandidateDraft | None


class DirectOutput(Contract):
    updates: Annotated[list[DirectUpdate], Field(min_length=1)]

    def as_decisions(self, library: LibraryState) -> DecisionOutput:
        """Derive the audit metadata from the finished entries without a planning prompt."""
        existing = skills_by_name(library)
        decisions = []
        for item in self.updates:
            if (item.operation == "skip") != (item.draft is None):
                raise DataError("only a skip must have a null draft")
            if item.draft is not None:
                validate_text(item.draft, existing.get(item.name))
            decisions.append(Decision(
                operation=item.operation, name=item.name, reason=item.reason, evidence_refs=item.evidence_refs,
                requirements=[item.reason] if item.draft and item.reason else [],
            ))
        return DecisionOutput(decisions=decisions)


class DirectSet(DecisionSet):
    drafts: dict[str, CandidateDraft]
