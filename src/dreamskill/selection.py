"""Shared production catalog skill selection for use and closed-book verification."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import re
from typing import Any

from dreamskill.contracts.library import LibraryState, RetrievalEvidence, SkillVersion
from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.types import Ablation, SelectionReview, SkillSelection
from dreamskill.presentation import format_material
from dreamskill.prompts.ablation import CONTEXT_SELECTION
from dreamskill.prompts.selection import SELECTION_PROMPT
from dreamskill.retrieval import recall, recalled_skills
from dreamskill.runtime import CallSpec, ChatMessage, ModelCallError, ModelRuntime


def selection_payload(
    messages: Sequence[InputMessage], candidates: Sequence[SkillVersion]
) -> dict[str, Any]:
    """Show the selector only visible messages, skill IDs, names, descriptions and section titles."""
    catalog = []
    for skill in candidates:
        headings = []
        fence = ""
        for line in skill.content.splitlines():
            if marker := re.match(r" {0,3}(`{3,}|~{3,})", line):
                if not fence:
                    fence = marker[1]
                elif marker[1].startswith(fence) and not line[marker.end():].strip():
                    fence = ""
            elif not fence and (heading := re.fullmatch(r" {0,3}##([ \t].*)", line)):
                title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[1]).strip()
                if title:
                    headings.append(title)
        catalog.append({
            "skill_id": skill.skill_id, "name": skill.name,
            "description": skill.description, "headings": headings,
        })
    return {
        "task_input": [m.model_dump(mode="json") for m in messages],
        "skill_catalog": catalog,
    }


def validate_selection_review(
    output: SelectionReview, candidates: Sequence[SkillVersion]
) -> None:
    """Each selected ID must identify exactly one recalled skill."""
    counts = Counter(s.skill_id for s in candidates)
    for skill_id in output.skill_ids:
        if not counts[skill_id]:
            raise ValueError(f"selection contains unknown skill ID: {skill_id!r}. Available IDs: {list(counts)!r}")
        if counts[skill_id] > 1:
            raise ValueError(f"selection contains ambiguous skill ID: {skill_id!r}")


def resolve_selection(
    output: SelectionReview,
    *,
    candidates: Sequence[SkillVersion],
    catalog: Sequence[SkillVersion],
    retrieval: RetrievalEvidence | None = None,
    call_id: str | None = None,
) -> SkillSelection:
    """Resolve validated SelectionReview into pinned SkillVersions loaded in original source order."""
    validate_selection_review(output, candidates)
    selected_ids = set(output.skill_ids)
    selected = [s.model_copy(deep=True) for s in catalog if s.skill_id in selected_ids]
    return SkillSelection(
        status="selected" if selected else "no_applicable",
        skills=selected,
        reason="Selected by ID from the catalog." if selected else "No skills selected.",
        call_id=call_id,
        retrieval=retrieval,
        error=None,
    )


async def select(
    messages: Sequence[InputMessage],
    library: LibraryState | Sequence[SkillVersion],
    runtime: ModelRuntime,
    *,
    call: CallSpec,
    ablation: Ablation | None = None,
    deadline: float | None = None,
) -> SkillSelection:
    """Recall candidate skills (<=30 full, >30 BM25 Top-30), assess applicability, load in source order."""
    catalog = list(library.skills) if isinstance(library, LibraryState) else list(library)
    evidence = recall(messages, catalog)
    candidates = recalled_skills(evidence, catalog)
    if not candidates:
        return SkillSelection(
            status="no_applicable",
            skills=[],
            reason="The catalog is empty.",
            call_id=None,
            retrieval=evidence,
            error=None,
        )

    if ablation and ablation.variant == "bm25":
        assert ablation.top_k is not None and ablation.min_score is not None
        ranked = sorted(evidence.candidates, key=lambda row: -row.score)
        selected = [
            row.skill_id for row in ranked[:ablation.top_k]
            if row.score > 0 and row.score >= ablation.min_score
        ]
        result = resolve_selection(
            SelectionReview(skill_ids=selected), candidates=candidates, catalog=catalog, retrieval=evidence,
        )
        return result.model_copy(update={"reason": "BM25 with a fixed score floor and limit."})

    payload = selection_payload(messages, candidates)
    if ablation:
        payload["personal_records"] = payload.pop("skill_catalog")
    chat_messages = (
        ChatMessage(role="system", content=CONTEXT_SELECTION if ablation else SELECTION_PROMPT),
        ChatMessage(
            role="user",
            content=format_material(payload),
        ),
    )
    try:
        output = await runtime.structured(
            "skill_selector",
            chat_messages,
            SelectionReview,
            validate=lambda parsed: validate_selection_review(parsed, candidates),
            call=call,
            tool_name="SelectionReview",
            deadline=deadline,
        )
    except ModelCallError as exc:
        return SkillSelection(
            status="failed",
            skills=[],
            reason="Skill selection failed.",
            call_id=call.call_id,
            retrieval=evidence,
            error=exc.failure,
        )
    return resolve_selection(
        output,
        candidates=candidates,
        catalog=catalog,
        retrieval=evidence,
        call_id=call.call_id,
    )
