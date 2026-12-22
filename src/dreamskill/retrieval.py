"""Pure BM25 and hybrid catalog skill recall (<=30 full catalog, >30 BM25 Top-30)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re

from dreamskill.config import DataError
from dreamskill.contracts.library import RankedSkill, RetrievalEvidence, SkillRef, SkillVersion
from dreamskill.contracts.conversation import InputMessage

SMALL_CATALOG_LIMIT = 30
DECISION_FULL_LIBRARY_LIMIT = 20
DECISION_PRECALL_TOP_K = 10


def query_text(messages: Sequence[InputMessage]) -> str:
    """Concatenate visible context messages and the current request into one recall query."""
    return "\n".join(m.content for m in messages)


def retrieval_terms(text: str) -> list[str]:
    return re.findall(
        r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]|[^\W_\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]+",
        text.casefold(),
    )


def bm25_scores(query: str, catalog: Sequence[SkillVersion]) -> list[float]:
    """Compute BM25 scores (k1=1.5, b=0.75) over name, description, and content."""
    return bm25_text_scores(query, ["\n".join((s.name, s.description, s.content)) for s in catalog])


def bm25_text_scores(query: str, documents: Sequence[str]) -> list[float]:
    docs = [Counter(retrieval_terms(text)) for text in documents]
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / len(docs) if docs else 0.0
    scores = [0.0] * len(docs)
    if not docs or average == 0.0:
        return scores
    for term in sorted(set(retrieval_terms(query))):
        frequency = sum(term in doc for doc in docs)
        idf = math.log(1 + (len(docs) - frequency + 0.5) / (frequency + 0.5))
        for i, doc in enumerate(docs):
            tf = doc[term]
            if tf:
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths[i] / average))
    return scores


def _check_unique_catalog(skills: Sequence[SkillVersion]) -> None:
    seen: set[str] = set()
    for skill in skills:
        if skill.skill_id in seen:
            raise DataError(f"catalog contains duplicate skill_id: {skill.skill_id!r}")
        seen.add(skill.skill_id)


def rank_skills_with_scores(
    query: str, skills: Sequence[SkillVersion], *, limit: int
) -> tuple[list[SkillVersion], list[RankedSkill]]:
    """Deterministically rank skills via BM25, breaking ties and zero scores by source order."""
    _check_unique_catalog(skills)
    if not skills or limit <= 0:
        return [], []
    scores = bm25_scores(query, skills)
    order = sorted(range(len(skills)), key=lambda i: (-scores[i], i))[:limit]
    selected = [skills[i] for i in order]
    ranked = [
        RankedSkill(
            skill_id=skills[i].skill_id,
            version=skills[i].version,
            rank=rank,
            score=scores[i],
        )
        for rank, i in enumerate(order, 1)
    ]
    return selected, ranked


def recall(messages: Sequence[InputMessage], catalog: Sequence[SkillVersion]) -> RetrievalEvidence:
    """Return full catalog (<=30) in source order or BM25 Top-30 (>30) with source-order tie-breaking."""
    query = query_text(messages)
    if len(catalog) > SMALL_CATALOG_LIMIT:
        mode = "bm25_top30"
        _, candidates = rank_skills_with_scores(query, catalog, limit=SMALL_CATALOG_LIMIT)
    else:
        mode = "full_catalog"
        _check_unique_catalog(catalog)
        scores = bm25_scores(query, catalog)
        candidates = [
            RankedSkill(skill_id=skill.skill_id, version=skill.version, rank=rank, score=score)
            for rank, (skill, score) in enumerate(zip(catalog, scores, strict=True), 1)
        ]
    return RetrievalEvidence(
        protocol="catalog-v1",
        mode=mode,
        limit=SMALL_CATALOG_LIMIT,
        query=query,
        source=[SkillRef(skill_id=s.skill_id, version=s.version) for s in catalog],
        candidates=candidates,
    )


def recalled_skills(evidence: RetrievalEvidence, catalog: Sequence[SkillVersion]) -> list[SkillVersion]:
    """Resolve candidate references from RetrievalEvidence in candidate order."""
    by_id = {s.skill_id: s for s in catalog}
    resolved: list[SkillVersion] = []
    for candidate in evidence.candidates:
        skill = by_id.get(candidate.skill_id)
        if skill is None or skill.version != candidate.version:
            raise DataError(
                f"recalled skill {candidate.skill_id}/{candidate.version} does not match catalog"
            )
        resolved.append(skill)
    return resolved
