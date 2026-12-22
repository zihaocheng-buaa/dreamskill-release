"""Recall and selection visibility, blind grading and personal preference outcomes."""

import pytest

from dreamskill import InputMessage, SelectionReview, SkillVersion
from dreamskill.contracts.evolution import CriterionResult, JudgeOutput, ValidationTaskOutput
from dreamskill.judge import judge_payload, validate_judge_output
from dreamskill.retrieval import bm25_scores, rank_skills_with_scores, recall, recalled_skills
from dreamskill.selection import resolve_selection, selection_payload, validate_selection_review
from dreamskill.verification.verdict import preference_passed
from tests.integration.learning_cases import grade, task


def _skill(
    skill_id: str,
    *,
    version: str = "v1",
    name: str | None = None,
    description: str = "General workflow guidance.",
    content: str = "Ordinary skill instructions.",
) -> SkillVersion:
    return SkillVersion(
        skill_id=skill_id,
        version=version,
        name=name or f"Skill {skill_id}",
        description=description,
        content=content,
    )


def test_recall_30_vs_31_skills_ties_zero_scores_and_empty_catalog():
    empty = recall([InputMessage(role="user", content="anything")], [])
    assert empty.mode == "full_catalog"
    assert empty.source == [] and empty.candidates == []

    thirty = [_skill(f"s{i:02d}", content="basalt" if i == 29 else "plain") for i in range(30)]
    ev30 = recall([InputMessage(role="user", content="basalt")], thirty)
    assert ev30.mode == "full_catalog"
    assert [c.skill_id for c in ev30.candidates] == [f"s{i:02d}" for i in range(30)]
    assert ev30.candidates[-1].score > 0 and all(c.score == 0.0 for c in ev30.candidates[:-1])

    thirty_one = [
        _skill(f"s{i:02d}", content="basalt" if i in {5, 30} else "plain")
        for i in range(31)
    ]
    ev31 = recall([InputMessage(role="user", content="basalt")], thirty_one)
    assert ev31.mode == "bm25_top30"
    assert len(ev31.candidates) == 30
    assert [c.skill_id for c in ev31.candidates[:2]] == ["s05", "s30"]
    assert ev31.candidates[0].score == pytest.approx(ev31.candidates[1].score)
    expected_zeros = [f"s{i:02d}" for i in range(30) if i != 5][:28]
    assert [c.skill_id for c in ev31.candidates[2:]] == expected_zeros
    assert [s.skill_id for s in recalled_skills(ev31, thirty_one)] == [c.skill_id for c in ev31.candidates]

    zero_ev = recall([InputMessage(role="user", content="unmatched-token-xyz")], thirty_one)
    assert zero_ev.mode == "bm25_top30"
    assert [c.skill_id for c in zero_ev.candidates] == [f"s{i:02d}" for i in range(30)]
    assert all(c.score == 0.0 for c in zero_ev.candidates)


@pytest.mark.parametrize("field,query,expected", [
    ("name", "BASALT", 0.28768207245178085),
    ("description", "火山", 0.5753641449035617),
    ("content", "basalt", 0.28768207245178085),
])
def test_bm25_indexes_name_description_content_and_cjk_chars(field: str, query: str, expected: float):
    values = {"name": "Title", "description": "Description", "content": "Body"}
    values[field] = "火山" if field == "description" else "basalt"
    catalog = [_skill("s0", **values)]
    scores = bm25_scores(query, catalog)
    assert scores[0] == pytest.approx(expected)
    selected, ranked = rank_skills_with_scores(query, catalog, limit=1)
    assert selected == catalog and ranked[0].score == pytest.approx(expected) and ranked[0].rank == 1


def test_selection_validation_source_order_and_metadata_isolation():
    catalog = [
        _skill("first", version="v1", content="PRIVATE_BODY_FIRST"),
        _skill("second", version="v2", content="PRIVATE_BODY_SECOND"),
    ]
    messages = [InputMessage(role="user", content="Prepare a brief update.")]
    payload = selection_payload(messages, catalog)
    assert set(payload) == {"task_input", "skill_catalog"}
    assert "PRIVATE_BODY_FIRST" not in str(payload)
    assert all(set(item) == {"skill_id", "name", "description", "headings"} for item in payload["skill_catalog"])
    review = SelectionReview(skill_ids=["second", "first"])
    resolved = resolve_selection(review, candidates=list(reversed(catalog)), catalog=catalog, call_id="c-sel")
    assert resolved.status == "selected"
    assert [(s.skill_id, s.version) for s in resolved.skills] == [("first", "v1"), ("second", "v2")]
    duplicate = SelectionReview(skill_ids=[" first", "first", "first "])
    assert duplicate.skill_ids == ["first"]
    assert resolve_selection(duplicate, candidates=catalog, catalog=catalog).skills == [catalog[0]]
    for bad in (["ghost"], ["Skill first"]):
        with pytest.raises(ValueError):
            validate_selection_review(SelectionReview(skill_ids=bad), catalog)
    with pytest.raises(ValueError, match="unknown skill ID"):
        resolve_selection(SelectionReview(skill_ids=["second"]), candidates=catalog[:1], catalog=catalog)
    with pytest.raises(ValueError, match="ambiguous skill ID"):
        validate_selection_review(SelectionReview(skill_ids=["first"]), [catalog[0], catalog[0]])
    assert resolve_selection(SelectionReview(skill_ids=[]), candidates=catalog, catalog=catalog).status == "no_applicable"


@pytest.mark.parametrize("scores,expected", [
    ((0, 1), True), ((None, 1), True), ((1, 0), False), ((1, None), None),
])
def test_grade_uses_only_preferences_and_preserves_unknown(scores, expected):
    question = ValidationTaskOutput.model_validate(task())
    shown = judge_payload(question, "Observed answer.")
    assert set(shown) == {"request", "task_checks", "preference_checks", "response"}
    data = grade()
    for result, score in zip(data["criterion_results"], scores, strict=True):
        result["score"] = score
    answer = JudgeOutput.model_validate(data)
    validate_judge_output(answer, question)
    assert preference_passed(answer) is expected
    for wrong in (answer.criterion_results[:1], answer.criterion_results[::-1], answer.criterion_results * 2):
        with pytest.raises(ValueError):
            validate_judge_output(JudgeOutput(criterion_results=wrong), question)


@pytest.mark.parametrize("score", [False, 0.0, "0", 2, -1])
def test_judge_accepts_only_integer_binary_scores_or_unknown(score):
    with pytest.raises(ValueError):
        CriterionResult(criterion_id="P1", score=score, reason="Unmet.")
