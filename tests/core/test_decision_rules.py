"""Decision inputs, topic aggregation, user evidence and exact library targets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError
import pytest

from dreamskill import (
    AppConfig,
    DataError,
    DecisionOutput,
    FeedbackRef,
    InputMessage,
    LibrarySnapshot,
    LibraryState,
    MessageRef,
    RoleDefaults,
    SkillHistoryEntry,
    SkillVersion,
    build_learning_batch,
)
from dreamskill.contracts.decision import validate_decisions
from dreamskill.decision import (
    build_decision_payload,
    decide,
    decision_set,
    decision_user_query,
    select_skills_for_review,
    session_payload,
)
from dreamskill.retrieval import recall
from dreamskill.runtime import ModelCallError, ModelRuntime
from tests.runtime.local_openai import (
    JsonResponse,
    RecordedHTTPRequest,
    chat_completion,
    local_openai_server,
)
from tests.runtime.material import model_input


def _skill(skill_id: str, *, version: str = "v1", name: str, description: str, content: str) -> SkillVersion:
    return SkillVersion(
        skill_id=skill_id,
        version=version,
        name=name,
        description=description,
        content=content,
    )


def _library(
    skills: list[SkillVersion], *, history: dict[str, list[SkillHistoryEntry]] | None = None,
) -> LibraryState:
    return LibraryState(
        snapshot=LibrarySnapshot(
            library_id="work",
            snapshot_id="snap-1",
            parent_snapshot_id=None,
            source_run_id=None,
            skills={s.skill_id: s.version for s in skills},
            history=history or {},
        ),
        skills=skills,
    )


def _config(url: str, *, max_repairs: int = 1) -> AppConfig:
    return AppConfig(
        workspace=Path("ws"),
        defaults=RoleDefaults(
            base_url=url,
            api_key_env="TEST_LEARNER_KEY",
            model="learner-model",
            stream=False,
            output_mode="native",
            timeout_seconds=10,
            max_retries=0,
            max_repair_attempts=max_repairs,
        ),
    )


def test_build_learning_batch_copies_validates_and_preserves_attribution():
    raw = [
        {
            "conversation_id": "conv-a",
            "messages": [
                {"role": "user", "content": "  Keep leading/trailing space.\n"},
                {"message_id": "a_custom", "role": "assistant", "content": "Ack."},
            ],
            "feedback": [{"feedback_id": "fb-1", "content": "Prefer tables."}],
            "task_results": [{"content": "saved output.txt"}],
        },
        {
            "messages": [{"role": "user", "content": "Second conversation without explicit id."}],
            "feedback": [],
            "task_results": [],
        },
    ]
    batch = build_learning_batch(raw, batch_id="batch-1")
    raw[0]["messages"][0]["content"] = "MUTATED"
    raw[0]["feedback"][0]["content"] = "MUTATED"
    raw[0]["task_results"][0]["content"] = "MUTATED"

    assert batch.batch_id == "batch-1"
    assert batch.sessions[0].source.source_name == "personal-text"
    assert batch.sessions[0].source.source_version == "1"
    assert batch.sessions[0].source.record_id == "conv-a"
    assert batch.sessions[1].source.record_id == "batch-1:1"
    assert [m.message_id for m in batch.sessions[0].messages] == ["m0", "a_custom"]
    assert batch.sessions[0].messages[0].content == "  Keep leading/trailing space.\n"
    assert batch.feedback is not None and len(batch.feedback) == 1
    assert batch.feedback[0].content == "Prefer tables."
    assert batch.task_results is not None and batch.task_results[0].content == "saved output.txt"

    invalid_inputs: list[Any] = [
        [],
        {"messages": []},
        {"messages": [{"role": "user", "content": "hi"}], "extra_key": True},
        {"messages": [{"role": "user", "content": "hi", "selected_skills": []}]},
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"message_id": "m1", "role": "assistant", "content": "b"},
                {"message_id": "m1", "role": "user", "content": "c"},
            ]
        },
        {
            "messages": [
                {"message_id": "m1", "role": "user", "content": "a"},
                {"role": "assistant", "content": "collides with generated m1"},
            ]
        },
        {
            "messages": [{"role": "user", "content": "a"}],
            "feedback": [{"feedback_id": "f1", "content": "x"}, {"feedback_id": "f1", "content": "y"}],
        },
        [
            {"conversation_id": "same-id", "messages": [{"role": "user", "content": "a"}]},
            {"conversation_id": "same-id", "messages": [{"role": "user", "content": "b"}]},
        ],
    ]
    for bad in invalid_inputs:
        with pytest.raises(DataError):
            build_learning_batch(bad)


def test_decision_20_vs_21_through_31_bm25_top10_with_scores_and_zero_ties():
    batch = build_learning_batch(
        {
            "conversation_id": "c-recall",
            "messages": [
                {"message_id": "u0", "role": "user", "content": "请帮我准备春季周报，保留关键指标和无线电术语清理。"},
                {"message_id": "a0", "role": "assistant", "content": "好的。"},
            ],
        },
        batch_id="b-recall",
    )

    skills_20 = [
        _skill(f"s{i:02d}", name=f"Skill {i:02d}", description=f"Desc {i:02d}", content=f"Body {i:02d}")
        for i in range(20)
    ]
    payload_20, mode_20, inspected_20, retrieved_20 = build_decision_payload(batch, _library(skills_20))
    assert mode_20 == "full_library"
    assert "skill_catalog" not in payload_20
    assert len(payload_20["skills"]) == 20
    assert inspected_20 == [s.skill_id for s in skills_20]
    assert retrieved_20 == []

    query = [InputMessage(role="user", content=decision_user_query(batch))]
    for total in range(21, 32):
        skills = [
            _skill(f"s{i:02d}", name=f"Generic {i:02d}", description=f"Routine {i:02d}", content=f"Plain {i:02d}")
            for i in range(total - 2)
        ]
        skills.append(
            _skill("body-match", name="Notes", description="General notes", content="无线电 术语 清理 周报 指标")
        )
        skills.append(
            _skill("title-match", name="春季周报", description="保留关键指标", content="普通说明")
        )
        payload, mode, inspected, retrieved = build_decision_payload(batch, _library(skills))
        assert mode == "catalog_plus_bm25_top10"
        assert len(payload["skill_catalog"]) == total
        assert payload["skill_catalog"] == [{"name": s.name, "description": s.description} for s in skills]
        assert len(payload["skills"]) == 10
        ids = {s.name: s.skill_id for s in skills}
        assert inspected == [ids[item["name"]] for item in payload["skills"]]
        assert [r.skill_id for r in retrieved] == inspected
        assert [r.rank for r in retrieved] == list(range(1, 11))
        assert "body-match" in inspected[:2] and "title-match" in inspected[:2]
        assert retrieved[0].score >= retrieved[1].score > 0.0
        assert inspected[2:] == [f"s{i:02d}" for i in range(8)]
        assert all(r.score == 0.0 for r in retrieved[2:])
        catalog_scores = {r.skill_id: r.score for r in recall(query, skills).candidates}
        assert [r.score for r in retrieved] == [catalog_scores[r.skill_id] for r in retrieved]

    mode_zero, top_zero, ranked_zero = select_skills_for_review(
        "zzzz_unmatched_token",
        skills_20 + [_skill("s20", name="X", description="Y", content="Z")],
    )
    assert mode_zero == "catalog_plus_bm25_top10"
    assert [s.skill_id for s in top_zero] == [f"s{i:02d}" for i in range(10)]
    assert [r.score for r in ranked_zero] == [0.0] * 10


def test_decision_inspects_selected_skills_beyond_bm25_and_keeps_internal_metadata_private():
    skills = [
        _skill(f"s{i}", name=f"Topic {i}", description="A task", content="Budget" if i == 19 else "Details")
        for i in range(21)
    ]
    selected = [skills[i].model_dump(include={"name", "skill_id", "version"}) for i in (19, 20)]
    batch = build_learning_batch({
        "messages": [
            {"role": "user", "content": "Review this."},
            {"role": "assistant", "content": "First."},
            {"role": "assistant", "content": "Second.", "selected_skills": []},
            {"role": "assistant", "content": "Third.", "selected_skills": selected},
        ],
        "feedback": [{"feedback_id": "f1", "content": "Budget"}],
    })
    history = [
        SkillHistoryEntry(run_id="run-1", reason="User requested totals.", evidence_refs=["m4"]),
        SkillHistoryEntry(run_id="run-2", reason="User specified currency.", evidence_refs=["m1"]),
    ]
    initial = _library(skills, history={"s20": history})
    payload, mode, inspected, ranked = build_decision_payload(batch, initial)
    assert payload["user_evidence"] == {"m0": "Review this.", "f1": "Budget"}
    assert mode == "catalog_plus_bm25_top10"
    assert ranked[0].skill_id == "s19" and len(ranked) == 10
    assert inspected == [r.skill_id for r in ranked] + ["s20"]
    messages = payload["sessions"][0]["messages"]
    assert "selected_skills" not in messages[0]
    assert [m["selected_skills"] for m in messages[1:]] == [None, [], ["Topic 19", "Topic 20"]]
    assert payload["skills"][0]["history"] == []
    assert payload["skills"][-1] == {
        "name": "Topic 20", "description": "A task", "content": "Details",
        "history": [{"reason": entry.reason, "evidence_refs": entry.evidence_refs} for entry in history],
    }
    assert all(key not in json.dumps(payload) for key in ('"skill_id"', '"version"', '"run_id"', '"raw_record"'))


EDIT = {
    "operation": "edit", "name": "Reports",
    "requirements": ["Put numbers first.", "Keep the summary short."],
    "reason": "The user wants compact reports with numbers first.", "evidence_refs": ["u0"],
}
HISTORY = {
    "operation": "skip", "name": "Memos", "requirements": [],
    "reason": "The user explained they read memos on a phone.", "evidence_refs": ["fb-1"],
}
NOTHING = {"operation": "skip", "name": None, "requirements": [], "reason": None, "evidence_refs": []}


def test_decision_and_filtered_sessions_share_unambiguous_message_and_feedback_ids():
    batch = build_learning_batch([
        {
            "messages": [
                {"role": "user", "content": "  First\n"},
                {"role": "assistant", "message_id": "a0", "content": "Reply"},
                {"role": "user", "message_id": "s1:user:m0", "content": "Follow-up"},
            ],
            "feedback": [{"feedback_id": "m0", "content": "  First feedback\n"}],
            "task_results": [{"content": "First result"}],
        },
        {
            "messages": [{"role": "user", "content": "Second"}],
            "feedback": [{"feedback_id": "m0", "content": "Second feedback"}],
            "task_results": [{"content": "Second result"}],
        },
    ])
    library = _library([_skill("r", name="Reports", description="Reports", content="Start with a summary.")])
    payload, *_ = build_decision_payload(batch, library)
    first, second = payload["sessions"]
    first_user, assistant, follow_up = [item["message_id"] for item in first["messages"]]
    second_user = second["messages"][0]["message_id"]
    first_feedback, second_feedback = [item["feedback_id"] for item in payload["feedback"]]
    refs = {first_user, assistant, follow_up, second_user, first_feedback, second_feedback}
    assert len(refs) == 6 and "m0" not in refs
    assert (assistant, follow_up) == ("a0", "s1:user:m0")
    assert payload["user_evidence"] == {
        first_user: "  First\n", follow_up: "Follow-up", second_user: "Second",
        first_feedback: "  First feedback\n", second_feedback: "Second feedback",
    }
    assert [item["session_id"] for item in payload["feedback"]] == [first["session_id"], second["session_id"]]
    assert session_payload(batch) == {key: payload[key] for key in ("sessions", "feedback", "task_results")}
    output = DecisionOutput(decisions=[dict(EDIT, evidence_refs=[first_user, second_feedback])])
    validate_decisions(output, batch, library)
    result = decision_set(output, library, "call-1", "full_library", ["r"], [], batch)
    assert [r.text for r in result.recognized_requirements] == EDIT["requirements"]
    for requirement in result.recognized_requirements:
        assert requirement.scope == "Reports"
        assert requirement.evidence_refs == [
            MessageRef(session_id=first["session_id"], message_id="m0"),
            FeedbackRef(session_id=second["session_id"], feedback_id="m0"),
        ]
    assert session_payload(batch, evidence_refs=[second_feedback]) == {
        "sessions": [second], "feedback": payload["feedback"][1:], "task_results": payload["task_results"][1:],
    }
    for invalid in ("m0", assistant, "First result", "unknown"):
        with pytest.raises(DataError, match="user message or feedback"):
            validate_decisions(DecisionOutput(decisions=[dict(EDIT, evidence_refs=[invalid])]), batch, library)


def test_decision_requires_a_complete_record_for_each_topic_or_a_single_empty_skip():
    assert DecisionOutput(decisions=[NOTHING]).model_dump() == {"decisions": [NOTHING]}
    duplicated = DecisionOutput(decisions=[dict(EDIT, evidence_refs=["u0", "u0", "u1"])])
    assert duplicated.decisions[0].evidence_refs == ["u0", "u1"]
    invalid = [
        [], [EDIT, NOTHING], [EDIT, EDIT], [EDIT, dict(HISTORY, name="Reports")],
        [dict(EDIT, operation="create", name=None)], [dict(EDIT, operation="refine")],
        [dict(EDIT, requirements=[])], [dict(EDIT, requirements=["  "])], [dict(EDIT, reason=None)],
        [dict(EDIT, evidence_refs=["u0", None])], [dict(EDIT, target_skill_id="r")],
        [dict(HISTORY, requirements=["Draft it."])], [dict(HISTORY, evidence_refs=[])],
        [dict(HISTORY, reason=None)], [dict(NOTHING, reason="Something")], [dict(NOTHING, evidence_refs=["u0"])],
    ]
    for items in invalid:
        with pytest.raises(ValidationError):
            DecisionOutput(decisions=items)
    with pytest.raises(ValidationError):
        DecisionOutput.model_validate({"decisions": [NOTHING], "recognized_requirements": []})


def test_new_topic_trims_outer_whitespace_before_duplicate_checks_and_keeps_legacy_names():
    batch = build_learning_batch({"messages": [{"role": "user", "message_id": "u0", "content": "Brief reports."}]})
    create = dict(EDIT, operation="create", name=" \tWeekly  Reports \n", evidence_refs=["u0"])
    output = DecisionOutput(decisions=[create])
    assert output.decisions[0].name == "Weekly  Reports"
    with pytest.raises(ValidationError, match="combine all changes"):
        DecisionOutput(decisions=[create, dict(create, name="Weekly  Reports")])
    legacy = _skill("r", name=" Weekly  Reports", description="Weekly reports", content="Draft reports.")
    with pytest.raises(DataError, match="already present"):
        validate_decisions(output, batch, _library([legacy]))
    edit = DecisionOutput(decisions=[dict(EDIT, name=legacy.name, evidence_refs=["u0"])])
    validate_decisions(edit, batch, _library([legacy]))
    assert edit.decisions[0].name == legacy.name


def test_decision_requires_exact_unambiguous_names():
    batch = build_learning_batch({"messages": [{"role": "user", "message_id": "u0", "content": "Brief reports."}]})
    skill = _skill("r", name="Reports", description="Weekly reports", content="Draft reports.")
    library = _library([skill])
    for invalid in (dict(EDIT, name="reports"), dict(HISTORY, name="Reports ", evidence_refs=["u0"])):
        with pytest.raises(DataError, match="existing skill name"):
            validate_decisions(DecisionOutput(decisions=[invalid]), batch, library)
    duplicate = skill.model_copy(update={"skill_id": "other"})
    with pytest.raises(DataError, match="ambiguous skill name"):
        build_decision_payload(batch, _library([skill, duplicate]))


def test_decision_repairs_assistant_evidence_and_resolves_edit_and_history_targets(monkeypatch):
    monkeypatch.setenv("TEST_LEARNER_KEY", "sk-test-decision-key")
    batch = build_learning_batch({
        "messages": [
            {"message_id": "u0", "role": "user", "content": "Short reports, numbers first. Use charts for forecasts."},
            {"message_id": "a0", "role": "assistant", "content": "I can also add emojis."},
        ],
        "feedback": [{"feedback_id": "fb-1", "content": "Brief memos work because I read them on my phone."}],
        "task_results": [],
    })
    initial = _library([
        _skill("memo-old", version="v3", name="Memos", description="Memos", content="Keep it brief."),
        _skill("reports", version="v2", name="Reports", description="Weekly reports", content="Draft reports."),
    ])
    create = dict(EDIT, operation="create", name="Forecasts", requirements=["Chart forecasts."],
                  reason="User requested forecast charts.")
    turns = iter([
        {"decisions": [dict(EDIT, evidence_refs=["a0"])]},
        {"decisions": [EDIT, create, HISTORY]},
    ])

    def handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(next(turns), model=req.body["model"]))

    with local_openai_server(handler) as (url, requests):
        async def run():
            async with ModelRuntime(_config(url)) as runtime:
                return await decide(batch, initial, runtime, call_id="call-decide-seam")

        result = asyncio.run(run())

    assert len(requests) == 2
    schema = requests[0].body["response_format"]["json_schema"]["schema"]
    assert list(schema["$defs"]["Decision"]["properties"]) == [
        "operation", "name", "requirements", "reason", "evidence_refs",
    ]
    sent = model_input(requests[0].body)
    assert next(reversed(sent)) == "user_evidence"
    assert sent["user_evidence"] == {
        "u0": "Short reports, numbers first. Use charts for forecasts.",
        "fb-1": "Brief memos work because I read them on my phone.",
    }
    assert sent["task_results"] == []
    assert sent["feedback"][0]["feedback_id"] == "fb-1"
    assert any("user message" in str(m.get("content")) for m in requests[1].body["messages"])
    assert result.call_id == "call-decide-seam"
    assert result.inspected_skill_ids == ["memo-old", "reports"]
    assert [(d.decision_id, d.target_skill_id, d.target_skill_version) for d in result.decisions] == [
        ("d0", "reports", "v2"), ("d1", None, None), ("d2", "memo-old", "v3"),
    ]
    assert [d.model_dump(include=set(EDIT)) for d in result.decisions] == [EDIT, create, HISTORY]
    assert [r.scope for r in result.recognized_requirements] == ["Reports", "Reports", "Forecasts"]

    duplicate = {"decisions": [dict(EDIT, operation="create")]}
    with local_openai_server(lambda req: JsonResponse(body=chat_completion(duplicate))) as (url, _):
        async def run_bad():
            async with ModelRuntime(_config(url, max_repairs=0)) as runtime:
                await decide(batch, initial, runtime)

        with pytest.raises(ModelCallError) as exc_info:
            asyncio.run(run_bad())
        assert "already present" in exc_info.value.failure.message
