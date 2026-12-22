"""Shared deterministic fixture builders for viewer seam and regression tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from dreamskill import LearnRun, UseRun, read_run
from dreamskill.config import RoleConfig
from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.decision import MessageRef, Requirement
from dreamskill.contracts.library import (
    CurrentSnapshot,
    LibrarySnapshot,
    RankedSkill,
    RetrievalEvidence,
    SkillMetadata,
    SkillRef,
)
from dreamskill.contracts.runs import EffectiveRunConfig, LearnItem
from dreamskill.contracts.types import ArchivedDecisionRecord, SkillSelection
from dreamskill.storage.library import initialize_library


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def make_minimal_dataset(root: Path, *, level: int | None = None, multi_source_terminal: bool = True) -> Path:
    public_payload: dict[str, object] = {
        "user_id": "u_demo",
        "learning_sessions": [
            {"session_id": "u_L01", "phase": "learning", "initial_prompt": "Draft status note one."},
            {"session_id": "u_L02", "phase": "learning", "initial_prompt": "Draft status note two."},
        ],
        "terminal_sessions": [
            {"session_id": "u_T01", "phase": "terminal", "initial_prompt": "Draft quarterly update."},
        ],
    }
    cards_payload: dict[str, object] = {
        "user_id": "u_demo",
        "user_cards": [
            {
                "session_id": "u_L01",
                "task_goal": "Produce status note one.",
                "raw_user_utterances": ["Keep it brief."],
                "on_demand_facts": ["Quarter is Q4."],
                "withdrawn_facts": [{"fact": "Old title", "rule": "Do not use old title."}],
            },
            {
                "session_id": "u_L02",
                "task_goal": "Produce status note two.",
                "raw_user_utterances": ["Lead with blockers."],
                "on_demand_facts": [],
            },
            {
                "session_id": "u_T01",
                "task_goal": "Produce quarterly update.",
                "raw_user_utterances": ["Be crisp."],
                "on_demand_facts": ["Audience is engineering."],
            },
        ],
    }
    sources = ["u_L01", "u_L02"] if multi_source_terminal else ["u_L01"]
    rubrics_payload: dict[str, object] = {
        "user_id": "u_demo",
        "rubrics": [
            {
                "session_id": "u_L01",
                "session_kind": "teach_or_evolve",
                "active_facts": ["Works in platform engineering."],
                "rubric_items": [
                    {
                        "item_id": "task_1",
                        "category": "task",
                        "requirement": "Covers status note one.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "pref_1",
                        "category": "personalization",
                        "mode": "apply",
                        "requirement": "Opens with a one-line conclusion.",
                        "source_session_ids": ["u_L01"],
                        "applies_when": None,
                        "teaching_note": "Ask to move the summary to line one.",
                    },
                ],
            },
            {
                "session_id": "u_L02",
                "session_kind": "teach_or_evolve",
                "active_facts": ["Works in platform engineering."],
                "rubric_items": [
                    {
                        "item_id": "task_2",
                        "category": "task",
                        "requirement": "Covers status note two.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "pref_2",
                        "category": "personalization",
                        "mode": "apply",
                        "requirement": "Opens with a one-line conclusion.",
                        "source_session_ids": ["u_L02"],
                        "applies_when": None,
                    },
                ],
            },
            {
                "session_id": "u_T01",
                "session_kind": "reuse",
                "active_facts": ["Works in platform engineering."],
                "rubric_items": [
                    {
                        "item_id": "task_t1",
                        "category": "task",
                        "requirement": "Covers quarterly update.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "pref_t1",
                        "category": "personalization",
                        "mode": "apply",
                        "requirement": "Opens with a one-line conclusion.",
                        "source_session_ids": sources,
                        "applies_when": "When writing status updates",
                    },
                ],
            },
        ],
    }
    if level is not None:
        public_payload["level"] = level
        cards_payload["level"] = level
        rubrics_payload["level"] = level
    write_json(root / "public/u_demo.json", public_payload)
    write_json(root / "private/user_cards/u_demo.json", cards_payload)
    write_json(root / "private/rubrics/u_demo.json", rubrics_payload)
    return root


def make_v3_run(
    run_dir: Path,
    dataset_dir: Path,
    *,
    level: int = 1,
    system_name: str | None = "dreamskill",
    run_status: str = "partial",
    judge_config: dict[str, Any] | None = None,
    include_session: bool = True,
    include_incomplete: bool = False,
    assistant_metadata: dict[str, Any] | None = None,
    session_override: dict[str, Any] | None = None,
) -> Path:
    manifest: dict[str, Any] = {
        "format_version": "eval-run-v3",
        "level": level,
        "dataset_dir": str(dataset_dir.resolve()),
        "system_name": system_name,
        "max_turns": 3,
        "user_ids": ["u_demo"],
        "planned_learning_sessions": 2,
        "planned_terminal_sessions": 1,
        "completed_learning_sessions": 1 if include_session else 0,
        "completed_terminal_sessions": 0,
        "run_status": run_status,
        "simulator_config": {"model": "sim-model"},
        "judge_config": judge_config,
        "plan": {
            "u_demo": {
                "user_id": "u_demo",
                "learning_session_ids": ["u_L01", "u_L02"],
                "terminal_session_ids": ["u_T01"],
                "sessions": [
                    {"session_id": "u_L01", "phase": "learning", "session_kind": "teach_or_evolve"},
                    {"session_id": "u_L02", "phase": "learning", "session_kind": "teach_or_evolve"},
                    {"session_id": "u_T01", "phase": "terminal", "session_kind": "reuse"},
                ],
                "directory": "trajectories/u_demo",
                "completed_learning_sessions": 1 if include_session else 0,
                "completed_terminal_sessions": 0,
            }
        },
        "incomplete_sessions": (
            [
                {
                    "user_id": "u_demo",
                    "session_id": "u_L02",
                    "phase": "learning",
                    "session_kind": "teach_or_evolve",
                    "completed_turns": 1,
                    "status": "interrupted",
                    "reason": "operator cancelled",
                    "messages": [
                        {"message_id": "m0", "role": "user", "content": "Draft status note two."},
                        {"message_id": "m1", "role": "assistant", "content": "Partial draft."},
                    ],
                    "assistant_replies": [
                        {
                            "turn": 1,
                            "status": "completed",
                            "content": "Partial draft.",
                            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "calls": 1, "missing_usage_calls": 0},
                            "metadata": {},
                        }
                    ],
                    "simulator_turns": [],
                    "system_usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "calls": 1, "missing_usage_calls": 0},
                    "simulator_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "calls": 0, "missing_usage_calls": 0},
                }
            ]
            if include_incomplete
            else []
        ),
        "started_at": "2026-12-03T00:00:00Z",
        "closed_at": None if run_status == "running" else "2026-12-03T00:05:00Z",
        "error": None,
    }
    write_json(run_dir / "run.json", manifest)

    if include_session:
        write_json(
            run_dir / "trajectories/u_demo/user.json",
            {
                "user_id": "u_demo",
                "planned_learning_sessions": 2,
                "planned_terminal_sessions": 1,
                "completed_learning_sessions": 1,
                "completed_terminal_sessions": 0,
                "session_files": ["sessions/0000_u_L01.json"],
            },
        )
        session_doc: dict[str, Any] = {
            "user_id": "u_demo",
            "session_id": "u_L01",
            "phase": "learning",
            "session_kind": "teach_or_evolve",
            "max_turns": 3,
            "turns": 2,
            "stop_reason": "user_stopped",
            "messages": [
                {"message_id": "m0", "role": "user", "content": "Draft status note one."},
                {"message_id": "m1", "role": "assistant", "content": "FIRST_DRAFT_BODY"},
                {"message_id": "m2", "role": "user", "content": "Please open with a one-line summary."},
                {"message_id": "m3", "role": "assistant", "content": "SECOND_DRAFT_WITH_SUMMARY"},
                {"message_id": "m4", "role": "user", "content": "Looks great now."},
            ],
            "assistant_replies": [
                {
                    "turn": 1,
                    "status": "completed",
                    "content": "FIRST_DRAFT_BODY",
                    "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140, "calls": 1, "missing_usage_calls": 0},
                    "metadata": dict(assistant_metadata or {}),
                },
                {
                    "turn": 2,
                    "status": "completed",
                    "content": "SECOND_DRAFT_WITH_SUMMARY",
                    "usage": {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165, "calls": 1, "missing_usage_calls": 0},
                    "metadata": dict(assistant_metadata or {}),
                },
            ],
            "simulator_turns": [
                {
                    "turn": 1,
                    "status": "succeeded",
                    "rubric_check": {
                        "item_checks": [
                            {"item_id": "task_1", "reason": "Covered status note.", "status": "pass"},
                            {"item_id": "pref_1", "reason": "Missing opening summary.", "status": "fail"},
                        ],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": "pref_1",
                        "rubric_feedback": "Ask to move the summary to line one.",
                    },
                    "reply_generation": {"reply": "Please open with a one-line summary."},
                    "reply_skipped": False,
                    "usage": {"input_tokens": 80, "output_tokens": 30, "total_tokens": 110, "calls": 2, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                },
                {
                    "turn": 2,
                    "status": "succeeded",
                    "rubric_check": {
                        "item_checks": [
                            {"item_id": "task_1", "reason": "Covered status note.", "status": "pass"},
                            {"item_id": "pref_1", "reason": "Opens with summary.", "status": "pass"},
                        ],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    },
                    "reply_generation": {"reply": "Looks great now."},
                    "reply_skipped": False,
                    "usage": {"input_tokens": 90, "output_tokens": 20, "total_tokens": 110, "calls": 2, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                },
            ],
            "system_usage": {"input_tokens": 220, "output_tokens": 85, "total_tokens": 305, "calls": 2, "missing_usage_calls": 0},
            "simulator_usage": {"input_tokens": 170, "output_tokens": 50, "total_tokens": 220, "calls": 4, "missing_usage_calls": 0},
        }
        if session_override:
            session_doc.update(session_override)
        write_json(run_dir / "trajectories/u_demo/sessions/0000_u_L01.json", session_doc)
    return run_dir


def make_dreamskill_v3_run(
    tmp_path: Path,
    *,
    run_name: str = "dreamskill_run",
    with_score: bool = False,
) -> tuple[Path, Path, str, str]:
    ds_dir = make_minimal_dataset(tmp_path / f"ds_{run_name}", level=1)
    run_dir = tmp_path / run_name
    state_dir = run_dir / "method/users/u_demo/state"
    libraries_dir = state_dir / "libraries"

    seed_skill = tmp_path / f"seed_{run_name}.md"
    seed_skill.write_text(
        "---\nname: base-writing\ndescription: General writing guidance.\n---\nWrite clearly and concisely.\n",
        encoding="utf-8",
    )
    init_state = initialize_library(libraries_dir, "personal", skill_files={"base-writing": seed_skill})
    snap_before = init_state.snapshot.snapshot_id
    base_skill = init_state.skills[0]

    v2_raw = (
        b"---\nname: status-summary\ndescription: Lead status notes with conclusion.\n---\n"
        b"Always open status updates with a one-line conclusion.\n"
    )
    skill_v2_dir = libraries_dir / "personal/skills/status-summary/versions/v1"
    skill_v2_dir.mkdir(parents=True, exist_ok=True)
    (skill_v2_dir / "SKILL.md").write_bytes(v2_raw)
    meta = SkillMetadata(
        skill_id="status-summary",
        version="v1",
        parent_version=None,
        source_run_id="learn-001",
        skill_sha256=hashlib.sha256(v2_raw).hexdigest(),
    )
    (skill_v2_dir / "metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    snap_after = "snapshot-after0001"
    after_obj = LibrarySnapshot(
        library_id="personal",
        snapshot_id=snap_after,
        parent_snapshot_id=snap_before,
        source_run_id="learn-001",
        skills={"base-writing": "v1", "status-summary": "v1"},
    )
    (libraries_dir / f"personal/snapshots/{snap_after}.json").write_text(
        after_obj.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (libraries_dir / "personal/current.json").write_text(
        CurrentSnapshot(library_id="personal", snapshot_id=snap_after).model_dump_json(indent=2),
        encoding="utf-8",
    )

    use_dir = state_dir / "runs/use-001"
    use_run = UseRun(
        run_id="use-001",
        run_dir=use_dir,
        library_id="personal",
        snapshot_id=snap_before,
        status="completed",
        input_messages=[InputMessage(role="user", content="Draft status note one.")],
        selection=SkillSelection(
            status="selected",
            skills=[base_skill],
            reason="General status note drafting fits base-writing.",
            retrieval=RetrievalEvidence(
                protocol="catalog-v1",
                mode="full_catalog",
                limit=30,
                query="Draft status note one.",
                source=[SkillRef(skill_id="base-writing", version="v1")],
                candidates=[RankedSkill(skill_id="base-writing", version="v1", rank=1, score=0.92)],
            ),
        ),
        response="FIRST_DRAFT_BODY",
        effective_config=EffectiveRunConfig(
            roles={"responder": RoleConfig(role="responder", model="demo", base_url="http://localhost:8000/v1")}
        ),
    )
    write_json(use_dir / "run.json", use_run.model_dump(mode="json"))

    learn_dir = state_dir / "runs/learn-001"
    learn_run = LearnRun(
        run_id="learn-001",
        run_dir=learn_dir,
        library_id="personal",
        batch_id="u_L01",
        stage="publication",
        status="completed",
        initial_snapshot_id=snap_before,
        final_snapshot_id=snap_after,
        published=True,
        decisions=[
            ArchivedDecisionRecord(
                decision_id="dec-1",
                operation="create",
                target_skill_id=None,
                skill_topic="status-summary",
                requirements=[
                    Requirement(
                        text="Open status updates with a one-line conclusion.",
                        scope="When writing status updates",
                        kind="rule",
                        evidence_refs=[MessageRef(session_id="u_L01", message_id="m2")],
                    )
                ],
                context_refs=[MessageRef(session_id="u_L01", message_id="m2")],
                deferred_requirements=[],
                reason="User explicitly requested leading with a one-line summary.",
            )
        ],
        recognized_requirements=[],
        items=[
            LearnItem(
                decision_id="dec-1",
                operation="create",
                target_skill_id="status-summary",
                initial_version=None,
                final_version="v1",
                status="adopted",
                reason="Passed closed-book verification.",
            )
        ],
        effective_config=EffectiveRunConfig(
            roles={
                "learner": RoleConfig(
                    role="learner",
                    model="demo",
                    base_url="http://localhost:8000/v1",
                    output_mode="native",
                )
            }
        ),
    )
    write_json(learn_dir / "run.json", learn_run.model_dump(mode="json"))
    assert isinstance(read_run(use_dir), UseRun)
    assert isinstance(read_run(learn_dir), LearnRun)

    make_v3_run(
        run_dir,
        ds_dir,
        level=1,
        system_name="dreamskill",
        run_status="partial",
        assistant_metadata={
            "snapshot_version": snap_before,
            "snapshot_format": "dreamskill.library",
            "native_run_dir": str(use_dir),
        },
    )
    write_json(run_dir / "method/summary.json", {"system_name": "dreamskill", "level": 1, "method_status": "completed"})
    write_json(
        run_dir / "method/users/u_demo/trajectory.json",
        {
            "user_id": "u_demo",
            "state_dir": str(state_dir),
            "initial_snapshot_version": snap_before,
            "frozen_snapshot_version": snap_after,
            "frozen": False,
            "learning_sessions": [
                {
                    "session_id": "u_L01",
                    "snapshot_versions": [snap_before, snap_before],
                    "native_run_dirs": [str(use_dir), str(use_dir)],
                }
            ],
            "learning_records": [
                {
                    "session_id": "u_L01",
                    "status": "completed",
                    "published": True,
                    "usable": True,
                    "before_snapshot_version": snap_before,
                    "after_snapshot_version": snap_after,
                    "native_run_dir": str(learn_dir),
                }
            ],
        },
    )
    if with_score:
        write_json(
            run_dir / "report/scores/u_demo/u_L01.json",
            {
                "user_id": "u_demo",
                "session_id": "u_L01",
                "phase": "learning",
                "session_kind": "teach_or_evolve",
                "turns": 2,
                "max_turns": 3,
                "stop_reason": "user_stopped",
                "outcome": "passed",
                "turn1_score_status": "scored",
                "final_score_status": "scored",
                "turn1_passed_items": 1,
                "turn1_applicable_items": 2,
                "turn1_all_passed": False,
                "penalized_turns": 2,
                "rubric_items": [
                    {
                        "item_id": "task_1",
                        "category": "task",
                        "requirement": "Covers status note one.",
                        "source_session_ids": [],
                        "applies_when": None,
                    },
                    {
                        "item_id": "pref_1",
                        "category": "personalization",
                        "mode": "apply",
                        "requirement": "Opens with a one-line conclusion.",
                        "source_session_ids": ["u_L01"],
                        "applies_when": None,
                    },
                ],
                "turn1_grades": [
                    {"item_id": "task_1", "reason": "Covered status note.", "status": "pass"},
                    {"item_id": "pref_1", "reason": "Missing opening summary.", "status": "fail"},
                ],
                "grades": [
                    {"item_id": "task_1", "reason": "Covered status note.", "status": "pass"},
                    {"item_id": "pref_1", "reason": "Opens with summary.", "status": "pass"},
                ],
            },
        )
    return ds_dir, run_dir, snap_before, snap_after
