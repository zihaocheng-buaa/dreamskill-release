"""Generation boundaries, evidence isolation, edit validation and version persistence."""

import asyncio
import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from dreamskill import (
    AppConfig,
    Candidate,
    CandidateDraft,
    DataError,
    DecisionRecord,
    LibraryState,
    RoleDefaults,
    SkillHistoryEntry,
    SkillVersion,
    build_learning_batch,
    init,
    read_library,
)
from dreamskill.drafting import (
    DraftInput,
    assign_target_skill_ids,
    build_draft_payload,
    derive_new_skill_id,
    draft,
    validate_candidate_draft,
)
from dreamskill.runtime import ModelRuntime
from dreamskill.storage.library import learning_writer
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.fixture
def edit_args():
    prior = SkillVersion(
        skill_id="reports", version="v1", name="Weekly Reports",
        description="Draft weekly status reports.", content="## Summary\n- Lead with a takeaway.",
    )
    decision = DecisionRecord(
        decision_id="d0", operation="edit", name=prior.name,
        target_skill_id=prior.skill_id, target_skill_version=prior.version,
        requirements=["Keep the opening short.", "Use bullet points."],
        reason="The user asked for a shorter opening and bullets.", evidence_refs=["u1", "fb"],
    )
    batch = build_learning_batch([
        {
            "messages": [
                {"message_id": "u0", "role": "user", "content": "Draft a report."},
                {"message_id": "a0", "role": "assistant", "content": "An extended introduction."},
                {"message_id": "u1", "role": "user", "content": "Shorter opening, please."},
            ],
            "feedback": [{"feedback_id": "fb", "content": "Use bullets."}],
            "task_results": [{"content": "Report saved."}],
        },
        {"messages": [{"message_id": "other", "role": "user", "content": "Unrelated request."}]},
        {
            "messages": [{"message_id": "empty", "role": "user", "content": "Keep reports concise."}],
            "feedback": [], "task_results": [],
        },
    ])
    history = [
        SkillHistoryEntry(run_id="run-a", reason="Start with a summary.", evidence_refs=["u0"]),
        SkillHistoryEntry(run_id="run-b", reason="Lead with the takeaway.", evidence_refs=["u1"]),
    ]
    return dict(
        decision=decision, training_batch=batch, target_skill_id=prior.skill_id, prior_skill=prior, history=history,
    )


def test_draft_evidence_preserves_target_history_and_filters_unrelated_sessions(edit_args):
    original = DraftInput(**edit_args)
    payload = build_draft_payload(original)
    assert set(payload) == {"decision", "sessions", "feedback", "task_results", "prior_skill", "history"}
    assert set(payload["decision"]) == {"operation", "name", "requirements", "reason", "evidence_refs"}
    assert payload["decision"]["requirements"] == original.decision.requirements
    assert payload["decision"]["evidence_refs"] == ["u1", "fb"]
    assert payload["history"] == [
        {"reason": "Start with a summary.", "evidence_refs": ["u0"]},
        {"reason": "Lead with the takeaway.", "evidence_refs": ["u1"]},
    ]
    assert set(payload["prior_skill"]) == {"name", "description", "content"}
    session, = payload["sessions"]
    assert [message["message_id"] for message in session["messages"]] == ["u0", "a0", "u1"]
    assert payload["feedback"][0]["feedback_id"] == "fb"
    assert payload["task_results"][0]["content"] == "Report saved."
    assert "Unrelated request" not in json.dumps(payload)

    for ref, present in (("other", False), ("empty", True)):
        decision = original.decision.model_copy(update={"evidence_refs": [ref]})
        scoped = build_draft_payload(original.model_copy(update={"decision": decision}))
        for key in ("feedback", "task_results"):
            assert (key in scoped) is present
            if present:
                assert scoped[key] == []

    bad = original.decision.model_copy(update={"evidence_refs": ["a0"]})
    with pytest.raises(DataError, match="user message"):
        build_draft_payload(original.model_copy(update={"decision": bad}))


def test_revision_reuses_evidence_and_only_adds_the_attempt_and_feedback(edit_args):
    original = DraftInput(**edit_args)
    previous = Candidate(
        decision_id="d0", round_number=1, parent_version="v1", change_summary="DIFF_PRIVATE_TO_REVIEW",
        skill=original.prior_skill.model_copy(update={"version": "v2", "content": "## Summary\n- Start briefly."}),
    )
    feedback = "Keep the earlier requirement to state the takeaway."
    revision = DraftInput(
        **edit_args, round_number=2, previous_draft=previous, diagnostic_feedback=feedback,
    )
    evidence = build_draft_payload(original)
    assert build_draft_payload(revision, include_revision=False) == evidence
    assert build_draft_payload(revision) == {
        **evidence,
        "previous_draft": {"description": previous.skill.description, "content": previous.skill.content},
        "diagnostic_feedback": feedback,
    }
    unchanged = CandidateDraft(description=previous.skill.description, content=previous.skill.content + "\n")
    with pytest.raises(DataError, match="previous_draft"):
        validate_candidate_draft(unchanged, revision)

    for mismatch in (
        {"parent_version": "wrong-parent"},
        {"decision_id": "wrong-decision"},
        {"round_number": 2},
        {"skill": previous.skill.model_copy(update={"name": "Another name"})},
    ):
        with pytest.raises(ValidationError, match="previous_draft"):
            DraftInput(
                **edit_args, round_number=2, previous_draft=previous.model_copy(update=mismatch),
                diagnostic_feedback=feedback,
            )


def test_skip_mismatched_targets_and_unapproved_inputs_are_rejected(edit_args):
    decision = edit_args["decision"]
    for fields in (
        {"decision": decision.model_copy(update={"operation": "skip", "requirements": []})},
        {"decision": decision.model_copy(update={"operation": "create"})},
        {"prior_skill": None},
        {"target_skill_id": "other"},
        {"prior_skill": edit_args["prior_skill"].model_copy(update={"name": "Other Name"})},
        {"prior_skill": edit_args["prior_skill"].model_copy(update={"version": "v0"})},
        {"diagnostic_feedback": "Feedback before a draft."},
        {"round_number": 2},
        {"tasks": ["Trial material"]},
    ):
        with pytest.raises(ValidationError):
            DraftInput.model_validate(edit_args | fields)


@pytest.mark.parametrize("content", [
    "---\nname: Replacement\n---\n## Summary\n- Use bullets.",
    "## Summary\nWrite an opening.",
    "## Summary\n## Length\n- Keep it short.",
    "## Summary\n- Be brief.\n\n## Additional guidance",
])
def test_candidate_needs_a_markdown_body_with_guidance_in_each_section(edit_args, content):
    proposal = CandidateDraft(description="Use for reports.", content=content)
    with pytest.raises(DataError):
        validate_candidate_draft(proposal, DraftInput(**edit_args))


def test_description_only_edit_and_exact_model_contract(edit_args):
    prior = edit_args["prior_skill"]
    proposal = CandidateDraft(description="Use for weekly reports to managers.", content=prior.content)
    validate_candidate_draft(proposal, DraftInput(**edit_args))
    for extra in ("name", "change_summary", "target_skill_id", "parent_version"):
        with pytest.raises(ValidationError):
            CandidateDraft.model_validate(proposal.model_dump() | {extra: "unexpected"})


def test_assign_distinct_storage_ids_when_names_share_one_slug(tmp_path):
    initial = init(AppConfig(workspace=tmp_path))
    records = [
        DecisionRecord(
            decision_id=f"d{i}", operation="create", name=name, requirements=["Use bullets."],
            reason="The user prefers bullets.", evidence_refs=["m0"],
        )
        for i, name in enumerate(["Weekly Reports", "weekly-reports", "周报"])
    ]
    assert assign_target_skill_ids(records, initial) == {
        "d0": "weekly-reports", "d1": "weekly-reports-2", "d2": "skill-d2",
    }
    assert derive_new_skill_id("Weekly Reports", {"weekly-reports"}, "d0") == "weekly-reports-2"


def test_three_consecutive_batches_publish_unique_default_candidate_versions(tmp_path: Path, monkeypatch):
    """A batch-local decision ID can recur while historical versions remain immutable."""
    monkeypatch.setenv("TEST_DRAFT_KEY", "sk-test-three-batches")
    seed_file = tmp_path / "seed_reports.md"
    seed_file.write_text(
        "---\nname: Weekly Reports\ndescription: Draft concise weekly reports.\n---\n## Summary\n- Be brief.\n",
        encoding="utf-8",
    )

    def handler(req):
        payload = model_input(req.body)
        user_text = payload["sessions"][0]["messages"][0]["content"]
        output = {
            "description": payload["prior_skill"]["description"],
            "content": f"## Summary\n- {user_text}",
        }
        return JsonResponse(chat_completion(
            None, model=req.body["model"], finish_reason="tool_calls", tool_calls=[{
                "id": "call-candidate", "type": "function",
                "function": {"name": "CandidateDraft", "arguments": json.dumps(output)},
            }],
        ))

    with local_openai_server(handler) as (url, requests):
        config = AppConfig(
            workspace=tmp_path / "workspace",
            defaults=RoleDefaults(
                base_url=url, api_key_env="TEST_DRAFT_KEY", model="learner-model",
                stream=False, output_mode="tool", timeout_seconds=10, max_retries=0, max_repair_attempts=0,
            ),
        )
        snapshots = [init(config, library_id="work", skill_files={"reports": seed_file})]

        async def run_three_batches():
            async with ModelRuntime(config) as runtime:
                for idx in range(1, 4):
                    requirement = f"Honor revision {idx}."
                    batch = build_learning_batch({"messages": [{"role": "user", "content": requirement}]})
                    with learning_writer(config.libraries_dir, "work") as writer:
                        prior = writer.initial.skills[0]
                        decision = DecisionRecord(
                            decision_id="d0", operation="edit", name=prior.name,
                            target_skill_id=prior.skill_id, target_skill_version=prior.version,
                            requirements=[requirement], reason=f"Batch {idx} update.", evidence_refs=["m0"],
                        )
                        candidate = await draft(
                            DraftInput(
                                decision=decision, training_batch=batch, target_skill_id="reports", prior_skill=prior,
                            ),
                            runtime,
                        )
                        assert candidate.parent_version == prior.version
                        working = LibraryState(
                            snapshot=writer.initial.snapshot.model_copy(update={"skills": {"reports": candidate.skill.version}}),
                            skills=[candidate.skill],
                        )
                        published = await writer.publish(working, run_id=f"run-batch-{idx}")
                        assert published.skills == [candidate.skill]
                        snapshots.append(published)

        asyncio.run(run_three_batches())

    assert len(requests) == 3
    tool, = requests[0].body["tools"]
    assert tool["function"]["name"] == "CandidateDraft"
    assert set(tool["function"]["parameters"]["properties"]) == {"description", "content"}
    versions = [snapshot.skills[0].version for snapshot in snapshots]
    assert len(versions) == 4 and len(set(versions)) == 4
    assert all(version.startswith("cand-d0-r1-") for version in versions[1:])
    for expected in snapshots:
        assert read_library(config, library_id="work", snapshot_id=expected.snapshot.snapshot_id) == expected
