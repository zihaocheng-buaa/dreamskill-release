"""Decision and Generation share evidence and stable skill names over streaming HTTP."""

import asyncio
import json
from pathlib import Path

import yaml

from dreamskill import build_learning_batch, load_config, parse_skill, read_library
from dreamskill.decision import decide
from dreamskill.drafting import DraftInput, assign_target_skill_ids, draft
from dreamskill.prompts.decision import DECISION_PROMPT
from dreamskill.prompts.drafting import DRAFTING_PROMPT
from dreamskill.runtime import ModelRuntime
from dreamskill.storage.runs import RunArchive, read_call
from tests.integration.learning_cases import decisions, skip, sse_json
from tests.integration.verification_cases import seed_library
from tests.runtime.local_openai import local_openai_server
from tests.runtime.material import model_input


def test_batch_to_blind_drafts(tmp_path: Path, monkeypatch):
    secret = "sk-local-decision-draft-secret"
    monkeypatch.setenv("TEST_DRAFT_KEY", secret)
    conversations = [
        {
            "conversation_id": "commute",
            "messages": [
                {"message_id": "u0", "role": "user", "content": "  I prefer the subway on weekdays.\n"},
                {"message_id": "a0", "role": "assistant", "content": "I'll keep that in mind."},
            ],
            "task_results": [{"content": "Transit route found."}],
        },
        {
            "conversation_id": "reports",
            "messages": [
                {"message_id": "u0", "role": "user", "content": "Draft my weekly report."},
                {
                    "message_id": "a0", "role": "assistant", "content": "The numbers are at the end.",
                    "selected_skills": [{"name": "Weekly Reports", "skill_id": "reports", "version": "v1"}],
                },
                {"message_id": "u1", "role": "user", "content": "Put the numbers up front."},
                {"message_id": "u2", "role": "user", "content": "The owner in meeting notes is for follow-up."},
            ],
            "feedback": [{"feedback_id": "fb-rep", "content": "Keep weekly reports under 150 words."}],
        },
    ]
    batch = build_learning_batch(conversations, batch_id="batch-reports")
    conversations[0]["messages"][0]["content"] = "MUTATED_AFTER_PREP"
    commute = {
        "description": "Use for commute planning.",
        "content": "## Travel\n- Prefer the subway on weekdays.",
    }
    reports = {
        "description": "Use for weekly updates with metrics.",
        "content": "## Summary\n- Start with a takeaway and key numbers.\n- Stay under 150 words.",
    }
    revised_reports = {**reports, "description": "Use for weekly reports and supervisor status updates."}
    feedback = "Weekly reports should be recognized even when the user doesn't mention metrics."

    def handler(request):
        schema = request.body["response_format"]["json_schema"]["name"]
        payload = model_input(request.body)
        if schema == "DecisionOutput":
            commute_ref = payload["sessions"][0]["messages"][0]["message_id"]
            output = decisions(
                {
                    "operation": "create", "name": "Commute Planning",
                    "requirements": ["Prefer the subway on weekdays."],
                    "reason": "The user prefers the subway on weekdays.", "evidence_refs": [commute_ref],
                },
                {
                    "operation": "edit", "name": "Weekly Reports",
                    "requirements": ["Lead with numbers.", "Keep reports under 150 words."],
                    "reason": "The user moved numbers to the top and set a word limit.",
                    "evidence_refs": ["u1", "fb-rep"],
                },
                skip("Meeting Notes", "u2") | {"reason": "The owner is listed for follow-up."},
            )
        elif payload["decision"]["operation"] == "create":
            output = commute
        else:
            output = revised_reports if "previous_draft" in payload else reports
        return sse_json(output, model=request.body["model"], completion_id=f"cmpl-{schema}")

    with local_openai_server(handler) as (url, requests):
        cfg_path = tmp_path / "dreamskill.yaml"
        cfg_path.write_text(yaml.safe_dump({
            "workspace": "workspace",
            "defaults": {
                "base_url": url, "api_key_env": "TEST_DRAFT_KEY", "model": "learner-test",
                "stream": True, "output_mode": "native", "timeout_seconds": 15,
                "max_retries": 0, "max_repair_attempts": 0,
            },
        }), encoding="utf-8")
        config = load_config(cfg_path)
        initial = seed_library(tmp_path, config, reports_body="## Summary\n- Start with a takeaway.")
        archive = RunArchive.create(config.runs_dir, run_id="run-drafts")

        async def execute():
            async with ModelRuntime(config, archive=archive) as runtime:
                result = await decide(batch, initial, runtime, call_id="call-decide")
                targets = assign_target_skill_ids(result.decisions, initial)
                assert targets == {"d0": "commute-planning", "d1": "reports", "d2": "notes"}
                new, edit, _ = result.decisions
                created = await draft(
                    DraftInput(decision=new, training_batch=batch, target_skill_id=targets["d0"]),
                    runtime, call_id="call-create",
                )
                edit_args = dict(
                    decision=edit, training_batch=batch, target_skill_id=targets["d1"], prior_skill=initial.skills[0],
                )
                first = await draft(DraftInput(**edit_args), runtime, call_id="call-edit")
                second = await draft(
                    DraftInput(**edit_args, round_number=2, previous_draft=first, diagnostic_feedback=feedback),
                    runtime, call_id="call-revise",
                )
                return created, first, second, runtime.usage

        created, first, second, usage = asyncio.run(execute())

    assert [req.body["response_format"]["json_schema"]["name"] for req in requests] == [
        "DecisionOutput", "CandidateDraft", "CandidateDraft", "CandidateDraft",
    ]
    for index, request in enumerate(requests):
        assert request.body["stream"] is True
        assert request.body["response_format"]["json_schema"]["strict"] is True
        prompt = DRAFTING_PROMPT if index else DECISION_PROMPT
        assert request.body["messages"][0]["content"].startswith(prompt)
        if index:
            schema = request.body["response_format"]["json_schema"]["schema"]
            assert set(schema["properties"]) == set(schema["required"]) == {"description", "content"}

    decision, create_payload, edit_payload, revision = [
        model_input(request.body) for request in requests
    ]
    assert "MUTATED_AFTER_PREP" not in json.dumps(decision)
    assert [s["name"] for s in decision["skills"]] == ["Weekly Reports", "Meeting Notes"]
    assert create_payload["sessions"] == decision["sessions"][:1]
    assert create_payload["decision"]["evidence_refs"] == [create_payload["sessions"][0]["messages"][0]["message_id"]]
    assert create_payload["sessions"][0]["messages"][0]["content"] == "  I prefer the subway on weekdays.\n"
    assert create_payload["task_results"][0]["content"] == "Transit route found."
    assert "prior_skill" not in create_payload and "history" not in create_payload
    assert "weekly report" not in json.dumps(create_payload).lower()
    assert edit_payload["sessions"] == decision["sessions"][1:]
    assert edit_payload["sessions"][0]["messages"][1]["selected_skills"] == ["Weekly Reports"]
    assert edit_payload["feedback"][0]["feedback_id"] == "fb-rep"
    assert "subway" not in json.dumps(edit_payload)
    assert edit_payload["prior_skill"]["name"] == "Weekly Reports"
    assert edit_payload["history"] == []
    assert revision == {**edit_payload, "previous_draft": reports, "diagnostic_feedback": feedback}

    assert created.parent_version is None and created.skill.name == "Commute Planning"
    assert created.change_summary.startswith("--- /dev/null\n+++ b/commute-planning/SKILL.md\n@@ -0,0 ")
    added = "".join(line[1:] for line in created.change_summary.splitlines(keepends=True)[3:])
    assert parse_skill(added.encode(), created.skill.skill_id, created.skill.version) == created.skill
    assert first.skill.name == second.skill.name == "Weekly Reports"
    assert first.skill.skill_id == second.skill.skill_id == "reports"
    assert first.parent_version == second.parent_version == "v1"
    assert first.skill.version != second.skill.version
    assert second.change_summary.startswith("--- a/reports/SKILL.md\n+++ b/reports/SKILL.md\n")
    assert "-description: Use when writing supervisor status updates." in second.change_summary
    assert "+description: " + revised_reports["description"] in second.change_summary
    assert "+- Stay under 150 words." in second.change_summary
    assert reports["description"] not in second.change_summary
    assert read_library(config, library_id="work") == initial

    for call_id in ("call-decide", "call-create", "call-edit", "call-revise"):
        path = archive.run_dir / "calls" / f"{call_id}.json"
        assert secret not in path.read_text(encoding="utf-8")
        record = read_call(path)
        assert record.status == "succeeded" and record.role == "learner"
        if call_id == "call-decide":
            assert (record.stage, record.action) == ("decision", "decide")
        else:
            assert (record.stage, record.action) == ("drafting", "draft")
            assert set(record.result) == {"description", "content"}
    assert usage.calls == 4 and usage.status == "complete"
