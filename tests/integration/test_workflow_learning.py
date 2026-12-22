"""Follow cited public experiences through generation and independent trials."""

import asyncio

import pytest

from dreamskill import DataError, build_learning_batch, learn, read_library, read_run
from dreamskill.storage.runs import read_call
from dreamskill.timeline import public_sessions
from tests.integration.learning_cases import LearningService, create, decisions, draft
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def _flow(name, operation, target, text, evidence, *context):
    return {
        "workflow": name, "operation": operation, "target": target,
        "guidance": [{"text": text, "evidence_refs": [evidence], "context_refs": list(context)}],
    }


def test_old_observation_and_step_references_reach_only_the_relevant_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "test-local-credential")
    service = LearningService(create("reports"))
    decisions_seen = []
    old = "For the January report I liked the short opening. HIGHLIGHT_JAN"
    unseen = "For the January report I liked the detailed appendix. APPENDIX_JAN"
    first = {
        "messages": [{"role": "user", "message_id": "jan", "content": old}],
        "feedback": [{"feedback_id": "extra", "content": unseen}],
    }
    training = [
        {"messages": [
            {"message_id": "request", "role": "user", "content": "Prepare the February report."},
            {"message_id": "answer", "role": "assistant", "content": "A long introduction with an appendix."},
        ]},
        {"messages": [
            {"message_id": "limit", "role": "user", "content": "Keep report openings short as in January."},
        ], "feedback": [{"feedback_id": "after", "content": "Keep the report concise throughout."}]},
        {"messages": [{"role": "user", "message_id": "other", "content": "SEPARATE_REQUEST"}]},
    ]
    last = {"messages": [{"role": "user", "content": "Also include the date and week in each report."}]}

    def handler(request):
        name = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        payload = model_input(request.body)
        if name == "WorkflowDecisionOutput":
            decisions_seen.append(payload)
            if len(decisions_seen) == 1:
                output = decisions(_flow("Reports", "skip", None, "Preferred a short opening.", "jan"))
            elif len(decisions_seen) == 2:
                cited = next(ref for ref, snippet in payload["episodes"].items() if old in snippet)
                output = decisions(
                    _flow("Open a report", "create", "reports", "Lead with a short takeaway.", "limit", "answer", cited),
                    _flow("Write a report", "create", "reports", "Use concise language.", "after"),
                    _flow("Another task", "skip", None, "Unresolved.", "other"),
                )
            else:
                output = decisions(
                    _flow("Open a report", "edit", "reports", "Include the date.", "m0"),
                    _flow("Write a report", "edit", "reports", "Include the week.", "m0"),
                )
        elif name == "SingleWorkflowAudit":
            output = {"withdrawals": []}
        elif name == "CandidateDraft" and payload["decision"]["operation"] == "edit":
            output = draft()
            output["content"] += "\n- Include the date and week."
        else:
            return service(request)
        return JsonResponse(chat_completion(output, model=request.body["model"]))

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "workflow"})
        observation = asyncio.run(learn(config, conversations=first))
        assert observation.episodes_changed and observation.adopted_count == 0
        assert not read_library(config).skills
        created = asyncio.run(learn(config, conversations=training))
        edited = asyncio.run(learn(config, conversations=last))

    assert len(decisions_seen) == 3
    assert created.usage.calls + edited.usage.calls + observation.usage.calls == len(requests)
    assert created.adopted_count == created.skipped_count == edited.adopted_count == 1
    assert read_run(created.run_dir) == created and read_run(edited.run_dir) == edited
    assert [r.scope for r in created.recognized_requirements] == ["Open a report", "Write a report"]
    assert created.recognized_requirements[0].evidence_refs[0].message_id == "limit"
    assert created.recognized_requirements[1].evidence_refs[0].feedback_id == "after"
    original = read_call(created.run_dir / "calls/decide.json").result["decisions"][:2]
    assert old in str(decisions_seen[1]["episodes"]) and unseen in str(decisions_seen[1]["episodes"])
    calls = [(r.body.get("response_format", {}).get("json_schema", {}).get("name"),
              model_input(r.body)) for r in requests]
    assert [name for name, _ in calls].count("SingleWorkflowAudit") == 1
    assert [name for name, _ in calls].count("CandidateDraft") == 2
    for name, payload in calls:
        if name in ("SelectionReview", None, "JudgeOutput"):
            assert not {"sessions", "episodes", "history", "decision"}.intersection(payload)
            assert "HIGHLIGHT_JAN" not in str(payload) and "February" not in str(payload)
        if name not in ("CandidateDraft", "SkillReview", "ValidationTaskOutput"):
            continue
        if name == "ValidationTaskOutput":
            assert not {"candidate", "diff", "previous_draft", "diagnostic_feedback"}.intersection(payload)
        if payload["decision"]["operation"] == "create":
            assert not {"history", "prior_skill"}.intersection(payload)
            assert payload["decision"]["workflows"] == original
            assert payload["sessions"] == decisions_seen[1]["sessions"][:2]
            assert old in str(payload["episodes"]) and unseen not in str(payload)
            assert "SEPARATE_REQUEST" not in str(payload)
        else:
            assert payload["prior_skill"]["name"] == "reports"
            assert payload["history"][0]["evidence_refs"] == ["limit", "after"]
            assert len(payload["decision"]["workflows"]) == 2
            assert payload["episodes"] == {}


def test_timeline_preserves_unknown_empty_and_repeated_tool_references():
    action = {
        "call_ref": "shared", "result_ref": "result", "call_id": "id", "name": "search",
        "arguments": {"q": "a"}, "output": "No match", "is_error": False,
    }
    messages = [
        {"role": "user", "message_id": "shared", "content": "Find it."},
        {"role": "assistant", "content": "Trying.", "tool_activity": [action]},
        {"role": "assistant", "content": "Nothing.", "candidate_skills": [], "selected_skills": []},
    ]
    batch = build_learning_batch([
        {"messages": messages, "feedback": [{"feedback_id": "shared", "content": "Thanks."}]},
        {"messages": messages, "task_results": [{"content": "Log context."}]},
    ])
    first, second = public_sessions(batch)
    assert public_sessions(batch, session_ids={second["session_id"]}) == [second]
    refs = [event["ref"] for session in (first, second) for event in session["events"] if "ref" in event]
    assert len(refs) == len(set(refs))
    assert first["events"][1] == {"role": "selection", "candidate_skills": None, "selected_skills": None}
    assert second["events"][5] == {"role": "selection", "candidate_skills": [], "selected_skills": []}
    assert first["events"][-1]["role"] == "feedback"
    assert second["events"][-1]["role"] == "task_result"
    with pytest.raises(DataError, match="only assistant"):
        build_learning_batch({"messages": [messages[0] | {"candidate_skills": []}]})
    with pytest.raises(DataError, match="recorded candidates"):
        build_learning_batch({"messages": [messages[-1] | {
            "selected_skills": [{"skill_id": "x", "name": "X", "version": "v1"}],
        }]})
