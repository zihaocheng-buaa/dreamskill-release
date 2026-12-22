"""Follow split Decision evidence through the real learning and archive paths."""

import asyncio

import pytest

from dreamskill import LearningRunError, learn, read_library, read_run
from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import CONVERSATION, LearningService, decisions, edit
from tests.integration.verification_cases import config_with_urls, seed_library
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def test_split_decision_limits_each_input_and_passes_original_evidence_to_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-test")
    conversation = {
        "messages": [
            {"message_id": "m0", "role": "user", "content": "Write my weekly report."},
            {
                "message_id": "m1", "role": "assistant", "content": "Original report draft.",
                "selected_skills": [
                    {"skill_id": "reports", "version": "v1", "name": "Weekly Reports"},
                    {"skill_id": "retired", "version": "v1", "name": "Meeting Notes"},
                ],
            },
        ],
        "feedback": [{"feedback_id": "f1", "content": "Use a short executive takeaway."}],
        "task_results": [{"content": "Report saved."}],
    }
    choice = {
        "activity": "Write reports", "evidence_refs": ["f1"],
        "context": "The report lacked a summary.", "choice": "Use a short executive takeaway.",
    }
    change = edit("Weekly Reports", ref="f1")
    service = LearningService(change)
    recognition, organization = [], []

    def handler(request):
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        payload = model_input(request.body)
        if schema == "PreferenceOutput":
            recognition.append(payload)
            refs = ["m1"] if len(recognition) == 1 else ["f1"]
            output = {"preferences": [choice | {"evidence_refs": refs}]}
        elif schema == "DecisionOutput":
            organization.append(payload)
            if len(organization) == 2:
                return service(request)
            output = decisions(edit("Weekly Reports", ref="m0"))
        else:
            return service(request)
        return JsonResponse(chat_completion(output, model=request.body["model"]))

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "split"})
        seed_library(tmp_path, config)
        run = asyncio.run(learn(config, library_id="work", conversations=conversation))
    assert run.published and run.adopted_count == 1
    assert read_run(run.run_dir) == run and run.effective_config.decision_mode == "split"
    assert run.usage.calls == len(requests)
    assert len(recognition) == len(organization) == 2
    assert [s["name"] for s in recognition[0]["skills"]] == ["Weekly Reports"]
    assert set(recognition[0]["user_evidence"]) == {"m0", "f1"}
    assert recognition[0]["task_results"][0]["content"] == "Report saved."
    for payload in organization:
        assert set(payload) == {"preferences", "skills"}
        assert payload["preferences"] == [choice]
        assert {s["name"] for s in payload["skills"]} == {"Weekly Reports", "Meeting Notes"}
    calls = run.run_dir / "calls"
    assert read_call(calls / "preferences-decide.json").result == {"preferences": [choice]}
    assert read_call(calls / f"{run.decision_call_id}.json").result == decisions(change)
    assert (calls / "audit.json").is_file()
    draft = next(p for kind, p in service.requests if kind == "CandidateDraft")
    assert draft["decision"] == change
    assert draft["feedback"][0]["content"] == conversation["feedback"][0]["content"]
    assert draft["sessions"][0]["messages"][1]["content"] == "Original report draft."


@pytest.mark.parametrize("failed_call", ["preferences-decide", "decide"])
def test_split_decision_failure_only_links_attempted_calls(tmp_path, monkeypatch, failed_call):
    monkeypatch.setenv("VERIFY_KEY", "local-test")

    def handler(request):
        schema = request.body["response_format"]["json_schema"]["name"]
        output = {}
        if schema == "PreferenceOutput" and failed_call == "decide":
            output = {"preferences": []}
        return JsonResponse(chat_completion(output, model=request.body["model"]))

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": "split"})
        original = seed_library(tmp_path, config)
        with pytest.raises(LearningRunError) as caught:
            asyncio.run(learn(config, library_id="work", conversations=CONVERSATION))
    run = read_run(caught.value.run_dir)
    assert run.status == "failed" and not run.published
    assert run.error.call_id == failed_call
    assert run.decision_call_id == ("decide" if failed_call == "decide" else None)
    assert run.usage.calls == len(requests) == (2 if failed_call == "decide" else 1)
    assert read_call(run.run_dir / "calls" / f"{failed_call}.json").status == "failed"
    assert read_library(config, library_id="work") == original
