"""Generation requests SDK repair for invalid edits before Evolution sees the candidate."""

import asyncio
import json

import pytest

from dreamskill import learn, read_library, read_run
from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import CONVERSATION, LearningService, edit
from tests.integration.verification_cases import config_with_urls, seed_library
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.mark.parametrize("mistake", ["identical", "name", "heading"])
def test_candidate_is_repaired_before_review(tmp_path, monkeypatch, mistake):
    monkeypatch.setenv("VERIFY_KEY", "local-repair-key")
    service = LearningService(edit("Weekly Reports"))
    schemas = []

    def handler(request):
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        schemas.append(schema)
        if schema == "CandidateDraft" and schemas.count(schema) == 1:
            prior = model_input(request.body)["prior_skill"]
            output = {"description": prior["description"], "content": prior["content"] + "\n"}
            if mistake == "name":
                output.update(name="Renamed", content="## Summary\n- Lead with a short takeaway.")
            elif mistake == "heading":
                output["content"] = "Lead with a short takeaway."
            return JsonResponse(chat_completion(output, model=request.body["model"]))
        return service(request)

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url)
        initial = seed_library(tmp_path, config, reports_body="## Summary\n- Open with a takeaway.")
        result = asyncio.run(learn(config, conversations=CONVERSATION, library_id="work"))

    assert schemas[:5] == ["DecisionOutput", "SingleEditAudit", "CandidateDraft", "CandidateDraft", "SkillReview"]
    assert schemas.count("CandidateDraft") == 2 and result.published
    item, = result.items
    assert item.status == "adopted" and item.final_version != initial.snapshot.skills["reports"]
    draft = read_call(result.run_dir / "calls" / f"{item.rounds[0].draft_call_id}.json")
    assert len(draft.attempts) == 2 and draft.usage.calls == 2
    assert mistake in json.dumps(requests[3].body["messages"]).casefold()
    assert read_run(result.run_dir) == result
    loaded = read_library(config, library_id="work")
    assert loaded.snapshot.skills["reports"] == item.final_version
    assert loaded.skills[0].name == "Weekly Reports"
