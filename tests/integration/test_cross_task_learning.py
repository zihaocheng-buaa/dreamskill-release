"""Learn a conditional preference and record its use across different requests."""

import asyncio

from dreamskill import learn, read_library, read_run, use
from tests.integration.learning_cases import create, decisions, grade, review, selection, skip, task
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def test_background_disclosed_during_translation_is_used_for_trip_planning(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "cross-task-loopback-key")
    disclosed = "I travel with a folding bicycle. Translate 'The train has arrived' into French."
    conversation = {"messages": [
        {"message_id": "u0", "role": "user", "content": disclosed},
        {"message_id": "a0", "role": "assistant", "content": "Le train est arrivé."},
    ]}
    decision = create("rail-travel", ref="u0") | {
        "requirements": ["When planning rail trips, account for the user's folding bicycle."],
        "reason": "During a translation request, the user said they travel with a folding bicycle.",
    }
    candidate = {
        "description": "Plan trips by train.",
        "content": "## Transfers\n- Check bicycle carriage and allow transfer time with a folding bicycle.",
    }
    trial = task("Suggest a holiday rail itinerary from Paris to London.") | {
        "task_checks": ["Suggest a train route."],
        "preference_checks": ["Account for bicycle carriage."],
    }
    request = "Plan a weekend rail trip with two transfers."
    translation = "Translate 'The platform is empty' into French."
    answers = {
        trial["request"]: "Take Eurostar from Paris to London and check its folded bicycle policy.",
        request: "Check bicycle carriage on all three trains and allow time at both transfers.",
        translation: "Le quai est vide.",
    }
    explanation = "I need the extra transfer time because I fold the bicycle on the platform."
    history_only = skip("rail-travel", ref="more-context") | {"reason": explanation}

    def handler(req):
        model = req.body["model"]
        payload = model_input(req.body)
        schema = req.body.get("response_format", {}).get("json_schema", {}).get("name")
        if schema == "DecisionOutput":
            result = decisions(history_only if payload["skills"] else decision)
        elif schema == "CandidateDraft":
            assert [m["content"] for m in payload["sessions"][0]["messages"]] == [
                disclosed, "Le train est arrivé.",
            ]
            assert payload["decision"] == decision
            result = candidate
        elif schema == "SkillReview":
            assert payload["candidate"] == {"name": "rail-travel", **candidate}
            result = review()
        elif schema == "ValidationTaskOutput":
            assert "candidate" not in payload and candidate["content"] not in str(payload)
            result = trial
        elif schema == "SelectionReview":
            assert payload["skill_catalog"] == [
                {"skill_id": "rail-travel", "name": "rail-travel", "description": candidate["description"], "headings": ["Transfers"]},
            ]
            result = selection([] if payload["task_input"][-1]["content"] == translation else ["rail-travel"])
        elif schema == "JudgeOutput":
            result = grade()
            result["criterion_results"][0]["reason"] = "It suggests Eurostar."
            result["criterion_results"][1]["reason"] = "It asks to check the folded bicycle policy."
        else:
            assert model == "model-responder"
            text = payload["messages"][-1]["content"]
            assert payload["skills"] == ([] if text == translation else [{"name": "rail-travel", **candidate}])
            result = answers[text]
        return JsonResponse(chat_completion(result, model=model))

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url)
        learning = asyncio.run(learn(config, conversations=conversation))
        assert learning.published and learning.decisions[0].evidence_refs == ["u0"]
        answered = asyncio.run(use(config, request=request))
        translated = asyncio.run(use(config, request=translation))
        assert answered.response == answers[request] and translated.response == answers[translation]
        assert answered.snapshot_id == translated.snapshot_id == learning.final_snapshot_id
        assert translated.selection.status == "no_applicable"
        item, = learning.items
        round_record, = item.rounds
        attempt, = round_record.trials
        assert attempt.selected_target and attempt.preference_passed
        assert attempt.selection.skills == answered.selection.skills
        assert answered.selection.skills[0].version == item.final_version

        followup = answered.to_conversation().model_dump(mode="json", exclude_unset=True)
        followup["feedback"] = [{"feedback_id": "more-context", "content": explanation}]
        before = read_library(config)
        shared = asyncio.run(learn(config, conversations=[followup, translated.to_conversation()]))
        after = read_library(config)

    assert shared.published and shared.skipped_count == 1 and shared.adopted_count == 0
    assert shared.usage.calls == 1 and shared.items[0].history_added
    observed = model_input(requests[-1].body)
    planned, unrelated = observed["sessions"]
    assert planned["messages"][-1]["selected_skills"] == ["rail-travel"]
    assert unrelated["messages"][-1]["selected_skills"] == []
    assert observed["skills"][0]["history"] == [{"reason": decision["reason"], "evidence_refs": ["u0"]}]
    assert before.skills == after.skills and before.snapshot.skills == after.snapshot.skills
    assert read_library(config, snapshot_id=learning.final_snapshot_id) == before
    source, addition = after.snapshot.history["rail-travel"]
    assert source.run_id == learning.run_id and source.evidence_refs == ["u0"]
    assert addition.run_id == shared.run_id and addition.evidence_refs == ["more-context"]
    assert addition.reason == explanation
    for run in (learning, answered, translated, shared):
        assert read_run(run.run_dir) == run
