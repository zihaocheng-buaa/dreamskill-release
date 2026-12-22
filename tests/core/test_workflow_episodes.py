"""Public experience retrieval, withdrawal and checkpoint scope via the learning API."""

import asyncio
import json

import pytest

from dreamskill import LearningRunError, build_learning_batch, init, learn, read_library, read_run
from dreamskill.decision import build_workflow_payload
from dreamskill.episodes import recall_episodes
from tests.integration.learning_cases import LearningService, edit
from tests.integration.verification_cases import config_with_urls, seed_library
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def conversation(text, *, source=None):
    return {"conversation_id": source, "messages": [{"role": "user", "content": text}]}


def step(text, ref="m0", *context):
    return {"text": text, "evidence_refs": [ref], "context_refs": list(context)}


def observation(workflow, *guidance, target=None, operation="skip"):
    return {"workflow": workflow, "guidance": list(guidance), "operation": operation, "target": target}


class EpisodeService(LearningService):
    def __init__(self):
        super().__init__(edit("Weekly Reports"))
        self.decisions = []
        self.withdrawals = []
        self.reject = False
        self.reviews = []

    def __call__(self, request):
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if schema == "WorkflowDecisionOutput":
            self.reviews.append(model_input(request.body))
            output = {"decisions": self.decisions}
        elif schema == "SingleWorkflowAudit":
            output = {"withdrawals": self.withdrawals}
        elif self.reject and schema == "SkillReview":
            output = {"issues": [], "no_learning_reason": "Insufficient evidence for this draft."}
        else:
            return super().__call__(request)
        return JsonResponse(chat_completion(output, model=request.body["model"]))


@pytest.fixture
def learner(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-episode-secret")
    service = EpisodeService()
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": "workflow"})
        seed_library(tmp_path, config)
        yield config, service


def submit(config, service, conversations, *decisions, library_id="work"):
    service.decisions = list(decisions)
    result = asyncio.run(learn(config, library_id=library_id, conversations=conversations))
    assert read_run(result.run_dir) == result
    return result


@pytest.mark.parametrize(("matching", "other", "query"), [
    ("Please draft investor reports.", "Please reserve rail tickets.", "Please draft status reports."),
    ("请写月度进展。", "请安排周末航班。", "请写季度进展。"),
])
def test_shared_polite_word_does_not_import_unrelated_experience(learner, matching, other, query):
    config, service = learner
    submit(config, service, conversation(matching), observation("Reporting", step("Show the latest change.")))
    submit(config, service, conversation(other), observation("Travel", step("Show seats.")))
    submit(config, service, conversation(query))
    assert list(service.reviews[-1]["episodes"].values()) == [f"user: {matching}"]


def test_withdraw_retains_new_instruction_and_unaffected_old_turn_in_same_workflow(learner):
    config, service = learner
    first = {"messages": [
        {"role": "user", "content": "Weekly reports require footnotes."},
        {"role": "user", "content": "Weekly reports also need dates."},
    ]}
    submit(config, service, first, observation(
        "Weekly reports", step("Include footnotes."), step("Include dates.", "m1"), target="reports",
    ))
    service.withdrawals = [{
        "name": "Weekly Reports", "requirement": "Remove footnotes.", "retire": False,
        "evidence_refs": ["m0"],
    }]
    second = {"messages": [
        {"role": "user", "content": "Stop using footnotes for weekly reports."},
        {"role": "user", "content": "Add charts to weekly reports."},
    ]}
    run = submit(config, service, second, observation(
        "Weekly reports", step("Remove footnotes.", "m0", "withdraw:E1.1"), step("Add charts.", "m1"),
        target="reports", operation="edit",
    ))
    assert run.adopted_count == 1 and run.residual_audit.status == "withdrawals_found"
    submit(config, service, conversation("Weekly reports"))
    excerpts = "\n".join(service.reviews[-1]["episodes"].values())
    assert "require footnotes" not in excerpts and "also need dates" in excerpts
    assert "Stop using footnotes" in excerpts
    assert "Add charts" in excerpts


def test_unpublished_source_revocation_scrubs_dependent_history(learner):
    config, service = learner
    submit(config, service, conversation("Use purple in weekly reports."), observation(
        "Weekly reports", step("Purple for the summary."),
    ))
    submit(config, service, conversation("Prepare weekly reports."), observation(
        "Weekly reports", step("The earlier color choice was purple.", "m0", "E1.1"), target="reports",
    ))
    before = read_library(config, library_id="work")
    assert "purple" in before.snapshot.history["reports"][0].reason
    submit(config, service, conversation("Forget my purple preference for weekly reports."), observation(
        "Weekly reports", step("Disregard the color.", "m0", "withdraw:E1.1"),
    ))
    submit(config, service, conversation("Prepare weekly reports."))
    review = service.reviews[-1]
    assert "Use purple" not in repr(review["episodes"])
    assert "Forget my purple preference" in repr(review["episodes"])
    assert "purple" not in repr(review["skills"])


def test_request_match_retrieves_co_cited_delivery_and_reaction(learner):
    config, service = learner
    first = {"messages": [
        {"role": "user", "content": "Choose a layout for my investor report."},
        {"role": "assistant", "content": "I gave each figure a bullet."},
        {"role": "user", "content": "That layout works."},
    ]}
    guidance = {"text": "Accepted the list.", "evidence_refs": ["m0", "m2"], "context_refs": ["m1"]}
    submit(config, service, first, observation("Layout", guidance))
    submit(config, service, conversation("Investor report"))
    assert service.reviews[-1]["episodes"] == {
        "E1.1": "user: Choose a layout for my investor report.",
        "E1.2": "assistant: I gave each figure a bullet.\nuser: That layout works.",
    }


def test_skip_replacement_retains_new_feedback_and_short_queries(learner):
    config, service = learner
    submit(config, service, conversation("Packing lists should mention a basket."), observation(
        "Packing", step("Include a basket."),
    ))
    submit(config, service, conversation("Packing lists should now mention a backpack instead."), observation(
        "Packing", step("Replace the previous item.", "m0", "withdraw:E1.1"),
    ))
    submit(config, service, conversation("Packing"))
    assert service.reviews[-1]["episodes"] == {
        "E2.1": "user: Packing lists should now mention a backpack instead."
    }


def test_confirmed_snapshot_excludes_failures_future_sessions_and_other_libraries(learner):
    config, service = learner
    first = conversation("Weekly reports need dates.", source="week-1")
    choice = observation("Weekly reports", step("Use dates."))
    learned = submit(config, service, first, choice)
    assert learned.episodes_changed and learned.published
    empty = submit(config, service, conversation("Weekly reports"))
    duplicate = submit(config, service, first, choice)
    assert not empty.episodes_changed and not empty.published and not duplicate.published
    assert not service.reviews[-1]["episodes"]
    with pytest.raises(LearningRunError):
        submit(config, service, conversation("Weekly reports: invalid attempt"), observation(
            "Weekly reports", step("Unusable", "missing"),
        ))
    service.reject = True
    kept = submit(config, service, conversation("Weekly reports need charts."), observation(
        "Weekly reports", step("Create charts."), target="Charts", operation="create",
    ))
    assert kept.kept_count == 1 and kept.published and kept.episodes_changed
    old = read_library(config, library_id="work", snapshot_id=learned.final_snapshot_id)
    current = read_library(config, library_id="work")
    query = build_learning_batch(conversation("Weekly reports"))
    assert current.skills == old.skills
    assert list(recall_episodes(query, old)) == ["E1.1"]
    assert list(recall_episodes(query, current)) == ["E1.1", "E2.1"]
    assert "charts" in repr(recall_episodes(query, current))
    assert "invalid attempt" not in repr(current.snapshot.episodes)
    init(config, library_id="other")
    submit(config, service, conversation("Weekly reports"), library_id="other")
    assert service.reviews[-1]["episodes"] == {}


def test_snapshot_redacts_tools_and_keeps_reference_namespace_under_budget(learner):
    config, service = learner
    public = {"messages": [
        {"role": "user", "content": "Check fares. local-episode-secret"},
        {"role": "assistant", "content": "I propose the direct flight.", "tool_activity": [{
            "call_id": "flight-1", "name": "search_fares", "arguments": {"authorization": "hidden", "city": "Paris"},
            "output": "Direct flight, 45 EUR", "is_error": False,
        }]},
        {"role": "user", "content": "Keep the direct flight."},
    ]}
    submit(config, service, public, observation("Check fares", step("Accepted.", "m2", "m1")))
    library = read_library(config, library_id="work")
    assert "local-episode-secret" not in library.model_dump_json()
    assert "hidden" not in library.model_dump_json()
    query = build_learning_batch({"messages": [
        {"role": "user", "message_id": "E1.1", "content": "Check fares."},
        {"role": "assistant", "message_id": "withdraw:E1.2", "content": "A direct flight?"},
    ]})
    excerpts = build_workflow_payload(query, library)[0]["episodes"]
    assert list(excerpts) == ["_E1.1", "_E1.2"]
    assert "45 EUR" in excerpts["_E1.2"] and "Keep the direct flight." in excerpts["_E1.2"]
    assert "Paris" in excerpts["_E1.2"]
    bounded = recall_episodes(query, library, char_budget=100)
    assert len(json.dumps(bounded, indent=2)) <= 100
    assert not bounded.keys() - excerpts.keys()


def test_retirement_invalidates_older_turns_outside_current_retrieval(learner):
    config, service = learner
    first = {"messages": [
        {"role": "user", "content": "Use blue headings for weekly reports."},
        {"role": "assistant", "content": "Blue headings, as requested."},
        {"role": "user", "content": "Thanks. Put dates in minutes."},
    ]}
    submit(config, service, first, observation(
        "Weekly reports", step("Blue headings."), target="reports",
    ))
    submit(config, service, conversation("Alphabetize citations."), observation(
        "Citing sources", step("Sort citations."), target="reports",
    ))
    service.withdrawals = [{
        "name": "Weekly Reports", "evidence_refs": ["m0"],
        "requirement": "Forget all weekly report guidance.", "retire": True,
    }]
    run = submit(config, service, conversation("Forget everything about weekly reports, including blue headings."),
                 observation("Weekly reports", step("Retire this topic.", "m0", "withdraw:E1.1"),
                             operation="edit", target="reports"))
    assert run.residual_audit.withdrawals[0].retire
    assert "E1.1" in service.reviews[-1]["episodes"] and "E2.1" not in service.reviews[-1]["episodes"]
    current = read_library(config, library_id="work")
    assert set(current.snapshot.skills) == {"notes"}
    assert "reports" not in current.snapshot.history
    submit(config, service, conversation("Show headings, citations and minutes."))
    excerpts = repr(service.reviews[-1]["episodes"])
    assert "Alphabetize citations." not in excerpts and "Blue headings, as requested." not in excerpts
    assert "Put dates in minutes." in excerpts


def test_replayed_named_observation_cannot_restore_withdrawn_history(learner):
    config, service = learner
    old = conversation("Try blue headings in reports.", source="original")
    choice = observation("Designing reports", step("Blue headings."), target="reports")
    first = submit(config, service, old, choice)
    duplicate = submit(config, service, old, choice)
    assert first.published and not duplicate.published and not duplicate.items[0].history_added
    assert duplicate.final_snapshot_id == first.final_snapshot_id
    submit(config, service, conversation("Forget my earlier color choice for reports."), observation(
        "Designing reports", step("Forget that earlier choice.", "m0", "withdraw:E1.1"),
    ))
    submit(config, service, conversation("Prepare reports."))
    assert "blue" not in repr(service.reviews[-1]).lower()


def test_uncited_request_cannot_reach_decision_without_the_cited_correction(learner):
    config, service = learner
    first = {"messages": [
        {"role": "user", "content": "Use purple in weekly reports."},
        {"role": "assistant", "content": "Okay."},
        {"role": "user", "content": "Forget that color preference."},
    ]}
    submit(config, service, first, observation("Appearance", step("Disregard that choice.", "m2", "m1")))
    library = read_library(config, library_id="work")
    query = build_learning_batch(conversation("Weekly reports"))
    recalled = recall_episodes(query, library)
    assert recalled == {
        "E1.1": "user: Use purple in weekly reports.",
        "E1.2": "assistant: Okay.\nuser: Forget that color preference.",
    }
    budget = len(json.dumps({"E1.1": "user: Use purple in weekly reports."}, indent=2))
    assert recall_episodes(query, library, char_budget=budget) == {}
    submit(config, service, conversation("Weekly reports"))
    assert service.reviews[-1]["episodes"] == recalled


def test_uncited_earlier_context_travels_with_later_feedback_until_withdrawn(learner):
    config, service = learner
    first = {"messages": [
        {"role": "user", "content": "Use purple in weekly reports."},
        {"role": "assistant", "content": "Okay."},
        {"role": "user", "content": "Forget that color preference."},
        {"role": "user", "content": "Include costs on receipts."},
    ]}
    submit(config, service, first, observation("Appearance", step("Disregard that choice.", "m2", "m1")),
           observation("Expenses", step("Show costs.", "m3")))
    library = read_library(config, library_id="work")
    query = build_learning_batch(conversation("Show receipts"))
    retrieved = recall_episodes(query, library)
    assert list(retrieved) == ["E1.1", "E1.2", "E1.3"]
    budget = len(json.dumps({"E1.1": retrieved["E1.1"], "E1.3": retrieved["E1.3"]}, indent=2))
    assert recall_episodes(query, library, char_budget=budget) == {"E1.3": "user: Include costs on receipts."}
    submit(config, service, conversation("Forget the color note for weekly reports."), observation(
        "Appearance", step("Forget this choice.", "m0", "withdraw:E1.2"),
    ))
    submit(config, service, conversation("Purple and receipts"))
    snippets = service.reviews[-1]["episodes"]
    assert "Use purple" not in repr(snippets)
    assert "Include costs on receipts." in repr(snippets)


@pytest.mark.parametrize("together", [False, True])
def test_one_workflow_keeps_a_later_correction_with_a_partly_valid_request(learner, together):
    config, service = learner
    initial = "For postcards use a violet border and show the dispatch date."
    correction = "Forget the border color. The date still matters."
    first = {"messages": [
        {"role": "user", "content": initial},
        {"role": "assistant", "content": "I will include both."},
        {"role": "user", "content": correction},
        {"role": "user", "content": "Keep expense receipts."},
    ]}
    changed = step("Drop the color preference.", "m2", "m1")
    if together:
        changed["evidence_refs"] = ["m0", "m2"]
    submit(config, service, first,
           observation("Mail formatting", step("Show the dispatch date."), changed),
           observation("Accounting", step("Save receipts.", "m3")))
    submit(config, service, conversation("Postcards"))
    assert service.reviews[-1]["episodes"] == {
        "E1.1": f"user: {initial}", "E1.2": f"assistant: I will include both.\nuser: {correction}",
    }
    library = read_library(config, library_id="work")
    budget = len(json.dumps({"E1.1": f"user: {initial}"}, indent=2))
    assert recall_episodes(build_learning_batch(conversation("Postcards")), library, char_budget=budget) == {}
    query = build_learning_batch(conversation("Receipts"))
    assert recall_episodes(query, library, char_budget=budget) == {"E1.3": "user: Keep expense receipts."}
