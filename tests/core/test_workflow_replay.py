"""A repeated session must not create a second copy of its observation in skill history."""

import asyncio

import pytest

from dreamskill import learn, read_library, read_run
from tests.integration.learning_cases import decisions
from tests.integration.test_withdrawal import seed
from tests.integration.verification_cases import TrialService, config_with_urls
from tests.runtime.local_openai import local_openai_server


def observation(workflow, *steps, target="s0"):
    return {"operation": "skip", "target": target, "workflow": workflow, "guidance": list(steps)}


def step(text, *refs, context=()):
    return {"text": text, "evidence_refs": list(refs), "context_refs": list(context)}


def source(source_id, message_id, content):
    return {"conversation_id": source_id, "messages": [
        {"role": "user", "message_id": message_id, "content": content},
    ]}


REPLAY_CONTEXT = {
    "replayed_answer": "answer",
    "tool_call": "preview",
    "tool_result": "image",
    "task_result": "s1:task_result:1",
}


@pytest.mark.parametrize("case", ["separate", "shared", "mixed_only", *REPLAY_CONTEXT])
def test_mixed_resubmission_preserves_fresh_evidence_without_repeating_old_history(tmp_path, monkeypatch, case):
    monkeypatch.setenv("VERIFY_KEY", "local-test")
    old = source("first", "color", "Try blue headings in reports.")
    color = observation("Designing reports", step("Blue headings.", "color"))
    date = observation("Printing reports", step("Print the date.", "date"))
    fresh = source("second", "date", "Print the date on reports.")
    if case == "separate":
        batch = [old, fresh]
        mixed = decisions(color, date)
    else:
        layout = source("third", "color", "Leave a wide margin on reports.")
        compound = step("Add a margin next to the blue heading.", "s1:user:color", "s2:user:color")
        if case in REPLAY_CONTEXT:
            old["messages"].append({
                "role": "assistant", "message_id": "answer", "content": "A blue heading.",
                "tool_activity": [{
                    "call_ref": "preview", "result_ref": "image", "call_id": "preview-1",
                    "name": "preview_report", "arguments": {"heading": "blue"},
                    "output": "A blue heading.", "is_error": False,
                }],
            })
            old["task_results"] = [{"content": "Report with a blue heading."}]
            compound = step("Leave a margin beside the blue heading.", "s2:user:color", context=[REPLAY_CONTEXT[case]])
        if case == "shared":
            fresh["messages"].append({"role": "user", "message_id": "page", "content": "Number the pages."})
            batch = [old, layout, fresh]
            mixed = decisions(observation("Designing reports", compound, step("Number pages.", "page")), date)
        else:
            batch = [old, layout]
            mixed = decisions(observation("Designing reports", compound))
    forget = observation("Designing reports", step("Forget the old color.", "forget", context=["withdraw:E1.1"]),
                         target=None)
    service = TrialService(WorkflowDecisionOutput=[decisions(color), mixed, decisions(forget), decisions()])
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "workflow"})
        seed(tmp_path, config, ["Reports"])
        first = asyncio.run(learn(config, conversations=old))
        replay = asyncio.run(learn(config, conversations=batch))
        before = read_library(config).snapshot
        asyncio.run(learn(config, conversations=source("fourth", "forget", "Forget the earlier color for reports.")))
        asyncio.run(learn(config, conversations=source("fifth", "query", "Prepare next month's reports.")))

    assert len(requests) == 4 and read_run(replay.run_dir) == replay
    assert [flow.model_dump() for flow in replay.decisions[0].workflows] == mixed["decisions"]
    assert before.history["s0"][0].run_id == first.run_id and replay.episodes_changed
    assert "Blue headings." in before.history["s0"][0].reason
    assert replay.items[0].history_added == (case in {"separate", "shared"})
    current = read_library(config).snapshot
    review = service.payloads["WorkflowDecisionOutput"][-1]
    assert "blue" not in repr(review).lower()
    if case != "separate":
        assert "wide margin" in repr(review["episodes"])
    if case == "mixed_only" or case in REPLAY_CONTEXT:
        assert len(before.history["s0"]) == 1 and "s0" not in current.history
    else:
        latest, = current.history["s0"]
        assert latest.run_id == replay.run_id
        assert latest.evidence_refs == (["page", "date"] if case == "shared" else ["date"])
        assert "Printing reports\nPrint the date." in latest.reason
        if case == "shared":
            assert "Designing reports\nNumber pages." in latest.reason
