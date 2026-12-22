"""Follow workflow decisions through real structured delivery, withdrawal and the run archive."""

import asyncio

import pytest

from dreamskill import (
    AppConfig, EpisodeTurn, LearningEpisode, WorkflowDecisionOutput, build_learning_batch, learn, read_library, read_run,
)
from dreamskill.decision import build_workflow_payload, decide, workflow_decision_set
from dreamskill.runtime import ModelCallError, ModelRuntime
from dreamskill.storage.runs import read_call
from dreamskill.verification.withdrawal import audit_withdrawals
from tests.core.test_withdrawal_rules import library_of
from tests.integration.learning_cases import decisions, draft, selection
from tests.integration.test_withdrawal import NAMES, seed, withdrawal
from tests.integration.verification_cases import TrialService, config_with_urls
from tests.runtime.local_openai import local_openai_server
from tests.runtime.material import model_input


def step(text, evidence, *context):
    return {"text": text, "evidence_refs": [evidence], "context_refs": list(context)}


def flow(operation, target, workflow, *steps):
    return {"operation": operation, "target": target, "workflow": workflow, "guidance": list(steps)}


def test_workflow_trims_new_topic_names_only():
    output = WorkflowDecisionOutput.model_validate(decisions(
        flow("create", " Weekly Reports  ", "Reports", step("Summarize.", "U1")),
        flow("edit", "s0", "Letters", step("Sign.", "U2")),
    ))
    assert [item.target for item in output.decisions] == ["Weekly Reports", "s0"]


def test_one_edit_per_id_preserves_actions_and_separates_observations_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    conversation = [{
        "messages": [
            {"role": "user", "message_id": "U1", "content": "Please draft a report."},
            {"role": "assistant", "message_id": "A1", "content": "A report with footnotes."},
            {"role": "user", "message_id": "U2", "content": "Stop using footnotes. Cite in line instead."},
            {"role": "assistant", "message_id": "A2", "content": "Revised the report."},
            {"role": "user", "message_id": "U3", "content": "Put a summary before the charts."},
            {"role": "user", "message_id": "U4", "content": "I liked the draft's length."},
        ],
    }, {
        "messages": [{"role": "user", "content": "Arrange printing."}],
        "feedback": [{"feedback_id": "F", "content": "Print a report on both sides."}],
    }]
    citations = flow("edit", "s0", "Write reports", step("Drop footnotes.", "U2", "A1"),
                     step("Give a summary before charts.", "U3", "A2"))
    print_report = flow("edit", "s0", "Print reports", step("Print on both sides.", "F"))
    observation = flow("skip", "s0", "Share reports", step("Length was acceptable.", "U4"))
    old_list = flow("skip", "s2", "List sources", step("An old example was withdrawn.", "U2"))
    change = decisions(citations, observation, old_list, print_report)
    service = TrialService(
        WorkflowDecisionOutput=[change],
        SingleWorkflowAudit=[{"withdrawals": [
            withdrawal(name, retire=name == "Reference lists") | {"evidence_refs": ["U2"]} for name in NAMES[:3]
        ]}],
        CandidateDraft=[draft(), draft()],
        SelectionReview=[selection(["s0", "s1"]), selection(["s0", "s1"])],
    )
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "workflow"})
        original = seed(tmp_path, config, NAMES)
        run = asyncio.run(learn(config, conversations=conversation))

    assert run.status == "completed" and read_run(run.run_dir) == run
    assert read_call(run.run_dir / "calls/decide.json").result == change
    assert run.usage.calls == len(requests)
    assert len(service.payloads["WorkflowDecisionOutput"]) == len(service.payloads["SingleWorkflowAudit"]) == 1
    assert read_library(config).snapshot.skills.keys() == {"s0", "s1", "s3"}
    grouped, observed, retired_observation = run.decisions
    assert grouped.name == "Reports" and grouped.target_skill_version == original.snapshot.skills["s0"]
    assert grouped.evidence_refs == ["U2", "U3", "F"] and grouped.context_refs == ["A1", "A2"]
    assert observed.requirements == retired_observation.requirements == []
    assert run.skipped_count == 2
    first, second, third = run.recognized_requirements
    assert [(entry.scope, entry.context_refs) for entry in (first, second, third)] == [
        ("Write reports", ["A1"]), ("Write reports", ["A2"]), ("Print reports", []),
    ]
    assert [first.evidence_refs[0].message_id, second.evidence_refs[0].message_id,
            third.evidence_refs[0].feedback_id] == ["U2", "U3", "F"]
    audit = service.payloads["SingleWorkflowAudit"][0]["edits"]
    assert len(audit) == 1 and audit[0]["workflows"] == [citations, print_report]
    drafted = [p["decision"] for p in service.payloads["CandidateDraft"]]
    assert len(drafted) == 2 and drafted[0] == audit[0]
    cleanup, = drafted[1]["workflows"]
    assert cleanup["target"] == "s1" and cleanup["guidance"][0]["text"] == "Remove footnotes."
    assert cleanup["guidance"][0]["evidence_refs"] == ["U2"] and cleanup["guidance"][0]["context_refs"] == ["A1"]
    assert "Arrange printing." not in str(service.payloads["CandidateDraft"][1])
    entry, = read_library(config).snapshot.history["s1"]
    assert entry.evidence_refs == ["U2"] and entry.reason == "Remove footnotes."


def test_audit_only_accepts_cited_source_evidence_and_retains_the_targets_own_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    library = library_of("Reports", "Slides")
    batch = build_learning_batch({"messages": [
        {"role": "user", "content": "Drop footnotes."},
        {"role": "user", "content": "Print reports on both sides."},
        {"role": "user", "content": "Number the slides."},
    ]})
    primary = flow("edit", "topic0", "Write", step("Drop footnotes.", "m0"), step("Print both sides.", "m1"))
    secondary = flow("edit", "topic1", "Project slides", step("Number slides.", "m2"))
    source = withdrawal("Reports") | {"source_names": ["Reports"], "evidence_refs": ["m0"]}
    cleanup = withdrawal("Slides") | {"source_names": ["Reports"], "evidence_refs": ["m0"]}
    invalid = [
        withdrawal("Slides") | {"source_names": ["Reports"]},
        cleanup | {"evidence_refs": ["m2"]},
        cleanup | {"evidence_refs": ["m0", "m0"]},
        cleanup | {"source_names": ["Reports", "Slides"]},
    ]
    service = TrialService(
        WorkflowDecisionOutput=[decisions(primary, secondary)],
        WorkflowWithdrawalAudit=[{"withdrawals": [source, item]} for item in [*invalid, cleanup]],
    )

    async def exercise(config):
        async with ModelRuntime(config) as runtime:
            decision = await decide(batch, library, runtime, mode="workflow")
            return await audit_withdrawals(batch, library, decision.decisions, runtime)

    with local_openai_server(service) as (url, _):
        audit = asyncio.run(exercise(config_with_urls(tmp_path, url, max_repair_attempts=len(invalid))))
    assert len(service.payloads["WorkflowWithdrawalAudit"]) == len(invalid) + 1
    assert audit.record.status == "withdrawals_found" and not audit.record.cleanup_decision_ids
    reports, slides = audit.decisions
    assert reports.evidence_refs == ["m0", "m1"] and slides.evidence_refs == ["m2", "m0"]
    assert slides.requirements == ["Number slides.", "Remove footnotes."]
    assert slides.workflows[0].model_dump() == secondary
    assert slides.workflows[1].guidance[0].evidence_refs == ["m0"] and "Print" not in slides.reason


def test_no_target_skip_records_evidence_but_empty_decision_does_not_publish(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    fact = flow("skip", None, "Writing", step("The user accepted a short note.", "m0"))
    service = TrialService(WorkflowDecisionOutput=[decisions(), decisions(fact)])
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "workflow"})
        empty = asyncio.run(learn(config, conversations={"messages": [{"role": "user", "content": "Thanks."}]}))
        observation = asyncio.run(learn(config, conversations={
            "messages": [{"role": "user", "content": "I liked that short note."}],
        }))
    assert AppConfig().decision_mode == "joint"
    assert len(requests) == 2 and set(service.payloads) == {"WorkflowDecisionOutput"}
    assert not empty.published and empty.skipped_count == 1 and not empty.decisions[0].workflows
    assert observation.published and observation.skipped_count == 1 and not read_library(config).skills
    assert read_run(observation.run_dir) == observation
    record, = observation.decisions
    assert record.name is None and record.evidence_refs == ["m0"] and record.workflows[0].model_dump() == fact
    assert not record.requirements and not observation.recognized_requirements


def test_short_user_and_feedback_ids_cannot_alias_tool_evidence():
    batch = build_learning_batch({
        "messages": [
            {"role": "user", "message_id": "a" * 32, "content": "Arrange courier delivery."},
            {"role": "assistant", "content": "Offered pickup.", "tool_activity": [{
                "call_id": "job", "call_ref": "U1", "result_ref": "F1", "name": "search",
                "arguments": {}, "output": "Pickup available.", "is_error": False,
            }]},
        ],
        "feedback": [{"feedback_id": "b" * 32, "content": "I prefer courier delivery."}],
    })
    payload, *_ = build_workflow_payload(batch, library_of("Mail"))
    refs = {event["role"]: event["ref"] for event in payload["sessions"][0]["events"] if "ref" in event}
    assert refs["tool_call"] == "U1" and refs["tool_result"] == "F1"
    assert len(set(refs.values())) == len(refs)


def test_earlier_evidence_and_actions_are_context_only_and_targets_are_stable_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    history = LearningEpisode(run_id="old", source_id="0" * 64, turns=[
        EpisodeTurn(evidence_ref="m0", excerpt="user: Courier delivery", workflows=["Delivery"], skill_ids=[]),
    ])
    library = library_of("Mail")
    library = library.model_copy(update={"snapshot": library.snapshot.model_copy(update={"episodes": [history]})})
    batch = build_learning_batch({
        "messages": [
            {"role": "user", "content": "Arrange courier delivery."},
            {"role": "assistant", "content": "Offered pickup.", "tool_activity": [{
                "call_id": "job", "call_ref": "T1", "result_ref": "T2", "name": "search",
                "arguments": {}, "output": "Pickup available.", "is_error": False,
            }]},
        ],
        "feedback": [{"feedback_id": "F", "content": "Forget my courier preference."}],
    })
    valid = flow("skip", None, "Deliver mail", step("Old choice withdrawn.", "F", "withdraw:E1.1", "T1", "T2"))
    bad = [
        {},
        decisions(flow("edit", "Mail", "Deliver mail", step("Deliver.", "m0"))),
        decisions(flow("create", "Mail", "Deliver mail", step("Deliver.", "m0"))),
        decisions(flow("skip", "missing", "Deliver mail", step("Pending.", "m0"))),
        decisions(flow("create", None, "Deliver mail", step("Deliver.", "F"))),
        decisions(flow("skip", None, "Deliver mail")),
        decisions(flow("skip", None, "Deliver mail", step("Forget.", "F", "T1", "T1"))),
        decisions(flow("skip", None, "Deliver mail", step("Forget.", "F", "E1.1")), valid),
        *(decisions(flow("skip", None, "Deliver mail", step("Maybe.", ref))) for ref in ("E1.1", "m1", "T1", "T2")),
        *(decisions(flow("skip", None, "Deliver mail", step("Maybe.", "F", ref)))
          for ref in ("m0", "not-present", "withdraw:E9.9", "withdraw:T1")),
    ]
    service = TrialService(WorkflowDecisionOutput=[*bad, decisions(valid)])

    async def exercise(config):
        async with ModelRuntime(config) as runtime:
            for _ in bad:
                with pytest.raises(ModelCallError) as error:
                    await decide(batch, library, runtime, mode="workflow")
                assert error.value.failure.kind == "invalid_output"
            return await decide(batch, library, runtime, mode="workflow")

    with local_openai_server(service) as (url, requests):
        result = asyncio.run(exercise(config_with_urls(tmp_path, url, max_repair_attempts=0)))
    assert len(requests) == len(bad) + 1
    assert result.episodes == {"E1.1": "user: Courier delivery"}
    assert result.decisions[0].context_refs == ["withdraw:E1.1", "T1", "T2"]
    sent = model_input(requests[-1].body)
    assert str(sent).count("Arrange courier delivery.") == 1
    assert "source_id" not in str(sent) and "run_id" not in str(sent)


def test_editing_a_catalog_only_target_receives_its_body_before_commitment(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    library = library_of(*(f"Topic {n}" for n in range(21)))
    batch = build_learning_batch({"messages": [{"role": "user", "content": "Correct the opening."}]})
    target = flow("edit", "topic20", "Change the opening", step("Shorten it.", "m0"))
    revised = flow("skip", "topic20", "Change the opening", step("Already covered.", "m0"))
    service = TrialService(WorkflowDecisionOutput=[decisions(target), decisions(target), decisions(revised)])

    async def exercise(config):
        async with ModelRuntime(config) as runtime:
            result = await decide(batch, library, runtime, mode="workflow", call_id="decide")
            return result, runtime.call_records["decide"].attempts

    with local_openai_server(service) as (url, requests):
        with pytest.raises(ModelCallError, match="Review these additional skills"):
            asyncio.run(exercise(config_with_urls(tmp_path, url, max_repair_attempts=0)))
        result, attempts = asyncio.run(exercise(config_with_urls(tmp_path, url)))

    initial = service.payloads["WorkflowDecisionOutput"][1]
    assert len(initial["skills"]) == 10 and len(initial["skill_catalog"]) == 21
    assert initial["skill_catalog"][-1]["headings"] == ["Format"]
    assert "topic20" not in {s["skill_id"] for s in initial["skills"]}
    assert "topic20" in requests[-1].body["messages"][-1]["content"]
    assert library.skills[-1].content.splitlines()[-1] in requests[-1].body["messages"][-1]["content"]
    assert result.inspected_skill_ids == [f"topic{i}" for i in range(10)] + ["topic20"]
    assert result.decisions[0].operation == "skip" and len(attempts) == 2
    assert workflow_decision_set(
        WorkflowDecisionOutput.model_validate(decisions(revised)), batch, library, "decide", attempts=attempts,
    ) == result


def test_history_expands_the_body_query_and_a_loaded_version_does_not_replace_the_effective_one(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-key")
    library = library_of(*(f"Topic {n}" for n in range(19)), "Postcards", "Dispatch")
    history = LearningEpisode(run_id="old", source_id="1" * 64, turns=[
        EpisodeTurn(evidence_ref="m0", excerpt="user: Postcards need envelopes", workflows=["Packing"], skill_ids=[]),
    ])
    library = library.model_copy(update={"snapshot": library.snapshot.model_copy(update={"episodes": [history]})})
    batch = build_learning_batch({"messages": [
        {"role": "user", "content": "Prepare envelopes."},
        {"role": "assistant", "content": "Prepared.", "selected_skills": [
            {"name": "Dispatch", "skill_id": "topic20", "version": "old-version"},
        ]},
        {"role": "user", "content": "Add padding."},
    ]})
    service = TrialService(WorkflowDecisionOutput=[decisions(
        flow("edit", "topic20", "Ship", step("Use padding.", "m2", "m1", "E1.1")),
    )])

    async def exercise(config):
        async with ModelRuntime(config) as runtime:
            return await decide(batch, library, runtime, mode="workflow")

    with local_openai_server(service) as (url, _):
        result = asyncio.run(exercise(config_with_urls(tmp_path, url)))
    payload, = service.payloads["WorkflowDecisionOutput"]
    assert result.retrieved_skills[0].skill_id == "topic19"
    assert payload["sessions"][0]["events"][1]["selected_skills"][0]["version"] == "old-version"
    assert payload["skills"][-1]["skill_id"] == "topic20"
    assert payload["skills"][-1]["version"] == result.decisions[0].target_skill_version == "v1"
