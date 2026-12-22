"""Joint Decision variants share the original wire format and isolate retrieved evidence."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from dreamskill import AppConfig, LearningRunError, VerificationConfig, build_learning_batch, init, learn, read_library, read_run, use
from dreamskill.episodes import recall_episodes
from dreamskill.prompts.decision import DECISION_PROMPT, JOINT_HISTORY_COMPARE, JOINT_HISTORY_NOTES
from dreamskill.runtime import CallArchiveError
from dreamskill.storage.runs import read_call
from tests.integration.learning_cases import LearningService, create, decisions, draft, edit, selection, skip
from tests.integration.verification_cases import TrialService, config_with_urls, seed_library
from tests.runtime.local_openai import local_openai_server
from tests.runtime.material import model_input


MODES = ("joint_history", "joint_history_compare")


def source(key, text, ref="m0"):
    return {"conversation_id": key, "messages": [{"message_id": ref, "role": "user", "content": text}]}


def submit(config, conversations, *, library="personal"):
    result = asyncio.run(learn(config, conversations=conversations, library_id=library))
    assert read_run(result.run_dir) == result
    return result


@pytest.mark.parametrize("new_name", ["Reports", "  Reports\t"])
def test_direct_learning_needs_only_learner_and_rejects_unchanged_edit(tmp_path, monkeypatch, new_name):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(create(new_name))
    with local_openai_server(service) as (url, _):
        config = AppConfig(
            workspace=tmp_path, decision_mode="joint_history", verification={"enabled": False},
            roles={"learner": {"base_url": url, "model": "local", "api_key_env": "VERIFY_KEY",
                               "max_repair_attempts": 0}},
        )
        created = submit(config, source("first", "Open reports with a short takeaway."))
        service.changes = [skip("Reports")]
        skipped = submit(config, source("reason", "I read reports on my phone."))
        before = read_library(config)
        assert [(s.skill_id, s.name) for s in before.skills] == [("reports", "Reports")]
        service.changes = [edit("Reports")]
        failed = submit(config, source("edit", "Also include the deadline in reports."))

    assert [kind for kind, _ in service.requests] == [
        "DecisionOutput", "CandidateDraft", "DecisionOutput", "DecisionOutput", "SingleEditAudit", "CandidateDraft",
    ]
    assert skipped.skipped_count == 1 and not skipped.items[0].rounds
    assert skipped.items[0].history_added and skipped.items[0].final_version == created.items[0].final_version
    assert len(before.snapshot.episodes) == len(before.snapshot.history["reports"]) == 2
    assert failed.status == "completed_with_errors" and failed.items[0].error.kind == "invalid_output"
    assert not failed.published and read_library(config) == before


def test_history_adds_only_recalled_episodes_and_the_comparison_instruction(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(skip())
    original = source("old", "Draft weekly reports.")
    original["messages"].extend([
        {"role": "assistant", "content": "I opened with a short takeaway.", "tool_activity": [{
            "call_id": "test", "name": "preview", "arguments": {}, "is_error": False, "output": "TOOL_ONLY",
        }]},
        {"role": "user", "content": "That's right."},
    ])
    current = source("now", "Weekly reports", ref="E1.1")
    current["messages"].append({
        "role": "assistant", "content": "Draft delivered.", "message_id": "withdraw:E1.2",
        "candidate_skills": [{"name": "Hidden", "skill_id": "private", "version": "v0"}], "selected_skills": [],
    })
    current["feedback"] = [{"feedback_id": "f", "content": "Thanks!"}]
    current["task_results"] = [{"content": "Saved."}]
    miss = source("miss", "Railroads")
    calls = {}
    with local_openai_server(service) as (url, requests):
        for mode in ("default", "joint", *MODES):
            base = config_with_urls(tmp_path / mode, url)
            config = base if mode == "default" else AppConfig.model_validate(
                base.model_dump(exclude_unset=True) | {"decision_mode": mode}
            )
            first = submit(config, original)
            repeated = submit(config, original)
            submit(config, miss)
            submit(config, current)
            calls[mode] = [r.body for r in requests[-4:]]
            assert first.published == first.episodes_changed == (mode in MODES)
            assert not repeated.published and repeated.final_snapshot_id == first.final_snapshot_id
            assert not read_library(config).skills and first.adopted_count == 0

    assert len(requests) == 16
    assert calls["default"] == calls["joint"]
    base = calls["joint"][-1]
    payload = model_input(base)
    assert payload["user_evidence"] == {"E1.1": "Weekly reports", "f": "Thanks!"}
    assert payload["task_results"][0]["content"] == "Saved."
    assert payload["sessions"][0]["messages"][-1]["selected_skills"] == []
    schema = base["response_format"]["json_schema"]
    assert schema["name"] == "DecisionOutput"
    assert list(schema["schema"]["$defs"]["Decision"]["properties"]) == list(skip())
    for mode in MODES:
        assert calls[mode][:-1] == calls["joint"][:-1]
        actual = calls[mode][-1]
        user = model_input(actual)
        assert user.pop("episodes") == {
            "_E1.1": "user: Draft weekly reports.",
            "_E1.2": "assistant: I opened with a short takeaway.\nuser: That's right.",
        }
        assert user == payload and "Hidden" not in str(user)
        notes = JOINT_HISTORY_NOTES + (JOINT_HISTORY_COMPARE if mode == MODES[1] else "")
        system = base["messages"][0]
        assert actual["messages"][0] == system | {
            "content": system["content"].replace(DECISION_PROMPT, DECISION_PROMPT + notes, 1),
        }
        assert actual | {"messages": base["messages"]} == base


@pytest.mark.parametrize("mode", MODES)
def test_cited_excerpts_follow_only_their_own_candidate_and_stay_out_of_use(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(skip())
    history = [source("jan", "Reports JAN_CHOICE"), source("feb", "Reports FEB_CHOICE")]
    current = [source("mar", "Reports MAR_REQUEST", "mar"), source("apr", "Reports APR_REQUEST", "apr")]
    first = create("March", "mar") | {"evidence_refs": ["E1.1", "mar"]}
    second = create("April", "apr")
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": mode})
        submit(config, history)
        service.changes = [first, second]
        recorded = submit(config, current)
        answer = asyncio.run(use(config, request="Reports for an upcoming meeting."))

    assert recorded.adopted_count == 2 and answer.status == "completed"
    assert read_call(recorded.run_dir / "calls/decide.json").result == decisions(first, second)
    assert recorded.decisions[0].evidence_refs == ["mar"] and recorded.decisions[0].episode_refs == ["E1.1"]
    assert recorded.recognized_requirements[0].context_refs == ["E1.1"]
    assert recorded.recognized_requirements[0].evidence_refs[0].message_id == "mar"
    assert all(not d.workflows for d in recorded.decisions)
    assert read_library(config).snapshot.history["march"][0].evidence_refs == ["mar"]
    assert len(requests) == len(service.requests) == recorded.usage.calls + answer.usage.calls + 1
    assert set(service.requests[1][1]["episodes"]) == {"E1.1", "E2.1"}
    checked = set()
    for kind, payload in service.requests[2:]:
        assert "FEB_CHOICE" not in str(payload)
        if kind in {"CandidateDraft", "SkillReview", "ValidationTaskOutput"}:
            topic = payload["decision"]["name"]
            checked.add((topic, kind))
            assert set(payload["decision"]) == set(first)
            assert len(payload["sessions"]) == 1
            if topic == "March":
                assert payload["episodes"] == {"E1.1": "user: Reports JAN_CHOICE"}
                assert "APR_REQUEST" not in str(payload)
            else:
                assert "episodes" not in payload and "MAR_REQUEST" not in str(payload)
        else:
            assert "episodes" not in payload and "JAN_CHOICE" not in str(payload)
            assert not {"history", "sessions", "decision"}.intersection(payload)
    assert len(checked) == 6


def test_skipped_unassigned_retraction_and_an_independent_action_share_one_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(skip())
    old = source("old", "Reports need purple headings.")
    correction = source("correction", "Forget my earlier color for reports.", "withdraw")
    other = source("new", "Use short takeaways in memos.", "new")
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "joint_history_compare"})
        saved = submit(config, old)
        service.changes = [skip() | {"evidence_refs": ["withdraw", "withdraw:E1.1"]}, create("Memos", "new")]
        result = submit(config, [correction, other])
        service.changes = [skip()]
        repeated = submit(config, old)
        submit(config, source("followup", "Reports and headings"))
    assert result.adopted_count == result.skipped_count == 1 and result.episodes_changed
    assert result.decisions[0].episode_refs == ["withdraw:E1.1"] and not result.decisions[0].requirements
    assert "purple" not in str(next(p for k, p in service.requests if k == "CandidateDraft"))
    assert not repeated.published
    assert "purple" not in str(service.requests[-1]) and "Forget my earlier color" in str(service.requests[-1])
    assert read_library(config).snapshot.episodes[0].turns == [None]
    assert "purple" in str(read_library(config, snapshot_id=saved.final_snapshot_id).snapshot.episodes)


def test_repairs_only_accept_supplied_episodes_with_current_user_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    bad = [
        decisions(create("Reports", "E1.1")),
        decisions(create("Reports") | {"evidence_refs": ["E1.1", "reply"]}),
        decisions(create("Reports") | {"evidence_refs": ["m0", "E8.1"]}),
        decisions(create("Reports") | {"evidence_refs": ["m0", "E1.1", "withdraw:E1.1"]}),
        decisions(create("Reports") | {"evidence_refs": ["m0", "E1.1"]},
                  skip() | {"evidence_refs": ["m0", "withdraw:E1.1"]}),
        decisions(skip() | {"evidence_refs": ["m0", "withdraw:E8.1"]}),
    ]
    service = TrialService(DecisionOutput=[decisions(skip()), *bad, decisions(skip())])
    current = source("new", "Weekly reports")
    current["messages"].append({"role": "assistant", "message_id": "reply", "content": "I like dates."})
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url, max_repair_attempts=len(bad)).model_copy(
            update={"decision_mode": "joint_history"},
        )
        submit(config, source("old", "Weekly reports need dates."))
        result = submit(config, current)
    assert len(requests) == len(bad) + 2
    assert result.usage.calls == len(bad) + 1 and result.skipped_count == 1
    assert not read_library(config).skills
    assert read_library(config).snapshot.episodes[0].turns[0] is not None


@pytest.mark.parametrize("mode", ["joint", *MODES])
def test_retraction_without_a_retrieved_episode_fails_before_settlement(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(skip() | {"evidence_refs": ["m0", "withdraw:E1.1"]})
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": mode})
        initial = init(config)
        with pytest.raises(LearningRunError) as exc:
            submit(config, source("test", "Forget my previous preference."))
    assert len(requests) == 1 and exc.value.stage == "decision"
    assert read_library(config) == initial


def test_kept_observation_and_new_history_survive_a_repeated_source_in_a_mixed_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    old = source("old", "Reports use blue headings.", "old")
    repeated = skip("Weekly Reports", "old") | {"reason": "Blue headings."}
    other = source("new", "Dates in meeting notes.", "new")
    fresh = skip("Meeting Notes", "new") | {"reason": "Print dates."}
    service = TrialService(
        DecisionOutput=[
            decisions(repeated), decisions(repeated, fresh), decisions(create("Design")),
            decisions(skip()), decisions(skip()),
        ],
        SkillReview=[{"issues": [], "no_learning_reason": "Uncertain scope."}],
        CandidateDraft=[draft()],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "joint_history"})
        seed_library(tmp_path, config)
        initial = submit(config, old, library="work")
        mixed = submit(config, [old, other], library="work")
        rejected = submit(config, source("kept", "Reports can have diagrams."), library="work")
        query = source("query", "Reports")
        submit(config, query, library="work")
        submit(config, query)

    assert [item.history_added for item in mixed.items] == [False, True]
    assert rejected.kept_count == 1 and rejected.published and rejected.episodes_changed
    before = read_library(config, library_id="work", snapshot_id=initial.final_snapshot_id)
    after = read_library(config, library_id="work", snapshot_id=rejected.final_snapshot_id)
    assert len(after.snapshot.episodes) == 3
    assert [item.run_id for item in after.snapshot.history["reports"]] == [initial.run_id]
    assert [item.run_id for item in after.snapshot.history["notes"]] == [mixed.run_id]
    reviews = service.payloads["DecisionOutput"]
    assert "episodes" not in reviews[1] and "episodes" not in reviews[-1]
    assert "diagrams" in str(reviews[-2]["episodes"])
    assert "diagrams" not in str(recall_episodes(build_learning_batch(query), before))
    assert before.skills == after.skills


def test_audited_edit_preserves_direct_citations_and_excludes_them_from_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    old = source("old", "Reports use purple headings.", "color")
    kept = source("kept", "Reports need visible dates.", "date")
    correction = source("edit", "Reports should omit color on headings and keep dates.", "new")
    update = edit("Weekly Reports", "new") | {"evidence_refs": ["new", "withdraw:E1.1", "E2.1"]}
    service = TrialService(
        DecisionOutput=[decisions(skip()), decisions(update), decisions(skip())],
        SingleEditAudit=[{"withdrawals": [
            {"name": name, "requirement": "Remove purple.", "retire": False}
            for name in ("Weekly Reports", "Meeting Notes")
        ]}],
        CandidateDraft=[draft(), draft()],
        SelectionReview=[selection(["reports"]), selection(["notes"])],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "joint_history"})
        seed_library(tmp_path, config)
        submit(config, [old, kept], library="work")
        edited = submit(config, correction, library="work")
        submit(config, source("query", "Reports"), library="work")

    assert edited.adopted_count == 2 and edited.items[-1].is_cleanup
    assert "episodes" not in service.payloads["SingleEditAudit"][0]
    for kind in ("CandidateDraft", "SkillReview", "ValidationTaskOutput"):
        main, cleanup = service.payloads[kind]
        assert main["episodes"] == {"E2.1": "user: Reports need visible dates."}
        assert "episodes" not in cleanup and "visible dates" not in str(cleanup)
    episodes = service.payloads["DecisionOutput"][-1]["episodes"]
    assert "visible dates" in str(episodes) and "purple" not in str(episodes)


def test_archive_failure_preserves_validated_current_and_historical_citations(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    service = LearningService(skip())
    real_replace = os.replace

    def fail_archive(src, dst):
        if Path(dst).name == "decide.json" and json.loads(Path(src).read_text())["status"] == "succeeded":
            raise OSError("Decision storage unavailable")
        return real_replace(src, dst)

    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": "joint_history_compare"})
        submit(config, source("old", "Reports use headings."))
        initial = read_library(config)
        service.changes = [create("Reports") | {"evidence_refs": ["E1.1", "m0"]}]
        monkeypatch.setattr(os, "replace", fail_archive)
        with pytest.raises(LearningRunError) as exc:
            submit(config, source("new", "Reports need headings."))
    assert isinstance(exc.value.__cause__, CallArchiveError)
    assert read_library(config) == initial
    saved = read_run(exc.value.run_dir)
    assert saved.decisions[0].episode_refs == ["E1.1"]
    assert saved.decisions[0].evidence_refs == ["m0"]
    assert saved.recognized_requirements[0].context_refs == ["E1.1"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shared_source", [True, False])
def test_partial_success_tracks_sources_through_replay_and_withdrawal(tmp_path, monkeypatch, mode, shared_source):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    known = source("known", "Dates help sort weekly reports.", "sort")
    failed = source("failed", "Group receipts by shop.", "file")
    if shared_source:
        known["messages"][0]["content"] += " Group receipts by shop."
    batch = known if shared_source else [known, failed]
    observation = skip("Weekly Reports", "sort") | {"reason": "Sort by date."}
    extra = create("Filing", "sort" if shared_source else "file")
    forget = skip() | {"evidence_refs": ["undo", "withdraw:E1.1"]}
    service = TrialService(
        DecisionOutput=[
            decisions(observation, extra), decisions(observation), decisions(forget, create("Other", "other")),
            decisions(skip()),
        ],
        CandidateDraft=[{}, {}],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": mode})
        seed_library(tmp_path, config)
        partial = submit(config, batch, library="work")
        assert partial.status == "completed_with_errors" and partial.items[0].history_added
        assert partial.items[1].status == "failed" and partial.items[1].error.kind == "invalid_output"
        assert partial.episodes_changed and partial.published
        before = read_library(config, library_id="work").snapshot
        episode, = before.episodes
        assert episode.run_id == partial.run_id
        assert episode.source_id == build_learning_batch(known).sessions[0].source.source_id
        assert episode.turns[0].workflows == ["Weekly Reports"] and episode.turns[0].skill_ids == ["reports"]
        assert episode.turns[0].related_evidence == [] and set(before.skills) == {"reports", "notes"}
        replay = submit(config, known, library="work")
        assert not replay.published and not replay.items[0].history_added
        assert "episodes" not in service.payloads["DecisionOutput"][-1]
        assert read_library(config, library_id="work").snapshot == before
        withdrawal = submit(config, [
            source("correction", "Forget the sorting reason for weekly reports.", "undo"),
            source("other", "File a new receipt.", "other"),
        ], library="work")
        assert withdrawal.status == "completed_with_errors" and withdrawal.episodes_changed
        withdrawn = read_library(config, library_id="work").snapshot
        assert len(withdrawn.episodes) == 2 and withdrawn.episodes[0].turns == [None]
        assert "reports" not in withdrawn.history
        submit(config, source("later", "Weekly reports"), library="work")
    before_withdrawal, following = service.payloads["DecisionOutput"][-2:]
    assert before_withdrawal["skills"][0]["history"] == [{"reason": observation["reason"], "evidence_refs": ["sort"]}]
    assert observation["reason"] not in str(following) and "receipts" not in str(following)
    assert following["episodes"] == {"E2.1": "user: Forget the sorting reason for weekly reports."}


@pytest.mark.parametrize("mode", MODES)
def test_failed_edit_cannot_attach_a_prior_observation_to_a_skill(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    proposal = edit("Weekly Reports") | {"evidence_refs": ["m0", "E1.1"]}
    retire = {"name": "Weekly Reports", "retire": True,
              "requirement": "Remove these report instructions."}
    service = TrialService(
        DecisionOutput=[decisions(skip()), decisions(proposal), decisions(edit("Weekly Reports")), decisions(skip())],
        SingleEditAudit=[{"withdrawals": []}, {"withdrawals": [retire]}],
        CandidateDraft=[{}],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": mode})
        seed_library(tmp_path, config)
        submit(config, source("first", "Use diagrams in reports."), library="work")
        initial = read_library(config, library_id="work")
        failed = submit(config, source("second", "Use diagrams in annual reports."), library="work")
        assert failed.failed_count == 1 and not failed.episodes_changed and not failed.published
        assert read_library(config, library_id="work") == initial
        submit(config, source("third", "Forget my weekly reports instructions."), library="work")
        assert "reports" not in read_library(config, library_id="work").snapshot.skills
        submit(config, source("last", "Design diagrams."), library="work")
    assert service.payloads["DecisionOutput"][-1]["episodes"] == {"E1.1": "user: Use diagrams in reports."}


@pytest.mark.parametrize("mode", MODES)
def test_withdrawn_source_cannot_recreate_a_skill_but_new_source_can(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    old = source("old", "Use takeaways in reports.", "old")
    service = LearningService(skip())
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": mode})
        submit(config, old)
        service.changes = [skip() | {"evidence_refs": ["now", "withdraw:E1.1"]}]
        submit(config, source("undo", "Forget takeaways in reports.", "now"))
        before = read_library(config)
        assert before.snapshot.episodes[0].turns == [None]
        service.changes = [create("Reports", "old")]
        with pytest.raises(LearningRunError) as exc:
            submit(config, old)
        assert exc.value.stage == "decision" and read_library(config) == before
        assert [kind for kind, _ in service.requests] == ["DecisionOutput"] * 3
        service.changes = [skip()]
        assert not submit(config, old).published
        service.changes = [create("Reports", "old")]
        renewed = submit(config, old | {"conversation_id": "new"})
        assert renewed.adopted_count == 1 and renewed.items[0].history_added


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("role, raw, position", [("user", "m0", 1), ("feedback", "f", 2)])
def test_withdrawn_workflow_evidence_stays_withdrawn_when_resubmitted_alone(
    tmp_path, monkeypatch, mode, role, raw, position,
):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    old = source("old", "Use takeaways in reports.")
    other = source("other", "Sort receipts by date.")
    if role == "feedback":
        old["messages"][0]["content"] = "Prepare reports."
        old["feedback"] = [{"feedback_id": raw, "content": "Use takeaways in reports."}]
        other["feedback"] = [{"feedback_id": raw, "content": "Group receipts by shop."}]
    qualified = f"s1:{role}:{raw}"
    service = TrialService(
        WorkflowDecisionOutput=[decisions({
            "operation": "skip", "target": None, "workflow": "Reports",
            "guidance": [{"text": "Use takeaways.", "evidence_refs": [qualified], "context_refs": []}],
        })],
        DecisionOutput=[
            decisions(skip() | {"evidence_refs": ["undo", f"withdraw:E1.{position}"]}),
            decisions(create("Weekly Reports", raw)),
        ],
        CandidateDraft=[draft()],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url, max_repair_attempts=0).model_copy(update={"decision_mode": mode})
        submit(config.model_copy(update={"decision_mode": "workflow"}), [old, other])
        assert read_library(config).snapshot.episodes[0].turns[position - 1].evidence_ref == qualified
        submit(config, source("undo", "Forget takeaways in reports.", "undo"))
        before = read_library(config)
        assert before.snapshot.episodes[0].turns[position - 1] is None
        with pytest.raises(LearningRunError) as exc:
            submit(config, old)
        assert exc.value.stage == "decision" and "withdrawn" in exc.value.details.error.message
        assert not exc.value.published and read_library(config) == before
        assert "CandidateDraft" not in service.payloads


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("origin", ["same", "workflow", "feedback_subset"])
def test_appended_user_does_not_shift_withdrawn_feedback_in_mixed_batch(tmp_path, monkeypatch, mode, origin):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    old = source("old", "Prepare reports.", "request")
    old["messages"].append({"role": "assistant", "content": "What layout?"})
    old["feedback"] = [{"feedback_id": "layout", "content": "Reports use colors."}]
    if origin == "feedback_subset":
        old["feedback"].insert(0, {"feedback_id": "size", "content": "Use larger type."})
    more = source("another", "Prepare slides.", "slides")
    more["feedback"] = [{"feedback_id": "layout", "content": "Keep the labels."}]
    accepted = ["request", "new-user", "new-feedback", "s2:feedback:layout"]
    withdraw = f"withdraw:E1.{1 + len(old['feedback'])}"
    service = TrialService(
        WorkflowDecisionOutput=[decisions({
            "operation": "skip", "target": None, "workflow": "Reports",
            "guidance": [{"text": "Use colors.", "evidence_refs": ["layout"], "context_refs": []}],
        })],
        DecisionOutput=[
            *([] if origin == "workflow" else [decisions(skip())]),
            decisions(skip() | {"evidence_refs": ["undo", withdraw]}),
            decisions(create("Weekly Reports", "s1:feedback:layout")),
            decisions(create("Weekly Reports") | {"evidence_refs": accepted}),
        ],
        CandidateDraft=[draft()],
        SelectionReview=[selection(["weekly-reports"])],
    )
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"decision_mode": mode})
        producer = config.model_copy(update={"decision_mode": "workflow"}) if origin == "workflow" else config
        submit(producer, old)
        submit(config, source("undo", "Forget the colors in reports.", "undo"))
        assert "Reports use colors." not in str(read_library(config).snapshot.episodes)
        old["messages"].append({"role": "user", "message_id": "new-user", "content": "Show dates."})
        old["feedback"] = [old["feedback"][-1], {"feedback_id": "new-feedback", "content": "Use larger type."}]
        result = submit(config, [old, more])
    call = read_call(result.run_dir / "calls/decide.json")
    assert len(call.attempts) == 2 and "withdrawn" in call.attempts[1].repair_feedback
    assert result.adopted_count == 1
    assert result.decisions[0].evidence_refs == accepted
    assert service.payloads["CandidateDraft"][0]["decision"]["evidence_refs"] == accepted


def test_short_labels_restore_distinct_sources_and_deduplicate_only_equal_citations(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "local-joint-key")
    user_id, feedback_id = "1" * 32, "2" * 32
    current = {"messages": [
        {"role": "user", "message_id": user_id, "content": "Weekly reports need dates."},
        {"role": "assistant", "message_id": "U1", "content": "Here is a date."},
    ], "feedback": [{"feedback_id": feedback_id, "content": "Yes, show it first."}]}
    service = LearningService(skip())
    with local_openai_server(service) as (url, requests):
        config = config_with_urls(tmp_path, url).model_copy(update={
            "decision_mode": "joint_history", "verification": VerificationConfig(enabled=False),
        })
        submit(config, source("old", "Weekly reports need dates."))
        service.changes = (create("Reports") | {"evidence_refs": ["U2", "U2", "F1", "E1.1", "E1.1"]},)
        result = submit(config, current)
    assert result.adopted_count == 1 and len(requests) == 3
    assert result.decisions[0].evidence_refs == [user_id, feedback_id]
    assert result.decisions[0].episode_refs == ["E1.1"]
