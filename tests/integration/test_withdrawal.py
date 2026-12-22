"""Exercise linked withdrawals and new learning through learn and immutable library snapshots."""

import asyncio

import pytest

from dreamskill import VerificationConfig, init, learn, read_library, read_repair_stats, read_run
from tests.integration.learning_cases import LearningService, create, draft, edit, review, selection
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


NAMES = ["Reports", "Presentations", "Reference lists", "Unrelated notes"]


def seed(tmp_path, config, names):
    paths = {}
    for index, name in enumerate(names):
        path = tmp_path / f"seed{index}.md"
        rule = "Use footnotes." if name in NAMES[:3] else "Keep action items."
        path.write_text(f"---\nname: {name}\ndescription: Guidance for {name}\n---\n## Format\n- {rule}\n")
        paths[f"s{index}"] = path
    return init(config, skill_files=paths)


def withdrawal(name, retire=False):
    return dict(name=name, requirement="Remove footnotes.", retire=retire)


@pytest.mark.parametrize("invalid", ["m0", "edit:Reports"])
def test_withdrawal_repair_lists_only_the_edit_names(tmp_path, monkeypatch, invalid):
    monkeypatch.setenv("VERIFY_KEY", "local-test")
    service = LearningService(edit("Reports"), edit("Slides"))
    audits = []

    def handler(request):
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if schema != "WithdrawalAudit":
            return service(request)
        audits.append(request.body["messages"])
        finding = withdrawal("Reports") | {"source_names": ["Reports"]}
        if len(audits) == 1:
            finding["source_names"] = [invalid]
        return JsonResponse(chat_completion({"withdrawals": [finding]}))

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url).model_copy(update={"verification": VerificationConfig(enabled=False)})
        seed(tmp_path, config, ["Reports", "Slides", "Unrelated notes"])
        run = asyncio.run(learn(config, conversations={"messages": [
            {"role": "user", "content": "Drop the footnotes from my reports. Give a short takeaway."},
        ]}))
    assert len(audits) == 2 and run.status == "completed"
    feedback = audits[1][-1]["content"]
    assert "source_names" in feedback and '["Reports", "Slides"]' in feedback and "Unrelated notes" not in feedback
    assert run.residual_audit.withdrawals[0].source_names == ["Reports"]


@pytest.mark.parametrize("resolved", [True, False])
def test_single_edit_audit_uses_unique_source_and_never_accepts_an_unconfirmed_target(tmp_path, monkeypatch, resolved):
    monkeypatch.setenv("VERIFY_KEY", "local-test")
    service = LearningService(edit("Reports"))
    targets = iter(["Missing", "Presentations", "Missing", "Reports" if resolved else "Missing"])

    def handler(request):
        schema = request.body["response_format"]["json_schema"]
        if schema["name"] != "SingleEditAudit":
            return service(request)
        assert "source_names" not in str(schema)
        return JsonResponse(chat_completion({"withdrawals": [withdrawal(next(targets))]}))

    with local_openai_server(handler) as (url, requests):
        config = config_with_urls(tmp_path, url, max_repair_attempts=3).model_copy(
            update={"verification": VerificationConfig(enabled=False)},
        )
        initial = seed(tmp_path, config, ["Reports", "Presentations"])
        run = asyncio.run(learn(config, conversations={"messages": [
            {"role": "user", "content": "Remove footnotes and start my reports with a short takeaway."},
        ]}))
    assert read_run(run.run_dir) == run
    stats = read_repair_stats(run.run_dir)["decision.audit_withdrawals"]
    assert stats["repaired" if resolved else "exhausted"] == sum(stats.values()) == 1
    if resolved:
        assert len(requests) == 6 and run.status == "completed"
        assert run.residual_audit.withdrawals[0].source_names == ["Reports"]
    else:
        assert len(requests) == 5 and run.residual_audit.status == "failed"
        assert read_library(config) == initial


@pytest.mark.parametrize("outcome", ["accepted", "revision_failed", "audit_failed", "direct", "invalid_draft"])
def test_linked_removal_keeps_withdrawn_guidance_inactive_and_independent_work_valid(
    tmp_path, monkeypatch, outcome,
):
    monkeypatch.setenv("VERIFY_KEY", "local-test")
    service = LearningService(
        edit("Reports") | {"requirements": ["Replace footnotes with inline citations."],
                           "reason": "User replaced footnotes with inline citations."},
        create("Planning", ref="m1"),
    )
    events = []
    affected = [withdrawal("Reports"), withdrawal("Presentations"), withdrawal("Reference lists", True)]

    def handler(request):
        kind = request.body["response_format"]["json_schema"]["name"] if "response_format" in request.body else None
        payload = model_input(request.body)
        events.append((kind, payload))
        if kind == "SingleEditAudit":
            assert "source_names" not in str(request.body["response_format"])
            if outcome == "audit_failed":
                return JsonResponse(body={"error": {"message": "Unavailable"}}, status=503)
            output = {"withdrawals": affected}
        elif kind == "CandidateDraft":
            rule = "Cite each source inline." if "previous_draft" in payload else "Give inline citations."
            output = draft() | {"content": f"## References\n- {rule}"}
            if outcome == "invalid_draft" and payload["decision"]["name"] == "Presentations":
                output["content"] = "No headings or bullets."
        elif kind == "SkillReview" and payload["decision"]["name"] == "Presentations" and outcome == "revision_failed":
            output = review() | {"issues": ["Retain the source format required for external presentations."]}
        elif kind == "SelectionReview":
            output = selection([s["skill_id"] for s in payload["skill_catalog"]])
        else:
            return service(request)
        return JsonResponse(body=chat_completion(output, model=request.body["model"]))

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url)
        if outcome in {"direct", "invalid_draft"}:
            config = config.model_copy(update={
                "decision_mode": "joint_history", "verification": VerificationConfig(enabled=False),
            })
        original = seed(tmp_path, config, NAMES)
        run = asyncio.run(learn(config, conversations={"messages": [
            {"role": "user", "content": "Stop using footnotes. Use inline citations for reports."},
            {"role": "user", "content": "Open planning memos with a quick takeaway."},
        ]}))
    assert read_run(run.run_dir) == run
    assert read_library(config, snapshot_id=original.snapshot.snapshot_id) == original
    current = read_library(config)
    assert run.published and current.snapshot.parent_snapshot_id == original.snapshot.snapshot_id
    assert current.snapshot.skills["s3"] == "v1"
    assert "planning" in current.snapshot.skills
    assert [e[0] for e in events].count("SingleEditAudit") == 1
    if outcome == "audit_failed":
        assert run.status == "completed_with_errors" and run.residual_audit.status == "failed"
        assert run.items[0].status == "failed"
        assert current.snapshot.skills.items() >= original.snapshot.skills.items()
        assert all(p["decision"]["name"] == "Planning" for kind, p in events if kind == "CandidateDraft")
        return
    assert run.status == ("completed_with_errors" if outcome == "invalid_draft" else "completed")
    assert "s2" not in current.snapshot.skills
    primary, planning, cleanup, retired = run.items
    assert planning.status == "adopted" and planning.group_id is None
    assert primary.group_id == cleanup.group_id == retired.group_id
    assert cleanup.is_cleanup and cleanup.source_decision_ids == [primary.decision_id]
    assert not retired.rounds and retired.final_version is None
    if not config.verification.enabled:
        assert run.episodes_changed
        assert [kind for kind, _ in events] == ["DecisionOutput", "SingleEditAudit"] + [
            "CandidateDraft"
        ] * (4 if outcome == "invalid_draft" else 3)
        first, = primary.rounds
        assert first.passed is None and first.candidate.parent_version == "v1"
        assert "-## Format" in first.candidate.change_summary and "+## References" in first.candidate.change_summary
    if outcome in {"accepted", "direct"}:
        assert all(i.status == "adopted" for i in run.items)
        assert all("footnotes" not in skill.content for skill in current.skills)
        assert current.snapshot.history["s1"][0].evidence_refs == ["m0"]
    else:
        if outcome == "invalid_draft":
            failed, = cleanup.rounds
            assert failed.passed is None and failed.candidate is None and failed.error.kind == "repair_exhausted"
            assert cleanup.status == "failed" and primary.status == retired.status == "kept"
        else:
            assert len(cleanup.rounds) == 2
        assert all(i.deactivated for i in (primary, cleanup, retired))
        assert set(current.snapshot.skills) == {"s3", "planning"}
    assert current.snapshot.history["planning"][0].evidence_refs == ["m1"]


def test_blank_skip_changes_neither_history_nor_pointer(tmp_path, monkeypatch):
    from tests.integration.learning_cases import skip

    monkeypatch.setenv("VERIFY_KEY", "local-test")
    service = LearningService(skip())
    with local_openai_server(service) as (url, _):
        config = config_with_urls(tmp_path, url)
        original = seed(tmp_path, config, NAMES)
        run = asyncio.run(learn(config, conversations={"messages": [{"role": "user", "content": "Thanks."}]}))
    assert [kind for kind, _ in service.requests] == ["DecisionOutput"]
    assert not run.published and read_library(config) == original and run.skipped_count == 1
