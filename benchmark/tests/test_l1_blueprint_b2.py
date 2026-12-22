import asyncio
import json
from copy import deepcopy

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint import run_b2_all, run_b2_workflow
from benchmark.l1_synthesis.blueprint.b2_final import (
    B2RevisionRequired,
    _validate_b2_audit,
    build_workflow_markdown_input,
)
from benchmark.l1_synthesis.blueprint.b2_probe import _resolve_probe_client
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.blueprint.pipeline import stage_workflows
from benchmark.l1_synthesis.blueprint.prompts import AUDIT_B2_WORKFLOW, EDIT_B2_WORKFLOW, WORKFLOW_FINAL
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_fixtures import A, B, OfflineClient, _b1, _final, _b2_audit


def test_b2_workflow_markdown_includes_sibling_workflows_only_when_present():
    single = _b1()
    single_md = build_workflow_markdown_input(single, single["workflows"][0])
    assert "## Other Workflows for This User" not in single_md

    multi = deepcopy(single)
    multi["workflows"].append(dict(
        workflow_id="W2", name="Budget review", deliverable="Cost breakdown",
        typical_matters=["Quarterly forecast"], session_refs=[], preferences=[],
    ))
    multi_md = build_workflow_markdown_input(multi, multi["workflows"][0])
    assert "## Other Workflows for This User\n- Budget review: Cost breakdown" in multi_md
    assert multi_md.index("## Target Workflow") < multi_md.index("## Other Workflows for This User") < multi_md.index("## Seed Preferences")
    other_block = multi_md.split("## Other Workflows for This User\n")[1].split("\n\n")[0]
    assert "Venue selection" not in other_block


def test_b2_enriches_preferences_and_queries_and_reloads_checkpoint(tmp_path):
    value = _final()
    b1 = _b1()
    workflow = b1["workflows"][0]
    audit = _b2_audit()
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [value], AUDIT_B2_WORKFLOW: [audit]})
    final = asyncio.run(run_b2_workflow(client, b1, workflow))
    assert "## Seed Preferences\n- [P1]" in client.calls[0][1]
    assert final == json.loads((tmp_path / "b2_W1.json").read_text()) == dict(
        workflow_id="W1", dimensions=[
            dict(pref, dimension_id=dim_id, index=i)
            for i, (pref, dim_id) in enumerate(zip(value["preferences"], (A, B), strict=True), 1)
        ], queries=value["queries"],
    )
    trace_path = tmp_path / "b2_W1_audit.json"
    saved_trace = json.loads(trace_path.read_text())
    assert saved_trace["audit_prompt_digest"] and saved_trace == dict(
        rounds=[dict(candidate=value, audit=audit)], audit_passed=True, pending=None, edits_used=0, previous=None,
        audit_prompt_digest=saved_trace["audit_prompt_digest"], empirical_feedback=None,
    )
    trace_path.write_text(json.dumps(dict(rounds=[dict(candidate=value, audit=audit)], audit_passed=True, empirical_feedback=None)))
    stale_reviewer = OfflineClient(tmp_path, {WORKFLOW_FINAL: [value], AUDIT_B2_WORKFLOW: [audit]})
    assert asyncio.run(run_b2_workflow(stale_reviewer, b1, workflow)) == final
    assert [prompt for prompt, _ in stale_reviewer.calls] == [WORKFLOW_FINAL, AUDIT_B2_WORKFLOW]
    trace_path.unlink()
    reviewer = OfflineClient(tmp_path, {WORKFLOW_FINAL: [value], AUDIT_B2_WORKFLOW: [audit]})
    assert asyncio.run(run_b2_workflow(reviewer, b1, workflow)) == final
    assert [prompt for prompt, _ in reviewer.calls] == [WORKFLOW_FINAL, AUDIT_B2_WORKFLOW]


def test_b2_revises_candidate_and_reaudits_remaining_dimensions(tmp_path):
    b1 = _b1()
    workflow = b1["workflows"][0]
    previous, revised = _final(), _final()
    previous["preferences"].append(dict(
        earlier_prefer=None, scope="Choosing a venue", prefer="Repeat the single recommendation at the end.",
    ))
    for query in previous["queries"]:
        query["triggered_preferences"].append(dict(index=3, reason="The recommendation is repeated."))
    revise, passed = _b2_audit(3, drop_last=True), _b2_audit()
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [previous], EDIT_B2_WORKFLOW: [dict(record=revised, summary="Merged duplicate.")],
    })
    auditor = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [revise, passed]})

    final = asyncio.run(run_b2_workflow(client, b1, workflow, audit_client=auditor))
    revision_input = client.calls[1][1]
    assert f"## Previous Candidate\n```json\n{json.dumps(previous, indent=2)}" in revision_input
    assert f"## Revision Instructions\n{revise['revision_instructions']}" in revision_input
    assert [row["dimension_id"] for row in final["dimensions"]] == [A, B]
    assert f"## Current Workflow Candidate\n```json\n{json.dumps(revised, indent=2)}" in auditor.calls[1][1]
    assert "## Previous Audit" not in auditor.calls[0][1]
    prior, changes = auditor.calls[1][1].split("## Previous Audit\n")[1].split("## Actual Changes\n")
    changes = changes.split("## Current Workflow Candidate\n")[0]
    assert json.loads(prior.split("```json\n")[1].split("```")[0]) == [revise]
    assert '-    "prefer": "Repeat the single recommendation at the end."' in changes
    assert '-        "index": 3' in changes
    trace = json.loads((tmp_path / "b2_W1_audit.json").read_text())
    assert trace["audit_passed"] and trace["rounds"] == [
        dict(candidate=previous, audit=revise),
        dict(candidate=revised, audit=passed, summary="Merged duplicate.", unified_diff=changes.rstrip()),
    ]


@pytest.mark.parametrize("passes", [True, False])
def test_targeted_b2_edit_gets_one_full_review_even_across_restart(tmp_path, passes):
    b1 = _b1()
    workflow = b1["workflows"][0]
    draft = _final()
    draft["preferences"].append(dict(scope="Choosing a hall", prefer="Restate the venue.", earlier_prefer=None))
    for query in draft["queries"]:
        query["triggered_preferences"].append(dict(index=3, reason="Recommends a venue."))
    revise = _b2_audit(3, drop_last=True)
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], AUDIT_B2_WORKFLOW: [revise] * 4 + ["{"],
        EDIT_B2_WORKFLOW: [dict(unresolved="The restatement is meaningful.")] * 3
        + [dict(record=_final(), summary="Removed the redundant rule.")],
    })
    with pytest.raises(UnverifiedAudit, match="audit unverified"):
        asyncio.run(run_b2_workflow(client, b1, workflow, max_validation_retries=0))
    edits = [text for prompt, text in client.calls if prompt == EDIT_B2_WORKFLOW]
    reviews = [text for prompt, text in client.calls if prompt == AUDIT_B2_WORKFLOW]
    for i, text in enumerate(edits):
        assert f"Regular edits remaining: {3-i}." in text and f"Regular edits remaining: {3-i}." in reviews[i]
    assert "one final targeted edit" in edits[-1] and "No edits remain" in reviews[-1]
    path = tmp_path / "b2_W1_audit.json"
    pending = read_json(path)
    assert pending["edits_used"] == 3 and pending["pending"]["candidate"] == _final()
    verdict = _b2_audit() if passes else dict(_b2_audit(), decision="revise", query_findings=["Missing capacity."],
                                            revision_instructions="Supply the capacity.")
    resumed = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [verdict]})
    for reviewer in [resumed, OfflineClient(tmp_path)]:
        if passes:
            result = asyncio.run(run_b2_workflow(reviewer, b1, workflow))
            assert result == read_json(tmp_path / "b2_W1.json") and len(result["dimensions"]) == 2
        else:
            with pytest.raises(B2RevisionRequired):
                asyncio.run(run_b2_workflow(reviewer, b1, workflow))
            assert not (tmp_path / "b2_W1.json").exists()
    assert resumed.calls == [(AUDIT_B2_WORKFLOW, reviews[-1])]
    receipt = read_json(path)
    assert receipt["edits_used"] == 4 and receipt["audit_passed"] is passes
    assert receipt["rounds"][-1]["audit"] == verdict


@pytest.mark.parametrize(("changes", "error"), [
    (dict(coherence_ok=False), "pass requires clean findings"),
    (dict(revision_instructions="Change the scope."), "pass requires clean findings"),
    (dict(decision="revise", revision_instructions="Change the scope."), "revise requires at least one issue"),
    (dict(dimension_findings=list(reversed(_b2_audit()["dimension_findings"]))), "matching index"),
])
def test_b2_audit_rejects_inconsistent_decisions_or_findings(changes, error):
    with pytest.raises(ValueError, match=error):
        _validate_b2_audit(dict(_b2_audit(), **changes), _final())


def test_b2_force_rebuild_sends_empirical_feedback_to_generator_and_auditor(tmp_path):
    b1 = _b1(seed=False)
    workflow = b1["workflows"][0]
    revised = _final()
    revised["preferences"][0]["prefer"] = "Commit to the venue with the most flexible load-in window."
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit(), _b2_audit()],
                                       EDIT_B2_WORKFLOW: [dict(record=revised, summary="Prioritize load-in flexibility.")]})
    initial = asyncio.run(run_b2_all(client, b1, max_audit_revisions=0))[0]
    feedback = "Blind responses already prioritized setup failure risk."
    rebuilt = asyncio.run(run_b2_workflow(client, b1, workflow,
                                         empirical_feedback=feedback, force=True, previous=initial))
    assert rebuilt != initial and rebuilt == json.loads((tmp_path / "b2_W1.json").read_text())
    assert [prompt for prompt, _ in client.calls] == [
        WORKFLOW_FINAL, AUDIT_B2_WORKFLOW, EDIT_B2_WORKFLOW, AUDIT_B2_WORKFLOW,
    ]
    assert "## Previous Candidate\n" in client.calls[2][1]
    for _, markdown in client.calls[2:]:
        assert f"## Empirical Feedback\n{feedback}" in markdown
    assert json.loads((tmp_path / "b2_W1_audit.json").read_text())["empirical_feedback"] == feedback


@pytest.mark.parametrize(("change", "error"), [
    (lambda value: value["preferences"].pop(0), "two preferences"),
    (lambda value: value["preferences"][1].update(prefer=value["preferences"][0]["prefer"]), "duplicate prefer"),
    (lambda value: (
        value["queries"].pop(), value["queries"][0]["triggered_preferences"].pop(1),
    ), r"cover every preference; missing \[2\]"),
    (lambda value: (
        value["queries"][0]["triggered_preferences"].pop(0), value["queries"][1]["triggered_preferences"].pop(1),
    ), "multi-preference bundle"),
    (lambda value: (
        value["preferences"].append(dict(
            earlier_prefer=None, scope="Listing audio specs", prefer="Separate day-of power requirements",
        )),
        value["queries"][1].update(triggered_preferences=[dict(index=3, reason="Lists power specs.")]),
    ), "multi-preference bundle"),
    (lambda value: (
        value["preferences"].extend([
            dict(earlier_prefer=None, scope="Listing audio specs", prefer="Separate day-of power requirements"),
            dict(earlier_prefer=None, scope="Listing load-in doors", prefer="Name dock clearance before stage plot"),
        ]),
        value["queries"].append(dict(
            query="Check dock and power constraints for Saturday's warehouse setup.",
            triggered_preferences=[
                dict(index=3, reason="Lists power specs."),
                dict(index=4, reason="Lists load-in doors."),
            ],
        )),
    ), "at least 3 preferences"),
    (lambda value: value["queries"].pop(), r"under-tested \[1, 2\]"),
    (lambda value: value["queries"][1]["triggered_preferences"].pop(1), r"under-tested \[2\]"),
])
def test_b2_rejects_invalid_preferences_or_query_coverage(tmp_path, change, error):
    value = _final()
    change(value)
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [value], AUDIT_B2_WORKFLOW: [_b2_audit(len(value["preferences"]))]})
    b1 = _b1()
    with pytest.raises(UnverifiedAudit, match=error):
        asyncio.run(run_b2_workflow(client, b1, b1["workflows"][0], max_validation_retries=0))


def test_b2_accepts_overlapping_four_preference_bundles_covering_each_twice(tmp_path):
    value = _final()
    value["preferences"].extend([
        dict(earlier_prefer=None, scope="Listing audio specs", prefer="Separate day-of power requirements"),
        dict(earlier_prefer=None, scope="Listing load-in doors", prefer="Name dock clearance before stage plot"),
    ])
    value["queries"] = [
        dict(query="Plan Friday hall setup with lighting, venue, and power constraints.", triggered_preferences=[
            dict(index=1, reason="Venue choice."), dict(index=2, reason="Lighting."), dict(index=3, reason="Power."),
        ]),
        dict(query="Plan Saturday warehouse show with lighting, venue, and dock clearance.", triggered_preferences=[
            dict(index=1, reason="Venue choice."), dict(index=2, reason="Lighting."), dict(index=4, reason="Dock."),
        ]),
        dict(query="Check power circuits and dock clearance for Sunday load-in.", triggered_preferences=[
            dict(index=3, reason="Power."), dict(index=4, reason="Dock."),
        ]),
    ]
    b1 = _b1()
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [value], AUDIT_B2_WORKFLOW: [_b2_audit(4)]})
    result = asyncio.run(run_b2_workflow(client, b1, b1["workflows"][0], max_validation_retries=0))
    assert [len(row["triggered_preferences"]) for row in result["queries"]] == [3, 3, 2]


@pytest.mark.parametrize("truncated", [False, True])
def test_b2_live_probe_caches_unchanged_queries_and_invalidates_unprobed_checkpoint(tmp_path, truncated):
    class FakeProbeClient:
        def __init__(self):
            self.calls = []

        async def ask_text(self, label, system_prompt, user_text, *, cache=False):
            assert system_prompt == NOSKILL_TURN1_SYSTEM_PROMPT and cache is False
            self.calls.append((label, user_text))
            return f"Zero-history reply for: {user_text}"

    b1 = _b1()
    workflow = b1["workflows"][0]
    first = _final()
    first_query = first["queries"][0]["query"]
    second_query = first["queries"][1]["query"]
    revised = deepcopy(first)
    revised_second_query = second_query.replace("weekend", "weekday")
    revised["queries"][0]["query"] = f"  {first_query}  "
    revised["queries"][1]["query"] = revised_second_query
    revise_audit = _b2_audit()
    revise_audit.update(
        decision="revise",
        query_findings=["Query 2: the day of the event changed."],
        revision_instructions="Update Query 2 for the new weekday event.",
    )
    pass_audit = _b2_audit()
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [first], EDIT_B2_WORKFLOW: [dict(record=revised, summary="Changed day.")]})
    auditor = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [revise_audit, pass_audit]})
    prober = FakeProbeClient()

    final = asyncio.run(run_b2_workflow(client, b1, workflow, audit_client=auditor, probe_client=prober))
    assert final["queries"][1]["query"] == revised_second_query
    assert prober.calls == [
        ("b2-W1-r1-q1-probe", first_query),
        ("b2-W1-r1-q2-probe", second_query),
        ("b2-W1-r2-q2-probe", revised_second_query),
    ]

    for audit_call, query in zip(auditor.calls, (second_query, revised_second_query), strict=True):
        audit_md = audit_call[1]
        assert audit_md.index("## Current Workflow Candidate\n") < audit_md.index(
            "## Current Observed Zero-History Assistant Replies\n"
        )
        assert f"Zero-history reply for: {first_query}" in audit_md
        assert f"Zero-history reply for: {query}" in audit_md

    revision_md = client.calls[1][1]
    assert (
        revision_md.index("## Previous Candidate\n")
        < revision_md.index("## Observed Zero-History Replies on Previous Candidate\n")
        < revision_md.index("## Revision Instructions\n")
    )
    assert f"Zero-history reply for: {first_query}" in revision_md
    assert f"Zero-history reply for: {second_query}" in revision_md

    audit_path = tmp_path / "b2_W1_audit.json"
    saved_audit = json.loads(audit_path.read_text())
    assert saved_audit["audit_passed"] is True
    assert len(saved_audit["rounds"]) == 2
    assert saved_audit["rounds"][1]["probe_replies"] == [
        f"Zero-history reply for: {first_query}",
        f"Zero-history reply for: {revised_second_query}",
    ]

    cached_prober = FakeProbeClient()
    reloaded = asyncio.run(run_b2_all(
        OfflineClient(tmp_path), b1, audit_client=OfflineClient(tmp_path), probe_client=cached_prober,
    ))[0]
    assert reloaded == final and cached_prober.calls == []

    if truncated:
        saved_audit["rounds"][-1]["probe_replies"].pop()
    else:
        del saved_audit["rounds"][-1]["probe_replies"]
    audit_path.write_text(json.dumps(saved_audit))
    reaudit_client = OfflineClient(tmp_path)
    reaudit_auditor = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [pass_audit]})
    reaudit_prober = FakeProbeClient()
    rechecked = asyncio.run(run_b2_workflow(
        reaudit_client, b1, workflow, audit_client=reaudit_auditor, probe_client=reaudit_prober,
    ))
    assert rechecked == final
    assert reaudit_client.calls == []
    assert len(reaudit_auditor.calls) == 1
    assert reaudit_prober.calls == [("b2-W1-r3-q2-probe", revised_second_query)]
    assert len(json.loads(audit_path.read_text())["rounds"][-1]["probe_replies"]) == 2


def test_stage_workflows_forwards_live_transport_to_low_effort_probe_client(tmp_path):
    fake_api = object()
    limit = asyncio.Semaphore(4)
    live_client = Client(
        tmp_path / "live", model="probe-test-model", reasoning_effort="high",
        stream=False, max_tokens=2048, api=fake_api, limit=limit,
    )
    with stage_workflows(live_client) as staged:
        assert staged.api is fake_api
        assert staged.model == "probe-test-model"
        assert staged.limit is limit
        assert staged.stream is False
        assert staged.max_tokens == 2048
        prober = _resolve_probe_client(staged, live_client, None)
        assert isinstance(prober, Client)
        assert prober.output == live_client.output / "b2_probe"
        assert prober.model == "probe-test-model"
        assert prober.effort == "low"
        assert prober.use_response_format is False
        assert prober.stream is False
        assert prober.max_tokens == 2048
        assert prober.api is fake_api
        assert prober.limit is limit
        assert _resolve_probe_client(staged, live_client, False) is None

    offline = OfflineClient(tmp_path / "offline")
    with stage_workflows(offline) as offline_staged:
        assert not hasattr(offline_staged, "api")
        assert _resolve_probe_client(offline_staged, None, None) is None
