import asyncio
from copy import deepcopy

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import run_b1, run_b2_workflow
from benchmark.l1_synthesis.blueprint.contracts import (
    MAX_AUDIT_REVISIONS, QualityFailure, UnverifiedAudit, validate_b2_workflow,
)
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.blueprint.prompts import (
    AUDIT_B2_WORKFLOW, CLUSTER_WORKFLOWS, EDIT_B2_WORKFLOW, EXTRACT_SEEDS, WORKFLOW_FINAL,
)
from benchmark.tests.l1_blueprint_fixtures import OfflineClient, _b1, _b2_audit, _cluster, _final, _seed, _source


@pytest.mark.parametrize("change", ["user", "assistant", "role", "turn_order", "legacy"])
def test_b1_digest_tracks_cleaned_history_even_when_seed_quote_still_matches(tmp_path, change):
    raw = _source()
    path = tmp_path / "b1_workflows.json"
    responses = {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]}
    original = asyncio.run(run_b1(OfflineClient(tmp_path, responses), raw))
    digest = read_json(path)["source_digest"]
    raw["sessions"] = dict(reversed(raw["sessions"].items()))
    assert asyncio.run(run_b1(OfflineClient(tmp_path), raw)) == original
    turns = raw["sessions"]["work/0"]
    if change == "legacy":
        saved = read_json(path)
        del saved["source_digest"]
        write_json(path, saved)
    elif change == "turn_order":
        turns[1:] = turns[:0:-1]
    elif change == "role":
        turns[1]["role"] = "user"
    else:
        turns[1 if change == "assistant" else 2]["content"] = "The venue is available for setup overnight."
    client = OfflineClient(tmp_path, responses)
    assert asyncio.run(run_b1(client, raw)) == original
    assert [prompt for prompt, _ in client.calls] == [CLUSTER_WORKFLOWS, EXTRACT_SEEDS]
    assert (read_json(path)["source_digest"] == digest) == (change == "legacy")


class Probe:
    def __init__(self):
        self.requests = []

    async def ask_text(self, label, system_prompt, user_text, *, cache):
        assert system_prompt == NOSKILL_TURN1_SYSTEM_PROMPT and not cache
        self.requests.append(user_text)
        return f"Reply {len(self.requests)}"


def run(client, **kwargs):
    b1 = _b1()
    return asyncio.run(run_b2_workflow(client, b1, b1["workflows"][0], **kwargs))


@pytest.mark.parametrize("earlier_status", ["pass", "drop"])
def test_b2_reviews_earlier_on_original_candidate_and_reloads_approved_pair(tmp_path, earlier_status):
    candidate, audit = _final(), _b2_audit()
    old = "Recommend the venue with the longest setup window."
    candidate["preferences"][0]["earlier_prefer"] = old
    audit["dimension_findings"][0]["earlier_status"] = earlier_status
    probe = Probe()
    result = run(OfflineClient(tmp_path, {WORKFLOW_FINAL: [candidate], AUDIT_B2_WORKFLOW: [audit]}), probe_client=probe)
    assert validate_b2_workflow(result) == read_json(tmp_path / "b2_W1.json")
    assert result["dimensions"][0]["earlier_prefer"] == (old if earlier_status == "pass" else None)
    assert [d["prefer"] for d in result["dimensions"]] == [d["prefer"] for d in candidate["preferences"]]
    receipt = read_json(tmp_path / "b2_W1_audit.json")
    assert receipt["audit_passed"] and receipt["edits_used"] == 0
    assert receipt["rounds"][0]["candidate"] == candidate and receipt["rounds"][0]["audit"] == audit
    if earlier_status == "drop":
        assert receipt["cleared_earlier_prefer"] == dict(index=1, earlier_prefer=old)
    resumed = Probe()
    assert run(OfflineClient(tmp_path), probe_client=resumed) == result
    assert not resumed.requests


def test_b2_clean_final_with_only_earlier_drop_must_pass_explicitly(tmp_path):
    candidate, audit = _final(), _b2_audit()
    candidate["preferences"][0]["earlier_prefer"] = "Choose the venue with the longest setup window."
    audit["dimension_findings"][0]["earlier_status"] = "drop"
    wrong = dict(audit, decision="revise", revision_instructions="Drop only the earlier practice.")
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [candidate], AUDIT_B2_WORKFLOW: [wrong]})
    with pytest.raises(UnverifiedAudit, match="revise requires"):
        run(client, max_validation_retries=0)
    assert not (tmp_path / "b2_W1.json").exists()
    assert read_json(tmp_path / "b2_W1_audit.json")["rounds"] == []
    retry = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [audit]})
    assert run(retry)["dimensions"][0]["earlier_prefer"] is None


def test_b2_rejects_passing_dimension_with_hits_even_when_workflow_needs_revision(tmp_path):
    audit = _b2_audit(drop_last=True)
    audit["dimension_findings"][0]["hit_queries"] = [1]
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [audit, _b2_audit()]})
    run(client, max_validation_retries=1)
    assert "hit_queries require revise or drop_or_merge" in client.calls[-1][1]
    assert read_json(tmp_path / "b2_W1_audit.json")["edits_used"] == 0


@pytest.mark.parametrize("change", ["missing", "multiple", "identical", "empty"])
def test_b2_requires_distinct_optional_earlier_on_at_most_one_dimension(tmp_path, change):
    candidate = _final()
    first, second = candidate["preferences"]
    if change == "missing":
        del first["earlier_prefer"]
    elif change == "multiple":
        first["earlier_prefer"] = "Recommend the closest hall."
        second["earlier_prefer"] = "List only the two less costly offers."
    elif change == "identical":
        first["earlier_prefer"] = first["prefer"]
    else:
        first["earlier_prefer"] = " "
    with pytest.raises(UnverifiedAudit, match="earlier_prefer"):
        run(OfflineClient(tmp_path, {WORKFLOW_FINAL: [candidate]}), max_validation_retries=0)


@pytest.mark.parametrize(("old", "status"), [(None, "pass"), (None, "drop"), ("Choose by cost.", "not_applicable")])
def test_b2_rejects_earlier_status_mismatch(tmp_path, old, status):
    candidate, audit = _final(), _b2_audit()
    candidate["preferences"][1]["earlier_prefer"] = old
    audit["dimension_findings"][1]["earlier_status"] = status
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [candidate], AUDIT_B2_WORKFLOW: [audit]})
    with pytest.raises(UnverifiedAudit, match="earlier_status"):
        run(client, max_validation_retries=0)


@pytest.mark.parametrize("hits", [[0], [-1], [4], [1, 1], [3], [True], [1.0], ["1"], [{}], "1", None])
def test_b2_hit_queries_must_be_unique_actual_triggers_even_for_revision(tmp_path, hits):
    candidate, audit = _final(), _b2_audit(drop_last=True)
    candidate["queries"].append(dict(query="Can you choose a venue?", triggered_preferences=[
        dict(index=1, reason="Only a venue choice."),
    ]))
    audit["dimension_findings"][1]["hit_queries"] = hits
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [candidate], AUDIT_B2_WORKFLOW: [audit]})
    with pytest.raises(UnverifiedAudit, match="hit_queries"):
        run(client, max_validation_retries=0)
    assert read_json(tmp_path / "b2_W1_audit.json")["rounds"] == []


@pytest.mark.parametrize("issue", ["hit", "query", "status", "missing_hits", "missing_earlier_status"])
def test_b2_contradictory_pass_needs_a_valid_verdict_without_an_edit(tmp_path, issue):
    audit = _b2_audit()
    finding = audit["dimension_findings"][0]
    if issue == "hit":
        finding["hit_queries"] = [2]
    elif issue == "query":
        audit["query_findings"] = ["Query 1 lacks source facts."]
    elif issue == "status":
        finding["status"] = "drop_or_merge"
    else:
        del finding["hit_queries" if issue == "missing_hits" else "earlier_status"]
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [audit, _b2_audit()]})
    run(client, max_validation_retries=1)
    assert "Validation Feedback" in client.calls[-1][1]
    receipt = read_json(tmp_path / "b2_W1_audit.json")
    assert receipt["edits_used"] == 0 and len(receipt["rounds"]) == 1
    assert receipt["rounds"][0]["audit"] == _b2_audit()


def test_b2_resume_keeps_pending_edit_and_reuses_blind_replies_across_query_reordering(tmp_path):
    draft = _final()
    revised = deepcopy(draft)
    revised["queries"].reverse()
    revised["queries"][0]["query"] = "  " + revised["queries"][0]["query"].replace(" ", "\n")
    revise = _b2_audit(drop_last=True)
    revise["dimension_findings"][1].update(status="revise", hit_queries=[1])
    revised["preferences"][1]["prefer"] = "Send only the operational handoff to the reviewer."
    first = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], AUDIT_B2_WORKFLOW: [revise, "{"],
        EDIT_B2_WORKFLOW: [dict(record=revised, summary="Revised the handoff.")],
    })
    probe = Probe()
    with pytest.raises(UnverifiedAudit, match="incomplete JSON"):
        run(first, probe_client=probe, max_validation_retries=0)
    assert probe.requests == [q["query"] for q in draft["queries"]]
    path = tmp_path / "b2_W1_audit.json"
    pending = read_json(path)
    assert pending["edits_used"] == 0 and pending["pending"]["candidate"] == revised
    resumed = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [_b2_audit()]})
    run(resumed, probe_client=probe)
    assert len(resumed.calls) == 1 and len(probe.requests) == 2
    receipt = read_json(path)
    assert receipt["edits_used"] == 1 and receipt["pending"] is None
    assert receipt["rounds"][-1]["probe_replies"] == ["Reply 2", "Reply 1"]
    assert "Q1 (P1, P2): current Q2" in resumed.calls[0][1]
    assert receipt["rounds"][-1]["unified_diff"] in resumed.calls[0][1]


def test_b2_rechecks_original_hit_when_scope_and_example_change_together(tmp_path):
    draft = _final()
    edited = deepcopy(draft)
    edited["preferences"][0]["scope"] = "Choosing among venues available on the event date"
    edited["queries"][0]["query"] += " All three venues have confirmed availability."
    edited["preferences"][1]["prefer"] = "Send only the operational handoff to the reviewer."
    revise = dict(_b2_audit(), decision="revise", revision_instructions="Resolve the overlapping choices.")
    for finding in revise["dimension_findings"]:
        finding.update(status="revise", hit_queries=[1])
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], AUDIT_B2_WORKFLOW: [revise, _b2_audit()],
        EDIT_B2_WORKFLOW: [dict(record=edited, summary="Changed the scope, example and handoff.")],
    })
    run(client, probe_client=Probe())
    history, current = client.calls[-1][1].split("## Current Workflow Candidate")
    retained = history.split("## Prior blind hits on retained choices\n")[1]
    assert "Current P1" in retained and "Current P2" not in retained
    assert draft["queries"][0]["query"] in retained and edited["queries"][0]["query"] not in retained
    assert "Reply 1" not in current and "Reply 3" in current


def test_b2_judge_and_editor_share_numbered_history_without_repeating_instructions_or_stale_replies(tmp_path):
    draft = _final()
    edited = deepcopy(draft)
    edited["preferences"].reverse()
    edited["queries"].reverse()
    for query in edited["queries"]:
        for trigger in query["triggered_preferences"]:
            trigger["index"] = 3 - trigger["index"]
    edited["queries"][1]["query"] += " All halls can seat 90 guests."
    final = deepcopy(edited)
    final["queries"][0]["query"] += " Both warehouses admit deliveries from 9 am."
    audits = [dict(_b2_audit(), decision="revise", query_findings=[issue], revision_instructions=fix)
              for issue, fix in [
                  ("Q1 lacks capacity.", "Add hall capacities to Q1."),
                  ("Q2 lacks capacity.", "State seating capacity in Q2."),
                  ("Q1 lacks access times.", "Give delivery hours for both warehouses."),
              ]]
    reason = "The first recommendation already selects the hall with the lowest setup risk."
    audits[0]["dimension_findings"][0].update(status="revise", hit_queries=[1], reason=reason)
    summary = "Added capacities and reordered rules and queries."
    objection = "Q2 already states that each hall seats 90 guests."
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], AUDIT_B2_WORKFLOW: [*audits, _b2_audit()],
        EDIT_B2_WORKFLOW: [dict(record=edited, summary=summary), dict(unresolved=objection),
                           dict(record=final, summary="Added delivery hours.")],
    })
    probe = Probe()
    run(client, probe_client=probe)
    edits = [text for prompt, text in client.calls if prompt == EDIT_B2_WORKFLOW]
    reviews = [text for prompt, text in client.calls if prompt == AUDIT_B2_WORKFLOW]
    first_diff = read_json(tmp_path / "b2_W1_audit.json")["rounds"][1]["unified_diff"]
    for i, text in enumerate(edits):
        assert text.count(audits[i]["revision_instructions"]) == 1
    for text in [reviews[1], edits[1], reviews[2], edits[2]]:
        assert "P1: current P2" in text and "Q2 (P1, P2): current Q1" in text
        assert first_diff in text and summary in text and audits[0]["revision_instructions"] in text
        assert "Reply 1" not in text and "Reply 2" in text and "Reply 3" in text
    for text in [reviews[2], edits[2], reviews[3]]:
        assert objection in text and audits[1]["revision_instructions"] in text
        history = text.split("## Prior blind hits on retained choices\n")[1].split("\n## ")[0]
        assert "Current P2 matched in review 1 (P1, Q1)" in history
        assert draft["queries"][0]["query"] in history and reason in history
        assert draft["queries"][1]["query"] not in history
        assert "Reply 1" not in text
    assert probe.requests == [q["query"] for q in draft["queries"]] + [
        edited["queries"][1]["query"], final["queries"][0]["query"],
    ]


@pytest.mark.parametrize("passes", [True, False])
@pytest.mark.parametrize("objection", [True, False])
def test_third_edit_still_goes_to_judge_and_cap_survives_restart(tmp_path, passes, objection):
    assert MAX_AUDIT_REVISIONS == 3
    revise = _b2_audit(drop_last=True)
    edits = []
    for n in (1, 2, 3):
        candidate = _final()
        candidate["queries"][0]["query"] += f" There are {n} separate load-in windows."
        edits.append(dict(record=candidate, summary="Clarified access."))
    if objection:
        edits[-1] = dict(unresolved="The suggested omission would make the request incomplete.")
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [_final()], EDIT_B2_WORKFLOW: edits, AUDIT_B2_WORKFLOW: [revise, revise, revise, "{"],
    })
    with pytest.raises(UnverifiedAudit, match="audit unverified"):
        run(client, max_validation_retries=0)
    path = tmp_path / "b2_W1_audit.json"
    receipt = read_json(path)
    assert receipt["edits_used"] == 2
    if objection:
        assert receipt["pending"]["unresolved"] == edits[-1]["unresolved"]
    else:
        assert receipt["pending"]["candidate"] == edits[-1]["record"]
    judge = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [_b2_audit() if passes else revise]})
    if passes:
        assert run(judge) == read_json(tmp_path / "b2_W1.json")
    else:
        with pytest.raises(QualityFailure):
            run(judge)
        with pytest.raises(QualityFailure):
            run(OfflineClient(tmp_path))
        assert not (tmp_path / "b2_W1.json").exists()
    evidence = edits[-1]["unresolved"] if objection else "3 separate load-in windows."
    assert len(judge.calls) == 1 and evidence in judge.calls[0][1]
    receipt = read_json(path)
    assert receipt["edits_used"] == 3 and len(receipt["rounds"]) == 4
    assert receipt["audit_passed"] is passes


def test_b2_resume_retries_only_unfinished_blind_reply(tmp_path):
    class InterruptedProbe(Probe):
        async def ask_text(self, label, *args, **kwargs):
            if label.endswith("-q2-probe"):
                raise TimeoutError("gateway timed out")
            return await super().ask_text(label, *args, **kwargs)

    draft = _final()
    client = OfflineClient(tmp_path, {WORKFLOW_FINAL: [draft]})
    with pytest.raises(UnverifiedAudit, match="timed out"):
        run(client, probe_client=InterruptedProbe(), max_validation_retries=0)
    path = tmp_path / "b2_W1_audit.json"
    assert read_json(path)["pending"]["probe_replies"] == ["Reply 1", None]
    retry = Probe()
    run(OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [_b2_audit()]}), probe_client=retry)
    assert retry.requests == [draft["queries"][1]["query"]]
    assert read_json(path)["edits_used"] == 0


def test_b2_invalid_edit_does_not_consume_budget_or_clear_a_valid_final_rule(tmp_path):
    draft, verdict = _final(), _b2_audit()
    draft["preferences"][0]["earlier_prefer"] = "Choose by cost."
    verdict["dimension_findings"][0]["earlier_status"] = "drop"
    verdict.update(decision="revise", query_findings=["Query 1 omits venue capacities."],
                   revision_instructions="Supply capacity and clear the earlier choice.")
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], AUDIT_B2_WORKFLOW: [verdict],
        EDIT_B2_WORKFLOW: [dict(record=draft, summary="Unchanged.")],
    })
    with pytest.raises(UnverifiedAudit, match="empty edit"):
        run(client, max_validation_retries=0)
    path = tmp_path / "b2_W1_audit.json"
    assert read_json(path)["edits_used"] == 0 and not (tmp_path / "b2_W1.json").exists()
    repaired = _final()
    repaired["queries"][0]["query"] += " All three accommodate 80 attendees."
    retry = OfflineClient(tmp_path, {
        EDIT_B2_WORKFLOW: [dict(record=repaired, summary="Supplied capacity and removed the old choice.")],
        AUDIT_B2_WORKFLOW: [_b2_audit()],
    })
    result = run(retry)
    assert result["dimensions"][0]["prefer"] == draft["preferences"][0]["prefer"]
    assert read_json(path)["edits_used"] == 1


def test_b2_probe_preserves_unit_case_and_ends_review_with_current_evidence(tmp_path):
    draft = _final()
    draft["queries"][0]["query"] += " The connection is 100 Mb/s."
    edited = deepcopy(draft)
    edited["queries"][0]["query"] = draft["queries"][0]["query"].replace("Mb/s", "MB/s")
    edited["queries"][1]["query"] = "  " + draft["queries"][1]["query"].replace(" ", "\n")
    verdict = dict(_b2_audit(), decision="revise", query_findings=["Incorrect unit."],
                   revision_instructions="Correct the transfer rate.")
    client = OfflineClient(tmp_path, {
        WORKFLOW_FINAL: [draft], EDIT_B2_WORKFLOW: [dict(record=edited, summary="Updated the transfer rate.")],
        AUDIT_B2_WORKFLOW: [verdict, _b2_audit()],
    })
    probe = Probe()
    run(client, probe_client=probe)
    assert probe.requests == [q["query"] for q in draft["queries"]] + [edited["queries"][0]["query"]]
    review = client.calls[-1][1]
    headings = ["Previous Audit", "Editor Summary or Objection", "Actual Changes",
                "Current Workflow Candidate", "Current Observed Zero-History Assistant Replies"]
    positions = [review.index(f"## {name}\n") for name in headings]
    assert positions == sorted(positions)
    assert "Reply 3" in review[positions[-1]:] and review.endswith("Reply 2")


@pytest.mark.parametrize("during_edit", [True, False])
def test_b2_unfinished_review_is_bound_to_original_previous(tmp_path, during_edit):
    previous = run(OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit()]}))
    client = OfflineClient(tmp_path, {
        AUDIT_B2_WORKFLOW: [_b2_audit(drop_last=True) if during_edit else "{"],
        EDIT_B2_WORKFLOW: ["{"],
    })
    with pytest.raises(UnverifiedAudit):
        run(client, previous=previous, empirical_feedback="Check the venue choice.", max_validation_retries=0)
    other = deepcopy(previous)
    other["dimensions"][0]["prefer"] = "Prioritize the shortest commute."
    path = tmp_path / "b2_W1_audit.json"
    before = read_json(path)
    assert before["previous"] == previous
    assert (before["pending"] is None) is during_edit
    with pytest.raises(ValueError, match="unfinished audit draft"):
        run(OfflineClient(tmp_path), previous=other, force=True, empirical_feedback="Different.")
    assert read_json(path) == before


def test_b2_rechecks_keep_all_edits_unless_forced_to_generate_from_scratch(tmp_path):
    previous = run(OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit()]}))
    path = tmp_path / "b2_W1_audit.json"
    for n in range(1, 4):
        draft = _final()
        draft["queries"][0]["query"] += f" Guests will use entrance {n}."
        force = n != 2
        client = OfflineClient(tmp_path, {
            EDIT_B2_WORKFLOW: [dict(record=draft, summary="Corrected access.")],
            AUDIT_B2_WORKFLOW: [_b2_audit()] if force else [_b2_audit(drop_last=True), _b2_audit()],
        })
        previous = run(client, previous=previous, force=force, empirical_feedback=f"Check entrance {n}.")
        assert read_json(path)["edits_used"] == n
    approved = read_json(path)
    assert len(approved["rounds"]) == 5
    with pytest.raises(QualityFailure):
        run(OfflineClient(tmp_path), previous=previous, force=True, empirical_feedback="Another edit.")
    assert read_json(path) == approved
    assert run(OfflineClient(tmp_path)) == previous
    regenerated = OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit()]})
    run(regenerated, force=True)
    assert read_json(path)["edits_used"] == 0 and len(read_json(path)["rounds"]) == 1


def test_b2_objection_cannot_send_an_undercovered_previous_to_the_judge(tmp_path):
    previous = run(OfflineClient(tmp_path, {WORKFLOW_FINAL: [_final()], AUDIT_B2_WORKFLOW: [_b2_audit()]}))
    previous["queries"].pop()
    client = OfflineClient(tmp_path, {EDIT_B2_WORKFLOW: [dict(unresolved="The supplied examples are sufficient.")]})
    with pytest.raises(UnverifiedAudit, match="under-tested"):
        run(client, previous=previous, max_validation_retries=0)
    assert [prompt for prompt, _ in client.calls] == [EDIT_B2_WORKFLOW]
    assert read_json(tmp_path / "b2_W1_audit.json")["edits_used"] == 0
