import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_empirical import run_empirical_repair
from benchmark.l1_synthesis.blueprint.b4_grading import build_eval_rubric_items
from benchmark.l1_synthesis.blueprint.b4_repair_prompts import DIAGNOSE_SESSION
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit
from eval.prompts import RUBRIC_CHECK_PROMPT


def revision(action="rubric", target="T1"):
    return dict(action=action, summary="Unrequested literal restriction.", findings=[
        dict(target=target, evidence="The user asked for a summary.", change="Accept equivalent summaries.")
    ])


ACCEPT = dict(action="accept", summary="The public choices and scoring conditions are independent.")
DISPUTE = dict(action="regrade", probe="zero_memory", item_id="T1", summary="The reply did summarize the costs.")


class Gateway:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def ask_messages(self, label, messages, **options):
        self.calls.append(deepcopy(messages))
        response = next(self.responses)
        if isinstance(response, str):
            return response
        return json.dumps(response)


def check(status="pass"):
    return dict(item_checks=[dict(item_id="T1", status=status, reason="Observed cost summary.")])


@pytest.fixture
def case(tmp_path):
    spec = dict(session_id="L1", phase="learning", session_kind="teach_or_evolve", workflow_id="W",
                public_session_id="p_L1", workflow_step=1, active_facts=[], identity_facts=[], active_slots=[
                    dict(dimension_id="budget", prefer="Lead with the reserve.", scope="Drafting cost updates",
                         superseded_prefer=None, teaching_note="Explain reserve ordering.", state="introduce",
                         source_session_ids=["p_L1"]),
                ])
    record = dict(session_id="L1", prompt=dict(initial_prompt="Summarize costs. A: $6, B: $7. Reserve $1.",
                                               task_goal="I need the costs.", on_demand_facts=[]),
                  rubric=dict(task_items=[dict(requirement="Give all costs as a table."),
                                          dict(requirement="Keep the reserve separate.")],
                              personalization_items=[dict(dimension_id="budget", requirement="Reserve first.")],
                              teaching_notes=["Explain reserve ordering."]))
    items = build_eval_rubric_items(spec, record["rubric"])
    probe = dict(inputs=dict(initial_prompt=record["prompt"]["initial_prompt"]),
                 reply="A costs $6, B costs $7. The reserve is $1.", rubric_items=items,
                 item_checks={i["item_id"]: dict(item_id=i["item_id"], status="pass" if i["item_id"] == "T2" else "fail",
                                                reason=f"Original reasoning for {i['item_id']}.") for i in items})
    return dict(out_dir=tmp_path, session_id="L1", specs=[spec], records={"L1": record}, evidence=probe,
                refresh=None, max_validation_retries=0)


def run(client, case):
    return asyncio.run(run_empirical_repair(client, client, **case))


def edited(case, criterion):
    record = deepcopy(case["records"]["L1"])
    record["rubric"]["task_items"][0]["requirement"] = criterion
    return dict(record=record, summary="Changed only the public cost check.")


def test_misreading_uses_one_independent_grade_and_no_editor(case, tmp_path):
    initial = deepcopy(case)
    model = Gateway(DISPUTE, check())
    result = run(model, case)
    assert result["edits_used"] == 0 and not result["changed_records"]
    assert case == initial
    diagnosis, grading = model.calls
    assert diagnosis[0]["content"].startswith(DIAGNOSE_SESSION)
    observed = json.loads(diagnosis[1]["content"])
    assert observed["evidence"]["zero_memory"] == case["evidence"]
    assert observed["record"] == case["records"]["L1"]
    assert grading[0]["content"].startswith(RUBRIC_CHECK_PROMPT)
    payload = json.loads(grading[1]["content"])
    assert payload["messages"][1]["content"] == case["evidence"]["reply"]
    assert payload["rubric"] == case["evidence"]["rubric_items"][:1]
    assert result["evidence"]["item_checks"] == {**case["evidence"]["item_checks"], "T1": check()["item_checks"][0]}
    assert read_json(tmp_path / "edit_reviews/L1.json")["category"] == "b4_empirical"
    assert run(Gateway(), case) == result


def test_retry_after_technical_error_reuses_diagnosis_and_original_answer(case):
    with pytest.raises(UnverifiedAudit):
        run(Gateway(DISPUTE, "{"), case)
    retry = Gateway(check())
    assert run(retry, case)["edits_used"] == 0
    assert len(retry.calls) == 1 and retry.calls[0][0]["content"].startswith(RUBRIC_CHECK_PROMPT)


def test_dispute_cannot_reroll_the_same_grade(case):
    with pytest.raises(UnverifiedAudit, match="already independently"):
        run(Gateway(DISPUTE, check("fail"), DISPUTE), case)


@pytest.mark.parametrize("rounds", [1, 2])
def test_unresolved_edit_does_not_allow_rerolling_a_prior_dispute(case, rounds):
    attempts = [revision(), dict(unresolved="No supported change.")] * rounds
    model = Gateway(DISPUTE, check("fail"), *attempts, DISPUTE, check(), ACCEPT)
    with pytest.raises(UnverifiedAudit, match="already independently"):
        run(model, case)
    assert sum(call[0]["content"].startswith(RUBRIC_CHECK_PROMPT) for call in model.calls) == 1


@pytest.mark.parametrize("changed", ["criterion", "reply"])
def test_new_criterion_or_reply_allows_a_new_dispute(case, changed, tmp_path):
    if changed == "criterion":
        edits = [revision(), edited(case, "Summarize all costs."), check("fail")]
    else:
        new = deepcopy(case["records"]["L1"])
        new["prompt"]["initial_prompt"] += " Both quotes include taxes."
        edits = [revision("prompt", "initial_prompt"), dict(record=new, summary="Clarified taxes.")]

        async def refresh(spec, records, *, focused_only):
            return dict(case["evidence"], inputs=dict(initial_prompt=new["prompt"]["initial_prompt"]),
                        reply="The quotes include taxes. A costs $6 and B costs $7.")

        case["refresh"] = refresh
    result = run(Gateway(DISPUTE, check("fail"), *edits, DISPUTE, check(), ACCEPT), case)
    rounds = read_json(tmp_path / "edit_reviews/L1.json")["rounds"]
    assert [len(row["verdict"]["regrades"]) for row in rounds] == [1, 1]
    assert result["evidence"]["item_checks"]["T1"]["status"] == "pass"


def test_rubric_reuses_original_answer_and_only_changed_item(case, tmp_path):
    model = Gateway(revision(), edited(case, "Summarize costs."), check(), ACCEPT)
    updated = run(model, case)
    assert updated["edits_used"] == 1
    assert updated["evidence"]["reply"] == case["evidence"]["reply"]
    assert model.calls[1][0]["content"].startswith(EDIT_B4_SESSION)
    grade = json.loads(model.calls[2][1]["content"])
    assert [row["item_id"] for row in grade["rubric"]] == ["T1"]
    assert grade["rubric"][0]["requirement"] == "Summarize costs."
    review = json.loads(model.calls[3][1]["content"])
    assert review["record"] == updated["changed_records"]["L1"]
    assert "Give all costs as a table." in review["unified_diff"]
    assert "Summarize costs." in review["unified_diff"]
    assert review["previous"][0]["diagnosis"] == revision()
    assert read_json(tmp_path / "edit_reviews/L1.json")["rounds"][-1]["verdict"]["decision"] == "pass"


@pytest.mark.parametrize("field", ["initial_prompt", "task_goal"])
def test_only_actual_opening_change_refreshes_reply(case, field):
    new = deepcopy(case["records"]["L1"])
    new["prompt"][field] = "Summarize the quoted costs. A: $6, B: $7. Reserve $1."
    model = Gateway(revision("prompt", field), dict(record=new, summary="Restored neutral context."), ACCEPT)
    requests = []

    async def refresh(spec, records, *, focused_only):
        assert not focused_only and records["L1"] == new
        requests.append(records["L1"]["prompt"]["initial_prompt"])
        return dict(case["evidence"], inputs=dict(initial_prompt=requests[-1]), reply="New independent reply.")

    case["refresh"] = refresh
    result = run(model, case)
    assert result["evidence"]["reply"] == ("New independent reply." if field == "initial_prompt" else
                                           case["evidence"]["reply"])
    assert requests == ([new["prompt"]["initial_prompt"]] if field == "initial_prompt" else [])
    assert run(Gateway(), case) == result


def test_unapproved_public_change_during_rubric_repair_is_technical(case, tmp_path):
    edit = edited(case, "Give costs.")
    edit["record"]["prompt"]["initial_prompt"] = "Lead with the reserve."
    with pytest.raises(UnverifiedAudit, match="unauthorized"):
        run(Gateway(revision(), edit), case)
    assert read_json(tmp_path / "edit_reviews/L1.json")["edits_used"] == 0


@pytest.mark.parametrize("approved", [True, False])
def test_third_edit_requires_review_and_preserves_evidence_after_interruption(case, tmp_path, approved):
    files = [tmp_path / f"{name}.json" for name in ("b1_workflows", "b2_W", "b3_W", "blueprint")]
    for path in files:
        write_json(path, {"frozen": path.name})
    before = [p.read_bytes() for p in files]
    responses = [revision()]
    for i in range(3):
        responses.extend([edited(case, f"Cost check version {i}."), check("fail"), revision() if i < 2 else "{"])
    with pytest.raises(UnverifiedAudit):
        run(Gateway(*responses), case)
    path = tmp_path / "edit_reviews/L1.json"
    state = read_json(path)
    assert state["edits_used"] == 2 and state["pending"]["unified_diff"]
    final = Gateway(ACCEPT if approved else revision())
    if approved:
        assert run(final, case)["edits_used"] == 3
    else:
        with pytest.raises(QualityFailure):
            run(final, case)
        with pytest.raises(QualityFailure):
            run(Gateway(), case)
    assert len(final.calls) == 1 and final.calls[0][0]["content"].startswith(DIAGNOSE_SESSION)
    state = read_json(path)
    assert state["edits_used"] == 3 and len(state["rounds"]) == 4 and state["pending"] is None
    assert state["rounds"][-1]["verdict"]["evidence"]["zero_memory"]["reply"] == case["evidence"]["reply"]
    assert [p.read_bytes() for p in files] == before


def test_recheck_after_approval_does_not_restore_budget(case):
    objection = dict(unresolved="This change would make a public choice mandatory.")
    assert run(Gateway(revision(), objection, ACCEPT), case)["edits_used"] == 1
    case["evidence"]["item_checks"]["T1"]["reason"] = "Re-evaluated on updated evidence."
    with pytest.raises(QualityFailure):
        run(Gateway(revision(), objection, revision(), objection, revision()), case)


@pytest.mark.parametrize("key", ["inputs", "rubric_items", "item_checks"])
def test_stale_or_missing_scores_fail_before_diagnosis(case, key):
    case["evidence"][key] = [] if key == "rubric_items" else {}
    with pytest.raises(ValueError):
        run(Gateway(), case)
