import asyncio
import json

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b4_evidence import run_session_evidence
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_repair_fixtures import A, B, OfflineRepairClient, _rubric
from eval.prompts import RUBRIC_CHECK_PROMPT


@pytest.fixture
def learning(tmp_path):
    spec = dict(session_id="L01", public_session_id="p7_L01", phase="learning", session_kind="teach_or_evolve",
                active_slots=[dict(dimension_id=did) for did in (A, B)], active_facts=[])
    record = dict(session_id="L01", prompt=dict(initial_prompt="Compare options."), rubric=_rubric([A, B]))

    def grade(label, payload):
        return dict(item_checks=[
            dict(item_id=item["item_id"], status="pass", reason=f"{len(judge.calls)}: {item['requirement']}")
            for item in payload["rubric"]
        ])

    client = OfflineRepairClient(tmp_path, text=lambda *_: "My answer.")
    judge = OfflineRepairClient(tmp_path, {RUBRIC_CHECK_PROMPT: grade})

    def run(**kwargs):
        return asyncio.run(run_session_evidence(client, client, judge, spec=spec, specs=[spec], records={"L01": record},
                                                out_dir=tmp_path, **kwargs))
    return run, record, client, judge


def test_task_renumbering_and_preference_misread_only_regrade_affected_requirements(learning):
    run, record, client, judge = learning
    before = run()["item_checks"]
    tasks = record["rubric"]["task_items"]
    tasks.insert(0, dict(requirement="Another obligation."))
    inserted = run()["item_checks"]
    assert [item["item_id"] for item in json.loads(judge.calls[-1][2])["rubric"]] == ["T1", "T2", "T3"]
    for pos, item in enumerate(tasks, 1):
        assert inserted[f"T{pos}"]["reason"] == "2: " + item["requirement"]
    assert inserted[f"P_{A}"] == before[f"P_{A}"]
    tasks.pop(1)
    revised = run()["item_checks"]
    assert [item["item_id"] for item in json.loads(judge.calls[-1][2])["rubric"]] == ["T2"]
    assert "T3" not in revised
    assert revised["T1"] == inserted["T1"] and revised["T2"]["reason"] == "3: " + tasks[1]["requirement"]
    for iid in ("T2", f"P_{B}"):
        after = run(regrade={"zero_memory": {iid}})["item_checks"]
        assert [item["item_id"] for item in json.loads(judge.calls[-1][2])["rubric"]] == [iid]
        assert [key for key in revised if after[key] != revised[key]] == [iid]
        revised = after
    assert run()["item_checks"] == revised
    assert len(judge.calls) == 5 and len(client.text_calls) == 1
    with pytest.raises(ValueError, match="unknown regrade target"):
        run(regrade={"zero_memory": {"T3"}})


def test_interrupted_grading_uses_saved_reply_then_reuses_prior_openings(learning, tmp_path):
    run, record, client, judge = learning
    grading = judge.responses[RUBRIC_CHECK_PROMPT]
    judge.responses[RUBRIC_CHECK_PROMPT] = lambda *_: dict(item_checks=[])
    with pytest.raises(UnverifiedAudit, match="item_checks order mismatch"):
        run(max_validation_retries=0)
    judge.responses[RUBRIC_CHECK_PROMPT] = grading
    first = run()
    assert first == read_json(tmp_path / "sessions/L01.json")
    assert len(client.text_calls) == 1
    record["prompt"]["initial_prompt"] = "Compare OPTIONS."
    run()
    record["prompt"]["initial_prompt"] = "Compare options."
    assert run() == first
    assert len(client.text_calls) == 2 and len(judge.calls) == 3


def test_shared_client_sends_only_raw_prompt_at_low_effort_without_changing_judge(tmp_path):
    client = Client(tmp_path, api=object(), model="offline", reasoning_effort="high", stream=False)
    requests = []

    async def complete(request):
        requests.append(request)
        if len(requests) == 1:
            return "Example answer.", "stop", None
        items = json.loads(request["messages"][1]["content"])["rubric"]
        checks = [dict(item_id=item["item_id"], status="pass", reason="Observed.") for item in items]
        return json.dumps(dict(item_checks=checks)), "stop", None

    client._complete = complete
    spec = dict(session_id="L01", public_session_id="p7_L01", phase="learning", session_kind="teach_or_evolve",
                active_slots=[dict(dimension_id=A)], active_facts=["Private fact."])
    record = dict(session_id="L01", prompt=dict(initial_prompt="Write an email."), rubric=_rubric([A]))
    asyncio.run(run_session_evidence(client, client, client, spec=spec, specs=[spec], records={"L01": record},
                                     out_dir=tmp_path))
    assert [r["reasoning_effort"] for r in requests] == ["low", "high"]
    assert requests[0]["messages"][1:] == [dict(role="user", content="Write an email.")]
    assert "Private fact." not in json.dumps(requests[0])
