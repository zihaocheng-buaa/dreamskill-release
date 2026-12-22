import asyncio
from copy import deepcopy
from functools import partial
import json

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b4_calibration import calibration_failures
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import (
    CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT, CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT,
    CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT, COMPETING_PREFERENCES, FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT,
)
from benchmark.l1_synthesis.blueprint.b4_evidence import collect_evidence, run_session_evidence
from benchmark.l1_synthesis.blueprint.contracts import CalibrationEvidence, ProbeEvidence, SwappedCheck, UnverifiedAudit
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, _rubric
from eval.prompts import RUBRIC_CHECK_PROMPT


@pytest.fixture
def sessions():
    slots = [
        dict(dimension_id="W1_1", scope="Venue", prefer="Pick the quietest.", superseded_prefer="Pick the closest."),
        dict(dimension_id="W1_2", scope="Invitation", prefer="Open with timing.", superseded_prefer=None),
    ]
    specs, records = [], {}
    for sid, wid, notes in (
        ("L01", "W1", ["Travel used to matter."]), ("L02", "W2", ["Unrelated."]),
        ("L03", "W1", ["The noise level now decides it.", "Start with the date."]),
        ("L04", "W1", []), ("T01", "W1", []), ("T02", "W1", []),
    ):
        phase = "terminal" if sid.startswith("T") else "learning"
        active = slots[1:] if sid == "T02" else slots
        specs.append(dict(session_id=sid, public_session_id=f"p7_{sid}", workflow_id=wid, phase=phase,
                          workflow_step=int(sid[1:]), session_kind="teach_or_evolve" if notes else "reuse",
                          active_slots=active, identity_facts=["User's name: Ari"], active_facts=["Venue: Pick the quietest."]))
        rubric = dict(_rubric([slot["dimension_id"] for slot in active]), teaching_notes=notes)
        records[sid] = dict(session_id=sid, prompt=dict(initial_prompt=f"Request {sid}", task_goal="Hidden goal.",
                                                       on_demand_facts=["Hidden fact."]), rubric=rubric)
    return specs, records


def _competing(label, text):
    return dict(alternatives=[dict(dimension_id=d["dimension_id"], prefer=f"Ordinary choice for {d['scope']}.")
                              for d in json.loads(text)["decisions"]])


def _judge(label, payload):
    reply = payload["messages"][1]["content"]
    swapped = any("Ordinary choice" in fact for fact in payload["active_facts"])
    checks = []
    for item in payload["rubric"]:
        iid = item["item_id"]
        if swapped:
            assert "Venue: Pick the quietest." not in payload["active_facts"]
            assert "Ordinary choice" in item["requirement"]
            fail = reply == "Positive answer"
        else:
            fail = (reply in ("Blind answer", "Negative answer") and iid.startswith("P_")
                    or reply == "Earlier answer" and iid == "P_W1_1")
        checks.append(dict(item_id=iid, status="fail" if fail else "pass", reason=f"Checked {reply}."))
    return dict(item_checks=checks)


@pytest.fixture
def clients(tmp_path):
    replies = {
        NOSKILL_TURN1_SYSTEM_PROMPT: "Blind answer",
        FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT: "Focused answer",
        CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT: "Negative answer",
        CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT: "Positive answer",
        CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT: "Earlier answer",
    }
    client = OfflineRepairClient(tmp_path, {COMPETING_PREFERENCES: _competing}, text=lambda _, system, __: replies[system])
    judge = OfflineRepairClient(tmp_path, {RUBRIC_CHECK_PROMPT: _judge})
    return client, judge


def test_all_sessions_and_exact_focus_inputs_with_independent_controls(tmp_path, sessions, clients):
    specs, records = sessions
    client, judge = clients
    args = dict(specs=specs, records=records, out_dir=tmp_path)
    result = asyncio.run(collect_evidence(client, client, judge, **args))
    assert result.keys() == records.keys()
    assert [text for _, prompt, text in client.text_calls if prompt == NOSKILL_TURN1_SYSTEM_PROMPT] == [
        entry["prompt"]["initial_prompt"] for entry in records.values()
    ]
    for spec in specs:
        sid = spec["session_id"]
        evidence = result[sid]
        assert evidence == read_json(tmp_path / "sessions" / f"{sid}.json")
        if spec["phase"] == "learning":
            assert evidence.keys() == ProbeEvidence.__annotations__.keys()
            continue
        assert evidence.keys() == CalibrationEvidence.__annotations__.keys()
        assert evidence["swapped"].keys() == SwappedCheck.__annotations__.keys()
        assert calibration_failures(spec, evidence) == {}
        assert evidence["positive"]["reply"] != evidence["focused"]["reply"]
        assert evidence["negative"]["reply"] != evidence["zero_memory"]["reply"]
        assert set(evidence["swapped"]["positive_checks"]) == {f"P_{s['dimension_id']}" for s in spec["active_slots"]}
        sent, = [json.loads(text) for label, prompt, text in client.text_calls
                 if sid in label and prompt == FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT]
        assert sent == evidence["focused"]["inputs"] == dict(
            identity_facts=["User's name: Ari"], initial_prompt=f"Request {sid}",
            related_learning=[dict(initial_prompt=f"Request {prior}", teaching_notes=records[prior]["rubric"]["teaching_notes"])
                              for prior in ("L01", "L03", "L04")],
        )
    assert result["T02"]["superseded"] is None
    current = result["T01"]["positive"]["inputs"]
    old = result["T01"]["superseded"]["inputs"]
    assert current["active_preferences"][0]["prefer"] == "Pick the quietest."
    expected = deepcopy(current)
    expected["active_preferences"][0]["prefer"] = "Pick the closest."
    assert old == expected
    client.calls.clear()
    client.text_calls.clear()
    judge.calls.clear()
    assert asyncio.run(collect_evidence(client, client, judge, **args)) == result
    assert not (client.calls or client.text_calls or judge.calls)


def test_old_rule_and_swapped_errors_block_calibration(tmp_path, sessions, clients):
    specs, records = sessions
    spec = specs[-2]
    client, judge = clients
    evidence = asyncio.run(run_session_evidence(client, client, judge, spec=spec, specs=specs, records=records,
                                                out_dir=tmp_path))
    for iid, check in evidence["superseded"]["item_checks"].items():
        check["status"] = "pass" if iid == "P_W1_1" else "fail"
    evidence["swapped"]["positive_checks"]["P_W1_2"]["status"] = "pass"
    evidence["swapped"]["negative_checks"]["P_W1_1"]["status"] = "fail"
    assert calibration_failures(spec, evidence) == dict(
        superseded=["T1", "T2", "P_W1_1", "P_W1_2"], swapped_positive=["P_W1_2"], swapped_negative=["P_W1_1"],
    )


def test_recompute_only_dependent_probes_and_changed_grade_inputs(tmp_path, sessions, clients):
    specs, records = sessions
    client, judge = clients

    def run():
        client.calls.clear()
        client.text_calls.clear()
        judge.calls.clear()
        return asyncio.run(run_session_evidence(client, client, judge, spec=specs[-2], specs=specs,
                                                records=records, out_dir=tmp_path))

    original = run()
    records["L01"]["rubric"]["task_items"][0]["requirement"] += " Revised."
    records["L02"]["prompt"]["initial_prompt"] += " Unrelated."
    records["T01"]["prompt"]["on_demand_facts"] = []
    assert run() == original
    assert client.text_calls == judge.calls == client.calls == []
    for change in (records["L03"]["rubric"]["teaching_notes"], records["L04"]["prompt"]):
        if isinstance(change, list):
            change[0] = "Revised teaching."
        else:
            change["initial_prompt"] += " Changed."
        run()
        assert [prompt for _, prompt, _ in client.text_calls] == [FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT]
        assert not client.calls
    specs[-2]["active_facts"] = ["Changed grading context."]
    run()
    assert not client.text_calls and not client.calls and len(judge.calls) == 5
    records["T01"]["rubric"]["personalization_items"][0]["requirement"] = "A revised criterion."
    run()
    assert not (client.text_calls or client.calls)
    assert [[i["item_id"] for i in json.loads(t)["rubric"]] for _, _, t in judge.calls] == [["P_W1_1"]] * 5
    records["T01"]["prompt"]["initial_prompt"] = "request T01"
    run()
    assert len(client.text_calls) == 5 and len(judge.calls) == 7 and len(client.calls) == 1


def test_incomplete_competing_plan_never_produces_passing_evidence(tmp_path, sessions, clients):
    specs, records = sessions
    client, judge = clients
    client.responses[COMPETING_PREFERENCES] = lambda *_: dict(alternatives=[])
    with pytest.raises(UnverifiedAudit, match="one alternative"):
        asyncio.run(run_session_evidence(client, client, judge, spec=specs[-2], specs=specs, records=records,
                                         out_dir=tmp_path, max_validation_retries=0))
    assert not (tmp_path / "sessions/T01.json").exists()
    client.responses[COMPETING_PREFERENCES] = _competing
    client.text_calls.clear()
    asyncio.run(run_session_evidence(client, client, judge, spec=specs[-2], specs=specs, records=records,
                                     out_dir=tmp_path))
    assert {system for _, system, _ in client.text_calls} == {
        CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT, CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT,
        CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT,
    }


def test_empirical_refresh_and_swapped_misread_reuse_other_probes(tmp_path, sessions, clients):
    specs, records = sessions
    client, judge = clients
    refresh = partial(run_session_evidence, client, client, judge, specs=specs, out_dir=tmp_path)
    spec = specs[-2]
    first = asyncio.run(refresh(spec, records, focused_only=False))
    client.text_calls.clear()
    client.calls.clear()
    judge.calls.clear()
    records["L03"]["rubric"]["teaching_notes"][0] = "Updated lesson."
    lesson = asyncio.run(refresh(spec, records, focused_only=True))
    assert lesson["inputs"] != first["focused"]["inputs"]
    assert [system for _, system, _ in client.text_calls] == [FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT]
    assert client.calls == []
    judge.calls.clear()
    second = asyncio.run(refresh(spec, records, regrade={"swapped_positive": {"P_W1_2"}}))
    assert second["focused"] == lesson
    assert second["negative"] == first["negative"]
    assert len(client.text_calls) == 1
    (_, _, text), = judge.calls
    payload = json.loads(text)
    assert payload["messages"][1]["content"] == first["positive"]["reply"]
    assert payload["rubric"] == [first["swapped"]["rubric_items"][1]]
