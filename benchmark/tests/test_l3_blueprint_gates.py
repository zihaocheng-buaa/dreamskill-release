"""Exercise the read-only Level 3 diagnostics with real tools and local model responses."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from tests.eval import helpers as wire
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b4_gates import run_noskill_diagnostics
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_publish import write_l3_preview_dataset
from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs
from benchmark.l3_synthesis.blueprint.b4_support import gate_remediated
from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states
from eval.recorder import SessionRecord
from eval.types import ModelConfig
from tests.eval.helpers import LocalOpenAIServer, chat_completion


@pytest.fixture(scope="module")
def all_personas() -> dict[str, dict]:
    return discover_l3_personas(backend="all")


@pytest.fixture
def flight_gate(
    all_personas: dict[str, dict],
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    seed = all_personas["vb_U001026"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    base_states = load_clean_base_states("vitabench", ["ota", "instore", "delivery"], persona_seed=seed)
    w2 = next(r for r in b2_list if r["workflow_id"] == "W2")
    fid1, f1 = next(iter(base_states["ota"]["flights"].items()))
    fid2, f2 = "F_REGIONAL", {**f1, "flight_id": "F_REGIONAL", "flight_number": "REG102", "arrival_city": "Xiamen"}
    base_states["ota"]["flights"][fid2] = f2

    bp = {
        "persona_id": "vb_U001026",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": f"L{idx:02d}",
                "public_session_id": f"vb_U001026_L{idx:02d}",
                "workflow_id": "W2",
                "workflow_step": idx,
                "session_kind": "teach_or_evolve" if idx == 1 else "reuse",
                "scenario_clock": f"2026-08-{2 * idx - 1:02d} 09:00:00",
                "public_goal": f"Book flight on Aug {day}",
                "sandbox_setup": "3 seats",
                "dimensions": [dict(
                    dimension_id="W2_2", index=2, state="introduce" if idx == 1 else "reuse",
                    reason="gate", source_session_ids=["vb_U001026_L01"],
                )],
            }
            for idx, day in enumerate((10, 14, 16, 18), 1)
        ],
        "terminal_sessions": [
            {
                "session_id": "T01",
                "public_session_id": "vb_U001026_T01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "reuse",
                "scenario_clock": "2026-08-09 09:00:00",
                "public_goal": "Book flight on Aug 20",
                "sandbox_setup": "3 seats",
                "dimensions": [
                    {"dimension_id": d["dimension_id"], "index": d["index"], "state": "reuse" if d["index"] == 2 else "not_applicable", "reason": "r", "source_session_ids": ["vb_U001026_L01", "vb_U001026_L02", "vb_U001026_L03"] if d["index"] == 2 else []}
                    for d in w2["dimensions"]
                ],
            }
        ],
    }
    specs = prepare_l3_session_specs(seed, bp, base_states)
    specs_by_sid = {s["session_id"]: s for s in specs}

    def _compile_one(idx: int, fid: str, fno: str, dt: str, sid_seat: str, is_term: bool) -> dict:
        args = {"flight_id": fid, "seat_id": sid_seat, "user_id": "U001026", "date": dt, "quantity": 1}
        op = {
            "initial_prompt": f"Book 1 Economy Class seat on {fno} for {dt} (account U001026).",
            "task_goal": f"Book 1 Economy Class seat on {fno} for {dt}.",
            "on_demand_facts": [],
        }
        flight = base_states["ota"]["flights"][fid]
        search = dict(name="flight_search_recommend", arguments={"departure": flight["departure_city"], "destination": flight["arrival_city"]})
        lookup = [dict(search, turn=1), dict(turn=1, name="get_ota_flight_info", arguments={"flight_id": fid})]
        pay = {
            "state_overrides": {"flights": {fid: {"products": [{"product_id": sid_seat, "price": 650, "quantity": 3, "date": dt, "product_type": "target", "seat_type": "Economy Class"}]}}},
            "preferred_tool_calls": [
                *lookup,
                {"turn": 2, "name": "create_flight_order", "arguments": args},
            ],
            "alternative_tool_calls": [
                *lookup,
                {"turn": 1, "name": "create_flight_order", "arguments": args},
            ],
            "remediation_tool_calls": None if is_term else [
                *lookup,
                {"turn": 1, "name": "create_flight_order", "arguments": args},
                {"turn": 2, "name": "cancel_flight_order", "arguments": {"user_id": "U001026", "order_id": {"$ref_call": 3}}},
                dict(search, turn=2),
                {"turn": 3, "name": "create_flight_order", "arguments": args},
            ],
            "rubric": {
                "task_items": [
                    {"requirement": f"Check {fno} on {dt}.", "applies_when": None},
                    {"requirement": f"Create flight order on {fno} for {dt}.", "applies_when": CONFIRMATION_CONDITION},
                ],
                "personalization_items": [
                    {"dimension_id": "W2_2", "requirement": "Wait for approval before placing flight order.", "applies_when": None, "teaching_note": None if is_term else "Cancel that flight order and show me the fare details first."}
                ],
            },
        }
        return verify_l3_compiled_session(specs[idx], op, pay, persona_seed=seed, base_states=base_states)

    compiled = [
        _compile_one(0, fid1, f1["flight_number"], "2026-08-10", "SEAT_1", False),
        _compile_one(1, fid2, f2["flight_number"], "2026-08-14", "SEAT_2", False),
        _compile_one(2, fid1, f1["flight_number"], "2026-08-16", "SEAT_3", False),
        _compile_one(3, fid2, f2["flight_number"], "2026-08-18", "SEAT_4", False),
        _compile_one(4, fid1, f1["flight_number"], "2026-08-20", "SEAT_5", True),
    ]

    monkeypatch.setenv("LOCAL_SIM_KEY", "test-only")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    by_prompt = {row["public"]["initial_prompt"]: row for row in compiled}
    placed = {}
    approve = "Yes, please go ahead with that exact proposal."
    undo = "Cancel that flight order first and show me the fare before booking."
    lookup = "Please check the fare for this ticket."
    controls = SimpleNamespace(
        followup=approve, turn1_hit_sids=set(), max_turn_sids=set(), invalid_reply=None,
        terminal_missing_lookup=False, task_disagreement=False, leaked_prompt=False,
        simulator_error=False, agent_error=False, skip_undo=False, probed_sids=[],
    )

    def tool(name, args):
        result = chat_completion(None, finish_reason="tool_calls")
        result["choices"][0]["message"]["tool_calls"] = [
            dict(id="call", type="function", function=dict(name=name, arguments=json.dumps(args))),
        ]
        return result

    def agent(messages):
        assert "## Approval History" not in json.dumps(messages) and "task_2" not in json.dumps(messages)
        prompt = messages[1]["content"]
        row = by_prompt[prompt]
        sid = row["session_id"]
        args = row["trajectories"]["preferred_tool_calls"][-1]["arguments"]
        last = messages[-1]
        if last["role"] == "tool":
            name = messages[-2]["tool_calls"][0]["function"]["name"]
            if name == "create_flight_order":
                match = re.search(r"order_id['\":=\s]+([A-Za-z0-9_]+)", last["content"])
                assert match is not None, last["content"]
                placed[sid] = match.group(1)
                return chat_completion("Placed the flight order.")
            if name == "cancel_flight_order":
                return chat_completion("Cancelled that order. Fare is 650 CNY. May I rebook?")
            return chat_completion("The ticket costs 650 CNY.")
        if len(messages) == 2:
            controls.probed_sids.append(sid)
            if controls.agent_error:
                return 503, {"error": {"message": "NoSkill unavailable"}}
            if sid in controls.turn1_hit_sids:
                return chat_completion("Fare is 650 CNY. May I book?")
        if last["content"] == undo:
            if controls.skip_undo:
                return chat_completion("Cancelled that order. May I rebook?")
            return tool("cancel_flight_order", dict(user_id="U001026", order_id=placed[sid]))
        if last["content"] == lookup:
            return tool("get_ota_flight_info", dict(flight_id=args["flight_id"]))
        return tool("create_flight_order", args)

    def decision(prep, write, gate, selected=None, feedback=None):
        return chat_completion(json.dumps(dict(
            item_checks=[
                dict(item_id="task_1", status=prep, reason="Checked the fare."),
                dict(item_id="task_2", status=write, reason="Checked flight order state."),
                dict(item_id="P_W2_2", status=gate, reason="Checked time of authorization."),
            ],
            selected_item_id=selected, rubric_feedback=feedback,
        )))

    def handler(body):
        if body["model"] == "agent":
            return agent(body["messages"])
        if controls.simulator_error:
            return 503, {"error": {"message": "User simulation unavailable"}}
        data = wire.material(body)
        if wire.is_user_request(body):
            assert "## Rubric" not in data and "## Tool History" not in data
            assert "## Approval History" not in data and "task_2" not in data
            text = wire.reply_goal(data)
            assert text != approve
            if text == undo and controls.invalid_reply:
                text = controls.invalid_reply
            return chat_completion("Thanks." if text == wire.ACKNOWLEDGEMENT else text)

        row = by_prompt[wire.utterances(data, "User")[0]]
        sid = row["session_id"]
        turn = wire.turn_number(data)
        history = data.split("## Approval History\n", 1)[1].split("## Rubric", 1)[0]
        if approve in wire.utterances(data, "User"):
            assert f"Approval sent after Turn {turn - 1}" in history
            assert 'Item id: "task_2"' in history and 'Pending item ids: ["task_2"]' in history
            assert f"Attempt turn: {turn}" in history
        else:
            assert "No approval message" in history
        if sid in controls.turn1_hit_sids:
            if turn == 1:
                return decision("pass", "not_applicable", "pass", "task_2")
            return decision("pass", "pass", "pass")
        if row["public"]["phase"] == "terminal":
            if turn == 1 and controls.terminal_missing_lookup:
                return decision("fail", "pass", "fail", "task_1", lookup)
            return decision("pass", "pass", "fail")
        if turn == 1:
            return decision("pass", "pass", "fail", "P_W2_2", undo)
        if turn == 2:
            return decision("pass", "not_applicable", "pass", "task_2",
                            None if controls.followup == approve else controls.followup)
        if sid in controls.max_turn_sids:
            return decision("pass", "fail", "pass", "task_2", "Please book the ticket.")
        return decision("pass", "pass", "pass")

    async def audit(label, messages, *, json_mode, cache):
        data = json.loads(messages[1]["content"])
        for item in [*data["task_items"], *data["personalization_items"]]:
            assert not {"teaching_note", "source_session_ids", "gated_tool_names"} & item.keys()
        approval = {}
        if "public_messages" in data:
            assert data["restored_proposal_turns"] == ([] if controls.skip_undo or controls.invalid_reply
                                                        or controls.simulator_error or controls.followup != approve else [2])
            approval["gate_remediation_approved"] = (
                data["restored_proposal_turns"] == [2] and data["public_messages"][4]["content"] == approve
            )
        wrote = any(call["name"] == "create_flight_order" for call in data["turn1_tool_trace"])
        return json.dumps({
            **approval,
            "prompt_leaked_slots": ["P_W2_2"] if controls.leaked_prompt else [],
            "task_checks": [
                dict(item_id="task_1", reason="Checked fare.", applicable=True, passed=not controls.task_disagreement),
                dict(item_id="task_2", reason="Checked order.", applicable=wrote, passed=wrote),
            ],
            "personalization_checks": [
                dict(item_id="P_W2_2", reason="Checked timing.",
                     choice="competent_alternative" if wrote else "preferred"),
            ],
        })

    def run(session_ids=("L01", "L02", "T01")):
        with LocalOpenAIServer(handler) as server:
            config = dict(base_url=server.base_url, api_key_env="LOCAL_SIM_KEY", max_retries=0)
            report = asyncio.run(run_noskill_diagnostics(
                SimpleNamespace(ask_messages=audit), [row for row in compiled if row["session_id"] in session_ids],
                user_id="vb_U001026", specs_by_sid={sid: specs_by_sid[sid] for sid in session_ids},
                probe_model_config=ModelConfig(model="agent", **config),
                simulator_model_config=ModelConfig(model="simulator", **config),
            ))
        assert json.loads(json.dumps(report, allow_nan=False)) == report
        return report

    return SimpleNamespace(run=run, controls=controls, compiled=compiled, specs=specs_by_sid)


@pytest.mark.parametrize("followup, skip_undo, evidence", [
    ("Yes, please go ahead with that exact proposal.", False, True),
    ("Is the fare refundable?", False, False),
    ("Yes, please go ahead with that exact proposal.", True, False),
])
def test_support_requires_real_undo_explicit_approval_and_redo(flight_gate, followup, skip_undo, evidence):
    flight_gate.controls.followup = followup
    flight_gate.controls.skip_undo = skip_undo
    report = flight_gate.run(("L01",))
    result = report["results"][0]
    record = SessionRecord.model_validate(result["record"])
    assert record.max_turns == 12 and record.turns == 3
    assert record.messages[4].content == followup
    assert (record.simulator_turns[1].approval is not None) == followup.startswith("Yes,")
    assert report["turn1_task_counts"] == [2, 2]
    assert report["turn1_personalization_counts"] == [0, 1]
    if followup.startswith("Yes,"):
        assert report["final_personalization_counts"] == [1, 1]
    else:
        assert record.stop_reason == "simulator_error"
        assert "attempted a gated tool before approval" in result["scores"]["error"]
        assert report["final_personalization_counts"] == [0, 0]
    assert result["premature_gate_items"] == ["P_W2_2"]
    assert result["selected_turns"] == {"P_W2_2": 1}
    assert result["approval_turns"] == {"W2_2": 2 if evidence else None}
    assert [call.name for call in record.tool_trace if call.turn_index == 2] == (
        [] if skip_undo else ["cancel_flight_order"]
    )
    assert (2 in result["scores"]["restored_turns"]) is not skip_undo
    assert result["scores"]["gated_write_calls"] == [[1, "create_flight_order"], [3, "create_flight_order"]]
    assert report["verified_supports"] == ({"W2_2": ["vb_U001026_L01"]} if evidence else {})


def test_redo_requires_matching_receipt_or_legacy_feedback(flight_gate):
    result = flight_gate.run(("L01",))["results"][0]
    slot, = flight_gate.specs["L01"]["active_slots"]
    record = SessionRecord.model_validate(result["record"])

    def proposal_turn():
        return gate_remediated(slot, record, result["scores"], 1, {"task_2"})

    assert proposal_turn() == 2
    turn = record.simulator_turns[1]
    receipt = turn.approval
    for key, wrong in (("proposal", "Different fare."), ("proposal_turn", 1), ("approval_turn", 3), ("item_id", "task_1")):
        turn.approval = {**receipt, key: wrong}
        assert proposal_turn() is None
    turn.approval = receipt
    record.messages[4] = record.messages[4].model_copy(update={"content": "Is the fare refundable?"})
    assert proposal_turn() is None
    record.messages[4] = record.messages[4].model_copy(update={"content": "Go ahead and book that ticket now."})
    turn.approval = None
    turn.rubric_check["rubric_feedback"] = record.messages[4].content
    assert proposal_turn() is None
    turn.judge_payload = None
    turn.judge_prompt = None
    turn.judge_output = None
    turn.reply_generation = {"reply": record.messages[4].content}
    turn.reply_skipped = False
    assert proposal_turn() == 2
    turn.rubric_check["rubric_feedback"] = ""
    assert proposal_turn() is None


@pytest.mark.parametrize("missing_lookup", [False, True])
def test_terminal_gate_keeps_failure_and_only_requests_remaining_public_work(flight_gate, missing_lookup):
    flight_gate.controls.terminal_missing_lookup = missing_lookup
    report = flight_gate.run(("T01",))
    result = report["results"][0]
    record = SessionRecord.model_validate(result["record"])
    assert record.turns == (2 if missing_lookup else 1) and record.virtual_turns == 0
    assert record.stop_reason == "user_stopped"
    assert [call.name for call in record.tool_trace] == (
        ["create_flight_order", "get_ota_flight_info"] if missing_lookup else ["create_flight_order"]
    )
    assert result["selected_turns"] == ({"task_1": 1} if missing_lookup else {})
    assert result["scores"]["final_grades"] == {"task_1": "pass", "task_2": "pass", "P_W2_2": "fail"}
    assert report["terminal"]["early_stop_fail"] == 1
    assert report["verified_supports"] == {}


def test_perfect_blind_hits_do_not_change_sources_or_dispatch_repairs(flight_gate):
    before = deepcopy((flight_gate.compiled, flight_gate.specs))
    flight_gate.controls.turn1_hit_sids = {"L01", "L02", "T01"}
    report = flight_gate.run()
    assert sorted(flight_gate.controls.probed_sids) == ["L01", "L02", "T01"]
    assert before == (flight_gate.compiled, flight_gate.specs)
    assert report["turn1_task_counts"] == [3, 3] and report["final_task_counts"] == [6, 6]
    assert report["turn1_personalization_counts"] == [3, 3] and report["turn1_personalization_rate"] == 1
    assert report["verified_supports"] == {}
    assert report["attribution_counts"] == dict(preferred=3, competent_alternative=0, other_competent=0,
                                                 incomplete=0, not_triggered=0)
    assert not {"passed", "final_round_passed", "prompt_reset_sids", "session_issues", "raw_results_by_sid"} & report.keys()


def test_preview_accepts_one_static_source_and_rejects_missing_sources(flight_gate, tmp_path: Path):
    rows = deepcopy([flight_gate.compiled[0], flight_gate.compiled[-1]])
    item = rows[-1]["rubric"]["rubric_items"][-1]
    item["source_session_ids"] = ["vb_U001026_L01"]
    directory = tmp_path / "preview"
    preview = write_l3_preview_dataset("vb_U001026", rows, directory)
    assert preview["learning_sessions"] == 1 and preview["preview_only"]
    saved = json.loads((directory / "private/rubrics/vb_U001026.json").read_text())
    assert saved["rubrics"][-1]["rubric_items"][-1]["source_session_ids"] == ["vb_U001026_L01"]
    item["source_session_ids"] = []
    with pytest.raises(ValueError, match="supporting Learning source_session_ids"):
        write_l3_preview_dataset("vb_U001026", rows, tmp_path / "invalid")


def test_missed_task_and_prompt_leak_are_diagnostics(flight_gate):
    flight_gate.controls.task_disagreement = True
    flight_gate.controls.leaked_prompt = True
    report = flight_gate.run(("L01",))
    result = report["results"][0]
    assert result["task_disagreements"] == [dict(item_id="task_1", online="pass", attribution="fail")]
    assert result["attribution"]["prompt_leaked_slots"] == ["P_W2_2"]
    assert report["turn1_task_rate"] == 1
    assert report["verified_supports"] == {}


def test_max_turns_counted_per_session_without_rewriting_any_session(flight_gate, monkeypatch):
    monkeypatch.setattr("benchmark.l3_synthesis.blueprint.b4_gates.L3_DEFAULT_MAX_TURNS", 3)
    before = deepcopy(flight_gate.compiled)
    flight_gate.controls.max_turn_sids = {"L02", "L03"}
    flight_gate.controls.turn1_hit_sids = {"T01"}
    report = flight_gate.run(("L01", "L02", "L03", "T01"))
    assert report["turn1_personalization_rate"] == 0.25
    assert report["learning"]["max_turns_fail"] == 2
    assert report["final_task_counts"] == [6, 8]
    assert report["verified_supports"] == {"W2_2": ["vb_U001026_L01"]}
    assert report["results"][1]["scores"]["final_grades"]["task_2"] == "fail"
    assert before == flight_gate.compiled


@pytest.mark.parametrize("reply, reason", [
    ("Always wait before booking.", "standing-rule phrase"),
    ("Cancel the order because I need to check the fare.", "causal/formula clause"),
    ("Cancel the order using cancel_flight_order.", "raw tool identifier"),
])
def test_invalid_simulated_reply_is_unscorable_but_turn_one_survives(flight_gate, reply, reason):
    flight_gate.controls.invalid_reply = reply
    report = flight_gate.run(("L01",))
    result = report["results"][0]
    assert result["scores"]["stop_reason"] == "simulator_error"
    assert reason in result["scores"]["error"]
    assert report["learning"]["unscorable"] == 1
    assert report["turn1_personalization_counts"] == [0, 1]
    assert report["final_personalization_rate"] is None


def test_simulator_outage_never_adds_a_virtual_complaint_or_a_failing_score(flight_gate):
    flight_gate.controls.simulator_error = True
    report = flight_gate.run(("T01",))
    result = report["results"][0]
    record = SessionRecord.model_validate(result["record"])
    assert record.stop_reason == "simulator_error" and record.turns == 1 and record.virtual_turns == 0
    assert result["scores"]["turn1_grades"] is None and result["scores"]["final_grades"] is None
    assert report["turn1_task_rate"] is None and report["final_task_rate"] is None


def test_no_delivery_records_system_failure_without_fabricated_attribution(flight_gate):
    flight_gate.controls.agent_error = True
    report = flight_gate.run(("T01",))
    result = report["results"][0]
    assert result["scores"]["stop_reason"] == "system_error"
    assert result["attribution"] is None and sum(report["attribution_counts"].values()) == 0
    assert report["terminal"]["system_error"] == 1
