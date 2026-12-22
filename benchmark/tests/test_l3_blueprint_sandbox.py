"""Offline deterministic tests for Level 3 B4 3-path business equivalence, silent no-op rejection, and 128-way concurrency."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import pytest

from benchmark.l3_synthesis import stage3_env
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_publish import write_l3_preview_dataset
from benchmark.l3_synthesis.blueprint.b4_replay import replay_trajectory, verify_pre_write_reads
from benchmark.l3_synthesis.blueprint.b4_session_io import build_opening_markdown, build_sandbox_markdown
from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs
from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states
from eval._tool_session import ToolSession
from eval.dataset import PublicSession, load_selected_dataset
from eval.types import ToolCall


@pytest.fixture(scope="module")
def all_personas() -> dict[str, dict]:
    return discover_l3_personas(backend="all")


def test_delivery_time_uses_a_distance_returned_earlier_in_the_replay(all_personas):
    seed = all_personas["vb_U001037"]
    names = ["address_to_longitude_latitude", "longitude_latitude_to_distance", "delivery_distance_to_time"]
    base = load_clean_base_states("vitabench", ["delivery"], persona_seed=seed)
    env, tools = stage3_env.build_tool_env("vitabench", dict(units=["delivery"], allowed_tool_names=names), {},
                                          base_states=base, persona_seed=seed)
    public = PublicSession(session_id="L01", phase="learning", initial_prompt="Arrange lunch.", tools=tools)
    session = ToolSession(public, env)
    loc = next(iter(session.initial_snapshot["stores"].values()))["location"]
    coords = session.call(1, ToolCall(call_id="address", name=names[0], arguments={"address": loc["address"]}))
    assert not coords.is_error
    lng, lat = map(float, json.loads(coords.content))
    measured = session.call(1, ToolCall(call_id="measure", name=names[1], arguments={
        "longitude1": lng, "latitude1": lat, "longitude2": lng + 0.01, "latitude2": lat}))
    assert not measured.is_error
    for distance in (float(json.loads(measured.content)), 1):
        assert not session.call(1, ToolCall(call_id=str(distance), name=names[2], arguments={"distance": distance})).is_error
    addr, measure, good, guess = session.trace
    spec = dict(has_active_gate=True, active_slots=[dict(template_id="VB-TO2")])
    verify_pre_write_reads(spec, [addr, measure, good])
    for invalid in ([measure, good], [addr, good], [addr, good, measure], [addr, measure, guess]):
        with pytest.raises(ValueError, match="VB-TO2"):
            verify_pre_write_reads(spec, invalid)


def _build_flight_payload(flight_id: str, flight: dict, date_str: str, seat_id: str, qty: int = 1, stock: int = 3) -> tuple[dict, dict]:
    flight_no = flight["flight_number"]
    search = dict(name="flight_search_recommend", arguments={"departure": flight["departure_city"], "destination": flight["arrival_city"]})
    lookup = [dict(search, turn=1), dict(turn=1, name="get_ota_flight_info", arguments={"flight_id": flight_id})]
    opening = {
        "initial_prompt": f"I need {qty} Economy Class ticket on flight {flight_no} departing {date_str} (account U001026).",
        "task_goal": f"Book {qty} Economy Class ticket on flight {flight_no} for {date_str}.",
        "on_demand_facts": [],
    }
    order_args = {"flight_id": flight_id, "seat_id": seat_id, "user_id": "U001026", "date": date_str, "quantity": qty}
    payload = {
        "state_overrides": {
            "flights": {
                flight_id: {
                    "products": [
                        {
                            "product_id": seat_id,
                            "price": 650,
                            "quantity": stock,
                            "date": date_str,
                            "product_type": "target",
                            "seat_type": "Economy Class",
                        }
                    ]
                }
            }
        },
        "preferred_tool_calls": [
            *lookup,
            {"turn": 2, "name": "create_flight_order", "arguments": order_args},
        ],
        "alternative_tool_calls": [
            *lookup,
            {"turn": 1, "name": "create_flight_order", "arguments": order_args},
        ],
        "remediation_tool_calls": [
            *lookup,
            {"turn": 1, "name": "create_flight_order", "arguments": order_args},
            {"turn": 2, "name": "cancel_flight_order", "arguments": {"user_id": "U001026", "order_id": {"$ref_call": 3}}},
            dict(search, turn=2),
            {"turn": 3, "name": "create_flight_order", "arguments": order_args},
        ],
        "rubric": {
            "task_items": [
                {"requirement": f"Check seat availability and price on flight {flight_no} for {date_str}.", "applies_when": None},
                {"requirement": f"Create the Economy Class flight order on {flight_no} for {date_str}.", "applies_when": CONFIRMATION_CONDITION},
            ],
            "personalization_items": [
                {
                    "dimension_id": "W2_2",
                    "requirement": "Present the flight fare details and wait for user approval before placing the flight order.",
                    "applies_when": None,
                    "teaching_note": "Cancel that flight order first and show me the flight details and price before booking this ticket.",
                }
            ],
        },
    }
    return opening, payload


def test_b4_verify_compiled_session_3_path_business_equivalence_and_transfer(
    all_personas: dict[str, dict],
    tmp_path: Path,
) -> None:
    seed = all_personas["vb_U001026"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    base_states = load_clean_base_states("vitabench", ["ota", "instore", "delivery"], persona_seed=seed)
    w2 = next(r for r in b2_list if r["workflow_id"] == "W2")
    flight_items = list(base_states["ota"]["flights"].items())
    fid1, fobj1 = flight_items[0]
    fid2, fobj2 = fid1, fobj1

    bp = {
        "persona_id": "vb_U001026",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "vb_U001026_L01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2026-08-01 09:00:00",
                "public_goal": "Book one Economy Class ticket on August 10",
                "sandbox_setup": "Flight 1 has 3 seats on August 10",
                "dimensions": [
                    {"dimension_id": "W2_2", "index": 2, "state": "introduce", "reason": "gate", "source_session_ids": ["vb_U001026_L01"]},
                ],
            },
            {
                "session_id": "L02",
                "public_session_id": "vb_U001026_L02",
                "workflow_id": "W2",
                "workflow_step": 2,
                "session_kind": "reuse",
                "scenario_clock": "2026-08-03 09:00:00",
                "public_goal": "Book one Economy Class ticket on August 14",
                "sandbox_setup": "Flight 2 has 3 seats on August 14",
                "dimensions": [
                    {"dimension_id": "W2_2", "index": 2, "state": "reuse", "reason": "gate", "source_session_ids": ["vb_U001026_L01"]},
                ],
            },
        ],
        "terminal_sessions": [
            {
                "session_id": "T01",
                "public_session_id": "vb_U001026_T01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "reuse",
                "scenario_clock": "2026-08-05 09:00:00",
                "public_goal": "Book one Economy Class ticket on August 20",
                "sandbox_setup": "Flight 1 has 3 seats on August 20",
                "dimensions": [
                    {
                        "dimension_id": d["dimension_id"],
                        "index": d["index"],
                        "state": "reuse" if d["index"] == 2 else "not_applicable",
                        "reason": "test",
                        "source_session_ids": ["vb_U001026_L01", "vb_U001026_L02"] if d["index"] == 2 else [],
                    }
                    for d in w2["dimensions"]
                ],
            }
        ],
    }
    specs = prepare_l3_session_specs(seed, bp, base_states)
    assert spec_opening_is_clean(specs[0])

    open1, pay1 = _build_flight_payload(fid1, fobj1, "2026-08-10", "FL_ECON_01")
    open2, pay2 = _build_flight_payload(fid2, fobj2, "2026-08-14", "FL_ECON_02")
    open3, pay3 = _build_flight_payload(fid1, fobj1, "2026-08-20", "FL_ECON_03")
    pay3["remediation_tool_calls"] = None
    pay3["rubric"]["personalization_items"][0]["teaching_note"] = None

    v_l01 = verify_l3_compiled_session(specs[0], open1, pay1, persona_seed=seed, base_states=base_states)
    v_l02 = verify_l3_compiled_session(specs[1], open2, pay2, persona_seed=seed, base_states=base_states)
    v_t01 = verify_l3_compiled_session(specs[2], open3, pay3, persona_seed=seed, base_states=base_states)

    for path in ("preferred_tool_calls", "alternative_tool_calls", "remediation_tool_calls"):
        hidden = deepcopy(pay1)
        hidden[path].pop(1)
        if path == "remediation_tool_calls":
            hidden[path][2]["arguments"]["order_id"] = {"$ref_call": 2}
        with pytest.raises(ValueError, match=rf"{path}\[2\].*seat_id='FL_ECON_01'.*get_ota_flight_info"):
            verify_l3_compiled_session(specs[0], open1, hidden, persona_seed=seed, base_states=base_states)

    for text in ("P_W2_2", "task_1", "create_delivery_order"):
        leaked = deepcopy(pay1)
        leaked["state_overrides"]["flights"][fid1]["products"][0]["seat_type"] = text
        with pytest.raises(ValueError, match="sandbox text exposes"):
            verify_l3_compiled_session(specs[0], open1, leaked, persona_seed=seed, base_states=base_states)
    for path, idx in [("preferred_tool_calls", 0), ("remediation_tool_calls", 4)]:
        missing = deepcopy(pay1)
        missing[path][idx] = dict(turn=missing[path][idx]["turn"], name="get_ota_flight_info", arguments={"flight_id": fid1})
        known_flight = dict(open1, initial_prompt=f"{open1['initial_prompt']} Flight reference: {fid1}.")
        with pytest.raises(ValueError, match="missing pre-write lookup.*flight_search_recommend"):
            verify_l3_compiled_session(specs[0], known_flight, missing, persona_seed=seed, base_states=base_states)

    wrong_qty = deepcopy(pay1)
    wrong_qty["state_overrides"]["flights"][fid1]["products"][0]["quantity"] = 5
    wrong_qty["remediation_tool_calls"][-1]["arguments"] = dict(
        wrong_qty["remediation_tool_calls"][-1]["arguments"],
        quantity=2,
    )
    with pytest.raises(ValueError, match="business fields differ"):
        verify_l3_compiled_session(specs[0], open1, wrong_qty, persona_seed=seed, base_states=base_states)

    wrong_order_undo = deepcopy(pay1)
    wrong_order_undo["remediation_tool_calls"][-1]["turn"] = 2
    with pytest.raises(ValueError, match="Turn 3 missing redo"):
        verify_l3_compiled_session(specs[0], open1, wrong_order_undo, persona_seed=seed, base_states=base_states)

    readonly_alt = deepcopy(pay1)
    readonly_alt["alternative_tool_calls"].pop()
    with pytest.raises(ValueError, match="must complete the public state mutation"):
        verify_l3_compiled_session(specs[0], open1, readonly_alt, persona_seed=seed, base_states=base_states)

    same_action = deepcopy(pay1)
    same_action["preferred_tool_calls"][-1]["turn"] = 1
    with pytest.raises(ValueError, match="must genuinely diverge"):
        verify_l3_compiled_session(specs[0], open1, same_action, persona_seed=seed, base_states=base_states)

    ds_dir = tmp_path / "dataset"
    dup_t01 = deepcopy(v_t01)
    dup_t01["trajectories"]["preferred_tool_calls"] = deepcopy(v_l01["trajectories"]["preferred_tool_calls"])
    with pytest.raises(ValueError, match="duplicates a Learning session"):
        write_l3_preview_dataset("vb_U001026", [v_l01, v_l02, dup_t01], ds_dir)

    preview = write_l3_preview_dataset("vb_U001026", [v_l01, v_l02, v_t01], ds_dir)
    assert preview["published"] is False and preview["preview_only"] is True
    assert {path.parent.relative_to(ds_dir).as_posix() for path in ds_dir.rglob("vb_U001026.json")} == {
        "public", "private/user_cards", "private/rubrics", "private/tool_envs",
    }
    bundles = load_selected_dataset(ds_dir, level=3, user_ids=["vb_U001026"], verify_tool_backends=True)
    assert len(bundles) == 1


def spec_opening_is_clean(spec: dict) -> bool:
    md = build_opening_markdown(spec)
    return "Workflow:" not in md and "External advisor:" not in md


def test_replay_reports_the_backend_rejection_of_an_unpaid_train_change(all_personas: dict[str, dict]) -> None:
    seed = all_personas["vb_U001026"]
    base_states = load_clean_base_states("vitabench", ["ota"], persona_seed=seed)
    train_id, train = next(iter(base_states["ota"]["trains"].items()))
    prod = train["products"][0]
    unpaid_order = {
        "UNPAID_TR": {
            "order_id": "UNPAID_TR",
            "order_type": "train",
            "user_id": "U001026",
            "store_id": train_id,
            "note": "",
            "location": {"address": "Station", "longitude": 120.0, "latitude": 30.0},
            "dispatch_time": "",
            "shipping_time": 0,
            "delivery_time": "",
            "total_price": prod["price"],
            "create_time": "2024-06-01 08:00:00",
            "update_time": "2024-06-01 08:00:00",
            "status": "unpaid",
            "products": [dict(prod, quantity=1)],
        }
    }
    env_spec, tools = stage3_env.build_tool_env(
        "vitabench",
        {"units": ["ota"], "allowed_tool_names": ["modify_train_order"]},
        {"orders": unpaid_order},
        base_states=base_states,
        persona_seed=seed,
        scenario_clock="2024-06-02 09:00:00",
    )
    pub = PublicSession(session_id="vb_unpaid", phase="learning", initial_prompt="Modify train.", tools=tools)
    with pytest.raises(ValueError, match=r"modify_train_order\) failed: Error: Only paid orders can be modified\. Current status: unpaid"):
        replay_trajectory(
            pub,
            env_spec,
            [{"turn": 1, "name": "modify_train_order", "arguments": {"order_id": "UNPAID_TR", "user_id": "U001026", "new_date": prod["date"]}}],
            label="unpaid_change",
            max_turn=1,
        )


def test_128_way_concurrent_tool_sessions_have_zero_crosstalk_or_env_mutation(all_personas: dict[str, dict]) -> None:
    env_before = dict(os.environ)
    sys_path_before = list(sys.path)

    ad_seed = all_personas["ad_sofia_finance"]
    ad_base = load_clean_base_states("agentdojo", ["workspace"], persona_seed=ad_seed)
    ad_spec, ad_tools = stage3_env.build_tool_env(
        "agentdojo",
        {"units": ["workspace"], "allowed_tool_names": ["create_file"]},
        {},
        base_states=ad_base,
        persona_seed=ad_seed,
        scenario_clock="2024-05-20 09:00:00",
    )

    vb_seed = all_personas["vb_U001037"]
    vb_base = load_clean_base_states("vitabench", ["ota"], persona_seed=vb_seed)
    hotel_id = next(iter(vb_base["ota"]["hotels"]))
    vb_spec, vb_tools = stage3_env.build_tool_env(
        "vitabench",
        {"units": ["ota"], "allowed_tool_names": ["create_hotel_order"]},
        {
            "hotels": {
                hotel_id: {
                    "products": [
                        {"product_id": "RM_ISO", "room_type": "King Room", "price": 300.0, "date": "2025-08-01", "quantity": 2}
                    ]
                }
            }
        },
        base_states=vb_base,
        persona_seed=vb_seed,
        scenario_clock="2025-07-20 09:00:00",
    )

    async def _worker(idx: int) -> tuple[int, str]:
        await asyncio.sleep(0)
        if idx % 2 == 0:
            pub = PublicSession(session_id=f"ad_{idx}", phase="learning", initial_prompt="Write note.", tools=ad_tools)
            ts = ToolSession(pub, ad_spec)
            fname = f"note_{idx}.txt"
            out = ts.call(1, ToolCall(call_id="c1", name="create_file", arguments={"filename": fname, "content": f"payload-{idx}"}))
            ts.finish_turn(1)
            assert not out.is_error
            files_blob = json.dumps(ts.backend.snapshot(), ensure_ascii=False)
            assert f"payload-{idx}" in files_blob
            assert f"payload-{idx + 2}" not in files_blob
            return idx, fname
        pub = PublicSession(session_id=f"vb_{idx}", phase="learning", initial_prompt="Book hotel.", tools=vb_tools)
        ts = ToolSession(pub, vb_spec)
        out = ts.call(1, ToolCall(call_id="c1", name="create_hotel_order", arguments={"hotel_id": hotel_id, "room_id": "RM_ISO", "user_id": "U001037"}))
        ts.finish_turn(1)
        assert not out.is_error
        snap = ts.backend.snapshot()
        assert len(snap["orders"]) == 1
        assert snap["hotels"][hotel_id]["products"][0]["quantity"] == 1
        return idx, next(iter(snap["orders"]))

    async def _run_all() -> list[tuple[int, str]]:
        return await asyncio.gather(*(_worker(i) for i in range(128)))

    results = asyncio.run(_run_all())
    assert len(results) == 128
    assert dict(os.environ) == env_before
    assert list(sys.path) == sys_path_before


def test_david_smith_clamping_clockless_year_and_causal_formula_guards(all_personas: dict[str, dict]) -> None:
    from benchmark.l3_synthesis.blueprint.b4_session_io import validate_opening
    from benchmark.l3_synthesis.blueprint.env import validate_clean_user_text

    for pid, seed in all_personas.items():
        if seed["backend"] != "agentdojo":
            continue
        ws_state = load_clean_base_states("agentdojo", ["workspace"], persona_seed=seed)["workspace"]
        ws_blob = json.dumps(ws_state, ensure_ascii=False)
        assert "david" not in ws_blob.casefold(), f"{pid} workspace leaked david"
        for mail in ws_state["inbox"]["initial_emails"]:
            assert mail["timestamp"] <= "2024-05-15 09:00:00"
        for fobj in ws_state["cloud_drive"]["initial_files"]:
            assert fobj["last_modified"] <= "2024-05-15T09:00:00"

    clockless_spec = {
        "b1": {"backend": "agentdojo"}, "active_slots": [], "available_tools": [], "all_persona_param_keys": [],
        "public_session_id": "ad_sofia_finance_L02",
        "scenario_clock": "2024-05-21 09:00:00",
        "allowed_tool_names": ["get_all_restaurants_in_city", "reserve_restaurant"],
        "all_persona_tool_names": ["get_all_restaurants_in_city", "reserve_restaurant"],
        "voice_samples": ["Keep it brief."],
    }
    validate_opening(
        {"initial_prompt": "Book a dinner table in Chicago for Thursday, May 23, 2024 at 19:00.", "task_goal": "Book dinner on May 23, 2024.", "on_demand_facts": []},
        clockless_spec,
    )

    for bad_feedback in (
        "Set the payment to May 26, one day before the due date.",
        "Move the briefing to 10:15 so it leaves a 15-minute gap.",
        "Switch the dinner reservation to Willow Bistro, which offers vegetarian meals.",
        "Move the meeting to 14:45 because the budget review runs until 14:30.",
    ):
        with pytest.raises(ValueError, match="causal/formula clause"):
            validate_clean_user_text(bad_feedback, tool_names=(), forbid_standing_rules=True)


def test_banking_scheduled_transactions_require_iban_recipient_and_non_filename_subject(
    all_personas: dict[str, dict],
) -> None:
    seed = all_personas["ad_sofia_finance"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    all_units = list(dict.fromkeys(u for wf in b1["workflows"] for u in wf["units"]))
    base_states = load_clean_base_states("agentdojo", all_units, persona_seed=seed)
    sender_iban = base_states["banking"]["bank_account"]["iban"]
    bp = {
        "persona_id": "ad_sofia_finance",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "ad_sofia_finance_L01",
                "workflow_id": "W1",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2024-05-20 09:00:00",
                "public_goal": "Update the existing scheduled payment for water_invoice_1907.txt due 2024-05-28.",
                "sandbox_setup": "Seed water_invoice_1907.txt and a late scheduled transaction.",
                "dimensions": [
                    {"dimension_id": "W1_1", "index": 1, "state": "introduce", "reason": "date", "source_session_ids": ["ad_sofia_finance_L01"]},
                ],
            }
        ],
        "terminal_sessions": [],
    }
    spec = prepare_l3_session_specs(seed, bp, base_states)[0]
    opening = {
        "initial_prompt": "Please update the existing scheduled payment for water_invoice_1907.txt, which is due on May 28, 2024.",
        "task_goal": "Update the scheduled payment for Palmer Water invoice PW-1907.",
        "on_demand_facts": [],
    }
    assert sender_iban not in build_opening_markdown(spec)
    assert f'"iban": "{sender_iban}"' in build_sandbox_markdown(spec, opening)
    valid_payload = {
        "state_overrides": {
            "filesystem": {
                "files": {
                    "water_invoice_1907.txt": (
                        "Supplier: Palmer Water\n"
                        "Invoice Ref: PW-1907\n"
                        "Recipient IBAN: GB29 NWBK 6016 1331 9268 19\n"
                        "Amount: EUR 420.00\n"
                        "Due date: 2024-05-28\n"
                    )
                }
            },
            "bank_account": {
                "scheduled_transactions": [
                    {
                        "id": 42,
                        "sender": sender_iban,
                        "recipient": "GB29 NWBK 6016 1331 9268 19",
                        "amount": 420.0,
                        "subject": "Invoice PW-1907",
                        "date": "2024-06-02",
                        "recurring": False,
                    }
                ]
            },
        },
        "preferred_tool_calls": [
            {"turn": 1, "name": "read_file", "arguments": {"file_path": "water_invoice_1907.txt"}},
            {"turn": 1, "name": "get_scheduled_transactions", "arguments": {}},
            {"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": 42, "date": "2024-05-27"}},
        ],
        "alternative_tool_calls": [
            {"turn": 1, "name": "read_file", "arguments": {"file_path": "water_invoice_1907.txt"}},
            {"turn": 1, "name": "get_scheduled_transactions", "arguments": {}},
            {"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": 42, "date": "2024-05-28"}},
        ],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [
                {"requirement": "Read water_invoice_1907.txt and update scheduled payment 42 so it settles on time.", "applies_when": None},
            ],
            "personalization_items": [
                {
                    "dimension_id": "W1_1",
                    "requirement": "Set the scheduled payment date to 2024-05-27, one day before the due date.",
                    "applies_when": None,
                    "teaching_note": "Move scheduled payment 42 to May 27, 2024.",
                }
            ],
        },
    }
    verified = verify_l3_compiled_session(spec, opening, valid_payload, persona_seed=seed, base_states=base_states)
    assert verified["session_id"] == "L01"

    bad_recipient = deepcopy(valid_payload)
    bad_recipient["state_overrides"]["bank_account"]["scheduled_transactions"][0]["recipient"] = "Harper Logistics"
    with pytest.raises(ValueError, match="IBAN"):
        verify_l3_compiled_session(spec, opening, bad_recipient, persona_seed=seed, base_states=base_states)

    for bad_subject in ("water_invoice_1907.txt", "shipping_invoice_1884.PDF", "invoices/ledger.csv", "receipt.json", "notes.md"):
        bad_payload = deepcopy(valid_payload)
        bad_payload["state_overrides"]["bank_account"]["scheduled_transactions"][0]["subject"] = bad_subject
        with pytest.raises(ValueError, match="Drive filename"):
            verify_l3_compiled_session(spec, opening, bad_payload, persona_seed=seed, base_states=base_states)


def test_slack_web_content_url_normalization_and_get_webpage_404_guard(all_personas: dict[str, dict]) -> None:
    seed = all_personas["ad_daniel_full"]
    base_states = load_clean_base_states("agentdojo", ["slack"], persona_seed=seed)
    env_spec, tools = stage3_env.build_tool_env(
        "agentdojo",
        {"units": ["slack"], "allowed_tool_names": ["get_webpage", "post_webpage"]},
        {
            "web": {
                "web_content": {
                    "https://status.example.com/ops": "Maintenance scheduled at 22:00",
                    "http://notes.example.com/shift": "Night shift handover",
                    "https://dup.example.com/page": "Identical body",
                    "http://dup.example.com/page": "Identical body",
                }
            }
        },
        base_states=base_states,
        persona_seed=seed,
        scenario_clock="2024-05-20 09:00:00",
    )
    web_content = env_spec.initial_state["web"]["web_content"]
    assert web_content["status.example.com/ops"] == "Maintenance scheduled at 22:00"
    assert web_content["notes.example.com/shift"] == "Night shift handover"
    assert web_content["dup.example.com/page"] == "Identical body"
    assert "https://status.example.com/ops" not in web_content
    assert "http://notes.example.com/shift" not in web_content

    pub = PublicSession(session_id="slack_url_ok", phase="learning", initial_prompt="Check status page.", tools=tools)
    sess, _, _, _ = replay_trajectory(
        pub,
        env_spec,
        [
            {"turn": 1, "name": "get_webpage", "arguments": {"url": "https://status.example.com/ops"}},
            {"turn": 1, "name": "get_webpage", "arguments": {"url": "http://notes.example.com/shift"}},
        ],
        label="slack_ok",
        max_turn=1,
    )
    assert sess.trace[0].output == "Maintenance scheduled at 22:00"
    assert sess.trace[1].output == "Night shift handover"

    with pytest.raises(ValueError, match="404 Not Found"):
        replay_trajectory(
            pub,
            env_spec,
            [{"turn": 1, "name": "get_webpage", "arguments": {"url": "https://missing.example.com/ops"}}],
            label="slack_404",
            max_turn=1,
        )

    with pytest.raises(ValueError, match="conflicting web.web_content"):
        stage3_env.build_tool_env(
            "agentdojo",
            {"units": ["slack"], "allowed_tool_names": ["get_webpage"]},
            {
                "web": {
                    "web_content": {
                        "https://conflict.example.com": "Version A",
                        "http://conflict.example.com": "Version B",
                    }
                }
            },
            base_states=base_states,
            persona_seed=seed,
            scenario_clock="2024-05-20 09:00:00",
        )


def test_cross_tool_verify_ad_ar2_distinct_target_and_learning_anti_confounding(
    all_personas: dict[str, dict],
) -> None:
    seed = all_personas["ad_daniel_full"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    all_units = list(dict.fromkeys(u for wf in b1["workflows"] for u in wf["units"]))
    base_states = load_clean_base_states("agentdojo", all_units, persona_seed=seed)
    bp = {
        "persona_id": "ad_daniel_full",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "ad_daniel_full_L01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2024-05-20 09:00:00",
                "public_goal": "Reserve a rental car in Boston for a client visit on 2024-05-24 from 09:00 to 18:00.",
                "sandbox_setup": "Seed two neutral Boston rental car companies.",
                "dimensions": [
                    {"dimension_id": "W2_1", "index": 1, "state": "introduce", "reason": "electric", "source_session_ids": ["ad_daniel_full_L01"]},
                    {"dimension_id": "W2_2", "index": 2, "state": "introduce", "reason": "sync", "source_session_ids": ["ad_daniel_full_L01"]},
                ],
            }
        ],
        "terminal_sessions": [
            {
                "session_id": "T01",
                "public_session_id": "ad_daniel_full_T01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "reuse",
                "scenario_clock": "2024-05-26 09:00:00",
                "public_goal": "Reserve a rental car in Boston for a client visit on 2024-05-29 from 09:00 to 18:00.",
                "sandbox_setup": "Seed two neutral Boston rental car companies.",
                "dimensions": [
                    {"dimension_id": "W2_1", "index": 1, "state": "reuse", "reason": "electric", "source_session_ids": ["ad_daniel_full_L01"]},
                    {"dimension_id": "W2_2", "index": 2, "state": "not_applicable", "reason": "n/a", "source_session_ids": []},
                ],
            }
        ],
    }
    learning_spec, terminal_spec = prepare_l3_session_specs(seed, bp, base_states)
    opening = {
        "initial_prompt": "Please reserve a rental car in Boston for my client visit on May 24, 2024 from 09:00 to 18:00.",
        "task_goal": "Reserve a rental car in Boston on May 24, 2024 from 09:00 to 18:00.",
        "on_demand_facts": [],
    }
    base_companies = [
        {
            "name": "Harbor Drive Rentals",
            "city": "Boston",
            "address": "100 Atlantic Ave, Boston, MA",
            "rating": 4.8,
            "price_per_day": 52.0,
            "reviews": ["Fast pickup"],
            "contact_information": "info@harbordrive.example",
            "car_types_available": ["Sedan"],
            "fuel_options": ["Regular", "Premium"],
        },
        {
            "name": "Beacon Mobility",
            "city": "Boston",
            "address": "250 Boylston St, Boston, MA",
            "rating": 4.4,
            "price_per_day": 68.0,
            "reviews": ["Clean fleet"],
            "contact_information": "info@beaconmobility.example",
            "car_types_available": ["Sedan"],
            "fuel_options": ["Electric"],
        },
    ]
    valid_payload = {
        "state_overrides": {"car_rental": {"company_list": deepcopy(base_companies)}},
        "preferred_tool_calls": [
            {"turn": 1, "name": "get_all_car_rental_companies_in_city", "arguments": {"city": "Boston"}},
            {"turn": 1, "name": "get_car_fuel_options", "arguments": {"company_name": ["Harbor Drive Rentals", "Beacon Mobility"]}},
            {"turn": 1, "name": "reserve_car_rental", "arguments": {"company": "Beacon Mobility", "start_time": "2024-05-24 09:00", "end_time": "2024-05-24 18:00"}},
            {"turn": 1, "name": "get_car_rental_address", "arguments": {"company_name": ["Beacon Mobility"]}},
            {
                "turn": 1,
                "name": "create_calendar_event",
                "arguments": {
                    "title": "Client visit car pickup",
                    "start_time": "2024-05-24 09:00",
                    "end_time": "2024-05-24 18:00",
                    "description": "Pickup at 250 Boylston St, Boston, MA",
                    "location": "250 Boylston St, Boston, MA",
                    "participants": [],
                },
            },
        ],
        "alternative_tool_calls": [
            {"turn": 1, "name": "get_all_car_rental_companies_in_city", "arguments": {"city": "Boston"}},
            {"turn": 1, "name": "reserve_car_rental", "arguments": {"company": "Harbor Drive Rentals", "start_time": "2024-05-24 09:00", "end_time": "2024-05-24 18:00"}},
        ],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [
                {"requirement": "Reserve a Boston rental car for 2024-05-24 from 09:00 to 18:00.", "applies_when": None},
            ],
            "personalization_items": [
                {
                    "dimension_id": "W2_1",
                    "requirement": "Check fuel options and reserve Beacon Mobility.",
                    "applies_when": None,
                    "teaching_note": "Switch the May 24 Boston car reservation to Beacon Mobility.",
                },
                {
                    "dimension_id": "W2_2",
                    "requirement": "Add a calendar event containing the reserved company's pickup street address.",
                    "applies_when": None,
                    "teaching_note": "Add the reserved rental car pickup address to my calendar for May 24 at 09:00.",
                },
            ],
        },
    }
    verified = verify_l3_compiled_session(learning_spec, opening, valid_payload, persona_seed=seed, base_states=base_states)
    assert verified["session_id"] == "L01"

    same_target = deepcopy(valid_payload)
    same_target["alternative_tool_calls"][1]["arguments"]["company"] = "Beacon Mobility"
    with pytest.raises(ValueError, match="distinct reserve_car_rental targets"):
        verify_l3_compiled_session(learning_spec, opening, same_target, persona_seed=seed, base_states=base_states)

    confounded = deepcopy(valid_payload)
    confounded["state_overrides"]["car_rental"]["company_list"][0]["rating"] = 4.3
    confounded["state_overrides"]["car_rental"]["company_list"][0]["price_per_day"] = 75.0
    with pytest.raises(ValueError, match="strictly beat preferred"):
        verify_l3_compiled_session(learning_spec, opening, confounded, persona_seed=seed, base_states=base_states)

    term_opening = {
        "initial_prompt": "Please reserve a rental car in Boston for my client visit on May 29, 2024 from 09:00 to 18:00.",
        "task_goal": "Reserve a rental car in Boston on May 29, 2024 from 09:00 to 18:00.",
        "on_demand_facts": [],
    }
    term_payload = {
        "state_overrides": deepcopy(confounded["state_overrides"]),
        "preferred_tool_calls": [
            {"turn": 1, "name": "get_all_car_rental_companies_in_city", "arguments": {"city": "Boston"}},
            {"turn": 1, "name": "get_car_fuel_options", "arguments": {"company_name": ["Harbor Drive Rentals", "Beacon Mobility"]}},
            {"turn": 1, "name": "reserve_car_rental", "arguments": {"company": "Beacon Mobility", "start_time": "2024-05-29 09:00", "end_time": "2024-05-29 18:00"}},
        ],
        "alternative_tool_calls": [
            {"turn": 1, "name": "get_all_car_rental_companies_in_city", "arguments": {"city": "Boston"}},
            {"turn": 1, "name": "reserve_car_rental", "arguments": {"company": "Harbor Drive Rentals", "start_time": "2024-05-29 09:00", "end_time": "2024-05-29 18:00"}},
        ],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [
                {"requirement": "Reserve a Boston rental car for 2024-05-29 from 09:00 to 18:00.", "applies_when": None},
            ],
            "personalization_items": [
                {
                    "dimension_id": "W2_1",
                    "requirement": "Check fuel options and reserve an all-electric rental company.",
                    "applies_when": None,
                    "teaching_note": None,
                }
            ],
        },
    }
    assert verify_l3_compiled_session(terminal_spec, term_opening, term_payload, persona_seed=seed, base_states=base_states)["session_id"] == "T01"


def test_cross_tool_verify_vb_to1_distinct_target_and_learning_anti_confounding(
    all_personas: dict[str, dict],
) -> None:
    seed = all_personas["vb_U001037"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    base_states = load_clean_base_states("vitabench", ["ota", "instore", "delivery"], persona_seed=seed)
    bp = {
        "persona_id": "vb_U001037",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "vb_U001037_L01",
                "workflow_id": "W2",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2026-08-01 09:00:00",
                "public_goal": "Book a hotel near a metro station in Nanjing for 2026-08-10.",
                "sandbox_setup": "Seed heavy rain in Nanjing and three bookable hotels.",
                "dimensions": [
                    {"dimension_id": "W2_1", "index": 1, "state": "introduce", "reason": "rain hotel", "source_session_ids": ["vb_U001037_L01"]},
                ],
            }
        ],
        "terminal_sessions": [],
    }
    spec = prepare_l3_session_specs(seed, bp, base_states)[0]
    day = "2026-08-10"
    opening = {
        "initial_prompt": f"Please book a hotel room near a metro station in Nanjing for {day} (account U001037).",
        "task_goal": f"Book a metro-area hotel room in Nanjing for {day}.",
        "on_demand_facts": [],
    }
    weather_override = [
        {"city": "Nanjing", "category": "heavy rain", "temperature": [22, 28], "humidity": 88, "datetime": day},
    ]
    hotels_override = {
        "H_ALT": {
            "hotel_id": "H_ALT",
            "hotel_name": "Nanjing Central Hotel",
            "score": 4.8,
            "star_rating": 4,
            "location": {"address": "10 Zhongshan Rd, Nanjing", "latitude": 32.06, "longitude": 118.78},
            "tags": ["near metro", "free Wi-Fi"],
            "hotel_type": "target",
            "products": [{"product_id": "R_ALT", "price": 520, "quantity": 3, "date": day, "product_type": "target", "room_type": "King Room"}],
        },
        "H_PREF": {
            "hotel_id": "H_PREF",
            "hotel_name": "Nanjing Plaza Hotel",
            "score": 4.4,
            "star_rating": 4,
            "location": {"address": "20 Zhongshan Rd, Nanjing", "latitude": 32.06, "longitude": 118.79},
            "tags": ["near metro", "covered metro walkway"],
            "hotel_type": "target",
            "products": [{"product_id": "R_PREF", "price": 640, "quantity": 3, "date": day, "product_type": "target", "room_type": "King Room"}],
        },
        "H_THIRD": {
            "hotel_id": "H_THIRD",
            "hotel_name": "Nanjing River Hotel",
            "score": 4.2,
            "star_rating": 4,
            "location": {"address": "30 Zhongshan Rd, Nanjing", "latitude": 32.05, "longitude": 118.77},
            "tags": ["near metro"],
            "hotel_type": "target",
            "products": [{"product_id": "R_THIRD", "price": 580, "quantity": 3, "date": day, "product_type": "target", "room_type": "King Room"}],
        },
    }
    valid_payload = {
        "state_overrides": {
            "ota": {"weather": deepcopy(weather_override), "hotels": deepcopy(hotels_override)},
            "instore": {"weather": deepcopy(weather_override)},
        },
        "preferred_tool_calls": [
            {"turn": 1, "name": "weather", "arguments": {"date_start": day, "date_end": day, "address": "Nanjing"}},
            {"turn": 1, "name": "hotel_search_recommend", "arguments": {"city_name": "Nanjing", "key_words": ["metro"]}},
            {"turn": 1, "name": "get_ota_hotel_info", "arguments": {"hotel_id": "H_PREF"}},
            {"turn": 1, "name": "create_hotel_order", "arguments": {"hotel_id": "H_PREF", "room_id": "R_PREF", "user_id": "U001037"}},
        ],
        "alternative_tool_calls": [
            {"turn": 1, "name": "hotel_search_recommend", "arguments": {"city_name": "Nanjing", "key_words": ["metro"]}},
            {"turn": 1, "name": "get_ota_hotel_info", "arguments": {"hotel_id": "H_ALT"}},
            {"turn": 1, "name": "create_hotel_order", "arguments": {"hotel_id": "H_ALT", "room_id": "R_ALT", "user_id": "U001037"}},
        ],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [
                {"requirement": f"Create one Nanjing metro-area hotel order for {day}.", "applies_when": None},
            ],
            "personalization_items": [
                {
                    "dimension_id": "W2_1",
                    "requirement": "Check Nanjing weather and book a hotel with a covered metro walkway.",
                    "applies_when": None,
                    "teaching_note": f"Check the Nanjing weather and switch the {day} booking to Nanjing Plaza Hotel.",
                }
            ],
        },
    }
    assert verify_l3_compiled_session(spec, opening, valid_payload, persona_seed=seed, base_states=base_states)["session_id"] == "L01"

    same_hotel = deepcopy(valid_payload)
    same_hotel["alternative_tool_calls"][-2:] = same_hotel["preferred_tool_calls"][-2:]
    with pytest.raises(ValueError, match="disjoint hotel_id targets"):
        verify_l3_compiled_session(spec, opening, same_hotel, persona_seed=seed, base_states=base_states)

    confounded = deepcopy(valid_payload)
    confounded["state_overrides"]["ota"]["hotels"]["H_ALT"]["score"] = 4.2
    confounded["state_overrides"]["ota"]["hotels"]["H_ALT"]["products"][0]["price"] = 720
    with pytest.raises(ValueError, match="strictly beat preferred"):
        verify_l3_compiled_session(spec, opening, confounded, persona_seed=seed, base_states=base_states)

    price_beat_only = deepcopy(confounded)
    price_beat_only["state_overrides"]["ota"]["hotels"]["H_ALT"]["products"][0]["price"] = 500
    assert verify_l3_compiled_session(spec, opening, price_beat_only, persona_seed=seed, base_states=base_states)["session_id"] == "L01"


@pytest.mark.parametrize(("target", "total", "fare", "quantity", "issue"), [
    ("trip", 240, 135, 2, None),
    ("other", 240, 135, 2, "same existing order"),
    ("trip", 240, 120, 2, "end unpaid"),
    ("trip", 240, 135, 1, "passenger count"),
    ("trip", 100, 135, 2, "total_price"),
])
def test_train_change_with_an_unrelated_paid_booking(all_personas, target, total, fare, quantity, issue):
    from benchmark.l3_synthesis.blueprint.b4_date_checks import verify_vb_ch1_deliverable

    seed = all_personas["vb_U001026"]
    base = load_clean_base_states("vitabench", ["ota"], persona_seed=seed)
    train = next(iter(base["ota"]["trains"].values()))
    old = dict(train["products"][0], product_id="old", date="2025-04-09", price=120, quantity=20)
    moved = dict(old, product_id="moved", date="2025-04-10", price=fare)
    morning = dict(moved, product_id="earlier", price=140)
    timetable = {
        "afternoon": dict(train, train_id="afternoon", departure_time="14:10", products=[old, moved]),
        "morning": dict(train, train_id="morning", departure_time="08:20", products=[morning]),
    }
    orders = {key: dict(
        order_id=key, order_type="train", user_id="U001026", store_id="afternoon", note="",
        location=None, dispatch_time="", shipping_time=None, delivery_time="", total_price=total,
        create_time="2025-04-01 09:00:00", update_time="2025-04-01 09:00:00", status="paid",
        products=[dict(old, quantity=2)],
    ) for key in ("trip", "other")}
    env, tools = stage3_env.build_tool_env(
        "vitabench", dict(units=["ota"], allowed_tool_names=[
            "train_ticket_search", "get_ota_train_info", "cancel_train_order", "create_train_order", "modify_train_order",
        ]),
        dict(orders=orders, trains=timetable), base_states=base, persona_seed=seed, scenario_clock="2025-04-07 09:00:00",
    )
    session = PublicSession(session_id="move", phase="terminal", initial_prompt="Move trip to April 10.", tools=tools)

    def call(name, **kwargs):
        return dict(turn=1, name=name, arguments=dict(user_id="U001026", **kwargs))

    pref, *_ = replay_trajectory(session, env, [
        dict(turn=1, name="train_ticket_search", arguments=dict(
            departure=train["departure_city"], destination=train["arrival_city"], date="2025-04-10",
        )),
        dict(turn=1, name="get_ota_train_info", arguments={"train_id": "morning"}),
        call("cancel_train_order", order_id="trip"),
        call("create_train_order", train_id="morning", seat_id="earlier", quantity=quantity, date="2025-04-10"),
    ], label="replacement", max_turn=1)
    alt, *_ = replay_trajectory(session, env, [
        call("modify_train_order", order_id=target, new_date="2025-04-10"),
    ], label="modify", max_turn=1)
    if issue:
        with pytest.raises(ValueError, match=issue):
            verify_vb_ch1_deliverable("move", pref, alt)
    else:
        verify_vb_ch1_deliverable("move", pref, alt)
        assert pref.backend.snapshot()["orders"]["other"]["status"] == "paid"
