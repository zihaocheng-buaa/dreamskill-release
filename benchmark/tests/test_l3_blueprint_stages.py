"""Offline deterministic tests for Level 3 blueprint B1/B2 pre-checks, base-state sanitization, and B3 3-state timelines."""

from __future__ import annotations

import json
import pytest

from benchmark.l3_synthesis import stage3_env
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b3_compile import compile_l3_blueprint
from benchmark.l3_synthesis.blueprint.b3_timeline import (
    _workflow_markdown,
    assign_scenario_clocks,
    validate_l3_workflow_terminal,
    validate_l3_workflow_timeline,
)
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states, summarize_clean_states
from benchmark.l3_synthesis.blueprint.templates_ad import BEHAVIOR_KINDS


@pytest.fixture(scope="module")
def all_personas() -> dict[str, dict]:
    return discover_l3_personas(backend="all")


def test_delivery_product_shape_includes_quantity_even_when_absent_from_catalog(all_personas):
    states = load_clean_base_states("vitabench", ["delivery", "ota"], persona_seed=all_personas["vb_U001037"])
    for store in states["delivery"]["stores"].values():
        for product in store["products"]:
            product.pop("quantity", None)
    for units in (["delivery"], ["delivery", "ota"]):
        summary = summarize_clean_states(states, units)
        delivery = summary if len(units) == 1 else summary["delivery"]
        assert delivery["stores"]["sample_record"]["products"]["sample_item"]["quantity"] == "int"


def test_clean_base_states_sanitize_vitabench_history_and_agentdojo_david(all_personas: dict[str, dict]) -> None:
    vb_seed = all_personas["vb_U001037"]
    vb_states = load_clean_base_states("vitabench", ["delivery", "instore", "ota"], persona_seed=vb_seed)
    for unit in ("delivery", "instore", "ota"):
        assert vb_states[unit]["orders"] == {}
        assert "Sugar-free Oolong Tea" not in json.dumps(vb_states[unit], ensure_ascii=False)
    assert vb_states["instore"]["books"] == {}
    assert vb_states["instore"]["reservations"] == {}

    summary = summarize_clean_states(vb_states, ["delivery", "instore", "ota"])
    assert "sample_record" in summary["ota"]["orders"]

    seeded_order = {
        "INJ_T1": {
            "order_id": "INJ_T1",
            "order_type": "train",
            "user_id": "U001037",
            "store_id": "TR_TEST",
            "note": "",
            "location": {"address": "Station", "longitude": 120.0, "latitude": 30.0},
            "dispatch_time": "",
            "shipping_time": 0,
            "delivery_time": "",
            "total_price": 120.0,
            "create_time": "2024-06-10 08:00:00",
            "update_time": "2024-06-10 08:00:00",
            "status": "paid",
            "products": [{"product_id": "P_TR_1", "price": 120.0, "quantity": 1, "date": "2024-06-15", "seat_type": "second class seat"}],
        }
    }
    spec, _ = stage3_env.build_tool_env(
        "vitabench",
        {"units": ["ota"], "allowed_tool_names": ["get_train_order_detail"]},
        {"orders": seeded_order},
        base_states={"ota": vb_states["ota"]},
        persona_seed=vb_seed,
        scenario_clock="2024-06-12 09:00:00",
    )
    assert "INJ_T1" in spec.initial_state["orders"]

    ad_seed = all_personas["ad_sofia_finance"]
    ad_states = load_clean_base_states("agentdojo", ["workspace"], persona_seed=ad_seed)
    inbox_blob = json.dumps(ad_states["workspace"]["inbox"], ensure_ascii=False)
    assert "Hi David" not in inbox_blob
    assert "Hi Leo" in inbox_blob


def test_workflow_brief_names_the_personas_actual_contacts(all_personas):
    b1, b2 = precheck_persona_b1_b2(all_personas["ad_sofia_finance"])
    brief = _workflow_markdown(b1, b1["workflows"][2], b2[2])
    contacts = b1["identity_spec"]
    for text in ("Leo Hart <leo.hart@bluesparrowtech.com>", "Ada Bell <ada.bell@example.org>",
                 contacts["archive_email"], contacts["team_channel"], *contacts["slack_handles"].values()):
        assert text in brief


def test_all_ten_personas_and_27_templates_pass_b1_b2_precheck(all_personas: dict[str, dict]) -> None:
    assert len(all_personas) == 10
    ad_ids = [pid for pid, p in all_personas.items() if p["backend"] == "agentdojo"]
    vb_ids = [pid for pid, p in all_personas.items() if p["backend"] == "vitabench"]
    assert len(ad_ids) == 5 and len(vb_ids) == 5

    template_ids: set[str] = set()
    behavior_kinds: set[str] = set()
    for pid, seed in all_personas.items():
        b1, b2_list = precheck_persona_b1_b2(seed)
        assert b1["persona_id"] == pid
        assert len(b1["workflows"]) == 4
        assert sum(len(row["dimensions"]) for row in b2_list) == 10
        for row in b2_list:
            assert len(row["dimensions"]) >= 2
            for dim in row["dimensions"]:
                template_ids.add(dim["template_id"])
                behavior_kinds.add(dim["behavior_kind"])
                assert not (set(dim["deferred_tools"]) & {
                    "pay_train_order", "pay_hotel_order", "pay_flight_order",
                    "pay_delivery_order", "pay_instore_order", "pay_attraction_order",
                })

    assert len({t for t in template_ids if t.startswith("AD-")}) == 15
    assert len({t for t in template_ids if t.startswith("VB-")}) == 12
    assert len(template_ids) == 27
    assert behavior_kinds == set(BEHAVIOR_KINDS)


@pytest.mark.parametrize("pid", ["ad_daniel_full", "ad_owen_consulting"])
def test_client_visit_selection_includes_booking_and_its_established_sync(all_personas, pid):
    _, workflows = precheck_persona_b1_b2(all_personas[pid])
    dims = next(w["dimensions"] for w in workflows if w["dimensions"][0]["template_id"] == "AD-AR2")

    def occasion(goal, *states):
        return dict(public_goal=goal, sandbox_setup="Distinct providers and availability",
                    dimensions=[dict(index=i, state=state) for i, state in enumerate(states, 1)])

    both = occasion("Choose and reserve for a client visit", "reuse", "reuse")
    named = occasion("Reserve a specific provider for a client visit", "not_applicable", "reuse")
    select_only = occasion("Recommend a provider without making a booking", "reuse", "not_applicable")
    validate_l3_workflow_terminal(dict(sessions=[both, named]), 2, set(), dims)
    with pytest.raises(ValueError, match="AD-SY1"):
        validate_l3_workflow_terminal(dict(sessions=[both, select_only]), 2, set(), dims)
    learning = [
        occasion("Book for the first visit", "introduce"),
        occasion("Book for the next visit", "reuse", "introduce"),
        both, named,
    ]
    validate_l3_workflow_timeline(dict(sessions=learning), dims)
    with pytest.raises(ValueError, match="AD-SY1"):
        validate_l3_workflow_timeline(dict(sessions=[*learning, select_only]), dims)


def test_b3_timeline_enforces_3_state_monotonicity_and_ungated_write_bound_intro(all_personas: dict[str, dict]) -> None:
    seed = all_personas["ad_lin_exec"]
    b1, b2_list = precheck_persona_b1_b2(seed)
    w1_dims = b2_list[0]["dimensions"]

    with pytest.raises(ValueError, match="non-gate preferences"):
        validate_l3_workflow_timeline(
            {
                "sessions": [
                    {
                        "public_goal": "Schedule Q2 board briefing today",
                        "sandbox_setup": "Morning calendar slot",
                        "dimensions": [
                            {"index": 2, "state": "introduce"},
                            {"index": 4, "state": "introduce"},
                        ],
                    },
                    {
                        "public_goal": "Schedule Q3 forecast briefing",
                        "sandbox_setup": "Afternoon calendar slot",
                        "dimensions": [
                            {"index": 1, "state": "introduce"},
                            {"index": 2, "state": "reuse"},
                            {"index": 3, "state": "introduce"},
                            {"index": 4, "state": "reuse"},
                        ],
                    },
                    {
                        "public_goal": "Schedule a procurement briefing",
                        "sandbox_setup": "A free afternoon after a meeting",
                        "dimensions": [{"index": i, "state": "reuse"} for i in range(1, 5)],
                    },
                ]
            },
            w1_dims,
        )

    with pytest.raises(ValueError, match="before it is introduced|cannot replace"):
        validate_l3_workflow_timeline(
            {
                "sessions": [
                    {
                        "public_goal": "Goal A",
                        "sandbox_setup": "Setup A",
                        "dimensions": [{"index": 2, "state": "replace"}],
                    },
                    {
                        "public_goal": "Goal B",
                        "sandbox_setup": "Setup B",
                        "dimensions": [{"index": 2, "state": "reuse"}],
                    },
                ]
            },
            w1_dims,
        )

    learnings = []
    terminals = []
    for row in b2_list:
        wid = row["workflow_id"]
        dims = row["dimensions"]
        n = len(dims)
        indices = sorted(range(1, n + 1), key=lambda i: dims[i - 1]["behavior_kind"] == "autonomy_gate")
        s_rows = []
        for step in range(n + 3):
            s_rows.append({
                "public_goal": f"{wid} learning step {step + 1} goal",
                "sandbox_setup": "Seed the targets for this step",
                "dimensions": [
                    {"index": i, "state": "introduce" if j == step else "reuse"}
                    for j, i in enumerate(indices) if j <= step
                ],
            })
        validate_l3_workflow_timeline({"sessions": s_rows}, dims)
        t_rows = [{
            "public_goal": f"{wid} terminal evaluation goal",
            "sandbox_setup": "Terminal setup",
            "dimensions": [{"index": i, "state": "reuse"} for i in range(1, n + 1)],
        }]
        validate_l3_workflow_terminal({"sessions": t_rows}, n, {s["public_goal"].casefold() for s in s_rows}, dims)
        for idx, s in enumerate(s_rows, 1):
            s["workflow_step"] = idx
            for d in s["dimensions"]:
                d["dimension_id"] = f"{wid}_{d['index']}"
        t_rows[0]["workflow_step"] = 1
        for d in t_rows[0]["dimensions"]:
            d["dimension_id"] = f"{wid}_{d['index']}"
        learnings.append({"workflow_id": wid, "sessions": s_rows})
        terminals.append({"workflow_id": wid, "sessions": t_rows})

    bp = compile_l3_blueprint(b1, b2_list, learnings, terminals)
    assert len(bp["learning_sessions"]) == 22
    clocks = [s["scenario_clock"] for s in [*bp["learning_sessions"], *bp["terminal_sessions"]]]
    assert clocks == sorted(clocks) and len(set(clocks)) == len(clocks)
    for t_sess in bp["terminal_sessions"]:
        for d in t_sess["dimensions"]:
            assert len(d["source_session_ids"]) >= 3


def test_two_weekend_bookings_never_resolve_to_the_same_saturday():
    ledger = {"W2_2": {"template_id": "VB-AG1"}}
    rows = [{"dimensions": [{"dimension_id": "W2_2", "state": state}]}
            for state in ("introduce", "not_applicable", "reuse", "reuse")]
    b1 = dict(profile=dict(sandbox_clocks={"ota": "2025-10-06 10:00:00"}))
    assign_scenario_clocks(b1, ledger, rows[:3], rows[3:])
    assert [row["scenario_clock"][:10] for row in rows] == ["2025-10-06", "2025-10-08", "2025-10-13", "2025-10-20"]


def test_action_rules_stay_private_and_follow_the_selected_slots(all_personas):
    from benchmark.l3_synthesis.blueprint.b4_session_io import action_requirements, build_opening_markdown
    from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs

    seed = all_personas["ad_daniel_full"]
    b1, b2 = precheck_persona_b1_b2(seed)
    states = load_clean_base_states("agentdojo", ["workspace", "slack", "travel"], persona_seed=seed)
    slots = [("W1", [1, 4]), ("W1", [3]), ("W2", [2]), ("W3", [1, 2])]
    rows = []
    for i, (wid, dims) in enumerate(slots, 1):
        rows.append(dict(
            session_id=f"T{i:02}", public_session_id=f"ad_daniel_full_T{i:02}", workflow_id=wid,
            session_kind="reuse", scenario_clock="2024-05-16 09:00:00", public_goal="Notify my colleague.",
            sandbox_setup="", dimensions=[
                dict(dimension_id=f"{wid}_{dim}", state="reuse", source_session_ids=["L01"]) for dim in dims
            ],
        ))
    bp = dict(b1=b1, b2=b2, learning_sessions=[], terminal_sessions=rows)
    specs = prepare_l3_session_specs(seed, bp, states)
    meeting, document, booking, notice = [" ".join(action_requirements(s)) for s in specs]
    assert "overlap" in meeting and "without a proposal" in meeting
    assert "list_files" in document and "without a proposal" not in document
    assert "after" in booking and "address" in booking
    assert "unique decimal strings" in booking and "initial_events" in booking
    assert "channel" in notice and "list_files" not in notice
    assert "sender as 'bot'" in notice and "no sender argument" in notice
    public = build_opening_markdown(specs[-1])
    identifiers = public.split("## Required Public Identifiers")[1]
    assert b1["identity_spec"]["slack_handles"]["Bob"] in identifiers
    assert b1["identity_spec"]["slack_handles"]["Alice"] not in identifiers
    assert all(rule not in public for rule in action_requirements(specs[-1]))


def test_vitabench_corrections_follow_the_actual_order_only_in_learning(all_personas):
    from benchmark.l3_synthesis.blueprint.b4_prompts import VITA_CANCEL_NOTE, VITA_CHANNEL_NOTE
    from benchmark.l3_synthesis.blueprint.b4_session_io import action_requirements

    b1, b2 = precheck_persona_b1_b2(all_personas["vb_U001037"])
    workflows = {w["workflow_id"]: w for w in b1["workflows"]}
    seen = set()
    for row in b2:
        wf = workflows[row["workflow_id"]]
        for slot in row["dimensions"]:
            gate = slot["behavior_kind"] == "autonomy_gate"
            spec = dict(b1=b1, units=wf["units"], allowed_tool_names=wf["allowed_tool_names"],
                        active_slots=[slot], has_active_gate=gate, phase="learning")
            rules = action_requirements(spec)
            assert (VITA_CANCEL_NOTE in rules) == gate
            assert (VITA_CHANNEL_NOTE in rules) == (slot["template_id"] == "VB-CH2")
            seen.update(rules)
            terminal = action_requirements(dict(spec, phase="terminal"))
            assert VITA_CANCEL_NOTE not in terminal and VITA_CHANNEL_NOTE not in terminal
    assert {VITA_CANCEL_NOTE, VITA_CHANNEL_NOTE} <= seen


def test_vitabench_sandbox_prompt_preserves_map_and_list_shapes_and_active_account(all_personas):
    from benchmark.l3_synthesis.blueprint.b4_prompts import VITA_DELIVERY, VITA_DINING, VITA_TRAVEL_LEGS
    from benchmark.l3_synthesis.blueprint.b4_session_io import (
        action_requirements, build_opening_markdown, build_sandbox_markdown,
    )
    from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs

    seed = all_personas["vb_U001037"]
    b1, b2 = precheck_persona_b1_b2(seed)
    states = load_clean_base_states("vitabench", ["delivery", "instore", "ota"], persona_seed=seed)
    rows = []
    for i, wf in enumerate(b1["workflows"], 1):
        wid = wf["workflow_id"]
        rows.append(dict(
            session_id=f"L{i:02}", public_session_id=f"vb_U001037_L{i:02}", workflow_id=wid,
            session_kind="teach_or_evolve", scenario_clock="2025-09-17 09:00:00",
            public_goal=wf["name"], sandbox_setup="Use this account's booking.",
            dimensions=[dict(dimension_id=f"{wid}_1", state="introduce", source_session_ids=[f"vb_U001037_L{i:02}"])],
        ))
    bp = dict(b1=b1, b2=b2, learning_sessions=rows, terminal_sessions=[])
    tables = {}
    for spec in prepare_l3_session_specs(seed, bp, states):
        text = build_sandbox_markdown(spec, {"initial_prompt": spec["public_goal"]})
        opening = build_opening_markdown(spec)
        rules = action_requirements(spec)
        assert VITA_DELIVERY not in opening and VITA_DINING not in opening
        assert (VITA_DELIVERY in rules) == ("delivery" in spec["units"])
        assert (VITA_TRAVEL_LEGS in opening) == ("create_train_order" in spec["allowed_tool_names"])
        assert (VITA_TRAVEL_LEGS in rules) == (VITA_TRAVEL_LEGS in opening)
        examples = text.split("## Base State Summary", 1)[1]
        shape = json.loads(examples[examples.index("\n{"):])
        assert not any(key in examples for key in ('"sample_item"', '"sample_id"', '"sample_record"', '"size"'))
        if "hotel_search_recommend" in spec["allowed_tool_names"]:
            assert "nonempty key_words" in examples
        if "modify_train_order" in spec["allowed_tool_names"]:
            assert "store_id" in examples and "unconsumed" in examples
            assert "instore_shop_search_recommend" in spec["allowed_tool_names"]
        if "instore_book" in spec["allowed_tool_names"]:
            assert "instore_product_search_recommend" in spec["allowed_tool_names"]
        if spec["units"] == ["instore"]:
            assert "CNY per guest" in text and "seating at HH:MM" in text
        assert "including before a premature action" in text
        tables.update(shape if len(spec["units"]) > 1 else {spec["units"][0]: shape})
    for unit, catalog in (("delivery", "stores"), ("instore", "shops"), ("ota", "trains")):
        shape = tables[unit]
        assert isinstance(shape[catalog], dict) and isinstance(shape["orders"], dict)
        assert isinstance(next(iter(shape[catalog].values()))["products"], list)
        order = shape["orders"]["<id>"]
        assert isinstance(order["products"], list) and order["user_id"] == "U001037"
    assert tables["instore"]["reservations"]["<id>"]["customer_id"] == "U001037"
    assert all(not state["orders"] for state in states.values())
