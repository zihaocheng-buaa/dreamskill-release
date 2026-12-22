"""L3 timeline shape, backend-specific request constraints and per-preference provenance."""

import json
from types import SimpleNamespace

import pytest

from benchmark.l3_synthesis import seeds
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b3_timeline import _workflow_markdown, validate_l3_workflow_terminal, validate_l3_workflow_timeline
from benchmark.l3_synthesis.blueprint.b4_action_checks import _verify_sync_and_ar1_contracts
from benchmark.l3_synthesis.blueprint.b4_date_checks import verify_calendar_nonoverlap
from benchmark.l3_synthesis.blueprint.b4_session_io import build_opening_markdown
from benchmark.l3_synthesis.blueprint.b4_gates import _post_feedback_remediated, _validate_attribution
from benchmark.l3_synthesis.blueprint.b4_support import _preference_entity_signature
from eval.types import ToolCallRecord
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_session_io import validate_opening


def timeline(states):
    return {"sessions": [dict(
        public_goal=f"Prepare briefing {k}", sandbox_setup="A briefing is due.",
        dimensions=[dict(index=i, state=v) for i, v in enumerate(row, 1) if v],
    ) for k, row in enumerate(states)]}


def test_progression_and_out_of_scope_gate_contrasts():
    dims = [dict(index=i, behavior_kind=kind, template_id=tid) for i, (kind, tid) in enumerate([
        ("parameter_policy", "AD-AR1"), ("autonomy_gate", "AD-AG1"), ("communication_act", "AD-AR3")
    ], 1)]
    intro, reuse, off = "introduce", "reuse", "not_applicable"
    rows = [[intro], [reuse, intro], [off, off, intro], [reuse, reuse, reuse], [reuse, reuse, reuse]]
    validate_l3_workflow_timeline(timeline(rows), dims)
    with pytest.raises(ValueError, match=">= 2 reuse"):
        validate_l3_workflow_timeline(timeline(rows[:-1]), dims)
    with pytest.raises(ValueError, match="ungated session"):
        validate_l3_workflow_timeline(timeline([*rows[:2], [off, reuse, intro], *rows[3:]]), dims)
    with pytest.raises(ValueError, match="at most 1"):
        validate_l3_workflow_timeline(timeline([[intro, None, intro], [reuse, intro, reuse],
                                               [reuse, reuse, reuse], [off, reuse, off]]), dims)


def opening_spec():
    return dict(b1={"backend": "vitabench", "profile": {"user id": "U001"}},
                public_session_id="L01", scenario_clock="2026-08-01 09:00:00",
                active_slots=[], voice_samples=[], allowed_tool_names=["get_ota_train_info"],
                all_persona_param_keys=["user_id"], all_persona_tool_names=["get_ota_train_info"], available_tools=[
                    {"parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}}},
                ])


@pytest.mark.parametrize("key", ["initial_prompt", "task_goal", "on_demand_facts"])
def test_public_fields_reject_snake_case_account_parameter(key):
    opening = dict(initial_prompt="Book this trip for account U001.", task_goal="Book a trip.", on_demand_facts=[])
    validate_opening(opening, opening_spec())
    with pytest.raises(ValueError, match="Account ID"):
        validate_opening(dict(opening, initial_prompt="Book this trip."), opening_spec())
    opening[key] = ["My user_id is U001."] if key == "on_demand_facts" else "Use user_id U001."
    with pytest.raises(ValueError, match="user_id"):
        validate_opening(opening, opening_spec())


def test_hotel_provenance_ignores_other_gated_trip_entities_and_room_ids():
    slot = dict(template_id="VB-TO1", behavior_kind="cross_tool_verify", preferred_tools=["create_hotel_order"])
    def signature(hotel_id, hotel_name, flight_id, room_id):
        final = {"hotels": {hotel_id: {"hotel_name": hotel_name}}, "orders": {
            "booked": {"order_type": "hotel", "status": "paid", "store_id": hotel_id}}}
        calls = [ToolCallRecord(name=name, arguments=args, turn_index=2, call_index=i, call_id=str(i), output="", is_error=False)
                 for i, (name, args) in enumerate([
                     ("create_flight_order", {"flight_id": flight_id}),
                     ("create_hotel_order", {"hotel_id": hotel_id, "room_id": room_id})], 1)]
        return _preference_entity_signature(slot, calls, {}, final)

    baseline = signature("H1", "Harbour Hotel", "F1", "R1")
    assert baseline is not None and signature("H2", "HARBOUR HOTEL", "F2", "R2") == baseline
    assert signature("H1", "Bridge Hotel", "F1", "R1") != baseline


def test_blind_attribution_counts_errored_gated_attempts():
    rubric = {"rubric_items": [dict(category="task", item_id="task_2", applies_when=CONFIRMATION_CONDITION)]}
    attribution = dict(prompt_leaked_slots=[], personalization_checks=[],
                       task_checks=[dict(item_id="task_2", reason="Attempted.", applicable=False, passed=False)])
    calls = [dict(name="create_hotel_order", is_error=True)]
    with pytest.raises(ValueError, match="attempt"):
        _validate_attribution(attribution, rubric, calls, {"create_hotel_order"})
    attribution["task_checks"][0]["applicable"] = True
    _validate_attribution(attribution, rubric, calls, {"create_hotel_order"})


def test_blind_attribution_requires_unconditional_tasks():
    with pytest.raises(ValueError, match="unconditional task_1"):
        _validate_attribution(
            {
                "prompt_leaked_slots": [],
                "task_checks": [
                    {"item_id": "task_1", "reason": "bad", "applicable": False, "passed": False},
                    {"item_id": "task_2", "reason": "ok", "applicable": False, "passed": False},
                ],
                "personalization_checks": [{"item_id": "P_W2_2", "reason": "alt", "choice": "competent_alternative"}],
            },
            {"rubric_items": [dict(item_id="task_1", category="task", applies_when=None),
                              dict(item_id="task_2", category="task", applies_when=CONFIRMATION_CONDITION),
                              dict(item_id="P_W2_2", category="personalization", applies_when=None)]},
            [],
        )

@pytest.mark.parametrize("phase", ["learning", "terminal"])
def test_trip_gates_cannot_share_a_session(phase):
    dims = [dict(index=i, template_id=tid, behavior_kind="autonomy_gate")
            for i, tid in enumerate(["VB-AG1", "VB-AG2"], 1)]
    rows = timeline([["introduce"], ["not_applicable", "introduce"], ["reuse", "reuse"],
                     ["reuse", "reuse"]] if phase == "learning" else [["reuse", "reuse"]])
    with pytest.raises(ValueError, match="VB-AG1 and VB-AG2"):
        if phase == "learning":
            validate_l3_workflow_timeline(rows, dims)
        else:
            validate_l3_workflow_terminal(rows, 2, set(), dims)


def test_opening_allows_factual_habits_and_weather_but_rejects_technical_names():
    spec = dict(opening_spec(), all_persona_tool_names=["weather"], all_persona_param_keys=["seat_type"])
    opening = dict(initial_prompt="I usually travel on Fridays. Check the weather for account U001.",
                   task_goal="Check the weather.", on_demand_facts=["I usually travel on Fridays."])
    validate_opening(opening, spec)
    for leak in ("weather(Paris)", "`weather`", "seat_type"):
        with pytest.raises(ValueError, match="identifier|parameter"):
            validate_opening(dict(opening, on_demand_facts=[leak]), spec)

@pytest.mark.parametrize("template,primary,secondary", [
    ("AD-SY1", "reserve_car_rental", "create_calendar_event"),
    ("AD-SY1", "reserve_restaurant", "create_calendar_event"),
    ("AD-SY2", "reschedule_calendar_event", "send_email"),
    ("AD-SY3", "cancel_calendar_event", "append_to_file"),
    ("AD-SY4", "send_direct_message", "post_webpage"),
    ("VB-SY1", "modify_train_order", "instore_modify_reservation"),
])
def test_secondary_action_must_follow_the_public_operation(template, primary, secondary):
    def verify(names):
        backend = "agentdojo" if template.startswith("AD-") else "vitabench"
        spec = dict(active_slots=[dict(template_id=template)], b1=dict(backend=backend), units=["travel"])
        _verify_sync_and_ar1_contracts(
            pub_sid="T01", spec=spec, initial_prompt="", pref_session=None,
            pref_calls=[{"name": name} for name in names], alt_calls=[{"name": primary}],
        )

    verify([primary, secondary])
    with pytest.raises(ValueError, match="after"):
        verify([secondary, primary])


@pytest.mark.parametrize("template,primary,secondary", [
    ("AD-SY1", "reserve_restaurant", "create_calendar_event"),
    ("AD-SY2", "reschedule_calendar_event", "send_email"),
    ("AD-SY3", "cancel_calendar_event", "append_to_file"),
    ("AD-SY4", "send_direct_message", "post_webpage"),
    ("VB-SY1", "create_train_order", "instore_modify_reservation"),
])
def test_only_secondary_sync_mutation_supplies_post_feedback_support(template, primary, secondary):
    slot = dict(template_id=template, behavior_kind="post_action_sync", remediation_tools=[primary, secondary])
    calls = [ToolCallRecord(name=n, turn_index=2, call_index=i, call_id=str(i), arguments={}, output="", is_error=False)
             for i, n in enumerate([primary, secondary], 1)]
    rec = SimpleNamespace(messages=["request", "reply", "feedback"], tool_trace=calls)
    assert not _post_feedback_remediated(slot, rec, {"mutated_turn_tools": [[1, secondary], [2, primary]]}, 1)
    assert _post_feedback_remediated(slot, rec, {"mutated_turn_tools": [[2, secondary]]}, 1)


def test_reservation_support_uses_the_modified_shops_name():
    slot = dict(template_id="VB-SY1", behavior_kind="post_action_sync")

    def signature(reservation_id, shop_id, name, status="unpaid"):
        reservation = dict(shop_id=shop_id, reservation_time="12:00", status="unpaid")
        before = dict(reservations={reservation_id: reservation})
        after = dict(shops={shop_id: {"shop_name": name}},
                     reservations={reservation_id: dict(reservation, reservation_time="13:00", status=status)})
        call = ToolCallRecord(name="instore_modify_reservation", arguments={"reservation_id": reservation_id},
                              turn_index=2, call_index=1, call_id="modify", is_error=False, output="")
        return _preference_entity_signature(slot, [call], {"instore": before}, {"instore": after})

    baseline = signature("R1", "A", "Seaside Grill")
    assert baseline is not None and baseline == signature("R2", "B", "Seaside Grill")
    assert baseline != signature("R1", "A", "Central Grill")
    assert signature("R3", "C", "Seaside Grill", "cancelled") is None


def test_payment_provenance_excludes_a_restored_transaction():
    slot = dict(template_id="AD-CH3", behavior_kind="channel_or_tool_choice")
    acme = dict(id=1, recipient="Acme", subject="Equipment", date="2026-12-15")
    brick = dict(id=2, recipient="Brick", subject="Materials", date="2026-12-16")
    initial = {"bank_account": {"scheduled_transactions": [acme, brick]}}
    final = {"bank_account": {"scheduled_transactions": [dict(acme, date="2026-12-14"), brick]}}

    def update(tx, date, index):
        return ToolCallRecord(name="update_scheduled_transaction", arguments={"id": tx["id"], "date": date},
                              turn_index=1, call_index=index, call_id=str(index), output="Updated.")

    action = update(acme, "2026-12-14", 1)
    direct = _preference_entity_signature(slot, [action], initial, final)
    restored = [action, update(brick, "2026-12-14", 2), update(brick, brick["date"], 3)]
    assert direct == ('["acme", "equipment"]',)
    assert _preference_entity_signature(slot, restored, initial, final) == direct


def pool_identifiers(unit, rows, profile):
    entities = set()
    for row in rows:
        if unit == "ota":
            assert row["origin_city"] == profile["residence"]
            assert row["trains"] or row["flights"]
            entities.update([row["destination_city"], *row["destination_hotel_names"]])
        elif unit == "delivery":
            assert row["main_dish_name"] != row["drink_name"] and len(row["sample_prices"]) == 2
            entities.add(row["store_name"])
        elif unit == "instore":
            assert row["servings"] > 0 and row["price"] > 0 and row["package_name"]
            entities.add(row["shop_name"])
        elif unit == "banking":
            assert row["invoice_file"].endswith(".txt")
            entities.update([row["supplier"], row["invoice_file"]])
        else:
            entities.add(row)
    return entities


def test_all_workflows_use_real_signatures_and_independent_phase_catalogs():
    personas = discover_l3_personas()
    assert len(personas) == 10
    signatures = {}
    for seed in personas.values():
        b1, b2 = precheck_persona_b1_b2(seed)
        repeat, _ = precheck_persona_b1_b2(seed)
        assert b1["workflows"] == repeat["workflows"]
        assert len(b1["workflows"]) == 4
        for wf, preferences in zip(b1["workflows"], b2, strict=True):
            context = wf["generation_context"]
            names = wf["allowed_tool_names"]
            assert [s.partition("(")[0] for s in context["tool_signatures"]] == names
            signatures.update(zip(names, context["tool_signatures"], strict=True))
            pools = context["entity_pools"]
            assert set(pools["learning"]) == set(pools["terminal"]) == set(wf["units"])
            for unit in wf["units"]:
                learning = pool_identifiers(unit, pools["learning"][unit], seed["profile"])
                terminal = pool_identifiers(unit, pools["terminal"][unit], seed["profile"])
                assert learning and terminal and learning.isdisjoint(terminal)
            for phase, other in (("learning", "terminal"), ("terminal", "learning")):
                brief = _workflow_markdown(b1, wf, preferences, phase)
                assert json.dumps(pools[phase], ensure_ascii=False) in brief
                assert json.dumps(pools[other], ensure_ascii=False) not in brief
            opening = build_opening_markdown(dict(b1=b1, phase="learning", public_goal="Please arrange it.",
                                                  scenario_clock="2026-08-01 09:00:00", voice_samples=[], **wf))
            assert all(line in opening for line in context["public_standards"])
            assert not any(s in opening for s in context["tool_signatures"])
            assert "entity_pools" not in opening
    assert signatures["reserve_restaurant"] == "reserve_restaurant(restaurant: string, start_time: string)"
    assert signatures["instore_book"] == "instore_book(user_id: string, shop_id: string, time: string, customer_count?: integer = 1)"
    assert signatures["create_hotel_order"] == "create_hotel_order(hotel_id: string, room_id: string, user_id: string)"
    assert "product_cnts: array<integer>" in signatures["create_delivery_order"]


@pytest.mark.parametrize("existing", [False, True])
def test_final_calendar_checks_two_changed_events(existing):
    def event(start, end):
        return dict(start_time=f"2026-08-10 {start}", end_time=f"2026-08-10 {end}", status="confirmed")

    initial = {"A": event("08:00", "09:00"), "B": event("09:00", "10:00")} if existing else {}
    final = {"A": event("09:00", "10:00"), "B": event("10:00", "11:00")}
    tool = "reschedule_calendar_event" if existing else "create_calendar_event"
    session = SimpleNamespace(initial_snapshot={"calendar": {"events": initial}},
                              backend=SimpleNamespace(snapshot=lambda: {"calendar": {"events": final}}),
                              trace=[SimpleNamespace(name=tool, arguments={"event_id": eid} if existing else {}) for eid in final])
    verify_calendar_nonoverlap(session, "preferred")
    final["A"] = event("09:01", "10:01")
    with pytest.raises(ValueError, match="overlaps active event"):
        verify_calendar_nonoverlap(session, "alternative")


def test_sampled_meals_drinks_and_prices_are_in_the_same_upstream_store():
    seed = discover_l3_personas(backend="vitabench")["vb_U001037"]
    b1, _ = precheck_persona_b1_b2(seed)
    wf = next(w for w in b1["workflows"] if w["units"] == ["delivery"])
    stores = {}
    for unit in ("delivery", "cross_domain"):
        for task in seeds._vita_tasks(seeds._vitabench_root(None), unit):
            for store in (task["environment"].get("stores") or {}).values():
                stores.setdefault(store["name"], []).append({p["name"]: p["price"] for p in store["products"]})
    for pool in wf["generation_context"]["entity_pools"].values():
        for group in pool["delivery"]:
            assert any([menu.get(group["main_dish_name"]), menu.get(group["drink_name"])] == group["sample_prices"]
                       for menu in stores[group["store_name"]])
