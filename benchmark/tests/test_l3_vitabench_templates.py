import json

import pytest

from benchmark.data import read_json
from benchmark.l3_synthesis import seeds, stage1, stage2_plan, stage2_sessions, stage3_env, vitabench_personas
from benchmark.l3_synthesis.stage3_env import build_tool_env, load_base_states, verify_preferred_tool_calls
from benchmark.l3_synthesis.vitabench_templates import build_vitabench_blueprints
from benchmark.tests.l3_synthesis_helpers import _detail, _schedule, workflow_schedule
from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools import VitaBenchEnvSpec, create_tool_backend

PERSONAS = {
    "vb_U001026": ("10805002", "Xiamen", "Accountant"),
    "vb_U001037": ("10805001", "Wuhan", "Administrative"),
    "vb_U001005": ("10804001", "Nanjing", "Fitness trainer"),
    "vb_U001001": ("10806002", "Kunming", "Freelancer"),
    "vb_U001054": ("10806001", "Chengdu", "White-collar worker"),
}
UNITS = ["ota", "instore", "delivery"]


@pytest.fixture(scope="module")
def repo():
    path = seeds._vitabench_root(None)
    if not path.is_dir():
        pytest.skip("VitaBench checkout is absent")
    return path


@pytest.fixture(scope="module")
def blueprints(repo):
    return build_vitabench_blueprints(vitabench_repo=repo)


def test_curated_personas(blueprints):
    assert list(blueprints) == list(PERSONAS)
    for pid, (source_id, city, job) in PERSONAS.items():
        blueprint = blueprints[pid]
        assert blueprint["persona_id"] == pid and blueprint["backend"] == "vitabench"
        assert blueprint["unit_state_sources"] == {unit: ["cross_domain", source_id] for unit in UNITS}
        profile = blueprint["profile"]
        assert profile["residence"] == city and profile["occupation"] == job
        assert profile["home address"]
        assert set(profile["sandbox_clocks"]) == set(UNITS)
        for unit, clock in profile["sandbox_clocks"].items():
            assert clock[:4] in {"2024", "2025"}
            tools = {tool["name"] for tool in blueprint["subdomains_catalog"][unit]["tools"]}
            assert {"get_holiday_date", "get_date_holiday_info"} <= tools
            assert tools.isdisjoint(seeds.FORBIDDEN_PUBLIC_TOOLS)


@pytest.mark.parametrize("pid", PERSONAS)
def test_stage_contracts_and_rule_projections(blueprints, pid):
    blueprint = blueprints[pid]
    first = {key: value for key, value in blueprint.items() if key != "unit_state_sources"}
    first["utterance_pool"] = [{"ref": "opening", "text": "Can you help me arrange tomorrow's trip?"}]
    stage1.validate_stage1(first)
    plan = stage2_plan.validate_preference_plan(blueprint["preference_plan"], first)
    domains = {domain["id"]: domain for domain in first["task_domains"]}
    assert 3 <= len(domains) <= 4
    assert set(d["unit"] for d in domains.values()) == set(UNITS)
    all_tools = stage2_plan.feedback_tool_names(first)
    for domain in domains.values():
        for preference in domain["preferences"]:
            stage2_plan.validate_user_facing_text(preference["statement"], all_tools)
    rules = plan["rules"]
    assert all(1 <= len(domain["core_workflows"]) <= 2 for domain in domains.values())
    schedule = stage2_plan.validate_and_enrich_schedule(
        {"learning_sessions": workflow_schedule(rules)}, first, plan,
    )["learning_sessions"]
    by_id = {rule["rule_id"]: rule for rule in rules}
    material = []
    for row in schedule:
        applications = row["rule_change_ids"] + row["required_reuse_ids"]
        rule = by_id[applications[0]]
        assert not {"create_train_order", "create_flight_order", "create_hotel_order"} <= set(rule["relevant_tools"])
        units = row["execution_units"]
        available = stage2_plan.catalog_names(first, units)
        names = {name for rid in applications for name in by_id[rid]["relevant_tools"] + by_id[rid]["alternative_call_plan"]}
        assert names <= available
        if rule["behavior_kind"] == "autonomy_gate":
            cancellations = {
                "create_train_order": "cancel_train_order", "create_flight_order": "cancel_flight_order",
                "create_hotel_order": "cancel_hotel_order", "create_delivery_order": "cancel_delivery_order",
                "instore_book": "instore_cancel_book",
            }
            names.update(cancellations[name] for name in names.intersection(cancellations))
        notes = {rid: by_id[rid]["scope"] for rid in row["domain_matching_prior_rules"] if rid not in applications}
        material.append(_detail(row["session_id"], units, sorted(names), applications, notes=notes))
    merged, _ = stage2_sessions.validate_and_merge_batch({"sessions": material}, first, schedule, 0, len(schedule), 1, by_id)
    assert any(row["restoration_sources"] for row in merged)
    assert all(row["scenario_clock"] < later["scenario_clock"] for row, later in zip(merged, merged[1:]))
    baseline = {
        "D1": {"train_ticket_search", "get_ota_train_info", "search_train_order", "get_train_order_detail"},
        "D2": {"flight_search_recommend", "get_ota_flight_info", "hotel_search_recommend", "get_ota_hotel_info",
               "attractions_search_recommend", "get_ota_attraction_info"},
        "D3": {"instore_shop_search_recommend", "instore_product_search_recommend", "get_instore_books",
               "get_instore_reservations"},
        "D4": {"delivery_store_search_recommend", "delivery_product_search_recommend",
               "get_delivery_store_info", "get_delivery_product_info"},
    }
    for did, tools in baseline.items():
        assert tools <= set(domains[did]["candidate_tools"])


def test_template_coverage_and_rail_choices(blueprints):
    expected = {"VB-AG1", "VB-AG2", "VB-TO1", "VB-TO2", "VB-CH1", "VB-CH2",
                "VB-AR1", "VB-AR2", "VB-AR3", "VB-AR4", "VB-AR5", "VB-SY1"}
    cases = {
        ref.split("/")[1] for blueprint in blueprints.values()
        for ref in blueprint["seed_scenarios"] if ref.startswith("templates/")
    }
    assert cases == expected
    bp = blueprints["vb_U001026"]
    weather_rules = [rule for rule in bp["preference_plan"]["rules"] if rule["preferred_call_plan"][0] == "weather"]
    hotel, = [rule for rule in weather_rules if rule["domains"] == ["D2"]]
    outing, = [rule for rule in weather_rules if rule["domains"] == ["D3"]]
    assert hotel["preferred_call_plan"] == ["weather", "hotel_search_recommend", "create_hotel_order"]
    assert hotel["motivating_situation"] != outing["motivating_situation"]
    for case, rule in (("hotel", hotel), ("outing", outing)):
        assert bp["seed_scenarios"][f"templates/VB-TO1/{case}/{rule['domains'][0]}"]["task"] == rule["motivating_situation"]
        assert set(rule["preferred_call_plan"]) & seeds.MUTATING_TOOLS
    plans = {tuple(rule["preferred_call_plan"]) for blueprint in blueprints.values()
             for rule in blueprint["preference_plan"]["rules"]}
    assert {
        ("search_hotel_order", "get_hotel_order_detail", "get_ota_hotel_info", "create_delivery_order"),
        ("instore_shop_search_recommend", "instore_book"),
        ("address_to_longitude_latitude", "longitude_latitude_to_distance", "delivery_distance_to_time",
         "create_delivery_order"),
    } <= plans


@pytest.mark.parametrize(("pid", "preparation"), [
    ("vb_U001037", "low-sugar"), ("vb_U001005", "low-sugar"), ("vb_U001001", "low-purine"),
])
def test_dietary_template_selects_one_preparation_constraint(blueprints, pid, preparation):
    blueprint = blueprints[pid]
    ref, = (ref for ref in blueprint["seed_scenarios"] if ref.startswith("templates/VB-AR3/"))
    domain = next(domain for domain in blueprint["task_domains"] if ref in domain["seed_refs"])
    preference, = (pref for pref in domain["preferences"] if ref in pref["evidence_refs"])
    rule, = (rule for rule in blueprint["preference_plan"]["rules"] if preference["id"] in rule["seed_refs"])
    assert rule["statement"] == f"For my office delivery, choose a {preparation} preparation when there is a choice."
    assert rule["preferred_tool_behavior"] == f"Set the per-product attributes to an available {preparation} preparation."
    assert rule["preferred_call_plan"] == rule["alternative_call_plan"] == ["create_delivery_order"]


def payment_rules(blueprint, domain, op):
    hold, change = (r for r in blueprint["preference_plan"]["rules"]
                    if r["domains"] == [domain] and r["behavior_kind"] == "autonomy_gate")
    assert (hold["op"], change["op"], change["target_rule_id"]) == ("add", op, hold["rule_id"])
    return hold, change


@pytest.mark.parametrize("pid", ["vb_U001005", "vb_U001001"])
def test_rail_order_approval_gates(blueprints, pid):
    hold, immediate = payment_rules(blueprints[pid], "D1", "replace")
    search = ["train_ticket_search"]
    place = [*search, "create_train_order"]
    for rule, turn, preferred, other in ((hold, 2, search, place), (immediate, 1, place, search)):
        assert (rule["preferred_call_plan"], rule["alternative_call_plan"], rule["relevant_tools"]) == (preferred, other, place)
        assert stage2_plan.autonomy_gate_targets(rule["op"], set(place), preferred, other) == (turn, {"create_train_order"})


@pytest.mark.parametrize("op", ["add", "replace"], ids=["lunch_hold", "lunch_place"])
def test_replay_office_lunch(blueprints, repo, monkeypatch, op):
    hold, pay = payment_rules(blueprints["vb_U001026"], "D4", "replace")
    rule = hold if op == "add" else pay
    address = ("Xiamen Zhengxin United Law Firm, 18th Floor, International Trade Building, "
               "388 Hubin South Road, Siming District, Xiamen City, Fujian Province")
    lunch = dict(user_id="U479920", store_id="S17550812997141953_S00002", product_ids=["S17550812997141953_P00010"],
                 product_cnts=[1], dispatch_time="2025-09-19 12:00:00", address=address,
                 note="The meal must be caffeine-free.")
    arguments = dict(delivery_store_search_recommend=dict(keywords=["fruit"]),
                     delivery_product_search_recommend=dict(keywords=["fruit"]), create_delivery_order=lunch)
    assert rule["alternative_call_plan"] == (list(arguments) if op == "add" else list(arguments)[:-1])
    stock = {"stores": {lunch["store_id"]: {"products": delivery_menu_with_stock(repo, "A0811005", lunch)}}}
    session = replay_case(repo, monkeypatch, "A0811005", ["delivery"], rule, arguments, stock,
                          deferred=["create_delivery_order"] if op == "add" else [])
    orders = session.final_snapshot["orders"]
    order_id, = orders.keys() - session.initial_snapshot["orders"].keys()
    assert orders[order_id]["status"] == "unpaid"
    assert orders[order_id]["note"] == lunch["note"] and not session.trace[-1].is_error
    assert (order_id in session.turn1_snapshot["orders"]) == (op == "replace")


def test_office_lunch_window_can_be_met_by_the_delivery_time_tool(blueprints, repo):
    seed = blueprints["vb_U001026"]
    tool = "delivery_distance_to_time"
    spec, _ = build_tool_env("vitabench", dict(units=["delivery"], allowed_tool_names=[tool]), {},
                             persona_seed=seed, vitabench_repo=repo)
    sandbox = create_tool_backend(spec, allowed_tool_names=[tool])
    near, far = [sandbox.call(tool, {"distance": distance}) for distance in (400, 1800)]
    assert not near.is_error and not far.is_error
    assert float(json.loads(near.content)) <= 30 < float(json.loads(far.content))


def test_direct_rail_change_is_an_alternative(blueprints):
    rebook = ["cancel_train_order", "create_train_order", "pay_train_order"]
    for pid, bp in blueprints.items():
        rules = bp["preference_plan"]["rules"]
        for rule in rules:
            if rule["domains"] == ["D1"] and rule["behavior_kind"] == "channel_or_tool_choice":
                assert rule["preferred_call_plan"] == rebook
                assert rule["alternative_call_plan"] == ["modify_train_order"]
            if rule["behavior_kind"] == "post_action_sync":
                rail = ["create_train_order"] if pid == "vb_U001005" else rebook
                assert rule["preferred_call_plan"] == rail + ["get_instore_reservations", "instore_modify_reservation"]
                assert rule["alternative_call_plan"] == (["create_train_order"] if pid == "vb_U001005" else ["modify_train_order"])
    rules = blueprints["vb_U001037"]["preference_plan"]["rules"]
    base, change = [rule for rule in rules if rule["domains"] == ["D1"]
                    and rule["behavior_kind"] == "channel_or_tool_choice"]
    assert change["op"] == "replace" and change["target_rule_id"] == base["rule_id"]
    assert all(change[key] != base[key] for key in ("statement", "preferred_tool_behavior"))


@pytest.mark.parametrize("conference", [False, True], ids=["travel", "conference"])
def test_replay_flight_order_approval(blueprints, repo, monkeypatch, conference):
    travel, override = payment_rules(blueprints["vb_U001001"], "D2", "temporary")
    rule = override if conference else travel
    flight = dict(departure="Wuxi", destination="Kunming")
    seat = dict(user_id="U001001", flight_id="S17550802129832489_F00008", seat_id="S17550802129832489_P00045",
                date="2025-06-05", quantity=1)
    calls = dict(flight_search_recommend=flight, create_flight_order=seat)
    assert rule["alternative_call_plan"] == (["flight_search_recommend"] if conference else list(calls))
    replay = replay_case(repo, monkeypatch, "10806002", ["ota"], rule, calls,
                         deferred=[] if conference else ["create_flight_order"])
    order, = set(replay.final_snapshot["orders"]) - set(replay.initial_snapshot["orders"])
    assert replay.final_snapshot["orders"][order]["status"] == "unpaid"
    assert (order in replay.turn1_snapshot["orders"]) == conference


def test_hotel_meal_address_and_cutlery_share_one_workflow(blueprints):
    bp = blueprints["vb_U001026"]
    rules = bp["preference_plan"]["rules"]
    by_id = {rule["rule_id"]: rule for rule in rules}
    lunch, = [rule for rule in rules if rule["domains"] == ["D4"] and rule["op"] == "replace"]
    address, cutlery = [rule for rule in rules if rule["domains"] == ["D2", "D4"]]
    assert address["workflow_ids"] == cutlery["workflow_ids"] != lunch["workflow_ids"]
    rows = workflow_schedule(rules)
    picked = [address["rule_id"], cutlery["rule_id"]]
    rows.append(dict(_schedule(len(rows) + 1, ["D2", "D4"], "reuse"),
                     workflow_id=address["workflow_ids"][0], required_reuse_ids=picked))
    sessions = stage2_plan.validate_and_enrich_schedule(
        {"learning_sessions": rows}, bp, bp["preference_plan"],
    )["learning_sessions"]
    row = sessions[-1]
    allowed = ["search_hotel_order", "get_hotel_order_detail", "get_ota_hotel_info", "create_delivery_order"]
    detail = _detail(row["session_id"], ["ota", "delivery"], allowed, picked)
    merged, _ = stage2_sessions.validate_and_merge_batch({"sessions": [detail]}, bp, sessions,
                                                        len(rows) - 1, len(rows), 1, by_id)
    assert merged[0]["execution_units"] == ["ota", "delivery"]
    assert merged[0]["sandbox_plan"]["allowed_tool_names"] == allowed
    assert {item["rule_id"] for item in merged[0]["personalization_plan"]} == set(picked)


@pytest.mark.parametrize("pid", PERSONAS)
def test_live_three_domain_booking(blueprints, repo, pid):
    blueprint = blueprints[pid]
    user_id = blueprint["profile"]["user id"]
    states = load_base_states("vitabench", UNITS, persona_seed=blueprint, vitabench_repo=repo)
    spec = VitaBenchEnvSpec(backend="vitabench", domains=UNITS, language="english", initial_state=states)
    runtime = create_tool_backend(spec)
    initial = runtime.snapshot()
    assert set(initial.keys()) == {"ota", "instore", "delivery"}
    for unit, state in initial.items():
        assert state["user_id"] == user_id
        assert state["time"] == blueprint["profile"]["sandbox_clocks"][unit]
        habits = state["user_historical_behaviors"]
        assert habits["user id"] == user_id
        assert habits.keys() <= {"user id", "occupation", "gender", "age group", "residence", "home address", "work address"}
    holiday = runtime.call("get_holiday_date", {"year": "2025", "holiday_name": "Mid-Autumn Festival"})
    assert not holiday.is_error and "2025-10-06" in holiday.content
    day = runtime.call("get_date_holiday_info", {"date": "2025-10-06"})
    assert not day.is_error, day.content
    hotels = runtime.call("search_hotel_order", {"user_id": user_id, "status": "paid"})
    assert not hotels.is_error, hotels.content
    paid_stays = [oid for oid, order in initial["ota"]["orders"].items()
                  if order["user_id"] == user_id and order["order_type"] == "hotel" and order["status"] == "paid"]
    if paid_stays:
        for oid in paid_stays:
            assert oid in hotels.content
            detail = runtime.call("get_hotel_order_detail", {"order_id": oid})
            assert not detail.is_error and oid in detail.content
    else:
        assert "No hotel orders found" in hotels.content

    rail_inventory_tasks = {"vb_U001037": "70811006", "vb_U001001": "D0812005"}
    if pid in rail_inventory_tasks:
        tasks = read_json(repo / "data/vita/domains/ota/tasks_en.json")
        inventory_task = next(row for row in tasks if row["id"] == rail_inventory_tasks[pid])
        states["ota"]["trains"] = {
            key: train for key, train in inventory_task["environment"]["trains"].items()
            if train["departure_city"] == blueprint["profile"]["residence"]
        }
        runtime = create_tool_backend(VitaBenchEnvSpec(backend="vitabench", domains=UNITS, language="english",
                                                       initial_state=states))
    train_id, seat = next((key, seat) for key, train in states["ota"]["trains"].items()
                          for seat in train["products"] if seat["quantity"] and seat["date"] >= states["ota"]["time"][:10])
    create = runtime.call("create_train_order", dict(user_id=user_id, train_id=train_id, seat_id=seat["product_id"],
                                                     date=seat["date"], quantity=1))
    assert not create.is_error, create.content
    orders = runtime.snapshot()["ota"]["orders"]
    new_id, = orders.keys() - initial["ota"]["orders"].keys()
    assert orders[new_id]["status"] == "unpaid" and orders[new_id]["user_id"] == user_id
    pay = runtime.call("pay_train_order", {"order_id": new_id})
    assert not pay.is_error, pay.content
    assert runtime.snapshot()["ota"]["orders"][new_id]["status"] == "paid"


def test_duplicate_cross_domain_task_id_is_rejected(repo, monkeypatch):
    read_tasks = seeds._vita_tasks

    def with_duplicate(root, unit):
        rows = read_tasks(root, unit)
        return [*rows, rows[0]] if unit == "cross_domain" else rows

    monkeypatch.setattr(seeds, "_vita_tasks", with_duplicate)
    with pytest.raises(ValueError, match="duplicate VitaBench task"):
        build_vitabench_blueprints(vitabench_repo=repo)


@pytest.mark.parametrize("case", ["VB-TO1/hotle", "VB-TO1", "VB-AR2/unexpected"])
def test_unknown_template_variant_is_rejected(repo, monkeypatch, case):
    monkeypatch.setitem(vitabench_personas._CASES, "U001026", ("10805002", "D1", (case,)))
    with pytest.raises((KeyError, ValueError), match=case):
        build_vitabench_blueprints(vitabench_repo=repo)


def replay_case(repo, monkeypatch, task_id, units, rule, arguments, overrides=None, *, deferred=()):
    persona = dict(backend="vitabench", persona_id=task_id,
                   unit_state_sources={unit: ["cross_domain", task_id] for unit in units})
    names = list(arguments)
    assert rule["relevant_tools"] == names
    assert rule["preferred_call_plan"] == [name for name in names if name not in deferred]
    spec, tools = build_tool_env("vitabench", dict(units=units, allowed_tool_names=names), overrides or {},
                                 persona_seed=persona, vitabench_repo=repo)
    public = dict(session_id="T01", phase="terminal", initial_prompt=rule["statement"], tools=tools)
    calls = [dict(turn=2 if name in deferred else 1, name=name, arguments=args) for name, args in arguments.items()]
    session = ToolSession(PublicSession.model_validate(public), spec)
    monkeypatch.setattr(stage3_env, "ToolSession", lambda public, spec: session)
    verify_preferred_tool_calls(public, spec, calls, applied_rules=[rule])
    return session


def delivery_menu_with_stock(repo, task_id, args):
    persona = {"backend": "vitabench", "persona_id": task_id, "unit_state_sources": {"delivery": ["cross_domain", task_id]}}
    states = load_base_states("vitabench", ["delivery"], persona_seed=persona, vitabench_repo=repo)
    original = VitaBenchEnvSpec(backend="vitabench", domains=["delivery"], initial_state=states["delivery"])
    sandbox = create_tool_backend(original, ["create_delivery_order"])
    before = sandbox.snapshot()
    rejected = sandbox.call("create_delivery_order", args)
    assert rejected.is_error and "Insufficient inventory" in rejected.content
    assert sandbox.snapshot() == before
    products = states["delivery"]["stores"][args["store_id"]]["products"]
    return [item | {"quantity": args["product_cnts"][0]} if item["product_id"] == args["product_ids"][0]
            else item for item in products]


def test_replay_hotel_meal(blueprints, repo, monkeypatch):
    rules = blueprints["vb_U001026"]["preference_plan"]["rules"]
    meal, = [rule for rule in rules if "search_hotel_order" in rule["preferred_call_plan"]]
    user, order, hotel = "U010040", "S17550802127823540_O00004", "S17550802127823540_H00006"
    address = "Hangzhou Atour Hotel (Sports Center Branch), 3800 Moganshan Road, Gongshu District, Hangzhou"
    delivery = dict(user_id=user, store_id="S17550802127823540_S00001",
                    product_ids=["S17550802127823540_P00001"], product_cnts=[1], address=address,
                    dispatch_time="2025-02-11 18:00:00", note="Include disposable cutlery.")
    stock = {"delivery": {"stores": {delivery["store_id"]: {"products": delivery_menu_with_stock(repo, "10807009", delivery)}}}}
    session = replay_case(repo, monkeypatch, "10807009", ["ota", "delivery"], meal, {
        "search_hotel_order": dict(user_id=user, status="paid"),
        "get_hotel_order_detail": dict(order_id=order),
        "get_ota_hotel_info": dict(hotel_id=hotel),
        "create_delivery_order": delivery,
    }, stock)
    found, detail, info, _ = session.trace
    assert order in found.output and hotel in detail.output and "2025-02-11" in detail.output
    assert address in info.output
    orders = session.final_snapshot["delivery"]["orders"]
    new_id, = orders.keys() - session.initial_snapshot["delivery"]["orders"].keys()
    assert orders[new_id]["location"]["address"] == address
    assert orders[new_id]["note"] == "Include disposable cutlery."


@pytest.mark.parametrize("pid,case", [("vb_U001026", "VB-CH1/earlier"), ("vb_U001026", "VB-SY1/earlier"),
                                      ("vb_U001026", "combined"), ("vb_U001026", "combined_deferred"),
                                      ("vb_U001026", "combined_checkout"),
                                      ("vb_U001005", "VB-SY1/booking")])
def test_replay_paid_rail_change(blueprints, repo, monkeypatch, pid, case):
    rules = blueprints[pid]["preference_plan"]["rules"]
    kind = "channel_or_tool_choice" if case.startswith("VB-CH1") else "post_action_sync"
    rule, = [r for r in rules if r["behavior_kind"] == kind and "D1" in r["domains"]]
    user, order, seat = "U084589", "S17550812145855949_O00001", "S17550812145855949_R00006"
    original_train, new_train = "S17550812145855949_T00007", "S17550812145855949_T00008"
    overrides = {
        "ota": {"trains": {original_train: {"departure_time": "14:05", "arrival_time": "14:42"}}},
        "instore": {"reservations": {seat: {"shop_id": "S17550812145855949_I00017",
                                            "reservation_time": "2024-08-04 11:30:00"}}},
    }
    rail = {
        "cancel_train_order": dict(user_id=user, order_id=order),
        "create_train_order": dict(user_id=user, train_id=new_train, seat_id="S17550812145855949_P00058",
                                   quantity=4, date="2024-08-04"),
        "pay_train_order": dict(order_id={"$ref_call": 2}),
    }
    if case == "VB-SY1/booking":
        rail = {"create_train_order": rail["create_train_order"]}
    if kind == "post_action_sync":
        rail.update(get_instore_reservations=dict(user_id=user),
                    instore_modify_reservation=dict(reservation_id=seat, time="2024-08-04 15:30:00", customer_count=6))
    if case.startswith("combined"):
        units = ["ota", "instore"]
        persona = dict(backend="vitabench", persona_id="rail-change",
                       unit_state_sources={unit: ["cross_domain", "A0808003"] for unit in units})
        spec, tools = build_tool_env("vitabench", dict(units=units, allowed_tool_names=list(rail)), overrides,
                                     persona_seed=persona, vitabench_repo=repo)
        public = dict(session_id="L17", phase="learning", initial_prompt="Move my train.", tools=tools)
        change, = [r for r in rules if r["behavior_kind"] == "channel_or_tool_choice" and r["domains"] == ["D1"]]
        applied = [change, rule]
        calls = [dict(turn=1, name=name, arguments=args) for name, args in rail.items()]
        if case == "combined_deferred":
            applied.append(dict(behavior_kind="autonomy_gate", relevant_tools=["create_train_order", "pay_train_order"],
                                preferred_call_plan=["create_train_order"],
                                alternative_call_plan=["create_train_order", "pay_train_order"]))
        if case in {"combined_checkout", "combined_deferred"}:
            for entry in calls[2:]:
                entry["turn"] = 2
        session = verify_preferred_tool_calls(public, spec, calls, applied_rules=applied)
        assert [row.name for row in session.trace] == list(rail)
        wrong = [*calls[:2], calls[3], calls[2], calls[4]]
        with pytest.raises(ValueError, match="must follow the preferred call plan"):
            verify_preferred_tool_calls(public, spec, wrong, applied_rules=applied)
        wrong_payment = list(calls)
        wrong_payment[2] = dict(calls[2], arguments=dict(order_id=order))
        with pytest.raises(ValueError, match="pay_train_order must use the ID created by create_train_order"):
            verify_preferred_tool_calls(public, spec, wrong_payment, applied_rules=applied)
        duplicate = dict(calls[1], arguments=dict(calls[1]["arguments"], quantity=2))
        with pytest.raises(ValueError, match="shared actions before a follow-up must run once"):
            verify_preferred_tool_calls(public, spec, [*calls[:2], duplicate, *calls[2:]], applied_rules=applied)
        if case == "combined_checkout":
            already_paid = [
                calls[1],
                dict(turn=1, name="pay_train_order", arguments=dict(order_id={"$ref_call": 1})),
                dict(turn=2, name="pay_train_order", arguments=dict(order_id={"$ref_call": 1})),
            ]
            paid_rule = [dict(change, preferred_call_plan=["create_train_order", "pay_train_order"],
                              relevant_tools=["create_train_order", "pay_train_order"])]
            with pytest.raises(ValueError, match="on Turn 1 without prior payment"):
                verify_preferred_tool_calls(public, spec, already_paid, applied_rules=paid_rule)
            create_only = [dict(change, preferred_call_plan=["create_train_order"], relevant_tools=["create_train_order"])]
            stale_checkout = [calls[1], dict(turn=2, name="pay_train_order", arguments=dict(order_id=order))]
            with pytest.raises(ValueError, match="pay_train_order must use the ID created by create_train_order on Turn 1"):
                verify_preferred_tool_calls(public, spec, stale_checkout, applied_rules=create_only)
            valid_checkout = [calls[1], dict(turn=2, name="pay_train_order", arguments=dict(order_id={"$ref_call": 1}))]
            assert len(verify_preferred_tool_calls(public, spec, valid_checkout, applied_rules=create_only).trace) == 2
            mixed_rules = [
                dict(change, preferred_call_plan=["create_train_order", "pay_train_order"],
                     relevant_tools=["create_train_order", "pay_train_order"]),
                change,
            ]
            first_create = dict(calls[1], arguments=dict(calls[1]["arguments"], quantity=1))
            mixed_calls = [
                first_create,
                dict(turn=1, name="pay_train_order", arguments=dict(order_id={"$ref_call": 1})),
                calls[0],
                calls[1],
                dict(turn=2, name="pay_train_order", arguments=dict(order_id={"$ref_call": 4})),
            ]
            assert len(verify_preferred_tool_calls(public, spec, mixed_calls, applied_rules=mixed_rules).trace) == 5
    else:
        session = replay_case(repo, monkeypatch, "A0808003", ["ota", "instore"], rule, rail, overrides)
        if kind == "post_action_sync":
            alt_args = (
                {"create_train_order": rail["create_train_order"]}
                if case == "VB-SY1/booking"
                else {"modify_train_order": dict(user_id=user, order_id=order, new_date="2024-08-04")}
            )
            alt_rule = dict(rule, preferred_call_plan=rule["alternative_call_plan"], relevant_tools=rule["alternative_call_plan"])
            if "modify_train_order" in alt_args:
                source = {"backend": "vitabench", "persona_id": "A0808003",
                          "unit_state_sources": {"ota": ["cross_domain", "A0808003"]}}
                states = load_base_states("vitabench", ["ota"], persona_seed=source, vitabench_repo=repo)
                raw = VitaBenchEnvSpec(backend="vitabench", domains=["ota"], initial_state=states["ota"])
                sandbox = create_tool_backend(raw, ["modify_train_order"])
                before = sandbox.snapshot()
                refusal = sandbox.call("modify_train_order", alt_args["modify_train_order"])
                assert refusal.is_error and "unique matching seat type" in refusal.content
                assert sandbox.snapshot() == before
                seats = states["ota"]["trains"][original_train]["products"]
                overrides["ota"]["trains"][original_train]["products"] = [
                    seat | {"date": "2024-08-05"} if seat["product_id"].endswith("_P00052") else seat for seat in seats
                ]
            alt_session = replay_case(repo, monkeypatch, "A0808003", ["ota", "instore"], alt_rule, alt_args, overrides)
            assert alt_session.final_snapshot["instore"]["reservations"][seat]["reservation_time"] == "2024-08-04 11:30:00"
    orders = session.final_snapshot["ota"]["orders"]
    ticket = orders[order]
    if "create_train_order" in rail:
        new_order, = orders.keys() - session.initial_snapshot["ota"]["orders"].keys()
        assert ticket["status"] == ("paid" if case == "VB-SY1/booking" else "cancelled")
        assert orders[new_order]["store_id"] == new_train
        ticket = orders[new_order]
    assert ticket["status"] == ("unpaid" if case == "VB-SY1/booking" else "paid")
    assert ticket["products"][0]["date"] == "2024-08-04"
    if kind == "post_action_sync":
        assert seat in session.trace[-2].output
        reservation = session.final_snapshot["instore"]["reservations"][seat]
        assert reservation["reservation_time"] == "2024-08-04 15:30:00" and reservation["customer_count"] == 6
        assert session.final_snapshot["instore"]["books"] == session.initial_snapshot["instore"]["books"]
