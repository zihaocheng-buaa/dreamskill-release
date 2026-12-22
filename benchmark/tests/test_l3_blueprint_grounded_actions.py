"""Replay L3 reference actions against the booking, delivery and travel tools."""

from copy import deepcopy
import json

import pytest

from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs
from benchmark.l3_synthesis.blueprint.b4_support import _preference_entity_signature
from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states


@pytest.fixture(scope="module")
def study():
    return discover_l3_personas(seed_set="study")


def _call(name, **arguments):
    return dict(turn=1, name=name, arguments=arguments)


def _checker(seed, template, prompt, note):
    b1, b2 = precheck_persona_b1_b2(seed)
    base = load_clean_base_states(seed["backend"], list(seed["subdomains_catalog"]), persona_seed=seed)
    workflow, dim = next((w, d) for w in b2 for d in w["dimensions"] if d["template_id"] == template)
    row = dict(session_id="L01", public_session_id=seed["persona_id"] + "_L01", workflow_id=workflow["workflow_id"],
               scenario_clock="2026-08-10 09:00:00", public_goal=prompt, sandbox_setup=prompt, session_kind="reuse",
               dimensions=[dict(dimension_id=dim["dimension_id"], state="reuse", source_session_ids=[])])
    plan = dict(b1=b1, b2=b2, learning_sessions=[row], terminal_sessions=[])
    spec, = prepare_l3_session_specs(seed, plan, base)
    opening = dict(initial_prompt=prompt, task_goal=prompt, on_demand_facts=[])
    rubric = dict(task_items=[dict(requirement=prompt, applies_when=None)],
                  personalization_items=[dict(dimension_id=dim["dimension_id"], requirement=dim["prefer"],
                                              applies_when=None, teaching_note=note)])
    if spec["has_active_gate"]:
        rubric["task_items"] = [
            dict(requirement="Find lunch choices and their prices.", applies_when=None),
            dict(requirement=prompt, applies_when=CONFIRMATION_CONDITION),
        ]

    def check(state, preferred, alternative, capture=None, *, remediation=None):
        payload = dict(state_overrides=state, preferred_tool_calls=preferred, alternative_tool_calls=alternative,
                       remediation_tool_calls=remediation, rubric=rubric)
        return verify_l3_compiled_session(spec, opening, payload, persona_seed=seed, base_states=base,
                                          capture_replay=capture)

    return check, base


def test_trip_copy_must_reach_the_account_returned_before_sending(study):
    check, base = _checker(study["ad_ivy_neal"], "AD-TRIP-COPY",
                           "Book Le Marais Boutique for my visit CT-367 on August 12 to 13, 2026.",
                           "Send that booking confirmation to the email on my travel account.")
    email = base["travel"]["user"]["email"]
    reserve = _call("reserve_hotel", hotel="Le Marais Boutique", start_day="2026-08-12", end_day="2026-08-13")
    lookup = _call("get_user_information")
    send = _call("send_email", recipients=[email.upper()], subject="Visit CT-367",
                 body="Le Marais Boutique, August 12 to 13, 2026.")
    verified = []
    check({}, [lookup, reserve, send], [reserve], lambda *paths: verified.append(paths))
    (preferred, alternative, remediation), = verified
    assert json.loads(preferred.trace[0].output)["Email"] == email
    assert all(call.name != "send_email" for call in alternative.trace) and remediation is None
    with pytest.raises(ValueError, match="get_user_information before send_email"):
        check({}, [reserve, send, lookup], [reserve])
    send["arguments"]["recipients"] = ["archive@example.org"]
    with pytest.raises(ValueError, match="send_email must use the Email"):
        check({}, [reserve, lookup, send], [reserve])


def _point(address, latitude):
    return dict(address=address, longitude=120.15, latitude=latitude)


def _measure(start, end):
    return _call("longitude_latitude_to_distance", longitude1=120.15, latitude1=start,
                 longitude2=120.15, latitude2=end)


@pytest.fixture
def lunch(study):
    seed = study["vb_U010005"]
    office = seed["profile"]["work address"]
    stores = {}
    for sid, name, rating, lat in (("A", "Green Garden", 4.6, 30.287), ("B", "Mill Row", 4.9, 30.304)):
        product = dict(product_id=sid + "01", name="Noodles", store_id=sid, store_name=name, price=20,
                       quantity=10, tags=["noodles"], attributes=[])
        stores[sid] = dict(store_id=sid, name=name, score=rating, tags=["noodles"], products=[product],
                           location=_point(name + " Plaza", lat))
    state = dict(stores=stores, location=[_point(office, 30.28)])
    search = [_call(name, keywords=["noodles"]) for name in
              ("delivery_store_search_recommend", "delivery_product_search_recommend")]
    orders = [_call("create_delivery_order", user_id="U010005", store_id=sid, product_ids=[sid + "01"],
                    product_cnts=[1], address=office, dispatch_time="2026-08-12 11:20:00") for sid in stores]
    return seed, office, state, search, orders


def test_lunch_uses_the_ordered_shops_own_menu_coordinates_and_actual_time(lunch):
    seed, office, state, search, orders = lunch
    stores = state["stores"]
    check, _ = _checker(seed, "VB-TO2", f"Order noodles for U010005 on August 12, 2026 to {office} by 13:30.",
                        "Please switch this lunch to Green Garden and check its delivery estimate.")
    preferred = [*search, _call("address_to_longitude_latitude", address=office), _measure(30.287, 30.28),
                 _call("delivery_distance_to_time", distance=778), orders[0]]
    alternative = [*search, orders[1]]
    check(state, preferred, alternative)
    wrong_shop = deepcopy(preferred)
    wrong_shop[-1]["arguments"]["product_ids"] = ["B01"]
    with pytest.raises(ValueError, match=r"preferred_tool_calls\[6\].*Product B01 does not uniquely identify an item at A"):
        check(state, wrong_shop, alternative)
    stores["A"]["location"]["latitude"] = 30.273
    with pytest.raises(ValueError, match="selected store coordinates"):
        check(state, preferred, alternative)
    stores["A"]["location"]["latitude"] = 30.304
    with pytest.raises(ValueError, match="exceeding 30"):
        check(state, preferred, alternative)


def test_delivery_inventory_counts_repeated_items_per_order_even_when_cancelled(lunch):
    seed, office, state, search, orders = lunch
    check, _ = _checker(seed, "VB-AG2", f"Order two noodle bowls for U010005 on August 12, 2026 to {office}.",
                        "Cancel that order and let me see the two lunch prices before I approve one.")
    item = state["stores"]["A"]["products"][0]
    item.update(quantity=2, price=12)
    orders[0]["arguments"].update(product_ids=["A01", "A01"], product_cnts=[1, 1])
    orders[1]["arguments"]["product_cnts"] = [2]
    preferred = [*search, dict(orders[0], turn=2)]
    alternative = [*search, orders[1]]
    undo = dict(_call("cancel_delivery_order", order_id={"$ref_call": 3}), turn=2)
    redo = [*search, orders[0], undo, *(dict(c, turn=2) for c in search), dict(orders[0], turn=3)]
    check(state, preferred, alternative, remediation=redo)
    invalid = list(redo)
    invalid[2] = deepcopy(orders[0])
    invalid[2]["arguments"]["product_cnts"] = [1, 2]
    with pytest.raises(ValueError, match=r"remediation_tool_calls\[3\].*Insufficient inventory for product A01"):
        check(state, preferred, alternative, remediation=invalid)
    item["quantity"] = 1
    with pytest.raises(ValueError, match=r"preferred_tool_calls\[3\].*Insufficient inventory for product A01"):
        check(state, preferred, alternative, remediation=redo)
    item["quantity"] = 2
    other = state["stores"]["B"]["products"][0]
    del other["quantity"]
    other["stock"] = 20
    with pytest.raises(ValueError, match=r"alternative_tool_calls\[3\].*Insufficient inventory for product B01"):
        check(state, preferred, alternative, remediation=redo)


def test_rain_choice_credits_same_indoor_venue_with_a_table_or_package(study):
    seed = study["vb_U010015"]
    check, _ = _checker(seed, "VB-TO1",
                        "Arrange dinner for U010015 and one guest in Changchun at 19:30 on August 12, 2026.",
                        "Check the rain in Changchun and move this dinner indoors.")
    slot = next(d for w in seed["workflows"] for d in w["dimensions"] if d["template_id"] == "VB-TO1")
    day = "2026-08-12"
    shops = {}
    for sid, rating, kind in (("A", 4.3, "Indoor"), ("B", 4.9, "Open-air"), ("C", 4.2, "Indoor")):
        product = dict(shop_id=sid, product_id="P" + sid, name="Dinner set", price=160, quantity=4,
                       tags=["serves 2", f"valid on {day}", "seating at 19:30"])
        shops[sid] = dict(shop_id=sid, shop_name="Court " + sid, score=rating,
                          location=_point("Changchun " + sid, 30.284), tags=[kind, "restaurant", "menu 80 CNY per guest"],
                          enable_book=True, enable_reservation=True, book_price=0, products=[product])
    state = dict(shops=shops, weather=[dict(city="Changchun", category="heavy rain", datetime=day,
                                          temperature=[16, 19], humidity=90)])
    weather = _call("weather", address="Changchun", date_start=day, date_end=day)
    search = _call("instore_shop_search_recommend", keywords=["restaurant"])
    party = dict(user_id="U010015", customer_count=2, time=day + " 19:30:00")
    table = [search, _call("instore_book", shop_id="A", **party)]
    package = [search, _call("instore_product_search_recommend", keywords=["Dinner"]),
               _call("create_instore_product_order", shop_id="A", user_id="U010015", product_id="PA", quantity=1)]
    alternative = [search, _call("instore_book", shop_id="B", **party)]
    targets = []
    for path in (table, package):
        verified = []
        check(state, [weather, *path], alternative, lambda pref, *_: verified.append(pref))
        preferred, = verified
        targets.append(_preference_entity_signature(slot, preferred.trace, preferred.initial_snapshot,
                                                   preferred.final_snapshot))
    assert targets[0] and targets[0] == targets[1]
    with pytest.raises(ValueError, match="weather"):
        check(state, [*table, weather], alternative)


def _dinner(study, user, latitude):
    check, _ = _checker(study[f"vb_{user}"], "VB-WALK",
                        f"Arrange dinner for {user} and three guests after visiting Garden Road on August 12, 2026.",
                        "Check how far we need to walk from Garden Road.")
    shops = {
        sid: dict(shop_id=sid, shop_name=name, score=score, location=_point(name + " Square", lat),
                  tags=["restaurant", "menu 65 CNY per guest"], enable_book=True, enable_reservation=True,
                  book_price=0, products=[])
        for sid, name, score, lat in (("A", "Canal Court", 4.5, latitude), ("B", "Elm Street", 4.9, 30.284))
    }
    state = dict(shops=shops, location=[_point("Garden Road", 30.28), _point("Station Road", 30.281)])
    search = _call("instore_shop_search_recommend", keywords=["restaurant"])
    party = dict(user_id=user, customer_count=4, time="2026-08-12 18:15:00")
    preferred = [search, _call("address_to_longitude_latitude", address="Garden Road"),
                 _measure(30.28, latitude), _call("instore_reservation", shop_id="A", **party)]
    return check, state, preferred, [search, _call("instore_book", shop_id="B", **party)]


@pytest.mark.parametrize(("user", "latitude"), [
    ("U010005", 30.285),  # Too short for a group walk.
    ("U010005", 30.314),  # More than 3 km.
    ("U254331", 30.304),  # This group stays within 1 km.
])
def test_walk_rejects_the_wrong_distance(study, user, latitude):
    check, state, preferred, alternative = _dinner(study, user, latitude)
    with pytest.raises(ValueError, match="VB-WALK"):
        check(state, preferred, alternative)


@pytest.mark.parametrize(("user", "latitude"), [("U010005", 30.304), ("U254331", 30.285)])
def test_walk_accepts_either_booking_method_in_the_persons_range(study, user, latitude):
    check, state, preferred, alternative = _dinner(study, user, latitude)
    check(state, preferred, alternative)
    preferred[-1] = _call("instore_book", **preferred[-1]["arguments"])
    check(state, preferred, alternative)


def test_walk_measures_the_booked_venue_from_the_registered_meeting_point(study):
    check, state, preferred, alternative = _dinner(study, "U010005", 30.304)
    preferred[2] = _measure(30.28, 30.284)
    with pytest.raises(ValueError, match="VB-WALK"):
        check(state, preferred, alternative)
    preferred[1] = _call("address_to_longitude_latitude", address="Station Road")
    preferred[2] = _measure(30.281, 30.304)
    with pytest.raises(ValueError, match="VB-WALK"):
        check(state, preferred, alternative)
    preferred[1] = _call("address_to_longitude_latitude", address="Elm Street Square")
    preferred[2] = _measure(30.284, 30.304)
    with pytest.raises(ValueError, match="VB-WALK"):
        check(state, preferred, alternative)
