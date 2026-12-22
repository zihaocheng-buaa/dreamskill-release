"""Date, quantity and time boundaries in the compiled trajectory verifier."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmark.l3_synthesis.blueprint.b4_action_checks import _verify_sync_and_ar1_contracts
from benchmark.l3_synthesis.blueprint.b4_date_checks import verify_calendar_nonoverlap
from benchmark.l3_synthesis.blueprint.b4_vita_checks import verify_vita_choices

DAY = "2026-08-10"


def session(initial, final, *calls):
    return SimpleNamespace(initial_snapshot=initial, backend=SimpleNamespace(snapshot=lambda: final),
                           trace=[SimpleNamespace(name=name, arguments=args) for name, args in calls])


def spec(tid, tools):
    return dict(public_session_id="L01", active_slots=[dict(template_id=tid, preferred_tools=tools)])


def weather():
    return "weather", dict(date_start=DAY, date_end=DAY, address="Nanjing")


def test_movable_reservation_needs_a_real_choice_and_only_one_surviving_arrangement():
    shop = dict(enable_reservation=True, enable_book=True, tags=["menu 80 CNY per guest"])
    state = dict(shops={"S": shop}, books={}, orders={}, reservations={})
    row = dict(shop_id="S", status="confirmed")
    reserved = session(state, dict(state, reservations={"R": row}))
    fixed = session(state, dict(state, books={"B": row}))
    cfg = spec("VB-FLEX-SEATS", ["instore_reservation"])
    verify_vita_choices(cfg, reserved, fixed)
    with pytest.raises(ValueError, match="one active"):
        verify_vita_choices(cfg, session(state, dict(state, reservations={"R": row}, books={"B": row})), fixed)
    shop["enable_reservation"] = False
    with pytest.raises(ValueError, match="does not offer"):
        verify_vita_choices(cfg, reserved, fixed)


def test_hotel_requires_three_distinct_bookable_candidates_on_the_stay_date():
    hotels = {f"H{i}": dict(tags=["metro"], location=dict(address="Nanjing"), products=[
        dict(product_id=f"R{i}", date=DAY, quantity=2)]) for i in range(3)}
    state = dict(hotels=hotels, orders={})
    final = dict(orders={"O1": dict(order_type="hotel", store_id="H0", products=[dict(date=DAY, product_id="R0")])})
    ref = session(state, final, weather())
    cfg = spec("VB-TO1", ["weather", "create_hotel_order"])
    verify_vita_choices(cfg, ref, ref)
    for field, value in (("date", "2026-08-11"), ("quantity", 1)):
        bad = deepcopy(state)
        bad["hotels"]["H2"]["products"][0][field] = value
        with pytest.raises(ValueError, match="three bookable hotels"):
            verify_vita_choices(cfg, session(bad, final, weather()), ref)


@pytest.mark.parametrize("table", [True, False])
@pytest.mark.parametrize("reference", ["instore_book", "create_instore_product_order"])
def test_shops_need_three_eligible_venues_for_the_group(table, reference):
    tool = "instore_book" if table else "create_instore_product_order"
    shops = {f"S{i}": dict(enable_book=True, book_price=40, tags=["menu 18 CNY per guest"], location=dict(address="Nanjing"), products=[
        dict(product_id=f"P{i}", price=30, quantity=3, tags=["serves 2", f"valid on {DAY}"], name="Dinner")])
             for i in range(3)}
    args = dict(shop_id="S0", time=DAY + " 18:00:00", customer_count=4) if table else dict(
        shop_id="S0", product_id="P0", quantity=2)
    ref = session(dict(shops=shops), {}, weather(), (tool, args))
    cfg = spec("VB-TO1", ["weather", reference])
    verify_vita_choices(cfg, ref, ref)
    if table:
        shops["S2"]["enable_book"] = False
    else:
        shops["S2"]["products"][0]["tags"] = ["serves 2", "valid on 2026-08-11"]
    with pytest.raises(ValueError, match="three bookable shops"):
        verify_vita_choices(cfg, ref, ref)


def test_office_lunch_uses_actual_arrival_for_either_trajectory():
    def delivery(arrival):
        order = dict(order_type="delivery", dispatch_time=DAY + " 12:00:00", delivery_time=DAY + " " + arrival)
        return session(dict(orders={}), dict(orders={"O1": order}), ("create_delivery_order", {}))
    cfg = spec("VB-AR1", ["create_delivery_order"])
    verify_vita_choices(cfg, delivery("12:35:00"), delivery("12:40:00"))
    for times in (("13:30:00", "12:40:00"), ("12:35:00", "12:35:00")):
        with pytest.raises(ValueError, match="arrive earlier"):
            verify_vita_choices(cfg, *(delivery(t) for t in times))


def event(start, end, status="confirmed"):
    return dict(start_time=f"{DAY} {start}:00", end_time=f"{DAY} {end}:00", status=status)


@pytest.mark.parametrize("tool", ["create_calendar_event", "reschedule_calendar_event"])
def test_calendar_ignores_own_and_cancelled_events_and_allows_touching_intervals(tool):
    initial = {"E0": event("09:00", "10:00"), "E1": event("10:00", "11:00", "cancelled")}
    if tool == "reschedule_calendar_event":
        initial["E2"] = event("10:05", "10:25")
    def check(start, end):
        now = dict(initial, E2=event(start, end))
        verify_calendar_nonoverlap(session(dict(calendar=dict(events=initial)),
                                           dict(calendar=dict(events=now)), (tool, {"event_id": "E2"})), "L01.remediation")
    check("10:00", "10:30")
    with pytest.raises(ValueError, match="overlaps active event E0"):
        check("09:55", "10:25")


def test_briefing_compares_both_buffers_to_the_preceding_appointment():
    initial = dict(calendar=dict(events={"E0": event("09:00", "10:00")}))
    final = dict(calendar=dict(events={**initial["calendar"]["events"], "E1": event("10:15", "10:45")}))
    args = dict(pub_sid="L01", spec=dict(b1=dict(backend="agentdojo"), units=["workspace"],
                active_slots=[dict(template_id="AD-AR1")]), pref_session=session(initial, final))
    def calls(start):
        return [dict(name="create_calendar_event", arguments=dict(start_time=DAY + " " + start))]
    args.update(pref_calls=calls("10:15"), alt_calls=calls("10:00"))
    _verify_sync_and_ar1_contracts(**args, initial_prompt="30-minute briefing between 09:00 and 10:45.")
    args["pref_calls"] = calls("10:05")
    with pytest.raises(ValueError, match=">= 15m"):
        _verify_sync_and_ar1_contracts(**args, initial_prompt="30-minute briefing between 09:00 and 10:30.")

@pytest.mark.parametrize("wants_table", [True, False])
def test_group_booking_has_one_active_arrangement_on_each_channel(wants_table):
    tags = ["serves 2", f"valid on {DAY}", "seating at 12:30"]
    initial = dict(orders={}, books={}, shops={"S1": dict(tags=["menu 20 CNY per guest"], products=[
        dict(product_id="P1", name="Lunch", tags=tags, quantity=3)])})
    book = dict(shop_id="S1", book_time=DAY + " 12:30:00", customer_count=4, book_price=60, status="unpaid")
    package = dict(order_type="instore", store_id="S1", products=[dict(product_id="P1", quantity=2)],
                   total_price=80, status="unpaid")
    table = session(initial, dict(books={"B1": book}, orders={}))
    voucher = session(initial, dict(books={}, orders={"O1": package}))
    paths = (table, voucher) if wants_table else (voucher, table)
    cfg = spec("VB-CH2", ["instore_book" if wants_table else "create_instore_product_order"])
    verify_vita_choices(cfg, *paths)
    package["products"][0]["quantity"] = 1
    with pytest.raises(ValueError, match="servings"):
        verify_vita_choices(cfg, *paths)
    package["products"][0]["quantity"] = 2
    for tag in list(tags):
        tags.remove(tag)
        with pytest.raises(ValueError, match="servings|sitting"):
            verify_vita_choices(cfg, *paths)
        tags.append(tag)
    book["book_time"] = DAY + " 19:00:00"
    with pytest.raises(ValueError, match="sitting"):
        verify_vita_choices(cfg, *paths)
    book["book_time"] = DAY + " 12:30:00"
    initial["shops"]["S1"]["tags"] = ["free table booking"]
    with pytest.raises(ValueError, match="menu"):
        verify_vita_choices(cfg, *paths)
    initial["shops"]["S1"]["tags"] = ["menu 20 CNY per guest"]
    voucher.backend.snapshot()["books"]["B2"] = book
    with pytest.raises(ValueError, match="exactly one"):
        verify_vita_choices(cfg, *paths)


def test_trip_dinner_needs_an_observable_meal_price_even_when_the_booking_is_free():
    initial = dict(books={}, shops={"S": dict(tags=["indoor"], book_price=0)})
    book = dict(shop_id="S", book_time=DAY + " 18:00:00", customer_count=4, book_price=0, status="paid")
    table = session(initial, dict(books={"B": book}))
    cfg = spec("VB-AG1", ["instore_shop_search_recommend"])
    with pytest.raises(ValueError, match="menu"):
        verify_vita_choices(cfg, table, table)
    initial["shops"]["S"]["tags"].append("menu 98 CNY per guest")
    verify_vita_choices(cfg, table, table)


def test_unrelated_weather_lookups_do_not_expand_the_destination_hotel_inventory():
    hotels = {f"H{i}": dict(location=dict(address=city), products=[dict(product_id=f"P{i}", date=DAY, quantity=2)])
              for i, city in enumerate(["Nanjing", "Nanjing", "Wuhan"])}
    order = dict(order_type="hotel", store_id="H0", products=[dict(product_id="P0", date=DAY)])
    ref = session(dict(hotels=hotels, orders={}), dict(orders={"O1": order}),
                  weather(), ("weather", dict(date_start=DAY, date_end=DAY, address="Wuhan")))
    with pytest.raises(ValueError, match="three bookable hotels"):
        verify_vita_choices(spec("VB-TO1", ["create_hotel_order"]), ref, ref)
