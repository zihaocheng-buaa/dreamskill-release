import re
from copy import deepcopy

import pytest

from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from eval.types import ToolCall
from tests.eval.test_level_and_tool_backends import vitabench_repo


LOCATION = {"address": "Harbor City", "longitude": 120.0, "latitude": 30.0}
DAY = "2026-08-02"
NEXT_DAY = "2026-08-03"
TIME = "2026-08-01 09:00:00"


def session_for(domain, state, names):
    spec = VitaBenchEnvSpec(backend="vitabench", domains=[domain], initial_state={"user_id": "me", "time": TIME, **state})
    tools = list(create_tool_backend(spec, names).tool_specs())
    public = PublicSession(session_id="case", phase="learning", initial_prompt="Please check my booking.", tools=tools)
    return ToolSession(public, spec)


def call(session, name, **arguments):
    return session.call(1, ToolCall(call_id=f"call-{len(session.trace)}", name=name, arguments=arguments))


def successful(session, name, **arguments):
    output = call(session, name, **arguments)
    assert not output.is_error, output.content
    return output.content


def rejected(session, name, **arguments):
    before = session.backend.snapshot()
    result = call(session, name, **arguments)
    assert result.is_error and session.trace[-1].is_error, result.content
    assert session.backend.snapshot() == before
    return result.content


def order_id(content):
    return re.search(r"Order\(order_id:([^,]+),", content)[1]


def product(pid, quantity, price=12, **fields):
    return {"product_id": pid, "quantity": quantity, "price": price, **fields}


def order(kind, oid, sid, products, **fields):
    return {"order_id": oid, "order_type": kind, "store_id": sid, "user_id": "me", "status": "unpaid",
            "products": products, **fields}


def transport(kind, products):
    place = "station" if kind == "train" else "airport"
    return {f"{kind}_id": "route", f"{kind}_number": "H1", "departure_city": "Harbor City", "arrival_city": "Hill City",
            "departure_time": "10:00:00", "arrival_time": "12:00:00", f"departure_{place}_location": LOCATION,
            f"arrival_{place}_location": LOCATION, "tags": [], "products": products}


@pytest.mark.parametrize("kind", ["train", "flight"])
def test_changes_release_exact_seats_and_keep_paid_balance(vitabench_repo, kind):
    old, same_day_other, target, cheaper = [product(pid, 3, price, date=day, seat_type="regular") for pid, day, price in (
        ("earlier-same-class", DAY, 75), ("booked", DAY, 75), ("new", NEXT_DAY, 83), ("cheap", "2026-08-04", 60),
    )]
    seed = order(kind, "old", "route", [old | {"product_id": "booked", "quantity": 2}], status="paid", total_price=150)
    state = {kind + "s": {"route": transport(kind, [old, same_day_other, target, cheaper])}, "orders": {"old": seed}}
    names = [f"{verb}_{kind}_order" for verb in ("create", "modify", "cancel", "search", "pay")] + [f"get_ota_{kind}_info"]
    session = session_for("ota", state, names)
    snapshot = session.backend.snapshot
    assert "old" in successful(session, f"search_{kind}_order", user_id="me", date=DAY)
    assert "old" not in successful(session, f"search_{kind}_order", user_id="me", date=NEXT_DAY)
    rejected(session, f"create_{kind}_order", **{f"{kind}_id": "route"}, user_id="me", date=NEXT_DAY, seat_id="new", quantity=0)
    assert "16.0" in successful(session, f"modify_{kind}_order", order_id="old", user_id="me", new_date=NEXT_DAY)
    assert "old" in successful(session, f"search_{kind}_order", user_id="me", date=NEXT_DAY, status="unpaid")
    catalog = lambda: [p["quantity"] for p in snapshot()[kind + "s"]["route"]["products"]]
    assert catalog() == [3, 5, 1, 3]
    current = session.business_records()["current"][f"{kind}_orders"]["old"]
    assert (current["paid_balance"], current["pending_supplement"]) == (150, 16)
    rejected(session, f"modify_{kind}_order", order_id="old", user_id="me", new_date="2026-08-04")
    rejected(session, f"cancel_{kind}_order", order_id="old", user_id="other")
    independent = order_id(successful(session, f"create_{kind}_order", **{f"{kind}_id": "route"}, user_id="me",
                                      date=NEXT_DAY, seat_id="new", quantity=1))
    assert "refund amount: 150.0" in successful(session, f"cancel_{kind}_order", order_id="old", user_id="me")
    assert catalog() == [3, 5, 2, 3] and snapshot()["orders"][independent]["status"] == "unpaid"
    rejected(session, f"cancel_{kind}_order", order_id="old", user_id="me")
    assert "refund amount: 0" in successful(session, f"cancel_{kind}_order", order_id=independent, user_id="me")
    assert catalog() == [3, 5, 3, 3]
    assert "quantity=3, seat_id=new" in successful(session, f"get_ota_{kind}_info", **{f"{kind}_id": "route"})
    for day, change, remainder in [(NEXT_DAY, "additional amount: 16.0", 166), ("2026-08-04", "price difference: -30.0", 120)]:
        payment = session_for("ota", state, names)
        assert change in successful(payment, f"modify_{kind}_order", order_id="old", user_id="me", new_date=day)
        if day == NEXT_DAY:
            successful(payment, f"pay_{kind}_order", order_id="old")
        assert f"refund amount: {remainder}.0" in successful(payment, f"cancel_{kind}_order", order_id="old", user_id="me")


@pytest.mark.parametrize("date,old_catalog,expected", [
    (DAY, [(DAY, "premium")], [4]),
    (DAY, [(DAY, "regular")], [6]),
    (None, [(DAY, "premium"), (NEXT_DAY, "regular")], [4, 6]),
    (None, [(DAY, "regular"), (NEXT_DAY, "regular")], [4, 4]),
])
def test_old_train_stock_release_uses_known_product_identity(vitabench_repo, date, old_catalog, expected):
    previous = product("reused", 2, 10, seat_type="regular")
    if date is not None:
        previous["date"] = date
    catalog = [product("reused", 4, 15, date=day, seat_type=seat_type) for day, seat_type in old_catalog]
    target_day = "2026-08-04"
    catalog.append(product("target", 6, 12, date=target_day, seat_type="regular"))
    state = {"trains": {"route": transport("train", catalog)}, "orders": {
        "old": order("train", "old", "route", [previous], status="paid", total_price=20),
    }}
    names = ["modify_train_order", "cancel_train_order", "get_ota_train_info"]

    direct = session_for("ota", state, names)
    assert "refund amount: 20.0" in successful(direct, "cancel_train_order", order_id="old", user_id="me")
    assert direct.backend.snapshot()["orders"]["old"]["status"] == "cancelled"
    assert [p["quantity"] for p in direct.backend.snapshot()["trains"]["route"]["products"]] == [*expected, 6]
    rejected(direct, "cancel_train_order", order_id="old", user_id="me")

    changed = session_for("ota", state, names)
    assert "additional amount: 4.0" in successful(changed, "modify_train_order", order_id="old", user_id="me", new_date=target_day)
    assert changed.backend.snapshot()["orders"]["old"]["products"][0]["product_id"] == "target"
    assert [p["quantity"] for p in changed.backend.snapshot()["trains"]["route"]["products"]] == [*expected, 4]
    if old_catalog[0][1] == "premium":
        info = successful(changed, "get_ota_train_info", train_id="route")
        assert f"seat_type=premium, date={DAY}, price=15.0, quantity=4, seat_id=reused" in info


@pytest.mark.parametrize("kind", ["train", "flight"])
@pytest.mark.parametrize("action", ["cancel", "modify"])
@pytest.mark.parametrize("stock,initial,restored", [({}, None, None), ({"quantity": None}, None, None), ({"quantity": 0}, 0, 2)],
                         ids=["omitted", "null", "known-zero"])
def test_historical_transport_edits_only_restore_known_stock(vitabench_repo, kind, action, stock, initial, restored):
    old_seat = {"product_id": "old", "date": DAY, "seat_type": "regular", "price": 12}
    target = product("new", 5, date=NEXT_DAY, seat_type="regular")
    table = f"{kind}s"
    state = {table: {"route": transport(kind, [old_seat | stock, target])}, "orders": {
        "old": order(kind, "old", "route", [old_seat | {"quantity": 2}], status="paid", total_price=24),
        "legacy": order(kind, "legacy", "route", [old_seat]),
    }}
    create, cancel, change, info = [f"{name}_{kind}_order" for name in ("create", "cancel", "modify")] + [f"get_ota_{kind}_info"]
    route = {f"{kind}_id": "route"}
    book_old = route | {"user_id": "me", "date": DAY, "seat_id": "old", "quantity": 1}
    operation = {"user_id": "me", "order_id": "old"}
    session = session_for("ota", state, [create, cancel, change, info])
    assert f"quantity={initial}, seat_id=old" in successful(session, info, **route)
    rejected(session, create, **book_old)
    if action == "cancel":
        assert "refund amount: 24.0" in successful(session, cancel, **operation)
        rejected(session, cancel, **operation)
    else:
        successful(session, change, **operation, new_date=NEXT_DAY)
    current = session.backend.snapshot()
    assert current[table]["route"]["products"] == [
        old_seat | {"quantity": restored}, target | {"quantity": 5 if action == "cancel" else 3},
    ]
    assert f"quantity={restored}, seat_id=old" in successful(session, info, **route)
    records = session.business_records()
    for time, expected in [("before", initial), ("current", restored)]:
        [listing] = [p for p in records[time][f"{kind}_inventory"]["route"]["products"] if p["product_id"] == "old"]
        assert listing["quantity"] == expected
        assert records[time][f"{kind}_orders"]["legacy"]["products"] == [old_seat]
    if action == "cancel":
        assert current["orders"]["old"]["status"] == "cancelled"
    else:
        assert current["orders"]["old"]["products"] == [target | {"quantity": 2}]
    if restored == 2:
        successful(session, create, **book_old)
        assert session.backend.snapshot()[table]["route"]["products"][0]["quantity"] == 1
    else:
        rejected(session, create, **book_old)


@pytest.mark.parametrize("kind", ["train", "flight"])
@pytest.mark.parametrize("stock,error", [({}, "Inventory is not available"), ({"quantity": None}, "Inventory is not available"),
                                         ({"quantity": 0}, "Available: 0")], ids=["omitted", "null", "known-zero"])
def test_transport_change_reports_unknown_and_sold_out_targets_separately(vitabench_repo, kind, stock, error):
    old = product("old", 2, date=DAY, seat_type="regular")
    target = {"product_id": "target", "date": NEXT_DAY, "price": 12, "seat_type": "regular", **stock}
    state = {f"{kind}s": {"route": transport(kind, [old, target])}, "orders": {
        "old": order(kind, "old", "route", [old | {"quantity": 1}], status="paid", total_price=12),
    }}
    name = f"modify_{kind}_order"
    session = session_for("ota", state, [name])
    result = rejected(session, name, user_id="me", order_id="old", new_date=NEXT_DAY)
    assert error in result
    if stock.get("quantity") is None:
        assert "Available:" not in result


@pytest.mark.parametrize("kind", ["train", "flight"])
@pytest.mark.parametrize("departure,allowed", [
    ("09:59", False), (f"{DAY} 09:59:59", False), ("10:00:00", True), ("10:01", True),
    (f"{DAY} 10:00:01", True), ("", True), ("not-a-time", True), ("25:99", True), (f"{NEXT_DAY} 09:59:00", True),
])
def test_same_day_transport_departure_checks_only_known_elapsed_targets(vitabench_repo, kind, departure, allowed):
    table = f"{kind}s"
    old_seat = product("old", 2, date="2026-08-01", seat_type="regular")
    target = product("today", 5, date=DAY, seat_type="regular")
    future = product("tomorrow", 5, date=NEXT_DAY, seat_type="regular")
    state = {"time": f"{DAY} 10:00:00", table: {
        "route": transport(kind, [old_seat, target, future]) | {"departure_time": departure},
    }, "orders": {"old": order(kind, "old", "route", [old_seat | {"quantity": 1}], status="paid", total_price=12)}}
    create, change, cancel = [f"{name}_{kind}_order" for name in ("create", "modify", "cancel")]
    session = session_for("ota", state, [create, change, cancel])
    booking = {f"{kind}_id": "route", "user_id": "me", "quantity": 1}
    operation = {"user_id": "me", "order_id": "old"}
    check = successful if allowed else rejected
    changed = check(session, change, **operation, new_date=DAY)
    result = check(session, create, **booking, date=DAY, seat_id="today")
    if not allowed:
        assert "departure time" in result and "departure time" in changed
    current = session.backend.snapshot()
    assert current[table]["route"]["products"] == (
        [old_seat | {"quantity": 3}, target | {"quantity": 3}, future] if allowed else [old_seat, target, future])
    assert current["orders"]["old"]["products"][0]["date"] == (DAY if allowed else old_seat["date"])
    rejected(session, create, **booking, date=old_seat["date"], seat_id="old")
    rejected(session, change, **operation, new_date=old_seat["date"])
    successful(session, create, **booking, date=NEXT_DAY, seat_id="tomorrow")
    successful(session, cancel, **operation)
    assert session.backend.snapshot()[table]["route"]["products"] == [
        old_seat | {"quantity": 3}, target | {"quantity": 4 if allowed else 5}, future | {"quantity": 4},
    ]


def test_hotel_and_attraction_public_ids_and_cancellation(vitabench_repo):
    rooms = [product("r1", 1, date=DAY, room_type="double"), {"product_id": "r2", "date": DAY, "room_type": "single"}]
    tickets = [product(pid, quantity, date=DAY, ticket_type=kind) for pid, quantity, kind in (
        ("t1", 4, "adult"), ("t2", None, "student"), ("t3", -1, "senior"),
    )] + [{"product_id": "t4", "date": DAY, "ticket_type": "child"}]
    base = {"location": LOCATION, "score": 4.5, "tags": []}
    state = {"hotels": {"hotel": base | {"hotel_id": "hotel", "hotel_name": "Bay Hotel", "star_rating": 4, "products": rooms}},
             "attractions": {"venue": base | {"attraction_id": "venue", "attraction_name": "Museum", "description": "Art",
                                              "opening_hours": "10:00-17:00", "ticket_price": 12, "products": tickets}}}
    names = ["hotel_search_recommend", "get_ota_attraction_info", "create_attraction_order", "cancel_attraction_order",
             "get_ota_hotel_info", "create_hotel_order", "cancel_hotel_order"]
    session = session_for("ota", state, names)
    assert "Bay Hotel" in successful(session, "hotel_search_recommend", city_name="Harbor City")
    assert successful(session, "hotel_search_recommend", city_name="Harbor City", key_words=[]) == successful(
        session, "hotel_search_recommend", city_name="Harbor City")
    assert "No hotels" in successful(session, "hotel_search_recommend", city_name="ZZZZZZZZ")
    detail = successful(session, "get_ota_attraction_info", attraction_id="venue")
    assert "attraction_id=venue" in detail and "ticket_id=t1" in detail and "attraction_id=t1" not in detail
    assert "quantity=None, room_id=r2" in successful(session, "get_ota_hotel_info", hotel_id="hotel")
    rejected(session, "create_hotel_order", hotel_id="hotel", room_id="r2", user_id="me")
    for pid, quantity in [("t2", None), ("t3", -1), ("t4", None)]:
        assert f"quantity={quantity}, ticket_id={pid}" in detail
        assert f"attraction_id={pid}" not in detail
        rejected(session, "create_attraction_order", attraction_id="venue", ticket_id=pid, user_id="me", date=DAY, quantity=1)
    booked = successful(session, "create_attraction_order", attraction_id="venue", ticket_id="t1", user_id="me", date=DAY, quantity=3)
    assert "ticket_id=t1" in booked
    hot = order_id(successful(session, "create_hotel_order", hotel_id="hotel", room_id="r1", user_id="me"))
    rejected(session, "create_hotel_order", hotel_id="hotel", room_id="r1", user_id="me")
    for kind, oid in [("hotel", hot), ("attraction", order_id(booked))]:
        successful(session, f"cancel_{kind}_order", order_id=oid, user_id="me")
        rejected(session, f"cancel_{kind}_order", order_id=oid, user_id="me")
    assert {k: session.backend.snapshot()[k] for k in ("hotels", "attractions")} == {
        k: session.initial_snapshot[k] for k in ("hotels", "attractions")}


def shop(sid, *products, enabled=True):
    return {"shop_id": sid, "shop_name": sid, "score": 4.0, "location": LOCATION, "tags": [], "enable_book": enabled,
            "book_price": 0, "enable_reservation": enabled, "products": list(products)}


def test_instore_ownership_history_stock_and_reservation_defaults(vitabench_repo):
    active = {"reservation_id": "own-reservation", "shop_id": "closed", "reservation_time": f"{DAY} 10:00:00",
              "update_time": TIME, "customer_id": "me", "customer_count": 3, "status": "unconsumed"}
    seed = order("instore", "old-missing", "open", [product("retired", 2)])
    state = {"shops": {"open": shop("open", product("pack", 4, shop_id="open", name="meal", tags=[])),
                       "closed": shop("closed", product("pack", 9, 100, shop_id="closed", name="other meal", tags=[]), enabled=False)},
             "orders": {"old-missing": seed, "foreign": seed | {"order_id": "foreign", "user_id": "other"}},
             "reservations": {"own-reservation": active, "foreign-reservation": active | {
                 "reservation_id": "foreign-reservation", "customer_id": "other"}, "used": active | {
                 "reservation_id": "used", "status": "consumed"}}}
    names = ["create_instore_product_order", "get_instore_orders", "instore_cancel_order", "instore_book",
             "instore_reservation", "instore_modify_reservation", "instore_cancel_reservation", "search_instore_reservation"]
    session = session_for("instore", state, names)
    menu = {tool.name: tool for tool in session.backend.tool_specs()}
    assert "fixed-time" in menu["instore_book"].description
    assert "restaurant seats" in menu["instore_reservation"].description
    assert "changed in place" in menu["instore_reservation"].description
    assert "seat reservation" in menu["instore_modify_reservation"].description
    for name in ("instore_reservation", "instore_modify_reservation"):
        assert "reservation" in menu[name].parameters["properties"]["time"]["description"]
    args = {"shop_id": "open", "product_id": "pack", "user_id": "me"}
    first = order_id(successful(session, names[0], **args))
    initial_order = deepcopy(session.backend.snapshot()["orders"][first])
    assert initial_order["products"][0]["shop_id"] == "open"
    second = order_id(successful(session, names[0], **args, quantity=2))
    current = session.backend.snapshot()
    assert current["orders"][first] == initial_order
    assert current["shops"]["open"]["products"][0]["quantity"] == 1
    assert current["shops"]["closed"]["products"][0]["quantity"] == 9
    lines = successful(session, "get_instore_orders", user_id="me").splitlines()
    assert any(first in line and "quantity=1," in line for line in lines)
    assert any(second in line and "quantity=2," in line for line in lines)
    for count in (0, -1, 2, True):
        rejected(session, names[0], **args, quantity=count)
    rejected(session, "instore_cancel_order", order_id="foreign")
    successful(session, "instore_cancel_order", order_id="old-missing")
    successful(session, "instore_cancel_order", order_id=first)
    rejected(session, "instore_cancel_order", order_id=first)
    assert session.backend.snapshot()["shops"]["open"]["products"][0]["quantity"] == 2
    for name in ("instore_book", "instore_reservation"):
        rejected(session, name, user_id="me", shop_id="closed", time=f"{DAY} 12:00:00")
        rejected(session, name, user_id="me", shop_id="open", time=f"{DAY} 12:00:00", customer_count=0)
    rejected(session, "search_instore_reservation", user_id="me", reservation_id="foreign-reservation")
    rejected(session, "instore_cancel_reservation", reservation_id="foreign-reservation")
    rejected(session, "instore_cancel_reservation", reservation_id="used")
    assert "customer_count=3" in successful(session, "instore_modify_reservation", reservation_id="own-reservation", time=f"{DAY} 13:00:00")
    rejected(session, "instore_modify_reservation", reservation_id="own-reservation", time=f"{DAY} 14:00:00", customer_count=0)


def test_delivery_product_reads_use_the_delivery_catalog_with_cross_domain_ids(vitabench_repo):
    listed = product("shared", 4, store_id="shop", store_name="Cafe", name="Soup", attributes=["Hot", "Cold"], tags=[])
    store = {"store_id": "shop", "name": "Cafe", "score": 4.0, "location": LOCATION, "tags": [], "products": [listed]}
    common = {"user_id": "me", "time": TIME}
    spec = VitaBenchEnvSpec(backend="vitabench", domains=["delivery", "ota"], initial_state={
        "delivery": common | {"stores": {"shop": store}},
        "ota": common | {"trains": {"route": transport("train", [product("shared", 8, date=DAY, seat_type="regular")])}},
    })
    names = ["get_delivery_product_info", "delivery_product_search_recommend", "create_delivery_order", "get_ota_train_info"]
    tools = list(create_tool_backend(spec, names).tool_specs())
    public = PublicSession(session_id="case", phase="learning", initial_prompt="Find soup and check my train.", tools=tools)
    session = ToolSession(public, spec)

    assert "product_name=Soup" in successful(session, "get_delivery_product_info", product_id="shared")
    assert "quantity=8, seat_id=shared" in successful(session, "get_ota_train_info", train_id="route")
    successful(session, "create_delivery_order", user_id="me", store_id="shop", product_ids=["shared"], product_cnts=[1],
               address=LOCATION["address"], dispatch_time=f"{DAY} 10:00:00", attributes=["Cold"])
    for output in (successful(session, "get_delivery_product_info", product_id="shared"),
                   successful(session, "delivery_product_search_recommend", keywords=["Soup"])):
        assert "product_name=Soup" in output and "attributes=Hot, Cold, quantity=3" in output
    assert "quantity=8, seat_id=shared" in successful(session, "get_ota_train_info", train_id="route")


def test_delivery_cart_inventory_and_legacy_order_edits(vitabench_repo):
    def store(sid, pid, count):
        return {"store_id": sid, "name": sid, "score": 4.1, "location": LOCATION, "tags": [], "products": [
            product(pid, count, store_id=sid, store_name=sid, name="soup", attributes=["Hot", "Cold"], tags=[])]}

    old = order("delivery", "retired", "a", [product("missing", 2)], note="old", dispatch_time=f"{DAY} 10:00:00")
    state = {"stores": {"a": store("a", "p", 5), "b": store("b", "q", 7)},
             "orders": {"retired": old, "foreign": old | {"order_id": "foreign", "user_id": "other"},
                        "delivered": old | {"order_id": "delivered", "status": "delivered"}}}
    names = ["create_delivery_order", "get_delivery_product_info", "get_delivery_order_detail", "search_delivery_orders",
             "cancel_delivery_order", "modify_delivery_order"]
    session = session_for("delivery", state, names)
    args = {"user_id": "me", "store_id": "a", "product_ids": ["p", "p"], "product_cnts": [1, 2], "address": LOCATION["address"],
            "dispatch_time": f"{DAY} 10:00:00", "attributes": ["Cold", "Hot"]}
    assert "No delivery orders" in successful(session, "search_delivery_orders", user_id="me", status="paid")
    rejected(session, "search_delivery_orders", user_id="other")
    for invalid in [{"product_ids": [], "product_cnts": []}, {"product_ids": ["p", "q"]}, {"product_cnts": [0, 1]},
                    {"product_cnts": [1]}, {"product_cnts": [3, 3]}, {"attributes": ["Hot", "Cold", "extra"]}]:
        rejected(session, names[0], **(args | invalid))
    first = order_id(successful(session, names[0], **args))
    second = order_id(successful(session, names[0], **(args | {"product_cnts": [1, 1], "attributes": ["Hot"]})))
    assert "attributes=Hot, Cold, quantity=0" in successful(session, "get_delivery_product_info", product_id="p")
    detail = successful(session, "get_delivery_order_detail", order_id=first)
    assert "attributes=Cold, quantity=1" in detail and "attributes=Hot, quantity=2" in detail
    rejected(session, "get_delivery_order_detail", order_id="foreign")
    rejected(session, "modify_delivery_order", order_id="foreign", note="new")
    rejected(session, "cancel_delivery_order", order_id="delivered")
    successful(session, "modify_delivery_order", order_id="retired", note="")
    successful(session, "cancel_delivery_order", order_id="retired")
    successful(session, "cancel_delivery_order", order_id=first)
    rejected(session, "cancel_delivery_order", order_id=first)
    rejected(session, "modify_delivery_order", order_id=first, note="new")
    assert session.backend.snapshot()["orders"][second]["status"] == "unpaid"
    assert "attributes=Hot, Cold, quantity=3" in successful(session, "get_delivery_product_info", product_id="p")
