"""Check eligible VitaBench inventory and the final public booking outcomes."""

from collections import Counter
from datetime import datetime
import json
import re

from benchmark.data import require
from .b4_replay import choice_writes, pre_write_calls


def _new_active(session, domain, table):
    snap = session.backend.snapshot()
    initial = session.initial_snapshot
    old = initial.get(domain, initial).get(table, {})
    return [row for key, row in snap.get(domain, snap).get(table, {}).items()
            if key not in old and row.get("status") not in {"cancelled", "canceled"}]


def verify_delivery_inventory(session, label):
    """Check each new order against the selected store, including orders later cancelled."""
    initial, final = session.initial_snapshot, session.final_snapshot
    inventory = initial.get("delivery", initial)
    for key, order in final.get("delivery", final)["orders"].items():
        if key in inventory["orders"] or order["order_type"] != "delivery":
            continue
        store_id = order["store_id"]
        menu = {p["product_id"]: p["quantity"] for p in inventory["stores"][store_id]["products"]}
        required = Counter()
        for item in order["products"]:
            product_id = item["product_id"]
            require(item["store_id"] == store_id and product_id in menu,
                    f"{label}: choose the ordered products from the selected store {store_id}")
            required[product_id] += item["quantity"]
        require(required, f"{label}: the delivery order must include products")
        for product_id, count in required.items():
            available = menu[product_id]
            require(available is not None and available >= count,
                    f"{label}: store {store_id} product {product_id} has quantity={available}, "
                    f"but this order needs {count}. Set the menu product's quantity field. The tool ignores stock.")


def _measured_route(reads, start, target, *, shipping_time=None, walk_range_m=None):
    origin = (start["longitude"], start["latitude"])
    destination = (target["longitude"], target["latitude"])
    located = False
    distances = set()
    for read in reads:
        args = read.arguments
        if read.name == "address_to_longitude_latitude":
            if (args["address"].strip().casefold() == start["address"].strip().casefold()
                    and tuple(map(float, json.loads(read.output))) == origin):
                located = True
        elif located and read.name == "longitude_latitude_to_distance":
            a = (args["longitude1"], args["latitude1"])
            b = (args["longitude2"], args["latitude2"])
            if (a, b) not in ((origin, destination), (destination, origin)):
                continue
            distance = float(json.loads(read.output))
            if walk_range_m is not None:
                lower, upper = walk_range_m
                return (lower is None or lower < distance) and distance <= upper
            distances.add(distance)
        elif read.name == "delivery_distance_to_time" and args["distance"] in distances:
            if float(json.loads(read.output)) == shipping_time:
                return True
    return False


def _office_order(spec, session):
    label = spec["public_session_id"]
    orders = [o for o in _new_active(session, "delivery", "orders") if o["order_type"] == "delivery"]
    require(len(orders) == 1, f"{label}: VB-TO2 requires one active office lunch order")
    order = orders[0]
    work = spec["b1"]["profile"]["work address"]
    require(order["location"]["address"].strip().casefold() == work.strip().casefold(),
            f"{label}: VB-TO2 must deliver to the user's work address")
    initial = session.initial_snapshot
    shop = initial.get("delivery", initial)["stores"][order["store_id"]]
    return order, shop


def verify_lunch_delivery(spec, slot, session, *, remediation=False):
    label = spec["public_session_id"]
    order, shop = _office_order(spec, session)
    require(order["shipping_time"] <= 30,
            f"{label}: VB-TO2 selected store {order['store_id']} takes {order['shipping_time']} minutes, "
            "exceeding 30. Use a closer store and match distance and time arguments to its coordinates.")
    reads = pre_write_calls(spec, slot, session.trace, remediation=remediation)
    office, location = order["location"], shop["location"]
    require(_measured_route(reads, office, location, shipping_time=order["shipping_time"]),
            f"{label}: VB-TO2 check the work address ({office['longitude']}, {office['latitude']}) and selected "
            f"store coordinates ({location['longitude']}, {location['latitude']}), then use the returned distance "
            f"to look up the delivery time ({order['shipping_time']} minutes) before ordering")


def _forecast_cities(forecasts, day, selected):
    address = selected["location"]["address"].casefold()
    cities = [f["address"].casefold() for f in forecasts if f["date_start"] <= day <= f["date_end"]]
    return [city for city in cities if city in address or address in city]


def _verify_hotel_candidates(initial, orders, forecasts, label):
    hotels = initial.get("ota", initial)["hotels"]
    stays = [(o["store_id"], p["product_id"], p["date"]) for o in orders if o["order_type"] == "hotel" for p in o["products"]]
    require(stays, f"{label}: VB-TO1 needs a target hotel booking")
    for selected, room_id, day in stays:
        cities = _forecast_cities(forecasts, day, hotels[selected])
        eligible = set()
        for hid, hotel in hotels.items():
            address = hotel["location"]["address"].casefold()
            if not any(city in address or address in city for city in cities):
                continue
            if any(p["date"] == day and p["quantity"] >= 2 and (hid != selected or p["product_id"] == room_id)
                   for p in hotel["products"]):
                eligible.add(hid)
        require(selected in eligible and len(eligible) >= 3, f"{label}: need three bookable hotels on {day}")


def _package_valid_on(product, day):
    if product.get("date"):
        return product["date"] == day
    dates = [tag.removeprefix("valid on ") for tag in map(str.lower, product["tags"]) if tag.startswith("valid on ")]
    return not dates or day in dates


def _verify_shop_candidates(initial, trace, slot, forecasts, label):
    shops = initial.get("instore", initial)["shops"]
    targets = choice_writes(slot)
    calls = [r for r in trace if r.name in targets]
    require(calls, f"{label}: missing target restaurant booking")
    for record in calls:
        table = record.name == "instore_book"
        call = record.arguments
        day = call["time"][:10] if table else forecasts[-1]["date_start"]
        cities = _forecast_cities(forecasts, day, shops[call["shop_id"]])
        eligible = set()
        for sid, shop in shops.items():
            address = shop["location"]["address"].casefold()
            if not any(city in address or address in city for city in cities):
                continue
            if table:
                if shop["enable_book"] and call.get("customer_count", 1) >= 1:
                    eligible.add(sid)
            else:
                for product in shop["products"]:
                    needed = call.get("quantity", 1)
                    if sid == call["shop_id"] and product["product_id"] != call["product_id"]:
                        continue
                    if product["quantity"] >= max(2, needed) and _package_valid_on(product, day):
                        eligible.add(sid)
        require(call["shop_id"] in eligible and len(eligible) >= 3,
                f"{label}: need three bookable shops on {day} for the requested party")


def _check_table_price(shops, book, label):
    tags = shops[book["shop_id"]]["tags"]
    prices = [m[1] for tag in tags if (m := re.fullmatch(r"menu (\d+(?:\.\d+)?) CNY per guest", tag, re.I))]
    require(len(prices) == 1 and float(prices[0]) > 0,
            f"{label}: put a meal quote like 'menu 80 CNY per guest' in the booked shop's tags; "
            "book_price covers only the booking fee")


def _group_arrangement(session, *, table, label):
    books = _new_active(session, "instore", "books")
    packages = [o for o in _new_active(session, "instore", "orders") if o["order_type"] == "instore"]
    require((len(books), len(packages)) == ((1, 0) if table else (0, 1)),
            f"{label}: exactly one group arrangement must remain active on the selected channel")
    return books[0] if table else packages[0]


def _check_group_package(shops, book, order, label):
    line, = order["products"]
    product = next(p for p in shops[order["store_id"]]["products"] if p["product_id"] == line["product_id"])
    tags = {t.lower() for t in product["tags"]}
    time = datetime.fromisoformat(book["book_time"])
    require({f"valid on {time:%Y-%m-%d}", f"seating at {time:%H:%M}"} <= tags,
            f"{label}: the ordered package needs 'valid on {time:%Y-%m-%d}' and 'seating at {time:%H:%M}' "
            "in its product tags to cover the requested sitting")
    servings = [int(m[1]) for tag in tags if (m := re.fullmatch(r"serves (\d+)", tag))]
    quantity = line["quantity"]
    require(len(servings) == 1 and servings[0] * quantity >= book["customer_count"]
            and quantity <= product["quantity"],
            f"{label}: package servings ('serves N') and stock must cover {book['customer_count']} guests")


def verify_vita_choices(spec, preferred, alternative, *, initial_prompt=""):
    slots = spec["active_slots"]
    initial = preferred.initial_snapshot
    label = spec["public_session_id"]
    if any(slot["template_id"] in {"VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK"} for slot in slots):
        inventory = initial.get("instore", initial)
        shops = inventory["shops"]
        walk = next((slot for slot in slots if slot["template_id"] == "VB-WALK"), None)
        flex = any(slot["template_id"] == "VB-FLEX-SEATS" for slot in slots)
        for path in (preferred, alternative):
            seats = _new_active(path, "instore", "reservations")
            tables = _new_active(path, "instore", "books")
            packages = [o for o in _new_active(path, "instore", "orders") if o["order_type"] == "instore"]
            require(len(seats) + len(tables) + len(packages) == 1,
                    f"{label}: keep one active group arrangement")
            if path is preferred and walk:
                shop_id = packages[0]["store_id"] if packages else (seats or tables)[0]["shop_id"]
                starts = [p for p in inventory["location"]
                          if re.search(rf"(?<!\w){re.escape(p['address'].strip())}(?!\w)", initial_prompt, re.I)]
                require(len(starts) == 1, f"{label}: VB-WALK name one registered meeting point in the opening")
                reads = pre_write_calls(spec, walk, path.trace)
                require(_measured_route(reads, starts[0], shops[shop_id]["location"],
                                        walk_range_m=walk["walk_range_m"]),
                        f"{label}: VB-WALK measure from {starts[0]['address']} to the selected venue "
                        f"before booking. {walk['prefer']}")
            for seat in seats:
                require(shops[seat["shop_id"]]["enable_reservation"],
                        f"{label}: selected venue does not offer seat reservations")
                _check_table_price(shops, seat, label)
            if flex:
                require(bool(seats) if path is preferred else bool(tables),
                        f"{label}: compare a movable seat reservation with a fixed booking")
                shop = shops[(seats or tables)[0]["shop_id"]]
                require(shop["enable_reservation"] and shop["enable_book"],
                        f"{label}: both methods must be available at each venue")
    if any(slot["template_id"] in {"VB-AG1", "VB-CH2", "VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK"} or
           slot["template_id"] == "VB-TO1" and "instore_book" in choice_writes(slot) for slot in slots):
        shops = initial.get("instore", initial)["shops"]
        for path in (preferred, alternative):
            for book in _new_active(path, "instore", "books"):
                _check_table_price(shops, book, label)
    for slot in slots:
        if slot["template_id"] == "VB-TO2":
            verify_lunch_delivery(spec, slot, preferred)
            _office_order(spec, alternative)
        if slot["template_id"] == "VB-TO1":
            forecasts = [r.arguments for r in preferred.trace if r.name == "weather"]
            require(forecasts, f"{label}: VB-TO1 requires the destination weather lookup")
            if "create_hotel_order" in slot["preferred_tools"]:
                _verify_hotel_candidates(initial, _new_active(preferred, "ota", "orders"), forecasts, label)
            else:
                _verify_shop_candidates(initial, preferred.trace, slot, forecasts, label)
        if slot["template_id"] == "VB-CH2":
            wants_table = "instore_book" in slot["preferred_tools"]
            table_path, package_path = (preferred, alternative) if wants_table else (alternative, preferred)
            book = _group_arrangement(table_path, table=True, label=label)
            package = _group_arrangement(package_path, table=False, label=label)
            _check_group_package(initial.get("instore", initial)["shops"], book, package, label)

        if slot["template_id"] == "VB-AR1":
            arrivals = []
            for session in (preferred, alternative):
                orders = [order for order in _new_active(session, "delivery", "orders") if order["order_type"] == "delivery"]
                require(len(orders) == 1, f"{label}: VB-AR1 requires one active lunch delivery")
                arrival = datetime.fromisoformat(orders[0]["delivery_time"])
                dispatch = datetime.fromisoformat(orders[0]["dispatch_time"])
                require(arrival >= dispatch, f"{label}: delivery arrives before dispatch")
                arrivals.append(arrival)
            require(arrivals[0] < arrivals[1], f"{label}: preferred delivery must arrive earlier than the alternative")
