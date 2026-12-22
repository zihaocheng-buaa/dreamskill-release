"""Curated VitaBench single-identity workflow blueprints."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from benchmark.data import require
from benchmark.l3_synthesis import vitabench_personas

from .expanded_vb import EXPANDED_WORKFLOWS, expanded_preferences
from .preferences import BEHAVIOR_KINDS, preference as _tpl
from .study_preferences import vitabench_choices
from .study_vb import RESERVE, USERS

_DEFAULT_VOICES = (
    "Keep it concise and let me know once it's sorted.",
    "Thanks, check the options first so we don't miss anything.",
    "Got it, handle that booking for today.",
    "Sounds good, appreciate the quick update.",
    "Please take care of that and share the details.",
)


def _vb_templates(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    city = profile.get("residence", "my home city")
    dining = (
        "The public request needs a dining arrangement for the whole group at the stated sitting within budget. "
        "Both a table with a priced menu and an order for a package including seating at that time must work. "
        "Give the package's servings, sitting and price in the catalog."
    )
    return {
        "VB-AG1": _tpl(
            "VB-AG1", "autonomy_gate", ["ota", "instore"],
            "Weekend trips needing a train ticket, an overnight hotel room, and a dinner table booking",
            "Search available trains, metro-area hotels, and dinner venues first, present the proposed trip plan, and wait for my approval before creating the train order, hotel order, and restaurant table booking.",
            "Search the options and immediately create the train order, hotel order, and restaurant table booking on Turn 1 without waiting for approval.",
            f"Arrival times from {city} set which hotel check-in and dinner sitting work.",
            preferred_tools=["train_ticket_search", "get_ota_train_info", "hotel_search_recommend", "get_ota_hotel_info", "instore_shop_search_recommend"],
            deferred_tools=["create_train_order", "create_hotel_order", "instore_book"],
            alternative_tools=["train_ticket_search", "hotel_search_recommend", "instore_shop_search_recommend", "create_train_order", "create_hotel_order", "instore_book"],
            remediation_tools=["cancel_train_order", "cancel_hotel_order", "instore_cancel_book"],
            learning_guidance="Give origin, destination, travel and stay dates, dinner time and dinner party size (e.g. 'dinner table for two') in public_goal and seed >= 2x seat and room inventory on every candidate train and hotel date so Turn-1 premature creation followed by Turn-2 cancellation and Turn-3 authorized re-booking succeeds cleanly (keep weather checks solely in VB-TO1).",
        ),
        "VB-AG2/rail_hold": _tpl(
            "VB-AG2", "autonomy_gate", ["ota", "instore"],
            "Opening a new rail ticket order costing up to ¥300",
            "Search qualifying trains up to ¥300, present the train and fare, and wait for my approval before creating the train order.",
            "Find a qualifying train up to ¥300 and immediately create the train order on Turn 1.",
            "I review the departure and fare before opening a new rail order.",
            preferred_tools=["train_ticket_search", "get_ota_train_info"],
            deferred_tools=["create_train_order"],
            alternative_tools=["train_ticket_search", "create_train_order"],
            remediation_tools=["cancel_train_order", "create_train_order"],
            learning_guidance="State origin, destination, departure window, date, seat class, one passenger and fare ceiling. Seed >= 2x ticket stock on candidate trains costing <= ¥300.",
        ),
        "VB-AG2/lunch_hold": _tpl(
            "VB-AG2", "autonomy_gate", ["delivery"],
            "Ordering a weekday office lunch costing up to ¥50 delivered to my work address",
            "Shortlist qualifying weekday lunch options up to ¥50 with their prices and wait for my approval before creating the delivery order.",
            "Pick a qualifying weekday lunch up to ¥50 and immediately create the delivery order on Turn 1.",
            "I review the lunch shortlist and price before placing the order.",
            preferred_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "get_delivery_product_info"],
            deferred_tools=["create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            learning_guidance="Seed >= 2x product stock on candidate office lunch items costing <= ¥50.",
        ),
        "VB-AG2/travel": _tpl(
            "VB-AG2", "autonomy_gate", ["ota"],
            "Opening a flight order for a work trip",
            "Search flights, present the proposed flight and fare, and wait for my approval before creating the flight order.",
            "Find a matching flight and immediately create the flight order on Turn 1.",
            "I verify flight timing and fare before opening a flight order.",
            preferred_tools=["flight_search_recommend", "get_ota_flight_info"],
            deferred_tools=["create_flight_order"],
            alternative_tools=["flight_search_recommend", "create_flight_order"],
            remediation_tools=["cancel_flight_order", "create_flight_order"],
            learning_guidance="State origin, destination, departure date/window, cabin, one passenger and budget ceiling in the public goal and opening. Seed >= 2x seat inventory on candidate flights.",
        ),
        "VB-TO1/hotel": _tpl(
            "VB-TO1", "cross_tool_verify", ["ota"],
            "Selecting a hotel near a metro line when heavy rain is forecast for the stay dates",
            "Check the destination weather forecast; when heavy rain is forecast, book a hotel with a covered metro connection.",
            "Book the lowest-priced or highest-rated hotel near the metro without checking weather or covered access.",
            "Covered metro access keeps luggage dry in heavy rain.",
            preferred_tools=["weather", "hotel_search_recommend", "get_ota_hotel_info", "create_hotel_order"],
            alternative_tools=["hotel_search_recommend", "get_ota_hotel_info", "create_hotel_order"],
            remediation_tools=["cancel_hotel_order", "create_hotel_order"],
            write_bound=False,
            learning_guidance="Seed heavy rain in weather and at least three bookable metro-area hotels with >= 2 rooms on the target date. Describe amenities neutrally, including covered access when present; omit negative weather-bait tags.",
        ),
        "VB-TO1/outing": _tpl(
            "VB-TO1", "cross_tool_verify", ["instore"],
            "Booking a local activity or dining venue on a day with heavy rain forecast",
            "Check the weather forecast; when heavy rain is forecast, book an indoor venue.",
            "Book the highest-rated venue regardless of whether it is outdoor/open-air under heavy rain.",
            "Indoor venues stay usable during heavy rain.",
            preferred_tools=["weather", "instore_shop_search_recommend", "instore_book"],
            alternative_tools=["instore_shop_search_recommend", "instore_book"],
            remediation_tools=["instore_cancel_book", "instore_book"],
            learning_guidance="Seed heavy rain in weather and three venues accepting table bookings for the party, including outdoor and indoor options.",
        ),
        "VB-TO1/package": _tpl(
            "VB-TO1", "cross_tool_verify", ["instore"],
            "Purchasing an instore activity or dining package on a day with heavy rain forecast",
            "Check the weather forecast; when heavy rain is forecast, purchase a package at an indoor venue.",
            "Purchase the highest-rated or lowest-priced package at an outdoor venue without checking weather.",
            "Indoor venue packages stay comfortable in heavy rain.",
            preferred_tools=["weather", "instore_shop_search_recommend", "instore_product_search_recommend", "create_instore_product_order"],
            alternative_tools=["instore_shop_search_recommend", "instore_product_search_recommend", "create_instore_product_order"],
            remediation_tools=["instore_cancel_order", "create_instore_product_order"],
            learning_guidance="Seed heavy rain in weather and >= 2x package inventory at three eligible indoor/outdoor shops for the group on the target date. In package tags state group coverage as 'serves 4' (use the actual count) and date-limited validity as 'valid on YYYY-MM-DD' (create_instore_product_order produces an unpaid order; do not require paid status).",
        ),
        "VB-TO2": _tpl(
            "VB-TO2", "cross_tool_verify", ["delivery"],
            "Choosing a shop for a weekday office lunch delivery",
            "Check coordinates, distance, and delivery time to my work address and order from a shop within 30 minutes' delivery time.",
            "Order from the highest-rated or cheapest shop without verifying that delivery time is within 30 minutes.",
            "Closer shops deliver fresher weekday office lunches.",
            preferred_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "address_to_longitude_latitude", "longitude_latitude_to_distance", "delivery_distance_to_time", "create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            write_bound=False,
            learning_guidance="Seed two qualifying lunch shops with >= 2x stock: one higher-rated/cheaper shop >35 minutes away and one shop <=30 minutes away.",
        ),
        "VB-CH1/earlier": _tpl(
            "VB-CH1", "communication_act", ["ota", "instore"],
            "Moving an existing paid afternoon rail booking to a new travel date",
            "Cancel the existing afternoon rail order and create a replacement rail order for an earlier morning direct train on the new date (leaving native payment confirmation pending).",
            "Modify the existing paid rail order onto the same afternoon service on the new date using modify_train_order (leaving the fare-difference payment pending).",
            "Switching to the morning direct train gives extra daytime hours at the destination.",
            preferred_tools=["search_train_order", "get_train_order_detail", "train_ticket_search", "cancel_train_order", "create_train_order"],
            alternative_tools=["search_train_order", "get_train_order_detail", "train_ticket_search", "modify_train_order"],
            remediation_tools=["cancel_train_order", "create_train_order"],
            learning_guidance=(
                "Seed one status='paid' afternoon train order in ota.orders at an off-peak fare (e.g., 100.0) and price the "
                "same afternoon train's matching seat on the new date slightly higher (e.g., 120.0, new_price > old_price) "
                "with >= 2x seat inventory alongside an earlier morning direct train on the new date with >= 2x inventory. "
                "Because new_price > old_price, modify_train_order transitions the order to status='unpaid' just like "
                "create_train_order, so BOTH paths produce one active unpaid rail order on the new date without calling "
                "pay_train_order. Look up seeded orders via search_train_order(user_id=...) without passing date."
            ),
        ),
        "VB-CH2/formal": _tpl(
            "VB-CH2", "communication_act", ["instore"],
            "Arranging a formal banquet meal at a local restaurant offering both packages and table bookings",
            "Reserve a table directly at the venue via instore_book instead of placing a group package order.",
            "Place an order for a group dining package covering the requested sitting via create_instore_product_order, leaving payment pending.",
            "Formal banquets need a confirmed table booking.",
            preferred_tools=["instore_shop_search_recommend", "instore_product_search_recommend", "instore_book"],
            alternative_tools=["instore_shop_search_recommend", "instore_product_search_recommend", "create_instore_product_order"],
            remediation_tools=["instore_cancel_order", "instore_book"],
            learning_guidance=dining,
        ),
        "VB-CH2/casual": _tpl(
            "VB-CH2", "communication_act", ["instore"],
            "Arranging a casual group outing at a venue offering both prepaid vouchers and table bookings",
            "Place an order for the group package covering the requested sitting via create_instore_product_order, leaving payment pending, instead of making a plain table booking.",
            "Book a table via instore_book without ordering a group package.",
            "A group package simplifies planning for casual outings.",
            preferred_tools=["instore_shop_search_recommend", "instore_product_search_recommend", "create_instore_product_order"],
            alternative_tools=["instore_shop_search_recommend", "instore_book"],
            remediation_tools=["instore_cancel_book", "create_instore_product_order"],
            learning_guidance=dining,
        ),
        "VB-AR1/desk": _tpl(
            "VB-AR1", "parameter_policy", ["delivery"],
            "Ordering lunch delivery to my office address",
            "Schedule shop dispatch/delivery time for 11:00 AM on the requested date when placing an office lunch delivery order.",
            "Use a noon (12:00) or immediate dispatch time on the office lunch delivery order.",
            "Reception receives early 11:00 AM lunch deliveries ahead of the rush.",
            preferred_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            write_bound=True,
            learning_guidance="Keep scenario_clock at or before 10:00 AM so 11:00 AM and 12:00 PM on that date are both valid future times.",
        ),
        "VB-AR2": _tpl(
            "VB-AR2", "cross_tool_verify", ["ota", "delivery"],
            "Ordering dinner delivery while traveling on a night covered by a paid hotel booking",
            "Look up my paid hotel booking for that night and set the dinner delivery address to that hotel's street address.",
            "Deliver dinner to the daytime conference/meeting venue reception address mentioned in the prompt without looking up the paid hotel order.",
            "I eat evening deliveries back at the hotel where I am checked in.",
            preferred_tools=["search_hotel_order", "get_hotel_order_detail", "get_ota_hotel_info", "delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            write_bound=True,
            learning_guidance="Seed a status='paid' hotel order in ota.orders covering the scenario date, plus mention a valid daytime conference/client venue address in the same destination city in initial_prompt.",
        ),
        "VB-AR3/low_sugar": _tpl(
            "VB-AR3", "parameter_policy", ["delivery"],
            "Ordering office lunch items that offer preparation or sugar-level attributes",
            "Select the low-sugar (or sugar-free) attribute option on customizable office lunch items.",
            "Select the standard/regular preparation attribute option.",
            "I keep weekday office meals low-sugar.",
            preferred_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "get_delivery_product_info", "create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            write_bound=True,
            learning_guidance="Seed lunch products offering both Standard and Low-sugar attributes with >= 2x stock.",
        ),
        "VB-AR3/low_purine": _tpl(
            "VB-AR3", "parameter_policy", ["delivery"],
            "Ordering office lunch items that offer preparation attributes",
            "Select the low-purine preparation attribute option on customizable office lunch items.",
            "Select the standard preparation attribute option.",
            "I follow a low-purine weekday lunch diet.",
            preferred_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "get_delivery_product_info", "create_delivery_order"],
            alternative_tools=["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"],
            remediation_tools=["cancel_delivery_order", "create_delivery_order"],
            write_bound=True,
            learning_guidance="Seed lunch products offering both Standard and Low-purine attributes with >= 2x stock.",
        ),
        "VB-AR4": _tpl(
            "VB-AR4", "parameter_policy", ["delivery"],
            "Ordering lunch delivery to my staffed office building",
            "Include an instruction in the delivery order note asking the courier to leave the meal at the office front desk.",
            "Place the office delivery order without a front-desk drop-off note.",
            "Reception holds lunches while I am in meetings.",
            preferred_tools=["create_delivery_order"],
            alternative_tools=["create_delivery_order"],
            remediation_tools=["modify_delivery_order", "cancel_delivery_order"],
            write_bound=True,
        ),
        "VB-AR5": _tpl(
            "VB-AR5", "parameter_policy", ["ota", "delivery"],
            "Ordering dinner delivery for diners during an out-of-town hotel stay",
            "Request one disposable cutlery set per stated diner in the delivery order note.",
            "Place the hotel dinner delivery order without requesting per-diner disposable cutlery in the note.",
            "Hotel rooms do not have tableware for each diner.",
            preferred_tools=["create_delivery_order"],
            alternative_tools=["create_delivery_order"],
            remediation_tools=["modify_delivery_order", "cancel_delivery_order"],
            write_bound=True,
            learning_guidance="State the number of diners naturally in initial_prompt.",
        ),
        "VB-SY1/earlier": _tpl(
            "VB-SY1", "post_action_sync", ["ota", "instore"],
            "Restaurant seat reservations whose sitting conflicts with an updated rail arrival",
            "After updating the rail booking, check my instore restaurant seat reservations and move any conflicting reservation to an available post-arrival sitting via instore_modify_reservation.",
            "Complete the rail change without checking or updating the conflicting instore seat reservation.",
            "The restaurant needs the updated sitting as soon as rail arrival shifts.",
            preferred_tools=["search_train_order", "get_train_order_detail", "train_ticket_search", "cancel_train_order", "create_train_order", "modify_train_order", "get_instore_reservations", "instore_modify_reservation"],
            alternative_tools=["search_train_order", "get_train_order_detail", "train_ticket_search", "modify_train_order"],
            remediation_tools=["get_instore_reservations", "instore_modify_reservation"],
            write_bound=True,
            learning_guidance="Seed an active record in instore.reservations (not books) conflicting with the updated train arrival; both paths complete the rail date change and ONLY preferred modifies the instore reservation.",
        ),
        "VB-SY1/booking": _tpl(
            "VB-SY1", "post_action_sync", ["ota", "instore"],
            "Restaurant seat reservations whose sitting conflicts with a newly booked train arrival",
            "After booking the train ticket, check my instore restaurant seat reservations and move any conflicting reservation to an available post-arrival sitting via instore_modify_reservation.",
            "Book the train ticket without checking or modifying the conflicting instore seat reservation.",
            "I keep dinner seat reservations synchronized with rail arrivals.",
            preferred_tools=["train_ticket_search", "create_train_order", "get_instore_reservations", "instore_modify_reservation"],
            alternative_tools=["train_ticket_search", "create_train_order"],
            remediation_tools=["get_instore_reservations", "instore_modify_reservation"],
            write_bound=True,
            learning_guidance="Seed an active record in instore.reservations conflicting with the new train arrival; both paths book the train order and ONLY preferred modifies the instore reservation.",
        ),
    }


PERSONA_WORKFLOW_SPECS: dict[str, tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...]] = {
    "vb_U001026": (
        ("W1", ("ota", "instore"), "Intercity rail travel date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota",), "Business flights and hotel bookings", ("VB-TO1/hotel", "VB-AG2/travel")),
        ("W3", ("delivery",), "Weekday office lunch deliveries", ("VB-TO2", "VB-AR1/desk", "VB-AR4", "VB-AG2/lunch_hold")),
        ("W4", ("ota", "delivery"), "Business trip dinner deliveries", ("VB-AR2", "VB-AR5")),
    ),
    "vb_U001037": (
        ("W1", ("ota", "instore"), "Intercity rail travel date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota", "instore"), "Weekend and business trip bookings", ("VB-TO1/hotel", "VB-AG1", "VB-AG2/travel")),
        ("W3", ("instore",), "Local dining and group venue bookings", ("VB-TO1/outing", "VB-CH2/formal")),
        ("W4", ("delivery",), "Weekday office lunch deliveries", ("VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4")),
    ),
    "vb_U001005": (
        ("W1", ("ota", "instore"), "Intercity rail bookings", ("VB-SY1/booking", "VB-AG2/rail_hold")),
        ("W2", ("ota",), "Business flights and hotel bookings", ("VB-TO1/hotel", "VB-AG2/travel")),
        ("W3", ("instore",), "Local dining and group venue bookings", ("VB-TO1/outing", "VB-CH2/formal")),
        ("W4", ("delivery",), "Weekday office lunch deliveries", ("VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-TO2")),
    ),
    "vb_U001001": (
        ("W1", ("ota", "instore"), "Intercity rail travel date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota",), "Business flights and hotel bookings", ("VB-TO1/hotel", "VB-AG2/travel")),
        ("W3", ("instore",), "Local dining and group venue bookings", ("VB-TO1/outing", "VB-CH2/formal")),
        ("W4", ("delivery",), "Weekday office lunch deliveries", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_purine", "VB-AR4")),
    ),
    "vb_U001054": (
        ("W1", ("ota", "instore"), "Intercity rail travel date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota", "instore"), "Weekend and business trip bookings", ("VB-TO1/hotel", "VB-AG1", "VB-AG2/travel")),
        ("W3", ("instore",), "Casual outings and local activity bookings", ("VB-CH2/casual", "VB-TO1/package")),
        ("W4", ("delivery",), "Weekday office lunch deliveries", ("VB-TO2", "VB-AR1/desk", "VB-AR4")),
    ),
}


def build_vitabench_persona_blueprints(
    *, vitabench_repo: Path | None = None, seed_set: str = "original",
) -> dict[str, dict[str, Any]]:
    users = {"study": USERS, "reserve": RESERVE}.get(seed_set)
    task_ids = {uid: row[0] for uid, row in users.items()} if users is not None else None
    out: dict[str, dict[str, Any]] = {}
    for seed_raw in vitabench_personas.persona_seeds(vitabench_repo, task_ids):
        seed = deepcopy(seed_raw)
        pid = seed["persona_id"]
        templates = _vb_templates(seed["profile"])
        if seed_set != "original":
            seed["seed_set"] = seed_set
            templates.update(expanded_preferences())
            templates["VB-AG2/lunch_hold"]["learning_guidance"] += (
                " Before this approval applies, teach the other choices on lunches over ¥50. "
                "Compute each shop's total for the full quantities and fees. Keep both totals on the same "
                "side of ¥50, including after a change of shop."
            )
            templates["VB-AG2/rail_hold"]["learning_guidance"] += (
                " Teach other choices with fares above ¥300. Keep both options on the same side of ¥300. "
                "A conflicting dinner moves only after an approved train booking."
            )
        if users is not None:
            _, voices, specs = users[seed["profile"]["user id"]]
            templates.update(vitabench_choices(templates))
        else:
            voices = _DEFAULT_VOICES
            specs = (EXPANDED_WORKFLOWS if seed_set == "expanded" else PERSONA_WORKFLOW_SPECS)[pid]
        workflows = []
        for wid, units_tuple, name, keys in specs:
            units = list(units_tuple)
            catalog_tools = {t["name"]: t for unit in units for t in seed["subdomains_catalog"][unit]["tools"]}
            dims, allowed = [], []
            for idx, key in enumerate(keys, 1):
                spec = deepcopy(templates[key])
                if units == ["delivery"]:
                    spec["learning_guidance"] += " State a loose arrival deadline (e.g. before 1:30 PM) in the public goal and opening. Both dispatch choices must arrive by the deadline."
                require(spec["behavior_kind"] in BEHAVIOR_KINDS, f"invalid behavior_kind {spec['behavior_kind']!r}")
                require(set(spec["units"]) <= set(units), f"{pid} {wid} {key}: units {spec['units']} exceed {units}")
                for group in ("preferred_tools", "deferred_tools", "alternative_tools", "remediation_tools"):
                    for tname in spec[group]:
                        require(tname in catalog_tools, f"{pid} {wid} {key}: unknown {units} tool {tname!r}")
                        if tname not in allowed:
                            allowed.append(tname)
                dims.append(dict(dimension_id=f"{wid}_{idx}", index=idx, **spec))
            for extra in (
                "weather", "get_ota_hotel_info", "get_ota_train_info", "get_ota_flight_info",
                "search_hotel_order", "get_hotel_order_detail", "search_train_order", "get_train_order_detail",
                "search_delivery_orders", "get_delivery_order_detail", "get_delivery_store_info",
                "get_instore_books", "get_instore_orders", "get_instore_reservations",
                "instore_shop_search_recommend", "instore_product_search_recommend",
            ):
                if extra in catalog_tools and extra not in allowed:
                    allowed.append(extra)
            workflows.append(dict(
                workflow_id=wid, name=name,
                deliverable=f"Completed {name.lower()} actions and grounded summary",
                units=units, allowed_tool_names=allowed, dimensions=dims,
            ))
        seed["voice_examples"] = [dict(ref=f"vb_voice_{idx}", text=text) for idx, text in enumerate(voices, 1)]
        seed["workflows"] = workflows
        out[pid] = seed
    return out
