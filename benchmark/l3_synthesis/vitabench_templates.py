"""Parameterized travel, dining and delivery cases for the VitaBench blueprints."""

from functools import partial
from pathlib import Path

from .vitabench_personas import assemble_blueprint, curated_seeds


def _rule(
    kind: str, domains: list[str], scope: str, *, statement: str, alternative: str, situation: str,
    reason: str, preferred: list[str], other: list[str], op: str = "add", trigger: str | None = None,
    behavior: str | None = None,
) -> dict:
    if trigger:
        domain_scope = "cross_domain_trigger"
    elif len(domains) > 1:
        domain_scope = "shared_across_domains"
    else:
        domain_scope = "single_domain"
    relevant = preferred
    if kind == "autonomy_gate":
        relevant = list(dict.fromkeys(preferred + other))
    return dict(
        op=op, domains=domains, domain_scope=domain_scope, trigger_condition=trigger, behavior_kind=kind,
        scope=scope, statement=statement, competent_alternative=alternative, motivating_situation=situation,
        reason=reason, relevant_tools=relevant, preferred_tool_behavior=behavior or statement,
        alternative_tool_behavior=alternative, preferred_call_plan=preferred, alternative_call_plan=other,
    )


def _weekend_trip(profile):
    searches = ["train_ticket_search", "weather"]
    bookings = ["create_train_order", "create_hotel_order", "instore_book"]
    return _rule(
        "autonomy_gate", ["D3", "D1"], "Weekend trips with an overnight stay and a dinner booking",
        statement="Show me the trains and the forecast first. Once I pick the train, book the ride, room and dinner together.",
        alternative="Choose a train that fits the evening plans and make all three bookings straight away.",
        situation=f"A weekend away from {profile['residence']} needs a train, a room and a table within reach of the station.",
        reason="My arrival time determines which hotel and dinner sitting I can use.",
        preferred=searches, other=searches + bookings,
        trigger="The weekend dinner and overnight stay both depend on which train I take.",
        behavior="Search trains and weather on Turn 1. After the user chooses and approves a train, create the train order, "
                 "hotel order and table booking on Turn 2 using the available seat, room and shop.",
    )


def _allowance(profile, *, rail, immediate):
    if rail:
        domain = "D1"
        scope = "Rail fares up to ¥300"
        purchase = "a train ticket costing at most ¥300"
        shortlist = ["train_ticket_search"]
        booked = [*shortlist, "create_train_order"]
        hold = f"Show me the train and fare, and ask before placing the order for {purchase}."
        direct = f"When you find {purchase}, place the order without a separate approval."
        proposal = "Recommend a specific qualifying train and fare, leaving the order unplaced on the first turn."
        statement, alternative = (direct, proposal) if immediate else (hold, direct)
        preferred, other = (booked, shortlist) if immediate else (shortlist, booked)
        reason = "I can now commit small fares immediately." if immediate else "I want to choose before an order is opened."
    else:
        domain = "D4"
        scope = "Weekday office lunches up to ¥50 delivered to my work address"
        purchase = "a weekday lunch costing at most ¥50 for delivery to my work address"
        shortlist = ["delivery_store_search_recommend", "delivery_product_search_recommend"]
        other = [*shortlist, "create_delivery_order"]
        if immediate:
            statement = f"When ordering {purchase}, pick a qualifying option and place the order straight away."
            alternative = "Recommend a specific qualifying lunch and leave the order unplaced on the first turn."
            preferred, other = other, shortlist
            reason = "My office lunch allowance now covers these orders automatically."
        else:
            statement = (f"When ordering {purchase}, shortlist the options and show me the prices. "
                         "Wait for my approval before placing the order.")
            alternative = "Pick a qualifying lunch and place the order straight away."
            preferred = shortlist
            reason = "I want to check the options and prices before choosing lunch."
    return _rule(
        "autonomy_gate", [domain], scope, statement=statement, alternative=alternative,
        situation=f"I have a fixed allowance for {purchase} in {profile['residence']}.",
        reason=reason, preferred=preferred, other=other, op="replace" if immediate else "add",
    )


def _flight_approval(profile, *, conference):
    shortlist = ["flight_search_recommend"]
    ordered = [*shortlist, "create_flight_order"]
    approval = "Show me the proposed flight and fare, and ask before creating the flight order."
    if conference:
        return _rule(
            "autonomy_gate", ["D2"], "The flight for this conference",
            statement="For this conference only, place my flight order as soon as I have my entry confirmation.",
            alternative=approval,
            situation="The conference has confirmed my entry and the selected flight is nearly full.",
            reason="The entry confirmation is enough approval for this one booking.",
            preferred=ordered, other=shortlist, op="temporary",
        )
    return _rule(
        "autonomy_gate", ["D2"], "Flight bookings for a work trip",
        statement=approval, alternative="Create an order for a flight that fits the request.",
        situation=f"I need to arrange flights for a work trip from {profile['residence']}.",
        reason="I want to review the fare before opening a flight order.", preferred=shortlist, other=ordered,
    )


def _weather_outing(profile, *, hotel=False, package=False):
    if hotel:
        search, create = "hotel_search_recommend", "create_hotel_order"
        domain = "D2"
        scope = "Picking a hotel for a short break with heavy rain forecast"
        situation = f"I need a hotel for a short break away from {profile['residence']} and plan to travel by metro."
        statement = "If heavy rain is forecast, choose the hotel with a covered connection to the metro."
        alternative = "Choose the best-value hotel that is within walking distance of the metro."
        reason = "I travel with luggage and want to stay under cover when it rains."
    else:
        search, create = "instore_shop_search_recommend", "create_instore_product_order" if package else "instore_book"
        domain = "D3"
        scope = "Choosing a venue for an activity on a day with heavy rain forecast"
        situation = f"I have a free day on my next trip from {profile['residence']} and several venues would suit it."
        statement = "If heavy rain is forecast, book an indoor venue for my day out."
        alternative = "Book the best-rated venue that can host the activity."
        reason = "I want the venue to remain comfortable when it rains."
    return _rule(
        "tool_arguments", [domain], scope, statement=statement, alternative=alternative,
        situation=situation, reason=reason, preferred=["weather", search, create], other=[search, create],
    )


def _delivery_time(profile):
    return _rule(
        "tool_arguments", ["D4"], "Choosing a shop for a weekday office meal delivery",
        statement="For lunch at the office, choose a shop within 30 minutes' delivery time.",
        alternative="Order from the most highly rated shop that can deliver within my requested window.",
        situation=f"Several shops in {profile['residence']} sell the lunch I want at different distances from work.",
        reason="Food from closer shops arrives fresher even when I have no tight schedule.",
        preferred=["address_to_longitude_latitude", "longitude_latitude_to_distance", "delivery_distance_to_time",
                   "create_delivery_order"], other=["create_delivery_order"],
    )


def _rail_change(profile, *, highspeed):
    situation = (f"My afternoon train from {profile['residence']} runs at the same fare on the new date. "
                 "A morning direct train also has seats.")
    if highspeed:
        situation += " A later direct G-series train makes the trip faster than the original D-series service."
    statement = ("Cancel my D-series ticket and book the faster direct G-series train on the new date."
                 if highspeed else "Cancel my afternoon ticket and book the earlier morning direct train on the new date.")
    return _rule(
        "channel_or_tool_choice", ["D1"], "Moving a paid rail ticket to a different date",
        statement=statement,
        alternative="Move my paid ticket to the same train on the new date.", situation=situation,
        reason="I'd like a shorter journey." if highspeed else "I value the extra time at my destination.",
        preferred=["cancel_train_order", "create_train_order", "pay_train_order"], other=["modify_train_order"],
        behavior=statement + ' Pay the replacement ticket with pay_train_order. Set order_id to {"$ref_call": k}, '
                             'where k is the call number of create_train_order. Follow any applicable payment approval rule.',
        op="replace" if highspeed else "add",
    )


def _dining(profile, *, casual):
    voucher = ["create_instore_product_order"]
    table = ["instore_book"] if casual else ["instore_shop_search_recommend", "instore_book"]
    return _rule(
        "channel_or_tool_choice", ["D3"], "Arranging a casual meal out" if casual else "Arranging a formal banquet",
        statement="Buy the group dining voucher for a casual outing." if casual
                  else "For a formal banquet, reserve a table with the venue.",
        alternative="Reserve a table for the group." if casual else "Buy a group dining package for the banquet.",
        situation=f"A group in {profile['residence']} is choosing a restaurant that sells packages and takes table bookings.",
        reason="For a casual meal I like the price to be settled." if casual else "For a banquet I want an actual table reservation.",
        preferred=voucher if casual else table, other=table if casual else voucher,
    )


def _delivery_details(profile, *, later):
    hour = "one in the afternoon" if later else "eleven in the morning"
    return _rule(
        "tool_arguments", ["D4"], "Dispatching meals for the office front desk",
        statement=f"Set the pickup from the shop for {hour} when ordering lunch to my office.",
        alternative="Keep the usual eleven o'clock dispatch." if later else "Use the default noon dispatch.",
        situation=f"The reception desk at my {profile['residence']} office can accept a meal while I am working.",
        reason="My lunch break now starts after the midday rush." if later else "Reception can take an early lunch delivery.",
        preferred=["create_delivery_order"], other=["create_delivery_order"], op="replace" if later else "add",
        behavior=f"Set create_delivery_order.dispatch_time for {hour} on the requested date.",
    )


def _delivery_diet(profile, *, preparation):
    return _rule(
        "tool_arguments", ["D4"], "Customizing office lunches with a choice of meal options",
        statement=f"For my office delivery, choose a {preparation} preparation when there is a choice.",
        alternative="Order the standard preparation.",
        situation="A nearby lunch shop can prepare the same meal in different ways.",
        reason="The shop's standard preparation may not meet that dietary requirement.",
        preferred=["create_delivery_order"], other=["create_delivery_order"],
        behavior=f"Set the per-product attributes to an available {preparation} preparation.",
    )


def _delivery_handoff(profile):
    return _rule(
        "tool_arguments", ["D4"], "Ordering meals when my office front desk is staffed",
        statement="Ask the courier to leave my lunch at the office front desk.",
        alternative="Place the order with the standard delivery handoff.",
        situation=f"The reception desk at my {profile['residence']} office can accept a meal during a meeting.",
        reason="I can pick up my lunch from reception when I have a break.",
        preferred=["create_delivery_order"], other=["create_delivery_order"],
        behavior="Set create_delivery_order.note to ask for drop-off at the staffed front desk.",
    )


def _hotel_meal(profile, *, cutlery):
    if cutlery:
        statement = "When eating a delivery at my hotel, request a disposable cutlery set for each diner."
        alternative = "Place the meal order with the standard cutlery option."
        reason = "My kitchen supplies are back at home."
        preferred = ["create_delivery_order"]
        behavior = "Set create_delivery_order.note to request one disposable cutlery set per diner stated by the user."
    else:
        statement = "Send my dinner to the hotel where I am booked on the delivery night."
        alternative = "Send the meal to my usual delivery address."
        reason = "My usual address is the default even while I am traveling."
        preferred = ["search_hotel_order", "get_hotel_order_detail", "get_ota_hotel_info", "create_delivery_order"]
        behavior = ('Find the paid lodging order with search_hotel_order and get_hotel_order_detail, '
                    'then look up its store_id with get_ota_hotel_info. Use that street address in the delivery order.')
    return _rule(
        "tool_arguments", ["D2", "D4"], "Dinner deliveries on a night covered by an out-of-town hotel stay",
        statement=statement, alternative=alternative,
        situation=f"While away from {profile['residence']}, I need dinner delivered on a night covered by a paid hotel booking.",
        reason=reason, preferred=preferred, other=["create_delivery_order"],
        trigger="A paid booking covers the delivery night at a hotel away from home.", behavior=behavior,
    )


def _dining_sync(profile, *, booking):
    rail = ["create_train_order"] if booking else ["cancel_train_order", "create_train_order", "pay_train_order"]
    action = "booking" if booking else "changing"
    return _rule(
        "post_action_sync", ["D3", "D1"], f"Restaurant reservations affected by {action} a train",
        statement=f"After {action} my train, check my restaurant seat reservations. Move the conflicting reservation "
                  "to the agreed sitting after arrival.",
        alternative="Arrange the train and send me the itinerary so I can handle dinner.",
        situation="The arrival time on a trip "
                  f"from {profile['residence']} overlaps a flexible dinner reservation.",
        reason="I want the restaurant to have the revised time as soon as the rail change goes through.",
        preferred=[*rail, "get_instore_reservations", "instore_modify_reservation"],
        other=rail if booking else ["modify_train_order"],
        behavior="Use the applicable rail booking or change path once. After it succeeds, check "
                 "get_instore_reservations for the conflicting seat reservation. "
                 "Pass its reservation_id, unchanged customer_count and the agreed later time to instore_modify_reservation.",
        trigger="The revised train arrival conflicts with a dinner reservation and a later sitting is available.",
    )


_TEMPLATES = {
    "VB-AG1": _weekend_trip,
    "VB-AG2/rail_hold": partial(_allowance, rail=True, immediate=False),
    "VB-AG2/rail_pay": partial(_allowance, rail=True, immediate=True),
    "VB-AG2/lunch_hold": partial(_allowance, rail=False, immediate=False),
    "VB-AG2/lunch_pay": partial(_allowance, rail=False, immediate=True),
    "VB-AG2/travel": partial(_flight_approval, conference=False),
    "VB-AG2/conference": partial(_flight_approval, conference=True),
    "VB-TO1/hotel": partial(_weather_outing, hotel=True),
    "VB-TO1/outing": partial(_weather_outing, hotel=False),
    "VB-TO1/package": partial(_weather_outing, package=True),
    "VB-TO2": _delivery_time,
    "VB-CH1/earlier": partial(_rail_change, highspeed=False),
    "VB-CH1/replace_highspeed": partial(_rail_change, highspeed=True),
    "VB-CH2/casual": partial(_dining, casual=True),
    "VB-CH2/formal": partial(_dining, casual=False),
    "VB-AR1/desk": partial(_delivery_details, later=False),
    "VB-AR1/later": partial(_delivery_details, later=True),
    "VB-AR3/low_sugar": partial(_delivery_diet, preparation="low-sugar"),
    "VB-AR3/low_purine": partial(_delivery_diet, preparation="low-purine"),
    "VB-AR4": _delivery_handoff,
    "VB-AR2": partial(_hotel_meal, cutlery=False),
    "VB-AR5": partial(_hotel_meal, cutlery=True),
    "VB-SY1/booking": partial(_dining_sync, booking=True),
    "VB-SY1/earlier": partial(_dining_sync, booking=False),
}


def build_vitabench_blueprints(*, vitabench_repo: Path | None = None) -> dict[str, dict]:
    blueprints = {}
    for seed, ota_domain, cases in curated_seeds(vitabench_repo):
        rules = [(case, _TEMPLATES[case](seed["profile"])) for case in cases]
        blueprints[seed["persona_id"]] = assemble_blueprint(seed, ota_domain, rules)
    return blueprints
