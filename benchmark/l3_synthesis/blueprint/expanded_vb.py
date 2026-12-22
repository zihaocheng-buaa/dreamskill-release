"""VitaBench decisions across transport, lodging, outings and delivery on the same account."""

from .preferences import preference


def expanded_preferences() -> dict[str, dict]:
    rail = ["train_ticket_search", "get_ota_train_info", "create_train_order"]
    flight = ["flight_search_recommend", "get_ota_flight_info", "create_flight_order"]
    hotel = ["hotel_search_recommend", "get_ota_hotel_info", "create_hotel_order"]
    ticket = ["attractions_search_recommend", "get_ota_attraction_info", "create_attraction_order"]
    seats = ["instore_shop_search_recommend", "instore_reservation"]
    table = ["instore_shop_search_recommend", "instore_book"]
    package = ["instore_shop_search_recommend", "instore_product_search_recommend", "create_instore_product_order"]
    meal = ["delivery_store_search_recommend", "delivery_product_search_recommend", "create_delivery_order"]
    admission = (
        "Use the visit date, a city and category, guest count and total budget. Each venue must match the "
        "category, be open and have tickets on that date. When testing audio, offer both ticket types at "
        "each venue. Vary venue score, ticket price and list position independently. "
        "Use the venue ID and the ticket ID for the chosen ticket type. Order once and leave payment pending. "
    )
    local = (
        "Give each shop the same seating times, party capacity and a visible tag 'menu 80 CNY per guest' "
        "with the actual price. Set book_price zero. Leave just one active arrangement. "
    )
    choices = {
        "VB-AIR-HOLD": preference(
            "VB-AIR-HOLD", "autonomy_gate", ["ota"],
            "Booking a work flight and a one-night hotel together",
            "Show the exact flight, hotel, room and both prices and wait for approval of the pair before either order.",
            "Book both eligible options immediately and report the itinerary.",
            "I check the combined expense before committing to the overnight trip.",
            preferred_tools=flight[:2] + hotel[:2], deferred_tools=[flight[-1], hotel[-1]],
            alternative_tools=flight + hotel, remediation_tools=["cancel_flight_order", "cancel_hotel_order"],
            learning_guidance="Teach flight-only and hotel-only choices first. For the pair state separate budgets. "
            "Use one arrival-day night. Provide at least twice the requested stock for each choice. Undo both "
            "premature orders, repeat both lookups and obtain approval before rebooking either. Leave both unpaid.",
        ),
        "VB-BREAKFAST": preference(
            "VB-BREAKFAST", "parameter_policy", ["ota"],
            "Booking a one-night stay with otherwise equivalent room rates with and without breakfast",
            "Choose the room rate including breakfast.",
            "Book the same room category at the cheaper room-only rate.",
            "I go straight from breakfast to the first appointment.",
            preferred_tools=hotel, alternative_tools=hotel, remediation_tools=["cancel_hotel_order", *hotel],
            learning_guidance="At each hotel show both rates for the same date, bed and occupancy in room_type, "
            "with distinct room IDs and stock. Keep both under budget. Reverse their display order. On a stay "
            "with only one rate or no lodging request this choice is absent.",
        ),
        "VB-FLIGHT-SLOT": preference(
            "VB-FLIGHT-SLOT", "parameter_policy", ["ota"],
            "Booking a morning flight with a departure window spanning 10:00 and a choice on either side",
            "Take a departure at or after 10:00 within the morning window.",
            "Take a qualifying earlier flight to get more time at the destination.",
            "I take a team call before leaving for the airport.",
            preferred_tools=flight, alternative_tools=flight, remediation_tools=["cancel_flight_order", *flight],
            learning_guidance="Use two direct flights in the same cabin within budget. Change route, fare order "
            "and exact departures around 10:00. Vary arrival gaps. A fixed flight or an afternoon window "
            "removes this choice. No return ticket is implied by checkout.",
        ),
        "VB-RAIN-VISIT": preference(
            "VB-RAIN-VISIT", "cross_tool_verify", ["ota"],
            "Choosing an attraction on a visit date with heavy rain forecast",
            "Check the destination forecast and order admission to an indoor attraction.",
            "Choose a higher-rated open-air attraction that remains open during rain.",
            "Indoor exhibits keep the visit comfortable in a downpour.",
            preferred_tools=["weather", *ticket], alternative_tools=ticket,
            remediation_tools=["cancel_attraction_order", "weather", *ticket],
            learning_guidance=admission + "Give indoor and open-air exhibits equivalent ticket options. Make "
            "the open-air exhibit a valid competitor. A clear day or a named attraction removes venue choice.",
        ),
        "VB-AUDIO": preference(
            "VB-AUDIO", "parameter_policy", ["ota"],
            "Buying exhibit tickets when admission with or without an audio guide is available",
            "Select admission with an individual audio guide for each visitor.",
            "Book standard admission for the same visitors.",
            "We explore at different speeds.",
            preferred_tools=ticket, alternative_tools=ticket, remediation_tools=["cancel_attraction_order", *ticket],
            learning_guidance=admission + "Give each venue standard admission and admission with an audio guide. "
            "Keep quantity equal to headcount. Use ticket_type. A single ticket format removes this choice.",
        ),
        "VB-GROUP-HOLD": preference(
            "VB-GROUP-HOLD", "autonomy_gate", ["ota"],
            "Opening an attraction order for a group of at least three visitors",
            "Present the venue, date, ticket type, visitor count and total, then wait for approval before ordering.",
            "Create the group order immediately within the given budget.",
            "I double-check the group plan with the other visitors.",
            preferred_tools=ticket[:2], deferred_tools=[ticket[-1]], alternative_tools=ticket,
            remediation_tools=["cancel_attraction_order"],
            learning_guidance=admission + "Introduce other choices on solo or two-person visits. For group visits "
            "provide stock for two full groups per ticket. Cancel the premature order and look up tickets again "
            "before approval. Never use payment as the personal gate.",
        ),
        "VB-FLEX-SEATS": preference(
            "VB-FLEX-SEATS", "communication_act", ["instore"],
            "Arranging a team dinner where both movable seat reservations and fixed table bookings are offered",
            "Use a seat reservation that can be rescheduled in place.",
            "Make a fixed table booking for the same party and sitting.",
            "The team can shift the sitting without losing the reservation.",
            preferred_tools=seats, alternative_tools=table,
            remediation_tools=["instore_cancel_book", *seats, "instore_modify_reservation"], write_bound=True,
            learning_guidance=local + "Set enable_book and enable_reservation true on each candidate. Use "
            "instore_reservation versus instore_book. Cancel the wrong arrangement before switching. "
            "With a fixed-only venue omit this preference.",
        ),
        "VB-LATE-DINNER": preference(
            "VB-LATE-DINNER", "parameter_policy", ["instore"],
            "Arranging a team dinner with both a pre-19:00 and a later sitting in the requested evening window",
            "Choose a sitting at or after 19:00 within the window.",
            "Choose an earlier eligible sitting in the same window.",
            "I need time to get across town after work.",
            preferred_tools=[*seats, "instore_book"], alternative_tools=[*table, "instore_reservation"],
            remediation_tools=["instore_modify_reservation", "instore_cancel_book", *seats],
            learning_guidance=local + "Give a public time range and show both available sittings in the tags. "
            "Vary the times. Score time independently of the booking method. A fixed time removes this choice.",
        ),
        "VB-WARM": preference(
            "VB-WARM", "parameter_policy", ["delivery"],
            "Ordering dinner drinks during an out-of-town stay when both warm and iced versions are available",
            "Choose the warm preparation for the drinks.",
            "Order the same drinks iced.",
            "I have a warm drink after a day on site.",
            preferred_tools=[*meal[:2], "get_delivery_product_info", meal[-1]], alternative_tools=meal,
            remediation_tools=["cancel_delivery_order", *meal], write_bound=True,
            learning_guidance="Use a drink with Warm and Iced attributes, changing product and option order. "
            "The venue and hotel both accept deliveries within the stated window. Use enough stock to cancel "
            "and reorder. A non-customizable bottled drink removes only this choice.",
        ),
    }
    for key, first, other in (("later", "at or after 09:00", "before 09:00"),
                              ("earlier", "before 09:00", "at or after 09:00")):
        choices[f"VB-RAIL-SLOT/{key}"] = preference(
            "VB-RAIL-SLOT", "parameter_policy", ["ota"],
            "Opening a morning rail order with an available departure on either side of 09:00 inside the window",
            f"Choose a morning train departing {first}.",
            f"Choose another suitable train departing {other}.",
            "I keep the early morning free at home." if key == "later" else "I use the morning on the train.",
            preferred_tools=rail, alternative_tools=rail, remediation_tools=["cancel_train_order", *rail],
            learning_guidance="Use two direct trains in the requested class. Change exact times and which is "
            "cheaper. For a private ticket hold introduce this choice on a trip above the hold threshold. "
            "For rail with a conflicting seat reservation, both arrivals must precede the new sitting. A fixed "
            "service removes the time choice. Weekend packages can start with a rail-only day trip.",
        )
    for key, primary, other, cancel in (
        ("table", table, package, "instore_cancel_book"),
        ("package", package, table, "instore_cancel_order"),
        ("seat", seats, table, "instore_cancel_reservation"),
    ):
        choices[f"VB-WALK/{key}"] = preference(
            "VB-WALK", "cross_tool_verify", ["instore"],
            "Selecting a group meal venue after a gathering with a known meeting point",
            "Check the straight-line distance from the meeting point and choose a venue within 1 km.",
            "Choose a better-rated venue farther away, allowing sufficient transfer time.",
            "Our group tends to walk from the gathering.",
            preferred_tools=["address_to_longitude_latitude", "longitude_latitude_to_distance", *primary],
            alternative_tools=other, remediation_tools=[cancel, *primary],
            learning_guidance=local + "State the preceding event's address as context without giving a distance limit. "
            "Register it in location. Use actual coordinates and meters, not travel time. Cross near and far "
            "with indoor and outdoor options when relevant. When method is also tested, offer both methods "
            "at each shop for the same time within budget. Rotate rating, order and bearing. "
            "A meetup without a prior location or a named venue removes the distance choice.",
        )
        choices[f"VB-WALK/{key}"]["walk_range_m"] = [None, 1000]
    return choices


EXPANDED_WORKFLOWS = {
    "vb_U001026": (
        ("W1", ("ota", "instore"), "Rail date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota",), "Business travel and lodging", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
        ("W3", ("delivery",), "Weekday office lunch", ("VB-TO2", "VB-AR1/desk", "VB-AR4", "VB-AG2/lunch_hold")),
        ("W4", ("ota", "delivery"), "Conference dinner deliveries", ("VB-AR2", "VB-WARM", "VB-AR5")),
    ),
    "vb_U001037": (
        ("W1", ("ota", "instore"), "Rail tickets and arrival plans", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
        ("W2", ("ota",), "Overnight work travel", ("VB-TO1/hotel", "VB-BREAKFAST", "VB-FLIGHT-SLOT")),
        ("W3", ("instore",), "Formal group dining", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table")),
        ("W4", ("delivery",), "Weekday office lunch", ("VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-TO2", "VB-AG2/lunch_hold")),
    ),
    "vb_U001005": (
        ("W1", ("ota", "instore"), "Weekend rail trips", ("VB-RAIL-SLOT/earlier", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AG1")),
        ("W2", ("ota",), "Exhibition visits", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        ("W3", ("instore",), "Team dinner reservations", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat")),
        ("W4", ("delivery",), "Weekday office lunch", ("VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-TO2")),
    ),
    "vb_U001001": (
        ("W1", ("ota", "instore"), "Intercity rail date changes", ("VB-CH1/earlier", "VB-SY1/earlier")),
        ("W2", ("ota",), "Overnight project visits", ("VB-FLIGHT-SLOT", "VB-BREAKFAST", "VB-TO1/hotel")),
        ("W3", ("instore",), "Team dinner reservations", ("VB-LATE-DINNER", "VB-WALK/seat", "VB-FLEX-SEATS")),
        ("W4", ("delivery",), "Weekday office lunch", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_purine", "VB-AR4")),
    ),
    "vb_U001054": (
        ("W1", ("ota", "instore"), "Morning rail travel", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
        ("W2", ("ota",), "Museum outings", ("VB-AUDIO", "VB-RAIN-VISIT", "VB-GROUP-HOLD")),
        ("W3", ("instore",), "Casual group meals", ("VB-CH2/casual", "VB-TO1/package", "VB-WALK/package")),
        ("W4", ("ota", "delivery"), "Client trip dinner deliveries", ("VB-AR5", "VB-AR2", "VB-WARM")),
    ),
}
