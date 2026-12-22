"""VitaBench study users, keyed by the sandbox account. The task ID selects its cross-domain state."""

RAIL = ("ota", "instore")
TRAVEL = ("ota",)
DINING = ("instore",)
LUNCH = ("delivery",)
AWAY = ("ota", "delivery")


def _user(task_id, voice, *workflows):
    return task_id, voice, tuple((f"W{i}", *row) for i, row in enumerate(workflows, 1))


USERS = {
    "U010047": _user(
        "10807011", ("Please arrange this for my upcoming visit.", "That covers it, thank you."),
        (RAIL, "Changes to intercity rail itineraries", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (TRAVEL, "Overnight business trips", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
        (DINING, "Dinners after client meetings", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table")),
        (AWAY, "Dinner deliveries during client visits", ("VB-AR2", "VB-WARM", "VB-AR5/none")),
    ),
    "U010005": _user(
        "A0804001", ("I have the details for the hiring trip.", "Yes, that's what we need."),
        (LUNCH, "Recruiting day lunches", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (TRAVEL, "Hiring trips by air", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AIR-HOLD")),
        (RAIL, "Date changes for recruiting trips", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (DINING, "Recruiting team dinners", ("VB-FLEX-SEATS", "VB-LATE-DINNER/early", "VB-WALK/seat/stroll")),
    ),
    "U010035": _user(
        "10807003", ("Could you help me with this while I'm with a customer?", "Much appreciated. That works for me."),
        (DINING, "Customer group meals", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package")),
        (RAIL, "Rescheduled sales visits", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (LUNCH, "Weekday sales office lunch", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4")),
        (TRAVEL, "Air travel for customer visits", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AIR-HOLD")),
    ),
    "U254331": _user(
        "A0811011", ("Can you help me work this into the trip?", "That should be fine for everyone."),
        (RAIL, "Site visits by train", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (TRAVEL, "Industry exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
        (TRAVEL, "Overnight project reviews", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
        (DINING, "Project team suppers", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat")),
    ),
    "U106297": _user(
        "A0808002", ("Can you take care of this one for me?", "All right, let's go with that."),
        (TRAVEL, "Regional finance meetings", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST")),
        (LUNCH, "Weekday lunches at work", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (DINING, "Team meals after reviews", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package/stroll")),
        (RAIL, "Train itinerary revisions", ("VB-CH1/earlier", "VB-SY1/earlier")),
    ),
    "U226214": _user(
        "A0811002", ("I finally have some dates. Would you sort this out?", "Sounds good. Thanks for your help."),
        (TRAVEL, "Museum visits with friends", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (DINING, "Group dinners after workshops", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table/stroll")),
        (LUNCH, "Office lunch on development days", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4")),
        (TRAVEL, "Flying to engineering meetings", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST/room")),
    ),
    "U909169": _user(
        "10811014", ("Here are the details for the next trade visit.", "Good. That fits our schedule."),
        (RAIL, "Train changes for trade visits", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (DINING, "Distributor dinners", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat/stroll")),
        (TRAVEL, "Trade meetings in other cities", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST")),
        (LUNCH, "Office lunch between calls", ("VB-TO2", "VB-AR1/desk", "VB-AR4", "VB-AG2/lunch_hold")),
    ),
    "U010040": _user(
        "10807009", ("We've got another event to plan for.", "Good, that's one less thing to do."),
        (AWAY, "Meals during away tournaments", ("VB-AR2", "VB-WARM/iced", "VB-AR5")),
        (RAIL, "Changes to tournament rail travel", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (DINING, "Team dinners after practice", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat")),
        (TRAVEL, "Team visits to exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
    ),
    "U010048": _user(
        "10806003", ("I'm between rehearsals. Could you help with this?", "Thanks, that's a relief."),
        (TRAVEL, "Exhibitions on days off", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (AWAY, "Dinner deliveries during tours", ("VB-AR2", "VB-WARM", "VB-AR5")),
        (DINING, "Cast meals after rehearsal", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table")),
        (LUNCH, "Studio workday lunches", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4", "VB-AG2/lunch_hold")),
    ),
    "U010028": _user(
        "10807005", ("Would you mind fitting this in for us?", "Great, I think everyone will be happy with that."),
        (TRAVEL, "Exhibit visits for campaign research", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
        (DINING, "Group meals after campaign reviews", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package/stroll")),
        (RAIL, "Date changes for account visits", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (TRAVEL, "Overnight campaign launches", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
    ),
    "U528681": _user(
        "10811005", ("One more thing before I switch to the next project.", "Ah yes, that's the one."),
        (TRAVEL, "Flights and lodging for product reviews", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST/room")),
        (RAIL, "Customer research visits", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (TRAVEL, "Product exhibition visits", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (DINING, "Customer research team dinners", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table/stroll")),
    ),
    "U921751": _user(
        "10812011", ("Here's the plan for the crew. Could you make the arrangements?", "That fits our call sheet."),
        (AWAY, "Dinner deliveries on location", ("VB-AR2", "VB-WARM/iced", "VB-AR5/none")),
        (TRAVEL, "Flights and stays for location scouting", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AIR-HOLD")),
        (RAIL, "Production travel by rail", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (DINING, "Crew meals after filming", ("VB-FLEX-SEATS", "VB-LATE-DINNER/early", "VB-WALK/seat")),
    ),
    "U010027": _user(
        "A0806004", ("These are the dates and places I have so far.", "Yes, the details look right."),
        (LUNCH, "Lunch at the network office", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4/handoff")),
        (DINING, "Group dinners after site visits", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package")),
        (RAIL, "Network site visits by train", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (TRAVEL, "Flying to network installations", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
    ),
    "U036783": _user(
        "A0808004", ("We've finally picked a date! Could you take it from here?", "Oh good, I'm glad that's done."),
        (TRAVEL, "Group exhibition visits", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
        (RAIL, "Regional recruiting trips by rail", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (TRAVEL, "Recruitment fairs in other cities", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AIR-HOLD")),
        (LUNCH, "Lunch at the HR office", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-AG2/lunch_hold")),
    ),
    "U010015": _user(
        "A0806003", ("It's a busy week for us. Could you help?", "Brilliant, that makes things easier."),
        (DINING, "Group dinners after reviews", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package/stroll")),
        (TRAVEL, "Overnight finance visits", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST/room")),
        (LUNCH, "Finance office lunches", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_purine", "VB-AR4/handoff")),
        (AWAY, "Dinner deliveries during overnight visits", ("VB-AR2", "VB-WARM", "VB-AR5/none")),
    ),
    "U001040": _user(
        "A0807005", ("Please set this up. The dates are final.", "Works for me."),
        (RAIL, "Engineering trips by rail", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (TRAVEL, "Overnight factory visits", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST")),
        (DINING, "Engineering team dinners", ("VB-FLEX-SEATS", "VB-LATE-DINNER/early", "VB-WALK/seat/stroll")),
        (LUNCH, "Office lunches during design work", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4")),
    ),
    "U010094": _user(
        "A0805002", ("I have a client visit coming up. Here's what needs arranging.", "That's everything I needed."),
        (TRAVEL, "Overnight client visits", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST/room")),
        (AWAY, "Meals during sales trips", ("VB-AR2", "VB-WARM/iced", "VB-AR5")),
        (LUNCH, "Sales office lunch orders", ("VB-TO2", "VB-AR1/desk", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (RAIL, "Intercity train bookings", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
    ),
    "U010032": _user(
        "A0807010", ("Another thing I meant to get to today.", "Oh, that looks great."),
        (DINING, "Design team dinners", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat")),
        (LUNCH, "Lunch at the design studio", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (TRAVEL, "Gallery visits with colleagues", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (RAIL, "Intercity design visits", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
    ),
    "U084589": _user(
        "A0811003", ("I'm just finishing my shift. Could you sort this out?", "Thanks so much, I appreciate it."),
        (LUNCH, "Weekday staff lunches", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_purine", "VB-AR4")),
        (RAIL, "Visiting friends by train", ("VB-RAIL-SLOT/later", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (DINING, "Meals with colleagues after training", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table")),
        (TRAVEL, "Museum visits on days off", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
    ),
    "U564137": _user(
        "A0811010", ("Would you help me arrange this around my client work?", "That sounds lovely, thank you."),
        (TRAVEL, "Flights and stays for freelance assignments", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST/room")),
        (DINING, "Dinners with collaborators", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat/stroll")),
        (AWAY, "Dinner deliveries on assignments", ("VB-AR2", "VB-WARM/iced", "VB-AR5/none")),
        (TRAVEL, "Exhibits for creative research", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
    ),
    "U337902": _user(
        "10811002", ("A few of us are going out together. Can you help?", "Nice, thanks!"),
        (TRAVEL, "Exhibits with classmates", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
        (RAIL, "Weekend rail excursions", ("VB-RAIL-SLOT/earlier", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AG1")),
        (AWAY, "Takeaway dinners during trips", ("VB-AR2", "VB-WARM", "VB-AR5")),
        (DINING, "Meals after campus events", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package")),
    ),
    "U788616": _user(
        "10811015", ("Can you take this one? I'm about to go live.", "Awesome, all done."),
        (RAIL, "Weekend trips to live events", ("VB-RAIL-SLOT/later", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AG1")),
        (TRAVEL, "Gaming and media exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (DINING, "Team meals after recording", ("VB-FLEX-SEATS", "VB-LATE-DINNER/early", "VB-WALK/seat")),
        (AWAY, "Dinner deliveries during events", ("VB-AR2", "VB-WARM/iced", "VB-AR5/none")),
    ),
    "U073411": _user(
        "A0808008", ("Can you get this sorted before my next class?", "Great, thanks!"),
        (LUNCH, "Lunch between studio classes", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-AG2/lunch_hold")),
        (DINING, "Group dinners after workshops", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table/stroll")),
        (RAIL, "Weekend workshop trips", ("VB-RAIL-SLOT/earlier", "VB-TO1/hotel", "VB-BREAKFAST", "VB-AG1")),
        (TRAVEL, "Fitness and sports exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
    ),
    "U587595": _user(
        "10808002", ("I've got the details of the next outing now.", "Yes, I'm happy with how that turned out."),
        (DINING, "Dinners after performances", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat/stroll")),
        (TRAVEL, "Visits to art exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (LUNCH, "Weekday lunches at the studio", ("VB-TO2", "VB-AR1/desk", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (RAIL, "Weekend theatre trips", ("VB-RAIL-SLOT/later", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AG1")),
    ),
    "U824134": _user(
        "10808003", ("I have another idea for the weekend. Could you arrange it?", "That's just right."),
        (RAIL, "Weekend design trips", ("VB-RAIL-SLOT/earlier", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AG1")),
        (TRAVEL, "Design and architecture exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (DINING, "Studio dinners after visits", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package/stroll")),
        (LUNCH, "Studio workday lunches", ("VB-TO2", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4/handoff")),
    ),
}


RESERVE = {
    "U386988": _user(
        "10808010", ("We've got another kitchen exchange coming up.", "That's sorted then, thanks."),
        (RAIL, "Rebooking trains for kitchen exchanges", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (DINING, "Team dinners after guest shifts", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table")),
        (TRAVEL, "Visits to culinary exhibitions", ("VB-RAIN-VISIT", "VB-AUDIO/standard", "VB-GROUP-HOLD")),
        (AWAY, "Hotel deliveries after late shifts", ("VB-AR2", "VB-WARM", "VB-AR5/none")),
    ),
    "U060554": _user(
        "10811009", ("Can you set this up? I'm about to go live.", "Excellent, see you after the stream."),
        (LUNCH, "Weekday lunches in the studio", ("VB-TO2", "VB-AR1/desk", "VB-AR3/regular", "VB-AR4/handoff", "VB-AG2/lunch_hold")),
        (DINING, "Creator meetups after streams", ("VB-FLEX-SEATS", "VB-LATE-DINNER", "VB-WALK/seat/stroll")),
        (TRAVEL, "Game art exhibitions with collaborators", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (TRAVEL, "Travel for guest appearances", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST/room")),
    ),
    "U479920": _user(
        "A0811005", ("Please arrange the following for my next visit.", "Confirmed, thank you for the update."),
        (TRAVEL, "Overnight client consultations", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST")),
        (AWAY, "Dinner deliveries while travelling", ("VB-AR2", "VB-WARM/iced", "VB-AR5")),
        (RAIL, "Changes to intercity appointments", ("VB-CH1/earlier", "VB-SY1/earlier")),
        (DINING, "Dinners following client meetings", ("VB-FLEX-SEATS", "VB-LATE-DINNER/early", "VB-WALK/seat")),
    ),
    "U010092": _user(
        "A0807007", ("Here's what I need for this round of testing.", "Thanks, that's one thing off the list."),
        (RAIL, "Rail trips for lab testing", ("VB-RAIL-SLOT/earlier", "VB-SY1/booking", "VB-AG2/rail_hold")),
        (DINING, "Team meals after model reviews", ("VB-TO1/package", "VB-CH2/casual", "VB-WALK/package/stroll")),
        (AWAY, "Dinners on evaluation trips", ("VB-AR2", "VB-WARM", "VB-AR5")),
        (TRAVEL, "Flights and stays for workshops", ("VB-FLIGHT-SLOT", "VB-TO1/hotel", "VB-BREAKFAST/room", "VB-AIR-HOLD")),
    ),
    "U189297": _user(
        "A0811009", ("The client just sent the dates. Can you organize this?", "That fits the campaign calendar."),
        (TRAVEL, "Exhibits for visual research", ("VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD")),
        (DINING, "Creative team dinners", ("VB-TO1/outing", "VB-CH2/formal", "VB-WALK/table/stroll")),
        (LUNCH, "Weekday lunches during campaign reviews", ("VB-TO2", "VB-AR1/desk", "VB-AR4", "VB-AG2/lunch_hold")),
        (TRAVEL, "Air travel for campaign pitches", ("VB-FLIGHT-SLOT/early", "VB-TO1/hotel", "VB-BREAKFAST")),
    ),
}
