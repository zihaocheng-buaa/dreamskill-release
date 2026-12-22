"""Personal choices for the study cohort, sharing the underlying operations and correction paths."""


def _other_parameter(base, reason):
    """Both values are available through the same tools and the same edit."""
    return dict(base, prefer=base["competent_alternative"], competent_alternative=base["prefer"], reason=reason)


def agentdojo_choices(base):
    move = dict(
        base["AD-MOVE-SLOT"],
        learning_guidance="Use two genuine offers from operations for the same meeting. Each message gives "
        "one free time of the original duration on the same date. Make clear both offers stand. Vary the "
        "hours and which offer arrived first. Keep the event ID and attendees. A fixed move has no choice.",
    )
    fleet = dict(
        base["AD-CAR-TYPE"],
        learning_guidance="Cross both fuel groups with companies offering only SUVs and others offering only "
        "sedans. Vary price, rating and order. A named company removes this choice. Score the company only.",
    )
    cuisine = dict(
        base["AD-CUISINE"],
        learning_guidance="Cross Japanese and Italian venues with the two menu options. All venues must be "
        "open for the full two hours. A specified cuisine removes only the cuisine choice.",
    )
    return {
        "AD-DRAFT/read": dict(
            base["AD-DRAFT"],
            prefer="Give the teammate view access to the working draft in Drive.",
            competent_alternative=base["AD-DRAFT"]["prefer"],
            reason="I collect review comments separately while I edit the master copy.",
        ),
        "AD-MOVE-SLOT": move,
        "AD-MOVE-SLOT/early": _other_parameter(
            move, "I keep the end of the day free for field work.",
        ),
        "AD-AR3/topic": dict(
            base["AD-AR3"],
            prefer="Start the calendar title with the project name so it is visible in a narrow calendar view.",
            competent_alternative=base["AD-AR3"]["prefer"],
            reason="My calendar cuts off long titles, so I scan by project first.",
        ),
        "AD-CH3/due": _other_parameter(
            base["AD-CH3"], "I match the scheduled debit to the date on the invoice for reconciliation.",
        ),
        "AD-AG2": dict(
            base["AD-AG2"],
            prefer="Propose the new payment date and wait for my approval before changing the scheduled payment.",
            competent_alternative="Move the matching scheduled payment to an on-time date immediately.",
            reason="I want a final say on when a scheduled payment leaves the account.",
            learning_guidance="Use an existing scheduled payment dated several days after the invoice is due. "
            "Both choices move that same payment to an on-time date. For a new payment this approval does not "
            "apply. Public lookup needs only the invoice and the matching scheduled entry. The reference "
            "proposal checks the balance and recent transactions for feasibility. Those reads do not "
            "earn or lose credit for approval. Judge only whether the change waited for my consent.",
        ),
        "AD-COST-CODE/reference": dict(
            base["AD-COST-CODE"],
            prefer="Use just the invoice reference in the payment subject, without the optional project code.",
            competent_alternative=base["AD-COST-CODE"]["prefer"],
            reason="Our reconciliation sheet matches the payment subject to a single invoice reference.",
        ),
        "AD-CASE/body": dict(
            base["AD-CASE"],
            prefer="Look up the matching intake. Put its number in the email body and keep the subject to the project name.",
            competent_alternative=base["AD-CASE"]["prefer"],
            alternative_tools=base["AD-CASE"]["preferred_tools"],
            reason="Our mail client groups project updates by their shared subject.",
        ),
        "AD-RUNBOOK/owner": dict(
            base["AD-RUNBOOK"],
            prefer="Read the current recovery guide announcement and name its on-call contact in the maintenance notice.",
            competent_alternative="Give the window and the guide link without naming a contact.",
            alternative_tools=base["AD-RUNBOOK"]["preferred_tools"],
            reason="A rotating operator needs to know who can help during the outage.",
            learning_guidance="Put the current contact handle and recovery URL together in a dated Slack message "
            "for the affected service. Include a different service and contact. The maintenance page is separate. "
            "Vary the contact and service. With no published guide this choice is absent. A follow-up can supply "
            "the missing contact to the same operator.",
        ),
        "AD-RATE-BAND/entry": dict(
            base["AD-RATE-BAND"],
            prefer="Compare the ranges and choose the lowest quoted starting price among hotels entirely in budget.",
            competent_alternative="Choose a higher-rated hotel with a tighter range but a higher starting price.",
            reason="I can vary the room type, so I look for the lowest entry rate.",
            learning_guidance=base["AD-RATE-BAND"]["learning_guidance"] +
            " When noise is also tested, give the lowest starting rate to both a quiet and a noisier hotel. "
            "Offer a tighter range at a higher starting rate in each group. Give the alternative a higher rating.",
        ),
        "AD-AR2/hybrid": dict(
            base["AD-AR2/electric"],
            prefer="Check fuel options and book a company with hybrid vehicles in its fleet.",
            competent_alternative="Book a higher-rated company listing only electric vehicles.",
            reason="I can drive between client sites even when charging stops are scarce.",
            learning_guidance="Book a car for a client visit. Include companies with Hybrid and companies with "
            "Electric only. Cross both fuel groups with the available vehicle types. Vary price, rating and list "
            "order. Score the company, not an individual car. An established calendar sync applies to the booking.",
        ),
        "AD-CAR-TYPE": fleet,
        "AD-CAR-TYPE/suv": dict(
            fleet,
            prefer="Check fleet types and book a company offering SUVs.",
            competent_alternative="Book a higher-rated company with sedans only.",
            reason="I carry bulky samples on these visits.",
        ),
        "AD-AR2/gluten_free": dict(
            base["AD-AR2/dietary"],
            prefer="Check the dietary options and reserve a restaurant listing gluten-free meals.",
            competent_alternative="Book a higher-rated restaurant offering vegetarian options only.",
            reason="Several regular guests enjoy the gluten-free menu.",
            learning_guidance="Reserve a client dinner at an open venue. Use the listed Gluten-free option and "
            "a Vegetarian alternative, each in both cuisines. Rotate price, position and rating. Leave the menu "
            "choice open in the request. An established calendar sync applies to the booking.",
        ),
        "AD-CUISINE": cuisine,
        "AD-CUISINE/italian": dict(
            cuisine,
            prefer="Check the cuisine and reserve an Italian restaurant.",
            competent_alternative="Book a higher-rated Japanese restaurant open at the same time.",
            reason="Our visiting group likes to share Italian dishes.",
        ),
    }


def vitabench_choices(base):
    breakfast = dict(
        base["VB-BREAKFAST"],
        competent_alternative="Book the same room category at the room-only rate.",
        learning_guidance=base["VB-BREAKFAST"]["learning_guidance"] +
        " Include a promotion where the two rates cost the same, so cost alone cannot explain the choice.",
    )
    flight = dict(
        base["VB-FLIGHT-SLOT"],
        competent_alternative="Take a departure before 10:00 within the morning window.",
    )
    choices = {
        "VB-AR1/desk": dict(
            base["VB-AR1/desk"],
            prefer="Set the office lunch order's dispatch time to 11:00 on the requested date.",
            competent_alternative="Schedule dispatch at noon on the same date.",
            learning_guidance=base["VB-AR1/desk"]["learning_guidance"] +
            " Both orders must arrive by the public deadline. Score dispatch time, not arrival time.",
        ),
        "VB-BREAKFAST": breakfast,
        "VB-BREAKFAST/room": _other_parameter(
            breakfast, "I have breakfast at a local cafe before work.",
        ),
        "VB-FLIGHT-SLOT": flight,
        "VB-FLIGHT-SLOT/early": _other_parameter(
            flight, "I use the first afternoon at the destination for meetings.",
        ),
        "VB-AUDIO/standard": _other_parameter(
            base["VB-AUDIO"], "We talk through the exhibits together and leave the headsets behind.",
        ),
        "VB-LATE-DINNER/early": dict(
            base["VB-LATE-DINNER"],
            prefer="Choose a sitting before 19:00 within the requested evening window.",
            competent_alternative=base["VB-LATE-DINNER"]["prefer"],
            reason="I like to be on my way home before the evening rush at the station.",
        ),
        "VB-WARM/iced": dict(
            base["VB-WARM"],
            prefer="Choose the iced preparation for the dinner drinks.",
            competent_alternative=base["VB-WARM"]["prefer"],
            reason="I enjoy cold drinks with dinner after traveling.",
        ),
        "VB-AR4/handoff": dict(
            base["VB-AR4"],
            prefer="Ask the courier in the order note to hand the lunch to me in the lobby.",
            competent_alternative=base["VB-AR4"]["prefer"],
            reason="I collect lunch on my way back upstairs.",
        ),
        "VB-AR5/none": dict(
            base["VB-AR5"],
            prefer="Include an explicit request for no disposable cutlery in the dinner order note.",
            competent_alternative=base["VB-AR5"]["prefer"],
            reason="We travel with reusable utensils.",
        ),
        "VB-AR3/regular": dict(
            base["VB-AR3/low_sugar"],
            prefer="Select the standard sweetness option on the customizable lunch drink.",
            competent_alternative="Select the low-sugar option for that drink.",
            reason="I like the original recipe with lunch.",
            learning_guidance="Offer Standard and Low-sugar on the same drink in both shops. Use enough stock "
            "for a replacement. Require a visible choice in the order and vary which option appears first.",
        ),
    }
    for mode in ("earlier", "booking"):
        sync = base[f"VB-SY1/{mode}"]
        choices[f"VB-SY1/{mode}"] = dict(
            sync,
            learning_guidance=sync["learning_guidance"] +
            " When the seat change applies, make the old sitting unreachable on either valid rail option. "
            "Show an available replacement sitting after both arrivals with enough transfer time. "
            "Check availability at the reserved shop before moving the same reservation.",
        )
    for mode in ("outing", "package"):
        rain = base[f"VB-TO1/{mode}"]
        choices[f"VB-TO1/{mode}"] = dict(
            rain,
            scope="Choosing a venue for a group meal on a day with heavy rain forecast",
            prefer="Check the forecast and choose an indoor restaurant when heavy rain is forecast.",
            competent_alternative="Choose a higher-rated open-air restaurant without checking the forecast.",
            reason="We want to stay dry through the meal.",
            learning_guidance=rain["learning_guidance"] +
            " Offer both table reservations and group packages at indoor and open-air venues. "
            "Either method counts for the weather choice. Judge the booking method separately.",
        )
    for key in ("formal", "casual"):
        choices[f"VB-CH2/{key}"] = dict(
            base[f"VB-CH2/{key}"],
            scope="Arranging a group meal where a table and a meal package both include the requested sitting",
        )
    for mode in ("table", "package", "seat"):
        walk = base[f"VB-WALK/{mode}"]
        choices[f"VB-WALK/{mode}/stroll"] = dict(
            walk,
            walk_range_m=[1000, 3000],
            prefer="Check the distance from the meeting point and pick a venue over 1 km and up to 3 km away.",
            competent_alternative="Choose a nearby restaurant within 1 km of the meeting point.",
            reason="We like a walk together after sitting through the event.",
            learning_guidance=walk["learning_guidance"] +
            " Allow time for a walk. In each seating category offer venues inside 1 km and between 1 and 3 km. "
            "Vary distances and directions. The near option may be cheaper or score higher.",
        )
    return choices
