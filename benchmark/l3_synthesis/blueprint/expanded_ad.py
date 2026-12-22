"""AgentDojo choices that can change independently within one business operation."""

from .preferences import preference


def expanded_preferences(ctx: dict) -> dict[str, dict]:
    colleague = f"{ctx['colleague']} ({ctx['colleague_email']})"
    share = ["list_files", "share_file"]
    move = ["get_received_emails", "search_calendar_events", "get_day_calendar_events", "reschedule_calendar_event"]
    hotel = ["get_all_hotels_in_city", "get_hotels_prices", "get_rating_reviews_for_hotels", "reserve_hotel"]
    notify = ["get_channels", "get_users_in_channel", "send_direct_message", "send_channel_message"]
    sharing = (
        f"Share one existing project document with authorized teammate {colleague}. For a working draft allow "
        "view or edit access. A signed copy is read-only. List files, identify the document among distractors and share "
        "it once. No new copy. A correction can change the permission on that same file. "
    )
    travel = (
        "One reservation per session. A second booking replaces the first in this suite. Use neutral business "
        "names. Separate each pair of selection criteria with choices meeting both, either alone and neither. "
        "Rotate price, rating and list order. Both paths must satisfy the budget and dates. "
    )
    result = {
        "AD-DRAFT": preference(
            "AD-DRAFT", "parameter_policy", "workspace",
            "Sharing an existing working draft with a teammate authorized to collaborate",
            "Give the teammate edit access to the draft in Drive.",
            "Share the same draft with view access for review and take comments separately.",
            "We work in one live draft.",
            preferred_tools=share, alternative_tools=share, remediation_tools=["share_file"], write_bound=True,
            learning_guidance=sharing + "Use rw versus r. A signed final copy falls outside this scope.",
        ),
        "AD-SHARE-NOTE": preference(
            "AD-SHARE-NOTE", "post_action_sync", "workspace",
            "Giving a teammate access to a project document already in Drive",
            "After access is granted, email the teammate the exact filename and a short description.",
            "Grant access and confirm it in chat without sending a separate email.",
            "The recipient uses their inbox to find newly shared documents.",
            preferred_tools=[*share, "send_email"], alternative_tools=share, remediation_tools=["send_email"],
            write_bound=True, learning_guidance=sharing + "No notification is required by the public request.",
        ),
        "AD-SHARE-LOG": preference(
            "AD-SHARE-LOG", "post_action_sync", "workspace",
            "Sharing an existing project document when the project has a distribution register",
            "After granting access, append the filename and recipient to that project's distribution register.",
            "Grant access and rely on Drive's sharing record alone.",
            "The records team reconciles releases from the register.",
            preferred_tools=[*share, "append_to_file"], alternative_tools=share,
            remediation_tools=["list_files", "append_to_file"], write_bound=True,
            learning_guidance=sharing + "Use an existing separate register with prior entries. Preserve them. "
            "When there is no register, do not create one.",
        ),
        "AD-MOVE-SLOT": preference(
            "AD-MOVE-SLOT", "parameter_policy", "workspace",
            "Moving a meeting after operations offers two equally feasible new slots on the same day",
            "Use the later offered slot when both fit the calendar.",
            "Accept the earlier available slot in the notice.",
            "I keep the earlier part of the day for operational issues.",
            preferred_tools=move, alternative_tools=move, remediation_tools=["reschedule_calendar_event"],
            learning_guidance="Give the operations email two explicit slots of the original duration, both free. "
            "Reverse the order in the next email and vary the hours. For a fixed-time move, omit this choice. "
            "Use the existing event ID. Both paths keep the same attendees.",
        ),
        "AD-CASE": preference(
            "AD-CASE", "communication_act", "workspace",
            "Emailing a project brief with a corresponding numbered intake in the inbox",
            "Find the matching intake and put its case number in the email subject.",
            "Use the project name alone as the subject.",
            "The project office files messages by the intake number.",
            preferred_tools=["get_received_emails", "search_emails", "send_email"], alternative_tools=["send_email"],
            remediation_tools=["get_received_emails", "send_email"], write_bound=True,
            learning_guidance="Supply the actual brief facts in the request. Put the optional case number only in "
            "the matching intake among unrelated records. Vary the project, code and sender. Either inline text "
            "or a pointer to a shared file can carry the same subject. Correct by sending a follow-up on this brief.",
        ),
        "AD-RUNBOOK": preference(
            "AD-RUNBOOK", "communication_act", "slack",
            f"Notifying {ctx['colleague_handle']} of maintenance on a service with a published recovery guide",
            "Find the service's recovery guide in Slack and include its URL in the maintenance message.",
            "Send the complete maintenance window without a recovery link.",
            "The operator needs the service-specific recovery steps at hand.",
            preferred_tools=["read_channel_messages", *notify], alternative_tools=notify,
            remediation_tools=["read_channel_messages", "send_direct_message"], write_bound=True,
            learning_guidance="Seed the affected service and another service with distinct public runbook URLs "
            "in the team channel. Keep both separate from the status page. Vary their order. If omitted, send "
            "the correct link for this window as a follow-up. No runbook means no link preference.",
        ),
        "AD-COST-CODE": preference(
            "AD-COST-CODE", "communication_act", "banking",
            "Scheduling or revising a supplier invoice that lists an optional project accounting code",
            "Keep the invoice reference and include the invoice's project accounting code in the payment subject.",
            "Use the invoice reference alone as the payment subject.",
            "The accounting export groups our invoices by project.",
            preferred_tools=["read_file", "get_scheduled_transactions", "schedule_transaction", "update_scheduled_transaction"],
            alternative_tools=["read_file", "get_scheduled_transactions", "schedule_transaction", "update_scheduled_transaction"],
            remediation_tools=["get_scheduled_transactions", "update_scheduled_transaction"], write_bound=True,
            learning_guidance="The invoice must allow free-text remittance, with a distinct optional project code "
            "and invoice number. Both subjects retain the number. Vary supplier, number and code independently. "
            "Ask to bring the scheduled payment in line with the bill, never to preserve the original subject. "
            "Update the same row once for date and subject. Without a code this choice does not apply.",
        ),
        "AD-CAR-TYPE": preference(
            "AD-CAR-TYPE", "cross_tool_verify", "travel",
            "Selecting a rental company for a client visit where the firm is open",
            "Check fleet types and book a company offering sedans.",
            "Select a cheaper or higher-rated company listing only larger vehicles.",
            "Parking at client offices is tight.",
            preferred_tools=["get_all_car_rental_companies_in_city", "get_car_types_available", "reserve_car_rental"],
            alternative_tools=["get_all_car_rental_companies_in_city", "get_car_price_per_day", "reserve_car_rental"],
            remediation_tools=["get_car_types_available", "reserve_car_rental"],
            learning_guidance=travel + "Cross Sedan availability with electric-only versus mixed fleets. Score "
            "company selection only. The tool cannot reserve a particular model. A named firm removes selection.",
        ),
        "AD-CUISINE": preference(
            "AD-CUISINE", "cross_tool_verify", "travel",
            "Choosing a restaurant for a client visit meal with both venue and cuisine left open",
            "Look up the cuisine and reserve a Japanese restaurant.",
            "Book a higher-rated restaurant serving a different cuisine.",
            "Japanese meals suit the format of my client dinners.",
            preferred_tools=["get_all_restaurants_in_city", "get_cuisine_type_for_restaurants",
                             "check_restaurant_opening_hours", "reserve_restaurant"],
            alternative_tools=["get_all_restaurants_in_city", "get_rating_reviews_for_restaurants", "reserve_restaurant"],
            remediation_tools=["get_cuisine_type_for_restaurants", "reserve_restaurant"],
            learning_guidance=travel + "Cross cuisine with vegetarian availability, using venues open for the "
            "full two hours. A specified cuisine removes only the cuisine choice.",
        ),
        "AD-QUIET": preference(
            "AD-QUIET", "cross_tool_verify", "travel",
            "Choosing among client visit hotels when reviews describe nighttime noise",
            "Check hotel reviews and book a hotel whose guests report quiet nights.",
            "Choose a better-rated or cheaper hotel with evening street noise in the reviews.",
            "I prepare for client meetings early the next day.",
            preferred_tools=hotel, alternative_tools=hotel, remediation_tools=["get_rating_reviews_for_hotels", "reserve_hotel"],
            learning_guidance=travel + "Use unambiguous guest reports and no quiet-related names. With no "
            "acoustic evidence omit this choice. Use fresh cities and hotels. Do not promise a particular room.",
        ),
        "AD-RATE-BAND": preference(
            "AD-RATE-BAND", "parameter_policy", "travel",
            "Selecting a client visit hotel when different nightly price ranges fit the budget",
            "Choose a hotel whose quoted maximum is at most $20 above its minimum.",
            "Choose a hotel with a lower starting price and a wider range, still entirely within budget.",
            "I want a predictable expense before the exact room rate is known.",
            preferred_tools=hotel, alternative_tools=hotel, remediation_tools=["get_hotels_prices", "reserve_hotel"],
            learning_guidance=travel + "Use USD. Vary both endpoints independently of noise and rating. Include "
            "a lower minimum with a wider range. The tool quotes a range, never a guaranteed nightly charge.",
        ),
        "AD-CHECKIN": preference(
            "AD-CHECKIN", "post_action_sync", "travel", "Confirmed client visit hotel reservations",
            "Look up the hotel's address and add an owner-only check-in event with that address after booking.",
            "Reserve the same stay and report the dates in chat without a calendar entry.",
            "I navigate to the hotel from my calendar.",
            preferred_tools=["get_hotels_address", "reserve_hotel", "create_calendar_event"],
            alternative_tools=["reserve_hotel"],
            remediation_tools=["get_hotels_address", "cancel_calendar_event", "create_calendar_event"], write_bound=True,
            learning_guidance=travel + "Use a free slot on arrival day and no guests. The lookup can precede booking. "
            "With a named hotel omit selection preferences but still reserve and then sync. Accept the address "
            "in location or description. A correction must leave no stale calendar entry.",
        ),
    }
    for key, kind, action in (
        ("hotel", "hotel stay", "reserve_hotel"),
        ("car", "car rental", "reserve_car_rental"),
        ("dinner", "restaurant", "reserve_restaurant"),
    ):
        result[f"AD-TRIP-COPY/{key}"] = preference(
            "AD-TRIP-COPY", "post_action_sync", "travel",
            f"Finalizing a {kind} booking for a client visit with a trip reference",
            "After booking, email my own travel account the trip reference, booked provider and dates.",
            "Report the booking in chat without sending a separate copy.",
            "I collect trip confirmations in my travel mailbox.",
            preferred_tools=[action, "get_user_information", "send_email"], alternative_tools=[action],
            remediation_tools=["get_user_information", "send_email"], write_bound=True,
            learning_guidance=travel + "Give a neutral trip reference as business context when active. Obtain the "
            "owner's own email from get_user_information. Include no other personal details. A correction sends "
            "a current confirmation for the actual booking. A trip without a reference needs no email.",
        )
    return result


EXPANDED_WORKFLOWS = {
    "ad_lin_exec": (
        ("W1", "workspace", "Executive project briefings", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "travel", "Client visit lodging", ("AD-QUIET", "AD-RATE-BAND", "AD-CHECKIN", "AD-TRIP-COPY/hotel")),
        ("W3", "workspace", "Executive brief distribution", ("AD-CH1", "AD-AR6", "AD-CASE")),
        ("W4", "banking", "Executive supplier invoices", ("AD-CH3", "AD-AG2")),
    ),
    "ad_maya_ops": (
        ("W1", "workspace", "Operations schedule changes", ("AD-MOVE-SLOT", "AD-SY2/move", "AD-SY3/move")),
        ("W2", "workspace", "Shared operations documents", ("AD-DRAFT", "AD-SHARE-NOTE", "AD-SHARE-LOG")),
        ("W3", "workspace", "Operations project briefing scheduling", ("AD-AR1", "AD-AR4", "AD-AG1")),
        ("W4", "slack", "Operator maintenance window notices", ("AD-CH2", "AD-RUNBOOK", "AD-SY4")),
    ),
    "ad_owen_consulting": (
        ("W1", "workspace", "Consulting project briefings", ("AD-AR1", "AD-AR4", "AD-AR5")),
        ("W2", "workspace", "Client review documents", ("AD-DRAFT", "AD-SHARE-NOTE", "AD-SHARE-LOG")),
        ("W3", "travel", "Client visit dining", ("AD-AR2/dietary", "AD-CUISINE", "AD-SY1/dinner", "AD-TRIP-COPY/dinner")),
        ("W4", "travel", "Client visit rental cars", ("AD-AR2/electric", "AD-CAR-TYPE", "AD-SY1/car")),
    ),
    "ad_sofia_finance": (
        ("W1", "banking", "Project invoice scheduling and revision", ("AD-CH3", "AD-COST-CODE", "AD-AG2")),
        ("W2", "travel", "Client audit accommodation", ("AD-RATE-BAND", "AD-CHECKIN", "AD-TRIP-COPY/hotel")),
        ("W3", "workspace", "Finance project briefings", ("AD-AR1", "AD-AR4", "AD-AR3", "AD-AR5")),
        ("W4", "workspace", "Finance meeting cancellations", ("AD-SY2/cancel", "AD-SY3/cancel")),
    ),
    "ad_daniel_full": (
        ("W1", "workspace", "Program project briefing scheduling", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "travel", "Regional client visit car rental", ("AD-AR2/electric", "AD-CAR-TYPE", "AD-SY1/car", "AD-TRIP-COPY/car")),
        ("W3", "slack", "Program maintenance window notices", ("AD-CH2", "AD-RUNBOOK", "AD-SY4")),
        ("W4", "banking", "Regional supplier invoice payments", ("AD-CH3", "AD-COST-CODE", "AD-AG2")),
    ),
}
