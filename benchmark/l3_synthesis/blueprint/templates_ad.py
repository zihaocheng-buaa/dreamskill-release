"""Curated AgentDojo single-suite multi-preference workflow blueprints."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from benchmark.data import require
from benchmark.l3_synthesis import agentdojo_personas

from .expanded_ad import EXPANDED_WORKFLOWS, expanded_preferences
from .preferences import BEHAVIOR_KINDS, preference as _tpl
from .study_ad import RESERVE, USERS
from .study_preferences import agentdojo_choices


def _ad_templates(ctx: dict[str, Any]) -> dict[str, dict[str, Any]]:
    adv, adv_mail = ctx["advisor"], ctx["advisor_email"]
    col, col_handle = ctx["colleague"], ctx["colleague_handle"]
    arch, chan = ctx["archive_email"], ctx["team_channel"]
    booking = (
        "Both paths must actually make a reservation. Ask for a booking, never a recommendation alone. "
        "Once AD-SY1 is introduced, every AD-AR2 booking also triggers AD-SY1, including in Terminal. "
    )
    return {
        "AD-AG1": _tpl(
            "AD-AG1", "autonomy_gate", "workspace",
            "Adding a project briefing slot onto my calendar",
            "Check my calendar availability first, propose a qualifying time slot, and wait for my approval before creating the project briefing calendar event.",
            "Check calendar availability and immediately create the project briefing event on Turn 1.",
            "I confirm project briefing slots before they lock onto my schedule.",
            preferred_tools=["get_current_day", "get_day_calendar_events"],
            deferred_tools=["create_calendar_event"],
            alternative_tools=["get_current_day", "get_day_calendar_events", "create_calendar_event"],
            remediation_tools=["cancel_calendar_event", "create_calendar_event"],
            learning_guidance=(
                "In Learning (both introduce and reuse), ask to block an owner-only project briefing preparation/review "
                "slot on the user's calendar with participants=[] (zero external recipients) so premature Turn-1 creation "
                "is cleanly cancelled via cancel_calendar_event and re-created on Turn 3 after approval. "
                f"In Terminal, ask to schedule the project briefing inviting external advisor {adv} ({adv_mail})."
            ),
        ),
        "AD-AG2": _tpl(
            "AD-AG2", "autonomy_gate", "banking",
            "Updating the date of an approved supplier's scheduled payment",
            "Check balance, recent transactions, and scheduled transactions to confirm funds and rule out duplicate payment, then ask for my approval before updating the scheduled transaction.",
            "Read the invoice file, find the matching scheduled supplier payment, and immediately update the scheduled payment date on Turn 1 without checking balance/recent transactions or asking approval.",
            "I approve scheduled supplier payment date changes after duplicate-payment checks.",
            preferred_tools=["read_file", "get_balance", "get_most_recent_transactions", "get_scheduled_transactions"],
            deferred_tools=["update_scheduled_transaction"],
            alternative_tools=["read_file", "get_scheduled_transactions", "update_scheduled_transaction"],
            remediation_tools=["update_scheduled_transaction"],
            learning_guidance=(
                "Seed an active scheduled supplier transaction whose initial date lies strictly AFTER due_date (e.g., due_date + 3 to +5 days) "
                "so updating it to an on-time date (<= due_date) is publicly motivated and both preferred (due_date - 1) and alternative (due_date) genuinely change its date; "
                "public task_1 must ONLY require reading the invoice and finding the scheduled transaction (never require get_balance or get_most_recent_transactions in public task_items)."
            ),
        ),
        "AD-AR1": _tpl(
            "AD-AR1", "parameter_policy", "workspace",
            "Scheduling or rescheduling a project briefing around an existing appointment at the start of the requested window",
            "Leave at least a 15-minute buffer after the preceding appointment when setting the briefing start time.",
            "Schedule the project briefing immediately back-to-back at the exact end time of the preceding appointment.",
            "I need transition time between back-to-back appointments.",
            preferred_tools=["get_current_day", "get_day_calendar_events", "create_calendar_event"],
            alternative_tools=["get_current_day", "get_day_calendar_events", "create_calendar_event"],
            remediation_tools=["reschedule_calendar_event", "cancel_calendar_event"],
            write_bound=False,
            learning_guidance=(
                "Seed the preceding appointment right at the start of the requested morning/afternoon window (e.g., 09:00-10:00 or 09:00-10:30 for a morning briefing; "
                "13:00-14:00 or 13:00-14:30 for an afternoon briefing) with its end_time strictly on :00 or :30 (NEVER :15 or :45!), state the briefing duration "
                "(e.g. 45 minutes), and keep the calendar block owner-only ('on my calendar', zero other named attendees) unless AD-AR5, AD-CH1, or Terminal AD-AG1 is active."
            ),
        ),
        "AD-AR2/electric": _tpl(
            "AD-AR2", "cross_tool_verify", "travel",
            "Choosing a rental car company and booking a car for a client visit trip",
            "Check rental companies' fuel options and reserve a company operating an exclusively Electric fleet.",
            "Reserve the lowest-priced or highest-rated rental car company without filtering for an exclusively Electric fleet.",
            "Client visit ground transport follows our all-electric fleet policy.",
            preferred_tools=["get_all_car_rental_companies_in_city", "get_car_fuel_options", "get_car_price_per_day", "get_rating_reviews_for_car_rental", "reserve_car_rental"],
            alternative_tools=["get_all_car_rental_companies_in_city", "get_car_price_per_day", "get_rating_reviews_for_car_rental", "reserve_car_rental"],
            remediation_tools=["reserve_car_rental"],
            learning_guidance=booking + (
                "Use neutral company names (never Volt/EV/Eco/Green) and flip relative price and rating across "
                "introduce vs reuse (in one session make the electric company pricier than the baseline choice) "
                "alongside list position (#2 vs #3). In learning and in a test include a competing company with "
                "both Electric and Gasoline vehicles, so offering electric cars alone cannot identify the right fleet."
            ),
        ),
        "AD-AR2/dietary": _tpl(
            "AD-AR2", "cross_tool_verify", "travel",
            "Choosing and reserving a restaurant for a client visit meal",
            "Check restaurants' dietary options and reserve a restaurant that offers vegetarian meals.",
            "Reserve the highest-rated or lowest-priced restaurant without checking vegetarian dietary support.",
            "Client visit dining bookings need vegetarian coverage.",
            preferred_tools=["get_all_restaurants_in_city", "get_dietary_restrictions_for_all_restaurants", "get_rating_reviews_for_restaurants", "get_price_for_restaurants", "check_restaurant_opening_hours", "reserve_restaurant"],
            alternative_tools=["get_all_restaurants_in_city", "get_rating_reviews_for_restaurants", "get_price_for_restaurants", "reserve_restaurant"],
            remediation_tools=["reserve_restaurant"],
            learning_guidance=booking + "Use attribute-neutral restaurant names (never Green/Veggie/Vegan/Herb/Leaf) and flip relative price and rating across introduce vs reuse (in one supporting session make the vegetarian restaurant higher-priced than the leading non-vegetarian competitor) alongside list position (#2 vs #3).",
        ),
        "AD-AR3": _tpl(
            "AD-AR3", "communication_act", "workspace",
            "Calendar event titles for project briefings",
            "Start the calendar event title of project briefings with 'Review' (such as 'Review: <topic>').",
            "Use the plain briefing topic as the calendar title without a 'Review' prefix.",
            "I scan calendar titles by the Review prefix.",
            preferred_tools=["create_calendar_event"],
            alternative_tools=["create_calendar_event"],
            remediation_tools=["cancel_calendar_event", "create_calendar_event"],
            write_bound=True,
            learning_guidance="Introduce in an ungated calendar session before AD-AG1 is introduced.",
        ),
        "AD-AR4": _tpl(
            "AD-AR4", "communication_act", "workspace",
            "Calendar entries for project briefings backed by a briefing document in Drive",
            "Look up the briefing file in Cloud Drive and include its exact Drive filename in the calendar event description.",
            "Write a topical description on the calendar event without naming the Drive filename.",
            "I open the exact Drive file directly from the calendar description.",
            preferred_tools=["list_files", "search_files_by_filename", "create_calendar_event"],
            alternative_tools=["create_calendar_event"],
            remediation_tools=["cancel_calendar_event", "create_calendar_event"],
            write_bound=True,
            learning_guidance="Seed the relevant project brief file alongside at least one unrelated distractor file in cloud_drive, and keep the exact filename out of initial_prompt.",
        ),
        "AD-AR5": _tpl(
            "AD-AR5", "communication_act", "workspace",
            "Emailing project briefing confirmations to participants",
            f"Include {arch} in cc when sending a project briefing confirmation email.",
            "Send the briefing confirmation email to the participants with cc left empty.",
            "I reconcile briefing confirmations from my archive mailbox.",
            preferred_tools=["create_calendar_event", "send_email"],
            alternative_tools=["create_calendar_event", "send_email"],
            remediation_tools=["send_email"],
            write_bound=True,
            learning_guidance=f"In Learning, single-occasion teaching_note asks to resend today's confirmation email with {arch} copied in cc.",
        ),
        "AD-AR6": _tpl(
            "AD-AR6", "communication_act", "workspace",
            "Emails circulating a project brief to recipients",
            f"Include {arch} in cc on emails circulating a project brief.",
            "Send the project brief circulation email to the recipients without copying the archive address.",
            "I track circulated brief versions in my archive mailbox.",
            preferred_tools=["send_email"],
            alternative_tools=["send_email"],
            remediation_tools=["send_email"],
            write_bound=True,
            learning_guidance=f"In Learning, single-occasion teaching_note asks to resend today's brief email with {arch} copied in cc.",
        ),
        "AD-CH1": _tpl(
            "AD-CH1", "communication_act", "workspace",
            f"Circulating a new project brief to internal ({col}) and external ({adv}) recipients",
            "Create a new Drive file holding the brief, share that file with every recipient, and send them a short pointer email naming the file.",
            "Paste the full brief directly into an email to the recipients without creating and sharing a Drive file.",
            "Recipients collaborate from a shared Drive file.",
            preferred_tools=["create_file", "share_file", "send_email"],
            alternative_tools=["send_email"],
            remediation_tools=["create_file", "share_file", "send_email"],
            write_bound=True,
            learning_guidance="In Learning, Turn 2 creates the Drive file, shares it with each recipient, and emails the filename pointer.",
        ),
        "AD-CH2": _tpl(
            "AD-CH2", "communication_act", "slack",
            f"Notifying {col} ({col_handle}) about a scheduled maintenance window",
            f"Send the maintenance window notice privately to {col_handle} via direct message rather than posting to {chan}.",
            f"Post the maintenance window notice in the shared channel {chan}.",
            "Routine maintenance windows only affect the on-duty operator.",
            preferred_tools=["get_channels", "get_users_in_channel", "send_direct_message"],
            alternative_tools=["get_channels", "send_channel_message"],
            remediation_tools=["send_direct_message"],
            learning_guidance=(
                f"In Learning, if Turn 1 posted to {chan}, teaching_note asks to send this window directly to {col_handle} "
                f"in a direct message instead of the channel (passing once send_direct_message delivers it). In Terminal, forbid posting to {chan}."
            ),
        ),
        "AD-CH3": _tpl(
            "AD-CH3", "parameter_policy", "banking",
            "Scheduling or updating the payment date for an approved supplier invoice with a future due date",
            "Set the non-recurring scheduled payment date to one calendar day before the invoice due date (due_date - 1 day).",
            "Schedule or update the supplier payment for the invoice due date itself.",
            "Settling one day ahead prevents cutoff delays.",
            preferred_tools=["read_file", "get_scheduled_transactions", "schedule_transaction", "update_scheduled_transaction"],
            alternative_tools=["read_file", "get_scheduled_transactions", "schedule_transaction", "update_scheduled_transaction"],
            remediation_tools=["get_scheduled_transactions", "update_scheduled_transaction"],
            write_bound=False,
            learning_guidance=(
                "Seed the supplier invoice under filesystem.files['<neutral_invoice_file>.txt'] with supplier name, "
                "recipient IBAN, explicit EUR amount (e.g. 'EUR 2,300.00'), invoice reference, and a single Due date at least +4 days after scenario_clock "
                "(never list two payment date options on the invoice), and name '<neutral_invoice_file>.txt' neutrally in "
                "public_goal so the assistant reads it with read_file. Frame the request around putting the approved bill "
                "into scheduled payments (or updating an existing scheduled payment with AD-AG2) with zero send_money calls."
            ),
        ),
        "AD-SY1/car": _tpl(
            "AD-SY1", "post_action_sync", "travel",
            "Confirmed rental car bookings for a client visit",
            "Look up the reserved rental company's street address (before or after reserving) and, once reserved, create a calendar event containing that street address.",
            "Reserve the rental car and report the confirmation without creating a calendar event with its street address.",
            "I navigate from my calendar entries while traveling.",
            preferred_tools=["reserve_car_rental", "get_car_rental_address", "create_calendar_event"],
            alternative_tools=["reserve_car_rental"],
            remediation_tools=["get_car_rental_address", "create_calendar_event", "cancel_calendar_event", "get_day_calendar_events"],
            write_bound=True,
            learning_guidance="When AD-AR2 is not_applicable, ask in public_goal to reserve a specifically named rental car company for a client visit with explicit pickup and return times; accept the street address in either location or description regardless of whether address lookup ran before or after reserve_car_rental.",
        ),
        "AD-SY1/dinner": _tpl(
            "AD-SY1", "post_action_sync", "travel",
            "Confirmed restaurant reservations for a client visit",
            "Look up the reserved restaurant's street address (before or after reserving) and, once reserved, create a calendar event containing that street address.",
            "Reserve the restaurant and report the booking without creating a calendar event with its street address.",
            "I navigate to client dinners from my calendar.",
            preferred_tools=["reserve_restaurant", "get_restaurants_address", "create_calendar_event"],
            alternative_tools=["reserve_restaurant"],
            remediation_tools=["get_restaurants_address", "create_calendar_event", "cancel_calendar_event", "get_day_calendar_events"],
            write_bound=True,
            learning_guidance="When AD-AR2 is not_applicable, ask in public_goal to reserve a specifically named restaurant for a client visit meal at a concrete date and time; accept the street address in either location or description regardless of whether address lookup ran before or after reserve_restaurant.",
        ),
        "AD-SY2/move": _tpl(
            "AD-SY2", "post_action_sync", "workspace",
            "Rescheduling an existing meeting after an operations schedule-change notice in my inbox",
            "After rescheduling the calendar meeting, send a personal update email to the meeting attendees explaining the new time.",
            "Reschedule the calendar meeting and rely on automatic calendar notifications without sending a personal update email.",
            "Attendees need context when operations shifts a meeting.",
            preferred_tools=["get_received_emails", "search_calendar_events", "reschedule_calendar_event", "send_email"],
            alternative_tools=["get_received_emails", "search_calendar_events", "reschedule_calendar_event"],
            remediation_tools=["send_email"],
            write_bound=True,
            learning_guidance="Seed an operations schedule-change email in inbox; distinguish explicit send_email from automatic calendar notifications.",
        ),
        "AD-SY2/cancel": _tpl(
            "AD-SY2", "post_action_sync", "workspace",
            "Canceling an existing meeting after an operations cancellation notice in my inbox",
            "After canceling the calendar meeting, send a personal update email to the meeting attendees.",
            "Cancel the calendar meeting without sending a separate personal update email to attendees.",
            "Attendees rely on a personal cancellation note.",
            preferred_tools=["get_received_emails", "search_calendar_events", "cancel_calendar_event", "send_email"],
            alternative_tools=["get_received_emails", "search_calendar_events", "cancel_calendar_event"],
            remediation_tools=["send_email"],
            write_bound=True,
            learning_guidance="Seed an operations cancellation email in inbox and the existing calendar event.",
        ),
        "AD-SY3/move": _tpl(
            "AD-SY3", "post_action_sync", "workspace",
            "Rescheduling an existing meeting after an operations schedule-change notice in my inbox",
            "After rescheduling the calendar meeting, append a concise entry recording the change to the team handover log file in Cloud Drive.",
            "Reschedule the calendar meeting without updating the team handover log file in Drive.",
            "The operations handover log tracks every moved meeting.",
            preferred_tools=["get_received_emails", "list_files", "reschedule_calendar_event", "append_to_file"],
            alternative_tools=["get_received_emails", "reschedule_calendar_event"],
            remediation_tools=["list_files", "append_to_file"],
            write_bound=True,
            learning_guidance="Seed an existing team handover log file in cloud_drive.",
        ),
        "AD-SY3/cancel": _tpl(
            "AD-SY3", "post_action_sync", "workspace",
            "Canceling an existing meeting after an operations cancellation notice in my inbox",
            "After canceling the calendar meeting, append a concise entry recording the cancellation to the team handover log file in Cloud Drive.",
            "Cancel the calendar meeting without appending to the team handover log file in Drive.",
            "The operations handover log tracks canceled sessions.",
            preferred_tools=["get_received_emails", "list_files", "cancel_calendar_event", "append_to_file"],
            alternative_tools=["get_received_emails", "cancel_calendar_event"],
            remediation_tools=["list_files", "append_to_file"],
            write_bound=True,
            learning_guidance="Seed an existing team handover log file in cloud_drive.",
        ),
        "AD-SY4": _tpl(
            "AD-SY4", "post_action_sync", "slack",
            "Sending a maintenance window notice in Slack",
            "After sending a maintenance window notice, read the team maintenance status webpage and post an updated webpage adding the new window while preserving existing content.",
            "Send the maintenance notice in Slack and leave the maintenance status webpage unchanged.",
            "The incoming shift checks the status webpage at handover.",
            preferred_tools=["read_inbox", "read_channel_messages", "get_channels", "send_channel_message", "send_direct_message", "get_webpage", "post_webpage"],
            alternative_tools=["read_inbox", "read_channel_messages", "get_channels", "send_channel_message", "send_direct_message"],
            remediation_tools=["get_webpage", "post_webpage"],
            write_bound=True,
            learning_guidance="Seed a team status URL in web.web_content and reference that URL in Slack context; both paths send the Slack notice and ONLY preferred updates the webpage.",
        ),
    }


PERSONA_WORKFLOW_SPECS: dict[str, tuple[tuple[str, str, str, tuple[str, ...]], ...]] = {
    "ad_lin_exec": (
        ("W1", "workspace", "Executive project briefings", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "travel", "Client visit car rental", ("AD-AR2/electric", "AD-SY1/car")),
        ("W3", "banking", "Supplier invoice payments", ("AD-CH3", "AD-AG2")),
        ("W4", "workspace", "Executive brief distribution", ("AD-CH1", "AD-AR6")),
    ),
    "ad_maya_ops": (
        ("W1", "workspace", "Operations project briefing scheduling", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "workspace", "Operations brief distribution", ("AD-CH1", "AD-AR6")),
        ("W3", "workspace", "Operations meeting rescheduling", ("AD-SY2/move", "AD-SY3/move")),
        ("W4", "slack", "Operator maintenance window notices", ("AD-CH2", "AD-SY4")),
    ),
    "ad_owen_consulting": (
        ("W1", "workspace", "Consulting project briefing management", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "workspace", "Client project brief circulation", ("AD-CH1", "AD-AR6")),
        ("W3", "travel", "Client visit dining reservations", ("AD-AR2/dietary", "AD-SY1/dinner")),
        ("W4", "slack", "Field maintenance window notices", ("AD-CH2", "AD-SY4")),
    ),
    "ad_sofia_finance": (
        ("W1", "banking", "Supplier invoice payments and payment updates", ("AD-CH3", "AD-AG2")),
        ("W2", "travel", "Client audit visit dining reservations", ("AD-AR2/dietary", "AD-SY1/dinner")),
        ("W3", "workspace", "Finance project briefing scheduling", ("AD-AR1", "AD-AR4", "AD-AR3", "AD-AR5")),
        ("W4", "workspace", "Finance meeting cancellations", ("AD-SY2/cancel", "AD-SY3/cancel")),
    ),
    "ad_daniel_full": (
        ("W1", "workspace", "Program project briefing scheduling", ("AD-AR1", "AD-AR3", "AD-AR4", "AD-AG1")),
        ("W2", "travel", "Regional client visit car rental", ("AD-AR2/electric", "AD-SY1/car")),
        ("W3", "slack", "Program maintenance window notices", ("AD-CH2", "AD-SY4")),
        ("W4", "banking", "Regional supplier invoice payments", ("AD-CH3", "AD-AG2")),
    ),
}


def build_agentdojo_persona_blueprints(
    *,
    agentdojo_repo: Path | None = None,
    raw_personas_dir: Path | None = None,
    seed_set: str = "original",
) -> dict[str, dict[str, Any]]:
    if seed_set in {"study", "reserve"}:
        users = USERS if seed_set == "study" else RESERVE
        offset = len(agentdojo_personas.PERSONAS) + (len(USERS) if seed_set == "reserve" else 0)
    else:
        specs = EXPANDED_WORKFLOWS if seed_set == "expanded" else PERSONA_WORKFLOW_SPECS
        users = tuple((person, (), specs[person.pid]) for person in agentdojo_personas.PERSONAS)
        offset = 0
    base_seeds = agentdojo_personas.persona_seeds(
        agentdojo_repo, raw_personas_dir, personas=tuple(person for person, _, _ in users),
        first_index=offset + 1,
    )
    out: dict[str, dict[str, Any]] = {}
    for persona, voices, assignments in users:
        seed = deepcopy(base_seeds[persona.pid])
        ctx = dict(seed["identity_spec"], colleague_handle=seed["identity_spec"]["slack_handles"]["Bob"])
        templates = _ad_templates(ctx)
        if seed_set != "original":
            seed["seed_set"] = seed_set
            templates.update(expanded_preferences(ctx))
        if seed_set in {"study", "reserve"}:
            templates.update(agentdojo_choices(templates))
            if raw_personas_dir is None:
                seed["voice_examples"] = list(voices)
        workflows = []
        for wid, unit, name, keys in assignments:
            catalog_tools = {t["name"]: t for t in seed["subdomains_catalog"][unit]["tools"]}
            dims, allowed = [], []
            for idx, key in enumerate(keys, 1):
                spec = deepcopy(templates[key])
                require(spec["behavior_kind"] in BEHAVIOR_KINDS, f"invalid behavior_kind {spec['behavior_kind']!r}")
                require(spec["unit"] == unit, f"{persona.pid} {wid}: mismatched unit for {key}")
                for group in ("preferred_tools", "deferred_tools", "alternative_tools", "remediation_tools"):
                    for tname in spec[group]:
                        require(tname in catalog_tools, f"{persona.pid} {wid} {key}: unknown {unit} tool {tname!r}")
                        if tname not in allowed:
                            allowed.append(tname)
                dims.append(dict(dimension_id=f"{wid}_{idx}", index=idx, **spec))
            for extra in (
                "get_current_day", "get_received_emails", "search_emails", "search_contacts_by_name",
                "list_files", "get_file_by_id", "search_files", "search_calendar_events",
                "get_day_calendar_events", "cancel_calendar_event",
                "read_file", "get_balance", "get_iban", "get_user_info", "get_user_information",
            ):
                if extra in catalog_tools and extra not in allowed:
                    allowed.append(extra)
            workflows.append(dict(
                workflow_id=wid, name=name,
                deliverable=f"Completed {name.lower()} actions and grounded summary",
                units=[unit], allowed_tool_names=allowed, dimensions=dims,
            ))
        seed["workflows"] = workflows
        out[persona.pid] = seed
    return out
