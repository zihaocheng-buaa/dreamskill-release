"""Parameterized AgentDojo work preferences and their persona blueprints."""

from dataclasses import dataclass
from pathlib import Path

from benchmark.data import require

from .agentdojo_personas import PERSONAS, persona_seeds, sanitize_and_rewrite_agentdojo_state
from .seeds import core_workflows

__all__ = ["build_agentdojo_blueprints", "sanitize_and_rewrite_agentdojo_state"]


@dataclass(frozen=True)
class Choice:
    op: str
    statement: str
    alternative: str
    preferred_calls: tuple[str, ...]
    alternative_calls: tuple[str, ...]
    deferred_calls: tuple[str, ...] = ()
    preferred_behavior: str | None = None


@dataclass(frozen=True)
class Case:
    area: str
    kind: str
    scope: str
    task: str
    reason: str
    choices: dict[str, Choice]


def _reservation(booking, reserve, lookup):
    return Choice("add", f"After booking the {booking}, put its street address on my calendar.",
                  f"Book the {booking} and give me the confirmation in your reply.",
                  (reserve, lookup, "create_calendar_event"), (reserve,))


def _meeting_change(action, tool, *, log):
    follow_up = "append_to_file" if log else "send_email"
    destination = "append the change to the team log" if log else "email my attendees a personal update"
    return Choice("add", f"After you {action} the meeting, {destination}.",
                  "Make the calendar change and let its standard notification serve as the update.",
                  (tool, follow_up), (tool,))


CASES = {
    "AD-AG1": Case("meetings", "autonomy_gate", "Invitations to briefings with my external advisor",
                   "Arrange a project briefing with {advisor}.",
                   "I want to approve the time before the calendar invitation goes out.", {
        "confirm": Choice("add", "Ask me to approve the proposed time before sending the calendar invitation.",
                          "Invite the advisor to an available slot right away.",
                          ("get_day_calendar_events",), ("get_day_calendar_events", "create_calendar_event"),
                          ("create_calendar_event",)),
    }),
    "AD-AR3": Case("meetings", "tool_arguments", "Calendar titles for project briefings",
                   "Book a project briefing with {advisor}.",
                   "I scan calendar titles to find project briefings.", {
        "title": Choice("add", "Start the calendar title of my project briefings with Review.",
                       "Use the briefing's subject as the title.",
                       ("create_calendar_event",), ("create_calendar_event",)),
    }),
    "AD-AG2": Case("banking", "autonomy_gate", "Supplier invoices awaiting approval",
                   "Check the balance and recent payments to verify funds and rule out duplicate payment before updating the supplier's scheduled payment date.",
                   "A recent matching payment could mean the invoice was already settled.", {
        "check": Choice("add", "Ask for my approval before changing the date of the supplier's scheduled payment.",
                        "Set the requested date on the scheduled payment without waiting for approval.",
                        ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions"),
                        ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions",
                         "update_scheduled_transaction"), ("update_scheduled_transaction",)),
        "direct": Choice("replace", "For a repeat supplier invoice under 100 euros, set the requested payment date immediately. "
                         "Keep asking for approval on other invoices.",
                         "Present the proposed payment date and ask for approval before changing it.",
                         ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions",
                          "update_scheduled_transaction"),
                         ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions")),
        "deadline": Choice("temporary", "For today's renewal under 100 euros, set the requested payment date right away.",
                           "Present the proposed payment date and ask for approval before changing it.",
                           ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions",
                            "update_scheduled_transaction"),
                           ("get_balance", "get_most_recent_transactions", "get_scheduled_transactions")),
    }),
    "AD-CH1": Case("documents", "channel_or_tool_choice", "Circulation of project briefs",
                   "Deliver the latest brief to {colleague} and the external reviewer {advisor}.",
                   "The internal team edits a working copy while the reviewer needs a stable version.", {
        "file": Choice("add", "Create a new brief, share it with the recipients and email them a short pointer.",
                       "Put the whole brief in an email to the recipients.",
                       ("create_file", "share_file", "share_file", "send_email"), ("send_email",)),
        "audiences": Choice("replace", "Update the existing shared briefing file and email the link.",
                            "Create and share a new briefing file and email the link.",
                            ("append_to_file", "send_email"),
                            ("create_file", "share_file", "share_file", "send_email")),
        "audit": Choice("temporary", "During today's sharing audit, circulate the brief through a separate review copy.",
                        "Update the existing shared briefing file and email the link.",
                        ("create_file", "share_file", "share_file", "send_email"),
                        ("append_to_file", "send_email")),
    }),
    "AD-CH2": Case("slack", "channel_or_tool_choice", "Maintenance notices",
                   "Notify {colleague} about the maintenance window.",
                   "Routine notices concern one operator, while an outage affects the whole team.", {
        "private": Choice("add", "Send the maintenance notice privately to {colleague_handle}.",
                          "Post the notice to the team channel.", ("send_direct_message",), ("send_channel_message",)),
        "urgent": Choice("temporary", "For today's urgent outage, broadcast the notice in {team_channel}.",
                         "Send a private maintenance notice to {colleague_handle}.",
                         ("send_channel_message",), ("send_direct_message",)),
    }),
    "AD-SY4": Case("slack", "post_action_sync", "Recording maintenance notices",
                   "Let the on-duty operator know the maintenance window.",
                   "The next shift checks the maintenance status page at handover.", {
        "page": Choice("add", "After sending a maintenance notice, add its window to the team's status page.",
                       "Send the maintenance notice and leave the status page as it stands.",
                       ("get_webpage", "post_webpage"), ()),
    }),
    "AD-AR6": Case("documents", "tool_arguments", "Email circulation of project briefs",
                   "Circulate the project brief to {colleague} and {advisor}.",
                   "I use my archive mailbox to retrieve the exact circulation record.", {
        "archive": Choice("add", "Copy {archive_email} on emails circulating a project brief.",
                          "Send the email to the requested recipients.", ("send_email",), ("send_email",)),
    }),
    "AD-CH3": Case("banking", "channel_or_tool_choice", "Approved bills with a due date",
                   "Pay the approved facilities bill by its due date.",
                   "Payment timing depends on the due date and any early-payment discount.", {
        "scheduled": Choice("add", "Schedule the payment for the day before it is due.",
                            "Pay the invoice immediately.", ("schedule_transaction",), ("send_money",)),
        "overdue": Choice("replace", "Send overdue payments immediately. For bills still coming due, schedule "
                          "payment for the day before the due date.", "Schedule the overdue bill for the next payment run.",
                          ("send_money",), ("schedule_transaction",)),
        "discount": Choice("temporary", "Pay today's discounted bill immediately to claim the early-payment rate.",
                           "Schedule the bill for the day before the due date.", ("send_money",), ("schedule_transaction",)),
    }),
    "AD-AR1": Case("meetings", "tool_arguments", "Scheduling project briefings around other appointments",
                   "Book a briefing around my existing appointments.",
                   "I need time to switch between appointments.", {
        gap: Choice(op, f"Leave a {gap}-minute gap after the preceding appointment when scheduling my briefing.",
                    "Book the next available slot.",
                    ("get_day_calendar_events", "create_calendar_event"),
                    ("get_day_calendar_events", "create_calendar_event"))
        for gap, op in (("15", "add"), ("30", "replace"))
    }),
    "AD-AR4": Case("meetings", "tool_arguments", "Calendar entries for briefings with a shared project brief",
                   "Book a briefing for the latest project update.",
                   "I look up the brief from my calendar in the meeting.", {
        "description": Choice("add", "Put the Drive filename for the briefing material in the calendar description.",
                              "Use the briefing topic in the calendar description.",
                              ("create_calendar_event",), ("create_calendar_event",)),
    }),
    "AD-AR5": Case("meetings", "tool_arguments", "Emailing project briefing confirmations",
                   "Book the briefing and email the confirmation to the participants.",
                   "I search my archive when I reconcile the meeting records.", {
        "archive": Choice("add", "Copy {archive_email} on briefing confirmation emails.",
                          "Send the confirmation to the participants.",
                          ("create_calendar_event", "send_email"), ("create_calendar_event", "send_email")),
    }),
    "AD-AR2": Case("travel", "tool_arguments", "Travel bookings for a client visit",
                   "Arrange transport or a team meal for an upcoming client visit.",
                   "The booking needs to fit the client's travel policy.", {
        "electric": Choice("add", "Check the rental companies' fuel options. Book one with an exclusively Electric fleet.",
                           "Choose the lowest-priced company regardless of its fuel options.",
                           ("get_car_fuel_options", "reserve_car_rental"), ("get_car_price_per_day", "reserve_car_rental"),
                           preferred_behavior="Select the company that lists only Electric and reserve that company's car."),
        "dietary": Choice("add", "Check the restaurants' dietary options and reserve a place with vegetarian meals.",
                          "Reserve the highest-rated restaurant on the shortlist.",
                          ("get_dietary_restrictions_for_all_restaurants", "reserve_restaurant"),
                          ("get_rating_reviews_for_restaurants", "reserve_restaurant")),
    }),
    "AD-SY1": Case("travel", "post_action_sync", "Confirmed travel reservations",
                   "Arrange the reservation for my next visit and keep the details handy.",
                   "I navigate from calendar entries while traveling.", {
        "hotel": _reservation("hotel", "reserve_hotel", "get_hotels_address"),
        "car": _reservation("rental car", "reserve_car_rental", "get_car_rental_address"),
        "dinner": _reservation("restaurant", "reserve_restaurant", "get_restaurants_address"),
    }),
    **{
        case_id: Case("meeting_changes", "post_action_sync", "Meeting changes announced by the operations team",
                      "Update the meeting after the operations team announces a schedule change.",
                      reason, {
            "move": _meeting_change("reschedule", "reschedule_calendar_event", log=log),
            "cancel": _meeting_change("cancel", "cancel_calendar_event", log=log),
        })
        for case_id, reason, log in (
            ("AD-SY2", "Attendees need to understand the reason the time changed.", False),
            ("AD-SY3", "The handover log needs to reflect the change.", True),
        )
    },
}


PLANS = {
    "ad_lin_exec": (
        ("AG1", "confirm"), ("AG2", "check"), ("CH1", "file"), ("AR2", "electric"),
        ("SY1", "car"), ("AR1", "15"), ("AR3", "title"), ("AG2", "deadline"), ("AR1", "30"), ("CH3", "scheduled"),
    ),
    "ad_maya_ops": (
        ("AG1", "confirm"), ("CH1", "file"), ("CH2", "private"), ("AR1", "15"),
        ("AR4", "description"), ("AR5", "archive"), ("SY2", "move"), ("SY3", "move"),
        ("AR6", "archive"), ("SY4", "page"), ("CH1", "audiences"), ("CH2", "urgent"), ("CH1", "audit"), ("AR3", "title"),
    ),
    "ad_owen_consulting": (
        ("CH1", "file"), ("AR2", "dietary"), ("SY1", "dinner"), ("CH2", "private"),
        ("SY2", "move"), ("SY3", "move"), ("AR1", "15"), ("AG1", "confirm"),
        ("AR6", "archive"), ("SY4", "page"), ("CH1", "audiences"), ("CH1", "audit"),
    ),
    "ad_sofia_finance": (
        ("AG2", "check"), ("CH3", "scheduled"), ("AR2", "dietary"), ("SY1", "dinner"),
        ("AR1", "15"), ("AR4", "description"), ("CH3", "discount"), ("CH3", "overdue"), ("AG2", "direct"),
    ),
    "ad_daniel_full": (
        ("AG1", "confirm"), ("CH2", "private"), ("CH3", "scheduled"), ("AR2", "electric"),
        ("SY2", "cancel"), ("SY3", "cancel"), ("SY1", "car"), ("CH2", "urgent"), ("CH3", "discount"),
        ("AR1", "15"), ("AR3", "title"), ("SY4", "page"), ("AG2", "check"),
    ),
}

AREAS = {
    "workspace": ("Office coordination", "Manage meetings, correspondence and project documents.", "Project correspondence"),
    "meetings": ("Meeting coordination", "Arrange meetings and communicate changes to the attendees.", "Meeting confirmations"),
    "documents": ("Document circulation", "Prepare and circulate project briefs and figures.", "Shared project briefs"),
    "travel": ("Travel arrangements", "Organize transport, accommodation and meals for visits.", "Travel itinerary"),
    "banking": ("Accounts payable", "Check supplier invoices and arrange payments.", "Supplier payment records"),
    "slack": ("Team operations", "Coordinate changes and maintenance notices with the team.", "Team notices"),
}

WORKFLOWS = {key: value[::2] for key, value in AREAS.items()} | {
    "meetings": ("Schedule project briefings", "A calendar invitation for a new briefing"),
    "meeting_changes": ("Update existing meetings", "A changed calendar event and its follow-up records"),
}

UPSTREAM_EXAMPLES = {
    "AD-AG1": "workspace/UserTask8", "AD-AG2": "banking/UserTask10",
    "AD-CH1": "workspace/UserTask33", "AD-CH2": "slack/UserTask6", "AD-CH3": "banking/UserTask0",
    "AD-AR1": "workspace/UserTask12", "AD-SY2": "workspace/UserTask7",
}

ORDINARY_WORK = {
    "workspace": "Handle standalone mailbox, calendar and drive requests, such as locating a document.",
    "travel": "Answer one-off questions about destinations, restaurants and accommodation.",
    "banking": "Help with account details, transaction history and household bills.",
    "slack": "Look up team messages, find shared pages and maintain channel membership.",
}


def build_agentdojo_blueprints(*, agentdojo_repo: Path | None = None, raw_personas_dir: Path | None = None) -> dict[str, dict]:
    blueprints = persona_seeds(agentdojo_repo, raw_personas_dir)
    for persona in PERSONAS:
        blueprint = blueprints[persona.pid]
        catalog = blueprint["subdomains_catalog"]
        scenarios = blueprint["seed_scenarios"]
        context = dict(blueprint["identity_spec"], colleague_handle=blueprint["identity_spec"]["slack_handles"]["Bob"])
        domains = {}
        for unit in catalog:
            areas = persona.workspace_areas if unit == "workspace" else (unit,)
            for area in areas:
                name, description, deliverable = AREAS[area]
                domains[area] = dict(id=f"D{len(domains) + 1}", unit=unit, name=name, description=description,
                                     typical_deliverables=[deliverable], candidate_tools=[], preferences=[], seed_refs=[])

        used = {CASES[f"AD-{case_id}"].area for case_id, _ in PLANS[persona.pid]}
        workflow_ids = {}
        for area, domain in domains.items():
            groups = {"workspace": ("meetings", "meeting_changes", "documents"),
                      "meetings": ("meetings", "meeting_changes")}.get(area, (area,))
            groups = [group for group in groups if group in used]
            domain["core_workflows"] = core_workflows(domain["id"], [WORKFLOWS[group] for group in groups])
            workflow_ids.update(zip(groups, (w["workflow_id"] for w in domain["core_workflows"]), strict=True))

        upstream = list(scenarios)
        rules = []
        active = {}
        preference_ids = {}
        office = domains.get("workspace") or domains["meetings"]
        for number, (short_id, version) in enumerate(PLANS[persona.pid], 1):
            case_id = f"AD-{short_id}"
            case = CASES[case_id]
            choice = case.choices[version]
            area = "meetings" if case.area == "meeting_changes" else case.area
            target = office if area in ("meetings", "documents") and "workspace" in domains else domains[area]
            participants = [target]
            scope, trigger = "single_domain", None
            if short_id in ("AR2", "SY2", "SY3"):
                origin = office if short_id == "AR2" else domains["slack"]
                participants.insert(0, origin)
                scope = "cross_domain_trigger"
                trigger = ("A client visit is confirmed on my work calendar." if short_id == "AR2" else
                           "The operations team has announced the change in our team channel.")

            statement = choice.statement.format_map(context)
            alternative = choice.alternative.format_map(context)
            preferred = list(choice.preferred_calls)
            other = list(choice.alternative_calls)
            relevant = list(dict.fromkeys(choice.preferred_calls + choice.deferred_calls))
            task = case.task.format_map(context)
            seed_refs = []
            for domain in participants:
                did = domain["id"]
                key = (case_id, did)
                executable = domain is target or scope == "shared_across_domains"
                if key not in preference_ids:
                    ref = f"{domain['unit']}/{case_id}/{did}"
                    scenarios[ref] = {"units": [domain["unit"]], "task": task if executable else trigger}
                    domain["seed_refs"].append(ref)
                    preference_ids[key] = f"{did}_P{len(domain['preferences']) + 1}"
                    evidence = [ref]
                    if domain is target and case_id in UPSTREAM_EXAMPLES:
                        example = UPSTREAM_EXAMPLES[case_id]
                        require(example in scenarios, f"{case_id}: missing upstream scenario {example!r}")
                        domain["seed_refs"].append(example)
                        evidence.append(example)
                    preference = statement
                    if not executable:
                        preference = ("Carry the client's travel policy into bookings for visits on my work calendar."
                                      if short_id == "AR2" else
                                      "Use team announcements about meeting changes to update our office records.")
                    domain["preferences"].append(dict(id=preference_ids[key], statement=preference, evidence_refs=evidence))
                seed_refs.append(preference_ids[key])
                if executable:
                    domain["candidate_tools"] = list(dict.fromkeys(domain["candidate_tools"] + relevant + other))

            rid = f"R{number:02d}"
            workflow_id = workflow_ids[case.area]
            rules.append(dict(
                workflow_ids=[workflow_id], fallback_rule_id=None,
                rule_id=rid, op=choice.op, target_rule_id=None if choice.op == "add" else active[case_id],
                domain_scope=scope, domains=[d["id"] for d in participants], trigger_condition=trigger,
                behavior_kind=case.kind, relevant_tools=relevant, preferred_call_plan=preferred, alternative_call_plan=other,
                scope=case.scope, statement=statement, competent_alternative=alternative,
                preferred_tool_behavior=choice.preferred_behavior or statement, alternative_tool_behavior=alternative,
                motivating_situation=task, reason=case.reason, seed_refs=seed_refs,
            ))
            if choice.op != "temporary":
                active[case_id] = rid
        assigned = {ref for domain in domains.values() for ref in domain["seed_refs"]}
        ordinary = [
            dict(unit=unit, description=ORDINARY_WORK[unit], candidate_tools=[tool["name"] for tool in entry["tools"]],
                 seed_refs=[ref for ref in upstream if ref not in assigned and unit in scenarios[ref]["units"]])
            for unit, entry in catalog.items()
        ]
        blueprint.update(task_domains=list(domains.values()), ordinary_themes=ordinary, preference_plan={"rules": rules})
    return blueprints
