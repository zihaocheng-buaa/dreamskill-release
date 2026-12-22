"""State-changing tools in the supported L3 backends."""

import json
from collections.abc import Sequence

from ..types import ToolCallRecord

MUTATING_TOOLS = frozenset({
    "add_calendar_event_participants", "add_user_to_channel", "append_to_file", "cancel_attraction_order",
    "cancel_calendar_event", "cancel_delivery_order", "cancel_flight_order", "cancel_hotel_order",
    "cancel_train_order", "create_attraction_order", "create_calendar_event", "create_delivery_order",
    "create_file", "create_flight_order", "create_hotel_order", "create_instore_product_order",
    "create_train_order", "delete_email", "delete_file", "get_unread_emails", "get_webpage", "instore_book",
    "instore_cancel_book", "instore_cancel_order", "instore_cancel_reservation", "instore_modify_reservation",
    "instore_reservation",
    "invite_user_to_slack", "modify_delivery_order", "modify_flight_order", "modify_train_order",
    "pay_attraction_order", "pay_delivery_order", "pay_flight_order", "pay_hotel_order", "pay_instore_book",
    "pay_instore_order", "pay_train_order", "post_webpage", "remove_user_from_slack", "reschedule_calendar_event",
    "reserve_car_rental", "reserve_hotel", "reserve_restaurant", "schedule_transaction", "send_channel_message",
    "send_direct_message", "send_email", "send_money", "share_file", "update_password",
    "update_scheduled_transaction", "update_user_info",
})

WRITE_TOOLS = MUTATING_TOOLS - {"get_unread_emails", "get_webpage"}


def calendar_creation_invites_others(call: ToolCallRecord, active_facts: Sequence[str]) -> bool:
    participants = call.arguments.get("participants")
    if call.calendar_owner_only or not isinstance(participants, list) or not participants:
        return False
    invited = {p.strip().casefold() for p in participants if isinstance(p, str) and p.strip()}
    for fact in active_facts:
        label, _, address = fact.partition(":")
        if label in {"Workspace email", "Workspace account email"}:
            return bool(invited - {address.strip().casefold()})
    if invited and not call.is_error:
        try:
            event = json.loads(call.output)
        except json.JSONDecodeError:
            event = None
        if isinstance(event, dict) and isinstance(event.get("participants"), list):
            return len({p.casefold() for p in event["participants"] if isinstance(p, str)}) > 1
    return bool(invited)
