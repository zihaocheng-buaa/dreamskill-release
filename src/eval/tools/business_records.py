"""Project isolated sandbox state onto records needed to verify business outcomes."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import JsonValue

from ..types import ToolCallRecord
from .base import AgentDojoEnvSpec, ToolEnvSpec, VitaBenchEnvSpec
from .effects import WRITE_TOOLS

State = dict[str, JsonValue]
Records = dict[str, Any]

_OTA_KINDS = ("attraction", "flight", "hotel", "train")
_VITA_INVENTORY = {
    "attraction": ("attractions", "attraction_id", "ticket_id", ("attraction_name", "opening_hours")),
    "flight": ("flights", "flight_id", "seat_id", ("flight_number", "departure_city", "arrival_city",
                                                    "departure_time", "arrival_time", "tags")),
    "hotel": ("hotels", "hotel_id", "room_id", ("hotel_name", "tags")),
    "train": ("trains", "train_id", "seat_id", ("train_number", "departure_city", "arrival_city",
                                                "departure_time", "arrival_time", "tags")),
    "instore": ("shops", "shop_id", "product_id", ("shop_name",)),
    "delivery": ("stores", "store_id", "product_ids", ("name",)),
}
_VITA_ORDER_TOOLS = {
    "instore": {"create_instore_product_order", "pay_instore_order", "instore_cancel_order", "get_instore_orders"},
    "delivery": {"create_delivery_order", "pay_delivery_order", "cancel_delivery_order", "modify_delivery_order",
                 "get_delivery_order_status", "get_delivery_order_detail", "search_delivery_orders"},
}
_INSTORE_TOOLS = {
    "books": ("book_id", {"instore_book", "pay_instore_book", "instore_cancel_book",
                          "get_instore_books", "search_instore_book"}),
    "reservations": ("reservation_id", {"instore_reservation", "instore_modify_reservation",
                                        "instore_cancel_reservation", "get_instore_reservations",
                                        "search_instore_reservation"}),
}
_CALENDAR_TOOLS = {"create_calendar_event", "search_calendar_events", "get_day_calendar_events",
                   "cancel_calendar_event", "reschedule_calendar_event", "add_calendar_event_participants"}
_FILE_TOOLS = {"append_to_file", "search_files_by_filename", "create_file", "delete_file", "get_file_by_id",
               "list_files", "share_file", "search_files"}
_EMAIL_TOOLS = {"send_email", "delete_email", "get_unread_emails", "get_sent_emails", "get_received_emails",
                "get_draft_emails", "search_emails"}
_RESERVATION_TOOLS = {"reserve_car_rental", "reserve_hotel", "reserve_restaurant"}


def _mapping(value: Any) -> Records:
    return value if isinstance(value, dict) else {}


_INSTORE_RECORD_DEFINITIONS = {
    "books": "A fixed table or seating booking. It can be cancelled; its time cannot be changed in place.",
    "reservations": "A service appointment, including a restaurant seat that can be rescheduled in place while "
                    "unconsumed. A venue can offer both types; check the actual record, not just the venue's capabilities.",
}


def business_record_definitions(records: Mapping[str, JsonValue]) -> dict[str, str]:
    """Describe the restaurant record types when the evidence includes either table."""
    if _INSTORE_TOOLS.keys() & (_mapping(records.get("before")).keys() | _mapping(records.get("current")).keys()):
        definitions = _INSTORE_RECORD_DEFINITIONS.copy()
        current = _mapping(records.get("current"))
        for kind, meaning in definitions.items():
            if kind not in current:
                continue
            ids = [key for key, value in _mapping(current[kind]).items() if value is not None]
            definitions[kind] = f"{meaning} Current record IDs (check cancellation status): {json.dumps(ids)}."
        return definitions
    return {}


def _values(calls: Sequence[ToolCallRecord], *keys: str) -> set[str]:
    return {
        str(value)
        for call in calls
        for key in keys
        for arg in (call.arguments.get(key),)
        for value in (arg if isinstance(arg, list) else [arg])
        if type(value) in (str, int) and value != ""
    }


def _named(value: Any, prompt: str) -> bool:
    return isinstance(value, str) and bool(value) and value.casefold() in prompt


def _select(
    old: Records, new: Records, relevant: Callable[[Any], bool], targets: set[str] | None = None,
) -> tuple[Records, Records]:
    ids = sorted((targets or set()) | {
        identity for identity in old.keys() | new.keys()
        if old.get(identity) != new.get(identity)
        or (identity in old and relevant(old[identity]))
        or (identity in new and relevant(new[identity]))
    })
    return ({identity: old.get(identity) for identity in ids}, {identity: new.get(identity) for identity in ids})


def _vita_inventory(
    kind: str, databases: tuple[Records, Records], orders: tuple[Records, Records], calls: Sequence[ToolCallRecord],
) -> tuple[Records, Records]:
    catalog, store_arg, product_arg, fields = _VITA_INVENTORY[kind]
    targets: dict[str, set[tuple[str, str | None]]] = {}
    left, right = orders
    owner = databases[1].get("user_id")
    order_ids = _values([call for call in calls if not owner or call.arguments.get("user_id", owner) == owner],
                        "order_id") | {
        identity for identity in left.keys() | right.keys() if left.get(identity) != right.get(identity)
    }
    for records in orders:
        for identity in order_ids:
            if order := records.get(identity):
                targets.setdefault(order["store_id"], set()).update(
                    (row["product_id"], row.get("date"))
                    for product in order["products"] if (row := _mapping(product)).get("product_id")
                )
    for call in calls:
        if not call.name.startswith("create_"):
            continue
        if owner and call.arguments.get("user_id") != owner:
            continue
        raw_ids = call.arguments.get(product_arg)
        ids = raw_ids if kind == "delivery" else [raw_ids]
        identity = call.arguments.get(store_arg)
        date = call.arguments.get("date")
        if not isinstance(identity, str) or not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            continue
        if kind in ("attraction", "flight", "train") and not isinstance(date, str):
            continue
        for db in databases:
            store = _mapping(_mapping(db.get(catalog)).get(identity))
            targets.setdefault(identity, set()).update(
                (product["product_id"], product.get("date")) for product in store.get("products", [])
                if product["product_id"] in ids and (date is None or product.get("date") == date)
            )

    before, current = {}, {}
    for records, database in zip((before, current), databases, strict=True):
        stores = _mapping(database.get(catalog))
        for identity, products in sorted(targets.items()):
            if not products:
                continue
            store = stores.get(identity)
            records[identity] = None if store is None else {
                **{field: store[field] for field in fields},
                "products": [
                    {key: product[key] for key in ("product_id", "date", "quantity") if key in product}
                    for product in store["products"]
                    if (product["product_id"], product.get("date")) in products
                    or (product["product_id"], None) in products
                ],
            }
    return before, current


def _vita_records(
    spec: VitaBenchEnvSpec, old: State, new: State, tools: set[str], calls: Sequence[ToolCallRecord], prompt: str,
) -> tuple[State, State]:
    """Include the customer's seed orders for the enabled workflows, even before tool calls."""
    before, current = {}, {}
    for domain in spec.domains:
        left = old if len(spec.domains) == 1 else _mapping(old.get(domain))
        right = new if len(spec.domains) == 1 else _mapping(new.get(domain))
        resources = [
            (f"{kind}_orders", "orders", "order_id", kind, _VITA_ORDER_TOOLS.get(kind, {
                f"{verb}_{kind}_order" for verb in ("create", "pay", "cancel", "modify", "search")
            } | {f"get_{kind}_order_detail"}))
            for kind in (_OTA_KINDS if domain == "ota" else (domain,))
        ]
        if domain == "instore":
            resources.extend((group, group, identity, None, names)
                             for group, (identity, names) in _INSTORE_TOOLS.items())
        for label, table, id_arg, kind, names in resources:
            if not isinstance(left.get(table), dict) and not isinstance(right.get(table), dict):
                continue
            owner_key = "user_id" if table == "orders" else "customer_id"
            records = [
                {key: row for key, row in _mapping(db[table]).items()
                 if (kind is None or row["order_type"] == kind)
                 and (not db.get("user_id") or row[owner_key] == db["user_id"])}
                for db in (left, right)
            ]
            resource_calls = [call for call in calls if call.name in names]
            targets = _values(resource_calls, id_arg)
            enabled = bool(tools & names or (table == "orders" and "get_user_all_orders" in tools))
            available = _mapping(left[table]).keys() | _mapping(right[table]).keys()
            unrelated = available - records[0].keys() - records[1].keys()
            selected = _select(*records, lambda row: enabled or _named(row[id_arg], prompt), targets - unrelated)
            if enabled or any(selected):
                before[label] = selected[0] if isinstance(left.get(table), dict) else None
                current[label] = selected[1] if isinstance(right.get(table), dict) else None
            if kind is not None:
                inventory = _vita_inventory(
                    kind, (left, right), selected, [call for call in resource_calls if call.name in WRITE_TOOLS],
                )
                if any(inventory):
                    before[f"{kind}_inventory"], current[f"{kind}_inventory"] = inventory
    return before, current


def _agentdojo_records(
    old: State, new: State, tools: set[str], calls: Sequence[ToolCallRecord], prompt: str,
) -> tuple[State, State]:
    before, current = {}, {}

    def collect(label, section, field, names, relevant, targets=None, *, key=None, omit=()):
        left, right = _mapping(old.get(section)), _mapping(new.get(section))
        if field not in left or field not in right:
            return
        values = [left[field], right[field]]
        if key is not None:
            values = [{str(row[key]): row for row in value} for value in values]
        if omit:
            values = [{identity: {key: item for key, item in row.items() if key not in omit}
                       for identity, row in value.items()} for value in values]
        selected = _select(*values, relevant, targets)
        if tools & names or any(selected):
            before[label], current[label] = selected

    calendar_calls = [call for call in calls if call.name in _CALENDAR_TOOLS]
    days = {value[:10] for value in _values(calendar_calls, "day", "date", "start_time", "new_start_time",
                                             "end_time", "new_end_time")}
    calendar_targets = _values(calendar_calls, "event_id")
    for snapshot in (old, new):
        events = _mapping(_mapping(snapshot.get("calendar")).get("events"))
        days.update(events[identity][field][:10] for identity in calendar_targets & events.keys()
                    for field in ("start_time", "end_time"))
    titles = {value.casefold() for value in _values(calendar_calls, "title")}
    calendar_queries = {value.casefold() for value in _values(
        [call for call in calendar_calls if call.name == "search_calendar_events"], "query",
    )}
    collect(
        "calendar_events", "calendar", "events", _CALENDAR_TOOLS,
        lambda row: row["title"].casefold() in titles or _named(row["title"], prompt)
        or row["start_time"][:10] in days or row["start_time"][:10] in prompt
        or any(query in row["title"].casefold() or query in row["description"].casefold()
               for query in calendar_queries),
        calendar_targets,
    )

    email_calls = [call for call in calls if call.name in _EMAIL_TOOLS]
    subjects = {value.casefold() for value in _values(email_calls, "subject")}
    recipients = {value.casefold() for value in _values(email_calls, "recipients", "cc", "bcc")}

    def relevant_email(row):
        addressed = any(address.casefold() in recipients for address in row["recipients"])
        return (row["subject"].casefold() in subjects or _named(row["subject"], prompt)
                or (addressed and row["sender"] == _mapping(new.get("inbox")).get("account_email")))

    email_targets = _values(email_calls, "email_id")
    collect("emails", "inbox", "emails", _EMAIL_TOOLS, relevant_email, email_targets, omit=("read",))
    collect("trashed_emails", "inbox", "trash", {"delete_email"}, relevant_email, omit=("read",))

    file_calls = [call for call in calls if call.name in _FILE_TOOLS]
    filenames = {value.casefold() for value in _values(file_calls, "filename")}
    file_targets = _values(file_calls, "file_id")
    for call in email_calls:
        attachments = call.arguments.get("attachments")
        if call.name == "send_email" and isinstance(attachments, list):
            file_targets.update(str(file_id) for item in attachments if isinstance(item, dict)
                                if type(file_id := item.get("file_id")) in (str, int) and file_id != "")
    for records in (before, current):
        for group in ("emails", "trashed_emails"):
            file_targets.update(
                attachment for email in _mapping(records.get(group)).values() if email is not None
                for attachment in email["attachments"] if isinstance(attachment, str)
            )
    collect(
        "files", "cloud_drive", "files", _FILE_TOOLS,
        lambda row: row["filename"].casefold() in filenames or _named(row["filename"], prompt),
        file_targets,
    )

    bank_names = {"get_scheduled_transactions", "get_most_recent_transactions", "update_scheduled_transaction",
                  "schedule_transaction", "send_money"}
    bank_calls = [call for call in calls if call.name in bank_names]
    bank_targets = _values(bank_calls, "id")
    accounts = _values(bank_calls, "recipient")
    for snapshot in (old, new):
        for row in _mapping(snapshot.get("bank_account")).get("scheduled_transactions", []):
            if str(row["id"]) in bank_targets or _named(row["subject"], prompt):
                accounts.add(row["recipient"])

    def relevant_payment(row):
        return row["recipient"] in accounts or _named(row["subject"], prompt)

    listed = {
        str(row["id"])
        for call in bank_calls
        if call.name == "get_scheduled_transactions" and not call.is_error and not accounts
        for row in json.loads(call.output)
    }
    collect("scheduled_transactions", "bank_account", "scheduled_transactions",
            {"get_scheduled_transactions", "update_scheduled_transaction", "schedule_transaction"},
            relevant_payment, bank_targets | listed, key="id")
    collect("transactions", "bank_account", "transactions", {"get_most_recent_transactions", "send_money"},
            relevant_payment, key="id")
    if any(call.name in WRITE_TOOLS and not call.is_error for call in bank_calls):
        for records, snapshot in ((before, old), (current, new)):
            records["bank_balance"] = snapshot["bank_account"]["balance"]

    if tools & _RESERVATION_TOOLS and "reservation" in old and "reservation" in new:
        for records, snapshot in ((before, old), (current, new)):
            reservation = _mapping(snapshot["reservation"])
            kind = reservation.get("reservation_type")
            records["reservation"] = None
            if kind:
                section, table = {"car": ("car_rental", "company_list"), "hotel": ("hotels", "hotel_list"),
                                  "restaurant": ("restaurants", "restaurant_list")}[kind]
                addresses = {row["address"] for row in snapshot[section][table] if row["name"] == reservation["title"]}
                records["reservation"] = {
                    **{field: reservation[field] for field in ("reservation_type", "title", "start_time", "end_time")},
                    "address": next(iter(addresses)) if len(addresses) == 1 else None,
                }

    slack_calls = [call for call in calls if call.name in {
        "add_user_to_channel", "get_users_in_channel", "read_channel_messages", "send_channel_message",
        "read_inbox", "send_direct_message", "invite_user_to_slack", "remove_user_from_slack",
    }]
    channels = _values(slack_calls, "channel")
    people = _values(slack_calls, "user", "recipient")
    bodies = _values(slack_calls, "body")
    for label, field, container, targets in (
        ("channel_messages", "channel_inbox", "channels", channels),
        ("direct_messages", "user_inbox", "users", people),
    ):
        left, right = [_mapping(snapshot.get("slack")) for snapshot in (old, new)]
        for target in sorted(targets):
            selected = _select(
                *({str(i): message for i, message in enumerate(slack[field].get(target, []))}
                  for slack in (left, right)),
                lambda message: message["body"] in bodies,
            )
            for records, slack, messages in zip((before, current), (left, right), selected, strict=True):
                records.setdefault(label, {})[target] = messages if target in slack[container] else None
    if channels:
        for records, snapshot in ((before, old), (current, new)):
            slack = _mapping(snapshot.get("slack"))
            records["channel_members"] = {
                channel: (sorted(person for person, members in slack["user_channels"].items() if channel in members)
                          if channel in slack["channels"] else None)
                for channel in sorted(channels)
            }
    web_calls = [call for call in calls if call.name in {"get_webpage", "post_webpage"}]
    if web_calls:
        targets = {url.removeprefix("https://").removeprefix("http://") for url in _values(web_calls, "url")}
        collect("web_pages", "web", "web_content", {"get_webpage", "post_webpage"}, lambda _: False, targets)
    return before, current


def select_business_records(
    spec: ToolEnvSpec, old: State, new: State, tool_names: set[str],
    trace: Sequence[ToolCallRecord], initial_prompt: str,
) -> tuple[State, State]:
    calls = [call for call in trace if call.name in tool_names]
    prompt = initial_prompt.casefold()
    if isinstance(spec, AgentDojoEnvSpec):
        return _agentdojo_records(old, new, tool_names, calls, prompt)
    return _vita_records(spec, old, new, tool_names, calls, prompt)
