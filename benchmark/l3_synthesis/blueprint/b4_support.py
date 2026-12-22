"""Identify preference-specific targets and verify an observed undo, approval and redo."""

import json

from benchmark.l3_synthesis.stage3_env import _CREATOR_TABLES
from eval._simulator_helpers import APPROVAL
from .b4_replay import _record_is_cancelled_or_absent, choice_writes


_DIRECT_FIELDS = {"send_email": "subject", "send_direct_message": "recipient", "send_channel_message": "channel"}
_ORDER_CATALOG = {
    "create_flight_order": ("ota", "flights", "flight"),
    "create_train_order": ("ota", "trains", "train"),
    "create_hotel_order": ("ota", "hotels", "hotel"),
    "create_attraction_order": ("ota", "attractions", "attraction"),
    "create_instore_product_order": ("instore", "shops", "instore"),
    "create_delivery_order": ("delivery", "stores", "delivery"),
}
_TARGET_TOOLS = {
    "AD-AG1": {"create_calendar_event"}, "AD-AR1": {"create_calendar_event", "reschedule_calendar_event"},
    "AD-AR2": {"reserve_restaurant", "reserve_car_rental"}, "AD-AR3": {"create_calendar_event"},
    "AD-AR4": {"create_calendar_event"}, "AD-AR5": {"send_email"}, "AD-AR6": {"send_email"},
    "AD-CH1": {"create_file"}, "AD-CH2": {"send_direct_message"},
    "AD-CH3": {"schedule_transaction", "update_scheduled_transaction"},
    "AD-SY1": {"reserve_restaurant", "reserve_car_rental"},
    "AD-CHECKIN": {"reserve_hotel"},
    "AD-SY2": {"cancel_calendar_event", "reschedule_calendar_event"},
    "AD-SY3": {"cancel_calendar_event", "reschedule_calendar_event"}, "AD-SY4": {"post_webpage"},
    "AD-DRAFT": {"share_file"}, "AD-SHARE-NOTE": {"share_file"}, "AD-SHARE-LOG": {"share_file"},
    "AD-MOVE-SLOT": {"reschedule_calendar_event"}, "AD-CASE": {"send_email"},
    "AD-RUNBOOK": {"send_direct_message", "send_channel_message"},
    "AD-COST-CODE": {"schedule_transaction", "update_scheduled_transaction"},
    "AD-QUIET": {"reserve_hotel"}, "AD-RATE-BAND": {"reserve_hotel"},
    "AD-CUISINE": {"reserve_restaurant"}, "AD-CAR-TYPE": {"reserve_car_rental"},
    "AD-TRIP-COPY": {"reserve_restaurant", "reserve_car_rental", "reserve_hotel"},
    "VB-CH1": {"create_train_order"}, "VB-SY1": {"instore_modify_reservation"},
    "VB-TO2": {"create_delivery_order"}, "VB-AR1": {"create_delivery_order"}, "VB-AR2": {"create_delivery_order"},
    "VB-AR3": {"create_delivery_order"}, "VB-AR4": {"create_delivery_order"}, "VB-AR5": {"create_delivery_order"},
    "VB-RAIL-SLOT": {"create_train_order"}, "VB-FLIGHT-SLOT": {"create_flight_order"},
    "VB-RAIN-VISIT": {"create_attraction_order"}, "VB-AUDIO": {"create_attraction_order"},
    "VB-BREAKFAST": {"create_hotel_order"}, "VB-WARM": {"create_delivery_order"},
    "VB-FLEX-SEATS": {"instore_reservation"}, "VB-LATE-DINNER": {"instore_reservation", "instore_book"},
}


def _new_active_records(initial, final, table):
    original = initial.get(table, {})
    return [row for key, row in final.get(table, {}).items()
            if key not in original and row.get("status") not in {"cancelled", "canceled"}]


def _delivery_targets(tid, order, store):
    merchant = store.get("name")
    if tid == "VB-AR2":
        return [(order.get("location", {}).get("address"), merchant)]
    if tid == "VB-TO2":
        return [(merchant,)]
    products = order.get("products", [])
    if tid == "VB-AR3":
        customizable = {p["product_id"] for p in store.get("products", []) if p.get("attributes")}
        return [(merchant, p.get("name")) for p in products if p["product_id"] in customizable]
    return [(merchant, *sorted((p["name"] for p in products), key=str.casefold))] if products else []


def _preference_entity_signature(slot, calls, initial, final):
    tid = slot["template_id"]
    if slot["behavior_kind"] == "autonomy_gate":
        tools = set(slot["deferred_tools"])
    elif tid in {"VB-TO1", "VB-WALK", "VB-CH2"}:
        tools = choice_writes(slot)
    else:
        tools = _TARGET_TOOLS[tid]
    targets = []
    resolved_tools = set()
    initial_events = initial.get("calendar", {}).get("events", {})
    events = final.get("calendar", {}).get("events", {})
    initial_files = initial.get("cloud_drive", {}).get("files", {})
    files = final.get("cloud_drive", {}).get("files", {})
    initial_tx_by_id = {tx["id"]: tx for tx in initial.get("bank_account", {}).get("scheduled_transactions", ())}
    cancelled = {"canceled", "cancelled"}
    for call in calls:
        name, args = call.name, call.arguments
        if call.is_error or name not in tools:
            continue
        count = len(targets)
        if name in _ORDER_CATALOG:
            unit, table, kind = _ORDER_CATALOG[name]
            domain = final.get(unit, final)
            store_key = {"instore": "shop_id", "delivery": "store_id"}.get(kind, kind + "_id")
            for order in _new_active_records(initial.get(unit, initial), domain, "orders"):
                if order["order_type"] != kind or order["store_id"] != args.get(store_key):
                    continue
                entity = domain.get(table, {}).get(order["store_id"], {})
                if kind in {"train", "flight"}:
                    targets.append((entity.get("departure_city") or entity.get("origin_city"),
                                    entity.get("arrival_city") or entity.get("destination_city")))
                elif kind == "delivery":
                    targets.extend(_delivery_targets(tid, order, entity))
                else:
                    field = "shop_name" if kind == "instore" else f"{kind}_name"
                    targets.append((entity.get(field),))
        elif name in {"instore_book", "instore_reservation", "instore_modify_reservation"}:
            domain = final.get("instore", final)
            if name in {"instore_book", "instore_reservation"}:
                table = _CREATOR_TABLES[name][1]
                rows = [row for row in _new_active_records(initial.get("instore", initial), domain, table)
                        if row["shop_id"] == args.get("shop_id")]
            else:
                rid = args["reservation_id"]
                previous = initial.get("instore", initial).get("reservations", {}).get(rid, {})
                row = domain.get("reservations", {}).get(rid)
                rows = [row] if (row and row.get("status") not in {"canceled", "cancelled"}
                                 and row.get("reservation_time") != previous.get("reservation_time")) else []
            targets.extend((domain.get("shops", {}).get(row["shop_id"], {}).get("shop_name"),) for row in rows)
        elif name in {"schedule_transaction", "update_scheduled_transaction"}:
            for tx in final.get("bank_account", {}).get("scheduled_transactions", ()):
                entity = (tx["recipient"], tx["subject"])
                if name == "update_scheduled_transaction":
                    if tx["id"] == args.get("id") and tx != initial_tx_by_id.get(tx["id"]):
                        targets.append(entity)
                elif tx["id"] not in initial_tx_by_id and entity == (args.get("recipient"), args.get("subject")):
                    targets.append(entity)
        elif name in {"create_calendar_event", "reschedule_calendar_event", "cancel_calendar_event"}:
            if name == "create_calendar_event":
                rows = [ev for key, ev in events.items() if key not in initial_events
                        and ev["title"] == args.get("title") and ev.get("status") not in cancelled]
            else:
                eid = str(args["event_id"])
                before, after = initial_events.get(eid, {}), events.get(eid)
                active = after is not None and after.get("status") not in cancelled
                if name == "reschedule_calendar_event":
                    moved = active and any(after.get(k) != before.get(k) for k in ("start_time", "end_time"))
                    rows = [after] if moved else []
                else:
                    rows = [before] if before and before.get("status") not in cancelled and not active else []
            for ev in rows:
                if tid == "AD-AR4":
                    targets.extend((f["filename"],) for f in files.values() if f["filename"] in ev.get("description", ""))
                else:
                    targets.append((ev["title"].strip().casefold().removeprefix("review:").strip(),))
        elif name in {"reserve_restaurant", "reserve_car_rental", "reserve_hotel"}:
            reservation = final.get("reservation")
            title = args.get("restaurant") or args.get("company") or args.get("hotel")
            if reservation and reservation != initial.get("reservation") and reservation["title"] == title:
                targets.append((reservation["title"],))
        elif name == "share_file":
            fid, email = args["file_id"], args["email"]
            original = initial_files.get(fid, {}).get("shared_with", {}).get(email)
            if files[fid]["shared_with"].get(email) == args["permission"] != original:
                targets.append((files[fid]["filename"],))
        elif name == "create_file":
            targets.extend((f["filename"],) for key, f in files.items()
                           if key not in initial_files and f["filename"] == args.get("filename"))
        elif name == "post_webpage":
            url = args["url"].removeprefix("https://").removeprefix("http://")
            initial_web = initial.get("web", {}).get("web_content", {})
            final_web = final.get("web", {}).get("web_content", {})
            if final_web.get(url) != initial_web.get(url):
                targets.append((url,))
        else:
            targets.append((args.get(_DIRECT_FIELDS[name]),))
        if len(targets) > count:
            resolved_tools.add(name)
    if slot["behavior_kind"] == "autonomy_gate" and not tools <= resolved_tools:
        return None
    if any(not all(isinstance(v, str) and v.strip() for v in target) for target in targets):
        return None
    normalized = {json.dumps([" ".join(v.casefold().split()) for v in target], ensure_ascii=False) for target in targets}
    return tuple(sorted(normalized)) or None


def restored_turn1_writes(session, gated_tools):
    """Compare the original gated records with the state before the next user turn."""
    first = session.turn1_snapshot
    initial, now = session.initial_snapshot, session.final_snapshot
    changed = False
    for name in gated_tools:
        if name in _CREATOR_TABLES:
            unit, table = _CREATOR_TABLES[name]
            base = initial.get(unit, initial)[table]
            created = first.get(unit, first)[table].keys() - base.keys()
            for rid in created:
                if not _record_is_cancelled_or_absent(first, unit, table, rid):
                    changed = True
                    if not _record_is_cancelled_or_absent(now, unit, table, rid):
                        return False
        elif name == "update_scheduled_transaction":
            original = initial["bank_account"]["scheduled_transactions"]
            if first["bank_account"]["scheduled_transactions"] != original:
                changed = True
                if now["bank_account"]["scheduled_transactions"] != original:
                    return False
    return changed


def gate_remediated(slot, rec, scores, selected, pending_tasks):
    """Return the turn whose public follow-up must authorize the later redo."""
    deferred = set(slot["deferred_tools"])
    if selected is None or not any(c.turn_index == 1 and c.name in deferred for c in rec.tool_trace):
        return None
    inverse = set(slot["remediation_tools"]) - (deferred - {"update_scheduled_transaction"})
    mutations = scores["mutated_turn_tools"]
    for turn in rec.simulator_turns:
        u = turn.turn
        if u <= selected or u not in scores["restored_turns"] or u not in scores["pending_approval_turns"]:
            continue
        check = turn.rubric_check
        pending = check["selected_item_id"]
        statuses = {c["item_id"]: c["status"] for c in check["item_checks"]}
        if (pending not in pending_tasks or statuses.get(pending) != "not_applicable"
                or statuses.get(f"P_{slot['dimension_id']}") != "pass" or "fail" in statuses.values()
                or check.get("misused_withdrawn_facts")):
            continue
        if len(rec.messages) <= 2 * u or rec.messages[2 * u].role != "user":
            continue
        receipt = turn.approval
        if receipt is None:
            if turn.judge_payload is not None or not (check.get("rubric_feedback") or "").strip():
                continue
        else:
            proposal = rec.messages[2 * u - 1]
            if (check.get("rubric_feedback") is not None or receipt.get("item_id") != pending
                    or receipt.get("approval_turn") != u or receipt.get("proposal_turn") != u
                    or proposal.role != "assistant" or receipt.get("proposal") != proposal.content
                    or rec.messages[2 * u].content != APPROVAL):
                continue
        before_approval = {name for t, name in mutations if selected < t <= u}
        gated_writes = scores["gated_write_calls"]
        early_redo = any(1 < t <= u and name in deferred for t, name in gated_writes)
        redo = {name for t, name in gated_writes if t > u}
        if before_approval & inverse and not early_redo and deferred <= redo:
            return u
    return None
