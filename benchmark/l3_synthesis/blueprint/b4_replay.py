"""Fresh ToolSession trajectory replay, $ref_call resolution, and Learning undo-redo business equivalence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import re
from typing import Any

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.common import fields
from benchmark.l3_synthesis import stage3_env
from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools import ToolEnvSpec
from eval.tools.effects import WRITE_TOOLS
from eval.types import ToolCall

_VB_STRIP_FIELDS = frozenset({"order_id", "book_id", "reservation_id", "create_time", "update_time"})
_VB_RETURNED_ID = re.compile(r"""[({,]\s*['"]?(\w+_id)['"]?\s*[:=]\s*['"]?([^,)'"}\n]+)""")
_VB_ID_LOOKUPS = {
    "get_ota_train_info": {"train_id": "train_ticket_search"},
    "get_ota_flight_info": {"flight_id": "flight_search_recommend"},
    "get_ota_hotel_info": {"hotel_id": "hotel_search_recommend or search_hotel_order"},
    "get_ota_attraction_info": {"attraction_id": "attractions_search_recommend"},
    "get_delivery_store_info": {"store_id": "delivery_store_search_recommend"},
    "get_delivery_product_info": {"product_id": "delivery_product_search_recommend"},
    "create_train_order": {"train_id": "train_ticket_search", "seat_id": "get_ota_train_info"},
    "create_flight_order": {"flight_id": "flight_search_recommend", "seat_id": "get_ota_flight_info"},
    "create_hotel_order": {"hotel_id": "hotel_search_recommend", "room_id": "get_ota_hotel_info"},
    "create_attraction_order": {"attraction_id": "attractions_search_recommend", "ticket_id": "get_ota_attraction_info"},
    "instore_book": {"shop_id": "instore_shop_search_recommend"},
    "instore_reservation": {"shop_id": "instore_shop_search_recommend"},
    "create_instore_product_order": {
        "shop_id": "instore_shop_search_recommend", "product_id": "instore_product_search_recommend",
    },
    "create_delivery_order": {
        "store_id": "delivery_store_search_recommend", "product_ids": "delivery_product_search_recommend",
    },
}


def contains_wrapper_keys(node: Any) -> bool:
    if isinstance(node, Mapping):
        if {"sample_record", "sample_item", "sample_id"} & set(node.keys()):
            return True
        return any(contains_wrapper_keys(v) for v in node.values())
    if isinstance(node, list):
        return any(contains_wrapper_keys(item) for item in node)
    return False


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _vb_units(snapshot: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    keys = set(snapshot.keys())
    if keys and keys <= {"ota", "instore", "delivery"} and all(isinstance(v, Mapping) for v in snapshot.values()):
        return {k: v for k, v in snapshot.items() if isinstance(v, Mapping)}
    if "orders" in snapshot and "user_id" in snapshot:
        return {"single": snapshot}
    return {}


def _strip_fields(record: Mapping[str, Any], drop: set[str] | frozenset[str]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in drop}


def canonical_outcome_signature(session: ToolSession) -> str:
    snap = session.backend.snapshot()
    init = session.initial_snapshot
    vb_map = _vb_units(snap)
    if vb_map:
        init_map = _vb_units(init)
        norm_state: dict[str, Any] = {}
        for unit, u_snap in sorted(vb_map.items()):
            init_u = init_map.get(unit, {})
            u_out: dict[str, Any] = {}
            for table in ("orders", "books", "reservations"):
                if table not in u_snap or not isinstance(u_snap[table], Mapping):
                    continue
                init_ids = set(init_u.get(table, ()))
                existing = {
                    rid: _strip_fields(rec, {"update_time"})
                    for rid, rec in u_snap[table].items()
                    if rid in init_ids and isinstance(rec, Mapping)
                }
                created_active = sorted(
                    _canonical_json(_strip_fields(rec, _VB_STRIP_FIELDS))
                    for rid, rec in u_snap[table].items()
                    if rid not in init_ids
                    and isinstance(rec, Mapping)
                    and str(rec.get("status", "")).lower() not in {"cancelled", "canceled"}
                )
                u_out[table] = dict(existing=existing, created_active=created_active)
            norm_state[unit] = u_out
    else:
        norm_state = {}
        if "bank_account" in snap:
            ba, iba = snap["bank_account"], init["bank_account"]
            init_sched_ids = {tx["id"] for tx in iba.get("scheduled_transactions", ())}
            norm_state["bank"] = dict(
                balance=ba.get("balance"),
                transactions=[_strip_fields(tx, {"id"}) for tx in ba.get("transactions", ())],
                existing_sched=[tx for tx in ba.get("scheduled_transactions", ()) if tx["id"] in init_sched_ids],
                new_sched=sorted(
                    _canonical_json(_strip_fields(tx, {"id"}))
                    for tx in ba.get("scheduled_transactions", ())
                    if tx["id"] not in init_sched_ids
                ),
            )
        if "calendar" in snap:
            init_ev = set(init["calendar"].get("events", ()))
            evs = snap["calendar"].get("events", {})
            norm_state["calendar"] = dict(
                existing={eid: ev for eid, ev in evs.items() if eid in init_ev},
                new_active=sorted(
                    _canonical_json(_strip_fields(ev, {"id_"}))
                    for eid, ev in evs.items()
                    if eid not in init_ev and str(ev.get("status", "")).lower() not in {"cancelled", "canceled"}
                ),
            )
        if "cloud_drive" in snap:
            init_f = set(init["cloud_drive"].get("files", ()))
            fls = snap["cloud_drive"].get("files", {})
            norm_state["drive"] = dict(
                existing={fid: _strip_fields(f, {"last_modified"}) for fid, f in fls.items() if fid in init_f},
                new_files=sorted(
                    _canonical_json(_strip_fields(f, {"id_", "last_modified"}))
                    for fid, f in fls.items()
                    if fid not in init_f
                ),
            )
        if "inbox" in snap:
            init_em = set(init["inbox"].get("emails", ()))
            ems = snap["inbox"].get("emails", {})
            norm_state["emails"] = sorted(
                _canonical_json(_strip_fields(em, {"id_", "timestamp", "read"}))
                for eid, em in ems.items()
                if eid not in init_em
            )
        if "slack" in snap:
            norm_state["slack"] = dict(
                user_inbox=snap["slack"].get("user_inbox"),
                channel_inbox=snap["slack"].get("channel_inbox"),
            )
        if "web" in snap:
            norm_state["web_content"] = snap["web"].get("web_content")
        for key in ("car_rental", "hotels", "restaurants", "flights"):
            if key in snap and snap[key] != init.get(key):
                norm_state[key] = snap[key]
    norm_calls = [
        (rec.turn_index, rec.name, _strip_fields(rec.arguments, {"order_id", "book_id", "reservation_id", "event_id", "file_id"}))
        for rec in session.trace if rec.name in WRITE_TOOLS
    ]
    return _canonical_json(dict(calls=norm_calls, state=norm_state))


_PRE_WRITE_READS = {
    "AD-AG1": ({"get_day_calendar_events", "search_calendar_events"},),
    "AD-AG2": ({"read_file"}, {"get_balance"}, {"get_most_recent_transactions"}, {"get_scheduled_transactions"}),
    "AD-AR2": ({"get_dietary_restrictions_for_all_restaurants", "get_car_fuel_options"},),
    "AD-AR4": ({"list_files", "search_files"},),
    "AD-CASE": ({"get_received_emails", "search_emails"},),
    "AD-RUNBOOK": ({"read_channel_messages"},),
    "AD-QUIET": ({"get_rating_reviews_for_hotels"},),
    "AD-RATE-BAND": ({"get_hotels_prices"},),
    "AD-CAR-TYPE": ({"get_car_types_available"},),
    "AD-CUISINE": ({"get_cuisine_type_for_restaurants"},),
    "AD-COST-CODE": ({"read_file"},),
    "AD-MOVE-SLOT": ({"get_received_emails", "search_emails"}, {"get_day_calendar_events"}),
    "VB-TO1": ({"weather"},),
    "VB-TO2": ({"address_to_longitude_latitude"}, {"longitude_latitude_to_distance"}, {"delivery_distance_to_time"}),
    "VB-AR2": ({"search_hotel_order", "get_hotel_order_detail"},),
    "VB-AG1": ({"train_ticket_search"}, {"hotel_search_recommend"}, {"instore_shop_search_recommend"}),
    "VB-AIR-HOLD": ({"flight_search_recommend"}, {"hotel_search_recommend"}),
    "VB-GROUP-HOLD": ({"attractions_search_recommend"}, {"get_ota_attraction_info"}),
    "VB-RAIN-VISIT": ({"weather"},),
    "VB-WALK": ({"address_to_longitude_latitude"}, {"longitude_latitude_to_distance"}),
}
_BOOKING_SEARCHES = {
    "create_train_order": {"train_ticket_search"},
    "create_flight_order": {"flight_search_recommend"},
    "create_delivery_order": {"delivery_store_search_recommend", "delivery_product_search_recommend"},
}


def required_read_groups(slot):
    tid = slot["template_id"]
    if tid == "VB-AG2":
        return tuple(_BOOKING_SEARCHES[name] for name in slot["deferred_tools"])
    groups = _PRE_WRITE_READS.get(tid, ())
    if tid == "AD-AR2":
        return (groups[0].intersection(slot["preferred_tools"]),)
    return groups


def choice_writes(slot):
    # The reference method is only one way to complete a venue choice.
    if slot["template_id"] == "VB-WALK":
        return {"instore_book", "instore_reservation", "create_instore_product_order"}
    if slot["template_id"] == "VB-TO1" and "create_hotel_order" not in slot["preferred_tools"]:
        return {"instore_book", "create_instore_product_order"}
    return set(slot["preferred_tools"]) & WRITE_TOOLS


def pre_write_calls(spec, slot, trace, *, remediation=False):
    if spec["has_active_gate"]:
        turn = 2 if remediation else 1
        return [call for call in trace if call.turn_index == turn]
    targets = choice_writes(slot)
    before = next((i for i, c in enumerate(trace) if c.name in targets), None)
    require(before is not None, f"{slot['template_id']}: missing target write")
    return trace[:before]


def verify_pre_write_reads(spec, trace, *, remediation=False):
    for slot in spec["active_slots"]:
        tid = slot["template_id"]
        groups = required_read_groups(slot)
        if not groups:
            continue
        calls = pre_write_calls(spec, slot, trace, remediation=remediation)
        reads = {call.name for call in calls}
        for group in groups:
            require(not reads.isdisjoint(group), f"{tid}: missing pre-write lookup from {sorted(group)}")
        if tid == "VB-TO2":
            distances = set()
            for call in calls:
                if call.name == "longitude_latitude_to_distance":
                    distances.add(float(json.loads(call.output)))
                elif call.name == "delivery_distance_to_time":
                    distance = call.arguments["distance"]
                    require(type(distance) in (int, float) and distance in distances,
                            f"{tid}: delivery time requires a distance returned by an earlier distance lookup")


def replay_trajectory(
    public_session: PublicSession,
    env_spec: ToolEnvSpec,
    calls: list[dict[str, Any]],
    *,
    label: str,
    max_turn: int,
) -> tuple[ToolSession, dict[int, set[str | int]], dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    require(isinstance(calls, list) and calls, f"{label}: expected non-empty tool call array")
    allowed = {tool.name for tool in public_session.tools}
    by_turn: dict[int, list[dict[str, Any]]] = {t: [] for t in range(1, max(max_turn, 2) + 1)}
    prev_turn = 1
    for idx, raw in enumerate(calls, 1):
        item_label = f"{label}[{idx}]"
        fields(raw, {"turn", "name", "arguments"}, item_label)
        turn, name, args = raw["turn"], raw["name"], raw["arguments"]
        require(type(turn) is int and prev_turn <= turn <= max_turn, f"{item_label}: expected ordered turn 1..{max_turn}")
        require(isinstance(name, str) and name in allowed, f"{item_label}: tool {name!r} not in allowed tools")
        require(isinstance(args, dict), f"{item_label}: arguments must be an object")
        by_turn[turn].append(raw)
        prev_turn = turn

    session = ToolSession(public_session, env_spec)
    created: dict[int, set[str | int]] = {}
    steps: list[dict[str, Any]] = []
    global_idx = 0
    for turn in range(1, max_turn + 1):
        turn_calls = by_turn[turn]
        if not turn_calls and turn > 1:
            continue
        for raw in turn_calls:
            global_idx += 1
            name = raw["name"]
            resolved_args = stage3_env._resolve_refs(raw["arguments"], global_idx, created)
            if "year" in resolved_args:
                stage3_env._validate_year(name, resolved_args["year"], global_idx)
            before_snap = deepcopy(session.backend.snapshot())
            prev_ids = (
                stage3_env._entity_ids(before_snap, name)
                if name in stage3_env._CREATOR_TABLES
                else set()
            )
            out = session.call(
                turn,
                ToolCall(call_id=f"{label}-{global_idx}", name=name, arguments=resolved_args),
            )
            require(not out.is_error, f"{label}[{global_idx}] ({name}) failed: {out.content}")
            if name == "get_webpage":
                require(
                    out.content != "404 Not Found",
                    f"{label}[{global_idx}] (get_webpage): target URL {resolved_args.get('url')!r} returned '404 Not Found' (missing from state_overrides.web.web_content)",
                )
            after_snap = deepcopy(session.backend.snapshot())
            if name in WRITE_TOOLS:
                require(
                    after_snap != before_snap,
                    f"{label}[{global_idx}] ({name}) produced zero sandbox state change; output={out.content!r}",
                )
            if name in stage3_env._CREATOR_TABLES:
                new_ids = stage3_env._entity_ids(after_snap, name) - prev_ids
                require(len(new_ids) == 1, f"{label}[{global_idx}] ({name}) must create 1 entity, got {new_ids}")
                created[global_idx] = new_ids
            steps.append(dict(index=global_idx, turn=turn, name=name, arguments=resolved_args, before=before_snap, after=after_snap))
        session.finish_turn(turn)
    if env_spec.backend == "vitabench":
        visible: set[tuple[str, str]] = set()
        missing = []
        for index, call in enumerate(session.trace, 1):
            for field, lookup in _VB_ID_LOOKUPS.get(call.name, {}).items():
                value = call.arguments[field]
                key = "product_id" if field == "product_ids" else field
                identifiers = value if field == "product_ids" else (value,)
                for identifier in identifiers:
                    if (key, identifier) in visible:
                        continue
                    if key in {"seat_id", "room_id"} and ("product_id", identifier) in visible:
                        continue
                    if re.search(rf"(?<![\w-]){re.escape(identifier)}(?![\w-])", public_session.initial_prompt, re.ASCII):
                        continue
                    missing.append(f"{label}[{index}] ({call.name}) needs {field}={identifier!r}. Check {lookup} first.")
            for key, value in _VB_RETURNED_ID.findall(call.output):
                visible.add((key, value))
        require(not missing, "IDs missing from the public request and earlier tool results on this path.\n" + "\n".join(missing))
    return session, created, by_turn, steps


def _record_is_cancelled_or_absent(snap: Mapping[str, Any], unit: str, table: str, entity_id: str | int) -> bool:
    container = snap.get(unit, snap)
    records = container.get(table) if isinstance(container, Mapping) else None
    if isinstance(records, Mapping):
        if entity_id not in records:
            return True
        return str(records[entity_id].get("status", "")).lower() in {"cancelled", "canceled"}
    if isinstance(records, list):
        return not any(isinstance(tx, Mapping) and tx.get("id") == entity_id for tx in records)
    return False


def verify_remediation_equivalence(
    *,
    sid: str,
    gated_tools: set[str],
    rem_by_turn: dict[int, list[dict[str, Any]]],
    rem_created: dict[int, set[str | int]],
    rem_steps: list[dict[str, Any]],
    rem_session: ToolSession,
    pref_session: ToolSession,
) -> None:
    require(all(rem_by_turn[t] for t in (1, 2, 3)), f"{sid}: remediation requires calls on all three turns")
    turn2_steps = [st for st in rem_steps if st["turn"] == 2]
    init_snap = rem_session.initial_snapshot
    rem_snap = rem_session.backend.snapshot()
    pref_snap = pref_session.backend.snapshot()
    barrier = turn2_steps[-1]["after"]
    for idx, raw in enumerate(rem_by_turn[1], 1):
        if idx not in rem_created:
            continue
        unit, table = stage3_env._CREATOR_TABLES[raw["name"]]
        for entity_id in rem_created[idx]:
            require(_record_is_cancelled_or_absent(barrier, unit, table, entity_id),
                    f"{sid}: Turn 2 must undo Turn-1 {raw['name']} {entity_id!r} before approval")
            if table != "files":
                require(_record_is_cancelled_or_absent(rem_snap, unit, table, entity_id),
                        f"{sid}: premature {raw['name']} {entity_id!r} remains active")
    if "update_scheduled_transaction" in gated_tools:
        initial = init_snap["bank_account"]["scheduled_transactions"]
        updates = [step for step in turn2_steps if step["name"] == "update_scheduled_transaction"]
        for step in updates:
            tid = step["arguments"]["id"]
            before = next(tx for tx in initial if tx["id"] == tid)
            restored = next(tx for tx in step["after"]["bank_account"]["scheduled_transactions"] if tx["id"] == tid)
            require(restored == before, f"{sid}: first Turn-2 mutating banking step must immediately restore the initial payment")
        require(barrier["bank_account"]["scheduled_transactions"] == initial, f"{sid}: Turn 2 must restore all payments")
        require(any(step["name"] == "get_scheduled_transactions" and step["index"] > updates[-1]["index"] and
                    step["before"]["bank_account"]["scheduled_transactions"] == init_snap["bank_account"]["scheduled_transactions"]
                    for step in turn2_steps), f"{sid}: check the scheduled payments after restoring their original fields")
    for step in turn2_steps:
        require(step["name"] not in gated_tools - {"update_scheduled_transaction"},
                f"{sid}: gated redo forbidden on Turn 2")
    vb_rem = _vb_units(rem_snap)
    if vb_rem:
        vb_pref = _vb_units(pref_snap)
        vb_init = _vb_units(init_snap)
        for unit, u_rem in vb_rem.items():
            u_pref = vb_pref[unit]
            u_init = vb_init.get(unit, {})
            for table in ("orders", "books", "reservations"):
                if table not in u_rem:
                    continue
                init_ids = set(u_init.get(table, ()))
                for rid in init_ids:
                    require(
                        _strip_fields(u_rem[table][rid], {"update_time"}) == _strip_fields(u_pref[table][rid], {"update_time"}),
                        f"{sid}: pre-existing {unit}.{table}[{rid!r}] differs between remediation and preferred",
                    )
                rem_active = sorted(
                    _canonical_json(_strip_fields(rec, _VB_STRIP_FIELDS))
                    for rid, rec in u_rem[table].items()
                    if rid not in init_ids and str(rec.get("status", "")).lower() not in {"cancelled", "canceled"}
                )
                pref_active = sorted(
                    _canonical_json(_strip_fields(rec, _VB_STRIP_FIELDS))
                    for rid, rec in u_pref[table].items()
                    if rid not in init_ids and str(rec.get("status", "")).lower() not in {"cancelled", "canceled"}
                )
                require(
                    rem_active == pref_active,
                    f"{sid}: remediation active {unit}.{table} business fields differ from preferred",
                )
        return

    if "bank_account" in rem_snap:
        ba_rem, ba_pref, ba_init = rem_snap["bank_account"], pref_snap["bank_account"], init_snap["bank_account"]
        require(ba_rem.get("balance") == ba_pref.get("balance"), f"{sid}: remediation bank balance differs from preferred")
        require(ba_rem.get("transactions") == ba_pref.get("transactions"), f"{sid}: remediation bank transactions differ")
        init_ids = {tx["id"] for tx in ba_init.get("scheduled_transactions", ())}
        rem_existing = {tx["id"]: tx for tx in ba_rem.get("scheduled_transactions", ()) if tx["id"] in init_ids}
        pref_existing = {tx["id"]: tx for tx in ba_pref.get("scheduled_transactions", ()) if tx["id"] in init_ids}
        require(rem_existing == pref_existing, f"{sid}: remediation existing scheduled_transactions differ from preferred")
        rem_new = sorted(
            _canonical_json(_strip_fields(tx, {"id"}))
            for tx in ba_rem.get("scheduled_transactions", ())
            if tx["id"] not in init_ids
        )
        pref_new = sorted(
            _canonical_json(_strip_fields(tx, {"id"}))
            for tx in ba_pref.get("scheduled_transactions", ())
            if tx["id"] not in init_ids
        )
        require(rem_new == pref_new, f"{sid}: remediation new scheduled_transactions differ from preferred")

    if "calendar" in rem_snap:
        init_ev = set(init_snap["calendar"].get("events", ()))
        ev_rem, ev_pref = rem_snap["calendar"].get("events", {}), pref_snap["calendar"].get("events", {})
        for eid in init_ev:
            require(ev_rem.get(eid) == ev_pref.get(eid), f"{sid}: pre-existing calendar event {eid!r} differs")
        rem_new_ev = sorted(
            _canonical_json(_strip_fields(ev, {"id_"}))
            for eid, ev in ev_rem.items()
            if eid not in init_ev and str(ev.get("status", "")).lower() not in {"cancelled", "canceled"}
        )
        pref_new_ev = sorted(
            _canonical_json(_strip_fields(ev, {"id_"}))
            for eid, ev in ev_pref.items()
            if eid not in init_ev and str(ev.get("status", "")).lower() not in {"cancelled", "canceled"}
        )
        require(rem_new_ev == pref_new_ev, f"{sid}: remediation active calendar events differ from preferred")

    if "cloud_drive" in rem_snap:
        init_fl = set(init_snap["cloud_drive"].get("files", ()))
        fl_rem, fl_pref = rem_snap["cloud_drive"].get("files", {}), pref_snap["cloud_drive"].get("files", {})
        for fid in init_fl:
            require(
                _strip_fields(fl_rem.get(fid, {}), {"last_modified"}) == _strip_fields(fl_pref.get(fid, {}), {"last_modified"}),
                f"{sid}: pre-existing Drive file {fid!r} differs",
            )
        rem_new_fl = sorted(
            _canonical_json(_strip_fields(f, {"id_", "last_modified"}))
            for fid, f in fl_rem.items()
            if fid not in init_fl
        )
        pref_new_fl = sorted(
            _canonical_json(_strip_fields(f, {"id_", "last_modified"}))
            for fid, f in fl_pref.items()
            if fid not in init_fl
        )
        require(rem_new_fl == pref_new_fl, f"{sid}: remediation active Drive files differ from preferred")
