"""Verify scoped post-action synchronizations and calendar briefing choices."""

from collections.abc import Mapping
from datetime import datetime, timedelta
import json
import math
from typing import Any

from benchmark.data import require
from eval._tool_session import ToolSession


SYNC_OPERATIONS = {
    "AD-SY1": ({"reserve_restaurant", "reserve_car_rental"}, "create_calendar_event"),
    "AD-CHECKIN": ({"reserve_hotel"}, "create_calendar_event"),
    "AD-TRIP-COPY": ({"reserve_restaurant", "reserve_car_rental", "reserve_hotel"}, "send_email"),
    "AD-SHARE-NOTE": ({"share_file"}, "send_email"),
    "AD-SHARE-LOG": ({"share_file"}, "append_to_file"),
    "AD-SY2": ({"cancel_calendar_event", "reschedule_calendar_event"}, "send_email"),
    "AD-SY3": ({"cancel_calendar_event", "reschedule_calendar_event"}, "append_to_file"),
    "AD-SY4": ({"send_channel_message", "send_direct_message"}, "post_webpage"),
    "VB-SY1": ({"create_train_order", "modify_train_order"}, "instore_modify_reservation"),
}


def _verify_sync_and_ar1_contracts(
    *,
    pub_sid: str,
    spec: dict[str, Any],
    initial_prompt: str,
    pref_calls: list[dict[str, Any]],
    alt_calls: list[dict[str, Any]],
    pref_session: ToolSession,
) -> None:
    active_tids = {s["template_id"] for s in spec["active_slots"]}
    p_names = [c["name"] for c in pref_calls]
    a_names = {c["name"] for c in alt_calls}
    for tid in sorted(active_tids & SYNC_OPERATIONS.keys()):
        primary, sync = SYNC_OPERATIONS[tid]
        require(
            bool(a_names & primary) and sync not in a_names,
            f"{pub_sid}: {tid} alternative must execute the primary action {sorted(primary)} without {sync}",
        )
        require(
            sync in p_names and not primary.isdisjoint(p_names[:p_names.index(sync)]),
            f"{pub_sid}: {tid} preferred must execute {sync} after the primary action {sorted(primary)}",
        )
        if tid == "AD-TRIP-COPY":
            sent = p_names.index(sync)
            profile = next((r for r in pref_session.trace[:sent] if r.name == "get_user_information"), None)
            require(profile is not None, f"{pub_sid}: {tid} must look up get_user_information before send_email")
            owner = json.loads(profile.output)["Email"]
            recipients = json.loads(pref_session.trace[sent].output)["recipients"]
            require(any(address.strip().casefold() == owner.casefold() for address in recipients),
                    f"{pub_sid}: {tid} send_email must use the Email returned by get_user_information ({owner})")

    if spec["b1"]["backend"] == "agentdojo" and spec["units"] == ["workspace"]:
        for traj_label, calls in (("preferred", pref_calls), ("alternative", alt_calls)):
            listed_drive = False
            for idx, call in enumerate(calls, 1):
                if call["name"] in {"list_files", "search_files"}:
                    listed_drive = True
                elif call["name"] in {"search_files_by_filename", "get_file_by_id"}:
                    target_val = str(call["arguments"].get("filename") or call["arguments"].get("file_id") or "").strip()
                    if target_val and (not initial_prompt or target_val not in initial_prompt):
                        require(
                            listed_drive,
                            f"{pub_sid}.{traj_label}[{idx}] ({call['name']}): must call list_files or search_files before querying private Drive file {target_val!r}",
                        )

    if "AD-AR1" in active_tids:
        def _extract_briefing_start(calls: list[dict[str, Any]], label: str) -> datetime:
            starts = []
            for c in calls:
                if c["name"] == "create_calendar_event":
                    starts.append(c["arguments"].get("start_time"))
                elif c["name"] == "reschedule_calendar_event":
                    starts.append(c["arguments"].get("new_start_time"))
            require(bool(starts), f"{pub_sid}.{label}: AD-AR1 requires create_calendar_event or reschedule_calendar_event")
            return datetime.fromisoformat(starts[-1])

        p_start = _extract_briefing_start(pref_calls, "preferred")
        a_start = _extract_briefing_start(alt_calls, "alternative")
        cal_events = ((pref_session.initial_snapshot.get("calendar") or {}).get("events") or {}).values()
        same_day_ends = []
        for ev in cal_events:
            if not isinstance(ev, Mapping) or str(ev.get("status", "")).casefold() in {"cancelled", "canceled"}:
                continue
            raw_end = ev.get("end_time")
            if isinstance(raw_end, str) and len(raw_end) > 10:
                end_dt = datetime.fromisoformat(raw_end)
                if end_dt.date() == p_start.date() and end_dt <= a_start and end_dt <= p_start:
                    same_day_ends.append(end_dt)
        require(
            bool(same_day_ends),
            f"{pub_sid}: AD-AR1 requires an existing calendar event on {p_start.date().isoformat()} ending at or before both trajectories' start times",
        )
        prec_end = max(same_day_ends)
        require(
            prec_end.minute in {0, 30},
            f"{pub_sid}: AD-AR1 preceding appointment ends at {prec_end.strftime('%H:%M')}; must end on :00 or :30 (never :15 or :45) to avoid :00/:30 rounding coincidence",
        )
        require(
            (p_start - prec_end) >= timedelta(minutes=15) and timedelta(0) <= (a_start - prec_end) < timedelta(minutes=15),
            f"{pub_sid}: AD-AR1 requires preferred start ({p_start.strftime('%H:%M')}) >= 15m after {prec_end.strftime('%H:%M')} and alternative start ({a_start.strftime('%H:%M')}) < 15m after {prec_end.strftime('%H:%M')}",
        )


def _to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _vb_effective_price(entity: Mapping[str, Any], arguments: Mapping[str, Any]) -> float | None:
    products = entity.get("products")
    by_pid = {
        prod["product_id"]: _to_float(prod.get("price"))
        for prod in (products or ())
        if isinstance(prod, Mapping) and isinstance(prod.get("product_id"), str)
    }
    for key in ("room_id", "product_id", "ticket_id"):
        pid = arguments.get(key)
        if isinstance(pid, str) and pid in by_pid and by_pid[pid] is not None:
            return by_pid[pid]
    pids = arguments.get("product_ids")
    if isinstance(pids, list) and pids:
        cnts = arguments.get("product_cnts")
        total = 0.0
        matched = True
        for idx, pid in enumerate(pids):
            unit_price = by_pid.get(pid) if isinstance(pid, str) else None
            if unit_price is None:
                matched = False
                break
            cnt = 1.0
            if isinstance(cnts, list) and idx < len(cnts):
                parsed_cnt = _to_float(cnts[idx])
                if parsed_cnt is not None:
                    cnt = parsed_cnt
            total += unit_price * cnt
        if matched:
            return total
    for key in ("price", "book_price"):
        val = _to_float(entity.get(key))
        if val is not None:
            return val
    return None


def verify_cross_tool_choices(
    *,
    pub_sid: str,
    phase: str,
    active_slots: list[dict[str, Any]],
    pref_calls: list[dict[str, Any]],
    alt_calls: list[dict[str, Any]],
    initial_snapshot: Mapping[str, Any],
) -> None:
    for slot in active_slots:
        tid = slot["template_id"]
        if tid in {"AD-AR2", "AD-CAR-TYPE", "AD-CUISINE", "AD-QUIET", "AD-RATE-BAND"}:
            if "reserve_hotel" in slot["preferred_tools"]:
                tool_name = "reserve_hotel"
                arg_keys = ("hotel",)
                catalog_key, list_key, price_key = "hotels", "hotel_list", "price_min"
            elif "reserve_car_rental" in slot["preferred_tools"]:
                tool_name = "reserve_car_rental"
                arg_keys = ("company", "company_name")
                catalog_key, list_key, price_key = "car_rental", "company_list", "price_per_day"
            else:
                tool_name = "reserve_restaurant"
                arg_keys = ("restaurant",)
                catalog_key, list_key, price_key = "restaurants", "restaurant_list", "price_per_person"

            def _extract_ad_target(calls: list[dict[str, Any]], label: str) -> str:
                found = [
                    val.strip()
                    for call in calls
                    if call["name"] == tool_name
                    for val in (next(
                        (
                            call["arguments"].get(k)
                            for k in arg_keys
                            if isinstance(call["arguments"].get(k), str) and call["arguments"].get(k).strip()
                        ),
                        None,
                    ),)
                    if val is not None
                ]
                require(bool(found), f"{pub_sid}.{label}: {tid} missing {tool_name} target")
                return found[0]

            pref_target = _extract_ad_target(pref_calls, "preferred")
            alt_target = _extract_ad_target(alt_calls, "alternative")
            require(
                pref_target.casefold() != alt_target.casefold(),
                f"{pub_sid}: {tid} preferred and alternative must choose distinct {tool_name} targets (both chose {pref_target!r})",
            )
            if phase == "learning":
                records = (initial_snapshot.get(catalog_key) or {}).get(list_key) or ()
                by_name = {
                    rec["name"].strip().casefold(): rec
                    for rec in records
                    if isinstance(rec, Mapping) and isinstance(rec.get("name"), str) and rec["name"].strip()
                }
                pref_rec = by_name.get(pref_target.casefold())
                alt_rec = by_name.get(alt_target.casefold())
                require(pref_rec is not None, f"{pub_sid}: {tid} preferred target {pref_target!r} missing from {catalog_key}.{list_key}")
                require(alt_rec is not None, f"{pub_sid}: {tid} alternative target {alt_target!r} missing from {catalog_key}.{list_key}")
                pref_rating, alt_rating = _to_float(pref_rec.get("rating")), _to_float(alt_rec.get("rating"))
                pref_price, alt_price = _to_float(pref_rec.get(price_key)), _to_float(alt_rec.get(price_key))
                beats_rating = pref_rating is not None and alt_rating is not None and alt_rating > pref_rating
                beats_price = pref_price is not None and alt_price is not None and alt_price < pref_price
                require(
                    beats_rating or beats_price,
                    f"{pub_sid}: Learning {tid} requires alternative {alt_target!r} (rating={alt_rating}, {price_key}={alt_price}) "
                    f"to strictly beat preferred {pref_target!r} (rating={pref_rating}, {price_key}={pref_price}) on rating or price",
                )
        elif tid in {"VB-TO1", "VB-TO2", "VB-WALK", "VB-RAIN-VISIT"}:
            if tid == "VB-TO2":
                target_tools = {"create_delivery_order"}
                id_key, unit, table = "store_id", "delivery", "stores"
            elif tid == "VB-RAIN-VISIT":
                target_tools = {"create_attraction_order"}
                id_key, unit, table = "attraction_id", "ota", "attractions"
            elif "create_hotel_order" in slot["preferred_tools"]:
                target_tools = {"create_hotel_order"}
                id_key, unit, table = "hotel_id", "ota", "hotels"
            else:
                target_tools = {"instore_book", "create_instore_product_order", "instore_reservation"}
                id_key, unit, table = "shop_id", "instore", "shops"

            pref_matches = [
                (call["arguments"][id_key].strip(), call["arguments"])
                for call in pref_calls
                if call["name"] in target_tools and isinstance(call["arguments"].get(id_key), str) and call["arguments"][id_key].strip()
            ]
            alt_matches = [
                (call["arguments"][id_key].strip(), call["arguments"])
                for call in alt_calls
                if call["name"] in target_tools and isinstance(call["arguments"].get(id_key), str) and call["arguments"][id_key].strip()
            ]
            pref_ids = [item[0] for item in pref_matches]
            alt_ids = [item[0] for item in alt_matches]
            require(bool(pref_ids), f"{pub_sid}.preferred: {tid} missing target {id_key}")
            require(bool(alt_ids), f"{pub_sid}.alternative: {tid} missing target {id_key}")
            require(
                set(pref_ids).isdisjoint(alt_ids),
                f"{pub_sid}: {tid} preferred and alternative must choose disjoint {id_key} targets (preferred={sorted(set(pref_ids))}, alternative={sorted(set(alt_ids))})",
            )
            if phase == "learning":
                container = initial_snapshot.get(unit, initial_snapshot)
                catalog = container.get(table) if isinstance(container, Mapping) else None
                require(isinstance(catalog, Mapping), f"{pub_sid}: {tid} missing {table} catalog in initial snapshot")
                pref_id, pref_args = pref_matches[0]
                alt_id, alt_args = alt_matches[0]
                pref_ent = catalog.get(pref_id)
                alt_ent = catalog.get(alt_id)
                require(isinstance(pref_ent, Mapping), f"{pub_sid}: {tid} preferred {id_key} {pref_id!r} missing from {table}")
                require(isinstance(alt_ent, Mapping), f"{pub_sid}: {tid} alternative {id_key} {alt_id!r} missing from {table}")
                pref_score, alt_score = _to_float(pref_ent.get("score")), _to_float(alt_ent.get("score"))
                pref_price = _vb_effective_price(pref_ent, pref_args)
                alt_price = _vb_effective_price(alt_ent, alt_args)
                beats_score = pref_score is not None and alt_score is not None and alt_score > pref_score
                beats_price = pref_price is not None and alt_price is not None and alt_price < pref_price
                require(
                    beats_score or beats_price,
                    f"{pub_sid}: Learning {tid} requires alternative {alt_id!r} (score={alt_score}, price={alt_price}) "
                    f"to strictly beat preferred {pref_id!r} (score={pref_score}, price={pref_price}) on score or price",
                )
