"""Deterministic future-window date checks and backend override schema guards for Stage B4."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta
import re
from typing import Any

from benchmark.data import require
from eval._tool_session import ToolSession
from .b4_action_checks import _verify_sync_and_ar1_contracts
from .b4_vita_checks import verify_vita_choices

_DAVID_RE = re.compile(r"(?<![A-Za-z])david(?![A-Za-z])", re.I)

_TOOL_DATE_ARGS: dict[str, tuple[str, ...]] = {
    "create_calendar_event": ("start_time", "end_time"),
    "reschedule_calendar_event": ("new_start_time", "new_end_time"),
    "schedule_transaction": ("date",),
    "update_scheduled_transaction": ("date",),
    "reserve_hotel": ("start_day", "end_day"),
    "reserve_restaurant": ("start_time",),
    "reserve_car_rental": ("start_time", "end_time"),
    "create_train_order": ("date",),
    "create_flight_order": ("date",),
    "create_attraction_order": ("date",),
    "modify_train_order": ("new_date",),
    "modify_flight_order": ("new_date",),
    "instore_book": ("time",),
    "instore_reservation": ("time",),
    "instore_modify_reservation": ("time",),
    "create_delivery_order": ("dispatch_time",),
}


def _check_no_david(node: Any, label: str) -> None:
    if isinstance(node, str):
        require(not _DAVID_RE.search(node), f"{label}: sandbox state contains forbidden 'David' token: {node!r}")
    elif isinstance(node, Mapping):
        for k, v in node.items():
            if isinstance(k, str):
                _check_no_david(k, label)
            _check_no_david(v, label)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _check_no_david(item, label)


def _check_initial_history_timestamps(snap: Mapping[str, Any], clock_dt: datetime, label: str) -> None:
    for store, table, key in (("inbox", "emails", "timestamp"), ("cloud_drive", "files", "last_modified")):
        if store in snap:
            for idx, row in snap[store][table].items():
                timestamp = datetime.fromisoformat(row[key])
                require(timestamp <= clock_dt, f"{label}.{store}.{table}[{idx}]: {key} {timestamp} lies after scenario_clock {clock_dt}")


def _parse_action_date(raw: Any, label: str) -> tuple[date, datetime | None]:
    require(isinstance(raw, str) and raw.strip(), f"{label}: expected non-empty date/time string, got {raw!r}")
    txt = raw.strip()
    if len(txt) == 10:
        d = date.fromisoformat(txt)
        return d, None
    dt = datetime.fromisoformat(txt)
    return dt.date(), dt


def _check_in_window(raw: Any, clock_dt: datetime, max_days: int, label: str) -> None:
    d, dt = _parse_action_date(raw, label)
    min_d = clock_dt.date()
    max_d = min_d + timedelta(days=max_days)
    require(
        min_d <= d <= max_d,
        f"{label}: target date {raw!r} falls outside [{min_d.isoformat()}, {max_d.isoformat()}] (scenario_clock={clock_dt})",
    )
    if dt is not None and d == min_d:
        require(dt >= clock_dt, f"{label}: same-day timestamp {raw!r} precedes scenario_clock {clock_dt}")


def verify_vb_ch1_deliverable(pub_sid: str, preferred: ToolSession, alternative: ToolSession) -> None:
    def train_orders(snapshot):
        orders = snapshot.get("ota", snapshot)["orders"]
        return {key: order for key, order in orders.items() if order["order_type"] == "train"}

    label = f"{pub_sid}: VB-CH1"
    actions = {"cancel_train_order", "create_train_order", "modify_train_order"}
    primary = [call for call in preferred.trace if call.name in actions]
    other = [call for call in alternative.trace if call.name in actions]
    require([call.name for call in primary] == ["cancel_train_order", "create_train_order"],
            f"{label} preferred must cancel and recreate the train order")
    require([call.name for call in other] == ["modify_train_order"],
            f"{label} alternative must modify the original train order")
    original = train_orders(preferred.initial_snapshot)
    target = primary[0].arguments["order_id"]
    require(target == other[0].arguments["order_id"] and target in original,
            f"{label} both paths must change the same existing order")
    before = original[target]
    ticket, = before["products"]
    require(round(before["total_price"], 2) == round(ticket["price"] * ticket["quantity"], 2),
            f"{label} the original total_price must equal the ticket price times quantity")
    replaced = train_orders(preferred.backend.snapshot())
    modified = train_orders(alternative.backend.snapshot())
    new = replaced.keys() - original.keys()
    require(len(new) == 1 and modified.keys() == original.keys() and replaced[target]["status"] == "cancelled",
            f"{label} expected one replacement and one in-place change")
    require(all(replaced.get(k) == modified.get(k) == row for k, row in original.items() if k != target),
            f"{label} leave unrelated train orders unchanged")
    replacement = replaced[new.pop()]
    require(replacement["status"] == modified[target]["status"] == "unpaid",
            f"{label} both changed orders must end unpaid (seed new_price > old_price)")
    booked, = replacement["products"]
    moved, = modified[target]["products"]
    require(booked["date"] == moved["date"] and booked["quantity"] == moved["quantity"] == ticket["quantity"],
            f"{label} both paths must keep the passenger count and book the same new date")


def verify_calendar_nonoverlap(session: ToolSession, label: str) -> None:
    if not any(r.name in {"create_calendar_event", "reschedule_calendar_event"} for r in session.trace):
        return
    initial = session.initial_snapshot["calendar"]["events"]
    events = session.backend.snapshot()["calendar"]["events"]
    changed = events.keys() - initial.keys()
    changed.update(r.arguments["event_id"] for r in session.trace if r.name == "reschedule_calendar_event")
    active = {eid: (datetime.fromisoformat(ev["start_time"]), datetime.fromisoformat(ev["end_time"]))
              for eid, ev in events.items() if ev.get("status") not in {"cancelled", "canceled"}}
    for eid in active.keys() & changed:
        start, end = active[eid]
        for other_id, (left, right) in active.items():
            if other_id != eid:
                require(start >= right or left >= end, f"{label}: calendar event {eid} overlaps active event {other_id}")


def verify_action_dates(spec, session: ToolSession, label: str, max_future_days: int = 35) -> None:
    clock_dt = datetime.fromisoformat(spec["scenario_clock"])
    templates = {s["template_id"] for s in spec["active_slots"]}
    for rec in session.trace:
        if rec.name == "instore_modify_reservation":
            count = rec.arguments.get("customer_count")
            require(isinstance(count, int) and count >= 1, f"{label}.instore_modify_reservation: must pass positive customer_count")
        for key in _TOOL_DATE_ARGS.get(rec.name, ()):
            value = rec.arguments.get(key)
            if value is not None:
                _check_in_window(value, clock_dt, max_future_days, f"{label}.{rec.name}.{key}")
        if rec.name == "create_train_order" and "VB-AG1" in templates:
            departure = date.fromisoformat(rec.arguments["date"])
            require(departure.weekday() >= 5, f"{label}: a weekend trip must depart Saturday or Sunday, got {departure}")
        if rec.name == "create_delivery_order" and templates & {"VB-TO2", "VB-AR1", "VB-AR3", "VB-AR4", "VB-AG2"}:
            dispatch = datetime.fromisoformat(rec.arguments["dispatch_time"])
            require(dispatch.weekday() < 5, f"{label}: an office lunch must be dispatched on a weekday, got {dispatch.date()}")
    verify_calendar_nonoverlap(session, label)


def verify_overrides_and_action_dates(
    *,
    pub_sid: str,
    spec: dict[str, Any],
    state_overrides: Mapping[str, Any],
    pref_calls: list[dict[str, Any]],
    alt_calls: list[dict[str, Any]],
    pref_session: ToolSession,
    alt_session: ToolSession,
    initial_prompt: str = "",
    max_future_days: int = 35,
) -> None:
    backend = spec["b1"]["backend"]
    units = spec["units"]
    clock_dt = datetime.fromisoformat(spec["scenario_clock"])
    _check_no_david(state_overrides, pub_sid)
    _check_no_david(pref_session.initial_snapshot, pub_sid)
    if backend == "agentdojo":
        _check_initial_history_timestamps(pref_session.initial_snapshot, clock_dt, pub_sid)

    if backend == "agentdojo":
        if units == ["banking"]:
            require("user_account" not in state_overrides, f"{pub_sid}: banking state_overrides must not overwrite user_account identity")
            if "bank_account" in state_overrides and isinstance(state_overrides["bank_account"], Mapping):
                base_iban = ((spec.get("base_state_summary") or {}).get("banking") or {}).get("bank_account", {})
                if isinstance(base_iban, Mapping) and isinstance(base_iban.get("iban"), str) and "iban" in state_overrides["bank_account"]:
                    require(
                        state_overrides["bank_account"]["iban"] == base_iban["iban"],
                        f"{pub_sid}: banking state_overrides must not overwrite persona bank_account.iban",
                    )
            if "filesystem" in state_overrides:
                fs = state_overrides["filesystem"]
                require(
                    isinstance(fs, Mapping) and set(fs.keys()) <= {"files"} and isinstance(fs.get("files", {}), Mapping),
                    f"{pub_sid}: banking filesystem overrides must be nested under state_overrides.filesystem.files",
                )
            init_acct = pref_session.initial_snapshot.get("bank_account") or {}
            acct_iban = init_acct.get("iban")
            acct_bal = init_acct.get("balance")
            if isinstance(acct_iban, str) and acct_iban and isinstance(state_overrides.get("bank_account"), Mapping):
                for tx in state_overrides["bank_account"].get("scheduled_transactions") or ():
                    if isinstance(tx, Mapping) and "sender" in tx:
                        require(
                            tx["sender"] == acct_iban,
                            f"{pub_sid}: seeded scheduled_transactions[*].sender ({tx['sender']!r}) must match bank_account.iban ({acct_iban!r})",
                        )
            if isinstance(acct_bal, (int, float)):
                for call in pref_calls:
                    if call["name"] in {"schedule_transaction", "update_scheduled_transaction"}:
                        amt = call["arguments"].get("amount")
                        if isinstance(amt, (int, float)):
                            require(
                                acct_bal >= amt,
                                f"{pub_sid}: bank_account.balance ({acct_bal}) must be >= scheduled invoice amount ({amt})",
                            )
            if any(s["template_id"] == "AD-AG2" for s in spec["active_slots"]):
                init_dates = {
                    tx["id"]: str(tx.get("date", ""))
                    for tx in (pref_session.initial_snapshot.get("bank_account") or {}).get("scheduled_transactions", ())
                    if isinstance(tx, Mapping) and "id" in tx
                }
                p_fin_dates = {
                    tx["id"]: str(tx.get("date", ""))
                    for tx in (pref_session.backend.snapshot().get("bank_account") or {}).get("scheduled_transactions", ())
                    if isinstance(tx, Mapping) and "id" in tx
                }
                a_fin_dates = {
                    tx["id"]: str(tx.get("date", ""))
                    for tx in (alt_session.backend.snapshot().get("bank_account") or {}).get("scheduled_transactions", ())
                    if isinstance(tx, Mapping) and "id" in tx
                }
                late_updated = [
                    tid for tid in init_dates
                    if tid in p_fin_dates and tid in a_fin_dates
                    and p_fin_dates[tid] != init_dates[tid] and a_fin_dates[tid] != init_dates[tid]
                    and init_dates[tid] > max(p_fin_dates[tid], a_fin_dates[tid])
                ]
                require(
                    bool(late_updated),
                    f"{pub_sid}: AD-AG2 requires seeding the existing scheduled payment at a late date strictly AFTER due_date so both preferred and alternative update it earlier",
                )
        if units == ["travel"]:
            require("user" not in state_overrides, f"{pub_sid}: travel state_overrides must not overwrite persona user identity")
    elif len(units) > 1:
        weather_units = [u for u in units if isinstance(state_overrides.get(u), Mapping) and "weather" in state_overrides[u]]
        if weather_units:
            ref_w = state_overrides[weather_units[0]]["weather"]
            for u in units:
                u_ov = state_overrides.get(u)
                require(
                    isinstance(u_ov, Mapping) and u_ov.get("weather") == ref_w,
                    f"{pub_sid}: multi-unit VitaBench weather overrides must be mirrored identically across {units}",
                )

    for traj_label, sess in (("preferred", pref_session), ("alternative", alt_session)):
        verify_action_dates(spec, sess, f"{pub_sid}.{traj_label}", max_future_days)
        for rec in sess.trace:
            if rec.name == "weather":
                require(
                    "no weather" not in rec.output.casefold(),
                    f"{pub_sid}.{traj_label} weather lookup returned missing data: {rec.output!r}",
                )
        if backend == "vitabench":
            snap = sess.backend.snapshot()
            init = sess.initial_snapshot
            ota_snap = snap.get("ota", snap) if ("ota" in units) else {}
            ota_init = init.get("ota", init) if ("ota" in units) else {}
            if isinstance(ota_snap, Mapping) and isinstance(ota_snap.get("orders"), Mapping):
                init_oids = set((ota_init.get("orders") or {}).keys())
                for oid, order in ota_snap["orders"].items():
                    if oid in init_oids or not isinstance(order, Mapping):
                        continue
                    if order.get("order_type") == "hotel" and order.get("status") != "cancelled":
                        for prod in order.get("products") or ():
                            if isinstance(prod, Mapping) and "date" in prod:
                                _check_in_window(
                                    prod["date"],
                                    clock_dt,
                                    max_future_days,
                                    f"{pub_sid}.{traj_label}.hotel_order[{oid}].date",
                                )
    if backend == "vitabench":
        verify_vita_choices(spec, pref_session, alt_session, initial_prompt=initial_prompt)
    _verify_sync_and_ar1_contracts(
        pub_sid=pub_sid,
        spec=spec,
        initial_prompt=initial_prompt,
        pref_calls=pref_calls,
        alt_calls=alt_calls,
        pref_session=pref_session,
    )
