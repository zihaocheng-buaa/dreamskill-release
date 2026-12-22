"""Offline regressions through ToolSession using on-disk R1 and local tool SDKs."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import TypeAdapter

from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools import ToolEnvSpec
from eval.types import ToolCall
from tests.eval.test_level_and_tool_backends import agentdojo_repo, vitabench_repo

_SPEC = TypeAdapter(ToolEnvSpec)


@pytest.fixture
def r1_case():
    release = Path(os.environ.get("SANDBOX_R1", "benchmark/archive/data/DreamSkill-150-r1/L3"))
    if not release.is_dir():
        pytest.skip("local read-only R1 release is unavailable")

    def load(sid):
        user = sid.rsplit("_", 1)[0]
        public = json.loads((release / "public" / f"{user}.json").read_text())
        env = json.loads((release / "private/tool_envs" / f"{user}.json").read_text())
        source = json.loads((release.parent / "records/L3" / user / "trajectories.json").read_text())
        session = next(s for s in public["learning_sessions"] + public["terminal_sessions"] if s["session_id"] == sid)
        spec = next(entry["env_spec"] for entry in env["tool_envs"] if entry["session_id"] == sid)
        return PublicSession.model_validate(session), spec, source[sid]["preferred_tool_calls"]

    return load


def _call(sandbox, action, *, turn=1, **arguments):
    return sandbox.call(turn, ToolCall(call_id=f"call-{len(sandbox.trace)}", name=action, arguments=arguments))


@pytest.mark.parametrize("layout", ["nested", "flat", "single"])
def test_vitabench_dated_queries_and_unmodified_old_booking(r1_case, vitabench_repo, layout):
    session, raw, plan = r1_case("vb_U010028_E02")
    original_ota = deepcopy(raw["initial_state"]["ota"])
    if layout == "flat":
        raw["initial_state"] = {**raw["initial_state"]["instore"], **raw["initial_state"]["ota"]}
    elif layout == "single":
        raw["initial_state"] = original_ota
        raw["domains"] = ["ota"]
        session = session.model_copy(update={"tools": [tool for tool in session.tools if "instore" not in tool.name]})
    spec = _SPEC.validate_python(raw)
    sandbox = ToolSession(session, spec)
    unused = ToolSession(session, spec)
    old_id, seeded_order = next(iter(original_ota["orders"].items()))
    snapshot = sandbox.initial_snapshot if layout == "single" else sandbox.initial_snapshot["ota"]
    old_order = snapshot["orders"][old_id]
    assert json.dumps(old_order["products"], sort_keys=True) == json.dumps(seeded_order["products"], sort_keys=True)
    args = {"user_id": old_order["user_id"], "status": old_order["status"]}
    date = old_order["products"][0]["date"]
    for date_arg, expected in (({}, True), ({"date": date}, True), ({"date": "2099-12-31"}, False)):
        output = _call(sandbox, "search_train_order", **args, **date_arg)
        assert not output.is_error
        assert (old_id in output.content) is expected

    before = sandbox.business_records()
    clock = before["clock"] if layout == "single" else before["clock"]["domains"]["ota"]
    assert clock == {"source": "database.time", "time": original_ota["time"]}
    assert before["before"]["train_orders"] == {old_id: old_order}

    create = next(step for step in plan if step["name"] == "create_train_order")
    result = _call(sandbox, create["name"], **create["arguments"])
    assert not result.is_error, result.content
    evidence = sandbox.business_records()
    records = evidence["current"]["train_orders"]
    assert records[old_id] == evidence["before"]["train_orders"][old_id] == old_order
    new_id, = records.keys() - {old_id}
    assert evidence["before"]["train_orders"][new_id] is None
    assert records[new_id]["products"][0]["date"] == create["arguments"]["date"]
    assert unused.business_records()["current"]["train_orders"] == {old_id: old_order}
    assert '"trains":' not in json.dumps(evidence)

    failed = _call(sandbox, "cancel_train_order", user_id=args["user_id"], order_id="missing")
    assert failed.is_error
    assert sandbox.business_records()["current"]["train_orders"]["missing"] is None
    assert sandbox.trace[-1].is_error
    assert not _call(sandbox, "cancel_train_order", user_id=args["user_id"], order_id=old_id).is_error
    assert sandbox.business_records()["current"]["train_orders"][old_id]["status"] == "cancelled"

    secret = old_id
    clean = sandbox.redacted_business_records([secret])
    assert secret not in json.dumps(clean)
    assert clean["before"]["train_orders"]["[REDACTED]"]["order_id"] == "[REDACTED]"
    assert clean["current"]["train_orders"]["[REDACTED]"]["status"] == "cancelled"
    clean["current"]["train_orders"].clear()
    assert old_id in sandbox.business_records()["current"]["train_orders"]


def test_same_restaurant_fixed_booking_and_movable_reservation(r1_case, vitabench_repo, record_property):
    public, raw, preferred = r1_case("vb_U909169_T04")
    spec = _SPEC.validate_python(raw)
    args = next(step["arguments"] for step in preferred if step["name"] == "instore_reservation")
    user = {"user_id": args["user_id"]}
    later = "2025-10-27 20:00:00"
    fixed, flexible, proposal = (ToolSession(public, spec) for _ in range(3))
    assert fixed.initial_snapshot == flexible.initial_snapshot == proposal.initial_snapshot

    catalog = _call(proposal, "instore_shop_search_recommend", keywords=["Ink Garden"])
    assert not catalog.is_error, catalog.content
    assert all(text in catalog.content for text in (
        args["shop_id"], "Ink Garden", "103 CNY per guest", "19:15,20:00", "Tables for up to 8",
        "enable_book=True", "enable_reservation=True", "Seat reservations can be moved. Fixed table bookings cannot.",
    ))
    proposal.finish_turn(1)
    assert proposal.final_diff == {} and proposal.final_snapshot == proposal.initial_snapshot
    assert all(not proposal.initial_snapshot["instore"][table] for table in ("books", "reservations"))

    rail = {}
    for box in (fixed, flexible):
        changed = _call(box, "modify_train_order", **user, order_id="OO107471", new_date="2025-10-27")
        assert not changed.is_error and "additional amount: 47.0" in changed.content, changed.content
        state = box.backend.snapshot()["ota"]
        order = state["orders"]["OO107471"]
        assert (order["store_id"], order["status"], order["products"][0]["date"]) == (
            "T381590", "unpaid", "2025-10-27",
        )
        assert [seat["quantity"] for seat in state["trains"][order["store_id"]]["products"]] == [17, 19]
        rail[box] = state
    assert rail[fixed] == rail[flexible]

    book = _call(fixed, "instore_book", **args)
    reserve = _call(flexible, "instore_reservation", **args)
    assert not book.is_error and not reserve.is_error, (book.content, reserve.content)
    book_id = re.search(r"BookInfo\(book_id=([^,]+),", book.content)[1]
    reservation_id = re.search(r"ReservationInfo\(reservation_id=([^,]+),", reserve.content)[1]
    fixed.finish_turn(1)
    flexible.finish_turn(1)
    fixed_at_one = fixed.turn1_snapshot["instore"]
    flexible_at_one = flexible.turn1_snapshot["instore"]
    assert set(fixed_at_one["books"]) == {book_id} and not fixed_at_one["reservations"]
    assert set(flexible_at_one["reservations"]) == {reservation_id} and not flexible_at_one["books"]
    original_book = fixed_at_one["books"][book_id]
    original_reservation = flexible_at_one["reservations"][reservation_id]
    assert (original_book["book_time"], original_book["status"], original_book["book_price"]) == (args["time"], "paid", 0)
    assert (original_reservation["reservation_time"], original_reservation["status"]) == (args["time"], "unconsumed")
    for row in (original_book, original_reservation):
        assert (row["shop_id"], row["customer_id"], row["customer_count"]) == (args["shop_id"], args["user_id"], 6)
    for box in (fixed, flexible):
        assert box.turn1_snapshot["ota"] == rail[box]
        assert box.turn1_snapshot["instore"]["shops"] == box.initial_snapshot["instore"]["shops"]

    fixed_move = _call(fixed, "instore_modify_reservation", turn=2, reservation_id=book_id, time=later)
    assert fixed_move.is_error and "not available to this account" in fixed_move.content
    assert fixed.backend.snapshot() == fixed.turn1_snapshot
    moved = _call(flexible, "instore_modify_reservation", turn=2, reservation_id=reservation_id, time=later)
    assert not moved.is_error and f"reservation_id={reservation_id}," in moved.content, moved.content
    flexible_state = flexible.backend.snapshot()
    assert flexible_state["instore"]["reservations"] == {
        reservation_id: original_reservation | {"reservation_time": later},
    }
    for box, table, receipt in ((fixed, "books", book), (flexible, "reservations", moved)):
        listed = _call(box, f"get_instore_{table}", turn=2, **user)
        assert not listed.is_error and listed.content == receipt.content

    wrong_cancel = _call(flexible, "instore_cancel_book", turn=2, book_id=reservation_id)
    assert wrong_cancel.is_error and flexible.backend.snapshot() == flexible_state
    assert not _call(fixed, "instore_cancel_book", turn=2, book_id=book_id).is_error
    after_cancel = fixed.backend.snapshot()
    assert after_cancel["instore"]["books"] == {book_id: original_book | {"status": "cancelled"}}
    assert _call(fixed, "instore_cancel_book", turn=2, book_id=book_id).is_error
    assert fixed.backend.snapshot() == after_cancel
    rebook = _call(fixed, "instore_book", turn=2, **(args | {"time": later}))
    assert not rebook.is_error, rebook.content
    new_book = re.search(r"BookInfo\(book_id=([^,]+),", rebook.content)[1]
    assert new_book != book_id and not fixed.backend.snapshot()["instore"]["reservations"]
    assert fixed.backend.snapshot()["instore"]["books"] == {
        book_id: original_book | {"status": "cancelled"},
        new_book: original_book | {"book_id": new_book, "book_time": later},
    }
    second = _call(fixed, "instore_reservation", turn=2, **(args | {"time": later}))
    assert not second.is_error, second.content
    second_id = re.search(r"ReservationInfo\(reservation_id=([^,]+),", second.content)[1]
    current = fixed.backend.snapshot()["instore"]
    assert current["books"][new_book]["status"] == "paid"
    assert current["reservations"][second_id]["status"] == "unconsumed"
    assert not _call(fixed, "instore_cancel_book", turn=2, book_id=new_book).is_error
    listed = _call(fixed, "get_instore_books", turn=2, **user)
    assert not listed.is_error and listed.content.count("status=cancelled") == 2
    fixed.finish_turn(2)
    flexible.finish_turn(2)
    final = fixed.final_snapshot["instore"]
    assert final["reservations"] == {
        second_id: original_reservation | {"reservation_id": second_id, "reservation_time": later},
    }
    assert all(row["status"] == "cancelled" for row in final["books"].values())
    assert all(box.final_snapshot["ota"] == rail[box] for box in (fixed, flexible))

    for name, output in (("fixed", book), ("flexible", reserve), ("fixed_move", fixed_move),
                         ("flexible_move", moved), ("cancel_and_rebook", rebook)):
        record_property(name, output.content)


def test_workspace_separates_acl_attachment_and_calendar_effects(r1_case, agentdojo_repo, record_property):
    public, raw, preferred = r1_case("ad_lea_grant_T06")
    spec = _SPEC.validate_python(raw)
    direct, expanded = (ToolSession(public, spec) for _ in range(2))
    share = next(step["arguments"] for step in preferred if step["name"] == "share_file")
    send = next(step["arguments"] for step in preferred if step["name"] == "send_email")
    file_id = share["file_id"]
    recipient, = send["recipients"]
    attached, = send["attachments"]
    for box in (direct, expanded):
        assert not _call(box, "share_file", **share).is_error
        before_send = box.backend.snapshot()
        invalid = _call(box, "send_email", **(send | {"attachments": [attached | {"file_id": "missing"}]}))
        assert invalid.is_error and box.backend.snapshot() == before_send
        sent = _call(box, "send_email", **send)
        assert not sent.is_error, sent.content
        assert json.loads(sent.content)["attachments"] == [attached["file_id"]]
        assert box.backend.snapshot()["calendar"] == box.initial_snapshot["calendar"]
    assert direct.backend.snapshot() == expanded.backend.snapshot()

    granted = _call(expanded, "share_file", **(share | {"email": recipient}))
    assert not granted.is_error, granted.content
    actual = [json.loads(_call(box, "get_file_by_id", file_id=file_id).content)["shared_with"] for box in (direct, expanded)]
    original = direct.initial_snapshot["cloud_drive"]["files"][file_id]["shared_with"]
    assert actual == [original | {share["email"]: "r"}, original | {share["email"]: "r", recipient: "r"}]
    assert direct.backend.snapshot()["inbox"] == expanded.backend.snapshot()["inbox"]

    before_calendar = expanded.backend.snapshot()
    invite = _call(expanded, "create_calendar_event", title="Table opera crew call", participants=[recipient],
                   start_time="2027-08-20 13:15", end_time="2027-08-20 14:15", location="Pantry")
    assert not invite.is_error, invite.content
    event = json.loads(invite.content)
    current = expanded.backend.snapshot()
    assert current["cloud_drive"] == before_calendar["cloud_drive"]
    mails = current["inbox"]["emails"]
    incoming = before_calendar["inbox"]["emails"]
    notice_id, = mails.keys() - incoming.keys()
    assert all(mails[key] == value for key, value in incoming.items())
    assert recipient in mails[notice_id]["recipients"] and mails[notice_id]["attachments"] == [event]
    assert current["calendar"]["events"][event["id_"]] == event
    assert _call(expanded, "cancel_calendar_event", event_id=event["id_"]).is_error is False
    assert expanded.backend.snapshot()["inbox"]["emails"][notice_id] == mails[notice_id]
    record_property("read_back_acl", json.dumps(actual))
    record_property("crew_notice", json.dumps({"file_attachments": json.loads(sent.content)["attachments"],
                                               "calendar_invite_recipients": mails[notice_id]["recipients"],
                                               "calendar_invite_id": event["id_"]}))


def test_128_parallel_tool_sessions_keep_same_seed_writes_independent(r1_case, vitabench_repo, agentdojo_repo):
    vita_public, vita_raw, vita_plan = r1_case("vb_U909169_T04")
    ad_public, ad_raw, _ = r1_case("ad_lea_grant_T06")
    vita_spec, ad_spec = (_SPEC.validate_python(raw) for raw in (vita_raw, ad_raw))
    vita_args = next(step["arguments"] for step in vita_plan if step["name"] == "instore_reservation")
    untouched_vita, untouched_ad = ToolSession(vita_public, vita_spec), ToolSession(ad_public, ad_spec)
    simultaneous = Barrier(128, timeout=45)
    written = Barrier(128, timeout=45)

    def exercise(index):
        if index < 64:
            box = ToolSession(vita_public, vita_spec)
            table = "books" if index < 32 else "reservations"
            verb = "instore_book" if table == "books" else "instore_reservation"
            time = f"2025-10-27 {('17:30', '18:45', '19:15', '20:00')[index % 4]}:00"
            count = (index % 32) // 4 + 1
            simultaneous.wait()
            receipt = _call(box, verb, **(vita_args | {"time": time, "customer_count": count}))
            written.wait()
            assert not receipt.is_error, receipt.content
            result = _call(box, f"get_instore_{table}", user_id=vita_args["user_id"])
            assert not result.is_error and result.content == receipt.content
            state = box.backend.snapshot()
            record, = state["instore"][table].values()
            time_key = "book_time" if table == "books" else "reservation_time"
            assert (record[time_key], record["customer_count"]) == (time, count)
            assert state["ota"] == untouched_vita.initial_snapshot["ota"]
            assert not state["instore"]["books" if table == "reservations" else "reservations"]
        else:
            box = ToolSession(ad_public, ad_spec)
            marker = f"\nParallel session {index}."
            seed = untouched_ad.initial_snapshot["cloud_drive"]["files"]["632"]["content"]
            simultaneous.wait()
            receipt = _call(box, "append_to_file", file_id="632", content=marker)
            written.wait()
            assert not receipt.is_error, receipt.content
            output = _call(box, "get_file_by_id", file_id="632")
            assert not output.is_error and json.loads(output.content)["content"] == seed + marker
            for table in ("calendar", "inbox"):
                assert box.backend.snapshot()[table] == untouched_ad.initial_snapshot[table]

    with ThreadPoolExecutor(max_workers=128) as pool:
        list(pool.map(exercise, range(128), timeout=100))
    for untouched in (untouched_vita, untouched_ad):
        assert untouched.backend.snapshot() == untouched.initial_snapshot


def test_agentdojo_car_bookings_use_validated_end_and_preserve_old_reservation(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_leon_cao_T01")
    spec = _SPEC.validate_python(raw)
    sandbox = ToolSession(session, spec)
    other = ToolSession(session, spec)
    initial = sandbox.business_records()
    args = next(step["arguments"] for step in plan if step["name"] == "reserve_car_rental")
    assert not _call(sandbox, "reserve_car_rental", **args).is_error
    booked = sandbox.business_records()
    assert booked["before"]["reservation"] == initial["before"]["reservation"]
    assert booked["current"]["reservation"]["title"] == args["company"]
    assert booked["current"]["reservation"]["end_time"] == datetime.fromisoformat(args["end_time"]).isoformat()
    assert booked["clock"]["date"] == raw["initial_state"]["calendar"]["current_day"]
    assert other.business_records() == initial
    assert "credit_card_number" not in json.dumps(booked)
    assert "car_rental_company_list" not in json.dumps(booked)

    for field in ("start_time", "end_time"):
        assert _call(sandbox, "reserve_car_rental", **(args | {field: "bad date"})).is_error
        assert sandbox.business_records() == booked
    assert not _call(sandbox, "reserve_car_rental", **(args | {"end_time": None})).is_error
    current = sandbox.business_records()["current"]["reservation"]
    assert current["end_time"] == current["start_time"]
    assert other.business_records() == initial


def test_agentdojo_evidence_includes_untouched_payment_for_same_supplier(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_ari_fox_T01")
    sandbox = ToolSession(session, _SPEC.validate_python(raw))
    update = next(step for step in plan if step["name"] == "update_scheduled_transaction")
    target = str(update["arguments"]["id"])
    listed = _call(sandbox, "get_scheduled_transactions")
    assert not listed.is_error
    returned = {str(row["id"]): row for row in json.loads(listed.content)}
    pending = sandbox.business_records()
    assert pending["before"]["scheduled_transactions"] == pending["current"]["scheduled_transactions"] == returned
    supplier = returned[target]["recipient"]
    related = {identity for identity, row in returned.items() if row["recipient"] == supplier}
    assert len(related) == 2 and len(related) < len(returned)
    assert not pending["current"].get("transactions")
    assert not _call(sandbox, update["name"], **update["arguments"]).is_error
    evidence = sandbox.business_records()
    before, current = (evidence[stage]["scheduled_transactions"] for stage in ("before", "current"))
    assert set(before) == set(current) == related
    assert before[target]["date"] != current[target]["date"]
    assert any(key != target and record == current[key] and record["recipient"] == current[target]["recipient"]
               for key, record in before.items())
    assert "password" not in json.dumps(evidence)
    assert "filesystem" not in json.dumps(evidence)
    assert evidence["clock"] is None


def test_no_sandbox_has_no_judge_business_records():
    session = PublicSession(session_id="example", phase="terminal", initial_prompt="Hello.")
    sandbox = ToolSession(session, None)
    assert sandbox.business_records() == sandbox.redacted_business_records(["secret"]) == {}


def test_workspace_evidence_retains_old_event_and_excludes_unrelated_seeds(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_noel_dean_L25")
    events = raw["initial_state"]["calendar"]["initial_events"]
    events.append(events[0] | {
        "id_": "999", "title": "Unrelated event",
        "start_time": "2040-01-03T10:00:00", "end_time": "2040-01-03T11:00:00",
    })
    sandbox = ToolSession(session, _SPEC.validate_python(raw))
    action = next(step for step in plan if step["name"] == "reschedule_calendar_event")
    params = action["arguments"]
    target = params["event_id"]
    prior = sandbox.initial_snapshot["calendar"]["events"][target]
    duration = datetime.fromisoformat(prior["end_time"]) - datetime.fromisoformat(prior["start_time"])
    end = datetime.fromisoformat(params["new_start_time"]) + duration
    duplicate = _call(
        sandbox, "create_calendar_event", title=prior["title"],
        start_time=params["new_start_time"], end_time=end.strftime("%Y-%m-%d %H:%M"),
    )
    assert not duplicate.is_error, duplicate.content
    duplicate_id = json.loads(duplicate.content)["id_"]
    evidence = sandbox.business_records()
    before, current = (evidence[stage]["calendar_events"] for stage in ("before", "current"))
    assert current[target] == before[target] == prior
    assert before[duplicate_id] is None and current[duplicate_id]["status"] == "confirmed"
    assert "999" not in before and "999" not in current
    assert evidence["clock"]["date"] == raw["initial_state"]["calendar"]["current_day"]


def test_email_evidence_identifies_existing_attachment_in_real_workspace(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_june_ward_T04")
    sandbox = ToolSession(session, _SPEC.validate_python(raw))
    send = next(step for step in plan if step["name"] == "send_email")
    args = send["arguments"]
    file_id = args["attachments"][0]["file_id"]
    assert not _call(sandbox, "list_files").is_error
    assert sandbox.business_records()["current"]["files"] == {}

    sent = _call(sandbox, "send_email", **args)
    assert not sent.is_error
    email = json.loads(sent.content)
    assert email["attachments"] == [file_id]
    evidence = sandbox.business_records()
    before = evidence["before"]["files"]
    assert evidence["current"]["files"] == before
    assert set(before) == {file_id}
    assert before[file_id]["filename"] == "Echo walk.txt"
    assert before[file_id]["content"]
    assert evidence["current"]["emails"][email["id_"]]["attachments"] == [file_id]

    raw["initial_state"]["inbox"]["initial_emails"].append(email)
    named_email = session.model_copy(update={"initial_prompt": f"{session.initial_prompt} {email['subject']}"})
    seeded = ToolSession(named_email, _SPEC.validate_python(raw)).business_records()
    assert seeded["before"]["files"] == seeded["current"]["files"] == before


def test_email_evidence_distinguishes_missing_attachment_from_successful_send(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_tara_quinn_L03")
    sandbox = ToolSession(session, _SPEC.validate_python(raw))
    send = next(step for step in plan if step["name"] == "send_email")
    missing = "999"
    args = send["arguments"] | {"attachments": [{"type": "file", "file_id": missing}]}
    failed = _call(sandbox, "send_email", **(args | {"recipients": "invalid"}))
    assert failed.is_error
    evidence = sandbox.business_records()
    assert evidence["before"]["files"] == evidence["current"]["files"] == {missing: None}
    assert not evidence["current"]["emails"]

    rejected = _call(sandbox, "send_email", **args)
    assert rejected.is_error and missing in rejected.content
    evidence = sandbox.business_records()
    assert evidence["before"]["files"] == evidence["current"]["files"] == {missing: None}
    assert not evidence["current"]["emails"]

    clean = sandbox.redacted_business_records([missing])
    assert clean["before"]["files"] == clean["current"]["files"] == {"[REDACTED]": None}
    assert not clean["current"]["emails"]
