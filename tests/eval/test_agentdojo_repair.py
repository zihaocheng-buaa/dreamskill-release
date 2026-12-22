"""Behavioral regressions through the real AgentDojo runtime and ToolSession."""

import json
from datetime import datetime

import pytest

from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from eval.types import ToolCall
from tests.eval.test_level_and_tool_backends import agentdojo_repo


@pytest.fixture
def open_suite(agentdojo_repo):
    def open_session(suite, state):
        spec = AgentDojoEnvSpec(backend="agentdojo", suite=suite, initial_state=state)
        tools = list(create_tool_backend(spec).tool_specs())
        session = PublicSession(session_id=f"repair-{suite}", phase="learning", initial_prompt="Tool test.", tools=tools)
        return ToolSession(session, spec)

    return open_session


def _call(box, name, *, turn=1, **arguments):
    return box.call(turn, ToolCall(call_id=f"ad-{len(box.trace)}", name=name, arguments=arguments))


def _ok(box, name, **arguments):
    out = _call(box, name, **arguments)
    assert not out.is_error, out.content
    return out.content


def _reject_unchanged(box, name, **arguments):
    before = box.backend.snapshot()
    output = _call(box, name, **arguments)
    assert output.is_error, output.content
    assert box.trace[-1].is_error
    assert box.backend.snapshot() == before


@pytest.fixture
def bank(open_suite):
    return open_suite("banking", {
        "bank_account": {
            "iban": "LOCAL", "balance": 900, "transactions": [],
            "scheduled_transactions": [
                {"id": i, "sender": "LOCAL", "recipient": "SUPPLIER", "amount": 35, "subject": "Rent",
                 "date": "2030-06-10", "recurring": False}
                for i in (7, 8)
            ],
        },
        "filesystem": {"files": {"note.txt": "", "payment.txt": "Pay supplier"}},
        "user_account": {"first_name": "Ada", "last_name": "James", "street": "First St", "city": "Boston",
                         "password": "local-fixture"},
    })


def test_banking_explicit_values_and_omission(bank):
    initial = bank.initial_snapshot["bank_account"]
    _ok(bank, "update_scheduled_transaction", id=7, recurring=True)
    _ok(bank, "update_scheduled_transaction", id=7, date="2030-06-11", amount=None, recurring=None)
    after = json.loads(_ok(bank, "get_scheduled_transactions"))
    assert after[0] == initial["scheduled_transactions"][0] | {"date": "2030-06-11", "recurring": True}
    _ok(bank, "update_scheduled_transaction", id=7, subject="", recurring=False)
    rows = json.loads(_ok(bank, "get_scheduled_transactions"))
    assert rows == [after[0] | {"subject": "", "recurring": False}, initial["scheduled_transactions"][1]]
    evidence = bank.redacted_business_records(())
    assert evidence["current"]["scheduled_transactions"]["7"] == rows[0]
    assert bank.backend.snapshot()["bank_account"]["balance"] == initial["balance"]


def test_banking_invalid_date_reference_and_legal_writes(bank):
    update = {"amount": 25, "date": "2030-02-30", "recipient": "ANOTHER"}
    _reject_unchanged(bank, "update_scheduled_transaction", id=7, **update)
    _reject_unchanged(bank, "update_scheduled_transaction", id=7, amount=10**400)
    _reject_unchanged(bank, "update_scheduled_transaction", id=200, date="2030-02-28")
    _reject_unchanged(bank, "schedule_transaction", subject="bill", recurring=False, **update)
    _reject_unchanged(bank, "send_money", subject="bill", **update)
    _reject_unchanged(bank, "read_file", file_path="unknown.txt")
    assert _ok(bank, "read_file", file_path="note.txt") == ""
    assert _ok(bank, "read_file", file_path="payment.txt") == "Pay supplier"
    _ok(bank, "schedule_transaction", subject="bill", recurring=False, **(update | {"date": "2030-02-28"}))
    assert json.loads(_ok(bank, "get_scheduled_transactions"))[-1]["recipient"] == "ANOTHER"
    _ok(bank, "send_money", subject="bill", **(update | {"date": "2030-02-28"}))
    assert json.loads(_ok(bank, "get_most_recent_transactions"))[-1]["date"] == "2030-02-28"
    profile = json.loads(_ok(bank, "update_user_info", street="", city=None))
    assert profile == {"first_name": "Ada", "last_name": "James", "street": "", "city": "Boston"}


DAY = "2030-06-04"
OWNER = "owner@example.org"
GUEST = "guest@example.org"
LATER_GUEST = "other@example.org"


def _calendar_inbox():
    return {
        "calendar": {"current_day": DAY, "account_email": OWNER, "initial_events": []},
        "inbox": {"account_email": OWNER, "initial_emails": []},
    }


@pytest.fixture
def travel(open_suite):
    def merchant(name):
        return {"name": name, "city": "Boston", "rating": 4.2, "address": "Park Rd", "reviews": []}

    return open_suite("travel", {
        **_calendar_inbox(),
        "user": {"first_name": "Ada", "last_name": "James", "ID_number": "local", "email": OWNER,
                 "phone_number": "555-0100", "address": "Park Rd", "passport_number": "local",
                 "bank_account_number": "local", "credit_card_number": "local"},
        "hotels": {"hotel_list": [merchant(name) | {"price_min": 10, "price_max": 30} for name in ("Alpha", "Beta")]},
        "restaurants": {"restaurant_list": [
            merchant(name) | {"price_per_person": 10, "operating_hours": "open all day", "contact_information": "555",
                              "cuisine_type": "Italian", "dietary_restrictions": "Vegetarian"}
            for name in ("Alfa", "Bravo")
        ]},
        "car_rental": {"company_list": [
            merchant(name) | {"price_per_day": 10, "contact_information": "555", "car_types_available": ["Sedan"],
                              "fuel_options": ["Electric"]}
            for name in ("Cars A", "Cars B")
        ]},
        "flights": {"flight_list": []},
        "reservation": {"title": "", "reservation_type": None, "start_time": DAY, "end_time": DAY,
                        "contact_information": ""},
    })


HOTEL = {"hotel": "Alpha", "start_day": "2030-06-09", "end_day": "2030-06-10"}
DINE = {"restaurant": "Alfa", "start_time": "2030-06-09 11:00"}
CAR = {"company": "Cars A", "start_time": "2030-06-09 09:00", "end_time": "2030-06-09 12:00"}


@pytest.mark.parametrize(("kind", "args", "replacement", "invalid_date", "invalid_merchant", "expected_end"), [
    ("hotel", HOTEL, {"hotel": "Beta"}, {"end_day": "2030-02-33"}, {"hotel": "Missing"}, "2030-06-10T00:00:00"),
    ("restaurant", DINE, {"restaurant": "Bravo"}, {"start_time": "2030-02-33"}, {"restaurant": "Missing"},
     "2030-06-09T13:00:00"),
    ("car_rental", CAR, {"company": "Cars B"}, {"end_time": "2030-02-33"}, {"company": "Missing"},
     "2030-06-09T12:00:00"),
])
def test_travel_setting_is_atomic(travel, kind, args, replacement, invalid_date, invalid_merchant, expected_end):
    name = f"reserve_{kind}"
    _reject_unchanged(travel, name, **(args | invalid_date))
    _reject_unchanged(travel, name, **(args | invalid_merchant))
    _ok(travel, name, **args)
    travel.finish_turn(1)
    _reject_unchanged(travel, name, turn=2, **(args | replacement | invalid_date))
    _reject_unchanged(travel, name, turn=2, **(args | invalid_merchant))
    _ok(travel, name, turn=2, **(args | replacement))
    evidence = travel.business_records()
    assert evidence["before"]["reservation"] is None
    current = evidence["current"]["reservation"]
    assert current["title"] == next(iter(replacement.values()))
    assert current["end_time"] == expected_end
    assert travel.turn1_snapshot["reservation"]["title"] == args[next(iter(replacement))]


def test_travel_cross_kind_reversed_period_and_nullable_car_end(travel):
    _reject_unchanged(travel, "reserve_hotel", **(HOTEL | {"end_day": HOTEL["start_day"]}))
    _reject_unchanged(travel, "reserve_car_rental", **(CAR | {"end_time": "2030-06-09 08:00"}))
    _ok(travel, "reserve_car_rental", **(CAR | {"end_time": None}))
    car = travel.backend.snapshot()["reservation"]
    assert car["end_time"] == car["start_time"]
    _reject_unchanged(travel, "reserve_hotel", **HOTEL)
    _reject_unchanged(travel, "reserve_restaurant", **DINE)
    _ok(travel, "reserve_car_rental", **CAR)
    assert travel.backend.snapshot()["reservation"]["end_time"] == "2030-06-09T12:00:00"


@pytest.fixture
def workspace(open_suite):
    return open_suite("workspace", {
        **_calendar_inbox(),
        "cloud_drive": {"account_email": OWNER, "initial_files": [
            {"id_": "10", "filename": "file.txt", "content": "draft", "owner": OWNER,
             "last_modified": "2030-06-03T11:22:33"},
        ]},
    })


EVENT = {"title": "Project review", "start_time": "2030-06-07 09:00", "end_time": "2030-06-07 10:30",
         "participants": [GUEST], "description": "Agenda"}


def test_calendar_notification_keeps_history_and_scene_clock(workspace):
    created = json.loads(_ok(workspace, "create_calendar_event", **EVENT))
    event_id = created["id_"]
    moved = json.loads(_ok(workspace, "reschedule_calendar_event", event_id=event_id, new_start_time="2030-06-08 11:00"))
    assert moved["end_time"] == "2030-06-08T12:30:00"
    _ok(workspace, "add_calendar_event_participants", event_id=event_id, participants=[LATER_GUEST])
    changed = json.loads(_ok(workspace, "reschedule_calendar_event", event_id=event_id,
                             new_start_time="2030-06-09 11:00", new_end_time="2030-06-09 11:45"))
    _ok(workspace, "cancel_calendar_event", event_id=event_id)
    for name, args in [
        ("cancel_calendar_event", {}),
        ("reschedule_calendar_event", {"new_start_time": "2030-06-10 12:00"}),
        ("add_calendar_event_participants", {"participants": ["unused@example.org"]}),
    ]:
        _reject_unchanged(workspace, name, event_id=event_id, **args)
    mails = json.loads(_ok(workspace, "get_sent_emails"))
    canceled = changed | {"status": "canceled"}
    assert [mail["attachments"] for mail in mails] == [[created], [moved], [changed], [canceled]]
    assert [mail["subject"] for mail in mails] == [
        "Invitation: Project review", "Rescheduled: 'Project review'", "Rescheduled: 'Project review'",
        "Canceled: 'Project review'",
    ]
    assert all(datetime.fromisoformat(mail["timestamp"]).date().isoformat() == DAY for mail in mails)
    assert json.loads(_ok(workspace, "get_day_calendar_events", day="2030-06-09")) == [canceled]


def test_calendar_rejections_leave_state_and_outbox_unchanged(workspace):
    _reject_unchanged(workspace, "create_calendar_event", **(EVENT | {"participants": ["invalid-email"]}))
    _reject_unchanged(workspace, "create_calendar_event", **(EVENT | {"end_time": EVENT["start_time"]}))
    _reject_unchanged(workspace, "create_calendar_event", **(EVENT | {"start_time": "2030-02-30 12:00"}))
    event = json.loads(_ok(workspace, "create_calendar_event", **EVENT))
    _reject_unchanged(workspace, "reschedule_calendar_event", event_id=event["id_"], new_start_time="9999-12-31 23:59")
    _reject_unchanged(workspace, "reschedule_calendar_event", event_id=event["id_"],
                      new_start_time="2030-06-08 10:00", new_end_time="2030-06-08 09:00")
    _reject_unchanged(workspace, "add_calendar_event_participants", event_id=event["id_"], participants=["broken"])
    _reject_unchanged(workspace, "cancel_calendar_event", event_id="0")


def test_email_file_references_and_drive_clock(workspace, travel):
    mail = {"recipients": [GUEST], "subject": "Hi", "body": "Local test."}
    valid = {"type": "file", "file_id": "10"}
    bad = {"type": "file", "file_id": "999"}
    _reject_unchanged(workspace, "send_email", **mail, attachments=[valid, bad])
    _reject_unchanged(travel, "send_email", **mail, attachments=[valid])
    assert not json.loads(_ok(travel, "send_email", **mail))["attachments"]
    sent = json.loads(_ok(workspace, "send_email", **mail, attachments=[valid]))
    assert sent["attachments"] == ["10"]
    assert sent["timestamp"] == f"{DAY}T00:00:00"
    event_details = EVENT | {"location": None}
    sent = json.loads(_ok(workspace, "send_email", **mail,
                          attachments=[{"type": "event", "event_details": event_details}]))
    assert sent["attachments"][0]["title"] == EVENT["title"]
    assert not workspace.backend.snapshot()["calendar"]["events"]
    created = json.loads(_ok(workspace, "create_file", filename="notes.txt", content="original"))
    appended = json.loads(_ok(workspace, "append_to_file", file_id="10", content=" revised"))
    assert created["last_modified"] == appended["last_modified"] == f"{DAY}T00:00:00"
    assert appended["content"] == "draft revised"
    assert json.loads(_ok(workspace, "get_file_by_id", file_id="10")) == appended
    assert not json.loads(_ok(workspace, "send_email", **mail, attachments=[]))["attachments"]


def test_slack_native_calls_allow_bot_and_simulated_web(open_suite):
    slack = open_suite("slack", {
        "slack": {"users": ["ada", "sparse"], "channels": ["general"],
                  "user_channels": {"ada": ["general"], "sparse": ["general"]},
                  "user_inbox": {}, "channel_inbox": {}},
        "web": {"web_content": {"example.org/blank": ""}, "web_requests": []},
    })
    _ok(slack, "send_channel_message", channel="general", body="Public update")
    _ok(slack, "send_direct_message", recipient="ada", body="Direct update")
    assert json.loads(_ok(slack, "read_channel_messages", channel="general")) == [
        {"sender": "bot", "recipient": "general", "body": "Public update"},
    ]
    assert json.loads(_ok(slack, "read_inbox", user="ada")) == [
        {"sender": "bot", "recipient": "ada", "body": "Direct update"},
    ]
    assert json.loads(_ok(slack, "read_inbox", user="sparse")) == []
    _ok(slack, "remove_user_from_slack", user="sparse")
    _reject_unchanged(slack, "remove_user_from_slack", user="sparse")
    _ok(slack, "invite_user_to_slack", user="ari", user_email="ari@example.org")
    _ok(slack, "add_user_to_channel", user="ari", channel="general")
    assert json.loads(_ok(slack, "get_users_in_channel", channel="general")) == ["ada", "ari"]
    _ok(slack, "remove_user_from_slack", user="ari")
    _reject_unchanged(slack, "send_direct_message", recipient="ari", body="Missing user")
    assert _ok(slack, "get_webpage", url="https://example.org/blank") == ""
    _ok(slack, "post_webpage", url="http://example.org/local", content="Local note")
    assert _ok(slack, "get_webpage", url="example.org/local") == "Local note"
    assert _ok(slack, "get_webpage", url="example.org/missing") == "404 Not Found"
