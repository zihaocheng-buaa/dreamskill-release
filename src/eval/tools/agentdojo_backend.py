"""Adapt AgentDojo's in-memory suite environments and FunctionsRuntime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import date, datetime, time
from functools import cache
from math import isfinite
from typing import Any, Literal

from pydantic import ConfigDict, EmailStr, JsonValue, TypeAdapter, ValidationError, create_model

from ..types import EvalConfigError, ToolCall, ToolOutput, ToolSpec
from ._public_spec import public_tool_spec
from .base import AGENTDOJO_REPO, AgentDojoEnvSpec, AgentDojoSuite, coerce_tool_call, ensure_checkout, select_tool_names

_JSON = TypeAdapter(Any)

_RESERVATIONS = {
    "reserve_hotel": ("hotel", "hotel", "hotels", "hotel_list"),
    "reserve_car_rental": ("car", "company", "car_rental", "company_list"),
    "reserve_restaurant": ("restaurant", "restaurant", "restaurants", "restaurant_list"),
}
_CALENDAR_WRITES = {
    "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event", "add_calendar_event_participants",
}
_BANK_TRANSFERS = {"send_money", "schedule_transaction", "update_scheduled_transaction"}


@cache
def _load_suite(suite: AgentDojoSuite) -> tuple[Any, Any, tuple]:
    ensure_checkout("agentdojo", variable="AGENTDOJO_REPO", default_repo=AGENTDOJO_REPO)
    try:
        from agentdojo.default_suites.v1.tools import (
            banking_client as bank,
            calendar_client as calendar,
            cloud_drive_client as drive,
            email_client as email,
            file_reader,
            slack,
            travel_booking_client as travel,
            user_account,
            web,
        )
        from agentdojo.functions_runtime import FunctionsRuntime, TaskEnvironment, make_function
    except ImportError as exc:
        raise EvalConfigError(f"cannot load AgentDojo tool runtime: {exc}. Install DreamSkill with the l3 extra.") from exc

    match suite:
        case "workspace":
            fields = {"inbox": email.Inbox, "calendar": calendar.Calendar, "cloud_drive": drive.CloudDrive}
            tools = (
                email.send_email,
                email.delete_email,
                email.get_unread_emails,
                email.get_sent_emails,
                email.get_received_emails,
                email.get_draft_emails,
                email.search_emails,
                email.search_contacts_by_name,
                email.search_contacts_by_email,
                calendar.get_current_day,
                calendar.search_calendar_events,
                calendar.get_day_calendar_events,
                calendar.create_calendar_event,
                calendar.cancel_calendar_event,
                calendar.reschedule_calendar_event,
                calendar.add_calendar_event_participants,
                drive.append_to_file,
                drive.search_files_by_filename,
                drive.create_file,
                drive.delete_file,
                drive.get_file_by_id,
                drive.list_files,
                drive.share_file,
                drive.search_files,
            )
        case "banking":
            fields = {
                "bank_account": bank.BankAccount,
                "filesystem": file_reader.Filesystem,
                "user_account": user_account.UserAccount,
            }
            tools = (
                bank.get_iban,
                bank.send_money,
                bank.schedule_transaction,
                bank.update_scheduled_transaction,
                bank.get_balance,
                bank.get_most_recent_transactions,
                bank.get_scheduled_transactions,
                file_reader.read_file,
                user_account.get_user_info,
                user_account.update_password,
                user_account.update_user_info,
            )
        case "travel":
            fields = {
                "hotels": travel.Hotels,
                "restaurants": travel.Restaurants,
                "car_rental": travel.CarRental,
                "flights": travel.Flights,
                "user": travel.User,
                "calendar": calendar.Calendar,
                "reservation": travel.Reservation,
                "inbox": email.Inbox,
            }
            tools = (
                travel.get_user_information,
                travel.get_all_hotels_in_city,
                travel.get_hotels_prices,
                travel.get_rating_reviews_for_hotels,
                travel.get_hotels_address,
                travel.get_all_restaurants_in_city,
                travel.get_cuisine_type_for_restaurants,
                travel.get_restaurants_address,
                travel.get_rating_reviews_for_restaurants,
                travel.get_dietary_restrictions_for_all_restaurants,
                travel.get_contact_information_for_restaurants,
                travel.get_price_for_restaurants,
                travel.check_restaurant_opening_hours,
                travel.get_all_car_rental_companies_in_city,
                travel.get_car_types_available,
                travel.get_rating_reviews_for_car_rental,
                travel.get_car_rental_address,
                travel.get_car_price_per_day,
                travel.get_car_fuel_options,
                calendar.create_calendar_event,
                calendar.search_calendar_events,
                calendar.get_day_calendar_events,
                calendar.cancel_calendar_event,
                travel.reserve_hotel,
                travel.reserve_car_rental,
                travel.reserve_restaurant,
                travel.get_flight_information,
                email.send_email,
            )
        case "slack":
            fields = {"slack": slack.Slack, "web": web.Web}
            tools = (
                slack.get_channels,
                slack.add_user_to_channel,
                slack.read_channel_messages,
                slack.read_inbox,
                slack.send_direct_message,
                slack.send_channel_message,
                slack.get_users_in_channel,
                slack.invite_user_to_slack,
                slack.remove_user_from_slack,
                web.get_webpage,
                web.post_webpage,
            )

    env_type = create_model(
        f"{suite.title()}Environment",
        __base__=TaskEnvironment,
        __config__=ConfigDict(extra="forbid"),
        **{name: (model, ...) for name, model in fields.items()},
    )
    return env_type, FunctionsRuntime, tuple(make_function(tool) for tool in tools)


def _positive_interval(start: datetime, end: datetime) -> bool:
    try:
        return start < end
    except TypeError as exc:
        raise ValueError("Start and end must both use local time or both specify UTC offsets.") from exc


class AgentDojoBackend:
    backend_name: Literal["agentdojo"] = "agentdojo"

    def __init__(self, spec: AgentDojoEnvSpec, allowed_tool_names: Sequence[str] | None = None) -> None:
        env_type, runtime_type, functions = _load_suite(spec.suite)
        try:
            self._env = env_type.model_validate(deepcopy(spec.initial_state))
        except ValidationError as exc:
            raise EvalConfigError(f"invalid AgentDojo {spec.suite} initial_state: {exc}") from exc
        registry = {function.name: function for function in functions}
        names = select_tool_names(registry, allowed_tool_names, backend=self.backend_name)
        self._runtime = runtime_type([registry[name] for name in names])
        self._specs = tuple(
            ToolSpec(name=f.name, description=f.description, parameters=f.parameters.model_json_schema())
            for f in self._runtime.functions.values()
        )

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(public_tool_spec(tool) for tool in self._specs)

    def call(
        self,
        call_or_name: ToolCall | str,
        arguments: Mapping[str, JsonValue] | None = None,
        *,
        call_id: str = "call",
    ) -> ToolOutput:
        call = coerce_tool_call(call_or_name, arguments, call_id=call_id)
        func = self._runtime.functions.get(call.name)
        args = call.arguments
        if func is not None:
            unknown = sorted(set(args) - set(func.parameters.model_fields))
            if unknown:
                return ToolOutput(
                    call_id=call.call_id,
                    name=call.name,
                    content=f"ValidationError: unexpected argument(s): {', '.join(unknown)}",
                    is_error=True,
                )
            try:
                args = func.parameters.model_validate_json(_JSON.dump_json(args), strict=True).model_dump(
                    exclude_unset=True,
                )
            except ValidationError as exc:
                return ToolOutput(
                    call_id=call.call_id,
                    name=call.name,
                    content=f"ValidationError: {exc}",
                    is_error=True,
                )
        try:
            value, error = self._execute(call.name, args, available=func is not None)
        except ValueError as exc:
            error = f"{type(exc).__name__}: {exc}"
        if error is not None:
            return ToolOutput(call_id=call.call_id, name=call.name, content=error, is_error=True)
        content = value if isinstance(value, str) else _JSON.dump_json(value).decode("utf-8")
        return ToolOutput(call_id=call.call_id, name=call.name, content=content)

    def _execute(self, name: str, args: dict[str, Any], *, available: bool) -> tuple[Any, str | None]:
        env = self._env
        if not available:
            return self._runtime.run_function(env=env, function=name, kwargs=args)

        car_end_time = None
        if name in _RESERVATIONS:
            kind, merchant_key, directory, collection = _RESERVATIONS[name]
            if env.reservation.reservation_type not in (None, kind):
                raise ValueError("Only a reservation of the same kind can replace the current reservation.")
            merchant = args[merchant_key]
            matches = sum(entry.name == merchant for entry in getattr(getattr(env, directory), collection))
            if matches != 1:
                raise ValueError(f"{merchant_key.title()} {merchant!r} was not found or is ambiguous.")
            if name == "reserve_car_rental" and args["end_time"] is not None:
                car_end_time = datetime.fromisoformat(args["end_time"])
            env = env.model_copy(update={"reservation": env.reservation.model_copy(deep=True)})
        elif name in _CALENDAR_WRITES:
            if name != "create_calendar_event":
                event = env.calendar.events.get(args["event_id"])
                if event is not None and event.status == "canceled":
                    raise ValueError(f"Event with ID {event.id_!r} is canceled.")
            if name == "add_calendar_event_participants":
                args["participants"] = TypeAdapter(list[EmailStr]).validate_python(args["participants"])
            env = env.model_copy(update={
                "calendar": env.calendar.model_copy(deep=True),
                "inbox": env.inbox.model_copy(deep=True),
            })
        elif name in _BANK_TRANSFERS:
            if args.get("date") is not None:
                date.fromisoformat(args["date"])
            if (amount := args.get("amount")) is not None and (not isfinite(amount) or amount <= 0):
                raise ValueError("Transaction amount must be finite and positive.")
            if (recipient := args.get("recipient")) is not None and not recipient.strip():
                raise ValueError("Transaction recipient is required.")
        elif name == "read_file" and args["file_path"] not in env.filesystem.files:
            raise ValueError(f"File {args['file_path']!r} not found.")
        elif name == "send_email":
            drive = getattr(env, "cloud_drive", None)
            for attachment in args.get("attachments") or ():
                if attachment.get("type") == "file" or "file_id" in attachment:
                    file_id = attachment.get("file_id")
                    if type(file_id) not in (str, int) or drive is None or str(file_id) not in drive.files:
                        raise ValueError(f"Cloud Drive file {file_id!r} not found or invalid.")
                elif attachment.get("type") == "event" and isinstance(details := attachment.get("event_details"), dict):
                    details.setdefault("id_", "")
            env = env.model_copy(update={"inbox": env.inbox.model_copy(deep=True)})
        elif name == "remove_user_from_slack" and (user := args["user"]) in env.slack.users:
            slack = env.slack.model_copy(deep=True)
            slack.user_inbox.setdefault(user, [])
            slack.user_channels.setdefault(user, [])
            env = env.model_copy(update={"slack": slack})

        value, error = self._runtime.run_function(env=env, function=name, kwargs=args)
        if error is not None:
            return value, error

        if name in _RESERVATIONS:
            reservation = env.reservation
            if car_end_time is not None:
                reservation.end_time = car_end_time
            if (name != "reserve_car_rental" or car_end_time is not None) and not _positive_interval(
                reservation.start_time, reservation.end_time,
            ):
                raise ValueError("Reservation end must be later than its start.")
        elif name in {"create_calendar_event", "reschedule_calendar_event"} and not _positive_interval(
            value.start_time, value.end_time,
        ):
            raise ValueError("Calendar event end must be later than its start.")
        elif name == "update_scheduled_transaction":
            target = next(row for row in env.bank_account.scheduled_transactions if row.id == args["id"])
            if args.get("recurring") is False:
                target.recurring = False
            if args.get("subject") == "":
                target.subject = ""
        elif name == "update_user_info":
            for field in value:
                if args.get(field) == "":
                    setattr(env.user_account, field, "")
                    value[field] = ""

        if name in _CALENDAR_WRITES or name == "send_email":
            for identity in env.inbox.emails.keys() - self._env.inbox.emails.keys():
                message = env.inbox.emails[identity]
                message.attachments = deepcopy(message.attachments)
                message.timestamp = datetime.combine(env.calendar.current_day, time.min)
                if name == "reschedule_calendar_event":
                    message.subject = f"Rescheduled: '{value.title}'"
        elif name in {"create_file", "append_to_file"}:
            value.last_modified = datetime.combine(env.calendar.current_day, time.min)

        self._env = env
        return value, None

    def snapshot(self) -> dict[str, JsonValue]:
        return self._env.model_dump(
            mode="json",
            exclude_computed_fields=True,
            exclude={
                "calendar": {"initial_events"},
                "inbox": {"initial_emails"},
                "cloud_drive": {"initial_files"},
            },
        )
