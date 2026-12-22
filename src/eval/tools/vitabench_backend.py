"""Adapt VitaBench domain databases and toolkits without its model registry."""

from __future__ import annotations

import re
import sys
from collections import ChainMap
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from importlib import import_module
from io import StringIO
from threading import RLock
from typing import Literal

from pydantic import JsonValue, ValidationError

from ..types import EvalConfigError, ToolCall, ToolOutput, ToolSpec
from ._public_spec import public_tool_spec
from .base import VITABENCH_REPO, VitaBenchEnvSpec, coerce_tool_call, ensure_checkout, select_tool_names
from .vitabench_orders import VitaBenchOrders

_VITA_LOCK = RLock()
_VITA_ERROR_PREFIXES = (
    "error",
    "failed to ",
    "payment failed",
    "cancellation failed",
    "modification failed",
    "cannot ",
    "invalid ",
    "insufficient ",
    "no available ",
)
_VITA_ERROR_SUFFIXES = (
    " not found",
    " already exists",
    " already cancelled",
    " already cancelled.",
    " cannot be empty",
)
_VITA_ENTITY_ERROR_RE = re.compile(
    r"^(?:order|bookinfo|reservationinfo|room|shop|store|product|the (?:attraction|flight|train)|new date|seat|ticket|holiday|user)\b"
    r".*\b(?:not found|does not (?:exist|belong|support|have)|must be |is not in |already (?:exists|cancelled|paid|used)|is not an? \w+ order)\b",
    re.I,
)
_VITA_TICKET_LABEL_RE = re.compile(r"(AttractionProduct\([^\n]*?, quantity=(?:-?\d+|None), )attraction_id=")


def _is_vitabench_error(value: object) -> bool:
    if not isinstance(value, str) or "\n" in value:
        return False
    trimmed = value.strip()
    if trimmed.startswith("Order(order_id:"):
        return False
    lowered = trimmed.lower()
    if lowered.startswith("no ") and not lowered.startswith("no available "):
        return False
    if lowered.startswith(_VITA_ERROR_PREFIXES) or lowered.endswith(_VITA_ERROR_SUFFIXES):
        return True
    return bool(_VITA_ENTITY_ERROR_RE.search(trimmed))


_ORDER_DOMAINS = {
    "attraction": "ota",
    "flight": "ota",
    "hotel": "ota",
    "train": "ota",
    "instore": "instore",
    "delivery": "delivery",
}


class VitaBenchBackend:
    backend_name: Literal["vitabench"] = "vitabench"

    def __init__(self, spec: VitaBenchEnvSpec, allowed_tool_names: Sequence[str] | None = None) -> None:
        ensure_checkout("vita", variable="VITABENCH_REPO", default_repo=VITABENCH_REPO)
        try:
            from loguru import logger

            logger.disable("vita")
            with _VITA_LOCK:
                import dotenv.main

                original_load = dotenv.load_dotenv
                original_main_load = dotenv.main.load_dotenv
                try:
                    dotenv.load_dotenv = dotenv.main.load_dotenv = lambda *args, **kwargs: False
                    if "vita.config" not in sys.modules:
                        with redirect_stdout(StringIO()):
                            import_module("vita.config")
                    from vita.data_model.tasks import Location, Order, ProductBaseModel, StoreBaseModel
                    from vita.domains.delivery.data_model import DeliveryDB
                    from vita.domains.delivery.tools import DeliveryTools
                    from vita.domains.instore.data_model import InStoreDB
                    from vita.domains.instore.tools import InStoreTools
                    from vita.domains.ota.data_model import (
                        AttractionProduct, FlightProduct, HotelProduct, OTADB, TrainProduct,
                    )
                    from vita.domains.ota.tools import OTATools
                    from vita.environment.db import MergedDB
                    from vita.environment.environment import Environment
                    from vita.environment.toolkit import ToolKitBase
                    from vita.utils import utils
                    from vita.utils.schema_utils import get_global_language, set_global_language
                finally:
                    dotenv.load_dotenv = original_load
                    dotenv.main.load_dotenv = original_main_load
        except ImportError as exc:
            raise EvalConfigError(
                f"cannot load VitaBench tool runtime: {exc}. Install the l3 extra and VitaBench's tool dependencies."
            ) from exc
        except FileNotFoundError as exc:
            raise EvalConfigError(f"cannot load VitaBench configuration: {exc}") from exc

        self._language = spec.language
        self._get_language = get_global_language
        self._set_language = set_global_language
        self._serialize = Environment.to_json_str
        self._time_utils = utils
        self._product_base = ProductBaseModel
        self._registries = (
            Location.get_all,
            ProductBaseModel.get_all,
            ProductBaseModel.get_all_polymorphic,
            StoreBaseModel.get_all,
            StoreBaseModel.get_all_polymorphic,
            *(cls.get_all for base in (ProductBaseModel, StoreBaseModel) for cls in base.__subclasses__()),
        )
        self._registry_entries = [{} for _ in self._registries]
        domains = {
            "ota": (OTADB, OTATools),
            "instore": (InStoreDB, InStoreTools),
            "delivery": (DeliveryDB, DeliveryTools),
        }
        state = spec.initial_state
        flat_cross_domain = len(spec.domains) > 1 and state.keys().isdisjoint(domains)
        if len(spec.domains) == 1:
            states = {spec.domains[0]: state}
        elif flat_cross_domain:
            fields = {key for domain in spec.domains for key in domains[domain][0].model_fields}
            if unknown := state.keys() - fields:
                raise EvalConfigError(f"unknown fields in VitaBench initial_state: {sorted(unknown)}")
            states = {
                domain: {key: value for key, value in state.items() if key in domains[domain][0].model_fields}
                for domain in spec.domains
            }
        else:
            if set(state) != set(spec.domains):
                raise EvalConfigError("VitaBench initial_state domain keys must match domains")
            states = state

        with self._activate_runtime():
            self._dbs = {}
            toolkits = []
            for domain in spec.domains:
                db_type, toolkit_type = domains[domain]
                domain_state = states[domain]
                if not isinstance(domain_state, dict):
                    raise EvalConfigError(f"VitaBench {domain} initial_state must be an object")
                try:
                    db = db_type.model_validate(deepcopy({"orders": {}, **domain_state}))
                except ValidationError as exc:
                    raise EvalConfigError(f"invalid VitaBench {domain} initial_state: {exc}") from exc
                if domain == "ota":
                    for catalog in (db.attractions, db.flights, db.hotels, db.trains):
                        for listing in catalog.values():
                            for product in listing.products:
                                if "quantity" not in product.model_fields_set:
                                    product.quantity = None
                if flat_cross_domain and db.orders:
                    domain_orders = {}
                    for order_id, order in db.orders.items():
                        owner = _ORDER_DOMAINS[order.order_type]
                        if owner == domain:
                            domain_orders[order_id] = order
                        elif owner not in spec.domains:
                            raise EvalConfigError(f"VitaBench initial_state order {order_id!r} requires domain {owner!r}")
                    db.orders = domain_orders
                self._dbs[domain] = db
                toolkits.append(toolkit_type(db))

            self._seed_ota_products = {}
            if "ota" in self._dbs:
                self._restore_ota_products({
                    "attraction": AttractionProduct, "flight": FlightProduct,
                    "hotel": HotelProduct, "train": TrainProduct,
                })

            self._domain_toolkits = dict(zip(self._dbs, toolkits, strict=True))
            self._orders = VitaBenchOrders(Order, self._domain_toolkits)
            if len(toolkits) == 1:
                self._toolkit = toolkits[0]
            else:
                merged_db = MergedDB()
                for db in self._dbs.values():
                    merged_db.add_db(db)
                merged_db.orders = ChainMap(*(db.orders for db in self._dbs.values() if db.orders is not None))
                self._toolkit = ToolKitBase(merged_db)
                tool_names = set(self._toolkit.tools)
                for toolkit in toolkits:
                    for name, method in toolkit.tools.items():
                        if name not in tool_names:
                            setattr(self._toolkit, name, method)
                            tool_names.add(name)

            tools = self._toolkit.get_tools()
            names = select_tool_names(tools, allowed_tool_names, backend=self.backend_name)
            self._tools = {name: tools[name] for name in names}
            methods = self._toolkit.tools
            self._methods = {name: methods[name] for name in names}
            self._specs = tuple(
                ToolSpec.model_validate(tool.openai_schema["function"]) for tool in self._tools.values()
            )

    @contextmanager
    def _preserve_catalog_registry(self) -> Iterator[None]:
        registries = [(lookup(), lookup().copy()) for lookup in self._registries]
        try:
            yield
        finally:
            for registry, catalog in registries:
                registry.clear()
                registry.update(catalog)

    def _restore_ota_products(self, product_types) -> None:
        """Restore native products while keeping the order copies out of catalog lookups."""
        with self._preserve_catalog_registry():
            for order in (self._dbs["ota"].orders or {}).values():
                product_type = product_types.get(order.order_type)
                if product_type is None:
                    continue
                for index, product in enumerate(order.products):
                    if not isinstance(product, dict) or "date" not in product:
                        continue
                    try:
                        typed = product_type.model_validate(product)
                    except ValidationError as exc:
                        raise EvalConfigError(f"invalid VitaBench product in order {order.order_id!r}: {exc}") from exc
                    self._seed_ota_products[(order.order_id, index)] = (
                        typed, product, typed.model_dump(mode="json"),
                    )
                    order.products[index] = typed

    def business_clock(self) -> dict[str, JsonValue]:
        """Read the time bases of the toolkits that service this session."""
        def clock(toolkit):
            if toolkit.db.time:
                source = "database.time"
            elif self._time_utils.global_time is not None:
                source = "vitabench.global_time"
            else:
                source = "system_local_time"
            return {"source": source, "time": toolkit.get_now("%Y-%m-%d %H:%M:%S")}

        with _VITA_LOCK:
            if len(self._domain_toolkits) == 1:
                return clock(self._toolkit)
            return {
                "domains": {name: clock(toolkit) for name, toolkit in self._domain_toolkits.items()},
                "merged": clock(self._toolkit),
            }

    @contextmanager
    def _activate_runtime(self) -> Iterator[None]:
        """Use this session's data in VitaBench's thread-local lookup tables."""
        with _VITA_LOCK:
            registries = [lookup() for lookup in self._registries]
            previous = [registry.copy() for registry in registries]
            language = self._get_language()
            try:
                if language != self._language:
                    self._set_language(self._language)
                for registry, entries in zip(registries, self._registry_entries, strict=True):
                    registry.clear()
                    registry.update(entries)
                yield
            finally:
                self._registry_entries = [registry.copy() for registry in registries]
                for registry, entries in zip(registries, previous, strict=True):
                    registry.clear()
                    registry.update(entries)
                if language != self._language:
                    self._set_language(language)

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(public_tool_spec(tool) for tool in self._specs)

    def _call_native(self, name, args):
        method = self._methods[name]
        db = method.__self__.db
        if name == "hotel_search_recommend" and not args.get("key_words"):
            city = args["city_name"]
            if not city.strip():
                raise ValueError("City name cannot be empty")
            matches = [str(hotel) for hotel in db.hotels.values() if self._time_utils.fuzzy_match(city, hotel.location.address)]
            return "\n".join(matches[:50]) or "No hotels found matching the criteria."
        if db is self._dbs.get("instore"):
            for key, table in (("book_id", db.books), ("reservation_id", db.reservations)):
                if key not in args or args[key] is None:
                    continue
                record = table.get(args[key])
                if record is None or record.customer_id != db.user_id:
                    raise ValueError(f"Record {args[key]} is not available to this account")
                if name in {"instore_modify_reservation", "instore_cancel_reservation"} and record.status != "unconsumed":
                    raise ValueError(f"Reservation {args[key]} cannot be changed. Current status: {record.status}")
                if name == "instore_cancel_book" and record.status not in {"paid", "unpaid"}:
                    raise ValueError(f"Booking {args[key]} cannot be cancelled. Current status: {record.status}")
                if name == "instore_modify_reservation":
                    args.setdefault("customer_count", record.customer_count)
            if name == "instore_reservation":
                shop = db.shops.get(args["shop_id"])
                if shop is None or not shop.enable_reservation:
                    raise ValueError(f"Shop {args['shop_id']} does not support service reservations")
            if name in {"instore_book", "instore_reservation", "instore_modify_reservation"}:
                if args.get("customer_count", 1) <= 0:
                    raise ValueError("Customer count must be positive")
        if name in {"get_delivery_product_info", "delivery_product_search_recommend"}:
            with self._preserve_catalog_registry():
                for store in db.stores.values():
                    for product in store.products:
                        product.register_instance()
                        product.register_polymorphic_instance(self._product_base)
                return method.__wrapped__(method.__self__, **args)

        def native(**values):
            if db is self._dbs.get("ota") and name.startswith("create_"):
                with self._preserve_catalog_registry():
                    return method.__wrapped__(method.__self__, **values)
            return method.__wrapped__(method.__self__, **values)

        return self._orders.apply(name, args, native)

    def call(
        self,
        call_or_name: ToolCall | str,
        arguments: Mapping[str, JsonValue] | None = None,
        *,
        call_id: str = "call",
    ) -> ToolOutput:
        call = coerce_tool_call(call_or_name, arguments, call_id=call_id)
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolOutput(
                call_id=call.call_id, name=call.name, content=f"Error: tool {call.name!r} is not available", is_error=True,
            )
        try:
            call_args = deepcopy(call.arguments)
            tool.params.model_validate(call_args, strict=True, extra="forbid")
            with self._activate_runtime():
                value = self._call_native(call.name, call_args)
            if isinstance(value, str) and call.name in {
                "get_ota_attraction_info", "create_attraction_order", "get_attraction_order_detail", "get_user_all_orders",
            }:
                value = _VITA_TICKET_LABEL_RE.sub(r"\1ticket_id=", value)
            return ToolOutput(
                call_id=call.call_id, name=call.name, content=self._serialize(value),
                is_error=_is_vitabench_error(value),
            )
        except Exception as exc:
            return ToolOutput(call_id=call.call_id, name=call.name, content=f"Error: {exc}", is_error=True)

    def snapshot(self) -> dict[str, JsonValue]:
        with _VITA_LOCK:
            snapshots = {domain: db.model_dump(mode="json") for domain, db in self._dbs.items()}
            if self._seed_ota_products:
                orders = self._dbs["ota"].orders or {}
                for (order_id, index), (typed, serialized, validated) in self._seed_ota_products.items():
                    order = orders.get(order_id)
                    if order is None or index >= len(order.products) or order.products[index] is not typed:
                        continue
                    exported = snapshots["ota"]["orders"][order_id]["products"][index]
                    changes = {key: value for key, value in exported.items() if value != validated[key]}
                    snapshots["ota"]["orders"][order_id]["products"][index] = deepcopy(serialized) | changes
            if "ota" in snapshots:
                self._orders.export_payments(snapshots["ota"]["orders"])
            if len(snapshots) == 1:
                return next(iter(snapshots.values()))
            return snapshots
