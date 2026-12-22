"""VitaBench order changes that must preserve inventory and payment history."""

import re
from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal


_OTA = {"hotel": "room_id", "attraction": "ticket_id", "train": "seat_id", "flight": "seat_id"}
_OTA_SPEC = {"hotel": "room_type", "attraction": "ticket_type", "train": "seat_type", "flight": "seat_type"}
_CREATE_TYPES = {f"create_{kind}_order": kind for kind in (*_OTA, "delivery")} | {"create_instore_product_order": "instore"}
_CANCEL_TYPES = {f"cancel_{kind}_order": kind for kind in (*_OTA, "delivery")} | {"instore_cancel_order": "instore"}
_ACTIVE = {"unpaid", "paid"}
_DATETIME = "%Y-%m-%d %H:%M:%S"


def _line_field(line, field):
    return line.get(field) if isinstance(line, dict) else getattr(line, field, None)


def _amount(value):
    return Decimal(str(value))


def _check_same_day_departure(date, departure_time, now):
    if date != now[:10]:
        return
    scheduled = re.fullmatch(r"(?:(\d{4}-\d{2}-\d{2})[ T])?(\d{2}:\d{2}(?::\d{2})?)", departure_time)
    if scheduled is None or scheduled[1] not in (None, date):
        return
    try:
        departure = datetime.fromisoformat(f"{date} {scheduled[2]}")
        current = datetime.strptime(now, _DATETIME)
    except ValueError:
        return
    if departure < current:
        raise ValueError(f"The departure time on {date} has already passed")


class VitaBenchOrders:
    def __init__(self, order_type, toolkits):
        self._order_type = order_type
        self._toolkits = toolkits
        self._payments: dict[str, dict[str, float]] = {}

    def _toolkit(self, kind):
        return self._toolkits["ota" if kind in _OTA else kind]

    def _catalog(self, kind, store_id):
        db = self._toolkit(kind).db
        table = "stores" if kind == "delivery" else "shops" if kind == "instore" else f"{kind}s"
        return getattr(db, table).get(store_id)

    def _order(self, kind, order_id):
        db = self._toolkit(kind).db
        order = (db.orders or {}).get(order_id)
        if order is None or order.order_type != kind or order.user_id != db.user_id:
            raise ValueError(f"Order {order_id} is not available to this account")
        return order

    def _find_product(self, kind, store, product_id, date=None, *, specification=None):
        owner_field = {"delivery": "store_id", "instore": "shop_id"}.get(kind)
        matches = [product for product in store.products if product.product_id == product_id
                   and (date is None or product.date == date)
                   and (specification is None or getattr(product, _OTA_SPEC[kind]) == specification)
                   and (owner_field is None or getattr(product, owner_field) == store.store_id)]
        if len(matches) != 1:
            raise ValueError(f"Product {product_id} does not uniquely identify an item at {store.store_id}")
        return matches[0]

    def _new_order(self, kind, store_id, user_id, products, *, now, **fields):
        db = self._toolkit(kind).db
        order_id = db.assign_order_id(kind, user_id)
        candidate = order_id
        suffix = 2
        while any(candidate in (kit.db.orders or {}) for kit in self._toolkits.values()):
            candidate = f"{order_id}-{suffix}"
            suffix += 1
        return self._order_type(
            order_id=candidate, order_type=kind, user_id=user_id, store_id=store_id, products=products,
            total_price=float(sum(_amount(product.price) * product.quantity for product in products)),
            create_time=now, update_time=now, status="unpaid", **fields,
        )

    def _create(self, kind, args, native):
        toolkit = self._toolkit(kind)
        db = toolkit.db
        if db.orders is None:
            raise ValueError("Order data is not available")
        if not args["user_id"] or args["user_id"] != db.user_id:
            raise ValueError("User ID does not match the current account")
        store_id = args[{"delivery": "store_id", "instore": "shop_id"}.get(kind, f"{kind}_id")]
        store = self._catalog(kind, store_id)
        if store is None:
            raise ValueError(f"Store {store_id} not found")
        now = toolkit.get_now(_DATETIME)
        if kind in _OTA:
            item = self._find_product(kind, store, args[_OTA[kind]], args.get("date"))
            if item.quantity is None:
                raise ValueError(f"Inventory is not available for product {item.product_id}")
            if item.date < now[:10]:
                raise ValueError(f"Product {item.product_id} is for a past date")
            if kind in {"train", "flight"}:
                _check_same_day_departure(item.date, store.departure_time, now)
            quantity = item.quantity
            order_count = len(db.orders)
            try:
                return native(**args)
            finally:
                if len(db.orders) == order_count:
                    item.quantity = quantity
        fields = {}
        if kind == "delivery":
            ids, counts = args["product_ids"], args["product_cnts"]
            attributes = args.get("attributes") or []
            if not ids or len(ids) != len(counts):
                raise ValueError("Provide at least one product and one quantity per product")
            if len(attributes) > len(ids):
                raise ValueError("Provide at most one attribute entry per product")
        else:
            ids = [args["product_id"]]
            counts = [args.get("quantity", 1)]
        if any(count <= 0 for count in counts):
            raise ValueError("Order quantities must be positive")
        catalog = {pid: self._find_product(kind, store, pid) for pid in dict.fromkeys(ids)}
        required = Counter()
        for pid, count in zip(ids, counts, strict=True):
            required[pid] += count
        for pid, count in required.items():
            item = catalog[pid]
            if item.quantity is None or item.quantity < count:
                raise ValueError(f"Insufficient inventory for product {pid}")
            if kind == "instore":
                dates = [match[1] for tag in item.tags if (match := re.fullmatch(r"valid on (\d{4}-\d{2}-\d{2})", tag, re.I))]
                if dates and max(dates) < now[:10]:
                    raise ValueError(f"Product {pid} has expired")
        products = []
        for index, (pid, count) in enumerate(zip(ids, counts, strict=True)):
            update = {"quantity": count}
            if kind == "delivery":
                update["attributes"] = attributes[index] if index < len(attributes) else ""
            products.append(catalog[pid].model_copy(deep=True, update=update))
        if kind == "delivery":
            dispatch = datetime.strptime(args["dispatch_time"], _DATETIME)
            if dispatch < datetime.strptime(now, _DATETIME):
                raise ValueError("Dispatch time must not be in the past")
            address = args["address"]
            if not address.strip():
                raise ValueError("Delivery address cannot be empty")
            longitude, latitude = toolkit.address_to_longitude_latitude(address)
            distance = toolkit.longitude_latitude_to_distance(longitude, latitude, store.location.longitude,
                                                             store.location.latitude)
            shipping_time = toolkit.delivery_distance_to_time(distance)
            fields = {"location": {"address": address, "longitude": longitude, "latitude": latitude},
                      "dispatch_time": args["dispatch_time"], "shipping_time": shipping_time,
                      "delivery_time": (dispatch + timedelta(minutes=shipping_time)).strftime(_DATETIME),
                      "note": args.get("note", "")}
        order = self._new_order(kind, store_id, args["user_id"], products, now=now, **fields)
        content = repr(order)
        db.orders[order.order_id] = order
        for pid, count in required.items():
            catalog[pid].quantity -= count
        return content

    def _release_lines(self, order):
        kind = order.order_type
        store = self._catalog(kind, order.store_id)
        if store is None:
            return []
        lines = []
        for line in order.products:
            product_id = _line_field(line, "product_id")
            quantity, date = _line_field(line, "quantity"), _line_field(line, "date")
            if not product_id or type(quantity) is not int or quantity <= 0:
                continue
            specification = _line_field(line, _OTA_SPEC[kind]) if kind in _OTA_SPEC else None
            try:
                item = self._find_product(kind, store, product_id, date, specification=specification)
            except ValueError:
                continue
            if item.quantity is not None:
                lines.append((item, quantity))
        return lines

    def _change_ota(self, kind, order, new_date):
        if order.status != "paid":
            raise ValueError(f"Only paid orders can be modified. Current status: {order.status}")
        if len(order.products) != 1:
            raise ValueError(f"Only single {kind} ticket order modification is supported")
        old = order.products[0]
        quantity = _line_field(old, "quantity")
        if type(quantity) is not int or quantity <= 0:
            raise ValueError("Order does not have a valid booked quantity")
        store = self._catalog(kind, order.store_id)
        if store is None:
            raise ValueError(f"Store {order.store_id} not found")
        now = self._toolkit(kind).get_now(_DATETIME)
        datetime.strptime(new_date, "%Y-%m-%d")
        if new_date < now[:10]:
            raise ValueError("New departure date must not be in the past")
        _check_same_day_departure(new_date, store.departure_time, now)
        if new_date == _line_field(old, "date"):
            return "Modification successful, price difference: 0.0. Departure date unchanged."
        products = [p for p in store.products if p.date == new_date and p.seat_type == _line_field(old, "seat_type")]
        if len(products) != 1:
            raise ValueError(f"New date {new_date} does not have a unique matching seat type")
        target, = products
        if target.quantity is None:
            raise ValueError(f"Inventory is not available for product {target.product_id} on {new_date}")
        if target.quantity < quantity:
            raise ValueError(f"Insufficient seat inventory on {new_date}. Available: {target.quantity}, Required: {quantity}")
        old_total = _amount(order.total_price)
        new_total = _amount(target.price) * quantity
        diff = new_total - old_total
        paid = float(min(old_total, new_total))
        pending = float(max(diff, 0))
        refund = float(max(-diff, 0))
        lines = self._release_lines(order)
        order.products = [target.model_copy(deep=True, update={"quantity": quantity})]
        order.total_price = float(new_total)
        order.update_time = now
        order.status = "unpaid" if diff > 0 else "paid"
        self._payments[order.order_id] = {"paid_balance": paid, "pending_supplement": pending, "refund_amount": refund}
        for item, count in lines:
            item.quantity += count
        target.quantity -= quantity
        if diff > 0:
            return f"Modification successful, need to pay additional amount: {pending}. Paid balance: {paid}."
        return f"Modification successful, price difference: {float(diff)}, refund amount: {refund}."

    def _cancel(self, kind, order):
        if order.status not in _ACTIVE:
            raise ValueError(f"Order {order.order_id} cannot be cancelled. Current status: {order.status}")
        lines = self._release_lines(order)
        order.update_time = self._toolkit(kind).get_now(_DATETIME)
        paid = self._payments.get(order.order_id, {}).get("paid_balance", order.total_price if order.status == "paid" else 0)
        order.status = "cancelled"
        for item, count in lines:
            item.quantity += count
        if kind in _OTA:
            self._payments[order.order_id] = {"paid_balance": 0, "pending_supplement": 0, "refund_amount": paid}
            return f"Cancellation successful, refund amount: {paid}"
        return (f"Order {order.order_id} has been cancelled." if kind == "delivery"
                else f"Order {order.order_id} is cancelled.")

    def apply(self, name, args, native):
        if name in _CREATE_TYPES:
            return self._create(_CREATE_TYPES[name], args, native)
        if name in _CANCEL_TYPES or name in {"modify_train_order", "modify_flight_order", "modify_delivery_order"}:
            kind = _CANCEL_TYPES.get(name, name.split("_")[1])
            toolkit = self._toolkit(kind)
            if "user_id" in args and args["user_id"] != toolkit.db.user_id:
                raise ValueError("User ID does not match the current account")
            order = self._order(kind, args["order_id"])
            if kind == "delivery":
                if order.status not in _ACTIVE:
                    raise ValueError(f"Order {order.order_id} cannot be changed. Current status: {order.status}")
                if order.dispatch_time and order.dispatch_time < toolkit.get_now(_DATETIME):
                    raise ValueError(f"Order {order.order_id} has already reached its dispatch time")
            if name in _CANCEL_TYPES:
                return self._cancel(kind, order)
            if kind in _OTA:
                return self._change_ota(kind, order, args["new_date"])
        if name == "get_user_all_orders":
            if all(kit.db.orders is None for kit in self._toolkits.values()):
                raise ValueError("Order data is not available")
            return "\n".join(repr(order) for kit in self._toolkits.values() for order in (kit.db.orders or {}).values()
                             if order.user_id == kit.db.user_id)
        if "order_id" in args and name.startswith(("pay_", "get_")):
            kind = name.split("_")[1]
            order = self._order(kind, args["order_id"])
            if name.startswith("pay_") and order.order_id in self._payments and kind in _OTA and order.status == "unpaid":
                due = self._payments[order.order_id]["pending_supplement"]
                content = native(**args)
                if order.status == "paid":
                    self._payments[order.order_id] = {"paid_balance": order.total_price, "pending_supplement": 0, "refund_amount": 0}
                    return f"Payment successful, additional amount paid: {due}"
                return content
            if name.endswith("_order_detail") and kind in _OTA and order.order_id in self._payments:
                amounts = self._payments[order.order_id]
                return (f"{native(**args)}\nPaid balance: {amounts['paid_balance']}; "
                        f"pending supplement: {amounts['pending_supplement']}.")
        return native(**args)

    def export_payments(self, orders):
        for order_id, amounts in self._payments.items():
            orders[order_id].update(amounts)
