"""Sparse differences between JSON-compatible tool environment snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from pydantic import JsonValue

_ENTITY_ID_KEYS = (
    "id",
    "id_",
    "order_id",
    "reservation_id",
    "book_id",
    "product_id",
    "room_id",
    "seat_id",
    "ticket_id",
    "hotel_id",
    "flight_id",
    "train_id",
    "attraction_id",
    "shop_id",
    "store_id",
)


def _pair_entity_maps(
    old: list[JsonValue],
    new: list[JsonValue],
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]] | None:
    combined = [*old, *new]
    if not combined or not all(isinstance(item, dict) for item in combined):
        return None
    old_dicts = [item for item in old if isinstance(item, dict)]
    new_dicts = [item for item in new if isinstance(item, dict)]
    all_dicts = [*old_dicts, *new_dicts]
    for id_key in _ENTITY_ID_KEYS:
        if all(id_key in d and isinstance(d[id_key], (str, int)) and not isinstance(d[id_key], bool) for d in all_dicts):
            old_keys = [str(d[id_key]) for d in old_dicts]
            new_keys = [str(d[id_key]) for d in new_dicts]
            if len(old_keys) == len(set(old_keys)) and len(new_keys) == len(set(new_keys)):
                return (
                    dict(zip(old_keys, old_dicts, strict=True)),
                    dict(zip(new_keys, new_dicts, strict=True)),
                )
    return None


def _is_unique_scalar_list(items: list[JsonValue]) -> bool:
    if not all(isinstance(item, (str, int, bool)) or item is None for item in items):
        return False
    tagged = [(type(item), item) for item in items]
    return len(tagged) == len(set(tagged))


def _diff_lists(old: list[JsonValue], new: list[JsonValue]) -> dict[str, Any]:
    paired = _pair_entity_maps(old, new)
    if paired is not None:
        return compute_env_diff(paired[0], paired[1])
    if (old or new) and _is_unique_scalar_list(old) and _is_unique_scalar_list(new):
        old_tags = {(type(item), item) for item in old}
        new_tags = {(type(item), item) for item in new}
        added = [deepcopy(item) for item in new if (type(item), item) not in old_tags]
        removed = [deepcopy(item) for item in old if (type(item), item) not in new_tags]
        out: dict[str, Any] = {}
        if added:
            out["added"] = added
        if removed:
            out["removed"] = removed
        if out:
            return out
    if len(new) > len(old) and new[: len(old)] == old:
        return {"added": {str(index): deepcopy(new[index]) for index in range(len(old), len(new))}}
    return {"changed": {"before": deepcopy(old), "after": deepcopy(new)}}


def compute_env_diff(
    before: Mapping[str, JsonValue],
    after: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    """Group changes by operation while preserving entity and set semantics on lists."""
    changes: dict[str, dict[str, JsonValue]] = {"added": {}, "removed": {}, "changed": {}}
    for key in sorted(before.keys() | after.keys()):
        if key not in before:
            changes["added"][key] = deepcopy(after[key])
        elif key not in after:
            changes["removed"][key] = deepcopy(before[key])
        else:
            old, new = before[key], after[key]
            if isinstance(old, dict) and isinstance(new, dict):
                nested = compute_env_diff(old, new)
            elif isinstance(old, list) and isinstance(new, list):
                if old == new:
                    continue
                nested = _diff_lists(old, new)
            elif type(old) is not type(new) or old != new:
                nested = {"changed": {"before": deepcopy(old), "after": deepcopy(new)}}
            else:
                continue
            for operation, value in nested.items():
                changes[operation][key] = value
    return {operation: values for operation, values in changes.items() if values}
