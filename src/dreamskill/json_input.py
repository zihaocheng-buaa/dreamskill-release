"""Parse external JSON without accepting ambiguous keys or non-JSON constants."""

import json
from typing import Any


def model_json_text(text: str) -> str:
    """Unwrap one standalone JSON block. Never extract a fragment from prose."""
    body = text.strip()
    if body.startswith("```"):
        opening, _, rest = body.partition("\n")
        inner, _, closing = rest.rpartition("\n")
        if opening.strip().lower() in {"```", "```json"} and closing.strip() == "```":
            return inner.strip()
    return text


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def read_json(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except RecursionError as exc:
        raise ValueError("JSON input exceeds the maximum nesting depth") from exc
