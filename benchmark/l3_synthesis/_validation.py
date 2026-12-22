"""Shared validation and model correction for the synthesis steps."""

import json
from collections.abc import Callable

from benchmark.data import require
from benchmark.l1_synthesis.client import Client


def object_keys(value, keys: set[str], label: str) -> None:
    require(isinstance(value, dict) and value.keys() == keys, f"{label}: expected keys {sorted(keys)}")


def text_list(value, label: str, *, minimum: int = 1) -> list[str]:
    require(
        isinstance(value, list) and len(value) >= minimum
        and all(isinstance(item, str) and item.strip() for item in value),
        f"{label}: expected an array of non-empty strings with at least {minimum} entries",
    )
    return value


def validate_retry_count(max_validation_retries: int) -> None:
    require(
        type(max_validation_retries) is int and max_validation_retries >= 0,
        "max_validation_retries must be a non-negative integer",
    )


async def ask_validated(
    client: Client, label: str, prompt: str, payload: dict, validate: Callable, retries: int,
):
    request = payload
    for attempt in range(retries + 1):
        response = None
        attempt_label = f"{label}-{attempt + 1}"
        try:
            response = await client.ask(attempt_label, prompt, request, cache=False)
            return validate(response)
        except ValueError as exc:
            with (client.output / "validation_retries.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps({"stage": client.stage, "label": attempt_label, "error": str(exc)}), file=stream)
            if attempt == retries:
                raise
            request = dict(payload, previous_response=response, correction=str(exc))
