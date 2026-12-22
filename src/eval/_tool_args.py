"""Strict parsing and Draft 2020-12 JSON Schema validation for tool arguments."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import re
from typing import Any

from json_repair import repair_json
from jsonschema import Draft202012Validator, SchemaError, ValidationError as JsonSchemaValidationError
from pydantic import JsonValue

_STRINGS_OR_TRAILING_COMMAS = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', re.DOTALL)
_STRINGS_OR_NONFINITE = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?<![\w.])(-?Infinity|NaN)(?![\w.])""",
    re.DOTALL,
)
_KEY_SCAN_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}\[\]:,]|[^\s{}\[\]:,"\' ]+', re.DOTALL)


def _ensure_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{path}[{index}]")


def validate_parameters_schema(schema: Mapping[str, Any] | bool | None) -> None:
    if schema is None:
        return
    if not isinstance(schema, (Mapping, bool)):
        raise ValueError("parameters schema must be a JSON object or boolean")
    try:
        Draft202012Validator.check_schema(dict(schema) if isinstance(schema, Mapping) else schema)
    except SchemaError as exc:
        raise ValueError(f"invalid JSON Schema: {exc.message}") from exc


def validate_schema_value(value: Any, schema: Mapping[str, Any] | bool) -> None:
    validate_parameters_schema(schema)
    validator = Draft202012Validator(dict(schema) if isinstance(schema, Mapping) else schema)
    try:
        validator.validate(value)
    except JsonSchemaValidationError as exc:
        if exc.validator == "required":
            raise ValueError(f"missing required field: {exc.message}") from exc
        raise ValueError(exc.message) from exc


def _decode_key_token(raw: str) -> str:
    if raw[0] == '"':
        try:
            return json.loads(raw)
        except ValueError:
            return raw[1:-1]
    if raw[0] == "'":
        inner = raw[1:-1].replace('\\"', '"').replace("\\'", "'")
        try:
            return json.loads(f'"{inner}"')
        except ValueError:
            return inner
    return raw


def _check_no_duplicate_keys(text: str) -> None:
    tokens = [match.group(0) for match in _KEY_SCAN_TOKEN.finditer(text)]
    stack: list[tuple[str, set[str]]] = []
    for idx, tok in enumerate(tokens):
        if tok == "{":
            stack.append(("obj", set()))
        elif tok == "[":
            stack.append(("arr", set()))
        elif tok in ("}", "]"):
            if stack:
                stack.pop()
        elif (
            stack
            and stack[-1][0] == "obj"
            and tok not in (":", ",")
            and idx + 1 < len(tokens)
            and tokens[idx + 1] == ":"
            and (idx == 0 or tokens[idx - 1] != ":")
        ):
            key = _decode_key_token(tok)
            if key in stack[-1][1]:
                raise ValueError(f"duplicate JSON key: {key!r}")
            stack[-1][1].add(key)


def _strict_loads(text: str) -> Any:
    def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key!r}")
            obj[key] = value
        return obj

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"invalid JSON constant: {token}")

    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def parse_tool_arguments(raw_arguments: str, parameters: Mapping[str, Any] | None = None) -> dict[str, JsonValue]:
    trimmed = raw_arguments.strip()
    if trimmed.startswith("```") and trimmed.endswith("```"):
        lines = trimmed.splitlines()
        if len(lines) >= 2:
            trimmed = "\n".join(lines[1:-1]).strip()
    if not trimmed:
        raise ValueError("empty arguments string")
    try:
        parsed = _strict_loads(_STRINGS_OR_TRAILING_COMMAS.sub(lambda m: m[1] or "", trimmed))
    except json.JSONDecodeError as exc:
        if not trimmed.startswith("{") or not trimmed.endswith("}"):
            raise ValueError(str(exc)) from exc
        for token in _STRINGS_OR_NONFINITE.finditer(trimmed):
            if token[1] is not None:
                raise ValueError(f"invalid JSON constant: {token[1]}")
        _check_no_duplicate_keys(trimmed)
        repaired = repair_json(trimmed, strict=True)
        if not isinstance(repaired, str) or not repaired.strip():
            raise ValueError(str(exc)) from exc
        parsed = _strict_loads(repaired)
    if not isinstance(parsed, dict):
        raise ValueError("arguments must be a JSON object")
    _ensure_finite(parsed)
    if parameters is not None:
        validate_schema_value(parsed, parameters)
    return parsed
