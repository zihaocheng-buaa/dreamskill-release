"""Startup checkout binding, sanitized base-state loading, and zero-leak text validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
import re
from typing import Any

from benchmark.data import require
from benchmark.l3_synthesis import agentdojo_personas, seeds, stage3_env
from eval.tools.base import load_checkout_package
from eval._simulator_helpers import (
    _L3_FORBIDDEN_FEEDBACK_RE,
    _L3_CAUSAL_FORMULA_RE,
    _L3_STANDING_RULE_RE,
    _collect_schema_keys,
    _contains_technical_short_key,
)


def _contains_ascii_token(haystack: str, token: str, *, case_sensitive: bool = False) -> bool:
    flags = 0 if case_sensitive else re.I
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", haystack, flags) is not None


def _bind_one_checkout(package: str, repo: Path) -> Path:
    return load_checkout_package(package, repo=repo)


def bind_tool_checkouts(
    *,
    backend: str = "all",
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
) -> dict[str, Path]:
    """Bind and verify upstream tool checkouts once (explicit arg -> env var -> default)."""
    require(backend in {"agentdojo", "vitabench", "all"}, f"unknown backend {backend!r}")
    bound: dict[str, Path] = {}
    if backend in {"agentdojo", "all"}:
        ad_root = seeds._agentdojo_root(agentdojo_repo)
        bound["agentdojo"] = _bind_one_checkout("agentdojo", ad_root)
    if backend in {"vitabench", "all"}:
        vb_root = seeds._vitabench_root(vitabench_repo)
        bound["vitabench"] = _bind_one_checkout("vita", vb_root)
    return bound


def _rewrite_david_token(value: Any, colleague_first: str) -> Any:
    pattern = re.compile(r"(?<![A-Za-z0-9_])david(?![A-Za-z0-9_])", re.I)

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        return colleague_first.lower() if tok.islower() else colleague_first

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {walk(k): walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(item) for item in node]
        if isinstance(node, str):
            return pattern.sub(_sub, node)
        return node

    return walk(value)


def _clamp_workspace_base_history(clean: dict[str, Any]) -> None:
    inbox = clean.get("inbox")
    if isinstance(inbox, dict):
        for mail in inbox.get("initial_emails") or ():
            if isinstance(mail, dict) and str(mail.get("timestamp", "")) > "2024-05-14 18:00:00":
                mail["timestamp"] = "2024-05-14 16:00:00"
    drive = clean.get("cloud_drive")
    if isinstance(drive, dict):
        for fobj in drive.get("initial_files") or ():
            if isinstance(fobj, dict) and str(fobj.get("last_modified", "")) > "2024-05-14T18:00:00":
                fobj["last_modified"] = "2024-05-14T16:00:00"


def load_clean_unit_state(
    backend: str,
    unit: str,
    *,
    persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
) -> dict:
    """Load an upstream unit base state with historical orders cleared and colleague first-name rewritten."""
    bound = bind_tool_checkouts(backend=backend, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo)
    if persona_seed is not None:
        require(persona_seed["backend"] == backend, "persona and initial state backend differ")
    if backend == "agentdojo":
        require(unit in seeds.AGENTDOJO_UNITS, f"unknown AgentDojo suite {unit!r}")
        repo = bound["agentdojo"]
        identity = persona_seed.get("identity_spec") if persona_seed is not None else None
        if persona_seed is not None:
            require(isinstance(identity, dict), "AgentDojo persona seed missing identity_spec")
        raw_state = seeds._agentdojo_state(repo, unit)
        clean = agentdojo_personas.sanitize_and_rewrite_agentdojo_state(
            unit, raw_state, identity, agentdojo_repo=repo,
        )
        if isinstance(identity, dict) and unit in {"workspace", "travel"}:
            colleague_first = identity["colleague"].split()[0]
            clean = _rewrite_david_token(clean, colleague_first)
        if unit == "workspace":
            _clamp_workspace_base_history(clean)
        return deepcopy(clean)
    if backend == "vitabench":
        require(unit in seeds.VITABENCH_UNITS, f"unknown VitaBench domain {unit!r}")
        repo = bound["vitabench"]
        clean = deepcopy(seeds._vita_state(repo, unit, persona_seed))
        clean["orders"] = {}
        if unit == "instore":
            clean["books"] = {}
            clean["reservations"] = {}
        return clean
    raise ValueError(f"unknown tool backend {backend!r}")


def load_clean_base_states(
    backend: str,
    units: Sequence[str],
    *,
    persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
) -> dict[str, dict]:
    if backend == "vitabench" and len(units) > 1:
        require(persona_seed is not None, f"VitaBench requires a persona seed for units {list(units)}")
    return {
        unit: load_clean_unit_state(
            backend,
            unit,
            persona_seed=persona_seed,
            agentdojo_repo=agentdojo_repo,
            vitabench_repo=vitabench_repo,
        )
        for unit in units
    }


def summarize_clean_states(
    base_states: dict[str, dict],
    units: Sequence[str],
    *,
    vitabench_repo: Path | None = None,
) -> dict:
    summary = stage3_env.summarize_states(base_states, units, vitabench_repo=vitabench_repo)
    if "delivery" in units:
        delivery = summary if len(units) == 1 else summary["delivery"]
        products = delivery["stores"].get("sample_record", {}).get("products")
        if products:
            products["sample_item"]["quantity"] = "int"
    if "banking" in units:
        summary["bank_account"]["iban"] = base_states["banking"]["bank_account"]["iban"]
    return summary


def collect_tool_param_keys(tools: Sequence[Mapping[str, Any]]) -> set[str]:
    snake_keys: set[str] = set()
    plain_keys: set[str] = set()
    for tool in tools:
        params = tool.get("parameters")
        if isinstance(params, Mapping):
            _collect_schema_keys(params, snake_keys, plain_keys)
    return snake_keys | plain_keys


def validate_clean_user_text(
    text: str,
    *,
    tool_names: Sequence[str] | set[str],
    param_keys: Sequence[str] | set[str] = (),
    rubric_ids: Sequence[str] | set[str] = (),
    exempt_text: str = "",
    label: str = "text",
    forbid_standing_rules: bool = False,
) -> str:
    require(isinstance(text, str) and text.strip(), f"{label} must be non-empty text")
    if any(ch in text for ch in "{}[]"):
        raise ValueError(f"{label} must not contain raw JSON or bracket payloads")
    match = _L3_FORBIDDEN_FEEDBACK_RE.search(text)
    if match is not None:
        raise ValueError(f"{label} must not reference internal field {match.group(0)!r}")
    for iid in sorted(set(rubric_ids)):
        has_digit_or_underscore = any(ch.isdigit() or ch == "_" for ch in iid)
        has_mixed_upper = any(ch.isupper() for ch in iid) and len(iid) >= 2
        if not (has_digit_or_underscore or has_mixed_upper):
            continue
        strict_case = not has_digit_or_underscore
        if _contains_ascii_token(text, iid, case_sensitive=strict_case) and not _contains_ascii_token(
            exempt_text, iid, case_sensitive=strict_case
        ):
            raise ValueError(f"{label} must not expose rubric item_id {iid!r}")
    for name in set(tool_names):
        contains = _contains_ascii_token if "_" in name else _contains_technical_short_key
        if contains(text, name) and not contains(exempt_text, name):
            raise ValueError(f"{label} must not expose raw tool identifier {name!r}")
    for key in sorted(set(param_keys)):
        if "_" in key:
            if _contains_ascii_token(text, key) and not _contains_ascii_token(exempt_text, key):
                raise ValueError(f"{label} must not expose raw tool parameter {key!r}")
        elif key.isalpha():
            if _contains_technical_short_key(text, key) and not _contains_technical_short_key(exempt_text, key):
                raise ValueError(f"{label} must not expose code-formatted parameter key {key!r}")
    if forbid_standing_rules:
        for standing in _L3_STANDING_RULE_RE.finditer(text):
            if not _contains_ascii_token(exempt_text, standing.group(0)):
                raise ValueError(f"{label} must stay single-occasion without standing-rule phrase {standing.group(0)!r}")
        for causal in _L3_CAUSAL_FORMULA_RE.finditer(text):
            if not _contains_ascii_token(exempt_text, causal.group(0)):
                raise ValueError(
                    f"{label} must state only the concrete single-occasion target without causal/formula clause {causal.group(0)!r}"
                )
    return text.strip()
