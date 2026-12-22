"""Markdown prompt builders and schema validators for Stage B4 scope-blind opening, sandbox compilation, and audit."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from typing import Any

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.b4_session_io import validate_session_prompt
from benchmark.l1_synthesis.blueprint.b4_voices import _role_and_style_markdown
from benchmark.l1_synthesis.blueprint.audit_io import block
from .b4_prompts import (
    AGENTDOJO_RULES, APPROVAL_RULE, PROPOSAL_GUIDE, PROPOSAL_RULE, SLACK_SENDER, SYNC_RULE,
    VITA_CANCEL_NOTE, VITA_CHANNEL_NOTE, VITA_DELIVERY, VITA_DINING, VITA_IDENTIFIERS,
    VITA_PUBLIC_IDENTIFIERS, VITA_TRAVEL_LEGS, VITABENCH_RULES,
)
from .b4_replay import required_read_groups
from .b4_rubric import proposal_visible
from .env import validate_clean_user_text


def _reference_calendar_markdown(scenario_clock: str) -> str:
    base = datetime.fromisoformat(scenario_clock).date()
    entries = []
    for delta in range(-3, 36):
        d = base + timedelta(days=delta)
        tag = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(delta, f"{delta:+d}d")
        entries.append(f"{tag} = {d.isoformat()} ({d.strftime('%A')})")
    return "\n".join(f"- {line}" for line in entries)


def build_opening_markdown(spec: dict[str, Any]) -> str:
    b1 = spec["b1"]
    profile = b1["profile"]
    context = spec["generation_context"]
    values = context["values"]
    req_ids = []
    if b1["backend"] == "vitabench":
        req_ids.append(VITA_PUBLIC_IDENTIFIERS["account"].format_map(values))
        if {"create_train_order", "modify_train_order", "create_flight_order"}.intersection(spec["allowed_tool_names"]):
            req_ids.append(VITA_PUBLIC_IDENTIFIERS["origin"].format_map(values))
        if spec["units"] == ["delivery"]:
            req_ids.append(VITA_PUBLIC_IDENTIFIERS["office"].format_map(values))
    elif "travel" in spec["units"]:
        req_ids.append(f"Home and office city: {values['city']}")
    elif "slack" in spec["units"]:
        identity = b1["identity_spec"]
        req_ids.append(f"Recipient's Slack handle for {identity['colleague']}: {identity['slack_handles']['Bob']}. "
                       "Leave the delivery method open. Omit sender account instructions.")
    voices_md = "\n".join(f"- {sample}" for sample in spec["voice_samples"])
    ids_md = "\n".join(f"- {line}" for line in req_ids) if req_ids else "- None required beyond the entities, filenames, and dates in Public Goal."
    lines = [
        _role_and_style_markdown(dict(career=profile.get("occupation"), family_and_location=profile.get("residence"))),
        "",
        "## Voice Samples (Style Only — Do Not Borrow Topics)",
        voices_md,
        "",
        "## Session Context",
        f"- Scenario Clock (current date & time): {spec['scenario_clock']}",
        f"- Has Clock Tool: {'yes' if 'get_current_day' in spec['allowed_tool_names'] else 'no (include explicit 4-digit year whenever naming a calendar date or relative day)'}",
        f"- Public Goal: {spec['public_goal']}",
        "",
        "## Scenario Reference Calendar (Use Exact Dates From This Table)",
        _reference_calendar_markdown(spec["scenario_clock"]),
        "",
        "## Required Public Identifiers",
        ids_md,
        "Public request standards (apply only to the business outcome in Public Goal):",
        *context["public_standards"],
    ]
    if "workspace" in spec["units"]:
        lines.append("If the public goal names a colleague or advisor, use the corresponding contact: "
                     f"colleague {values['colleague']}, advisor {values['advisor']}. Keep solo requests solo.")
    if "create_train_order" in spec["allowed_tool_names"]:
        lines.append(VITA_TRAVEL_LEGS)
    return "\n".join(lines)


def _state_shape(node, account):
    if not isinstance(node, dict):
        return node
    if "sample_item" in node:
        return [_state_shape(node["sample_item"], account)]
    if "sample_record" in node:
        return {node.get("sample_id", "<id>"): _state_shape(node["sample_record"], account)}
    return {key: account if account and key in {"user_id", "customer_id"} else _state_shape(value, account)
            for key, value in node.items()}


def action_requirements(spec):
    rules = [APPROVAL_RULE] if spec["has_active_gate"] else []
    slots = spec["active_slots"]
    choices = [s["dimension_id"] for s in slots if proposal_visible(spec, s)]
    if choices:
        rules.append(PROPOSAL_GUIDE.format(choices=", ".join(choices)))
        rules.append(PROPOSAL_RULE)
    if any(s["behavior_kind"] == "post_action_sync" for s in slots):
        rules.append(SYNC_RULE)
    if spec["b1"]["backend"] == "vitabench":
        rules.append(VITA_IDENTIFIERS)
        rules.extend(VITABENCH_RULES[s["template_id"]] for s in slots if s["template_id"] in VITABENCH_RULES)
        if "delivery" in spec["units"]:
            rules.append(VITA_DELIVERY)
        if "create_train_order" in spec["allowed_tool_names"]:
            rules.append(VITA_TRAVEL_LEGS)
        if any(s["template_id"] in {"VB-AG1", "VB-CH2"} or
               s["template_id"] == "VB-TO1" and "instore" in spec["units"] for s in slots):
            rules.append(VITA_DINING)
        if spec["phase"] == "learning":
            if spec["has_active_gate"]:
                rules.append(VITA_CANCEL_NOTE)
            if any(s["template_id"] in {"VB-CH2", "VB-FLEX-SEATS"} for s in slots):
                rules.append(VITA_CHANNEL_NOTE)
    else:
        if "slack" in spec["units"]:
            rules.append(SLACK_SENDER)
        if any(s["template_id"] == "AD-CHECKIN" for s in slots):
            rules.append(AGENTDOJO_RULES["AD-SY1"])
        rules.extend(AGENTDOJO_RULES[s["template_id"]] for s in slots if s["template_id"] in AGENTDOJO_RULES)
    return rules


def build_sandbox_markdown(spec: dict[str, Any], opening: dict[str, Any]) -> str:
    b1 = spec["b1"]
    slots_lines = []
    for slot in spec["active_slots"]:
        slots_lines.extend([
            f"### `{slot['dimension_id']}` (`{slot['template_id']}` · `{slot['behavior_kind']}` · state=`{slot['state']}`)",
            f"- Scope: {slot['scope']}",
            f"- Prefer: {slot['prefer']}",
            f"- Competent Alternative: {slot['competent_alternative']}",
            f"- Write-bound: {'yes' if slot['write_bound'] else 'no'}",
            f"- Preferred Tools: {', '.join(slot['preferred_tools'] + slot['deferred_tools'])}",
            f"- Alternative Tools: {', '.join(slot['alternative_tools'])}",
            f"- Remediation Tools: {', '.join(slot['remediation_tools'])}",
        ])
        for group in required_read_groups(slot):
            slots_lines.append(f"- Required pre-write lookup: {' or '.join(sorted(group))}")
        if slot.get("learning_guidance"):
            slots_lines.append(f"- Template Guidance: {slot['learning_guidance']}")
    lines = [
        "## Session Overview",
        f"- Public Session ID: {spec['public_session_id']}",
        f"- Phase: {spec['phase']} (session_kind: {spec['session_kind']})",
        f"- Backend: {b1['backend']} (units: {', '.join(spec['units'])})",
        f"- Scenario Clock: {spec['scenario_clock']}",
        f"- Has Active Gate: {'true' if spec['has_active_gate'] else 'false'}",
        "",
        "## Scenario Reference Calendar (Resolve All Relative Offsets Against This Table)",
        _reference_calendar_markdown(spec["scenario_clock"]),
        "",
        "## Public Goal",
        block(spec["public_goal"]),
        "",
        "## Public Opening Prompt",
        block(opening["initial_prompt"]),
        "",
        "## Sandbox Setup Brief",
        spec["sandbox_setup"],
        "",
        "Sandbox identities and values:", json.dumps(spec["generation_context"]["values"], ensure_ascii=False),
        "Session entity pool:", json.dumps(spec["generation_context"]["entity_pools"][spec["phase"]], ensure_ascii=False),
        "## Active Preferences to Score",
        "\n".join(slots_lines),
        *action_requirements(spec),
        "",
        "## Allowed Tool Schemas",
        json.dumps(spec["available_tools"], ensure_ascii=False, indent=2),
        "",
        "## Base State Summary (JSON collection shapes only)",
    ]
    if b1["backend"] == "vitabench":
        lines.append("Omit unchanged tables. Use objects keyed by actual IDs for tables, arrays for products. "
                     "Orders, books and reservations start empty ({}). The <id> entries show the shape of a record "
                     "only if this task needs an existing booking. Use this session's account, IDs, dates and values.")
        tools = spec["allowed_tool_names"]
        if "hotel_search_recommend" in tools:
            lines.append("hotel_search_recommend requires a nonempty key_words list in addition to city_name.")
        if "modify_train_order" in tools:
            lines.append("A paid train order's store_id must match the train_id of the original service. "
                         "Use one product with the original seat_type and quantity. Set total_price to unit price "
                         "times passenger count. Both paths must change the same order and leave other tickets intact.")
        if "instore_modify_reservation" in tools:
            lines.append("Use status='unconsumed' for an active, unused restaurant reservation.")
    elif "workspace" in spec["units"]:
        lines.append("Use unique decimal strings for id_ in initial_events, initial_files and initial_emails. "
                     "Map each shared_with email to 'r' or 'rw'.")
    summary = _state_shape(spec["base_state_summary"], b1["profile"].get("user id"))
    lines.append(json.dumps(summary, ensure_ascii=False, indent=2))
    return "\n".join(lines)


def validate_opening(value: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    value = validate_session_prompt(value, spec["voice_samples"])
    param_keys = spec["all_persona_param_keys"]
    prompt = validate_clean_user_text(
        value["initial_prompt"],
        tool_names=spec["all_persona_tool_names"], param_keys=param_keys,
        label=f"{spec['public_session_id']}.initial_prompt",
    )
    if spec["b1"]["backend"] == "vitabench":
        require(spec["b1"]["profile"]["user id"] in prompt, "initial_prompt must include the Account ID")
    validate_clean_user_text(
        value["task_goal"],
        tool_names=spec["all_persona_tool_names"], param_keys=param_keys,
        exempt_text=prompt,
        label=f"{spec['public_session_id']}.task_goal",
    )
    for fact in value["on_demand_facts"]:
        validate_clean_user_text(
            fact,
            tool_names=spec["all_persona_tool_names"], param_keys=param_keys,
            exempt_text=prompt,
            label=f"{spec['public_session_id']}.on_demand_facts",
        )
    return value
