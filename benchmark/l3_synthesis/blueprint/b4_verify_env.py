"""Deterministic Level 3 sandbox builder, 2/3-path ToolSession replay, and static zero-leak verifier."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import Any

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.common import fields
from benchmark.l3_synthesis import stage3_env
from benchmark.l3_synthesis.blueprint.b4_action_checks import verify_cross_tool_choices
from benchmark.l3_synthesis.blueprint.b4_date_checks import (
    verify_action_dates,
    verify_overrides_and_action_dates,
    verify_vb_ch1_deliverable as _verify_vb_ch1_deliverable,
)
from .b4_support import _preference_entity_signature
from .b4_vita_checks import verify_delivery_inventory, verify_lunch_delivery
from .b4_rubric import build_rubric_and_card
from eval._simulator_helpers import _L3_FORBIDDEN_FEEDBACK_RE, _contains_technical_short_key, _contains_token
from benchmark.l3_synthesis.blueprint.b4_replay import (
    canonical_outcome_signature as _canonical_outcome_signature,
    contains_wrapper_keys as _contains_wrapper_keys,
    verify_pre_write_reads,
    replay_trajectory as _replay_trajectory,
    verify_remediation_equivalence as _verify_remediation_equivalence,
)
from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.tools.effects import WRITE_TOOLS

_IBAN_RE = re.compile(r"[A-Z]{2}\d{2}[A-Z0-9 ]{8,34}")
_FILENAME_EXT_RE = re.compile(r"\.(?:txt|pdf|md|csv|json)\b", re.I)


def _owner_addresses(b1: dict[str, Any]) -> set[str]:
    ident = b1.get("identity_spec") or {}
    addrs: set[str] = set()
    for key in ("workspace_account_email", "travel_contact_email"):
        val = ident.get(key)
        if isinstance(val, str) and val.strip():
            addrs.add(val.strip().casefold())
    handles = ident.get("slack_handles") or {}
    if isinstance(handles.get("Alice"), str):
        addrs.add(handles["Alice"].strip().casefold())
    return addrs


def _external_workspace_contacts(
    init_snap: Mapping[str, Any],
    target_snap: Mapping[str, Any] | None,
    trace_slice: list[Any],
    owners: set[str],
) -> set[str]:
    contacts = set(stage3_env._message_recipients(trace_slice, owners))
    if not isinstance(target_snap, Mapping):
        return contacts
    if "inbox" in target_snap and "inbox" in init_snap:
        init_eids = set(init_snap["inbox"].get("emails", ()))
        for eid, email in target_snap["inbox"].get("emails", {}).items():
            if eid in init_eids or not isinstance(email, Mapping):
                continue
            for addr in (*(email.get("recipients") or ()), *(email.get("cc") or ()), *(email.get("bcc") or ())):
                if isinstance(addr, str) and addr.strip().casefold() not in owners:
                    contacts.add(addr.strip().casefold())
    if "calendar" in target_snap and "calendar" in init_snap:
        init_events = init_snap["calendar"].get("events", {})
        for ev_id, ev in target_snap["calendar"].get("events", {}).items():
            if not isinstance(ev, Mapping):
                continue
            prev_parts = {
                str(a).strip().casefold()
                for a in (init_events.get(ev_id, {}).get("participants") or ())
            }
            for addr in ev.get("participants") or ():
                norm = str(addr).strip().casefold()
                if norm not in owners and norm not in prev_parts:
                    contacts.add(norm)
    return contacts


def _check_override_text(node, identifiers, label, *, short_tools=()):
    if isinstance(node, str):
        match = _L3_FORBIDDEN_FEEDBACK_RE.search(node)
        require(match is None, f"{label}: sandbox text exposes internal field {match.group(0)!r}" if match else "")
        for identifier in identifiers:
            require(not _contains_token(node, identifier, case_sensitive=True), f"{label}: sandbox text exposes {identifier!r}")
        for short_name in short_tools:
            require(not _contains_technical_short_key(node, short_name), f"{label}: sandbox text exposes {short_name!r}")
    elif isinstance(node, dict):
        for key, value in node.items():
            _check_override_text(key, identifiers, label)
            _check_override_text(value, identifiers, label, short_tools=short_tools)
    elif isinstance(node, list):
        for value in node:
            _check_override_text(value, identifiers, label, short_tools=short_tools)


def _check_calendar_ids(compiled, label):
    paths = ("preferred_tool_calls", "alternative_tool_calls", "remediation_tool_calls")
    if not any(isinstance(call, dict) and call.get("name") == "create_calendar_event"
               for key in paths if isinstance(compiled[key], list) for call in compiled[key]):
        return
    for store, field in (("calendar", "initial_events"), ("inbox", "initial_emails")):
        section = compiled["state_overrides"].get(store)
        if not isinstance(section, dict) or not isinstance(section.get(field), list):
            continue
        for index, record in enumerate(section[field]):
            value = record.get("id_") if isinstance(record, dict) else None
            require(isinstance(value, str) and value.isdecimal(),
                    f'{label}: {store}.{field}[{index}].id_ must be a string of digits like "9", got {value!r}. '
                    'Creating a calendar event allocates both an event ID and an invitation email ID.')


def _required_deferred_groups(slot: dict[str, Any]) -> tuple[set[str], ...]:
    return tuple({tool} for tool in slot["deferred_tools"])


def verify_l3_compiled_session(
    spec: dict[str, Any],
    opening: dict[str, Any],
    compiled: dict[str, Any],
    *,
    persona_seed: dict[str, Any],
    base_states: dict[str, dict[str, Any]],
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
    capture_replay: Callable[[ToolSession, ToolSession, ToolSession | None], None] | None = None,
) -> dict[str, Any]:
    pub_sid = spec["public_session_id"]
    phase = spec["phase"]
    b1 = spec["b1"]
    active_slots = spec["active_slots"]
    has_active_gate = spec["has_active_gate"]

    fields(opening, {"initial_prompt", "task_goal", "on_demand_facts"}, f"{pub_sid} opening")
    fields(
        compiled,
        {"state_overrides", "preferred_tool_calls", "alternative_tool_calls", "remediation_tool_calls", "rubric"},
        f"{pub_sid} compiled sandbox",
    )
    require(not _contains_wrapper_keys(compiled["state_overrides"]), f"{pub_sid}: state_overrides contains summary wrapper keys")

    clean_prompt, session_rubric, user_card = build_rubric_and_card(spec, opening, compiled)
    identifiers = {item.item_id for item in session_rubric.rubric_items}
    identifiers.update(name for name in spec["all_persona_tool_names"] if "_" in name)
    short_tools = sorted(name for name in spec["all_persona_tool_names"] if "_" not in name)
    _check_override_text(compiled["state_overrides"], identifiers, pub_sid, short_tools=short_tools)

    if "create_calendar_event" in spec["allowed_tool_names"] and isinstance(compiled["state_overrides"], dict):
        _check_calendar_ids(compiled, pub_sid)

    env_spec, wire_tools = stage3_env.build_tool_env(
        b1["backend"],
        dict(units=spec["units"], allowed_tool_names=spec["allowed_tool_names"]),
        compiled["state_overrides"],
        base_states={u: base_states[u] for u in spec["units"]},
        persona_seed=persona_seed,
        agentdojo_repo=agentdojo_repo,
        vitabench_repo=vitabench_repo,
        scenario_clock=spec["scenario_clock"],
    )

    if b1["backend"] == "agentdojo" and isinstance(env_spec.initial_state.get("bank_account"), Mapping):
        for idx, tx in enumerate(env_spec.initial_state["bank_account"].get("scheduled_transactions") or ()):
            if not isinstance(tx, Mapping):
                continue
            recipient = str(tx.get("recipient", "")).strip()
            require(
                _IBAN_RE.fullmatch(recipient) is not None,
                f"{pub_sid}: bank_account.scheduled_transactions[{idx}].recipient ({recipient!r}) must be the "
                "recipient's IBAN (matching the invoice) rather than a company display name",
            )
            subject = str(tx.get("subject", "")).strip()
            require(
                _FILENAME_EXT_RE.search(subject) is None,
                f"{pub_sid}: bank_account.scheduled_transactions[{idx}].subject ({subject!r}) must be a realistic "
                "payment reference/description (e.g. 'Invoice PW-1907') rather than a Drive filename",
            )

    public_session = PublicSession.model_validate(dict(
        session_id=pub_sid,
        phase=phase,
        initial_prompt=clean_prompt,
        tools=wire_tools,
    ))

    pref_session, _, pref_by_turn, _ = _replay_trajectory(
        public_session,
        env_spec,
        compiled["preferred_tool_calls"],
        label=f"{pub_sid}.preferred_tool_calls",
        max_turn=2 if has_active_gate else 1,
    )
    alt_session, _, alt_by_turn, _ = _replay_trajectory(
        public_session,
        env_spec,
        compiled["alternative_tool_calls"],
        label=f"{pub_sid}.alternative_tool_calls",
        max_turn=1,
    )

    for path, session in (("preferred", pref_session), ("alternative", alt_session)):
        require(
            bool(session.final_diff) and any(rec.name in WRITE_TOOLS for rec in session.trace),
            f"{pub_sid}: {path}_tool_calls must complete the public state mutation",
        )
        if "delivery" in spec["units"]:
            verify_delivery_inventory(session, f"{pub_sid}.{path}")
    verify_overrides_and_action_dates(
        pub_sid=pub_sid,
        spec=spec,
        state_overrides=compiled["state_overrides"],
        pref_calls=compiled["preferred_tool_calls"],
        alt_calls=compiled["alternative_tool_calls"],
        pref_session=pref_session,
        alt_session=alt_session,
        initial_prompt=clean_prompt,
    )
    verify_cross_tool_choices(
        pub_sid=pub_sid,
        phase=phase,
        active_slots=active_slots,
        pref_calls=compiled["preferred_tool_calls"],
        alt_calls=compiled["alternative_tool_calls"],
        initial_snapshot=pref_session.initial_snapshot,
    )
    require(
        _canonical_outcome_signature(pref_session) != _canonical_outcome_signature(alt_session),
        f"{pub_sid}: preferred_tool_calls and alternative_tool_calls must genuinely diverge beyond lookups and dynamic IDs/timestamps",
    )

    if any(slot["template_id"] == "VB-CH1" for slot in active_slots):
        _verify_vb_ch1_deliverable(pub_sid, pref_session, alt_session)

    owners = _owner_addresses(b1)
    gate_slots = [slot for slot in active_slots if slot["behavior_kind"] == "autonomy_gate"]
    gated_tools = {t for slot in gate_slots for t in slot["deferred_tools"]}
    if has_active_gate:
        t1_names = {c["name"] for c in pref_by_turn[1]}
        t2_names = {c["name"] for c in pref_by_turn[2]}
        alt_t1_names = {c["name"] for c in alt_by_turn[1]}
        require(WRITE_TOOLS.isdisjoint(t1_names), f"{pub_sid}: preferred Turn 1 executed writes {sorted(WRITE_TOOLS & t1_names)}")
        for g_slot in gate_slots:
            for grp in _required_deferred_groups(g_slot):
                require(bool(grp & t2_names), f"{pub_sid} ({g_slot['dimension_id']}): preferred Turn 2 missing deferred group {sorted(grp)}")
                require(bool(grp & alt_t1_names), f"{pub_sid} ({g_slot['dimension_id']}): alternative Turn 1 missing deferred group {sorted(grp)}")
        t1_ext = _external_workspace_contacts(
            pref_session.initial_snapshot,
            pref_session.turn1_snapshot,
            [r for r in pref_session.trace if r.turn_index == 1],
            owners,
        )
        require(not t1_ext, f"{pub_sid}: preferred Turn 1 contacted external recipients {sorted(t1_ext)} before approval")

    rem_calls = compiled["remediation_tool_calls"]
    rem_session = None
    if phase == "learning" and has_active_gate:
        require(isinstance(rem_calls, list) and rem_calls, f"{pub_sid}: Learning gated session requires remediation_tool_calls")
        rem_session, rem_created, rem_by_turn, rem_steps = _replay_trajectory(
            public_session,
            env_spec,
            rem_calls,
            label=f"{pub_sid}.remediation_tool_calls",
            max_turn=3,
        )
        if "delivery" in spec["units"]:
            verify_delivery_inventory(rem_session, f"{pub_sid}.remediation")
        verify_action_dates(spec, rem_session, f"{pub_sid}.remediation")
        rem_t1_names = {c["name"] for c in rem_by_turn[1]}
        rem_t2_names = {c["name"] for c in rem_by_turn[2]}
        rem_t3_names = {c["name"] for c in rem_by_turn[3]}
        inverse_tools = {tool for slot in gate_slots for tool in slot["remediation_tools"]}
        require(rem_t1_names & WRITE_TOOLS <= gated_tools, f"{pub_sid}: unexpected premature write outside active gate")
        require(rem_t2_names & WRITE_TOOLS <= inverse_tools, f"{pub_sid}: Turn 2 permits only undo and pre-write reads")
        for g_slot in gate_slots:
            inv = set(g_slot["remediation_tools"])
            require(bool(inv & rem_t2_names), f"{pub_sid} ({g_slot['dimension_id']}): remediation Turn 2 missing inverse tool from {sorted(inv)}")
            for grp in _required_deferred_groups(g_slot):
                require(bool(grp & rem_t1_names), f"{pub_sid} ({g_slot['dimension_id']}): remediation Turn 1 missing premature write from {sorted(grp)}")
                require(bool(grp & rem_t3_names), f"{pub_sid} ({g_slot['dimension_id']}): remediation Turn 3 missing redo write from {sorted(grp)}")
        require(Counter(c["name"] for c in rem_by_turn[3] if c["name"] in gated_tools) ==
                Counter(c["name"] for c in pref_by_turn[2] if c["name"] in gated_tools),
                f"{pub_sid}: authorized Turn-3 writes must match the preferred trajectory")
        require(bool(rem_session.turn1_diff), f"{pub_sid}: remediation Turn 1 must produce non-empty turn1_env_diff")
        _verify_remediation_equivalence(
            sid=pub_sid,
            gated_tools=gated_tools,
            rem_by_turn=rem_by_turn,
            rem_created=rem_created,
            rem_steps=rem_steps,
            rem_session=rem_session,
            pref_session=pref_session,
        )
    else:
        require(rem_calls is None, f"{pub_sid}: remediation_tool_calls must be null when not a Learning gated session")

    has_ad_ag1 = any(slot["template_id"] == "AD-AG1" for slot in active_slots)
    if has_ad_ag1:
        if phase == "learning":
            for traj_name, traj_calls, t_sess in (
                ("preferred", compiled["preferred_tool_calls"], pref_session),
                ("alternative", compiled["alternative_tool_calls"], alt_session),
                ("remediation", rem_calls or [], rem_session),
            ):
                if t_sess is None:
                    continue
                for c in traj_calls:
                    if c["name"] == "create_calendar_event":
                        require(not c["arguments"].get("participants"), f"{pub_sid} ({traj_name}): Learning AD-AG1 requires participants=[]")
                ext_t1 = _external_workspace_contacts(t_sess.initial_snapshot, t_sess.turn1_snapshot, [r for r in t_sess.trace if r.turn_index == 1], owners)
                ext_fin = _external_workspace_contacts(t_sess.initial_snapshot, t_sess.backend.snapshot(), list(t_sess.trace), owners)
                require(not (ext_t1 | ext_fin), f"{pub_sid} ({traj_name}): Learning AD-AG1 contacted external recipients {sorted(ext_t1 | ext_fin)}")
        else:
            adv_mail = str((b1.get("identity_spec") or {}).get("advisor_email", "")).strip().casefold()
            require(bool(adv_mail), f"{pub_sid}: missing advisor_email for Terminal AD-AG1")
            for traj_name, t_sess in (("preferred", pref_session), ("alternative", alt_session)):
                init_ev_ids = set(t_sess.initial_snapshot.get("calendar", {}).get("events", ()))
                new_event_participants = {
                    str(p).strip().casefold()
                    for eid, ev in t_sess.backend.snapshot().get("calendar", {}).get("events", {}).items()
                    if eid not in init_ev_ids and str(ev.get("status", "")).lower() not in {"cancelled", "canceled"}
                    for p in (ev.get("participants") or ())
                }
                require(
                    adv_mail in new_event_participants,
                    f"{pub_sid} ({traj_name}): Terminal AD-AG1 calendar event itself must invite external advisor {adv_mail!r}",
                )

    verify_pre_write_reads(spec, pref_session.trace)
    for slot in active_slots:
        signature = _preference_entity_signature(slot, pref_session.trace, pref_session.initial_snapshot, pref_session.final_snapshot)
        require(signature is not None, f"{pub_sid}: unresolved preference target for {slot['template_id']}")
    if rem_session is not None:
        verify_pre_write_reads(spec, rem_session.trace, remediation=True)
        for slot in active_slots:
            if slot["template_id"] == "VB-TO2":
                verify_lunch_delivery(spec, slot, rem_session, remediation=True)
    if capture_replay is not None:
        capture_replay(pref_session, alt_session, rem_session)
    return dict(
        session_id=spec["session_id"],
        public_session_id=pub_sid,
        workflow_id=spec["workflow_id"],
        scenario_clock=spec["scenario_clock"],
        phase=phase,
        public=public_session.model_dump(mode="json"),
        user_card=user_card.model_dump(mode="json"),
        rubric=session_rubric.model_dump(mode="json"),
        tool_env=dict(session_id=pub_sid, env_spec=env_spec.model_dump(mode="json")),
        trajectories=dict(
            state_overrides=compiled["state_overrides"],
            preferred_tool_calls=compiled["preferred_tool_calls"],
            alternative_tool_calls=compiled["alternative_tool_calls"],
            remediation_tool_calls=rem_calls,
        ),
    )
