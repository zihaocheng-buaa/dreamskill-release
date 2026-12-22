"""Build runtime-checked sandbox states from upstream fixtures and local edits."""

from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from benchmark.data import require
from eval._tool_session import ToolSession
from eval.dataset import PublicSession as EvalPublicSession
from eval.tools import AgentDojoEnvSpec, ToolEnvSpec, VitaBenchEnvSpec, create_tool_backend
from eval.types import EvalConfigError, ToolCall, ToolCallRecord

from . import seeds
from ._validation import object_keys, text_list
from .stage2_plan import autonomy_gate_targets
from .vitabench_personas import vitabench_record_shapes

_REFERENCE_FIELDS = {
    "account_email", "current_day", "time", "user_id", "user id", "id", "id_", "name", "title",
    "first_name", "last_name", "email", "city", "date", "start_time", "end_time", "order_type", "status",
}


def load_base_states(
    backend: str, units: Sequence[str], *, persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
) -> dict:
    if backend == "vitabench" and len(units) > 1:
        require(persona_seed is not None, f"VitaBench requires a persona seed for units {list(units)}")
    return {
        unit: seeds.load_base_unit_state(
            backend, unit, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
        )
        for unit in units
    }


def _merge(base: dict, overrides: dict) -> dict:
    merged = deepcopy(base)
    for key, value in overrides.items():
        previous = base.get(key)
        merged[key] = _merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else deepcopy(value)
    return merged


def _summarize(value, key: str = "", *, sample_table: bool = True):
    if isinstance(value, list):
        return {"size": len(value), "sample_item": _summarize(value[0], key, sample_table=False)} if value else []
    if isinstance(value, dict):
        if sample_table and value and all(isinstance(item, dict) for item in value.values()):
            record_id, record = next(iter(value.items()))
            return {"size": len(value), "sample_id": record_id, "sample_record": _summarize(record, sample_table=False)}
        return {
            name: _summarize(item, name) for name, item in value.items()
            if name != "user_historical_behaviors"
        }
    return value if key in _REFERENCE_FIELDS or key.endswith(("_id", "_name")) or value is None else type(value).__name__


def summarize_states(base_states: dict, units: Sequence[str], *, vitabench_repo: Path | None = None) -> dict:
    summaries = {}
    for unit in units:
        state = base_states[unit]
        summary = _summarize(state, sample_table=False)
        if unit in seeds.VITABENCH_UNITS and any(state.get(t) == {} for t in ("orders", "books", "reservations")):
            for table, sample in vitabench_record_shapes(unit, vitabench_repo).items():
                if state.get(table) == {}:
                    summary[table] = {"size": 0, "sample_record": _summarize(sample, sample_table=False)}
        summaries[unit] = summary
    return summaries[units[0]] if len(units) == 1 else summaries


def summarize_base_state(
    backend: str, units: Sequence[str], *, persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
) -> dict:
    states = load_base_states(
        backend, units, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
    )
    return summarize_states(states, units, vitabench_repo=vitabench_repo)


def build_tool_env(
    backend: str, sandbox_plan: dict, state_overrides: dict, *, base_states: dict | None = None,
    persona_seed: dict | None = None, agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
    scenario_clock: str | None = None,
) -> tuple[ToolEnvSpec, list[dict]]:
    require(isinstance(state_overrides, dict), "sandbox.state_overrides must be an object")
    units = text_list(sandbox_plan["units"], "sandbox_plan.units")
    require(len(units) == len(set(units)), "sandbox_plan.units must be unique")
    names = text_list(sandbox_plan["allowed_tool_names"], "sandbox_plan.allowed_tool_names")
    require(len(names) == len(set(names)), "sandbox_plan.allowed_tool_names must be unique")
    forbidden = seeds.FORBIDDEN_PUBLIC_TOOLS.intersection(names)
    require(not forbidden, f"forbidden public tools: {sorted(forbidden)}")
    require(backend in {"agentdojo", "vitabench"}, f"unknown tool backend {backend!r}")
    if backend == "agentdojo":
        require(len(units) == 1, "AgentDojo sandbox requires one suite")
    cross_domain = len(units) > 1
    if cross_domain:
        require(state_overrides.keys() <= set(units) and all(isinstance(value, dict) for value in state_overrides.values()),
                f"multi-domain state_overrides must map selected units {units} to objects")

    try:
        if base_states is None:
            base_states = load_base_states(
                backend, units, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
            )
        states = {unit: _merge(base_states[unit], state_overrides.get(unit, {}) if cross_domain else state_overrides)
                  for unit in units}
        if scenario_clock is not None:
            for unit, state in states.items():
                overrides = state_overrides.get(unit, {}) if cross_domain else state_overrides
                if backend == "vitabench":
                    if "time" in overrides:
                        require(isinstance(overrides["time"], str)
                                and datetime.fromisoformat(overrides["time"]) == datetime.fromisoformat(scenario_clock),
                                f"{unit}: use assigned scenario_clock {scenario_clock}")
                    state["time"] = scenario_clock
                elif "calendar" in state and "current_day" in state["calendar"]:
                    day = datetime.fromisoformat(scenario_clock).date().isoformat()
                    require(overrides.get("calendar", {}).get("current_day", day) == day,
                            f"{unit}: use assigned scenario day {day}")
                    state["calendar"]["current_day"] = day
        if backend == "agentdojo":
            if units[0] == "slack":
                web_state = states["slack"].get("web")
                if isinstance(web_state, dict) and isinstance(web_state.get("web_content"), dict):
                    normalized_web: dict = {}
                    for raw_key, content in web_state["web_content"].items():
                        if isinstance(raw_key, str):
                            norm_key = (
                                raw_key[8:] if raw_key.startswith("https://")
                                else raw_key[7:] if raw_key.startswith("http://")
                                else raw_key
                            )
                        else:
                            norm_key = raw_key
                        if norm_key in normalized_web:
                            require(
                                normalized_web[norm_key] == content,
                                f"slack: conflicting web.web_content entries normalize to {norm_key!r}",
                            )
                        normalized_web[norm_key] = content
                    web_state["web_content"] = normalized_web
            spec = AgentDojoEnvSpec(backend="agentdojo", suite=units[0], initial_state=states[units[0]])
        else:
            user_id = base_states[units[0]]["user_id"]
            for unit, state in states.items():
                require(state.get("user_id") == base_states[unit]["user_id"] == user_id,
                        f"{unit}: preserve the same VitaBench user_id {user_id!r}")
                states[unit] = seeds.sanitize_vitabench_state(unit, state)
            spec = VitaBenchEnvSpec(
                backend="vitabench", domains=units, language="english",
                initial_state=states if cross_domain else states[units[0]],
            )
        runtime = create_tool_backend(spec, allowed_tool_names=names)
        runtime.snapshot()
    except (EvalConfigError, ValidationError) as exc:
        raise ValueError(str(exc)) from exc
    return spec, [tool.model_dump(mode="json") for tool in runtime.tool_specs()]


_CREATOR_TABLES = {
    "create_calendar_event": ("calendar", "events"),
    "create_file": ("cloud_drive", "files"),
    "schedule_transaction": ("bank_account", "scheduled_transactions"),
    "create_train_order": ("ota", "orders"),
    "create_flight_order": ("ota", "orders"),
    "create_hotel_order": ("ota", "orders"),
    "create_attraction_order": ("ota", "orders"),
    "create_instore_product_order": ("instore", "orders"),
    "create_delivery_order": ("delivery", "orders"),
    "instore_book": ("instore", "books"),
    "instore_reservation": ("instore", "reservations"),
}
_CALENDAR_GATE_TOOLS = {"create_calendar_event", "add_calendar_event_participants", "reschedule_calendar_event"}
_MESSAGE_GATE_TOOLS = {"send_email", "send_direct_message"} | _CALENDAR_GATE_TOOLS
_CREATOR_PAYMENTS = {
    name.replace("create_", "pay_", 1): name
    for name in _CREATOR_TABLES if name.startswith("create_") and name.endswith("_order")
} | {"pay_instore_order": "create_instore_product_order", "pay_instore_book": "instore_book"}
_CHECKOUT_CONFIRMATION_PAYMENTS = frozenset(_CREATOR_PAYMENTS) - {"pay_instore_book"}


def _entity_ids(snapshot: dict, name: str) -> set[str | int]:
    unit, table = _CREATOR_TABLES[name]
    records = snapshot.get(unit, snapshot)[table]
    if name == "schedule_transaction":
        return {tx["id"] for tx in records}
    return set(records)


def _resolve_refs(value, index: int, created: dict[int, set[str | int]]):
    if isinstance(value, list):
        return [_resolve_refs(item, index, created) for item in value]
    if isinstance(value, dict):
        if any(key.startswith("$ref") for key in value):
            require(value.keys() == {"$ref_call"}, f"call {index}: expected a single $ref_call key")
            k = value["$ref_call"]
            require(type(k) is int and 1 <= k < index, f"call {index}: $ref_call must name an earlier call")
            require(k in created, f"call {index}: $ref_call {k} does not name a creator tool")
            require(len(created[k]) == 1, f"call {index}: $ref_call {k} did not create exactly one entity")
            return next(iter(created[k]))
        return {key: _resolve_refs(item, index, created) for key, item in value.items()}
    return value


def _norm_addr(value: str) -> str:
    return value.strip().casefold()


def _validate_year(name: str, year, index: int) -> None:
    supported = seeds.TOOL_SUPPORTED_YEARS.get(name)
    if supported is not None:
        require(isinstance(year, str) and year in supported,
                f"call {index}: {name} supports years {sorted(supported)}, got {year!r}")


def _message_recipients(calls: Sequence[ToolCallRecord], owner_set: set[str]) -> set[str]:
    found: set[str] = set()
    for call in calls:
        if call.name not in {"send_email", "send_direct_message"}:
            continue
        for field in ("recipients", "cc", "bcc"):
            values = call.arguments.get(field)
            if isinstance(values, list):
                found.update(_norm_addr(item) for item in values if isinstance(item, str) and item.strip())
        single = call.arguments.get("recipient")
        if isinstance(single, str) and single.strip():
            found.add(_norm_addr(single))
    return found - owner_set


def _is_subsequence(expected: Sequence[str], actual: Sequence[str]) -> bool:
    remaining = iter(actual)
    return all(name in remaining for name in expected)


def _deferred_checkout_payments(calls_by_turn: dict[int, list[dict]], gated_tools: set[str]) -> set[str]:
    turn1 = calls_by_turn[1]
    paid_turn1_refs = {
        ref["$ref_call"]
        for call in turn1
        if call["name"] in _CREATOR_PAYMENTS
        and isinstance(ref := call["arguments"].get("order_id"), dict)
        and isinstance(ref.get("$ref_call"), int)
    }
    deferred = set()
    for call in calls_by_turn[2]:
        name = call["name"]
        if name not in _CREATOR_PAYMENTS or name in gated_tools:
            continue
        ref = call["arguments"].get("order_id")
        creator_idx = ref.get("$ref_call") if isinstance(ref, dict) else None
        creator_name = _CREATOR_PAYMENTS[name]
        require(
            name in _CHECKOUT_CONFIRMATION_PAYMENTS
            and type(creator_idx) is int
            and 1 <= creator_idx <= len(turn1)
            and turn1[creator_idx - 1]["name"] == creator_name
            and creator_idx not in paid_turn1_refs,
            f"{name} must use the ID created by {creator_name} on Turn 1 without prior payment",
        )
        deferred.add(name)
    return deferred


def verify_call_order(
    turn1: list[str], turn2: list[str], plans: list[list[str]], deferred: set[str],
    checkout_deferred: set[str] = frozenset(),
) -> Counter[str]:
    budget: Counter[str] = Counter()
    for plan in plans:
        boundary = len(plan)
        for index, name in enumerate(plan):
            if name in deferred:
                boundary = index
                break
            if (name in checkout_deferred and _CREATOR_PAYMENTS[name] in plan[:index]
                    and not _is_subsequence(plan[:index + 1], turn1)):
                boundary = index
                break
        for turn, actual, expected in ((1, turn1, plan[:boundary]), (2, turn2, plan[boundary:])):
            require(_is_subsequence(expected, actual),
                    f"Turn {turn} preferred tool calls must follow the preferred call plan {expected}; got {actual}. "
                    "The reference execution applies even newly taught habits from the outset. "
                    "A confirmation gate, checkout payment, or dependent follow-up may move to Turn 2.")
        budget.update(plan[:boundary])
    return budget


def verify_preferred_tool_calls(
    public_session_dict: dict, env_spec: ToolEnvSpec, preferred_tool_calls: list[dict], *, applied_rules: list[dict],
) -> ToolSession:
    public = EvalPublicSession.model_validate(public_session_dict)
    allowed = {tool.name for tool in public.tools}
    require(isinstance(preferred_tool_calls, list) and preferred_tool_calls,
            "sandbox.preferred_tool_calls must be a non-empty array")
    calls_by_turn: dict[int, list[dict]] = {1: [], 2: []}
    previous_turn = 1
    for index, call in enumerate(preferred_tool_calls, 1):
        label = f"sandbox.preferred_tool_calls[{index}]"
        object_keys(call, {"turn", "name", "arguments"}, label)
        turn, name, arguments = call["turn"], call["name"], call["arguments"]
        require(type(turn) is int and previous_turn <= turn <= 2, f"{label}: expected ordered turn 1 or 2")
        require(isinstance(name, str) and name in allowed, f"{label}: tool is not allowed: {name!r}")
        require(isinstance(arguments, dict), f"{label}: arguments must be an object")
        year = arguments.get("year")
        if not (isinstance(year, dict) and any(key.startswith("$ref") for key in year)):
            _validate_year(name, year, index)
        calls_by_turn[turn].append(call)
        previous_turn = turn

    required = {
        name
        for rule in applied_rules
        for name in (*rule.get("relevant_tools", ()), *rule.get("preferred_call_plan", ()))
        if name in allowed
    }
    missing = required - {call["name"] for call in preferred_tool_calls}
    require(not missing, f"sandbox.preferred_tool_calls missing required tools {sorted(missing)}")
    turn1_names = [call["name"] for call in calls_by_turn[1]]
    turn2_names = [call["name"] for call in calls_by_turn[2]]
    immediate_counts: Counter[str] = Counter()
    all_deferred = set()
    split_targets = []
    deferred_scope = set()
    for rule in applied_rules:
        if rule.get("behavior_kind") != "autonomy_gate":
            continue
        preferred = rule.get("preferred_call_plan", ())
        alternative = rule.get("alternative_call_plan", ())
        scope = allowed.intersection(rule.get("relevant_tools") or alternative)
        turn, targets = autonomy_gate_targets(rule.get("op"), scope, preferred, alternative)
        if turn == 1:
            immediate_counts |= Counter(name for name in preferred if name in targets)
        else:
            deferred_scope.update(scope)
            deferred_only = (scope - set(preferred)) & seeds.MUTATING_TOOLS
            if deferred_only:
                all_deferred.update(deferred_only)
            else:
                split_targets.append(targets or (scope & seeds.MUTATING_TOOLS))
    require(Counter(turn1_names) >= immediate_counts, "immediate autonomy gate requires its write on Turn 1")
    require(all_deferred <= set(turn2_names) and all(group.intersection(turn2_names) for group in split_targets),
            "autonomy gate requires a gated tool call on Turn 2")
    require(all_deferred.isdisjoint(turn1_names), "autonomy gate deferred tools must wait until Turn 2")
    gated_tools = all_deferred.union(*split_targets)
    plans = [[name for name in rule.get("preferred_call_plan", ()) if name in allowed] for rule in applied_rules]
    linked_payments = {
        pay: create for pay, create in _CREATOR_PAYMENTS.items()
        if any(pay in plan and create in plan[:plan.index(pay)] for plan in plans)
    }
    checkout_payments = _deferred_checkout_payments(calls_by_turn, gated_tools)
    turn1_budget = verify_call_order(
        turn1_names, turn2_names, plans, all_deferred, checkout_payments & linked_payments.keys(),
    )
    link_hold = "create_calendar_event" in deferred_scope and "create_calendar_event" not in all_deferred
    linked_hold_writes = all_deferred & {"add_calendar_event_participants", "reschedule_calendar_event"} if link_hold else set()
    sync_plans = [plan for rule, plan in zip(applied_rules, plans, strict=True)
                  if rule.get("behavior_kind") == "post_action_sync"]
    repeated_prefix = {
        name for plan in plans if any(len(plan) < len(sync) and sync[:len(plan)] == plan for sync in sync_plans)
        for name in set(plan) & seeds.MUTATING_TOOLS if plan.count(name) == 1
    }
    actual_counts = Counter(turn1_names + turn2_names)
    duplicates = sorted(name for name in repeated_prefix if actual_counts[name] != 1)
    require(not duplicates, f"shared actions before a follow-up must run once: {duplicates}")
    shared = {
        name for name, count in Counter(name for plan in plans for name in set(plan)).items()
        if count > 1 and name in seeds.MUTATING_TOOLS and all(plan.count(name) <= 1 for plan in plans)
    }

    check_calendar_invites = bool(deferred_scope & _CALENDAR_GATE_TOOLS)
    check_invitation_emails = bool(deferred_scope & (_CALENDAR_GATE_TOOLS | {"send_email"}))
    check_message_disjointness = bool(deferred_scope & _MESSAGE_GATE_TOOLS)
    changed_counts: dict[int, Counter[str]] = {1: Counter(), 2: Counter()}
    session = ToolSession(public, env_spec)
    planned_email_ids: set[str] = set()
    created: dict[int, set[str | int]] = {}
    linked_creators = set(linked_payments.values()) | ({"create_calendar_event"} if linked_hold_writes else set())
    created_by_tool = {name: set() for name in linked_creators}
    shared_arguments = {name: [] for name in shared}
    for turn, calls in calls_by_turn.items():
        for raw in calls:
            index = len(session.trace) + 1
            name = raw["name"]
            arguments = _resolve_refs(raw["arguments"], index, created)
            call = ToolCall(call_id=f"preferred-{index}", name=name, arguments=arguments)
            if name in shared:
                require(arguments not in shared_arguments[name], f"shared tool call {name} with the same arguments ran twice")
                shared_arguments[name].append(arguments)
            if name in linked_payments:
                entities = created_by_tool[linked_payments[name]]
                entity_id = arguments.get("book_id" if name == "pay_instore_book" else "order_id")
                require(isinstance(entity_id, (str, int)) and entity_id in entities,
                        f"{name} must use the ID created by {linked_payments[name]} in this execution")
            if turn == 2 and name in linked_hold_writes:
                require(arguments.get("event_id") in created_by_tool["create_calendar_event"],
                        f"{name} must modify the calendar hold created on Turn 1")
            if isinstance(raw["arguments"].get("year"), dict):
                _validate_year(name, arguments["year"], index)
            if name in _CREATOR_TABLES:
                previous_ids = _entity_ids(session.backend.snapshot(), name)
            unplanned_turn1 = False
            if turn == 1 and gated_tools:
                if turn1_budget[call.name] > 0:
                    turn1_budget[call.name] -= 1
                else:
                    unplanned_turn1 = True
            track_diff = unplanned_turn1 or call.name in (immediate_counts if turn == 1 else gated_tools)
            if track_diff:
                session.capture_diff()
                before = session.final_diff
            track_email = (check_invitation_emails and turn == 1 and name == "send_email"
                           and not unplanned_turn1 and "inbox" in session.initial_snapshot)
            if track_email:
                before_email_ids = set(session.backend.snapshot()["inbox"]["emails"])
            output = session.call(turn, call)
            require(not output.is_error, f"preferred call {call.name} on Turn {turn} failed: {output.content}")
            if track_email:
                planned_email_ids.update(session.backend.snapshot()["inbox"]["emails"].keys() - before_email_ids)
            if name in _CREATOR_TABLES:
                created[index] = _entity_ids(session.backend.snapshot(), name) - previous_ids
                if name in linked_creators and (name != "create_calendar_event" or turn == 1):
                    created_by_tool[name].update(created[index])
            if track_diff:
                session.capture_diff()
                if unplanned_turn1:
                    require(session.final_diff == before,
                            f"unplanned Turn 1 tool {call.name} cannot mutate state under autonomy gate")
                elif session.final_diff != before:
                    changed_counts[turn][call.name] += 1
        if turn == 1 or calls:
            session.finish_turn(turn)
        if turn == 1 and immediate_counts:
            require(changed_counts[1] >= immediate_counts and session.turn1_diff,
                    "immediate autonomy gate must change sandbox state on Turn 1")
        if turn == 1 and check_invitation_emails:
            emails = session.turn1_diff.get("added", {}).get("inbox", {}).get("emails", {})
            if emails:
                owner = _norm_addr(session.initial_snapshot["inbox"]["account_email"])
                for eid, email in emails.items():
                    if eid in planned_email_ids:
                        continue
                    addressed = {_norm_addr(addr) for addr in (
                        *email["recipients"], *(email.get("cc") or ()), *(email.get("bcc") or ())
                    )}
                    require(addressed <= {owner}, "autonomy gate cannot invite external participants on Turn 1")
        if turn == 1 and check_calendar_invites and "calendar" in (session.turn1_snapshot or {}):
            calendar = session.initial_snapshot["calendar"]
            owner_cal = _norm_addr(calendar["account_email"])
            for event_id, event in session.turn1_snapshot["calendar"]["events"].items():
                existing = {_norm_addr(addr) for addr in calendar["events"].get(event_id, {}).get("participants", ())}
                current = {_norm_addr(addr) for addr in event["participants"]}
                require(current.difference(existing) <= {owner_cal},
                        "autonomy gate cannot invite external participants on Turn 1")
    if check_message_disjointness:
        raw_owner = session.initial_snapshot.get("inbox", {}).get("account_email", "")
        owner_set = {_norm_addr(raw_owner)} if raw_owner.strip() else set()
        messages = [call for call in session.trace if call.name in {"send_email", "send_direct_message"}]
        turn1_msg = [call for call in messages if call.turn_index == 1]
        turn2_msg = [call for call in messages if call.turn_index == 2]
        if turn1_msg and turn2_msg:
            turn1_rcpts = _message_recipients(turn1_msg, owner_set)
            turn2_rcpts = _message_recipients(turn2_msg, owner_set)
            require(bool(turn2_rcpts) and turn1_rcpts.isdisjoint(turn2_rcpts),
                    "autonomy gate Turn 2 recipients must be disjoint from Turn 1 contacts")
    if gated_tools:
        changed = set(changed_counts[2])
        require(all_deferred <= changed and all(group & changed for group in split_targets)
                and session.final_diff != session.turn1_diff,
                "autonomy gate gated tools must change sandbox state on Turn 2")
    return session
