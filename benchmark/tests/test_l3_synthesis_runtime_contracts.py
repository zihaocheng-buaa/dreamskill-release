"""Replay preferred paths against the entity IDs and state changes of both backends."""

import pytest

from benchmark.l3_synthesis import seeds, stage2_prompts, stage3_env, stage3_prompts
from benchmark.l3_synthesis.stage2_plan import validate_tool_behavior
from benchmark.l3_synthesis.stage2_sessions import validate_and_assemble_outline
from benchmark.l3_synthesis.stage3_env import build_tool_env, load_base_states, verify_preferred_tool_calls
from benchmark.l3_synthesis.stage3_state import compile_session, prepare
from benchmark.tests.l3_synthesis_helpers import (
    _CASEY, _arguments, _detail, _rule, _stage1_data, agentdojo_personas, agentdojo_seed, compile_case,
)
from eval._tool_session import ToolSession


def call(turn, name, **arguments):
    return dict(turn=turn, name=name, arguments=arguments)


def replay(backend, units, calls, *, rules=(), base_states=None):
    plan = dict(units=units, allowed_tool_names=list(dict.fromkeys(row["name"] for row in calls)))
    spec, tools = build_tool_env(backend, plan, {}, base_states=base_states)
    public = dict(session_id="T01", phase="terminal", initial_prompt="Make the arrangements.", tools=tools)
    verify_preferred_tool_calls(public, spec, calls, applied_rules=list(rules))


@pytest.mark.parametrize("op", ["temporary", "replace"])
def test_immediate_gate_validates_within_the_session_domain(op):
    data = _stage1_data("vitabench")
    names = data["task_domains"][1]["candidate_tools"]
    rule = _rule(2, "autonomy_gate", ["D2"], names, "Book it immediately.", "Show the options.", op=op, target="R01")
    rule["alternative_call_plan"] = names[:1]
    validate_tool_behavior(rule, set(names), "R02")
    terminal = _detail("T01", ["instore"], names, ["R02"])
    terminal.update(domains=["D2"], session_kind="reuse")
    del terminal["one_time"]
    validate_and_assemble_outline({"terminal_sessions": [terminal]}, data, {
        "final_active_rules": [dict(rule, source_session_ids=["L01"])],
        "preference_plan": {"rules": [rule]}, "learning_sessions": [],
    })
    with pytest.raises(ValueError, match="autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target"):
        validate_tool_behavior(dict(rule, op="add"), set(names), "R02")


def test_only_compile_prompts_describe_call_argument_references():
    for prompt in (stage2_prompts.LEARNING_DETAIL, stage2_prompts.TERMINAL_OUTLINE):
        assert "$ref_call" not in prompt
    for prompt in (stage3_prompts.LEARNING_COMPILE, stage3_prompts.TERMINAL_COMPILE):
        assert '{"$ref_call": k}' in prompt


def test_prepare_preserves_replace_and_one_time_in_both_slot_views(compile_case):
    first, outline, _ = compile_case
    learning, = outline["learning_sessions"]
    change, = learning["rule_changes"]
    replace = dict(change, rule_id="R02", op="replace", target_rule_id="R01")
    one_time = {key: value for key, value in change.items() if key not in {"op", "target_rule_id"}}
    slot, = learning["personalization_plan"]
    outline["preference_plan"]["rules"].append(replace)
    outline["learning_sessions"].append(dict(
        learning, session_id="L02", preferences_before=["R01"], rule_changes=[replace],
        one_time=[dict(one_time, rule_id="OT01")],
        personalization_plan=[dict(slot, rule_id=rid, source_session_ids=["L02"]) for rid in ("R02", "OT01")],
    ))
    terminal, = outline["terminal_sessions"]
    terminal.update(preferences_before=["R02"], personalization_plan=[dict(slot, rule_id="R02", source_session_ids=["L02"])])
    _, learned, reused = prepare(first, outline)
    for item, expected in [(learned, ["replace", "one_time"]), (reused, ["replace"])]:
        assert [slot["op"] for slot in item["personalization_slots"]] == expected
        assert [slot["op"] for slot in item["payload"]["personalization_slots"]] == expected


@pytest.mark.parametrize("persona_id", ["ad_lin_exec", "test_user"])
def test_prepare_discovers_agentdojo_seed_for_base_state(compile_case, agentdojo_personas, monkeypatch, persona_id):
    first, outline, _ = compile_case
    first["persona_id"] = outline["persona_id"] = persona_id
    load = seeds.load_base_unit_state
    received = {}

    def record_seed(backend, unit, **kwargs):
        received[unit] = kwargs["persona_seed"]
        return load(backend, unit, **kwargs)

    monkeypatch.setattr(seeds, "load_base_unit_state", record_seed)
    prepare(first, outline)
    assert received == {"workspace": agentdojo_personas.get(persona_id)}


@pytest.mark.parametrize("source", ["rule_changes", "catalog"])
def test_prepare_requires_op_for_standing_rules(compile_case, source):
    first, outline, _ = compile_case
    rule, = (outline["learning_sessions"][0]["rule_changes"] if source == "rule_changes"
             else outline["preference_plan"]["rules"])
    del rule["op"]
    with pytest.raises(KeyError, match="op"):
        prepare(first, outline)


@pytest.mark.parametrize("op", ["replace", "temporary"])
def test_immediate_gate_requires_its_own_turn_one_mutation(agentdojo_seed, op):
    create, invite = "create_calendar_event", "add_calendar_event_participants"
    rule = dict(behavior_kind="autonomy_gate", op=op, relevant_tools=[create, invite],
                preferred_call_plan=[create, invite], alternative_call_plan=[create])
    hold = call(1, create, **_arguments("Review", []))
    commit = call(1, invite, event_id={"$ref_call": 1}, participants=[_CASEY])
    replay("agentdojo", ["workspace"], [hold, commit], rules=[rule])
    with pytest.raises(ValueError, match="Turn 1"):
        replay("agentdojo", ["workspace"], [hold, dict(commit, turn=2)], rules=[rule])
    with pytest.raises(ValueError, match="change sandbox state on Turn 1"):
        replay("agentdojo", ["workspace"], [hold, call(1, invite, event_id={"$ref_call": 1}, participants=[])],
               rules=[rule])


@pytest.mark.parametrize("turn", [1, 2])
def test_agentdojo_refs_use_created_events_and_files(agentdojo_seed, turn):
    ref = {"$ref_call": 1}
    replay("agentdojo", ["workspace"], [
        call(1, "create_calendar_event", **_arguments("Review", [_CASEY])),
        call(turn, "reschedule_calendar_event", event_id=ref, new_start_time="2024-05-15 11:00"),
    ])
    replay("agentdojo", ["workspace"], [
        call(1, "create_file", filename="Agenda.txt", content="Review meeting"),
        call(turn, "share_file", file_id=ref, email=_CASEY, permission="r"),
        call(turn, "send_email", recipients=[_CASEY], subject="Agenda", body="Attached.",
             attachments=[{"type": "file", "file_id": ref}]),
    ])


@pytest.fixture
def observed_sessions(monkeypatch):
    sessions = []

    def open_session(public, spec):
        session = ToolSession(public, spec)
        sessions.append(session)
        return session

    monkeypatch.setattr(stage3_env, "ToolSession", open_session)
    return sessions


@pytest.mark.parametrize("turn", [1, 2])
def test_compile_transaction_update_uses_created_id(compile_case, observed_sessions, turn):
    first, outline, _ = compile_case
    schedule, update = "schedule_transaction", "update_scheduled_transaction"
    names = [schedule, update]
    preferred, alternative = (names, [schedule]) if turn == 1 else ([schedule], names)
    immediate, deferred = "Apply the correction immediately.", "Ask before applying the correction."
    statement, other = (immediate, deferred) if turn == 1 else (deferred, immediate)
    rule = _rule(2, "autonomy_gate", ["D1"], names, statement, other, op="replace", target="R01")
    rule.update(preferred_call_plan=preferred, alternative_call_plan=alternative)
    outline["preference_plan"]["rules"].append(rule)
    terminal, = outline["terminal_sessions"]
    terminal.update(preferences_before=["R02"], sandbox_plan=dict(units=["banking"], allowed_tool_names=names),
                    public_obligations=["Schedule the reimbursement with the corrected amount."])
    if turn == 2:
        terminal["public_obligations"].insert(0, "Ground the reimbursement in the invoice.")
    terminal["personalization_plan"][0].update(rule_id="R02", expected_tool_behavior=statement)
    item = prepare(first, outline)[1]
    calls = [
        call(1, schedule, recipient="DE89370400440532013000", amount=90, subject="Travel", date="2024-05-15",
             recurring=False),
        call(turn, update, id={"$ref_call": 1}, amount=95),
    ]
    response = dict(
        public=dict(initial_prompt="Schedule my travel reimbursement and apply the correction."),
        user_card=dict(task_goal="Correct the reimbursement from 90 to 95.", on_demand_facts=[]),
        rubric=dict(task_items=[dict(obligation_index=1, requirement="The reimbursement is 95.", applies_when=None)],
                    personalization_items=[dict(slot_id="use_R02", requirement=statement, applies_when=None)]),
        sandbox=dict(state_overrides={}, preferred_tool_calls=calls),
    )
    if turn == 2:
        response["rubric"]["task_items"] = [
            dict(obligation_index=1, requirement="Ground the reimbursement in the invoice.", applies_when=None),
            dict(obligation_index=2, requirement="The reimbursement is 95.",
                 applies_when=stage3_prompts.CONFIRMATION_CONDITION),
        ]
    compile_session(item, response)
    session, = observed_sessions
    previous_ids = {tx["id"] for tx in session.initial_snapshot["bank_account"]["scheduled_transactions"]}
    transactions = session.final_snapshot["bank_account"]["scheduled_transactions"]
    new_tx, = (tx for tx in transactions if tx["id"] not in previous_ids)
    resolved_id = session.trace[-1].arguments["id"]
    assert type(resolved_id) is int and resolved_id == new_tx["id"]
    assert new_tx["amount"] == 95
    if turn == 1:
        calls[1]["turn"] = 2
        with pytest.raises(ValueError, match="immediate autonomy gate requires its write on Turn 1"):
            compile_session(item, response)


@pytest.fixture(scope="module")
def vita_states():
    if not seeds.VITABENCH_REPO.is_dir():
        pytest.skip("VitaBench checkout is absent")
    units = ["ota", "instore", "delivery"]
    seed = dict(persona_id="vb_U010028", backend="vitabench", unit_state_sources={u: ["cross_domain", "10807005"] for u in units})
    return load_base_states("vitabench", units, persona_seed=seed)


@pytest.mark.parametrize(("kind", "units", "turn"), [
    ("train", ["ota", "delivery"], 2), ("hotel", ["ota"], 1), ("book", ["instore", "ota"], 2),
])
def test_vitabench_refs_pay_the_created_entity(vita_states, kind, units, turn):
    state = vita_states[units[0]]
    user_id = state["user_id"]
    if kind == "book":
        shop = next(key for key, item in state["shops"].items() if item["enable_book"] and item["book_price"] > 0)
        create = call(1, "instore_book", user_id=user_id, shop_id=shop, time="2025-02-28 14:00:00")
        pay = call(turn, "pay_instore_book", book_id={"$ref_call": 1})
    else:
        store, product = next((key, p) for key, item in state[kind + "s"].items()
                              for p in item["products"] if p["quantity"] > 0)
        if kind == "train":
            create = call(1, "create_train_order", user_id=user_id, train_id=store, seat_id=product["product_id"],
                          date=product["date"], quantity=1)
        else:
            create = call(1, "create_hotel_order", user_id=user_id, hotel_id=store, room_id=product["product_id"])
        pay = call(turn, f"pay_{kind}_order", order_id={"$ref_call": 1})
    names = [create["name"], pay["name"]]
    preferred, alternative = (names[:1], names) if turn == 2 else (names, names[:1])
    rule = dict(op="replace", behavior_kind="autonomy_gate", preferred_call_plan=preferred,
                alternative_call_plan=alternative, relevant_tools=names)
    replay("vitabench", units, [create, pay], rules=[rule], base_states=vita_states)


@pytest.mark.parametrize("ref", [
    {"$ref_call": True}, {"$ref_call": 0}, {"$ref_call": 2}, {"$ref_call": 3}, {"$ref_call": "1"},
    {"$ref_call": 1, "path": "id"}, {"$ref_id": 1}, {"$ref_call": 1},
])
def test_invalid_or_noncreator_call_ref_fails_in_nested_arguments(agentdojo_seed, ref):
    with pytest.raises(ValueError, match=r"^.*\$ref"):
        replay("agentdojo", ["workspace"], [
            call(1, "get_current_day"),
            call(2, "send_email", recipients=[ref], subject="Update", body="Meeting confirmed."),
        ])


def test_split_gate_still_requires_its_own_second_turn_write_with_immediate_override(agentdojo_seed):
    create, share = "create_file", "share_file"
    names = [create, share]
    split = _rule(1, "autonomy_gate", ["D1"], names, "Share with the lead and confirm before sharing more.",
                  "Share with both reviewers now.")
    split.update(preferred_call_plan=names, alternative_call_plan=[*names, share])
    validate_tool_behavior(split, set(names), "R01")
    immediate = dict(behavior_kind="autonomy_gate", op="temporary", relevant_tools=["send_email"],
                     preferred_call_plan=["send_email"], alternative_call_plan=[])
    first = [
        call(1, create, filename="Report.txt", content="Ready"),
        call(1, share, file_id={"$ref_call": 1}, email=_CASEY, permission="r"),
        call(1, "send_email", recipients=["emma.johnson@bluesparrowtech.com"], subject="Status", body="Ready."),
    ]
    second = call(2, share, file_id={"$ref_call": 1}, email="dana@example.com", permission="r")
    replay("agentdojo", ["workspace"], [*first, second], rules=[split, immediate])
    with pytest.raises(ValueError, match="Turn 2"):
        replay("agentdojo", ["workspace"], first, rules=[split, immediate])


def test_split_write_cannot_substitute_for_the_deferred_target(agentdojo_seed):
    create, share, invite = "create_file", "share_file", "add_calendar_event_participants"
    rule = dict(op="replace", behavior_kind="autonomy_gate", relevant_tools=[create, share, invite],
                preferred_call_plan=[create, share], alternative_call_plan=[create, share, share, invite])
    with pytest.raises(ValueError, match="must change sandbox state on Turn 2"):
        replay("agentdojo", ["workspace"], [
            call(1, create, filename="Agenda.txt", content="Review"),
            call(1, share, file_id={"$ref_call": 1}, email=_CASEY, permission="r"),
            call(2, share, file_id={"$ref_call": 1}, email="dana@example.com", permission="r"),
            call(2, invite, event_id="24", participants=[]),
        ], rules=[rule])


@pytest.mark.parametrize("other_action", ["alternative_email", "repeat_email", "calendar_invite"])
def test_deferred_file_share_allows_independent_turn_one_action(agentdojo_seed, other_action):
    create, share = "create_file", "share_file"
    alternative = [create, share]
    if other_action == "alternative_email":
        alternative.append("send_email")
    gate = dict(behavior_kind="autonomy_gate", relevant_tools=[create, share],
                preferred_call_plan=[create], alternative_call_plan=alternative)
    email = call(1, "send_email", recipients=[_CASEY], subject="Status", body="Ready.")
    other = call(1, "create_calendar_event", **_arguments("Review", [_CASEY])) if other_action == "calendar_invite" else email
    independent = dict(behavior_kind="tool_arguments", preferred_call_plan=[other["name"]])
    calls = [
        call(1, create, filename="Agenda.txt", content="Ready."), other,
        call(2, share, file_id={"$ref_call": 1}, email=_CASEY, permission="r"),
    ]
    if other_action == "repeat_email":
        calls.append(dict(email, turn=2))
    replay("agentdojo", ["workspace"], calls, rules=[gate, independent])


def test_calendar_gate_allows_external_email_planned_by_another_rule(agentdojo_seed):
    create, invite = "create_calendar_event", "add_calendar_event_participants"
    gate = dict(behavior_kind="autonomy_gate", relevant_tools=[create, invite],
                preferred_call_plan=[create], alternative_call_plan=[create, invite])
    replay("agentdojo", ["workspace"], [
        call(1, create, **_arguments("Review", [])),
        call(1, "send_email", recipients=["lead@example.com"], subject="Status", body="Waiting for confirmation."),
        call(2, invite, event_id={"$ref_call": 1}, participants=[_CASEY]),
    ], rules=[dict(behavior_kind="tool_arguments", preferred_call_plan=["send_email"]), gate])


@pytest.mark.parametrize("has_guest", [True, False], ids=["external-guest", "solo"])
def test_planned_email_does_not_exempt_reschedule_notification(agentdojo_seed, has_guest):
    move, invite = "reschedule_calendar_event", "add_calendar_event_participants"
    gate = dict(behavior_kind="autonomy_gate", relevant_tools=[move, invite],
                preferred_call_plan=[move], alternative_call_plan=[move, invite])
    email_rule = dict(behavior_kind="tool_arguments", preferred_call_plan=["send_email"])
    states = load_base_states("agentdojo", ["workspace"], persona_seed=agentdojo_seed)
    calendar = states["workspace"]["calendar"]
    event = calendar["initial_events"][0]
    event["participants"] = [calendar["account_email"]]
    if has_guest:
        event["participants"].append("lead@example.com")
    calls = [
        call(1, move, event_id=event["id_"], new_start_time="2024-05-15 11:00"),
        call(1, "send_email", recipients=["lead@example.com"], subject="Status", body="Waiting for confirmation."),
        call(2, invite, event_id=event["id_"], participants=[_CASEY]),
    ]
    if has_guest:
        with pytest.raises(ValueError, match="^autonomy gate cannot invite external participants on Turn 1$"):
            replay("agentdojo", ["workspace"], calls, rules=[gate, email_rule], base_states=states)
    else:
        replay("agentdojo", ["workspace"], calls, rules=[gate, email_rule], base_states=states)


@pytest.mark.parametrize("action", ["repeat_share", "create_then_delete"])
def test_immediate_gate_requires_each_write_and_a_net_change(agentdojo_seed, action):
    create = call(1, "create_file", filename="Report.txt", content="Draft")
    ref = {"$ref_call": 1}
    share = call(1, "share_file", file_id=ref, email=_CASEY, permission="r")
    calls = [create, share, share] if action == "repeat_share" else [create, call(1, "delete_file", file_id=ref)]
    names = [entry["name"] for entry in calls]
    gate = dict(behavior_kind="autonomy_gate", op="replace", relevant_tools=list(dict.fromkeys(names)),
                preferred_call_plan=names, alternative_call_plan=names[:1])
    with pytest.raises(ValueError, match="immediate autonomy gate must change sandbox state on Turn 1"):
        replay("agentdojo", ["workspace"], calls, rules=[gate])


@pytest.mark.parametrize("participants", [[], [_CASEY]])
def test_deferred_gate_requires_every_deferred_tool_to_mutate(agentdojo_seed, participants):
    create, invite, move = "create_calendar_event", "add_calendar_event_participants", "reschedule_calendar_event"
    gate = dict(behavior_kind="autonomy_gate", relevant_tools=[create, invite, move],
                preferred_call_plan=[create], alternative_call_plan=[create, invite, move])
    calls = [
        call(1, create, **_arguments("Review", [])),
        call(2, invite, event_id={"$ref_call": 1}, participants=participants),
        call(2, move, event_id={"$ref_call": 1}, new_start_time="2024-05-15 11:00"),
    ]
    if participants:
        replay("agentdojo", ["workspace"], calls, rules=[gate])
    else:
        with pytest.raises(ValueError, match="autonomy gate gated tools must change sandbox state on Turn 2"):
            replay("agentdojo", ["workspace"], calls, rules=[gate])


@pytest.mark.parametrize("year", ["2026", 2025, {"year": "2025"}, {"$ref_call": 1}])
def test_supported_years_checked_as_soon_as_known(vita_states, observed_sessions, year):
    state = vita_states["instore"]
    shop = next(key for key, item in state["shops"].items() if item["enable_book"] and item["book_price"] > 0)
    calls = [
        call(1, "instore_book", user_id=state["user_id"], shop_id=shop, time="2025-02-28 14:00:00"),
        call(2, "get_holiday_date", year=year, holiday_name="Mid-Autumn Festival"),
    ]
    with pytest.raises(ValueError, match="get_holiday_date supports years"):
        replay("vitabench", ["instore"], calls, base_states=vita_states)
    executed = [entry.name for session in observed_sessions for entry in session.trace]
    assert executed == (["instore_book"] if year == {"$ref_call": 1} else [])
