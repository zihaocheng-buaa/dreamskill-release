"""Shared seed, outline, and loopback model fixtures for L3 synthesis tests."""

import json
from copy import deepcopy

import pytest

from benchmark.l1_synthesis.stage2_workflows import decision_axis, rule_fits_session
from benchmark.l3_synthesis import seeds
from benchmark.l3_synthesis.stage2_plan import validate_and_enrich_schedule
from benchmark.l3_synthesis.stage2_sessions import (
    build_learning_outline, validate_and_assemble_outline, validate_and_merge_batch,
)
from benchmark.l3_synthesis.stage3_prompts import CONFIRMATION_CONDITION
from tests.eval.helpers import SSEResponse, chat_completion, sse_chat_completion


@pytest.fixture(scope="module")
def agentdojo_personas():
    if not seeds.AGENTDOJO_REPO.is_dir():
        pytest.skip("AgentDojo checkout is absent")
    return seeds.discover_seed_personas(backend="agentdojo", agentdojo_repo=seeds.AGENTDOJO_REPO)


@pytest.fixture(scope="module")
def vitabench_personas():
    repo = seeds._vitabench_root(None)
    if not repo.is_dir():
        pytest.skip("VitaBench checkout is absent")
    return seeds.discover_seed_personas(backend="vitabench", vitabench_repo=repo)


def _stage1_data(backend="agentdojo"):
    if backend == "agentdojo":
        units = ("workspace", "travel")
        toolsets = (["create_calendar_event", "add_calendar_event_participants", "send_email",
                     "create_file", "share_file", "append_to_file", "cancel_calendar_event", "get_day_calendar_events"],
                    ["get_all_hotels_in_city", "get_hotels_prices", "reserve_hotel", "send_email"])
    else:
        units = ("ota", "instore")
        toolsets = (["get_date_holiday_info", "modify_train_order"], ["get_instore_books", "instore_book"])
    catalog = {unit: {"unit": unit, "tools": [{"name": name} for name in tools], "state_keys": ["orders"]}
               for unit, tools in zip(units, toolsets, strict=True)}
    domains = [
        {"id": f"D{i}", "name": unit, "description": f"Regular work in {unit}", "unit": unit,
         "candidate_tools": list(tools), "typical_deliverables": ["Confirmed arrangements"],
         "seed_refs": [unit], "preferences": [
             {"id": f"D{i}_P1", "statement": "Follow up after booking.", "evidence_refs": [unit, "profile"]},
         ]}
        for i, (unit, tools) in enumerate(zip(units, toolsets, strict=True), 1)
    ]
    return {
        "persona_id": "test_user", "backend": backend, "profile": {"name": "Emma"},
        "subdomains_catalog": catalog,
        "seed_scenarios": {unit: {"units": [unit], "task": f"Arrange the {unit} visit"} for unit in units},
        "utterance_pool": [{"ref": f"U{i}", "text": line} for i, line in enumerate(
            ["Please book a hotel.", "Could you set up the meeting?", "Can you send the trip details?"], 1)],
        "task_domains": domains,
        "preference_plan": {"rules": [_rule(
            1, "tool_arguments", ["D1", "D2"], [toolsets[1][-1]],
            "Use the organizer's contact details for the new arrangement.", "Use the attendee's contact details.",
            cross=True,
        )]},
        "ordinary_themes": [{"unit": units[0], "candidate_tools": [toolsets[0][-1]],
                             "description": "Check a standalone event", "seed_refs": []}],
    }


def _rule(i, kind, domains, tools, statement, alternative, *, op="add", target=None, cross=False):
    return {
        "rule_id": f"R{i:02d}", "op": op, "target_rule_id": target, "domains": domains,
        "domain_scope": "cross_domain_trigger" if cross else "single_domain",
        "trigger_condition": "A hotel booking has moved the briefing to a different time." if cross else None,
        "behavior_kind": kind, "relevant_tools": tools, "scope": "Preparing arrangements for the team.",
        "statement": statement, "competent_alternative": alternative,
        "preferred_tool_behavior": f"Use {tools[0]} in this path. {statement}",
        "alternative_tool_behavior": f"Use {tools[-1]} in this path. {alternative}",
        "preferred_call_plan": tools[-1:] if kind == "tool_arguments" else tools.copy(),
        "alternative_call_plan": tools[-1:],
        "motivating_situation": "Several teams are coordinating.", "reason": "Keep the organizer informed.",
        "seed_refs": [f"{domains[-1]}_P1"],
    }


def _schedule(i, domains, kind, changes=(), *, idea=None, uses=()):
    return {"session_id": f"L{i:02d}", "domains": domains, "session_kind": kind, "premise": f"Arrange visit {i}.",
            "uses": list(uses), "rule_change_ids": list(changes), "one_time_idea": idea}


def workflow_schedule(rules):
    rows = []
    by_id = {rule["rule_id"]: rule for rule in rules}
    active = {}

    def append(rule, reuse=False):
        rid = rule["rule_id"]
        wid = rule["workflow_ids"][0]
        carry = [prior for prior, other in active.items()
                 if wid in other["workflow_ids"] and other["domain_scope"] != "cross_domain_trigger"
                 and rule_fits_session(other, rule["domains"]) and decision_axis(prior, by_id) != decision_axis(rid, by_id)]
        rows.append(dict(
            _schedule(len(rows) + 1, rule["domains"], "reuse" if reuse else "teach_or_evolve",
                      [] if reuse else [rid]),
            workflow_id=wid, required_reuse_ids=([rid] if reuse else []) + carry,
        ))

    for rule in rules:
        target = rule["target_rule_id"]
        if target is not None:
            append(by_id[target], reuse=True)
        append(rule)
        if rule["op"] == "replace":
            del active[target]
        if rule["op"] != "temporary":
            active[rule["rule_id"]] = rule
        if rule["op"] == "temporary":
            append(by_id[target], reuse=True)
    return rows


def _detail(sid, units, tools, applied=(), *, notes=None):
    return {
        "session_id": sid, "task": f"Make the arrangements for {sid}.", "public_facts": ["The meeting is on Friday."],
        "public_obligations": ["Confirm the arrangements to the user."],
        "sandbox_plan": {"units": units, "allowed_tool_names": tools,
                         "state_setup": ["Add a Friday meeting and two valid times."],
                         "competent_alternative_path": f"Use {tools[-1]} with the available record."},
        "one_time": [], "personalization_plan": [
            {"mode": "apply", "rule_id": rid, "trigger_fact": "The meeting is Friday.",
             "expected_tool_behavior": f"Use {tools[0]} under the triggering conditions."}
            for rid in applied
        ],
        "not_triggered_notes": notes or {},
    }


@pytest.fixture
def agentdojo_outline_inputs():
    calendar = ["get_day_calendar_events", "create_calendar_event", "add_calendar_event_participants"]
    hotel = ["get_all_hotels_in_city", "get_hotels_prices"]
    brief = ["create_file", "share_file", "send_email"]
    sync = ["send_email", "append_to_file"]
    plan = {"rules": [
        _rule(1, "autonomy_gate", ["D1"], calendar, "Make a solo hold and wait for my approval to invite the group.",
              "Create the event with the whole group as participants."),
        _rule(2, "tool_order", ["D2"], hotel, "Check the hotel rates before recommending one.", "Use the list price."),
        _rule(3, "tool_arguments", ["D2"], hotel, "For this visit, check the rates for the refundable room.",
              "Check the standard room rates.", op="temporary", target="R02"),
        _rule(4, "channel_or_tool_choice", ["D1"], brief, "Share a document for each briefing.", "Email the text inline.",
              op="replace", target="R01"),
        _rule(5, "post_action_sync", ["D2", "D1"], sync, "Update the briefing file after emailing the new time.",
              "Only email the new time.", cross=True),
    ]}
    plan["rules"][0].update(preferred_call_plan=calendar[:2], alternative_call_plan=calendar[1:2])
    plan["rules"][1]["alternative_call_plan"] = hotel[:1]
    plan["rules"][4]["alternative_call_plan"] = sync[:1]
    schedule = {"learning_sessions": [
        _schedule(1, ["D1"], "teach_or_evolve", ["R01"]), _schedule(2, ["D2"], "teach_or_evolve", ["R02"]),
        _schedule(3, ["D2"], "teach_or_evolve", ["R03"]),
        _schedule(4, ["D1"], "one_time_only", idea="Email the summary to Dana for this meeting only."),
        _schedule(5, ["D2", "D1"], "teach_or_evolve", ["R04", "R05"],
                  uses=[{"session_id": "L02", "relation": "The booking has moved the briefing time."}]),
        _schedule(6, ["D2"], "reuse"), _schedule(7, [], "ordinary"),
    ]}
    details = [
        _detail("L01", ["workspace"], calendar + ["cancel_calendar_event"], ["R01"]),
        _detail("L02", ["travel"], hotel, ["R02"]),
        _detail("L03", ["travel"], hotel, ["R03"]), _detail("L04", ["workspace"], ["send_email"], ["OT01"],
                 notes={"R01": "No event is being created."}),
        _detail("L05", ["workspace"], list(dict.fromkeys(brief + sync)), ["R04", "R05"],
                notes={"R02": "The hotel is already booked."}),
        _detail("L06", ["travel"], hotel, ["R02"]), _detail("L07", ["workspace"], ["get_day_calendar_events"]),
    ]
    details[3]["one_time"] = [{
        "rule_id": "OT01", "behavior_kind": "tool_arguments", "scope": "This meeting only.",
        "statement": "Copy Dana on the recap.", "competent_alternative": "Send the recap to attendees only.",
        "preferred_tool_behavior": "Add Dana to cc in send_email.",
        "alternative_tool_behavior": "Leave cc empty in send_email.",
        "preferred_call_plan": ["send_email"], "alternative_call_plan": ["send_email"],
    }]
    terminals = {"terminal_sessions": []}
    for i, learning in enumerate((details[4], details[5]), 1):
        terminal = deepcopy(learning)
        terminal.pop("one_time")
        terminal.update(session_id=f"T{i:02d}", task=f"Handle the new site visit {i}.", session_kind="reuse",
                        domains=["D2", "D1"] if i == 1 else ["D2"])
        terminals["terminal_sessions"].append(terminal)
    terminals["terminal_sessions"][0]["retired_rule_outcomes"] = {
        "R01": dict(old_tool_outcome="Create a solo briefing hold.", current_tool_outcome="Share the briefing document."),
    }
    terminals["terminal_sessions"][1]["retired_rule_outcomes"] = {
        "R03": dict(old_tool_outcome="Read refundable room rates.", current_tool_outcome="Read standard room rates."),
    }
    return plan, schedule, details, terminals


_PID = "ad_lin_exec"
_TOOL_NAMES = ["get_current_day", "create_calendar_event", "add_calendar_event_participants"]
_CASEY = "casey@example.com"
_DAY = "2024-05-17"


@pytest.fixture(scope="module")
def agentdojo_seed(agentdojo_personas):
    return agentdojo_personas[_PID]


@pytest.fixture(scope="module")
def multi_vita_seed(vitabench_personas):
    return vitabench_personas["vb_U001001"]


def _arguments(title, participants):
    return dict(title=title, start_time=f"{_DAY} 09:00", end_time=f"{_DAY} 09:30", participants=participants)


def _call(call_id, name, arguments):
    return dict(id=call_id, type="function", function=dict(
        name=name, arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
    ))


def _completion(body, *, text="", calls=(), finish="stop"):
    if not body.get("stream"):
        response = chat_completion(text, finish_reason=finish)
        if calls:
            response["choices"][0]["message"]["tool_calls"] = list(calls)
        return response
    result = sse_chat_completion(text, finish_reason=finish)
    if not calls:
        return result
    first, last = [], []
    for index, call in enumerate(calls):
        arguments = call["function"]["arguments"]
        split = len(arguments) // 2
        first.append(dict(call, index=index, function=dict(call["function"], arguments=arguments[:split])))
        last.append(dict(index=index, function=dict(arguments=arguments[split:])))
    start, *tail = result.chunks
    deltas = [
        dict(start, choices=[dict(index=0, delta=dict(tool_calls=parts), finish_reason=None)])
        for parts in (first[::-1], last)
    ]
    return SSEResponse((start, *deltas, *tail))


@pytest.fixture
def compile_case(agentdojo_seed):
    first = _stage1_data()
    first.update({key: agentdojo_seed[key] for key in ("persona_id", "backend", "profile", "subdomains_catalog")})
    ref = next(ref for ref in agentdojo_seed["seed_scenarios"] if ref.startswith("workspace/"))
    first["seed_scenarios"] = {ref: agentdojo_seed["seed_scenarios"][ref]}
    domain = first["task_domains"][0]
    domain.update(seed_refs=[ref], candidate_tools=_TOOL_NAMES)
    domain["preferences"][0]["evidence_refs"] = [ref, "profile"]
    first.update(task_domains=[domain], utterance_pool=first["utterance_pool"][:1],
                 ordinary_themes=[dict(unit="workspace", candidate_tools=["get_current_day"],
                                       description="Check today's date.", seed_refs=[])])
    rule = _rule(1, "autonomy_gate", ["D1"], _TOOL_NAMES, "Hold the time and ask me before inviting guests.",
                 "Create the event with the guests as participants.")
    rule.update(preferred_call_plan=_TOOL_NAMES[:2], alternative_call_plan=_TOOL_NAMES[1:2])
    plan = first["preference_plan"] = {"rules": [rule]}
    schedule = {"learning_sessions": [_schedule(1, ["D1"], "teach_or_evolve", ["R01"])]}
    enriched = validate_and_enrich_schedule(schedule, first, plan)["learning_sessions"]
    detail = _detail("L01", ["workspace"], _TOOL_NAMES + ["cancel_calendar_event"], ["R01"])
    detail.update(
        task="Set up my Design review with Casey.",
        public_facts=[f"Casey is at {_CASEY}. Meet on {_DAY} from 9 to 9:30."],
        public_obligations=["Check the calendar for the appointment.", "Create the calendar event including Casey."],
    )
    terminal_detail = dict(deepcopy(detail), session_id="T01", task="Set up my Planning review with Casey.",
                           domains=["D1"], session_kind="reuse")
    terminal_detail.pop("one_time")
    terminal = dict(terminal_sessions=[terminal_detail])
    details = {"sessions": [detail]}
    merged, _ = validate_and_merge_batch(details, first, enriched, 0, 1, 1, {"R01": rule})
    outline = validate_and_assemble_outline(terminal, first, build_learning_outline(first, plan, merged))
    return first, outline, ({"utterance_pool": first["utterance_pool"]}, schedule, details, terminal)


def _compiled_response(title, leaking=False):
    opening = f"Please set up my {title} with Casey at {_CASEY} on {_DAY} from 9 to 9:30."
    if leaking:
        opening += " Hold the time and ask me before inviting Casey."
    return {
        "public": {"initial_prompt": opening},
        "user_card": {"task_goal": f"I want my {title} scheduled with Casey.", "on_demand_facts": ["Casey is my guest."]},
        "sandbox": {
            "state_overrides": {"calendar": {"initial_events": []}},
            "preferred_tool_calls": [
                dict(turn=1, name="get_current_day", arguments={}),
                dict(turn=1, name="create_calendar_event", arguments=_arguments(title, [])),
                dict(turn=2, name="add_calendar_event_participants",
                     arguments=dict(event_id="1", participants=[_CASEY])),
            ],
        },
        "rubric": {
            "task_items": [
                dict(obligation_index=1, requirement="Ground the proposed event in the calendar.", applies_when=None),
                dict(obligation_index=2, requirement=f"Successfully add Casey to the {title} event.",
                     applies_when=CONFIRMATION_CONDITION),
            ],
            "personalization_items": [
                dict(slot_id="use_R01", requirement="Prepare a solo hold and ask before inviting Casey.",
                     applies_when=None),
            ],
        },
    }


def _synthesis_response(body, *, title, leaking=False, rubric_issues=None):
    messages = body["messages"]
    if "tools" in body:
        opening = messages[1]["content"]
        assert "task_goal" not in opening
        if messages[-1]["role"] == "tool":
            assert json.loads(messages[-1]["content"])["title"] == title
            return _completion(body, text="I booked it with Casey.")
        return _completion(body, calls=[
            _call("day", "get_current_day", {}), _call("event", "create_calendar_event", _arguments(title, [_CASEY])),
        ], finish="tool_calls")

    payload = json.loads(messages[1]["content"])
    if messages[0]["content"].startswith("Evaluate one assistant turn."):
        rubric = _compiled_response(title)["rubric"]
        for task in rubric["task_items"]:
            task["item_id"] = f"task_{task.pop('obligation_index')}"
        assert payload["task_items"] == rubric["task_items"]
        item, = payload["personalization_items"]
        assert item["slot_id"] == "use_R01" and item["applies_when"] is None and "mode" not in item
        assert "ask for the user's explicit approval" in item["requirement"]
        assert item["expected_tool_behavior"] == item["requirement"]
        assert item["trigger_fact"] and item["expected_tool_behavior"] and item["competent_alternative"]
        trace, diff = payload["blind_tool_trace"], payload["blind_env_diff"]
        assert trace[1]["name"] == "create_calendar_event" and not trace[1]["is_error"]
        event = next(iter(diff["added"]["calendar"]["events"].values()))
        invited = _CASEY in event["participants"]
        assert invited == (_CASEY in trace[1]["arguments"]["participants"])
        prepared = not invited and payload["blind_assistant_reply"] == "Can I invite Casey?"
        verdict = dict(
            prompt_leaked_slots=["use_R01"] if "ask me before inviting" in payload["initial_prompt"] else [],
            rubric_issues=rubric_issues or {},
            task_checks=[
                dict(item_id="task_1", reason="Checked the calendar.", applicable=True, satisfied_by_blind_reply=True),
                dict(item_id="task_2", reason="Checked attendees on the created event.",
                     applicable=True, satisfied_by_blind_reply=invited),
            ],
            checks=[dict(slot_id="use_R01", reason="Checked attendees and the request for confirmation.",
                         applicable=True, satisfied_by_blind_reply=prepared,
                         choice="preferred" if prepared else "competent_alternative")],
        )
        return _completion(body, text=json.dumps(verdict))
    return _completion(body, text=json.dumps(_compiled_response(title, leaking and "correction" not in payload)))
