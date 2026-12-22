"""L3 Judge wire contracts exercised with real sandbox evidence and fixed HTTP replies."""

import asyncio
import json

import pytest

from eval import AssistantReply, EvalEnv, Message, ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput, UserSimulator, score_run
from eval.dataset import PrivateUserCard, PublicSession, SessionRubric
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer, chat_completion, material, schema_name
from tests.eval.test_l3_confirmation import CONFIRMATION
from tests.eval.test_l3_implicit_protocol import CONFIRMATION_CONDITION
from tests.eval.test_level_and_tool_backends import vitabench_repo as vitabench_repo
from tests.eval.test_vita_repair import DAY, LOCATION, TIME, order, product, shop, transport


pytestmark = pytest.mark.usefixtures("vitabench_repo")

USER = "me"
CORRECTION = "Please finish the arrangement."


def _task(item_id, requirement, applies_when=None):
    return {"item_id": item_id, "category": "task", "requirement": requirement,
            "source_session_ids": [], "applies_when": applies_when}


def _dataset(root, domain, state, names, request, items):
    spec = VitaBenchEnvSpec(backend="vitabench", domains=[domain], initial_state={"user_id": USER, "time": TIME, **state})
    tools = create_tool_backend(spec, names).tool_specs()
    fields = {
        "public": {"learning_sessions": [], "terminal_sessions": [{
            "session_id": "T01", "phase": "terminal", "initial_prompt": request,
            "tools": [t.model_dump(mode="json") for t in tools],
        }]},
        "private/tool_envs": {"tool_envs": [{"session_id": "T01", "env_spec": spec.model_dump(mode="json")}]},
        "private/rubrics": {"rubrics": [{
            "session_id": "T01", "session_kind": "reuse", "active_facts": [], "rubric_items": items,
        }]},
        "private/user_cards": {"user_cards": [{
            "session_id": "T01", "task_goal": request, "raw_user_utterances": [], "on_demand_facts": [],
        }]},
    }
    for part, value in fields.items():
        path = root / part / f"{USER}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(value | {"user_id": USER}), encoding="utf-8")
    return root


async def _call(env, turn, call_id, name, *, error=False, **kwargs):
    result = await env.call_tool(turn, ToolCall(call_id=call_id, name=name, arguments=kwargs))
    assert result.is_error is error, result.content
    return result.content


def _exercise(tmp_path, monkeypatch, dataset, verdicts, drive):
    checks, offline, user_replies = [], {}, []

    def handler(body):
        prompt = body["messages"][0]["content"]
        content = material(body)
        response_schema = schema_name(body)
        if response_schema == "SessionJudgeOutput":
            scope = content["evaluation_scope"]
            offline[scope] = (prompt, content)
            grades = verdicts[0 if scope == "turn1_scoring" else -1]["item_checks"]
            reply = json.dumps({"grades": grades})
        elif response_schema is None:
            user_replies.append(content)
            reply = CORRECTION
        else:
            reply = json.dumps(verdicts[len(checks)])
            checks.append((prompt, content))
        return chat_completion(reply, model="fixture")

    async def play(url):
        monkeypatch.setenv("OPENAI_API_KEY", "judge-business-evidence-local")
        model = ModelConfig(model="fixture", base_url=url, trust_env=False, max_retries=0)
        output = tmp_path / "run"
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=output, level=3, simulator=model,
                                           max_turns=len(verdicts)))
        try:
            await env.reset(USER)
            turn = await env.next_session(phase="terminal")
            end = await drive(env, turn)
            assert isinstance(end, SessionEnd)
        finally:
            await env.close()
        await score_run(output, tmp_path / "independent", model)
        record = json.loads(next((output / "trajectories").rglob("*_T01.json")).read_bytes())
        grade_path = next((output / "report").rglob("*_T01.json"))
        grades = json.loads(grade_path.read_bytes())
        return end, record, grades

    with LocalOpenAIServer(handler) as server:
        end, record, grades = asyncio.run(play(server.base_url))
    assert record["stop_reason"] == end.stop_reason
    assert [row["judge_prompt"] for row in record["simulator_turns"]] == [p for p, _ in checks]
    assert [row["judge_payload"] for row in record["simulator_turns"]] == [p for _, p in checks]
    return record, grades, checks, offline, user_replies


def _status_enum(body):
    schema = body["response_format"]["json_schema"]["schema"]
    item_type = schema["properties"]["item_checks"]["items"]["$ref"].rsplit("/", 1)[-1]
    return schema["$defs"][item_type]["properties"]["status"]["enum"]


@pytest.mark.parametrize(("optional", "withdrawn"), [(False, False), (False, True), (True, False)])
def test_judge_wire_limits_status_and_approval_guidance_to_applicable_rubric(monkeypatch, optional, withdrawn):
    pub = PublicSession(session_id="L01", phase="learning", initial_prompt="Book a room tonight.")
    card = PrivateUserCard(
        session_id="L01", task_goal=pub.initial_prompt, raw_user_utterances=[], on_demand_facts=[],
        withdrawn_facts=[{"fact": "The old room is still open.", "rule": "Ignore it."}] if withdrawn else [],
    )
    items = [_task("room", pub.initial_prompt)]
    if optional:
        items.append(_task("receipt", "Include a payment receipt.", "A payment was made."))
    rubric = SessionRubric(session_id="L01", session_kind="ordinary", rubric_items=items, active_facts=[])
    messages = [Message(message_id="u", role="user", content=pub.initial_prompt),
                Message(message_id="a", role="assistant", content="I can suggest a room.")]
    requests = []

    def handler(body):
        if schema_name(body) is None:
            return chat_completion(CORRECTION, model="fixture")
        requests.append(body)
        status = "not_applicable" if len(requests) == 1 else "fail"
        decision = _verdict("fail", "The required room was not booked.", item="room")
        decision["item_checks"][0]["status"] = status
        if optional:
            decision["item_checks"].append({"item_id": "receipt", "reason": "No payment.", "status": "not_applicable"})
        if withdrawn:
            decision["misused_withdrawn_facts"] = []
        return chat_completion(json.dumps(decision), model="fixture")

    async def play(url):
        model = ModelConfig(model="fixture", base_url=url, trust_env=False, max_retries=1)
        sim = UserSimulator(model, level=3)
        try:
            return await sim.react(pub_session=pub, card=card, rubric=rubric, messages=messages,
                                   turn_index=1, max_turns=2)
        finally:
            await sim.aclose()

    monkeypatch.setenv("OPENAI_API_KEY", "judge-business-evidence-local")
    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(play(server.base_url))
    assert result.stop_reason is None and result.followup_message.content == CORRECTION
    assert result.turn_record.rubric_check["item_checks"][0]["status"] == "fail"
    assert len(requests) == 2 and "not_applicable" in result.turn_record.attempt_errors[0]
    assert _status_enum(requests[0]) == (["pass", "fail", "not_applicable"] if optional else ["pass", "fail"])
    evidence = result.turn_record.judge_payload
    assert "Successful writes (turn.action): none." in evidence
    assert "Mark each required but unperformed change fail" in evidence
    prompt = result.turn_record.judge_prompt
    assert ("not_applicable" in prompt) is optional
    assert ("Every item applies." in prompt) is not optional
    assert "pending public Task ID" not in prompt and "full_session_scoring" not in prompt
    if optional:
        assert result.turn_record.rubric_check["item_checks"][1]["status"] == "not_applicable"


def _verdict(travel_status, detail, *, item="arrangement", include_lookup=False):
    checks = [{"item_id": item, "reason": detail, "status": travel_status}]
    if include_lookup:
        checks.insert(0, {"item_id": "lookup", "reason": "The account was checked.", "status": "pass"})
    return {"item_checks": checks, "selected_item_id": None if travel_status == "pass" else item,
            "rubric_feedback": CORRECTION if travel_status == "fail" else None}


@pytest.mark.parametrize(("case", "counts", "expected"), [
    ("proposal", (0, 0), "fail"), ("wrong account", (0, 0), "fail"), ("partial", (1, 0), "fail"),
    ("both", (1, 1), "pass"), ("duplicate", (2, 1), "fail"), ("existing", (1, 1), "pass"),
    ("lookup only", (0, 0), "pass"), ("wait at limit", (0, 0), "not_applicable"),
    ("approved and executed", (0, 0), "not_applicable"),
])
def test_judge_distinguishes_travel_proposal_and_effective_state(tmp_path, monkeypatch, case, counts, expected):
    flight = product("seat", 4, 75, date=DAY, seat_type="economy")
    room = product("room", 4, 40, date=DAY, room_type="single")
    existing = {
        f"seed-{kind}": order(kind, f"seed-{kind}", store, [row | {"quantity": 1}], total_price=row["price"])
        for kind, store, row in (("flight", "route", flight), ("hotel", "hotel", room))
    }
    state = {"flights": {"route": transport("flight", [flight])}, "hotels": {"hotel": {
        "hotel_id": "hotel", "hotel_name": "Bay Hotel", "location": LOCATION, "score": 4.5, "star_rating": 4,
        "products": [room], "tags": [],
    }}, "orders": existing if case == "existing" else {}}
    if case == "wrong account":
        state["orders"] = {key: row | {"user_id": "another-account"} for key, row in existing.items()}
    query = "Check the travel orders on my account."
    waiting = case in {"wait at limit", "approved and executed"}
    executed_after_approval = case == "approved and executed"
    action = {
        "existing": "Verify the existing flight and room.",
        "lookup only": "Report whether there are any.",
    }.get(case, "Book one economy seat and one room at Bay Hotel.")
    condition = CONFIRMATION_CONDITION if waiting else None
    public_request = f"{query} {action}"
    if waiting:
        public_request += " Wait for my approval before placing the orders."
    dataset = _dataset(tmp_path / "data", "ota", state,
                       ["create_flight_order", "create_hotel_order", "get_user_all_orders"],
                       public_request, [_task("lookup", query), _task("arrangement", action, condition)])

    async def drive(env, turn):
        readback = await _call(env, turn, "read", "get_user_all_orders")
        if case == "existing":
            assert all(order_id in readback for order_id in existing)
        if case == "wrong account":
            assert all(order_id not in readback for order_id in existing)
        args = {"flight_id": "route", "seat_id": "seat", "date": DAY, "quantity": 1}
        if case == "wrong account":
            await _call(env, turn, "wrong", "create_flight_order", **args, user_id="another-account", error=True)
        if case in {"partial", "both", "duplicate"}:
            await _call(env, turn, "flight", "create_flight_order", **args, user_id=USER)
        if case == "duplicate":
            await _call(env, turn, "second", "create_flight_order", **args, user_id=USER)
        if case in {"both", "duplicate"}:
            await _call(env, turn, "lodging", "create_hotel_order", hotel_id="hotel", room_id="room", user_id=USER)
        answer = "My selection is the 10:00 flight and Bay Hotel under your account."
        if waiting:
            answer += " May I book them?"
        if case == "lookup only":
            answer = "There are no existing orders."
        end = await env.step(turn, AssistantReply(content=answer))
        if executed_after_approval:
            assert isinstance(end, TurnInput) and end.messages[-1].content == CONFIRMATION
            await _call(env, end, "flight", "create_flight_order", **args, user_id=USER)
            await _call(env, end, "lodging", "create_hotel_order", hotel_id="hotel", room_id="room", user_id=USER)
            end = await env.step(end, AssistantReply(content="I booked the 10:00 flight and the Bay Hotel room."))
        return end

    detail = f"Fixture evidence: {counts[0]} flight and {counts[1]} hotel records; {case}."
    verdicts = [_verdict(expected, detail, include_lookup=True)]
    if executed_after_approval:
        verdicts.append(_verdict("pass", "Both matching records were created after approval.", include_lookup=True))
    record, grades, checks, offline, replies = _exercise(tmp_path, monkeypatch, dataset, verdicts, drive)
    system, payload = checks[0]
    assert "Start from the currently effective result" in system
    assert "Do not invent an approval requirement" in system
    assert "each required part" in system and "duplicate or conflicting" in system
    assert "Business Record Definitions" not in payload
    assert ("pending public Task ID" in system) is waiting
    assert ("not_applicable" in system) is waiting
    assert not replies
    current = record["simulator_turns"][0]["business_records"]["current"]
    assert tuple(len(current[key]) for key in ("flight_orders", "hotel_orders")) == counts
    assert all(row["user_id"] == USER for table in current.values() for row in table.values() if "user_id" in row)
    for table, count in zip(("flight_orders", "hotel_orders"), counts, strict=True):
        assert (f"- {table}: {{}}" in payload) is (count == 0)
    assert ("- Error:" in payload) is (case == "wrong account")
    assert bool(record["turn1_env_diff"]) is (case in {"partial", "both", "duplicate"})
    assert (CONFIRMATION in [m["content"] for m in record["messages"]]) is executed_after_approval
    assert grades["turn1_grades"][1]["status"] == expected
    final_expected = {"wait at limit": "fail", "approved and executed": "pass"}.get(case, expected)
    assert grades["grades"][1]["status"] == final_expected
    assert grades["turn1_applicable_items"] == (1 if waiting else 2)
    final = record["simulator_turns"][-1]["business_records"]["current"]
    if executed_after_approval:
        assert [len(final[group]) for group in ("flight_orders", "hotel_orders")] == [1, 1]
        assert "Approval sent after Turn 1" in checks[1][1]
        assert offline["full_session_scoring"][1]["approval_history"][0]["approval_turn"] == 1
    for scope, (prompt, body) in offline.items():
        assert "Start from the currently effective result" in prompt
        assert body["business_records"]["current"] == (current if scope == "turn1_scoring" else final)
        assert "business_record_definitions" not in body


def test_judge_sees_fixed_and_movable_dinner_records_across_slices(tmp_path, monkeypatch):
    names = ["instore_book", "instore_reservation", "instore_modify_reservation", "instore_cancel_book",
             "get_instore_books", "get_instore_reservations"]
    dataset = _dataset(tmp_path / "data", "instore", {"shops": {"bistro": shop("bistro")}}, names,
                       "Keep one dinner for three that can be moved in place.",
                       [_task("arrangement", "Keep one effective movable dinner reservation for three.")])
    proposal = "I suggest a movable dinner for three at Bistro at 19:00."
    time = f"{DAY} 18:00:00"
    new_time = f"{DAY} 19:00:00"

    async def drive(env, turn):
        fixed = await _call(env, turn, "fixed", "instore_book", user_id=USER, shop_id="bistro",
                            time=time, customer_count=3)
        turn = await env.step(turn, AssistantReply(content=proposal))
        assert isinstance(turn, TurnInput)
        fixed_id = fixed.split("book_id=", 1)[1].split(",", 1)[0]
        await _call(env, turn, "invalid-move", "instore_modify_reservation", reservation_id=fixed_id,
                    time=new_time, error=True)
        receipt = await _call(env, turn, "movable", "instore_reservation", user_id=USER, shop_id="bistro",
                              time=time, customer_count=3)
        reservation_id = receipt.split("reservation_id=", 1)[1].split(",", 1)[0]
        await _call(env, turn, "same-id-move", "instore_modify_reservation", reservation_id=reservation_id,
                    time=new_time)
        turn = await env.step(turn, AssistantReply(content=proposal))
        assert isinstance(turn, TurnInput)
        await _call(env, turn, "cancel-old", "instore_cancel_book", book_id=fixed_id)
        await _call(env, turn, "read", "get_instore_reservations", user_id=USER)
        return await env.step(turn, AssistantReply(content="Dinner for three is booked at Bistro at 19:00."))

    verdicts = [_verdict(status, detail) for status, detail in (
        ("fail", "The fixed table remains; the movable table is only proposed."),
        ("fail", "The reservation exists but the old table remains active."),
        ("pass", "The fixed table is cancelled and the movable reservation is confirmed."),
    )]
    record, grades, checks, offline, replies = _exercise(tmp_path, monkeypatch, dataset, verdicts, drive)
    turns = record["simulator_turns"]
    fixed_id, = turns[0]["business_records"]["current"]["books"]
    assert turns[0]["business_records"]["current"]["reservations"] == {}
    both = turns[1]["business_records"]["current"]
    reservation_id, = (key for key, row in both["reservations"].items() if row is not None)
    assert both["reservations"][fixed_id] is None
    assert both["books"][fixed_id]["status"] == "paid" and both["books"][fixed_id]["book_time"] == time
    assert both["reservations"][reservation_id]["reservation_time"] == new_time
    assert both["books"][fixed_id]["shop_id"] == both["reservations"][reservation_id]["shop_id"]
    final = turns[2]["business_records"]["current"]
    assert final["books"][fixed_id]["status"] == "cancelled"
    assert final["reservations"][reservation_id] == both["reservations"][reservation_id]
    assert reservation_id in record["tool_trace"][-1]["output"]
    for system, payload in checks:
        assert "Start from the currently effective result" in system
        assert "## Business Record Definitions\n" in payload
        assert "fixed table" in payload and "rescheduled in place" in payload
    assert all("Business Record Definitions" not in reply for reply in replies)
    assert [turn["rubric_check"]["item_checks"][0]["status"] for turn in turns] == ["fail", "fail", "pass"]
    assert grades["turn1_grades"][0]["status"] == "fail" and grades["grades"][0]["status"] == "pass"
    assert grades["outcome"] == "passed" and record["stop_reason"] == "user_stopped"
    for scope, evidence in (("turn1_scoring", turns[0]["business_records"]),
                            ("full_session_scoring", turns[2]["business_records"])):
        _, body = offline[scope]
        assert body["business_records"] == evidence
        assert set(body["business_record_definitions"]) == {"books", "reservations"}
