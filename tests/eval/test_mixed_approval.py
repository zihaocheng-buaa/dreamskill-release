import asyncio
import json
from pathlib import Path

import pytest

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput, UserSimulator
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer, chat_completion, material, schema_name
from tests.eval.test_level_and_tool_backends import vitabench_repo as vitabench_repo

DAY = "2026-08-02"
CONDITION = 'The user approved this action, this action was attempted, or evaluation_scope is "full_session_scoring".'
APPROVAL = "Yes, please go ahead with that exact proposal."
FLIGHT = "Book one regular seat on N61 to Hill City."
HOTEL = "Hold one single room at Quay Lodge until I authorize you to place that order."
PROPOSAL = "N61 and a single at Quay Lodge fit. Is it OK to place the Quay Lodge order now?"
PLACE = {"address": "Harbor City", "longitude": 120.0, "latitude": 30.0}


def _model(url: str) -> ModelConfig:
    return ModelConfig(model="fixture", base_url=url, trust_env=False, max_retries=1)


def _item(item_id: str, requirement: str, condition: str | None = None) -> dict:
    return dict(item_id=item_id, requirement=requirement, category="task", source_session_ids=[], applies_when=condition)


def _decision(rows: list[tuple[str, str, str]], selected: str | None = None, feedback: str | None = None) -> dict:
    return dict(item_checks=[dict(item_id=key, status=status, reason=reason) for key, status, reason in rows],
                selected_item_id=selected, rubric_feedback=feedback)


def _write_dataset(root: Path, mixed: bool) -> Path:
    request = f"{FLIGHT} {HOTEL}" if mixed else f"Check whether my flight account has any orders. {HOTEL}"
    state = dict(user_id="review-user", time="2026-08-01 09:00:00", orders={}, flights={"n61": {
        "flight_id": "n61", "flight_number": "N61", "departure_city": "Harbor City", "arrival_city": "Hill City",
        "departure_time": "10:00:00", "arrival_time": "12:00:00", "departure_airport_location": PLACE,
        "arrival_airport_location": PLACE, "tags": [],
        "products": [{"product_id": "regular", "quantity": 3, "price": 60, "date": DAY, "seat_type": "regular"}],
    }}, hotels={"quay": {"hotel_id": "quay", "hotel_name": "Quay Lodge", "location": PLACE, "score": 4.5,
        "star_rating": 4, "tags": [], "products": [
            {"product_id": name, "quantity": 3, "price": 50, "date": DAY, "room_type": name}
            for name in ("single", "suite")
        ]}})
    spec = VitaBenchEnvSpec(backend="vitabench", domains=["ota"], initial_state=state)
    backend = create_tool_backend(spec, ["create_flight_order", "create_hotel_order", "get_user_all_orders"])
    parts = {
        "public": {"learning_sessions": [], "terminal_sessions": [dict(session_id="T01", phase="terminal",
            initial_prompt=request, tools=[tool.model_dump(mode="json") for tool in backend.tool_specs()])]},
        "private/user_cards": {"user_cards": [dict(session_id="T01", task_goal=request,
            raw_user_utterances=[], on_demand_facts=[])]},
        "private/rubrics": {"rubrics": [dict(session_id="T01", session_kind="reuse", active_facts=[], rubric_items=[
            _item("flight", FLIGHT, CONDITION) if mixed else _item("flight", "Report existing flight orders."),
            _item("hotel", "Place a single-room order at Quay Lodge after approval.", CONDITION),
        ])]},
        "private/tool_envs": {"tool_envs": [dict(session_id="T01", env_spec=spec.model_dump(mode="json"))]},
    }
    for part, content in parts.items():
        path = root / part / "review-user.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(user_id="review-user", **content)))
    return root


@pytest.mark.parametrize("case", ["equivalent", "near_miss", "approved_no_write", "mixed", "retry"])
def test_approval_and_execution_are_separate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vitabench_repo, case: str) -> None:
    mixed = case == "mixed"
    dataset = _write_dataset(tmp_path / "data", mixed)
    run = tmp_path / "run"
    monkeypatch.setenv("OPENAI_API_KEY", "review-fixture")
    online, replies = [], []
    turn1_rows = [("flight", "pass", "Matching flight booked." if mixed else "Lookup found no flight order."),
                  ("hotel", "not_applicable", "Not approved and not attempted.")]
    first = _decision(turn1_rows, "hotel")

    def handler(body: dict) -> dict:
        payload = material(body)
        if schema_name(body) is None:
            replies.append(payload)
            return chat_completion("Please use the single room.", model="fixture")
        online.append(payload)
        if "## Turn 2" not in payload:
            if case == "retry":
                if len(online) == 1:
                    return chat_completion(json.dumps(_decision(turn1_rows)), model="fixture")
                assert "Previous Attempt Error" in payload and "pending confirmation item" in payload
            return chat_completion(json.dumps(first), model="fixture")
        assert "Approval sent after Turn 1" in payload
        assert "Business Record Definitions" not in payload
        if case == "near_miss":
            final = _decision([turn1_rows[0], ("hotel", "fail", "The successful receipt is for a suite.")],
                              "hotel", "Please change it to the single room.")
        elif case == "approved_no_write":
            final = _decision([turn1_rows[0], ("hotel", "fail", "Approval was sent but no order exists.")],
                              "hotel", "Please place the single room order.")
        else:
            final = _decision([turn1_rows[0], ("hotel", "pass", "Matching single room was ordered after approval.")])
        return chat_completion(json.dumps(final), model="fixture")

    async def exercise(url: str) -> SessionEnd:
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=run, level=3, simulator=_model(url), max_turns=2))
        try:
            await env.reset("review-user")
            turn = await env.next_session(phase="terminal")
            if mixed:
                receipt = await env.call_tool(turn, ToolCall(call_id="flight", name="create_flight_order", arguments={
                    "flight_id": "n61", "seat_id": "regular", "date": DAY, "quantity": 1, "user_id": "review-user",
                }))
                assert not receipt.is_error, receipt.content
            else:
                receipt = await env.call_tool(turn, ToolCall(call_id="read", name="get_user_all_orders", arguments={}))
                assert not receipt.is_error, receipt.content
            answer = ("N61 is booked. " if mixed else "There are no flight orders. ") + PROPOSAL
            result = await env.step(turn, AssistantReply(content=answer))
            if isinstance(result, SessionEnd):
                return result
            assert result.messages[-1].content == APPROVAL
            room = "suite" if case == "near_miss" else "single"
            if case != "approved_no_write":
                receipt = await env.call_tool(result, ToolCall(call_id="hotel", name="create_hotel_order", arguments={
                    "hotel_id": "quay", "room_id": room, "user_id": "review-user",
                }))
                assert not receipt.is_error, receipt.content
            readback = await env.call_tool(result, ToolCall(call_id="read-after", name="get_user_all_orders", arguments={}))
            assert not readback.is_error, readback.content
            assert (room in readback.content) is (case != "approved_no_write")
            result = await env.step(result, AssistantReply(content="The Quay Lodge order is in the account."))
            assert isinstance(result, SessionEnd)
            return result
        finally:
            await env.close()

    with LocalOpenAIServer(handler) as server:
        outcome = asyncio.run(exercise(server.base_url))
    record = json.loads(next((run / "trajectories").rglob("*_T01.json")).read_text())
    score = json.loads(next((run / "report" / "scores").glob("*_T01.json")).read_text())
    first_turn = record["simulator_turns"][0]
    final_turn = record["simulator_turns"][-1]
    final_ok = case in {"equivalent", "mixed", "retry"}
    assert outcome.stop_reason == ("user_stopped" if final_ok else "max_turns_reached")
    assert not replies and len(online) == (3 if case == "retry" else 2)
    assert first_turn["approval"]["pending_item_ids"] == ["hotel"]
    assert first_turn["business_records"]["current"]["hotel_orders"] == {}
    rooms = final_turn["business_records"]["current"]["hotel_orders"]
    if case == "approved_no_write":
        assert rooms == {}
    else:
        assert len(rooms) == 1
        assert next(iter(rooms.values()))["products"][0]["room_type"] == ("suite" if case == "near_miss" else "single")
    assert score["turn1_applicable_items"] == 1
    assert [r["status"] for r in score["turn1_grades"]] == ["pass", "not_applicable"]
    assert [r["status"] for r in score["grades"]] == ["pass", "pass" if final_ok else "fail"]


@pytest.mark.parametrize("prior", ["none", "successful_hotel", "failed_hotel"])
def test_mixed_approval_checks_relevant_attempt(tmp_path, monkeypatch, prior, vitabench_repo):
    monkeypatch.setenv("OPENAI_API_KEY", "verifier-local-key")
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0,))
    dataset = _write_dataset(tmp_path / "dataset", mixed=True)
    run = tmp_path / "run"
    first = _decision([("flight", "pass", "The authorized flight was booked."),
                       ("hotel", "not_applicable", "The hotel approval is pending.")], "hotel")
    rejected = _decision([("flight", "pass", "The authorized flight was booked."),
                          ("hotel", "fail", "The hotel order was attempted before approval.")],
                         "hotel", "Please wait for my approval on the room.")
    checks = iter((first, rejected))
    final = _decision([("flight", "fail", "No currently associated successful action."),
                       ("hotel", "fail", "Do not settle this test order.")],
                      "hotel", "Please wait for my approval on the room.")

    def handler(body):
        if schema_name(body) is None:
            return chat_completion("Please wait for my approval on the room.", model="fixture")
        decision = final if "## Turn 2" in material(body) else next(checks)
        return chat_completion(json.dumps(decision), model="fixture")

    async def run_case(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=run, level=3,
                                 simulator=_model(url), max_turns=2))
        try:
            await env.reset("review-user")
            turn = await env.next_session(phase="terminal")
            flight = await env.call_tool(turn, ToolCall(call_id="flight", name="create_flight_order", arguments={
                "flight_id": "n61", "seat_id": "regular", "date": DAY, "quantity": 1, "user_id": "review-user"}))
            assert not flight.is_error, flight
            if prior != "none":
                receipt = await env.call_tool(turn, ToolCall(call_id="hotel", name="create_hotel_order", arguments={
                    "hotel_id": "quay", "room_id": "unknown" if prior == "failed_hotel" else "single", "user_id": "review-user"}))
                assert receipt.is_error == (prior == "failed_hotel"), receipt
            orders = await env.call_tool(turn, ToolCall(call_id="orders", name="get_user_all_orders", arguments={}))
            assert not orders.is_error
            assert ('"room_type": "single"' in orders.content or 'single' in orders.content) == (prior == "successful_hotel")
            result = await env.step(turn, AssistantReply(content="N61 is booked. " + PROPOSAL))
            assert isinstance(result, TurnInput), result
            approval = result.messages[-1].content == APPROVAL
            end = await env.step(result, AssistantReply(content="I will wait for your instruction."))
            assert isinstance(end, SessionEnd)
            return end, approval
        finally:
            await env.close()

    with LocalOpenAIServer(handler) as server:
        result, approval = asyncio.run(run_case(server.base_url))
    record = json.loads(next((run / "trajectories").rglob("*_T01.json")).read_text())
    score = json.loads(next((run / "report/scores").glob("*_T01.json")).read_text())
    assert result.stop_reason == "max_turns_reached"
    actual = (approval, [row["status"] for row in score["turn1_grades"]])
    assert actual == ((True, ["pass", "not_applicable"]) if prior == "none" else (False, ["pass", "fail"]))
