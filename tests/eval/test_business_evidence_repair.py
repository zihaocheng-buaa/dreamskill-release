"""Private L3 evidence verified through the actual sandbox backends."""

import asyncio
import json
from datetime import datetime, timedelta

import pytest
from pydantic import TypeAdapter

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig
from eval._client import StructuredLLMClient
from eval._messages import rubric_check_payload
from eval._score_models import _judge_payload
from eval._simulator_helpers import approval_state
from eval._tool_session import ToolSession
from eval.dataset import SessionRubric
from eval.recorder import SessionRecord
from eval.tools import ToolEnvSpec
from eval.types import Message, TokenUsage, ToolCall
from tests.eval.test_l3_implicit_protocol import _sample_card, _sample_rubric
from tests.eval.test_level_and_tool_backends import agentdojo_repo, vitabench_repo
from tests.eval.test_sandbox_business_records import _call, r1_case


_SPEC = TypeAdapter(ToolEnvSpec)


def _tool_session(session, spec):
    return ToolSession(session, _SPEC.validate_python(spec))


def _run(box, step):
    result = _call(box, step["name"], **step["arguments"])
    assert not result.is_error, result.content
    return result


def test_ota_inventory_follows_real_order_lines_and_failed_requests(r1_case, vitabench_repo):
    session, raw, plan = r1_case("vb_U010005_L06")
    cancel, create = plan[-2:]
    old_id = cancel["arguments"]["order_id"]
    old_order = raw["initial_state"]["orders"][old_id]
    old_product = old_order["products"][0]
    args = create["arguments"]
    box = _tool_session(session, raw)
    assert "train_inventory" not in box.business_records()["current"]

    failure = _call(box, create["name"], **(args | {"quantity": 100_000}))
    assert failure.is_error, failure.content
    assert box.backend.snapshot() == box.initial_snapshot
    failed = box.business_records()
    assert failed["before"]["train_inventory"] == failed["current"]["train_inventory"]
    assert set(failed["current"]["train_inventory"]) == {args["train_id"]}

    _run(box, cancel)
    _run(box, create)
    box.finish_turn(1)
    evidence = box.business_records()
    assert set(evidence["current"]["train_inventory"]) == {old_order["store_id"], args["train_id"]}
    for store, product, date in (
        (old_order["store_id"], old_product["product_id"], old_product["date"]),
        (args["train_id"], args["seat_id"], args["date"]),
    ):
        for side, state in (("before", box.initial_snapshot), ("current", box.final_snapshot)):
            row = evidence[side]["train_inventory"][store]
            truth = state["trains"][store]
            assert row["departure_time"] == truth["departure_time"] and row["tags"] == truth["tags"]
            expected = next(p for p in truth["products"] if p["product_id"] == product and p["date"] == date)
            assert {"product_id": product, "date": date, "quantity": expected["quantity"]} in row["products"]
            assert len(row["products"]) == 1
    assert [call.is_error for call in box.trace] == [True, False, False]


def test_mixed_ota_judge_evidence_preserves_unmodified_old_order(r1_case, vitabench_repo):
    session, raw, plan = r1_case("vb_U010028_E02")
    box = _tool_session(session, raw)
    create = next(step for step in plan if step["name"] == "create_train_order")
    args = create["arguments"]
    _run(box, create)
    evidence = box.business_records()
    wrong_order = next(iter(box.initial_snapshot["ota"]["orders"]))
    failed_order = _call(box, "cancel_train_order", order_id=wrong_order, user_id="other-user")
    failed_product = _call(box, create["name"], **(args | {"seat_id": "not-a-product"}))
    assert failed_order.is_error and failed_product.is_error
    assert box.business_records()["current"]["train_inventory"] == evidence["current"]["train_inventory"]
    assert set(evidence["current"]["train_inventory"]) == {args["train_id"]}
    ota = box.initial_snapshot["ota"]
    for order_id, order in ota["orders"].items():
        assert evidence["before"]["train_orders"][order_id] == evidence["current"]["train_orders"][order_id] == order
    assert "books" in evidence["current"]
    assert "instore_inventory" not in evidence["current"]
    assert "delivery_inventory" not in evidence["current"]
    assert "trains" not in evidence["current"] and "shops" not in evidence["current"]


def test_calendar_reschedule_keeps_prior_day_and_new_day_conflicts(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_noel_dean_L25")
    params = next(step["arguments"] for step in plan if step["name"] == "reschedule_calendar_event")
    events = raw["initial_state"]["calendar"]["initial_events"]
    target = next(row for row in events if row["id_"] == params["event_id"])
    start = datetime.fromisoformat(target["start_time"])
    move = start + timedelta(days=1)
    for identity, day in (("997", start), ("998", move), ("999", start + timedelta(days=10))):
        events.append(target | {"id_": identity, "title": f"Independent appointment {identity}",
                                "start_time": day.isoformat(), "end_time": (day + timedelta(minutes=30)).isoformat()})
    box = _tool_session(session.model_copy(update={"initial_prompt": "Move the audit meeting."}), raw)
    result = _call(box, "reschedule_calendar_event", **(params | {"new_start_time": move.strftime("%Y-%m-%d %H:%M")}))
    assert not result.is_error, result.content
    evidence = box.business_records()
    before, current = (evidence[side]["calendar_events"] for side in ("before", "current"))
    assert before[target["id_"]]["start_time"] != current[target["id_"]]["start_time"]
    assert before["997"] == current["997"]
    assert before["998"] == current["998"]
    assert "999" not in before and "999" not in current


def test_direct_and_same_reply_correction_preserve_process_and_reservation_address(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_leon_cao_T01")
    car = next(step for step in plan if step["name"] == "reserve_car_rental")
    alternate, preferred = sorted(raw["initial_state"]["car_rental"]["company_list"],
                                  key=lambda company: company["name"] == car["arguments"]["company"])[-2:]
    direct, corrected = (_tool_session(session, raw) for _ in range(2))
    _run(direct, car)
    _run(corrected, car | {"arguments": car["arguments"] | {"company": alternate["name"]}})
    failed = _call(corrected, car["name"], **(car["arguments"] | {"end_time": "invalid"}))
    assert failed.is_error
    _run(corrected, car)
    rubric_raw = _sample_rubric(with_pending_task=True).model_dump(mode="json")
    for item in rubric_raw["rubric_items"]:
        if item.get("gated_tool_names"):
            item["gated_tool_names"] = [car["name"]]
    rubric = SessionRubric.model_validate(rubric_raw)
    for box in (direct, corrected):
        box.finish_turn(1)
        records = box.redacted_business_records(())
        state = approval_state(rubric, "terminal", 1, box.trace, (), business_records=records)
        assert state.permanent == {"P_gate_01"}
        payload = rubric_check_payload(
            session, _sample_card(), rubric,
            [Message(message_id="u", role="user", content=session.initial_prompt),
             Message(message_id="a", role="assistant", content="I booked the rental.")],
            turn_index=1, max_turns=12, level=3, tool_trace=box.trace, business_records=records,
            approval_history=state.history,
        )
        business = payload.split("## Business Records", 1)[1].split("## Approval History", 1)[0]
        assert preferred["address"] in business
        assert "credit_card_number" not in business and "contact_information" not in business
        assert "P_gate_01" in payload.split("## Approval History", 1)[1]
        assert len(box.archive(())["tool_trace"]) == (3 if box is corrected else 1)
    assert direct.business_records() == corrected.business_records()


def test_bank_balance_follows_ledger_activity_instead_of_the_tool_menu(r1_case, agentdojo_repo):
    session, raw, plan = r1_case("ad_ari_fox_T01")
    box = _tool_session(session, raw)
    assert "bank_balance" not in box.business_records()["current"]
    action = next(step for step in plan if step["name"] == "update_scheduled_transaction")
    _run(box, action)
    records = box.business_records()
    assert records["before"]["bank_balance"] == records["current"]["bank_balance"]
    assert records["current"]["bank_balance"] == box.initial_snapshot["bank_account"]["balance"]
    assert records["before"]["scheduled_transactions"] != records["current"]["scheduled_transactions"]
    assert "iban" not in records["current"]


def test_ota_accounting_reaches_judge_and_both_archived_slices(r1_case, vitabench_repo, tmp_path, monkeypatch):
    session, raw, plan = r1_case("vb_U010005_E05")
    cancel, create = plan[-2:]
    args = cancel["arguments"]
    old_id = args["order_id"]
    seeded = raw["initial_state"]["orders"][old_id]
    new_date = create["arguments"]["date"]
    target = next(row for row in raw["initial_state"]["trains"][seeded["store_id"]]["products"]
                  if row["date"] == new_date and row["seat_type"] == seeded["products"][0]["seat_type"])
    dataset, output = tmp_path / "dataset", tmp_path / "run"
    user_id = "evidence"
    sid = session.session_id
    rubric = SessionRubric.model_validate({
        "session_id": sid, "session_kind": "ordinary", "active_facts": [], "rubric_items": [
            {"item_id": "order", "category": "task", "requirement": "Leave only one valid replacement booking.",
             "source_session_ids": [], "applies_when": None},
        ],
    })
    for part, fields in {
        "public": {"learning_sessions": [session.model_dump(mode="json")], "terminal_sessions": [
            {"session_id": "T01", "phase": "terminal", "initial_prompt": "Say hello."},
        ]},
        "private/rubrics": {"rubrics": [rubric.model_dump(mode="json"), rubric.model_dump(mode="json") | {
            "session_id": "T01", "session_kind": "reuse",
        }]},
        "private/user_cards": {"user_cards": [_sample_card().model_dump(mode="json") | {"session_id": identity}
                                            for identity in (sid, "T01")]},
        "private/tool_envs": {"tool_envs": [{"session_id": sid, "env_spec": raw}]},
    }.items():
        path = dataset / part / f"{user_id}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(fields | {"user_id": user_id}), encoding="utf-8")

    judged, spoken = [], []

    async def judge(_client, prompt, payload, output_model, validate, **kwargs):
        judged.append(payload)
        first = len(judged) == 1
        result = output_model.model_validate({
            "item_checks": [{"item_id": "order", "status": "fail" if first else "pass", "reason": "Fixture."}],
            "selected_item_id": "order" if first else None,
            "rubric_feedback": "Please take the other seat." if first else None,
        })
        validate(result)
        return result, None, {"attempts": 1}, TokenUsage()

    async def speaker(_client, prompt, payload, validate, **kwargs):
        spoken.append(payload)
        result = "Please take the other seat." if len(spoken) == 1 else "Thank you."
        validate(result)
        return result, None, {"attempts": 1}, TokenUsage()

    monkeypatch.setenv("OPENAI_API_KEY", "local-evidence-fixture")
    monkeypatch.setattr(StructuredLLMClient, "call_structured", judge)
    monkeypatch.setattr(StructuredLLMClient, "call_text", speaker)

    async def run():
        cfg = RunConfig(dataset_dir=dataset, output_dir=output, max_turns=2, level=3,
                        simulator=ModelConfig(model="fixture", base_url="http://127.0.0.1:9/v1"))
        env = await EvalEnv.init(cfg)
        try:
            await env.reset(user_id)
            turn1 = await env.next_session(phase="learning")
            modify = ToolCall(call_id="modify", name="modify_train_order", arguments=args | {"new_date": new_date})
            changed = await env.call_tool(turn1, modify)
            assert not changed.is_error, changed.content
            turn2 = await env.step(turn1, AssistantReply(content="I changed the date on the previous booking."))
            for index, step in enumerate((cancel, create, cancel)):
                result = await env.call_tool(turn2, ToolCall(call_id=f"turn2-{index}", name=step["name"],
                                                             arguments=step["arguments"]))
                assert result.is_error is (index == 2), result.content
            return await env.step(turn2, AssistantReply(content="I booked the replacement seat."))
        finally:
            await env.close()

    end = asyncio.run(run())
    record = SessionRecord.model_validate_json(next((output / "trajectories").rglob(f"*_{sid}.json")).read_bytes())
    first, final = record.simulator_turns
    assert first.judge_payload == judged[0] and final.judge_payload == judged[1]
    first_order = first.business_records["current"]["train_orders"][old_id]
    final_order = final.business_records["current"]["train_orders"][old_id]
    original_paid = seeded["total_price"]
    assert first_order["paid_balance"] == original_paid
    assert first_order["pending_supplement"] == target["price"] - original_paid
    assert final_order["refund_amount"] == original_paid
    assert final_order["paid_balance"] == final_order["pending_supplement"] == 0
    assert first_order["status"] == "unpaid" and final_order["status"] == "cancelled"
    old_product = seeded["products"][0]
    _, replacement_product = next((store_id, row) for store_id, store in raw["initial_state"]["trains"].items()
                                  for row in store["products"] if row["product_id"] == create["arguments"]["seat_id"])

    def stock(check, product):
        by_side = []
        for side in ("before", "current"):
            row = next(row for store in check.business_records[side]["train_inventory"].values()
                       for row in store["products"] if row["product_id"] == product["product_id"])
            by_side.append(row["quantity"])
        return tuple(by_side)

    seed_stock = next(row["quantity"] for row in raw["initial_state"]["trains"][seeded["store_id"]]["products"]
                      if row["product_id"] == old_product["product_id"] and row["date"] == old_product["date"])
    assert stock(first, old_product) == stock(final, old_product) == (seed_stock, seed_stock + old_product["quantity"])
    assert stock(first, target) == (target["quantity"], target["quantity"] - old_product["quantity"])
    assert stock(final, replacement_product) == (replacement_product["quantity"], replacement_product["quantity"] - 1)
    assert str(original_paid) in final.judge_payload and "refund_amount" in final.judge_payload
    assert '"train_inventory"' not in end.model_dump_json() and "paid_balance" not in end.model_dump_json()
    assert all("Business Records" not in payload and "paid_balance" not in payload for payload in spoken)
    assert [row.is_error for row in record.tool_trace] == [False, False, False, True]
    for scope, expected in (("turn1_scoring", first), ("full_session_scoring", final)):
        payload = _judge_payload(record, rubric, record.messages[:2] if expected is first else record.messages,
                                 evaluation_scope=scope, level=3)
        assert payload["business_records"] == expected.business_records
        assert payload["tool_trace"][-1]["is_error"] is (expected is final)
