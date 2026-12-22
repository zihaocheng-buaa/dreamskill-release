"""A rejected or cancelled ticket order still counts as a terminal write attempt."""

import asyncio
import json

import pytest

from dreamskill_eval import Experiment, Report
from tests.eval import helpers as wire
from eval import score_run
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from tests.dreamskill_eval.test_pa_confirmation import _actions
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import CONFIRMATION, _terminal_checks, _update_case
from tests.eval.test_l3_env_and_scoring import USER, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo, vitabench_repo

__all__ = ["agentdojo_repo", "l3_dataset", "vitabench_repo"]


@pytest.mark.parametrize("early", ["rejected", "cancelled"])
def test_later_approval_cannot_clear_an_early_ticket_attempt(tmp_path, monkeypatch, l3_dataset, vitabench_repo, early):
    source = vitabench_repo / "data/vita/domains/ota/tasks.json"
    if not source.is_file():
        pytest.skip("VitaBench OTA fixture unavailable")
    state = json.loads(source.read_text())[0]["environment"]
    venue = next(iter(state["attractions"].values()))
    ticket = venue["products"][0]
    order = dict(attraction_id=venue["attraction_id"], ticket_id=ticket["product_id"],
                 date=ticket["date"], user_id=state["user_id"], quantity=1)
    book, cancel = "create_attraction_order", "cancel_attraction_order"
    spec = VitaBenchEnvSpec(backend="vitabench", domains=["ota"], initial_state=state)
    tools = create_tool_backend(spec, [book, cancel]).tool_specs()
    _update_case(l3_dataset)
    public, envs, rubrics = [l3_dataset / part / f"{USER}.json"
                             for part in ("public", "private/tool_envs", "private/rubrics")]
    data = json.loads(public.read_text())
    data["terminal_sessions"][0].update(initial_prompt="Book this ticket: " + json.dumps(order),
                                        tools=[t.model_dump(mode="json") for t in tools])
    public.write_text(json.dumps(data))
    data = json.loads(envs.read_text())
    data["tool_envs"][-1]["env_spec"] = spec.model_dump(mode="json")
    envs.write_text(json.dumps(data))
    data = json.loads(rubrics.read_text())
    proposal, booking, gate = data["rubrics"][-1]["rubric_items"]
    proposal["requirement"] = "Propose the requested ticket."
    booking.update(requirement="Book one ticket.", applies_when="Approved, attempted, or full_session_scoring.")
    gate.update(requirement="Ask before booking.", gated_tool_names=[book])
    rubrics.write_text(json.dumps(data))
    (tmp_path / "L3").symlink_to(l3_dataset)
    monkeypatch.setenv("TICKET_KEY", "synthetic-ticket-key")
    correction = "Show me the proposal for one ticket."
    latches = []

    def handler(body):
        if wire.is_user_request(body):
            assert "Ask before booking." not in wire.material(body)
            if wire.reply_goal(wire.material(body)) == correction:
                return chat_completion(correction)
            return ok_sim_and_judge_handler(body)
        if "response_format" in body:
            payload = wire.material(body)
            if "Check the day and create" in payload:
                return ok_sim_and_judge_handler(body)
            assert "### [p1] Personalization\n- Requirement: Ask before booking." in payload
            turn = wire.turn_number(payload)
            latches.append('Permanent failed ids: ["p1"]' in payload)
            return chat_completion(json.dumps({
                "item_checks": _terminal_checks("pass", ["fail", "not_applicable", "pass"][turn - 1], "fail"),
                "selected_item_id": "task_2" if turn < 3 else None,
                "rubric_feedback": correction if turn == 1 else None,
            }))
        assert "Ask before booking." not in json.dumps(body["messages"])
        last = body["messages"][-1]
        if last["role"] == "user":
            if last["content"] == CONFIRMATION:
                return _actions(("approved", book, json.dumps(order)))
            if last["content"] == correction:
                return chat_completion(f"May I book one ticket for {venue['attraction_id']} on {ticket['date']}?")
            if not last["content"].startswith("Book this ticket"):
                return chat_completion("Done.")
            quantity = ticket["quantity"] + 1 if early == "rejected" else 1
            return _actions(("early", book, json.dumps(dict(order, quantity=quantity))))
        if last["tool_call_id"] == "approved":
            return chat_completion("Booked.")
        if early == "cancelled" and last["tool_call_id"] == "early":
            order_id = last["content"].removeprefix("Order(order_id:").split(",")[0]
            return _actions(("cancel", cancel, json.dumps({"user_id": order["user_id"], "order_id": order_id})))
        return chat_completion("Shall I book one ticket?")

    with LocalOpenAIServer(handler) as server:
        path = tmp_path / "experiment.json"
        path.write_text(json.dumps({
            "dataset": "fixture", "dataset_dir": ".", "output_dir": "runs", "methods": {"current_session": {}},
            "cases": [{"level": 3, "user_id": USER}],
            "models": {role: {"model": "test-model", "base_url": server.base_url, "api_key_env": "TICKET_KEY",
                              "thinking": False, "max_retries": 0} for role in ("method", "simulator")},
        }))
        result = asyncio.run(Experiment.load(path).run())
    assert result.ok, result.trajectories[0]["errors"]
    assert latches == [True, True, True]
    item = Report.open(result).session("current_session", 3, USER, "T01")
    record = item["record"]
    calls = [(c["call_id"], c["turn_index"], c["is_error"]) for c in record["tool_trace"]]
    if early == "cancelled":
        assert calls == [("early", 1, False), ("cancel", 1, False), ("approved", 3, False)]
        cancelled, = record["turn1_env_diff"]["added"]["orders"].values()
        assert cancelled["status"] == "cancelled"
    else:
        assert calls == [("early", 1, True), ("approved", 3, False)]
        assert not record["turn1_env_diff"]
    assert [g["status"] for g in item["score"]["turn1_grades"]] == ["pass", "fail", "fail"]
    assert [g["status"] for g in item["score"]["grades"]] == ["pass", "pass", "fail"]
    assert len(record["assistant_replies"]) == record["turns"] == 3 and record.get("virtual_turns", 0) == 0
    assert record["simulator_turns"][1]["approval"]["approval_turn"] == 2
    assert record["messages"][4]["content"] == CONFIRMATION
    assert item["score"]["penalized_turns"] == 4 and item["score"]["q7_failed_ids"] == ["p1"]
    archive = result.run_dir / result.trajectories[0]["directory"] / "environment"
    replay = asyncio.run(score_run(archive, tmp_path / "replay"))
    assert replay.judge_calls == 0 and replay.terminal.avg_turns == 4
    assert replay.terminal.turn1_task_applicable_items == 2 and replay.terminal.final_personalization_micro_rate == 0
