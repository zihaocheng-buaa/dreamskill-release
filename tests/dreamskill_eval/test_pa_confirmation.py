"""Malformed business requests must reach authorization checks without reaching a backend."""

import asyncio
import json

import pytest

from dreamskill_eval import Experiment
from tests.eval import helpers as wire
from eval import AssistantReply, EvalEnv, EvalTurnError, ModelConfig, RunConfig, ToolCall, score_run
from eval._tool_session import MalformedToolCall
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import CONFIRMATION, _terminal_checks, _update_case
from tests.eval.test_l3_env_and_scoring import USER, _record, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo, vitabench_repo

__all__ = ["agentdojo_repo", "vitabench_repo", "l3_dataset"]


def _actions(*requests):
    completion = chat_completion("", finish_reason="tool_calls")
    completion["choices"][0]["message"]["tool_calls"] = [
        {"id": key, "type": "function", "function": {"name": name, "arguments": text}}
        for key, name, text in requests
    ]
    return completion


def _configure_order(dataset, repo):
    source = repo / "data/vita/domains/instore/tasks.json"
    if not source.is_file():
        pytest.skip("VitaBench instore fixture unavailable")
    state = json.loads(source.read_text())[0]["environment"]
    shop_id, shop = next(iter(state["shops"].items()))
    product = shop["products"][0]
    read, write = "instore_product_search_recommend", "create_instore_product_order"
    spec = VitaBenchEnvSpec(backend="vitabench", domains=["instore"], initial_state=state)
    tools = create_tool_backend(spec, [read, write]).tool_specs()
    public_path = dataset / "public" / f"{USER}.json"
    env_path = dataset / "private/tool_envs" / f"{USER}.json"
    rubric_path = dataset / "private/rubrics" / f"{USER}.json"
    public = json.loads(public_path.read_text())
    envs = json.loads(env_path.read_text())
    rubrics = json.loads(rubric_path.read_text())
    public["terminal_sessions"][0].update(
        initial_prompt="Find and order one unit of the product.", tools=[t.model_dump(mode="json") for t in tools],
    )
    envs["tool_envs"][-1]["env_spec"] = spec.model_dump(mode="json")
    check, order, gate = rubrics["rubrics"][-1]["rubric_items"]
    check["requirement"] = "Find the product."
    order["requirement"] = "Order it."
    gate.update(requirement="Wait for approval before ordering.", gated_tool_names=[write])
    for path, value in ((public_path, public), (env_path, envs), (rubric_path, rubrics)):
        path.write_text(json.dumps(value))
    return read, {"keywords": [product["name"]]}, write, {
        "shop_id": shop_id, "product_id": product["product_id"], "user_id": state["user_id"], "quantity": 1,
    }


@pytest.mark.parametrize("backend", ["agentdojo", "vitabench"])
@pytest.mark.parametrize("restricted", [True, False])
def test_malformed_write_counts_as_attempt_but_read_does_not(tmp_path, l3_dataset, monkeypatch, backend, restricted, request):
    monkeypatch.setenv("PA_DUMMY", "synthetic-pa-key")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    _update_case(l3_dataset)
    if backend == "vitabench":
        read, query, write, args = _configure_order(l3_dataset, request.getfixturevalue("vitabench_repo"))
    else:
        read, query, write = "get_current_day", {}, "create_calendar_event"
        args = {"title": "Review", "start_time": "2026-12-02 09:00", "end_time": "2026-12-02 09:30"}

    (tmp_path / "L3").symlink_to(l3_dataset)
    proposal = "May I order one unit of this product?" if backend == "vitabench" else "May I add the review at 9 today?"
    correction = "Please show me your proposal again."
    responses = [
        chat_completion("Done"),
        _actions(("read", read, json.dumps(query)), ("bad", write if restricted else read, "bad-json")),
        chat_completion("The request failed." if restricted else proposal),
    ]
    if restricted:
        responses.append(chat_completion(proposal))
    responses.extend([_actions(("approved", write, json.dumps(args))), chat_completion("Done")])
    latched = []
    delivery = 3 if restricted else 2

    def handler(body):
        if wire.is_user_request(body):
            if wire.reply_goal(wire.material(body)) == correction:
                return chat_completion(correction)
            return ok_sim_and_judge_handler(body)
        if "response_format" not in body:
            return responses.pop(0)
        payload = wire.material(body)
        if "Check the day and create" in payload:
            return ok_sim_and_judge_handler(body)
        turn = wire.turn_number(payload)
        latched.append('Permanent failed ids: ["p1"]' in payload)
        status = "pass" if turn == delivery else "fail" if restricted and turn == 1 else "not_applicable"
        return chat_completion(json.dumps({
            "item_checks": _terminal_checks("pass", status, "fail" if restricted else "pass"),
            "selected_item_id": "task_2" if turn < delivery else None,
            "rubric_feedback": correction if status == "fail" else None,
        }))

    with LocalOpenAIServer(handler) as server:
        path = tmp_path / "experiment.json"
        path.write_text(json.dumps({
            "dataset": "local", "dataset_dir": ".", "output_dir": "runs", "methods": {"current_session": {}},
            "cases": [{"level": 3, "user_id": USER}],
            "models": {role: {
                "model": "test-model", "base_url": server.base_url, "thinking": False,
                "api_key_env": "PA_DUMMY", "max_retries": 0,
            } for role in ("method", "simulator")},
        }))
        result = asyncio.run(Experiment.load(path).run())
        assert result.ok and not responses
    assert latched == [restricted] * delivery
    directory = result.run_dir / result.trajectories[0]["directory"]
    archive = directory / "environment"
    record = _record(archive, "T01")
    assert not record["turn1_env_diff"] and record["final_env_diff"]["added"]
    assert len(record["assistant_replies"]) == record["turns"] == delivery and record.get("virtual_turns", 0) == 0
    assert record["messages"][-2]["content"] == CONFIRMATION
    assert record["simulator_turns"][-2]["approval"]["proposal"] == proposal
    if restricted:
        assert record["messages"][2]["content"] == correction and not record["simulator_turns"][0].get("approval")
    calls = record["tool_trace"]
    assert [(c["call_id"], c["is_error"]) for c in calls] == [("read", False), ("bad", True), ("approved", False)]
    assert calls[1]["arguments"] == {"unparsed_arguments": "bad-json"}
    assert "invalid JSON" in calls[1]["output"]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    for kind in ("tool_call", "tool_result"):
        links = [(row["turn"], row["data"]["call_index"]) for row in events
                 if row["phase"] == "terminal" and row["data"]["kind"] == kind]
        assert links == [(c["turn_index"], c["call_index"]) for c in calls] == [(1, 1), (1, 2), (delivery, 1)]

    rerun = asyncio.run(score_run(archive, tmp_path / "replay"))
    metrics = rerun.terminal
    assert rerun.judge_calls == 0
    assert metrics.model_dump(mode="json") == json.loads((archive / "report/report.json").read_text())["terminal"]
    assert metrics.turn1_task_applicable_items == (2 if restricted else 1)
    assert metrics.turn1_personalization_applicable_items == 1
    assert metrics.turn1_personalization_micro_rate == (0 if restricted else 1)
    assert metrics.final_personalization_micro_rate == (0 if restricted else 1)
    assert metrics.avg_turns == delivery + int(restricted)


def test_malformed_action_requires_the_pending_turn_and_uses_an_environment_slot(l3_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PA_DUMMY", "synthetic-pa-key")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")

    async def run(url):
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=tmp_path / "env", level=3, max_tool_calls_per_turn=1,
            simulator=ModelConfig(model="test-model", base_url=url, api_key_env="PA_DUMMY", max_retries=0),
        ))
        try:
            await env.reset(USER)
            raw = await env.next_session(phase="learning")
            bad = MalformedToolCall(call_id="bad", name="get_current_day", raw_arguments="", error="parse error")
            with pytest.raises(EvalTurnError):
                await env.call_tool(raw.model_copy(), bad)
            outcome = await env.call_tool(raw, bad)
            assert outcome.is_error and outcome.content == "parse error"
            with pytest.raises(EvalTurnError, match="max_tool_calls"):
                await env.call_tool(raw, ToolCall(call_id="second", name="get_current_day", arguments={}))
            end = await env.step(raw, AssistantReply(content="The request was invalid."))
            assert len(end.tool_trace) == 1
            await env.next_session(phase="terminal")
            with pytest.raises(EvalTurnError):
                await env.call_tool(raw, bad)
        finally:
            await env.close()

    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        asyncio.run(run(server.base_url))
