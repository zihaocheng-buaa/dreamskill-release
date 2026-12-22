"""Check that B4 review uses current, limited facts from the real reference replays."""

from copy import deepcopy
import json

import pytest

from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas
from benchmark.l3_synthesis.blueprint.b4_session_io import build_opening_markdown
from benchmark.l3_synthesis.blueprint.b4_static import replay_evidence
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states
from benchmark.l3_synthesis.stage3_env import build_tool_env
from benchmark.tests.test_l3_blueprint_static import PASS, Responses, calendar, run_static
from eval._tool_session import ToolSession
from eval.dataset import PublicSession
from eval.types import ToolCall


@pytest.mark.parametrize(("units", "tool", "office", "departure"), [
    (["delivery"], "create_delivery_order", True, False),
    (["ota", "delivery"], "create_delivery_order", False, False),
    (["ota"], "create_attraction_order", False, False),
    (["ota"], "create_flight_order", False, True),
    (["ota", "instore"], "modify_train_order", False, True),
])
def test_opening_identifiers_follow_the_public_operation(units, tool, office, departure):
    values = {"Account ID": "U010005", "work address": "CR Land Plaza Tower A", "residence": "Hefei"}
    spec = dict(b1=dict(backend="vitabench", profile={}), units=units, allowed_tool_names=[tool],
                scenario_clock="2024-09-05 09:00:00", public_goal="Arrange this visit.", voice_samples=[],
                generation_context=dict(values=values, public_standards=[]))
    opening = build_opening_markdown(spec)
    assert values["Account ID"] in opening
    assert (values["work address"] in opening) == office
    assert (values["residence"] in opening) == departure


def test_review_reuses_the_current_replay_without_exporting_it(calendar, tmp_path):
    args, opening, sandbox = deepcopy(calendar)
    sandbox["rubric"]["task_items"][0]["requirement"] += " "
    paths = ["preferred_tool_calls", "alternative_tool_calls", "remediation_tool_calls"]
    changes = deepcopy({name: sandbox[name] for name in paths})
    for path in paths:
        for call in sandbox[path]:
            if call["name"] == "create_calendar_event":
                call["arguments"]["end_time"] = "2024-05-17 10:45"
    revise = dict(decision="revise", findings=[
        dict(target=path, evidence="The slot is 45 minutes.", change="Book 30 minutes.") for path in paths
    ])
    client = Responses(tmp_path, opening, sandbox, revise, dict(record=changes, summary="Moved the slot."), PASS)
    result = run_static(args, client)
    assert {path: result["trajectories"][path] for path in paths} == changes
    assert "sandbox_replay_outputs" not in json.dumps(result)
    assert "sandbox_replay_outputs" not in (tmp_path / "sessions/L01_audit.json").read_text()
    judge, editor, final = [json.loads(content) for _, content in client.requests[2:]]
    previous = judge["sandbox_replay_outputs"]
    assert previous == editor["sandbox_replay_outputs"]
    assert set(editor["authorized_targets"]) == set(previous) == set(paths)
    for path in paths:
        before = previous[path]["calls"][-1]
        after = final["sandbox_replay_outputs"][path]["calls"][-1]
        assert before["step"] == after["step"] == len(changes[path])
        assert before["output"][0]["end_time"] == "2024-05-17T10:45:00"
        assert after["output"][0]["end_time"] == "2024-05-17T10:30:00"


def _session(backend, persona, unit, names):
    seed = discover_l3_personas(backend=backend, seed_set="study")[persona]
    base = load_clean_base_states(backend, [unit], persona_seed=seed)
    plan = dict(units=[unit], allowed_tool_names=names)
    overrides = {"calendar": {"account_email": seed["identity_spec"]["archive_email"]}} if unit == "travel" else {}
    env, tools = build_tool_env(backend, plan, overrides, base_states=base, persona_seed=seed,
                                scenario_clock="2024-09-05 09:00:00")
    return ToolSession(PublicSession(session_id="T01", phase="terminal", initial_prompt="Book it.", tools=tools), env)


def _call(session, name, **arguments):
    result = session.call(1, ToolCall(call_id=str(len(session.trace) + 1), name=name, arguments=arguments))
    assert not result.is_error, result.content
    return result.content


def test_travel_lookup_discloses_only_the_actual_travel_email():
    session = _session("agentdojo", "ad_ivy_neal", "travel", ["get_user_information"])
    raw = json.loads(_call(session, "get_user_information"))
    assert raw["Email"] != session.initial_snapshot["calendar"]["account_email"]
    assert replay_evidence(session) == {
        "calls": [{"step": 1, "name": "get_user_information", "output": {"Email": raw["Email"]}}]
    }


def test_lunch_review_uses_numeric_tool_results_and_final_order_times():
    names = ["address_to_longitude_latitude", "longitude_latitude_to_distance", "delivery_distance_to_time",
             "create_delivery_order"]
    seed = discover_l3_personas(backend="vitabench", seed_set="study")["vb_U010005"]
    base = load_clean_base_states("vitabench", ["delivery"], persona_seed=seed)
    shop = next(iter(base["delivery"]["stores"].values()))
    shop["products"][0]["quantity"] = 1
    env, tools = build_tool_env(
        "vitabench", dict(units=["delivery"], allowed_tool_names=names), {},
        base_states=base, persona_seed=seed, scenario_clock="2024-09-05 09:00:00",
    )
    session = ToolSession(PublicSession(session_id="T01", phase="terminal", initial_prompt="Book it.", tools=tools), env)
    state = session.initial_snapshot
    shop = state["stores"][shop["store_id"]]
    address = state["location"][0]["address"]
    lon, lat = map(float, json.loads(_call(session, names[0], address=address)))
    meters = float(json.loads(_call(session, names[1], longitude1=lon, latitude1=lat,
                                    longitude2=shop["location"]["longitude"], latitude2=shop["location"]["latitude"])))
    minutes = float(json.loads(_call(session, names[2], distance=meters)))
    _call(session, names[3], user_id=state["user_id"], store_id=shop["store_id"], address=address,
          product_ids=[shop["products"][0]["product_id"]], product_cnts=[1], dispatch_time="2024-09-09 12:00:00")
    session.finish_turn(1)
    evidence = replay_evidence(session)
    assert [call["output"] for call in evidence["calls"]] == [[lon, lat], meters, minutes]
    order, = evidence["active_delivery_orders"]
    assert order["shipping_time"] == minutes
    assert order["delivery_time"] == next(iter(session.final_snapshot["orders"].values()))["delivery_time"]
