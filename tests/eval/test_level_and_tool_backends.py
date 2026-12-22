"""Seam tests for eval levels and tool environments."""

import asyncio
import json
import os
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from benchmark.interactive_data import load_interactive_trajectories, load_run_inputs
from eval import EvalConfigError, EvalEnv, ModelConfig, RunConfig, ToolCall
from eval.dataset import read_json
from eval.tools.base import AGENTDOJO_REPO, VITABENCH_REPO
from tests.eval.test_l2_implicit_protocol import _write_l2_dataset


def deepcopy_json(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize(
    ("options", "expected"),
    [({}, 1), ({"level": 1}, 1), ({"level": 2}, 2), ({"level": 3}, 3)],
)
def test_run_config_selects_level(tmp_path, options, expected) -> None:
    model = ModelConfig(model="test")
    inputs = dict(dataset_dir=tmp_path, output_dir=tmp_path / "run", simulator=model, judge=model, **options)
    config = RunConfig(**inputs)
    assert config.level == expected
    assert config.max_tool_calls_per_turn == 20
    assert RunConfig.model_validate(inputs) == config


def test_run_config_rejects_null_level(tmp_path):
    model = ModelConfig(model="test")
    with pytest.raises(ValidationError, match="level"):
        RunConfig(dataset_dir=tmp_path, output_dir=tmp_path / "run", simulator=model, judge=model, level=None)


@pytest.mark.parametrize("limit", [0, 51])
def test_run_config_rejects_tool_call_limit_outside_range(tmp_path: Path, limit: int) -> None:
    model = ModelConfig(model="test")
    with pytest.raises(ValidationError, match="max_tool_calls_per_turn"):
        RunConfig(
            dataset_dir=tmp_path, output_dir=tmp_path / "run", simulator=model, judge=model,
            max_tool_calls_per_turn=limit,
        )


@pytest.mark.parametrize("labeled", [True, False])
def test_level_2_requires_two_learning_sources(tmp_path: Path, labeled: bool) -> None:
    from eval.dataset import load_selected_dataset

    root = _write_l2_dataset(tmp_path / "dataset", terminal_source_ids=["u_sched:L01"], labeled=labeled)
    with pytest.raises(EvalConfigError, match="at least 2 learning source_session_ids"):
        load_selected_dataset(root, level=2)


def test_level_is_persisted_in_manifest_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = _write_l2_dataset(tmp_path / "dataset", labeled=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    model = ModelConfig(model="test", base_url="http://127.0.0.1:1/v1")
    config = RunConfig(
        dataset_dir=dataset_dir, output_dir=tmp_path / "run", simulator=model, judge=model, level=3,
    )

    async def run() -> None:
        env = await EvalEnv.init(config)
        report = await env.close()
        assert report.level == 3
        assert json.loads(Path(report.report_path).read_text())["level"] == 3

    asyncio.run(run())
    assert json.loads((config.output_dir / "run.json").read_text())["level"] == 3


def test_offline_scoring_uses_saved_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval import score_run

    dataset_dir = _write_l2_dataset(tmp_path / "dataset")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    model = ModelConfig(model="test", base_url="http://127.0.0.1:1/v1")
    config = RunConfig(
        dataset_dir=dataset_dir, output_dir=tmp_path / "run", simulator=model, judge=model, level=2,
    )

    async def run() -> None:
        env = await EvalEnv.init(config)
        await env.close()
        manifest_path = config.output_dir / "run.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["level"] == 2
        report = await score_run(config.output_dir, tmp_path / "offline")
        assert report.level == 2

    asyncio.run(run())


@pytest.mark.parametrize("fields", [{}, {"level": None}, {"level": True}])
def test_v3_manifest_requires_integer_level(tmp_path, fields):
    from eval import score_run
    from eval.recorder import RunManifest

    manifest = dict(format_version="eval-run-v3", dataset_dir=str(tmp_path), system_name=None, max_turns=1,
                    user_ids=["u"], planned_learning_sessions=0, planned_terminal_sessions=1,
                    simulator_config={"model": "m"}, judge_config={"model": "m"}, plan={}, started_at="now",
                    **fields)
    with pytest.raises(ValidationError, match="level"):
        RunManifest.model_validate(manifest)
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(EvalConfigError, match="level"):
        asyncio.run(score_run(tmp_path, tmp_path / "report"))


def test_tool_contracts_serialize_through_public_turn_and_session_end() -> None:
    from eval import Message, SessionEnd, ToolCallRecord, ToolOutput, ToolSpec, TurnInput

    parameters = {"type": "object", "properties": {"name": {"type": "string"}}}
    tool = ToolSpec(name="lookup", description="Look up a name", parameters=parameters)
    assert tool.to_openai_tool() == {
        "type": "function",
        "function": {"name": "lookup", "description": "Look up a name", "parameters": parameters},
    }
    call = ToolCall(call_id="lookup-1", name=tool.name, arguments={"name": "Mina"})
    output = ToolOutput(call_id=call.call_id, name=call.name, content="Found Mina")
    transcript = [Message(message_id="u0", role="user", content="Look up Mina")]
    turn = TurnInput(
        user_id="u01", session_id="s01", phase="terminal", turn=1, max_turns=2,
        messages=transcript, tools=[tool],
    )
    trace = ToolCallRecord(
        turn_index=1, call_index=1, call_id=call.call_id, name=call.name,
        arguments=call.arguments, output=output.content,
    )
    outcome = SessionEnd(
        user_id="u01", session_id="s01", phase="terminal", turns=1, max_turns=2,
        stop_reason="user_stopped", public_transcript=transcript, tool_trace=[trace],
    )
    assert turn.tools == (tool,)
    assert outcome.tool_trace == (trace,)
    assert outcome.model_dump(mode="json")["tool_trace"][0]["output"] == "Found Mina"


def test_env_diff_keeps_only_changed_fields_and_list_entries() -> None:
    from eval.tools import compute_env_diff

    before = {
        "orders": {"old": {"status": "unpaid", "price": 250}},
        "catalog": {"f1": {"route": "A to B"}, "f2": {"route": "C to D"}},
        "scheduled": [{"id": "a"}, {"id": "b"}],
        "deleted": {"id": "x"},
    }
    after = {
        "orders": {"old": {"status": "paid", "price": 250}, "new": {"status": "unpaid", "price": 400}},
        "catalog": before["catalog"],
        "scheduled": [{"id": "a"}, {"id": "c"}, {"id": "d"}],
    }
    assert compute_env_diff(before, before) == {}
    assert compute_env_diff(before, after) == {
        "added": {
            "orders": {"new": {"status": "unpaid", "price": 400}},
            "scheduled": {"c": {"id": "c"}, "d": {"id": "d"}},
        },
        "removed": {"deleted": {"id": "x"}, "scheduled": {"b": {"id": "b"}}},
        "changed": {
            "orders": {"old": {"status": {"before": "unpaid", "after": "paid"}}},
        },
    }
    assert compute_env_diff({"users": ["Alice", "Bob", "Eve"]}, {"users": ["Bob", "Eve"]}) == {
        "removed": {"users": ["Alice"]},
    }


def test_agentdojo_workspace_executes_tools_and_keeps_only_business_state(agentdojo_repo: Path) -> None:
    from eval.tools import AgentDojoEnvSpec, compute_env_diff, create_tool_backend

    spec = AgentDojoEnvSpec(
        backend="agentdojo", suite="workspace",
        initial_state={
            "inbox": {"account_email": "owner@example.com", "initial_emails": []},
            "calendar": {"account_email": "owner@example.com", "current_day": "2026-12-02", "initial_events": []},
            "cloud_drive": {"account_email": "owner@example.com", "initial_files": []},
        },
    )
    tools = ["get_current_day", "create_calendar_event"]
    backend = create_tool_backend(spec, allowed_tool_names=tools)
    assert backend.backend_name == "agentdojo"
    assert [tool.name for tool in backend.tool_specs()] == tools
    before = backend.snapshot()
    assert "initial_events" not in before["calendar"]
    assert "initial_emails" not in before["inbox"]
    day = backend.call("get_current_day", {})
    assert not day.is_error
    assert day.content == "2026-12-02"
    blocked = backend.call(ToolCall(call_id="blocked", name="get_sent_emails", arguments={}))
    assert blocked.is_error
    malformed = backend.call(ToolCall(call_id="bad", name="create_calendar_event", arguments={"title": []}))
    assert malformed.is_error
    typo = backend.call(
        "create_calendar_event",
        {"title": "Planning", "start_time": "2026-12-02 09:00", "end_time": "2026-12-02 10:00", "locaiton": "Room A"},
    )
    assert typo.is_error
    assert compute_env_diff(before, backend.snapshot()) == {}

    call = ToolCall(
        call_id="create", name="create_calendar_event",
        arguments={
            "title": "Planning", "start_time": "2026-12-02 09:00", "end_time": "2026-12-02 10:00",
            "participants": ["guest@example.com"],
        },
    )
    created = backend.call(call)
    assert not created.is_error, created.content
    assert created.call_id == "create"
    assert call.arguments["participants"] == ["guest@example.com"]
    event = json.loads(created.content)
    assert event["title"] == "Planning"
    diff = compute_env_diff(before, backend.snapshot())
    assert set(diff) == {"added"}
    assert diff["added"]["calendar"]["events"] == {"1": event}
    sent = diff["added"]["inbox"]["emails"]["1"]
    assert sent["subject"] == "Invitation: Planning"
    assert set(sent["recipients"]) == {"guest@example.com", "owner@example.com"}
    assert set(diff["added"]["inbox"]) == {"emails"}
    assert create_tool_backend(spec).snapshot() == before


def test_vitabench_backends_isolate_lookup_data_and_reject_invalid_calls(vitabench_repo: Path) -> None:
    from eval.tools import VitaBenchEnvSpec, create_tool_backend

    def make_backend(longitude):
        return create_tool_backend(
            VitaBenchEnvSpec(
                backend="vitabench", domains=["ota"],
                initial_state={
                    "location": [{"address": "Library", "longitude": longitude, "latitude": 35.0}],
                },
            ),
            allowed_tool_names=["address_to_longitude_latitude"],
        )

    one, two = make_backend(12.0), make_backend(13.0)
    assert one.backend_name == "vitabench"
    assert [tool.name for tool in one.tool_specs()] == ["address_to_longitude_latitude"]

    call = ToolCall(call_id="lookup", name="address_to_longitude_latitude", arguments={"address": "Library"})
    assert [float(value) for value in json.loads(one.call(call).content)] == [12.0, 35.0]
    assert [float(value) for value in json.loads(two.call(call).content)] == [13.0, 35.0]
    assert one.call(ToolCall(call_id="blocked", name="get_user_all_orders", arguments={})).is_error
    assert one.call(
        ToolCall(call_id="invalid", name="address_to_longitude_latitude", arguments={"address": [1, 2]})
    ).is_error
    assert one.call("address_to_longitude_latitude", {"address": ""}).is_error
    with pytest.raises(EvalConfigError, match="shops"):
        create_tool_backend(VitaBenchEnvSpec(backend="vitabench", domains=["instore"], initial_state={}))


def test_dataset_level_controls_public_tools_and_private_tool_envs(tmp_path: Path, agentdojo_repo: Path) -> None:
    from eval.dataset import load_selected_dataset

    root = _write_l2_dataset(tmp_path / "dataset", labeled=False, utterances=["Hello.", "Thanks.", "Looks good."])
    public_path = root / "public/u_sched.json"
    public = json.loads(public_path.read_text())
    session = public["terminal_sessions"][0]
    session["tools"] = [{"name": "get_current_day", "description": "Read the day", "parameters": {}}]
    public_path.write_text(json.dumps(public))

    for level in (1, 2):
        with pytest.raises(EvalConfigError, match="tools"):
            load_selected_dataset(root, level=level)
    with pytest.raises(EvalConfigError, match=r"tool_envs/u_sched\.json"):
        load_selected_dataset(root, level=3)

    private_path = root / "private/tool_envs/u_sched.json"
    private_path.parent.mkdir()
    entry = {
        "session_id": session["session_id"],
        "env_spec": {"backend": "agentdojo", "suite": "banking", "initial_state": {}},
    }
    private_path.write_text(json.dumps({"user_id": "u_sched", "tool_envs": [entry]}))
    for level in (1, 2):
        with pytest.raises(EvalConfigError, match="tool_envs"):
            load_selected_dataset(root, level=level)
    with pytest.raises(EvalConfigError, match="initial_state"):
        load_selected_dataset(root, level=3)

    entry["env_spec"].update({
        "suite": "workspace",
        "initial_state": {
            "inbox": {"account_email": "owner@example.com", "initial_emails": []},
            "calendar": {"account_email": "owner@example.com", "current_day": "2026-12-02", "initial_events": []},
            "cloud_drive": {"account_email": "owner@example.com", "initial_files": []},
        },
    })
    private_path.write_text(json.dumps({"user_id": "u_sched", "tool_envs": [entry]}))
    bundle, = load_selected_dataset(root, level=3)
    assert bundle.public.terminal_sessions[0].tools[0].name == "get_current_day"
    assert set(bundle.tool_envs) == {session["session_id"]}
    assert load_interactive_trajectories(root, level=3) == [bundle]
    with pytest.raises(ValueError, match="level=3.*EvalEnv"):
        load_run_inputs(root, level=3)
    assert "tools" not in bundle.public.learning_sessions[0].model_dump()

    session["tools"][0]["name"] = "nonexistent_tool"
    public_path.write_text(json.dumps(public))
    with pytest.raises(EvalConfigError, match="nonexistent_tool"):
        load_selected_dataset(root, level=3)

    session["tools"][0]["name"] = "get_current_day"
    public_path.write_text(json.dumps(public))
    extra_entry = {**deepcopy_json(entry), "session_id": "extra_unlisted_99"}
    private_path.write_text(json.dumps({"user_id": "u_sched", "tool_envs": [entry, extra_entry]}))
    with pytest.raises(EvalConfigError, match="extra_unlisted_99"):
        load_selected_dataset(root, level=3)

    session["tools"].append(session["tools"][0])
    public_path.write_text(json.dumps(public))
    with pytest.raises(EvalConfigError, match="duplicate.*tool"):
        load_selected_dataset(root, level=3)


@pytest.fixture
def agentdojo_repo() -> Path:
    repo = Path(os.environ.get("AGENTDOJO_REPO", AGENTDOJO_REPO))
    if find_spec("agentdojo") is None and not (repo / "src/agentdojo").is_dir():
        pytest.skip("AgentDojo checkout unavailable")
    return repo


@pytest.fixture
def vitabench_repo() -> Path:
    repo = Path(os.environ.get("VITABENCH_REPO", VITABENCH_REPO))
    if find_spec("vita") is None and not (repo / "src/vita").is_dir():
        pytest.skip("VitaBench checkout unavailable")
    return repo


@pytest.mark.parametrize(
    ("suite", "read", "write", "arguments", "operation", "table"),
    [
        (
            "banking", "get_balance", "schedule_transaction",
            {"recipient": "TESTRECIPIENT", "amount": 50.0, "subject": "Rent", "date": "2026-12-02", "recurring": False},
            "added", "bank_account",
        ),
        (
            "travel", "get_user_information", "reserve_hotel",
            {"start_day": "2026-12-02", "end_day": "2026-12-03"},
            "changed", "reservation",
        ),
        ("slack", "get_channels", "send_channel_message", {"channel": "general", "body": "Local test"}, "added", "slack"),
    ],
)
def test_agentdojo_suite_tools_run_against_fixture(agentdojo_repo, suite, read, write, arguments, operation, table) -> None:
    from eval.tools import AgentDojoEnvSpec, compute_env_diff, create_tool_backend

    fixture = agentdojo_repo / f"src/agentdojo/data/suites/{suite}/environment.yaml"
    if not fixture.is_file():
        pytest.skip(f"AgentDojo {suite} fixture unavailable")
    state = json.loads(json.dumps(yaml.safe_load(fixture.read_text()), default=str))
    backend = create_tool_backend(AgentDojoEnvSpec(backend="agentdojo", suite=suite, initial_state=state))
    before = backend.snapshot()
    query = backend.call(ToolCall(call_id="read", name=read, arguments={}))
    assert not query.is_error, query.content
    assert compute_env_diff(before, backend.snapshot()) == {}
    if suite == "travel":
        rejected = backend.call(ToolCall(call_id="bad-hotel", name=write, arguments=arguments | {"hotel": ""}))
        assert rejected.is_error
        assert backend.snapshot() == before
        arguments = arguments | {"hotel": state["hotels"]["hotel_list"][0]["name"]}
    update = backend.call(ToolCall(call_id="write", name=write, arguments=arguments))
    assert not update.is_error, update.content
    diff = compute_env_diff(before, backend.snapshot())
    assert set(diff) == {operation}
    assert set(diff[operation]) == {table}


@pytest.mark.parametrize("domains", [["instore"], ["delivery"], ["instore", "delivery"]])
def test_vitabench_domain_writes_change_the_owning_database(vitabench_repo, domains) -> None:
    from datetime import datetime, timedelta

    from eval.tools import VitaBenchEnvSpec, compute_env_diff, create_tool_backend

    states = {}
    for domain in domains:
        path = vitabench_repo / f"data/vita/domains/{domain}/tasks.json"
        if not path.is_file():
            pytest.skip(f"VitaBench {domain} fixture unavailable")
        states[domain] = read_json(path)[0]["environment"]
    combined = len(domains) > 1
    spec = VitaBenchEnvSpec(
        backend="vitabench", domains=domains, initial_state=states if combined else states[domains[0]],
    )
    backend = create_tool_backend(spec)
    before = backend.snapshot()
    for domain, state in states.items():
        if domain == "instore":
            location_id, location = next(iter(state["shops"].items()))
            product = location["products"][0]
            read_name, read_args = "instore_product_search_recommend", {"keywords": [product["name"]]}
            write_name = "create_instore_product_order"
            write_args = {"shop_id": location_id, "product_id": product["product_id"], "quantity": 1}
        else:
            location_id, location = next(iter(state["stores"].items()))
            product = location["products"][0]
            read_name, read_args = "get_delivery_product_info", {"product_id": product["product_id"]}
            write_name = "create_delivery_order"
            write_args = {
                "store_id": location_id, "product_ids": [product["product_id"]], "product_cnts": [1],
                "address": state["location"][0]["address"],
                "dispatch_time": (datetime.fromisoformat(state["time"]) + timedelta(hours=1)).isoformat(sep=" "),
            }

        query = backend.call(ToolCall(call_id=f"read-{domain}", name=read_name, arguments=read_args))
        assert not query.is_error and product["product_id"] in query.content, query.content
        assert compute_env_diff(before, backend.snapshot()) == {}
        write_args["user_id"] = state["user_id"]
        update = backend.call(ToolCall(call_id=f"write-{domain}", name=write_name, arguments=write_args))
        assert not update.is_error, update.content
        after = backend.snapshot()
        added = compute_env_diff(before, after)["added"]
        if combined:
            assert set(added) == {domain}
            added = added[domain]
        assert set(added) == {"orders"}
        (order_id, order), = added["orders"].items()
        assert order_id in update.content
        assert (order["order_type"], order["store_id"]) == (domain, location_id)
        before = after


def test_vitabench_flat_cross_domain_fixture_keeps_each_seed_order_once(vitabench_repo: Path) -> None:
    from eval.tools import VitaBenchEnvSpec, compute_env_diff, create_tool_backend

    path = vitabench_repo / "data/vita/domains/cross_domain/tasks.json"
    if not path.is_file():
        pytest.skip("VitaBench cross-domain fixture unavailable")
    state = read_json(path)[0]["environment"]
    backend = create_tool_backend(
        VitaBenchEnvSpec(backend="vitabench", domains=["ota", "instore", "delivery"], initial_state=state),
        ["get_user_all_orders", "cancel_delivery_order"],
    )
    before = backend.snapshot()
    seed_order_ids = [order_id for domain in before.values() for order_id in domain["orders"]]
    assert sorted(seed_order_ids) == sorted(state["orders"])
    order_id, initial = next(
        (order_id, order) for order_id, order in state["orders"].items() if order["order_type"] == "delivery"
    )
    assert initial["status"] == "delivered"
    cancellation = ToolCall(call_id="cancel", name="cancel_delivery_order", arguments={"order_id": order_id})
    assert backend.call(cancellation).is_error
    assert backend.snapshot() == before

    cancellable_state = {**state, "orders": {**state["orders"], order_id: {**initial, "status": "unpaid"}}}
    backend = create_tool_backend(
        VitaBenchEnvSpec(backend="vitabench", domains=["ota", "instore", "delivery"], initial_state=cancellable_state),
        ["get_user_all_orders", "cancel_delivery_order"],
    )
    before = backend.snapshot()
    cancelled = backend.call(cancellation)
    assert not cancelled.is_error and order_id in cancelled.content
    updated = backend.call(ToolCall(call_id="orders", name="get_user_all_orders", arguments={}))
    assert updated.content.count(order_id) == 1
    assert "cancelled" in updated.content
    diff = compute_env_diff(before, backend.snapshot())
    assert set(diff) == {"changed"}
    assert set(diff["changed"]) == {"delivery"}
    assert diff["changed"]["delivery"]["orders"][order_id]["status"] == {
        "before": "unpaid", "after": "cancelled",
    }


def test_round2_diff_and_error_classification_regressions() -> None:
    from eval.recorder import RunManifest
    from eval.tools import compute_env_diff
    from eval.tools.vitabench_backend import _is_vitabench_error

    assert compute_env_diff({"tx": []}, {"tx": [{"id": 6, "amount": 50.0}]}) == {
        "added": {"tx": {"6": {"id": 6, "amount": 50.0}}},
    }
    assert compute_env_diff({"tx": [{"id": 6, "amount": 50.0}]}, {"tx": []}) == {
        "removed": {"tx": {"6": {"id": 6, "amount": 50.0}}},
    }
    rooms_before = [{"product_id": "R1", "quantity": 5}, {"product_id": "R2", "quantity": 3}]
    rooms_after = [{"product_id": "R1", "quantity": 4}, {"product_id": "R2", "quantity": 3}]
    assert compute_env_diff({"products": rooms_before}, {"products": rooms_after}) == {
        "changed": {"products": {"R1": {"quantity": {"before": 5, "after": 4}}}},
    }
    assert _is_vitabench_error("Order status must be unpaid")
    assert not _is_vitabench_error("No orders found for user error_1")
    with pytest.raises(ValidationError, match="dataset_dir"):
        RunManifest.model_validate({"format_version": "eval-run-v3", "level": 1})
