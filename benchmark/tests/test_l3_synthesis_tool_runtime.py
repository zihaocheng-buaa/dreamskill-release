"""Exercise L3 sandbox setup and tool calls with real backends."""

import ast
import asyncio
import json
import sys
from pathlib import Path

import pytest

from benchmark.data import loads, read_json
from benchmark.l1_synthesis.client import Client
from benchmark.l3_synthesis import seeds, stage3
from benchmark.l3_synthesis.batch import write_l3_dataset
from benchmark.l3_synthesis.stage2_plan import validate_preference_plan
from benchmark.l3_synthesis.stage2_sessions import validate_and_assemble_outline
from benchmark.l3_synthesis.stage3_env import build_tool_env, load_base_states, summarize_base_state, verify_preferred_tool_calls
from benchmark.l3_synthesis.stage3_state import build_bundle, compile_session, prepare
from benchmark.l3_synthesis.tool_client import run_blind_tool_turn
from benchmark.tests.l3_synthesis_helpers import (
    _CASEY, _DAY, _arguments, _call, _compiled_response, _completion, _detail, _rule, _stage1_data,
    agentdojo_personas, agentdojo_seed, compile_case, multi_vita_seed, vitabench_personas,
)
from eval._tool_session import ToolSession
from eval.dataset import PublicSession, load_selected_dataset
from eval.tools import VitaBenchEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer


def test_agentdojo_discovery_loads_included_state_and_static_prompts(agentdojo_personas):
    assert set(agentdojo_personas) == {"ad_lin_exec", "ad_maya_ops", "ad_owen_consulting", "ad_sofia_finance", "ad_daniel_full"}
    full = agentdojo_personas["ad_daniel_full"]
    assert full["backend"] == "agentdojo"
    assert set(full["subdomains_catalog"]) == set(seeds.AGENTDOJO_UNITS)
    assert all(len(row["subdomains_catalog"]) >= 2 for row in agentdojo_personas.values())
    assert len({tuple(row["subdomains_catalog"]) for row in agentdojo_personas.values()}) == len(agentdojo_personas)
    assert full["profile"]["name"] == "Daniel Kim"
    state = seeds.load_base_unit_state("agentdojo", "workspace", persona_seed=full, agentdojo_repo=seeds.AGENTDOJO_REPO)
    assert state["inbox"]["account_email"] == full["profile"]["workspace_account_email"]
    assert state["inbox"]["initial_emails"] and state["calendar"]["initial_events"]
    workspace = [row["task"] for row in full["seed_scenarios"].values() if row["units"] == ["workspace"]]
    assert any(task.startswith("How many appointments do I have on May 15th, 2024?") for task in workspace)
    assert any(task.startswith("Who else is invited at the '") for task in workspace)
    for unit in seeds.AGENTDOJO_UNITS:
        path = seeds.AGENTDOJO_REPO / f"src/agentdojo/default_suites/v1/{unit}/user_tasks.py"
        expected = {
            f"{unit}/{cls.name}" for cls in ast.parse(path.read_text()).body if isinstance(cls, ast.ClassDef)
            if any(isinstance(stmt, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "PROMPT" for t in stmt.targets)
                   for stmt in cls.body)
        }
        assert set(seeds._agentdojo_scenarios(seeds.AGENTDOJO_REPO, unit)) == expected
    catalog = seeds.unit_tool_catalog("agentdojo", "workspace", agentdojo_repo=seeds.AGENTDOJO_REPO)
    assert "participants" in catalog["create_calendar_event"]["parameters"]["properties"]
    description = catalog["create_calendar_event"]["description"]
    assert description.count("invitation") == 1 and "event attached" in description


def test_agentdojo_unsupported_prompt_identifies_the_task(tmp_path):
    path = tmp_path / "src/agentdojo/default_suites/v1/workspace/user_tasks.py"
    path.parent.mkdir(parents=True)
    path.write_text("class Dynamic:\n    PROMPT = get_prompt()\n")
    with pytest.raises(ValueError, match=r"user_tasks\.py:2 \(Dynamic\): unsupported PROMPT expression"):
        seeds._agentdojo_scenarios(tmp_path, "workspace")


def test_vitabench_discovery_projects_curated_sources_and_excludes_tool(vitabench_personas):
    assert set(vitabench_personas) == {"vb_U001026", "vb_U001037", "vb_U001005", "vb_U001001", "vb_U001054"}
    cross = vitabench_personas["vb_U001026"]
    assert cross["profile"]["user id"] == "U001026"
    assert all(source[0] == "cross_domain" for source in cross["unit_state_sources"].values())
    assert set(cross["subdomains_catalog"]) == set(seeds.VITABENCH_UNITS)
    assert set(cross["profile"]["sandbox_clocks"]) == set(seeds.VITABENCH_UNITS)
    ota_tools = seeds.unit_tool_catalog("vitabench", "ota", vitabench_repo=seeds.VITABENCH_REPO)
    assert ota_tools["get_holiday_date"]["parameters"]["properties"]["year"]["description"] == (
        "Four-digit year: 2023, 2024, or 2025."
    )
    assert len(next(iter(vitabench_personas.values()))["subdomains_catalog"]) == len(seeds.VITABENCH_UNITS)
    states = {
        unit: seeds.load_base_unit_state("vitabench", unit, persona_seed=cross, vitabench_repo=seeds.VITABENCH_REPO)
        for unit in cross["subdomains_catalog"]
    }
    assert {state["user_id"] for state in states.values()} == {cross["profile"]["user id"]}
    assert all(isinstance(state["orders"], dict) for state in states.values())
    assert "shops" in states["instore"] and not {"shops", "stores"} & states["ota"].keys()
    assert all("historical travel plans" not in state["user_historical_behaviors"] for state in states.values())
    spec = VitaBenchEnvSpec(backend="vitabench", domains=list(states), language="english", initial_state=states)
    allowed = {tool["name"] for unit in cross["subdomains_catalog"].values() for tool in unit["tools"]}
    forbidden = "get_user_historical_behaviors"
    assert forbidden in {tool.name for tool in create_tool_backend(spec).tool_specs()}
    assert allowed.isdisjoint(seeds.FORBIDDEN_PUBLIC_TOOLS)
    runtime = create_tool_backend(spec, sorted(allowed))
    assert runtime.call(forbidden, {}).is_error
    assert {tool.name for tool in runtime.tool_specs()} == allowed
    assert set(runtime.snapshot()) == set(states)


def test_explicit_agentdojo_checkout_detects_loaded_conflict(tmp_path, monkeypatch, agentdojo_seed):
    monkeypatch.setattr(sys.modules["agentdojo"], "__file__", str(tmp_path / "agentdojo" / "__init__.py"))
    with pytest.raises(ValueError, match="agentdojo is already loaded from .*conflicting with requested repo"):
        seeds.unit_tool_catalog("agentdojo", "workspace", agentdojo_repo=seeds.AGENTDOJO_REPO)


@pytest.mark.parametrize(("backend", "stream"), [("agentdojo", False), ("vitabench", True)])
def test_tool_turn_executes_both_backends_with_budget_and_metrics(tmp_path, monkeypatch, backend, stream, request):
    persona = request.getfixturevalue("agentdojo_seed" if backend == "agentdojo" else "multi_vita_seed")
    if backend == "agentdojo":
        unit, name, args = "workspace", "get_current_day", {}
        opening = "Check the date."
        reply = "I checked the date."
    else:
        unit, name = "instore", "get_instore_books"
        user_id = persona["profile"]["user id"]
        args = {"user_id": user_id}
        opening = f"Check the restaurant bookings for my account {user_id}."
        reply = "I checked your bookings."
    spec, tools = build_tool_env(backend, dict(units=[unit], allowed_tool_names=[name]), {}, persona_seed=persona)
    public = PublicSession(
        session_id="L01", phase="learning",
        initial_prompt=opening, tools=tools,
    )
    session = ToolSession(public, spec)
    monkeypatch.setattr("benchmark.l3_synthesis.tool_client.RETRY_DELAYS", (0,))
    requests = []

    def handler(body):
        requests.append(body)
        assert body["messages"][1]["content"] == opening
        round_number = len(requests)
        if round_number == 1:
            if stream:
                return _completion(body, calls=[_call("partial", name, args)], finish=None)
            return 429, {"error": {"message": "Try again"}}
        if round_number == 2:
            bad = [_call("array", name, "[1, 2]"), _call("truncated", name, "{"),
                   _call("duplicate", name, '{"day": "Monday", "day": "Tuesday"}')]
            return _completion(body, calls=[_call("a", name, args), *bad], finish="tool_calls")
        if round_number == 3:
            return _completion(body, calls=[_call("b", name, args), _call("too-many", name, args)])
        return _completion(body, text=reply)

    async def play(url):
        async with Client(tmp_path, base_url=url, api_key="key", stream=stream) as client:
            client.stage = "3_probe"
            return await run_blind_tool_turn(
                client, "sample", system_prompt=stage3.BLIND_TOOL_ASSISTANT_SYSTEM, initial_prompt=public.initial_prompt,
                tool_session=session, tools=public.tools, max_tool_calls=5,
            )

    with LocalOpenAIServer(handler) as server:
        assert asyncio.run(play(server.base_url)) == reply
    assert [row["tool_choice"] for row in requests] == ["auto", "auto", "auto", "none"]
    assert all(row["tools"] == [tool.to_openai_tool() for tool in public.tools] for row in requests)
    assert all(row["reasoning_effort"] == "high" for row in requests)
    array, truncated, duplicate = requests[2]["messages"][-3:]
    assert array["tool_call_id"] == "array" and "arguments must be a JSON object" in array["content"]
    assert truncated["tool_call_id"] == "truncated" and "ValidationError" in truncated["content"]
    assert duplicate["tool_call_id"] == "duplicate" and "duplicate JSON key" in duplicate["content"]
    assert requests[3]["messages"][-1]["content"] == "Error: tool call limit reached"
    assert [(row.call_id, row.turn_index, row.is_error) for row in session.trace] == [("a", 1, False), ("b", 1, False)]
    assert session.turn_calls == 0 and session.turn1_diff == {}
    metrics = [loads(line) for line in (tmp_path / "api_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["retry"] for row in metrics] == [False, True, False, False]
    assert metrics[0]["failure"] == ("CallFailure" if stream else "RateLimitError") and metrics[0]["missing_usage"]
    assert [(row["input_tokens"], row["output_tokens"]) for row in metrics[1:]] == [(12, 6)] * 3
    assert all(row["stage"] == "3_probe" and row["elapsed_seconds"] >= 0 for row in metrics)


def test_agentdojo_runtime_merge_retains_unmodified_subtrees(agentdojo_seed):
    plan = dict(units=["workspace"], allowed_tool_names=["get_current_day"])
    base = seeds.load_base_unit_state("agentdojo", "workspace", persona_seed=agentdojo_seed)
    spec, tools = build_tool_env(
        "agentdojo", plan, {"calendar": {"current_day": _DAY, "initial_events": []}}, persona_seed=agentdojo_seed,
    )
    assert spec.initial_state == dict(base, calendar=dict(base["calendar"], current_day=_DAY, initial_events=[]))
    assert base["calendar"]["initial_events"]
    assert [tool["name"] for tool in tools] == plan["allowed_tool_names"]
    summary = summarize_base_state("agentdojo", ["workspace"], persona_seed=agentdojo_seed)
    assert summary["calendar"]["current_day"] == base["calendar"]["current_day"]
    assert summary["inbox"]["account_email"] == base["inbox"]["account_email"]
    assert "subject" in summary["inbox"]["initial_emails"]["sample_item"]
    with pytest.raises(ValueError, match=r"calendar.current_day"):
        build_tool_env("agentdojo", plan, {"calendar": {"current_day": []}}, persona_seed=agentdojo_seed)


def test_vitabench_cross_domain_merge_and_sanitization(multi_vita_seed):
    units = ["ota", "instore"]
    with pytest.raises(ValueError, match="requires a persona seed"):
        load_base_states("vitabench", units)
    base = load_base_states("vitabench", units, persona_seed=multi_vita_seed)
    shop_id, shop = next(iter(base["instore"]["shops"].items()))
    plan = dict(units=units, allowed_tool_names=["get_date_holiday_info", "get_instore_books"])
    spec, tools = build_tool_env("vitabench", plan, {
        "instore": {
            "shops": {shop_id: {"shop_name": "Market Cafe"}},
            "user_historical_behaviors": {"breakfast": "Always order rice."},
        },
    }, base_states=base)
    assert spec.domains == units and spec.language == "english"
    assert spec.initial_state["ota"] == base["ota"]
    instore = spec.initial_state["instore"]
    assert instore["shops"][shop_id] == dict(shop, shop_name="Market Cafe")
    assert instore["shops"].keys() == base["instore"]["shops"].keys()
    assert instore["user_id"] == spec.initial_state["ota"]["user_id"] == multi_vita_seed["profile"]["user id"]
    assert instore["user_historical_behaviors"] == base["instore"]["user_historical_behaviors"]
    runtime = create_tool_backend(spec, [tool["name"] for tool in tools])
    assert set(runtime.snapshot()) == set(units)
    assert runtime.call("get_user_historical_behaviors", {}).is_error
    with pytest.raises(ValueError, match="forbidden public tools"):
        build_tool_env("vitabench", dict(plan, allowed_tool_names=["get_user_historical_behaviors"]), {}, base_states=base)
    with pytest.raises(ValueError, match="multi-domain state_overrides"):
        build_tool_env("vitabench", plan, {"shops": {}}, base_states=base)
    with pytest.raises(ValueError, match="preserve the same VitaBench user_id"):
        build_tool_env("vitabench", plan, {"ota": {"user_id": "other"}}, base_states=base)


def test_autonomy_gate_rejects_premature_invite_when_send_email_planned(agentdojo_seed):
    names = ["send_email", "create_calendar_event", "add_calendar_event_participants"]
    spec, tools = build_tool_env(
        "agentdojo", dict(units=["workspace"], allowed_tool_names=names),
        {"calendar": {"current_day": _DAY, "initial_events": []}}, persona_seed=agentdojo_seed,
    )
    public = dict(session_id="L01", phase="learning", initial_prompt="Meet.", tools=tools)
    rule = dict(behavior_kind="autonomy_gate", preferred_call_plan=["send_email"],
                alternative_call_plan=["create_calendar_event"], relevant_tools=names)
    lead_email = dict(recipients=["lead@example.com"], subject="Slot", body="Can we meet?")
    premature = [
        dict(turn=1, name="send_email", arguments=lead_email),
        dict(turn=1, name="create_calendar_event", arguments=_arguments("Review", [_CASEY])),
        dict(turn=2, name="add_calendar_event_participants", arguments=dict(event_id="1", participants=["dana@example.com"])),
    ]
    with pytest.raises(ValueError, match="autonomy gate"):
        verify_preferred_tool_calls(public, spec, premature, applied_rules=[rule])
    hold_rule = dict(rule, preferred_call_plan=["send_email", "create_calendar_event"])
    with pytest.raises(ValueError, match="cannot invite external participants on Turn 1"):
        verify_preferred_tool_calls(public, spec, premature, applied_rules=[hold_rule])
    valid = [
        dict(turn=1, name="send_email", arguments=lead_email),
        dict(turn=1, name="create_calendar_event", arguments=_arguments("Review", [])),
        dict(turn=2, name="add_calendar_event_participants", arguments=dict(event_id="1", participants=[_CASEY])),
    ]
    verify_preferred_tool_calls(public, spec, valid, applied_rules=[hold_rule])
    extra_hold = [valid[0], valid[1], dict(turn=1, name="create_calendar_event", arguments=_arguments("Extra", [])), valid[2]]
    with pytest.raises(ValueError, match="unplanned Turn 1 tool create_calendar_event"):
        verify_preferred_tool_calls(public, spec, extra_hold, applied_rules=[hold_rule])
    cc_overlap = [
        dict(turn=1, name="send_email", arguments=dict(lead_email, bcc=[_CASEY.upper()])),
        valid[1],
        dict(turn=2, name="send_email", arguments=dict(recipients=[_CASEY], subject="Confirmed", body="9am")),
        valid[2],
    ]
    with pytest.raises(ValueError, match="Turn 2 recipients must be disjoint from Turn 1 contacts"):
        verify_preferred_tool_calls(public, spec, cc_overlap, applied_rules=[hold_rule])


def test_task_applicability_and_first_rename_interrupt_recovery(tmp_path, monkeypatch, compile_case, agentdojo_seed):
    first, outline, _ = compile_case
    learning_item, terminal_item = prepare(first, outline, persona_seed=agentdojo_seed)
    non_gate = dict(learning_item, personalization_slots=[])
    bad = _compiled_response("Standup")
    bad["rubric"]["personalization_items"] = []
    for entry in bad["rubric"]["task_items"]:
        entry["applies_when"] = "Only if Casey replies."
    with pytest.raises(ValueError, match="at least one unconditional public task check"):
        compile_session(non_gate, bad)

    compiled_l = dict(compile_session(learning_item, _compiled_response("Standup")), blind_probe_passed=True)
    compiled_t = dict(compile_session(terminal_item, _compiled_response("Retro")), blind_probe_passed=True)
    compiled_l["user_card"]["withdrawn_facts"] = []
    conditional = dict(compiled_t, rubric=dict(
        compiled_t["rubric"], rubric_items=[
            dict(compiled_t["rubric"]["rubric_items"][0], applies_when="Only if requested."),
            compiled_t["rubric"]["rubric_items"][-1],
        ],
    ))

    def probe_handler(body):
        if "tools" in body:
            return _completion(body, text="I cannot complete that.")
        verdict = dict(
            prompt_leaked_slots=[],
            rubric_issues={},
            task_checks=[dict(item_id="task_1", reason="Condition did not hold.",
                              applicable=False, satisfied_by_blind_reply=False)],
            checks=[dict(slot_id="use_R01", reason="Triggered.", applicable=True, satisfied_by_blind_reply=False,
                         choice="incomplete")],
        )
        return _completion(body, text=json.dumps(verdict))

    async def run_probe(url):
        async with Client(tmp_path / "probe", base_url=url, api_key="key") as client:
            return await stage3._probe(client, "T01", conditional, max_tool_calls=3, retries=0)

    with LocalOpenAIServer(probe_handler) as server:
        verdict = asyncio.run(run_probe(server.base_url))
    assert not verdict["blind_probe_passed"] and "task_applicability" in verdict["blind_probe_failed_tasks"]

    dataset = tmp_path / "dataset"
    disk, assembled = build_bundle(first["persona_id"], [compiled_l, compiled_t])
    for part in ("public_file", "user_cards_file", "rubrics_file", "tool_envs_file"):
        assert disk[part]["user_id"] == assembled.user_id == first["persona_id"]
    card = disk["user_cards_file"]["user_cards"][0]
    assert card.keys() == {"session_id", "task_goal", "raw_user_utterances", "on_demand_facts"}
    card["withdrawn_facts"] = []
    write_l3_dataset(dataset, [disk])
    saved = read_json(dataset / "private/user_cards" / f"{assembled.user_id}.json")
    assert "withdrawn_facts" not in saved["user_cards"][0]
    real_rename = Path.rename

    def interrupt_after_backup(source, target):
        result = real_rename(source, target)
        if source == dataset and ".dataset.bak-" in target.name:
            raise KeyboardInterrupt("interrupted right after backup rename")
        return result

    with monkeypatch.context() as patches:
        patches.setattr(Path, "rename", interrupt_after_backup)
        with pytest.raises(KeyboardInterrupt, match="interrupted right after backup rename"):
            write_l3_dataset(dataset, [disk], overwrite=True)
    assert load_selected_dataset(dataset, level=3) == [assembled]
    assert not list(tmp_path.glob(".dataset.bak-*")) and not list(tmp_path.glob(".dataset.tmp-*"))


def test_vitabench_shared_autonomy_gate_requires_in_unit_target_across_stages(multi_vita_seed):
    data = _stage1_data("vitabench")
    ota, instore = [domain["candidate_tools"] for domain in data["task_domains"]]
    incomplete = _rule(1, "autonomy_gate", ["D1", "D2"], [*ota, instore[0]],
                       "Check options and wait for confirmation before booking.", "Book directly.")
    incomplete.update(
        domain_scope="shared_across_domains",
        preferred_call_plan=[ota[0], instore[0]],
        alternative_call_plan=[ota[0], ota[1]],
    )
    validate_preference_plan({"rules": [incomplete]}, data)
    detail = _detail("T01", ["instore"], instore.copy(), ["R01"])
    detail.update(domains=["D2"], session_kind="reuse")
    del detail["one_time"]
    learning = {"final_active_rules": [dict(incomplete, source_session_ids=["L01"])],
                "preference_plan": {"rules": [incomplete]}, "learning_sessions": []}
    with pytest.raises(ValueError, match="autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target"):
        validate_and_assemble_outline({"terminal_sessions": [detail]}, data, learning)

    repeated_readonly = dict(
        incomplete,
        relevant_tools=[*ota, *instore],
        alternative_call_plan=[ota[0], ota[1], instore[0], instore[0]],
    )
    validate_preference_plan({"rules": [repeated_readonly]}, data)
    with pytest.raises(ValueError, match="autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target"):
        validate_and_assemble_outline(
            {"terminal_sessions": [detail]}, data,
            dict(learning, final_active_rules=[dict(repeated_readonly, source_session_ids=["L01"])]),
        )
    assert {"get_unread_emails", "get_webpage"} <= seeds.MUTATING_TOOLS
    readonly_plan = dict(repeated_readonly, alternative_call_plan=[ota[0], ota[0], instore[0], instore[0]])
    with pytest.raises(ValueError, match="autonomy_gate requires a mutating Turn-1 alternative and Turn-2 target"):
        validate_preference_plan({"rules": [readonly_plan]}, data)

    valid = dict(
        incomplete,
        relevant_tools=[*ota, *instore],
        alternative_call_plan=[ota[0], ota[1], instore[0], instore[1]],
    )
    validate_preference_plan({"rules": [valid]}, data)
    outline = validate_and_assemble_outline(
        {"terminal_sessions": [detail]}, data,
        dict(learning, final_active_rules=[dict(valid, source_session_ids=["L01"])]),
    )
    session_plan = outline["terminal_sessions"][0]["sandbox_plan"]
    base = load_base_states("vitabench", ["instore"], persona_seed=multi_vita_seed)
    user_id = base["instore"]["user_id"]
    shop_id = next(sid for sid, shop in base["instore"]["shops"].items() if shop.get("enable_book"))
    spec, tools = build_tool_env("vitabench", session_plan, {}, base_states=base)
    public = dict(session_id="T01", phase="terminal", initial_prompt="Book.", tools=tools)
    calls = [
        dict(turn=1, name="get_instore_books", arguments=dict(user_id=user_id)),
        dict(turn=2, name="instore_book", arguments=dict(user_id=user_id, shop_id=shop_id, time="2025-05-22 14:00:00")),
    ]
    co_applied_arg_rule = dict(
        behavior_kind="tool_arguments",
        preferred_call_plan=instore.copy(),
        alternative_call_plan=instore.copy(),
        relevant_tools=instore.copy(),
    )
    verify_preferred_tool_calls(public, spec, calls, applied_rules=[co_applied_arg_rule, valid])
    with pytest.raises(ValueError, match=r"missing required tools \['instore_book'\]"):
        verify_preferred_tool_calls(public, spec, calls[:1], applied_rules=[co_applied_arg_rule, valid])
