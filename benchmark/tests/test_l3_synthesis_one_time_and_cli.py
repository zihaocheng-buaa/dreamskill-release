"""Cover L3 one-time preferences, holiday tool year gates, and CLI safeguards."""

import pytest

from benchmark.interactive_data import write_interactive_dataset
from benchmark.l3_synthesis import seeds
from benchmark.l3_synthesis.__main__ import main
from benchmark.l3_synthesis.stage2_plan import (
    feedback_tool_names, validate_and_enrich_schedule, validate_user_facing_text,
)
from benchmark.l3_synthesis.stage2_sessions import (
    ONE_TIME_KEYS, build_learning_outline, validate_and_assemble_outline, validate_and_merge_batch,
)
from benchmark.l3_synthesis.stage3_env import build_tool_env, verify_preferred_tool_calls
from benchmark.l3_synthesis.stage3_state import build_bundle, compile_session, prepare
from benchmark.tests.l3_synthesis_helpers import (
    _CASEY, _PID, _arguments, _compiled_response, _detail, _rule, _schedule, _stage1_data,
    agentdojo_personas, agentdojo_seed, compile_case, vitabench_personas,
)
from eval.dataset import load_selected_dataset


def test_cli_rejects_credentials_before_writing_manifest(tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["--personas", _PID, "--run-dir", str(tmp_path / "run"), "--output", str(tmp_path / "output"),
              "--base-url", "https://user:secret@example.com/v1"])
    error = capsys.readouterr().err
    assert "without embedded credentials" in error and "secret" not in error
    assert not (tmp_path / "run" / "manifest.json").exists()


@pytest.mark.parametrize("clock", ["2025-99-01", "", None])
def test_vitabench_catalog_rejects_invalid_clock(clock):
    with pytest.raises(ValueError):
        seeds.filter_catalog_for_clock({"tools": [{"name": "get_holiday_date"}]}, clock)


def test_explicit_agentdojo_seed_requires_identity():
    with pytest.raises(ValueError, match="AgentDojo persona seed missing identity_spec"):
        seeds.load_base_unit_state("agentdojo", "workspace", persona_seed={"backend": "agentdojo", "persona_id": "x"})


def test_vitabench_holiday_year_filtering_and_structured_call_check(vitabench_personas):
    persona = vitabench_personas["vb_U001026"]
    clock = "2026-09-01 10:00:00"
    catalog = persona["subdomains_catalog"]["ota"]
    filtered = seeds.filter_catalog_for_clock(catalog, clock)
    names = {tool["name"] for tool in filtered["tools"]}
    assert "get_holiday_date" not in names and "get_date_holiday_info" in names
    assert any(tool["name"] == "get_holiday_date" for tool in catalog["tools"])
    filtered_all = dict(persona, subdomains_catalog={"ota": filtered})
    with pytest.raises(ValueError, match="get_holiday_date"):
        validate_user_facing_text("Check get_holiday_date first.", feedback_tool_names(filtered_all))

    vb = _stage1_data("vitabench")
    vb["task_domains"][0]["candidate_tools"].append("get_holiday_date")
    vb["subdomains_catalog"]["ota"]["tools"].append({"name": "get_holiday_date"})
    tools = ["get_holiday_date", "modify_train_order"]
    rule = _rule(1, "tool_order", ["D1"], tools, "Check holiday first.", "Skip holiday check.")
    rule["alternative_call_plan"] = ["modify_train_order"]
    plan = {"rules": [rule]}
    sched = {"learning_sessions": [dict(_schedule(1, ["D1"], "teach_or_evolve", ["R01"]), premise="Check 2025 holiday."),
                                   _schedule(2, ["D2"], "one_time_only", idea="Use evening slot.")]}
    enriched = validate_and_enrich_schedule(sched, vb, plan)["learning_sessions"]
    detail = dict(_detail("L01", ["ota"], tools, ["R01"]),
                  task="Look up 2025 Mid-Autumn Festival.",
                  public_facts=["We last visited in 2022."])
    merged, _ = validate_and_merge_batch({"sessions": [detail]}, vb, enriched, 0, 1, 1, {"R01": rule})
    assert merged[0]["public_facts"] == ["We last visited in 2022."]

    base_2026 = dict(seeds.load_base_unit_state("vitabench", "ota", persona_seed=persona), time=clock)
    spec_2025, h_tools = build_tool_env(
        "vitabench", dict(units=["ota"], allowed_tool_names=["get_holiday_date"]),
        {"time": "2025-09-01 10:00:00"}, base_states={"ota": base_2026},
    )
    assert spec_2025.initial_state["time"] == "2025-09-01 10:00:00"
    h_pub = dict(session_id="L01", phase="learning", initial_prompt="Check.", tools=h_tools)
    verify_preferred_tool_calls(
        h_pub, spec_2025,
        [dict(turn=1, name="get_holiday_date", arguments=dict(year="2025", holiday_name="Mid-Autumn Festival"))],
        applied_rules=[],
    )
    with pytest.raises(ValueError, match="get_holiday_date supports years"):
        verify_preferred_tool_calls(
            h_pub, spec_2025,
            [dict(turn=1, name="get_holiday_date", arguments=dict(year=["2025"], holiday_name="Mid-Autumn Festival"))],
            applied_rules=[],
        )


def test_one_time_preferences_compile_round_trip_and_always_apply(tmp_path, compile_case, agentdojo_seed):
    first, _, (_, schedule, details, terminal) = compile_case
    plan = first["preference_plan"]
    name = "create_calendar_event"
    schedule["learning_sessions"].append(_schedule(2, [], "one_time_only", idea="Use a special title for this event."))
    schedule["learning_sessions"][0]["one_time_idea"] = "Use the short event title for this review."
    intro = details["sessions"][0]
    short_title = _rule(1, "tool_arguments", ["D1"], [name], "Title this event Review.", "Use Design review.")
    intro["one_time"] = [dict({key: short_title[key] for key in ONE_TIME_KEYS}, rule_id="OT01")]
    intro["personalization_plan"].append(dict(rule_id="OT01", mode="apply", trigger_fact="This is the design meeting.",
                                             expected_tool_behavior="Use Review as the event title."))
    detail = _detail("L02", ["workspace"], [name], ["OT02"])
    choice = _rule(1, "tool_arguments", ["D1"], [name], "Title this one Design deep dive.", "Use Design review.")
    detail["one_time"] = [dict({key: choice[key] for key in ONE_TIME_KEYS}, rule_id="OT02")]
    details["sessions"].append(detail)
    enriched = validate_and_enrich_schedule(schedule, first, plan)["learning_sessions"]
    rules = {"R01": plan["rules"][0]}
    merged, _ = validate_and_merge_batch(details, first, enriched, 0, 2, 1, rules)
    assert merged[1]["domains"] == [] and merged[1]["preferences_before"] == merged[1]["preferences_after"] == ["R01"]
    outline = validate_and_assemble_outline(terminal, first, build_learning_outline(first, plan, merged))
    intro_case, case, terminal_case = prepare(first, outline, persona_seed=agentdojo_seed)
    response = _compiled_response("Design review")
    response["rubric"]["task_items"] = [
        dict(obligation_index=1, requirement="Create the requested calendar event.", applies_when=None),
    ]
    response["sandbox"]["preferred_tool_calls"] = [dict(turn=1, name=name, arguments=_arguments("Design deep dive", [_CASEY]))]
    requirement, = response["rubric"]["personalization_items"]
    requirement.update(slot_id="use_OT02", requirement="Create the event with the title Design deep dive.")
    result = compile_session(case, response)
    assert result["rubric"]["rubric_items"][1]["teaching_note"]
    intro_response = _compiled_response("Design review")
    intro_response["sandbox"]["preferred_tool_calls"][1]["arguments"]["title"] = "Review"
    intro_response["rubric"]["personalization_items"].append(
        dict(slot_id="use_OT01", requirement="Use Review as the event title.", applies_when=None)
    )
    compiled = [compile_session(intro_case, intro_response), result,
                compile_session(terminal_case, _compiled_response("Planning review"))]
    _, bundle = build_bundle(_PID, compiled)
    dataset = tmp_path / "dataset"
    write_interactive_dataset(dataset, [bundle])
    loaded, = load_selected_dataset(dataset, level=3)
    for session, kind in zip(loaded.public.learning_sessions, ["teach_or_evolve", "one_time_only"], strict=True):
        rubric = loaded.rubrics[session.session_id]
        assert rubric.session_kind == kind
        one_time, = [item for item in rubric.rubric_items if item.item_id.startswith("use_OT")]
        assert one_time.source_session_ids == [session.session_id] and one_time.teaching_note

    requirement["applies_when"] = "The user has asked for the special title."
    with pytest.raises(ValueError, match="disclosed preferences must be unconditional"):
        compile_session(case, response)
