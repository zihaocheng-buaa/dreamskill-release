import copy

import pytest

from benchmark.l1_synthesis import stage2_plan, stage2_sessions
from benchmark.tests.l1_synthesis_fixtures import (
    _apply, _build_learning_fixture, _make_learning_details, _make_preference_plan,
    _make_raw_schedule, _make_stage1, _make_valid_terminal_response,
)


def test_reuse_rejects_a_one_time_idea():
    stage1 = _make_stage1()
    plan = stage2_plan.validate_l1_preference_plan(_make_preference_plan(), stage1)
    schedule = _make_raw_schedule()
    schedule["learning_sessions"][2]["session_kind"] = "reuse"
    with pytest.raises(ValueError, match="L03: reuse requires one_time_idea=null"):
        stage2_plan.validate_and_enrich_schedule(schedule, stage1, plan)


def test_validate_preference_plan_requires_competent_alternative():
    stage1 = _make_stage1()
    valid = _make_preference_plan()
    assert stage2_plan.validate_l1_preference_plan(valid, stage1) is valid

    missing_key = copy.deepcopy(valid)
    del missing_key["rules"][0]["competent_alternative"]
    with pytest.raises(ValueError, match="expected keys"):
        stage2_plan.validate_l1_preference_plan(missing_key, stage1)

    blank_value = copy.deepcopy(valid)
    blank_value["rules"][0]["competent_alternative"] = "   "
    with pytest.raises(ValueError, match="competent_alternative"):
        stage2_plan.validate_l1_preference_plan(blank_value, stage1)


def test_validate_and_merge_batch_rejects_avoid_and_enforces_one_time_competent_alternative():
    stage1 = _make_stage1()
    plan = stage2_plan.validate_l1_preference_plan(_make_preference_plan(), stage1)
    schedule = stage2_plan.validate_and_enrich_schedule(_make_raw_schedule(), stage1, plan)
    sched_sessions = schedule["learning_sessions"]
    plan_rules = {r["rule_id"]: r for r in plan["rules"]}
    details = _make_learning_details()

    bad_one_time = copy.deepcopy(details[2])
    del bad_one_time["one_time"][0]["competent_alternative"]
    with pytest.raises(ValueError, match="expected keys"):
        stage2_sessions.validate_and_merge_batch(
            {"sessions": [bad_one_time]}, sched_sessions, 2, 3, 1, plan_rules
        )

    blank_one_time = copy.deepcopy(details[2])
    blank_one_time["one_time"][0]["competent_alternative"] = ""
    with pytest.raises(ValueError, match="competent_alternative"):
        stage2_sessions.validate_and_merge_batch(
            {"sessions": [blank_one_time]}, sched_sessions, 2, 3, 1, plan_rules
        )

    avoid_batch = copy.deepcopy(details[4])
    avoid_batch["personalization_plan"].append(
        {
            "mode": "avoid",
            "rule_id": "R01",
            "trigger_fact": "Recap after replacement.",
            "expected_choice": "Do not use single-sentence lead.",
        }
    )
    with pytest.raises(ValueError, match="invalid mode"):
        stage2_sessions.validate_and_merge_batch(
            {"sessions": [avoid_batch]}, sched_sessions, 4, 5, 2, plan_rules
        )


def test_build_batch_input_strips_rationale_for_prior_add_and_replace_keeps_for_current_temporary():
    stage1, _, sched_sessions, completed, _ = _build_learning_fixture()

    batch_temp = stage2_sessions.build_batch_input(stage1, sched_sessions, completed[:3], 3, 4, 2)
    catalog_temp = batch_temp["rule_catalog"]
    assert "earlier_known_rule_statuses" not in batch_temp["batch_sessions"][0]
    assert "OT01" not in catalog_temp
    for rid in ("R01", "R02", "R03"):
        assert catalog_temp[rid]["competent_alternative"]
    for prior_rid in ("R01", "R02"):
        assert "motivating_situation" not in catalog_temp[prior_rid]
        assert "reason" not in catalog_temp[prior_rid]
    assert "motivating_situation" in catalog_temp["R03"]
    assert "reason" in catalog_temp["R03"]

    batch_replace = stage2_sessions.build_batch_input(stage1, sched_sessions, completed[:4], 4, 5, 2)
    catalog_replace = batch_replace["rule_catalog"]
    for rid in ("R01", "R02", "R03", "R04", "R05"):
        assert catalog_replace[rid]["competent_alternative"]
        assert "motivating_situation" not in catalog_replace[rid]
        assert "reason" not in catalog_replace[rid]


def test_build_terminal_input_strips_rationale_seeds_and_retired_keeps_competent_alternative():
    stage1, _, _, _, learning_outline = _build_learning_fixture()
    original_snapshot = copy.deepcopy(learning_outline)

    terminal_input = stage2_sessions.build_terminal_input(stage1, learning_outline)
    assert set(terminal_input.keys()) == {"pid", "profile", "task_domains", "learning_sessions", "final_active_rules"}
    assert "retired_or_expired_rules" not in terminal_input

    by_id = {r["rule_id"]: r for r in terminal_input["final_active_rules"]}
    assert set(by_id.keys()) == {"R02", "R04", "R05"}
    for rule in by_id.values():
        assert rule["competent_alternative"]
        assert "motivating_situation" not in rule
        assert "reason" not in rule
        assert "seed_refs" not in rule

    assert by_id["R04"]["superseded_rule"]["rule_id"] == "R01"
    assert set(by_id["R04"]["superseded_rule"].keys()) == {"rule_id", "scope", "statement"}
    assert [e["rule_id"] for e in by_id["R02"]["prior_temporary_exceptions"]] == ["R03"]
    assert set(by_id["R02"]["prior_temporary_exceptions"][0].keys()) == {"rule_id", "scope", "statement"}
    assert "superseded_rule" not in by_id["R05"]
    assert "prior_temporary_exceptions" not in by_id["R05"]

    partial_replace = _make_preference_plan()
    partial_replace["rules"][1]["domain_scope"] = "shared_across_domains"
    partial_replace["rules"][1]["domains"] = ["d_events", "d_ops"]
    partial_replace["rules"].append(
        {
            "rule_id": "R06",
            "op": "replace",
            "target_rule_id": "R02",
            "domain_scope": "single_domain",
            "domains": ["d_ops"],
            "trigger_condition": None,
            "scope": "Selecting an intake tool.",
            "statement": "Pick the self-hosted tool.",
            "competent_alternative": "Pick the cloud tool.",
            "motivating_situation": "Portal logins expired.",
            "reason": "Keep everything internal.",
            "seed_refs": [],
            "seed_support": dict(choice=None, frequency=None, duration=None),
            "synthetic_extension": "Set a new intake policy.",
            "neutral_example": dict(material="Both intake tools are available", preferred_delivery="Use LocalIntake.",
                                    alternative_delivery="Use Portal.", alternative_reason="Portal is managed."),
        }
    )
    with pytest.raises(ValueError, match="must cover all target R02 domains"):
        stage2_plan.validate_l1_preference_plan(partial_replace, stage1)

    assert learning_outline == original_snapshot


def test_validate_and_assemble_outline_enforces_full_active_coverage_and_symmetric_apply():
    stage1, _, _, _, learning_outline = _build_learning_fixture()
    valid_terminals = _make_valid_terminal_response()

    outline = stage2_sessions.validate_and_assemble_outline(valid_terminals, stage1, learning_outline)
    assert {r["status"] for r in outline["final_active_rules"]} == {
        "active_added",
        "active_replaced",
        "active_restored_after_temporary",
    }
    assert {r["status"] for r in outline["retired_or_expired_rules"]} == {
        "replaced",
        "expired_temporary",
        "expired_one_time",
    }
    assert stage2_sessions.validate_outline_checkpoint(outline, stage1, learning_outline) == outline

    summary = stage2_sessions.summarize_outline(outline)
    assert "learning_avoid_items" not in summary
    assert "terminal_avoid_items" not in summary

    missing_coverage = {"terminal_sessions": [copy.deepcopy(valid_terminals["terminal_sessions"][0])]}
    with pytest.raises(ValueError, match=r"missing \['R02', 'R05'\]"):
        stage2_sessions.validate_and_assemble_outline(missing_coverage, stage1, learning_outline)

    avoid_terminal = copy.deepcopy(valid_terminals)
    avoid_terminal["terminal_sessions"][0]["personalization_plan"].append(
        {
            "mode": "avoid",
            "rule_id": "R01",
            "trigger_fact": "Public event recap.",
            "expected_choice": "Avoid single-sentence opener.",
        }
    )
    with pytest.raises(ValueError, match="invalid mode"):
        stage2_sessions.validate_and_assemble_outline(avoid_terminal, stage1, learning_outline)

    retired_apply_terminal = copy.deepcopy(valid_terminals)
    retired_apply_terminal["terminal_sessions"][0]["personalization_plan"].append(
        {
            "mode": "apply",
            "rule_id": "R01",
            "trigger_fact": "Public event recap.",
            "expected_choice": "Use retired single-sentence opener.",
        }
    )
    with pytest.raises(ValueError, match="not in allowed available rules"):
        stage2_sessions.validate_and_assemble_outline(retired_apply_terminal, stage1, learning_outline)

    for kind, plan, error in [
        ("ordinary", valid_terminals["terminal_sessions"][0]["personalization_plan"], "terminal requires session_kind=reuse"),
        ("reuse", [], "expected non-empty personalization_plan"),
    ]:
        invalid = copy.deepcopy(valid_terminals)
        invalid["terminal_sessions"][0].update(session_kind=kind, personalization_plan=plan)
        with pytest.raises(ValueError, match=error):
            stage2_sessions.validate_and_assemble_outline(invalid, stage1, learning_outline)


def test_terminal_contrasts_require_every_stale_policy_and_reject_controls_without_a_baseline():
    stage1, _, _, _, learning = _build_learning_fixture()
    missing_stale = _make_valid_terminal_response()
    missing_stale["terminal_sessions"][1]["stale_outcomes"].clear()
    with pytest.raises(ValueError, match="missing stale outcomes.*R03"):
        stage2_sessions.validate_and_assemble_outline(missing_stale, stage1, learning)
    extra_control = _make_valid_terminal_response()
    extra_control["terminal_sessions"][0]["cross_domain_controls"]["R05"] = {
        "trigger_session_id": "T02", "missing_trigger": "The condition is absent.",
        "expected_choice": "Use the baseline.",
    }
    with pytest.raises(ValueError, match="active baseline"):
        stage2_sessions.validate_and_assemble_outline(extra_control, stage1, learning)


def test_seed_support_and_neutral_example_cannot_hide_a_synthetic_rule():
    stage1 = _make_stage1()
    plan = _make_preference_plan()
    plan["rules"][0]["synthetic_extension"] = None
    with pytest.raises(ValueError, match="unsupported choices, frequency or duration"):
        stage2_plan.validate_l1_preference_plan(plan, stage1)
    plan = _make_preference_plan()
    example = plan["rules"][0]["neutral_example"]
    example["alternative_delivery"] = example["preferred_delivery"]
    with pytest.raises(ValueError, match="both deliveries.*must differ"):
        stage2_plan.validate_l1_preference_plan(plan, stage1)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("statement", " OPENING a community recap with a participant anecdote and placing attendance figures later. ", "must differ"),
    ("domains", ["d_events"], "must intersect target R02 domains"),
    ("trigger_condition", "", "requires non-empty trigger_condition"),
])
def test_preference_plan_rejects_conflicting_rule_fields(field, value, error):
    plan = _make_preference_plan()
    index = {"statement": 0, "domains": 2, "trigger_condition": 4}[field]
    plan["rules"][index][field] = value
    with pytest.raises(ValueError, match=error):
        stage2_plan.validate_l1_preference_plan(plan, _make_stage1())


def test_one_time_cannot_reuse_a_replaced_standing_decision():
    _, plan, schedule, _, _ = _build_learning_fixture()
    schedule[4]["one_time_idea"] = "Use the earlier policy for the workshop recap."
    detail = _make_learning_details()[4]
    former = plan["rules"][0]
    detail["one_time"] = [dict(
        rule_id="OT02", scope="This workshop recap", statement=former["competent_alternative"],
        competent_alternative=former["statement"],
    )]
    detail["personalization_plan"].append(_apply("OT02", "A workshop recap.", "Lead with a participant anecdote."))
    with pytest.raises(ValueError, match="one-time choices overlap standing rule R01"):
        stage2_sessions.validate_and_merge_batch(
            {"sessions": [detail]}, schedule, 4, 5, 2, {r["rule_id"]: r for r in plan["rules"]},
        )


def test_learning_batches_pass_one_time_rules_and_referenced_materials():
    schedule = _make_raw_schedule()
    schedule["learning_sessions"][4]["uses"] = [
        {"session_id": "L01", "relation": "The earlier repair workshop recap was published."}
    ]
    stage1, _, sessions, completed, _ = _build_learning_fixture(raw_schedule=schedule)
    ranges = stage2_sessions.compute_batch_ranges(sessions, batch_size=5)
    assert ranges == [(0, 3), (3, 6)]
    first = stage2_sessions.build_batch_input(stage1, sessions, [], *ranges[0], next_ot_index=1)
    second = stage2_sessions.build_batch_input(stage1, sessions, completed[:3], *ranges[1], next_ot_index=2)
    assert [s["session_id"] for s in first["batch_sessions"]] == ["L01", "L02", "L03"]
    assert [s["session_id"] for s in second["batch_sessions"]] == ["L04", "L05", "L06"]
    assert (first["next_one_time_rule_id"], second["next_one_time_rule_id"]) == ("OT01", "OT02")
    assert second["earlier_completed_sessions"][-1]["one_time"][0]["rule_id"] == "OT01"
    assert first["downstream_uses"][0]["from_session_id"] == "L05"
    assert second["referenced_materials"]["L01"] == completed[0]["required_materials"]


def test_one_time_choices_round_trip_from_schedule_to_dataset(tmp_path):
    from eval.dataset import load_selected_dataset
    from benchmark.interactive_data import write_interactive_dataset
    from benchmark.l1_synthesis.stage3_state import build_trajectory, compile_session, prepare
    from benchmark.tests.l1_synthesis_fixtures import _make_llm_response, _make_stage1_and_outline

    schedule = _make_raw_schedule()
    details = _make_learning_details()
    choice = "Include an owner column in this audit recommendation."
    schedule["learning_sessions"][3]["one_time_idea"] = choice
    detail = details[3]
    detail["one_time"].append(dict(rule_id="OT02", scope="This audit", statement=choice,
                                   competent_alternative="List the owners separately."))
    detail["personalization_plan"].append(_apply("OT02", "This is the external audit week.", choice))

    stage1, _, _, _, learning = _build_learning_fixture(raw_schedule=schedule, details=details)
    voice_data, _ = _make_stage1_and_outline()
    stage1.update(sessions=voice_data["sessions"], utterance_pool=voice_data["utterance_pool"])
    outline = stage2_sessions.validate_and_assemble_outline(_make_valid_terminal_response(), stage1, learning)
    compiled = [compile_session(item, _make_llm_response(item))
                for item in prepare(stage1, outline, excluded_voice_refs=set())]
    dataset = tmp_path / "dataset"
    write_interactive_dataset(dataset, [build_trajectory(stage1["pid"], compiled)])
    bundle, = load_selected_dataset(dataset)
    for sid, kind, rule in [("p42_L03", "one_time_only", "OT01"), ("p42_L04", "teach_or_evolve", "OT02")]:
        rubric = bundle.rubrics[sid]
        assert rubric.session_kind == kind
        item, = [item for item in rubric.rubric_items if item.item_id == f"use_{rule}"]
        assert item.source_session_ids == [sid] and item.teaching_note


@pytest.mark.parametrize(("section", "index", "field", "bad_value"), [
    ("learning_sessions", 0, "preferences_after", ["R02"]),
    ("learning_sessions", 2, "one_time", []),
    ("terminal_sessions", 1, "preferences_before", ["R03"]),
    ("final_active_rules", 0, "source_session_ids", ["L06"]),
    ("retired_or_expired_rules", 0, "status", "active_added"),
])
def test_validate_checkpoint_rejects_tampered_outline(section, index, field, bad_value):
    stage1, _, _, _, learning_outline = _build_learning_fixture()
    outline = stage2_sessions.validate_and_assemble_outline(_make_valid_terminal_response(), stage1, learning_outline)
    saved = copy.deepcopy(outline)
    saved[section][index][field] = bad_value
    with pytest.raises(ValueError):
        stage2_sessions.validate_outline_checkpoint(saved, stage1, learning_outline)
