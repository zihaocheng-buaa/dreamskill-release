import copy

import pytest

from benchmark.interactive_data import write_interactive_dataset
from benchmark.l1_synthesis import stage2_plan as l1_plan, stage2_sessions as l1_sessions, stage3_state as l1_compile
from benchmark.l1_synthesis.stage2_workflows import validate_composites
from benchmark.l1_synthesis.stage3_digest import input_digest
from benchmark.l2_synthesis import stage2_plan as l2_plan, stage2_sessions as l2_sessions, stage3 as l2_probe, stage3_state as l2_compile
from benchmark.tests.l1_synthesis_fixtures import _make_llm_response, _make_preference_plan, _make_stage1_and_outline
from eval.dataset import load_selected_dataset


@pytest.mark.parametrize(("sessions", "compiler"), [(l1_sessions, l1_compile), (l2_sessions, l2_compile)])
@pytest.mark.parametrize("with_baseline", [False, True])
def test_terminal_controls_compile_into_formal_rubrics(sessions, compiler, with_baseline, tmp_path):
    first, outline = _make_stage1_and_outline()
    workflow = dict(workflow_id="D2_W1", name="Reply to invitations", deliverable="Email reply")
    first["task_domains"][1]["core_workflows"] = [workflow]
    rules = outline["preference_plan"]["rules"]
    cross = rules[1]
    cross.update(workflow_ids=["D2_W1"], fallback_rule_id="R05" if with_baseline else None)
    independent = dict(
        rules[0], rule_id="R06", scope="Invitation replies", statement="Close by inviting a written response.",
        domains=["D2"], workflow_ids=["D2_W1"], fallback_rule_id=None,
    )
    baseline = dict(
        independent, rule_id="R05", statement="Present the choices in sentence form.",
    )
    if with_baseline:
        rules.append(baseline)
    rules.append(independent)
    active = [cross, independent] + ([baseline] if with_baseline else [])
    for rule in active:
        rule.update(source_session_ids=["L01", "L02"], introduced_in="L02" if rule is independent else "L01",
                    status="active_added")
    learning = dict(outline, task_domains=first["task_domains"], final_active_rules=active, retired_or_expired_rules=[])
    for row in learning["learning_sessions"]:
        row["restoration_sources"] = {}

    def apply(rid, choice):
        return dict(mode="apply", rule_id=rid, trigger_fact="The reply covers two options.", expected_choice=choice)

    def terminal(sid, domains, scenario, applies, notes, controls):
        row = dict(
            session_id=sid, workflow_id="D2_W1", domains=domains, scenario=scenario,
            session_kind="reuse", task=f"Write an invitation reply for {scenario}.",
            required_materials=[f"Two options are available for {scenario}."], public_obligations=["Write a reply."],
            personalization_plan=applies, not_triggered_notes=notes, cross_domain_controls=controls,
        )
        return dict(row, stale_outcomes={}) if sessions is l1_sessions else row

    control = dict(trigger_session_id="T01", missing_trigger="Two venues are available on one date.",
                   expected_choice="Discuss both venues in the email body.")
    raw = {"terminal_sessions": [
        terminal("T01", ["D1", "D2"], "Nora's dinner", [
            apply("R02", "Number the dates from earliest to latest."),
            apply("R06", "Invite a written response."),
        ], {"R05": "The date comparison triggers the override."} if with_baseline else {}, {}),
    ]}
    if with_baseline:
        raw["terminal_sessions"].append(terminal("T02", ["D2"], "Sam's book club",
            [apply("R05", control["expected_choice"])], {"R06": "No response is needed."}, {"R02": control}))
    missing_composite = copy.deepcopy(raw)
    separate = missing_composite["terminal_sessions"]
    link = separate[0]["personalization_plan"].pop()
    separate[0]["not_triggered_notes"]["R06"] = "No response is needed."
    separate.append(terminal(f"T{len(separate) + 1:02d}", ["D2"], "Ari's picnic", [link],
                             {"R05": "There are no venue options."} if with_baseline else {}, {}))
    if with_baseline:
        both = copy.deepcopy(missing_composite)
        trigger = both["terminal_sessions"][0]
        del trigger["not_triggered_notes"]["R05"]
        trigger["personalization_plan"].append(apply("R05", "Discuss dates in prose."))
        with pytest.raises(ValueError, match="same decision axis"):
            sessions.validate_and_assemble_outline(both, first, learning)
    with pytest.raises(ValueError, match="missing composite terminal"):
        sessions.validate_and_assemble_outline(missing_composite, first, learning)

    built = sessions.validate_and_assemble_outline(raw, first, learning)
    assert sessions.validate_outline_checkpoint(built, first, learning) == built
    invalid = copy.deepcopy(raw)
    if with_baseline:
        controls = invalid["terminal_sessions"][1]["cross_domain_controls"]
        controls["R02"]["trigger_session_id"] = "T02"
        with pytest.raises(ValueError, match="paired session must apply R02"):
            sessions.validate_and_assemble_outline(invalid, first, learning)
        controls.clear()
        with pytest.raises(ValueError, match="missing cross-domain controls.*R02"):
            sessions.validate_and_assemble_outline(invalid, first, learning)
    else:
        invalid["terminal_sessions"].append(terminal("T02", ["D2"], "Sam's book club",
            [apply("R06", "Invite a written response.")], {}, {"R02": control}))
        with pytest.raises(ValueError, match="active baseline"):
            sessions.validate_and_assemble_outline(invalid, first, learning)
    prepared = compiler.prepare(first, built, excluded_voice_refs={"cat/5"})[-1]
    response = _make_llm_response(dict(
        prepared, personalization_slots=prepared["payload"]["target_session"]["personalization_slots"],
    ))
    compiled = compiler.compile_session(prepared, response)
    items = [item for item in compiled["rubric"]["rubric_items"] if item["category"] == "personalization"]
    assert [item["item_id"] for item in items] == (["use_R05"] if with_baseline else ["use_R02", "use_R06"])
    assert all(item["mode"] == "apply" and item["source_session_ids"] == ["p9_L01", "p9_L02"]
               and item.get("teaching_note") is None for item in items)
    digest = input_digest if sessions is l1_sessions else l2_probe.session_input_digest
    for field, value in (("expected_choice", "Use the revised baseline."), ("source_session_ids", ["L02"])):
        changed = copy.deepcopy(prepared)
        changed["personalization_slots"][0][field] = value
        assert digest(prepared) != digest(changed)

    if sessions is l2_sessions and not with_baseline:
        compiled_sessions = []
        for prepared in compiler.prepare(first, built, excluded_voice_refs={"cat/5"}):
            response = _make_llm_response(dict(
                prepared, personalization_slots=prepared["payload"]["target_session"]["personalization_slots"],
            ))
            if prepared["phase"] == "learning":
                for criterion in response["rubric"]["personalization_items"]:
                    criterion["teaching_note"] = criterion["requirement"]
            compiled_sessions.append(compiler.compile_session(prepared, response))
        dataset = tmp_path / "dataset"
        write_interactive_dataset(dataset, [compiler.build_trajectory(first["pid"], compiled_sessions)])
        bundle, = load_selected_dataset(dataset, level=2)
        session, = bundle.public.terminal_sessions
        rubric = bundle.rubrics[session.session_id]
        assert rubric.session_kind == "reuse"
        assert [item.mode for item in rubric.rubric_items if item.category == "personalization"] == ["apply", "apply"]


@pytest.mark.parametrize("sessions", [l1_sessions, l2_sessions])
@pytest.mark.parametrize("change", ["kind", "empty_plan", "mode"])
def test_outline_checkpoint_rejects_invalid_terminal_outline(sessions, change):
    first, outline = _make_stage1_and_outline()
    outline["retired_or_expired_rules"] = []
    for rule in outline["final_active_rules"]:
        rule.setdefault("source_session_ids", ["L01", "L02"])
    for row in outline["learning_sessions"]:
        row.setdefault("restoration_sources", {})
        for item in row["personalization_plan"]:
            item.setdefault("source_session_ids", ["L01"])
    learning = {
        "task_domains": first["task_domains"],
        **{key: outline[key] for key in ("pid", "preference_plan", "learning_sessions", "final_active_rules", "retired_or_expired_rules")},
    }
    raw_terminal = copy.deepcopy(outline["terminal_sessions"][0])
    raw_terminal.setdefault("cross_domain_controls", {})
    raw_terminal.setdefault("not_triggered_notes", {})
    if sessions is l1_sessions:
        raw_terminal.setdefault("stale_outcomes", {"R01": {"active_rule_id": "R03", "wrong_choice": "List dates oldest first."}})
    else:
        raw_terminal.pop("stale_outcomes", None)
    built = sessions.validate_and_assemble_outline({"terminal_sessions": [
        sessions.checkpoint_session_input(raw_terminal, sessions.TERMINAL_LLM_KEYS, "terminal")
    ]}, first, learning)
    terminal, = built["terminal_sessions"]
    if change == "kind":
        terminal["session_kind"] = "ordinary"
    elif change == "empty_plan":
        terminal["personalization_plan"] = []
    else:
        terminal["personalization_plan"][0]["mode"] = "avoid"
    with pytest.raises(ValueError, match="T01:|personalization_plan"):
        sessions.validate_outline_checkpoint(built, first, learning)


@pytest.mark.parametrize(("field", "duplicate"), [
    ("task", "  DRAFT\tTHE RECAP "),
    ("required_materials", ["SECOND FACT", " FIRST\tFACT", "second fact "]),
])
def test_renamed_terminal_cannot_reuse_task_or_material_set(field, duplicate):
    row = dict(session_id="T01", workflow_id="D1_W1", scenario="Winter meeting", task="Draft the recap",
               required_materials=["First fact", "Second fact"], personalization_plan=[])
    renamed = dict(row, session_id="T02", scenario="Summer meeting", task="Draft the summer recap",
                   required_materials=["Facts for summer."])
    renamed[field] = duplicate
    with pytest.raises(ValueError, match=f"T02: reuse of {field}"):
        validate_composites([row, renamed], {}, {})


@pytest.mark.parametrize("validator", [l1_plan.validate_l1_preference_plan, l2_plan.validate_preference_plan])
def test_preference_plan_requires_two_final_active_workflow_axes(validator):
    rule = dict(_make_preference_plan()["rules"][0], workflow_ids=["D1_W1"], fallback_rule_id=None)
    seed = rule["seed_refs"][0]
    first = {"task_domains": [dict(id=rule["domains"][0], preferences=[{"id": seed}],
                                   core_workflows=[{"workflow_id": "D1_W1"}])]}
    alternative = dict(rule, rule_id="R02", op="replace", target_rule_id="R01",
                       statement="Lead with the date.")
    if validator is l2_plan.validate_preference_plan:
        for entry in (rule, alternative):
            del entry["seed_support"], entry["synthetic_extension"]
    with pytest.raises(ValueError, match="two compatible final-active decision axes"):
        validator({"rules": [rule, alternative]}, first)
    validator({"rules": [rule, dict(alternative, op="add", target_rule_id=None)]}, first)


@pytest.mark.parametrize("compiler", [l1_compile, l2_compile])
def test_replaced_rule_statement_invalidates_stage3_checkpoint(compiler, tmp_path):
    first, outline = _make_stage1_and_outline()
    retired = outline["preference_plan"]["rules"][0]
    outline["retired_or_expired_rules"] = [dict(retired, status="replaced", replaced_by="R03")]
    outline["terminal_sessions"][0]["stale_outcomes"] = {
        "R01": dict(active_rule_id="R03", wrong_choice="End with a postscript giving the next reading city."),
    }

    def terminal():
        return compiler.prepare(first, outline, excluded_voice_refs={"cat/5"})[-1]

    original = terminal()
    retired["statement"] = "End with a postscript giving the name of the bookshop."
    outline["retired_or_expired_rules"][0]["statement"] = retired["statement"]
    updated = terminal()
    assert updated["payload"] == original["payload"]
    assert updated["active_facts"] == original["active_facts"]
    assert updated["personalization_slots"][0]["competing_policies"] != original["personalization_slots"][0]["competing_policies"]
    assert input_digest(updated) != input_digest(original)
    if compiler is l2_compile:
        compiled = compiler.compile_session(original, _make_llm_response(original))
        path = tmp_path / "T01.json"
        l2_probe._save_session(path, compiled, original, None)
        assert l2_probe._load_cached_session(path, original, should_probe=False, recheck_failed=False) == compiled
        assert l2_probe.session_input_digest(updated) != l2_probe.session_input_digest(original)
        assert l2_probe._load_cached_session(path, updated, should_probe=False, recheck_failed=False) is None
