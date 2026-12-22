import pytest

from benchmark.l1_synthesis import stage2_plan, stage2_sessions
from benchmark.l1_synthesis.stage2_workflows import validate_composites
from benchmark.tests.l1_synthesis_fixtures import _make_preference_plan


def standing_rule(rid, domain="D1", workflow=None):
    return dict(_make_preference_plan()["rules"][0], rule_id=rid, domains=[domain],
                workflow_ids=[workflow or f"{domain}_W1"], fallback_rule_id=None)


def domain(did, *workflows):
    return dict(id=did, name=f"Domain {did}", description=f"Work in {did}", typical_deliverables=["Recap"],
                preferences=[{"id": seed} for seed in standing_rule("R01")["seed_refs"]],
                core_workflows=[{"workflow_id": wid, "name": wid, "deliverable": "Recap"} for wid in workflows])


@pytest.mark.parametrize(("extra_rules", "error"), [
    ([], "D2_W1"),
    ([standing_rule("R03", "D2")], "D2.*two"),
])
def test_each_retained_domain_has_nonempty_workflows_and_a_multi_axis_workflow(extra_rules, error):
    first = {"task_domains": [domain("D1", "D1_W1"), domain("D2", "D2_W1")]}
    plan = {"rules": [standing_rule("R01"), standing_rule("R02"), *extra_rules]}
    with pytest.raises(ValueError, match=error):
        stage2_plan.validate_l1_preference_plan(plan, first)


def session(sid, changes, required, kind="teach_or_evolve", domains=("D1",), workflow="D1_W1"):
    return dict(session_id=sid, domains=list(domains), session_kind=kind, premise=f"Activity for {sid}",
                uses=[], rule_change_ids=changes, required_reuse_ids=required, workflow_id=workflow,
                one_time_idea=None)


def test_teaching_reuse_is_opt_in_and_restores_temporary_baseline():
    first = {"task_domains": [domain("D1", "D1_W1")]}
    plan = {"rules": [standing_rule("R01"), standing_rule("R02"),
                      dict(standing_rule("R03"), op="temporary", target_rule_id="R01"), standing_rule("R04")]}
    rows = [session("L01", ["R01"], []), session("L02", ["R02"], ["R01"]),
            session("L03", ["R03"], ["R02"]), session("L04", ["R04"], ["R01"])]
    with pytest.raises(ValueError, match="L02: teach_or_evolve requires empty required_reuse_ids"):
        stage2_plan.validate_and_enrich_schedule({"learning_sessions": rows}, first, plan)
    result = stage2_plan.validate_and_enrich_schedule({"learning_sessions": rows}, first, plan, allow_teach_reuse=True)
    assert result["learning_sessions"][-1]["restoration_sources"] == {
        "R01": {"session_id": "L03", "exception_rule_id": "R03"}
    }
    cross = dict(standing_rule("R05"), domain_scope="cross_domain_trigger", domains=["D2", "D1"],
                 trigger_condition="When D2 event occurs", fallback_rule_id="R01")
    first["task_domains"].append(domain("D2", "D2_W1"))
    plan["rules"].append(cross)
    rows.append(session("L05", ["R05"], ["R01"], domains=("D2", "D1")))
    with pytest.raises(ValueError, match="L05.*same decision axis"):
        stage2_plan.validate_and_enrich_schedule({"learning_sessions": rows}, first, plan, allow_teach_reuse=True)


def test_replacement_and_single_visit_shared_workflows_are_rejected():
    first = {"task_domains": [domain("D1", "D1_W1")]}
    plan = {"rules": [standing_rule("R01"), standing_rule("R02"),
                      dict(standing_rule("R03"), op="replace", target_rule_id="R01")]}
    rows = [session("L01", ["R01", "R02"], []), session("L02", [], ["R01", "R02"], kind="reuse"),
            session("L03", ["R03"], ["R02"])]
    with pytest.raises(ValueError, match="D1.*span >=2 learning sessions"):
        stage2_plan.validate_l1_schedule({"learning_sessions": rows}, first, plan)

    two_doms = {"task_domains": [domain("D1", "D1_W1"), domain("D2", "D2_W1")]}
    shared_a = dict(standing_rule("R01"), domain_scope="shared_across_domains", domains=["D1", "D2"],
                    workflow_ids=["D1_W1", "D2_W1"])
    shared_b = dict(standing_rule("R02"), domain_scope="shared_across_domains", domains=["D1", "D2"],
                    workflow_ids=["D1_W1", "D2_W1"])
    shared_plan = {"rules": [shared_a, shared_b]}
    unvisited = [session("L01", ["R01"], [], domains=("D2",), workflow="D2_W1"),
                 session("L02", ["R02"], ["R01"], domains=("D2",), workflow="D2_W1")]
    with pytest.raises(ValueError, match="D1_W1: core workflow has no learning sessions"):
        stage2_plan.validate_l1_schedule({"learning_sessions": unvisited}, two_doms, shared_plan)

    reuse_only_d2 = [
        session("L01", ["R01"], [], domains=("D1",), workflow="D1_W1"),
        session("L02", ["R02"], ["R01"], domains=("D1",), workflow="D1_W1"),
        session("L03", [], ["R01", "R02"], kind="reuse", domains=("D2",), workflow="D2_W1"),
        session("L04", [], ["R01", "R02"], kind="reuse", domains=("D2",), workflow="D2_W1"),
    ]
    with pytest.raises(ValueError, match="D2.*introduce an axis on that workflow"):
        stage2_plan.validate_l1_schedule({"learning_sessions": reuse_only_d2}, two_doms, shared_plan)

    single_visit_d2 = [
        session("L01", ["R01"], [], domains=("D1",), workflow="D1_W1"),
        session("L02", ["R02"], ["R01"], domains=("D2",), workflow="D2_W1"),
        session("L03", [], ["R01", "R02"], kind="reuse", domains=("D1",), workflow="D1_W1"),
    ]
    with pytest.raises(ValueError, match="D2.*span >=2 learning sessions"):
        stage2_plan.validate_l1_schedule({"learning_sessions": single_visit_d2}, two_doms, shared_plan)
    single_visit_d2.append(session("L04", [], ["R01", "R02"], kind="reuse", domains=("D2",), workflow="D2_W1"))
    assert stage2_plan.validate_l1_schedule({"learning_sessions": single_visit_d2}, two_doms, shared_plan)


def test_teaching_reuse_progression_and_cross_domain_axis_accounting():
    first = {"task_domains": [domain("D1", "D1_W1"), domain("D2", "D2_W1")]}
    cross = dict(standing_rule("R02"), domain_scope="cross_domain_trigger", domains=["D2", "D1"],
                 trigger_condition="When D2 event occurs", fallback_rule_id="R01")
    plan = {"rules": [standing_rule("R01"), cross, standing_rule("R03"),
                      standing_rule("R04", "D2"), standing_rule("R05", "D2")]}
    rows = [
        session("L01", ["R01"], []),
        session("L02", ["R02"], [], domains=("D2", "D1")),
        session("L03", ["R03"], ["R01"]),
        session("L04", [], ["R02", "R03"], kind="reuse", domains=("D2", "D1")),
        session("L05", [], ["R01"], kind="reuse"),
        session("L06", ["R04"], [], domains=("D2",), workflow="D2_W1"),
        session("L07", ["R05"], ["R04"], domains=("D2",), workflow="D2_W1"),
    ]
    assert stage2_plan.validate_l1_schedule({"learning_sessions": rows}, first, plan)
    trigger_occupies_only_axis = [dict(row) for row in rows]
    trigger_occupies_only_axis[2] = session("L03", ["R03"], ["R02"], domains=("D2", "D1"))
    assert stage2_plan.validate_l1_schedule({"learning_sessions": trigger_occupies_only_axis}, first, plan)
    trigger_skips_standing = [*rows, session("L08", ["R06"], ["R02"], domains=("D2", "D1"))]
    plan_with_r6 = {"rules": [*plan["rules"], standing_rule("R06")]}
    with pytest.raises(ValueError, match="L08.*compatible prior decision axis"):
        stage2_plan.validate_l1_schedule({"learning_sessions": trigger_skips_standing}, first, plan_with_r6)
    no_teach_carry = [dict(row) for row in rows]
    no_teach_carry[2] = session("L03", ["R03"], [])
    with pytest.raises(ValueError, match="L03.*compatible prior decision axis"):
        stage2_plan.validate_l1_schedule({"learning_sessions": no_teach_carry}, first, plan)
    no_multi_reuse = [dict(row) for row in rows]
    no_multi_reuse[3] = session("L04", [], ["R03"], kind="reuse", domains=("D2", "D1"))
    with pytest.raises(ValueError, match="multi-axis reuse session"):
        stage2_plan.validate_l1_schedule({"learning_sessions": no_multi_reuse}, first, plan)


def terminal(sid, *applied, domains=("D1",), workflow="D1_W1", controls=None):
    row = dict(session_id=sid, workflow_id=workflow, domains=list(domains), session_kind="reuse",
               scenario=f"Visit {sid}", task=f"Prepare for visit {sid}", required_materials=[f"Agenda for {sid}"],
               public_obligations=[f"Deliver recap for {sid}"],
               personalization_plan=[dict(mode="apply", rule_id=rid, trigger_fact=f"Fact {rid}",
                                          expected_choice=f"Choice {rid}") for rid in applied],
               not_triggered_notes={}, stale_outcomes={}, cross_domain_controls=controls or {})
    return row


def test_composites_enforce_cross_session_origins_and_standing_axis_merges():
    first = {"pid": "1", "profile": {}, "task_domains": [domain("D1", "D1_W1"), domain("D2", "D2_W1")]}
    r1, r2 = standing_rule("R01"), standing_rule("R02")
    r3 = dict(standing_rule("R03"), domain_scope="cross_domain_trigger", domains=["D2", "D1"],
              trigger_condition="When D2 happens", fallback_rule_id="R01")
    r4 = dict(standing_rule("R04", "D2"), domain_scope="cross_domain_trigger", domains=["D1", "D2"],
              trigger_condition="When D1 happens", fallback_rule_id=None)
    r5 = standing_rule("R05", "D2")
    rules = [r1, r2, r3, r4, r5]
    intros = {"R01": "L01", "R02": "L02", "R03": "L03", "R04": "L04", "R05": "L05"}
    learning = {
        "task_domains": first["task_domains"],
        "preference_plan": {"rules": rules},
        "learning_sessions": [],
        "retired_or_expired_rules": [],
        "final_active_rules": [dict(r, introduced_in=intros[r["rule_id"]], source_session_ids=[intros[r["rule_id"]]])
                               for r in rules],
    }
    singleton_d1 = [
        terminal("T01", "R01", "R02"),
        terminal("T02", "R03", "R02", domains=("D2", "D1")),
        terminal("T03", "R01", controls={"R03": dict(trigger_session_id="T02", missing_trigger="No D2",
                                                     expected_choice="Choice R01")}),
        terminal("T04", "R04", "R05", domains=("D1", "D2"), workflow="D2_W1"),
        terminal("T05", "R05", domains=("D1", "D2"), workflow="D2_W1"),
        terminal("T06", "R02"),
    ]
    singleton_d1[1]["not_triggered_notes"] = {"R01": "Overridden by R03"}
    singleton_d1[2]["not_triggered_notes"] = {"R02": "No R02"}
    singleton_d1[4]["not_triggered_notes"] = {"R04": "No D1 trigger"}
    singleton_d1[5]["not_triggered_notes"] = {"R01": "Skipped R01"}
    with pytest.raises(ValueError, match="T06.*combine compatible decisions"):
        stage2_sessions.validate_and_assemble_outline({"terminal_sessions": singleton_d1}, first, learning)

    valid_terminals = singleton_d1[:-1]
    assembled = stage2_sessions.validate_and_assemble_outline({"terminal_sessions": valid_terminals}, first, learning)
    assert [row["session_id"] for row in assembled["terminal_sessions"]] == ["T01", "T02", "T03", "T04", "T05"]

    by_id = {r["rule_id"]: r for r in rules}
    with pytest.raises(ValueError, match="D1_W1.*different learning sessions"):
        validate_composites(
            [terminal("T01", "R01", "R02"), terminal("T05", "R04", "R05", domains=("D1", "D2"), workflow="D2_W1")],
            by_id, by_id, introduced_in={**intros, "R01": "L01", "R02": "L01", "R03": "L03"},
        )
    l3_like = [{k: v for k, v in terminal("T01", "R01", "R02").items() if k != "cross_domain_controls"},
               {k: v for k, v in terminal("T05", "R04", "R05", domains=("D1", "D2"), workflow="D2_W1").items()
                if k != "cross_domain_controls"}]
    validate_composites(l3_like, by_id, by_id, introduced_in=intros)
