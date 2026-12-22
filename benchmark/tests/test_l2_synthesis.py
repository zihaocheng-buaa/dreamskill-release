import shutil

import pytest

from benchmark.data import read_json, write_json
from benchmark.interactive_data import load_interactive_trajectories
from benchmark.l2_synthesis import stage2, stage2_plan, stage2_sessions
from benchmark.l2_synthesis.stage3 import read_blind_probe_summary
from benchmark.l2_synthesis.stage3_state import compile_session, prepare
from benchmark.tests.l2_synthesis_fixtures import HOST_NOTE, NOTES, cli, gateway, model_reply, project, reply
from eval.dataset import load_selected_dataset
from eval.types import EvalConfigError


def test_cli_reuses_l1_stage1_and_publishes_native_l2(project, gateway):
    args, first_run, output = project
    assert cli(*args, "--stop-after", "stage1").returncode == 0
    assert {step for step, _, _ in gateway.calls} == {"cluster", "domain"}
    gateway.calls.clear()
    run = first_run.parent / "l2-run"
    persona = run / "personas/persona_1"
    persona.mkdir(parents=True)
    shutil.copyfile(first_run / "personas/persona_1/stage1.json", persona / "stage1.json")
    args += ["--run-dir", run]
    result = cli(*args)
    assert result.returncode == 0, read_json(run / "batch_report.json")
    prompts = {step: prompt for step, _, prompt in gateway.calls}
    assert prompts.keys() == {"plan", "schedule", "detail", "terminal", "learning", "terminal_compile", "blind", "judge", "neutral_blind", "neutral_judge", "transfer_task"}
    for step in ("plan", "schedule", "detail", "terminal"):
        assert "visible in the delivered draft or output itself" in prompts[step]
        assert "Exclude preferences for asking about or confirming options before drafting." in prompts[step]
    for step in ("detail", "terminal"):
        assert "In `expected_choice`, state only the concrete target choice or local change" in prompts[step]
        assert "because, since, so that, in order to" in prompts[step]
    assert "including every `one_time_idea`" in prompts["schedule"]
    assert "direct or indirect material source" in prompts["schedule"] and "at least two distinct" in prompts["detail"]
    assert "including every `one_time` (`OTxx`) item" in prompts["detail"]
    assert "remaining_matching_sessions_after_batch" in prompts["detail"]
    for prompt in (prompts["learning"], prompts["terminal_compile"]):
        assert "Passing requires delivering the complete tailored artifact" in prompt
        assert "asking on an initial turn before any draft exists is valid" not in prompt
    assert "single target spot in today's deliverable" in prompts["learning"]
    assert "internal ranking metric names or formulas" in prompts["learning"]
    assert "standing rules and duration" in prompts["learning"]
    assert "teaching_note" not in prompts["terminal_compile"]
    assert "internal metric names or formulas" in prompts["judge"]
    assert "any reference to another session or past decision" in prompts["judge"]
    batches = [payload for step, payload, _ in gateway.calls if step == "detail"]
    assert [b["final_active_rule_ids"] for b in batches] == [["R01", "R03"], ["R01", "R03"]]
    assert [b["remaining_matching_sessions_after_batch"] for b in batches] == [{"R01": 1, "R03": 2}, {"R01": 0, "R03": 0}]
    assert [b["prior_apply_counts"] for b in batches] == [{"R01": 0, "R03": 0}, {"R01": 2, "R03": 1}]

    for path in [run / "manifest.json", output / "public/1.json", output / "private/user_cards/1.json", output / "private/rubrics/1.json"]:
        level = read_json(path)["level"]
        assert type(level) is int and level == 2
    bundle, = load_selected_dataset(output, level=2)
    assert bundle.user_id == "1"
    public = read_json(output / "public/1.json")
    cards = read_json(output / "private/user_cards/1.json")
    rubrics = read_json(output / "private/rubrics/1.json")
    assert public["user_id"] == cards["user_id"] == rubrics["user_id"] == "1"
    assert all(set(session) == {"session_id", "phase", "initial_prompt"}
               for session in public["learning_sessions"] + public["terminal_sessions"])
    assert all(set(card) == {"session_id", "task_goal", "raw_user_utterances", "on_demand_facts"}
               for card in cards["user_cards"])
    assert all(set(rubric) == {"session_id", "session_kind", "active_facts", "rubric_items"}
               for rubric in rubrics["rubrics"])
    with pytest.raises(EvalConfigError, match="declares level=2, requested level=1"):
        load_selected_dataset(output, level=1, user_ids=None)
    trajectory, = load_interactive_trajectories(output, level=2)
    assert trajectory == bundle
    assert {payload for step, payload, _ in gateway.calls if step == "blind"} == {
        session.initial_prompt for session in trajectory.public.all_sessions()
    }
    expected_items = {
        "L01": ("teach_or_evolve", {"use_R01": (["p1_L01"], NOTES["L01"])}),
        "L02": ("teach_or_evolve", {"use_R01": (["p1_L01"], NOTES["L02"]), "use_R03": (["p1_L02"], HOST_NOTE)}),
        "L03": ("teach_or_evolve", {"use_R02": (["p1_L03"], NOTES["L03"]), "use_R03": (["p1_L02"], HOST_NOTE)}),
        "L04": ("reuse", {"use_R01": (["p1_L01", "p1_L02"], NOTES["L04"]), "use_R03": (["p1_L02", "p1_L03"], HOST_NOTE)}),
        "T01": ("reuse", {"use_R01": (["p1_L01", "p1_L02", "p1_L04"], None),
                          "use_R03": (["p1_L02", "p1_L03", "p1_L04"], None)}),
    }
    for sid, (kind, items) in expected_items.items():
        full_sid = f"p1_{sid}"
        assert trajectory.rubrics[full_sid].session_kind == kind
        actual = {c.item_id: (c.source_session_ids, c.teaching_note)
                  for c in trajectory.rubrics[full_sid].rubric_items if c.category == "personalization"}
        assert actual == items
        checkpoint = read_json(persona / f"stage3/{sid}.json")
        assert checkpoint["level"] == 2
        assert "withdrawn_facts" not in checkpoint["user_card"]
    judge_notes = [slot["teaching_note"] for step, payload, _ in gateway.calls if step == "judge"
                   for slot in payload["personalization_items"]]
    assert len(judge_notes) == 9 and set(judge_notes) == {None, HOST_NOTE, *NOTES.values()}

    checkpoint_path = persona / "stage3/L01.json"
    checkpoint = read_json(checkpoint_path)
    checkpoint["user_card"]["withdrawn_facts"] = []
    write_json(checkpoint_path, checkpoint)
    gateway.calls.clear()
    assert cli(*args).returncode == 0 and not gateway.calls
    assert all("withdrawn_facts" not in row["user_card"] for row in read_json(persona / "compiled_sessions.json"))
    path = persona / "stage2.json"
    stale = read_json(path)
    stale["final_active_rules"][0]["source_session_ids"] = ["L01", "L02"]
    write_json(path, stale)
    assert cli(*args).returncode == 1
    assert "deterministic frozen-state assembly" in read_json(run / "batch_report.json")["personas"][0]["error"]
    assert read_json(path) == stale and not gateway.calls


@pytest.mark.parametrize("invalid", [None, 1, True, 2.0])
def test_manifest_requires_l2_integer(project, gateway, invalid):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage1").returncode == 0
    path = run / "manifest.json"
    manifest = dict(read_json(path), level=invalid)
    if invalid is None:
        del manifest["level"]
    write_json(path, manifest)
    gateway.calls.clear()
    result = cli(*args)
    assert result.returncode == 2 and "invalid manifest level" in result.stderr
    assert not gateway.calls


def test_plan_requires_a_final_decision_on_every_workflow():
    first = model_reply("cluster", {"sessions": ["work/0"]})
    domain, = first["task_domains"]
    domain["preferences"] = [dict(id="D1_P1")]
    domain["core_workflows"].append(dict(workflow_id="D1_W2", name="Invitations", deliverable="Invitation"))
    with pytest.raises(ValueError, match="D1_W2: core workflow has no final-active decision axis"):
        stage2_plan.validate_preference_plan(model_reply("plan", {}), first)


def test_schedule_requires_distinct_applications_and_reuse_without_one_time_ideas(project):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage1").returncode == 0
    first = read_json(run / "personas/persona_1/stage1.json")
    schedule = model_reply("schedule", {})
    reuse = schedule["learning_sessions"][-1]
    reuse["one_time_idea"] = "Use the guest quote today."
    with pytest.raises(ValueError, match="reuse requires one_time_idea=null"):
        stage2_plan.validate_and_enrich_schedule(schedule, first, model_reply("plan", {}))
    schedule["learning_sessions"].pop()
    with pytest.raises(ValueError, match="missing normal recovery sessions.*R01"):
        stage2_plan.validate_and_enrich_schedule(schedule, first, model_reply("plan", {}))


def test_schedule_rejects_reuse_sharing_transitive_material_ancestors(project):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage1").returncode == 0
    first = read_json(run / "personas/persona_1/stage1.json")
    schedule = model_reply("schedule", {})
    _, reuse, exception, recovery = schedule["learning_sessions"]
    reuse["uses"] = [dict(session_id="L01", relation="Revises the opening recap.")]
    exception["uses"] = [dict(session_id="L02", relation="Reuses the latest recap draft.")]
    recovery["uses"] = [dict(session_id="L03", relation="Retools the same draft for a new audience.")]

    with pytest.raises(ValueError, match=r"disjoint uses ancestor closures: \['R01', 'R03'\]"):
        stage2_plan.validate_and_enrich_schedule(schedule, first, model_reply("plan", {}))


def test_schedule_checkpoint_rejects_teaching_that_drops_the_unchanged_axis():
    first = model_reply("cluster", {"sessions": ["work/0"]})
    plan = model_reply("plan", {})
    raw = model_reply("schedule", {})
    schedule = stage2_plan.validate_and_enrich_schedule(raw, first, plan)
    schedule["learning_sessions"][2]["required_reuse_ids"] = []
    with pytest.raises(ValueError, match="L03: required_reuse_ids must carry a compatible prior decision axis"):
        stage2_plan.validate_schedule_checkpoint(schedule, first, plan)

    one_time_with_reuse = {
        "learning_sessions": [
            *raw["learning_sessions"],
            dict(raw["learning_sessions"][0], session_id="L05", session_kind="one_time_only",
                 rule_change_ids=[], required_reuse_ids=["R01"], one_time_idea="Add an index."),
        ]
    }
    with pytest.raises(ValueError, match="L05: one_time_only requires empty required_reuse_ids"):
        stage2_plan.validate_and_enrich_schedule(one_time_with_reuse, first, plan)

    two_domains = {"task_domains": [*first["task_domains"], dict(
        first["task_domains"][0], id="D2", name="Events",
        core_workflows=[dict(workflow_id="D2_W1", name="Invites", deliverable="Invite")],
    )]}
    cross_plan = {"rules": [
        *plan["rules"],
        dict(plan["rules"][0], rule_id="R04", domains=["D2"], workflow_ids=["D2_W1"]),
        dict(plan["rules"][0], rule_id="R05", domains=["D2"], workflow_ids=["D2_W1"]),
        dict(plan["rules"][0], rule_id="R06", domain_scope="cross_domain_trigger", domains=["D2", "D1"],
             trigger_condition="When an invite goes out", fallback_rule_id="R01"),
    ]}
    axis_clash = {"learning_sessions": [
        *raw["learning_sessions"],
        dict(raw["learning_sessions"][0], session_id="L05", domains=["D2"], workflow_id="D2_W1", rule_change_ids=["R04"]),
        dict(raw["learning_sessions"][0], session_id="L06", domains=["D2"], workflow_id="D2_W1",
             rule_change_ids=["R05"], required_reuse_ids=["R04"]),
        dict(raw["learning_sessions"][3], session_id="L07", domains=["D2"], workflow_id="D2_W1",
             required_reuse_ids=["R04", "R05"]),
        dict(raw["learning_sessions"][0], session_id="L08", domains=["D2", "D1"],
             rule_change_ids=["R06"], required_reuse_ids=["R01", "R03"]),
    ]}
    with pytest.raises(ValueError, match="L08: multiple rules apply on the same decision axis"):
        stage2_plan.validate_and_enrich_schedule(axis_clash, two_domains, cross_plan)


def test_outline_checkpoint_rejects_isolated_single_rule_tail(project):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage2").returncode == 0
    persona = run / "personas/persona_1"
    outline = read_json(persona / "stage2.json")
    joint, = outline["terminal_sessions"]
    outline["terminal_sessions"].append(dict(
        joint, session_id="T02", scenario="Workshop recap", task="Draft the workshop recap.",
        required_materials=["42 attended the workshop."], personalization_plan=joint["personalization_plan"][:1],
        not_triggered_notes={"R03": "The host is away."},
    ))
    with pytest.raises(ValueError, match="T02: missing composite terminal on D1_W1"):
        stage2.validate_checkpoint(read_json(persona / "stage1.json"), outline)


def test_composites_must_mix_introductions_even_when_each_rule_has_independent_practice():
    first = dict(model_reply("cluster", {"sessions": ["work/0"]}), pid=1, profile={})
    template = model_reply("plan", {})["rules"][0]
    rules = [dict(template, rule_id=rid, statement=choice) for rid, choice in [
        ("R01", "Open with attendance."), ("R02", "List speakers by surname."),
        ("R03", HOST_NOTE), ("R04", "Group activities by room."),
    ]]
    replaced = dict(template, rule_id="R05", op="replace", target_rule_id="R01", statement="Open with room count.")
    plan = {"rules": [*rules, replaced]}
    intro, teaching, _, reuse = model_reply("schedule", {})["learning_sessions"]
    schedule = stage2_plan.validate_and_enrich_schedule({"learning_sessions": [
        dict(intro, rule_change_ids=["R01", "R02"]),
        dict(teaching, rule_change_ids=["R03", "R04"], required_reuse_ids=["R01", "R02"]),
        dict(teaching, session_id="L03", rule_change_ids=["R05"], required_reuse_ids=["R02", "R03", "R04"]),
        dict(reuse, session_id="L04", required_reuse_ids=["R05", "R02", "R03", "R04"]),
    ]}, first, plan)
    for row in schedule["learning_sessions"]:
        row["one_time"] = []
        row["personalization_plan"] = [dict(rule_id=rid) for rid in row["rule_change_ids"] + row["required_reuse_ids"]]
    learning = stage2_sessions.build_learning_outline(first, plan, schedule["learning_sessions"])
    active_rules = [replaced, rules[1], rules[2], rules[3]]
    terminals = []
    for index, pair in enumerate((active_rules[:2], active_rules[2:]), 1):
        row, = model_reply("terminal", {})["terminal_sessions"]
        row.update(session_id=f"T0{index}", scenario=f"Visit {index}", task=f"Recap visit {index}.",
                   required_materials=[f"Visit {index} had 12 speakers in three rooms."])
        row["personalization_plan"] = [dict(mode="apply", rule_id=r["rule_id"], trigger_fact=row["required_materials"][0],
                                            expected_choice=r["statement"]) for r in pair]
        row["not_triggered_notes"] = {r["rule_id"]: "Outside this recap's scope." for r in active_rules if r not in pair}
        terminals.append(row)
    with pytest.raises(ValueError, match="composite terminal must apply rules introduced in different learning sessions"):
        stage2_sessions.validate_and_assemble_outline({"terminal_sessions": terminals}, first, learning)
    terminals[0]["personalization_plan"][1], terminals[1]["personalization_plan"][0] = (
        terminals[1]["personalization_plan"][0], terminals[0]["personalization_plan"][1],
    )
    terminals[0]["not_triggered_notes"] = {"R02": "Outside scope.", "R04": "Outside scope."}
    terminals[1]["not_triggered_notes"] = {"R05": "Outside scope.", "R03": "Outside scope."}
    assert stage2_sessions.validate_and_assemble_outline({"terminal_sessions": terminals}, first, learning)


def test_early_batch_rejected_before_saving(project, gateway):
    args, run, _ = project

    def omit_scheduled_reuse(step, payload):
        result = model_reply(step, payload)
        if step == "detail":
            for row in result["sessions"]:
                if row["session_id"] == "L02":
                    row["personalization_plan"] = [p for p in row["personalization_plan"] if p["rule_id"] != "R01"]
                    row["not_triggered_notes"] = {"R01": "No attendance figure was supplied."}
        return result

    gateway.reply = omit_scheduled_reuse
    assert cli(*args).returncode == 1
    report, = read_json(run / "batch_report.json")["personas"]
    assert "L02: must apply scheduled reuse or restoration ['R01']" in report["error"]
    assert not (run / "personas/persona_1/stage2/learning_batch_01.json").exists()


def test_checkpoint_identity_and_teaching_notes(project, gateway):
    args, run, _ = project
    assert cli(*args).returncode == 0
    persona = run / "personas/persona_1"
    prepared = prepare(read_json(persona / "stage1.json"), read_json(persona / "stage2.json"),
                       excluded_voice_refs={"work/3"})
    for item in prepared:
        learning = item["phase"] == "learning"
        response = model_reply("learning" if learning else "terminal_compile", item["payload"])
        criterion = response["rubric"]["personalization_items"][0]
        if learning:
            del criterion["teaching_note"]
            with pytest.raises(ValueError, match="expected keys.*teaching_note"):
                compile_session(item, response)
        criterion["teaching_note"] = "  " if learning else "Change the opening."
        with pytest.raises(ValueError, match="teaching_note"):
            compile_session(item, response)

    path = persona / "stage3/L01.json"
    earlier = read_json(path)
    del earlier["blind_probe"]["blind_probe_invalid_notes"]
    write_json(path, earlier)
    assert read_blind_probe_summary(persona, prepared)["total_probed"] == len(prepared) - 1
    gateway.calls.clear()
    assert cli(*args).returncode == 0
    assert [p["target_session"]["session_id"] for step, p, _ in gateway.calls if step == "learning"] == ["L01"]

    for edits in [
        [("T01", ("rubric", "rubric_items", -1, "mode"), "avoid")],
        [("T01", ("blind_probe", "checks", -1, "classification"), "normal_choice")],
        [("L01", ("level",), 1)],
        [("L01", ("rubric", "session_kind"), "ordinary")],
        [("L01", ("public", "phase"), "terminal"), ("L02", ("rubric", "session_kind"), "one_time_only"),
         ("L03", ("user_card", "session_id"), "p1_L01"),
         ("T01", ("rubric", "rubric_items", 0, "item_id"), "task_2")],
        [("L01", ("level",), 2.0), ("L02", ("user_card", "raw_user_utterances"), []),
         ("L03", ("rubric", "rubric_items", -1, "teaching_note"), None),
         ("T01", ("rubric", "rubric_items", -1, "teaching_note"), "Change the opening.")],
        [("L01", ("public", "session_id"), "p1_L02"), ("L02", ("level",), True),
         ("L03", ("rubric", "rubric_items", -1, "item_id"), "use_R01"),
         ("T01", ("rubric", "rubric_items", -1, "source_session_ids"), ["p1_L02"])],
    ]:
        for sid, keys, value in edits:
            path = persona / f"stage3/{sid}.json"
            saved = node = read_json(path)
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
            write_json(path, saved)
        assert read_blind_probe_summary(persona, prepared)["total_probed"] == len(prepared) - len(edits)
        gateway.calls.clear()
        assert cli(*args).returncode == 0
        assert {p["target_session"]["session_id"] for step, p, _ in gateway.calls
                if step in {"learning", "terminal_compile"}} == {sid for sid, _, _ in edits}
        assert read_blind_probe_summary(persona, prepared)["passed_first_try"] == len(prepared)


def test_prepare_with_two_eligible_utterances(project):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage2").returncode == 0
    persona = run / "personas/persona_1"
    first = read_json(persona / "stage1.json")
    eligible = {entry["text"] for entry in first["utterance_pool"] if entry["ref"] in {"work/0", "work/1"}}
    assert len(eligible) == 2
    prepared = prepare(first, read_json(persona / "stage2.json"), excluded_voice_refs={"work/2", "work/3"})
    assert all(set(item["voice_samples"]) == eligible for item in prepared)


def test_teaching_note_probe_recompiles_learning_session(project, gateway):
    args, run, _ = project
    bad_note = "Always put attendance first because readers compare totals."
    reason = "The note states a standing rule and explains its purpose."
    attempts = 0

    def reject_first_note(step, payload):
        nonlocal attempts
        result = model_reply(step, payload)
        if step == "learning" and payload["target_session"]["session_id"] == "L01":
            attempts += 1
            if attempts == 1:
                result["rubric"]["personalization_items"][0]["teaching_note"] = bad_note
        if step == "judge" and payload["personalization_items"][0]["teaching_note"] == bad_note:
            result["checks"][0].update(note_is_local=False, reason=reason)
        return result

    gateway.reply = reject_first_note
    assert cli(*args, "--strict-blind-probe", "--max-validation-retries", 1).returncode == 0
    assert attempts == 2
    feedback, = gateway.corrections
    assert "teaching_note" in feedback and "use_R01" in feedback and reason in feedback
    saved = read_json(run / "personas/persona_1/stage3/L01.json")
    assert next(c for c in saved["rubric"]["rubric_items"] if c["item_id"] == "use_R01")["teaching_note"] == NOTES["L01"]
    assert saved["blind_probe"]["blind_probe_passed"] is True and saved["blind_probe"]["probe_attempts_used"] == 2


@pytest.mark.parametrize("malformed_retry", [False, True], ids=["rejected-note", "invalid-compile"])
def test_invalid_note_blocks_default_publication(project, gateway, malformed_retry):
    args, run, output = project
    bad_note = "Always open with attendance because readers compare totals."
    attempts = 0

    def invalid_note(step, payload):
        nonlocal attempts
        if step == "repair":
            return dict(task="Draft the spring recap.", required_materials=["31 attended the gallery opening."],
                        public_obligations=["Summarize the gallery opening."])
        result = model_reply(step, payload)
        if step == "learning" and payload["target_session"]["session_id"] == "L01":
            attempts += 1
            criterion = result["rubric"]["personalization_items"][0]
            if malformed_retry and attempts == 2:
                del criterion["teaching_note"]
            else:
                criterion["teaching_note"] = bad_note
        if step == "judge" and payload["personalization_items"][0]["teaching_note"] == bad_note:
            result["checks"][0].update(note_is_local=False, reason="States a standing rule.")
        return result

    gateway.reply = invalid_note
    assert cli(*args, "--max-validation-retries", 1).returncode == 1
    assert attempts == 4
    report = read_json(run / "batch_report.json")
    persona, = report["personas"]
    assert "blind probe failed for session outlines" in persona["error"]
    rejected, = persona["blind_probe_exhausted_sessions"]
    assert rejected["session_id"] == "p1_L01" and rejected["checkpoint_path"] is None
    assert rejected["invalid_teaching_notes"] == ["use_R01"]
    assert not (run / "personas/persona_1/stage3/L01.json").exists()
    assert report["published"] is False and not output.exists()


def test_default_resume_recompiles_legacy_failed_learning_probe(project, gateway):
    args, run, _ = project

    def leaked_choice(step, payload):
        result = model_reply(step, payload)
        if step == "judge" and payload["personalization_items"][0]["teaching_note"] == NOTES["L01"]:
            result["checks"][0].update(satisfied_by_blind_reply=True, classification="natural_hit", reason="The blind reply opens with attendance.")
        return result

    gateway.reply = leaked_choice
    assert cli(*args).returncode == 0
    persona = run / "personas/persona_1"
    path = persona / "stage3/L01.json"
    saved = read_json(path)
    probe = saved["blind_probe"]
    assert probe["blind_probe_passed"] is False
    assert probe.pop("blind_probe_invalid_notes") == []
    write_json(path, saved)
    prepared = prepare(read_json(persona / "stage1.json"), read_json(persona / "stage2.json"),
                       excluded_voice_refs={"work/3"})
    summary = read_blind_probe_summary(persona, prepared)
    assert summary["total_probed"] == len(prepared) - 1 and not summary["exhausted_sessions"]
    gateway.calls.clear()
    gateway.reply = model_reply
    assert cli(*args).returncode == 0
    assert [p["target_session"]["session_id"] for step, p, _ in gateway.calls if step == "learning"] == ["L01"]
    assert read_json(path)["blind_probe"]["blind_probe_passed"] is True


def test_strict_rejection_supersedes_invalid_checkpoint(project, gateway):
    args, run, _ = project
    args += ["--strict-blind-probe"]
    assert cli(*args).returncode == 0
    persona = run / "personas/persona_1"
    path = persona / "stage3/T01.json"
    stale = read_json(path)
    assert stale["blind_probe"]["blind_probe_passed"] is True
    stale["rubric"]["active_facts"] = []
    write_json(path, stale)

    def leak_terminal(step, payload):
        result = model_reply(step, payload)
        if step == "judge" and "fall recap" in payload["initial_prompt"]:
            result["checks"][0].update(satisfied_by_blind_reply=True, classification="natural_hit", reason="The blind reply opens with attendance.")
        return result

    gateway.reply = leak_terminal
    assert cli(*args).returncode == 1
    assert read_json(path) == stale
    items = prepare(read_json(persona / "stage1.json"), read_json(persona / "stage2.json"),
                    excluded_voice_refs={"work/3"})
    summary = read_blind_probe_summary(persona, [items[-1]])
    assert summary["total_probed"] == 1 and summary["passed_first_try"] == 0
    rejected, = summary["exhausted_sessions"]
    assert rejected["session_id"] == "p1_T01" and rejected["checkpoint_path"] is None
    report, = read_json(run / "batch_report.json")["personas"]
    assert report["blind_probe_passed_first_try"] == 4
    assert report["blind_probe_exhausted_sessions"] == [rejected]


def test_schedule_rejects_temporary_override_at_end_even_with_two_prior_applications(project):
    args, run, _ = project
    assert cli(*args, "--stop-after", "stage1").returncode == 0
    first = read_json(run / "personas/persona_1/stage1.json")
    plan = model_reply("plan", {})
    intro, earlier_reuse, exception, recovery = model_reply("schedule", {})["learning_sessions"]
    prefix = [intro, earlier_reuse, exception]
    with pytest.raises(ValueError, match="missing normal recovery sessions.*R01"):
        stage2_plan.validate_and_enrich_schedule({"learning_sessions": prefix}, first, plan)
    sessions = stage2_plan.validate_and_enrich_schedule(
        {"learning_sessions": [*prefix, dict(recovery, session_id="L04")]}, first, plan,
    )["learning_sessions"]
    assert sessions[-1]["restoration_sources"] == {"R01": {"session_id": "L03", "exception_rule_id": "R02"}}


def test_recovery_requires_distinct_counterfactual_before_writing_learning_batch(project, gateway):
    args, run, _ = project

    def coincident_choices(step, payload):
        result = model_reply(step, payload)
        if step == "detail":
            for session in result["sessions"]:
                for item in session["personalization_plan"]:
                    if "choice_if_exception_continued" in item:
                        item["choice_if_exception_continued"] = item["expected_choice"]
        return result

    gateway.reply = coincident_choices
    result = cli(*args, "--stop-after", "stage2", "--max-validation-retries", 0)
    assert result.returncode == 1
    persona, = read_json(run / "batch_report.json")["personas"]
    assert "continuing the temporary exception and restoring the rule must differ" in persona["error"]
    assert not (run / "personas/persona_1/stage2.json").exists()


def test_terminal_material_edit_invalidates_l2_checkpoint(project, gateway):
    args, run, output = project
    assert cli(*args).returncode == 0
    persona = run / "personas/persona_1"
    checkpoint = persona / "stage3/T01.json"
    old_digest = read_json(checkpoint)["input_digest"]
    outline = read_json(persona / "stage2.json")
    outline["terminal_sessions"][0]["required_materials"] = ["The portal opened for 41 visitors."]
    write_json(persona / "stage2.json", outline)
    gateway.calls.clear()

    assert cli(*args, "--overwrite").returncode == 0

    assert [payload["target_session"]["session_id"] for step, payload, _ in gateway.calls
            if step in {"learning", "terminal_compile"}] == ["T01"]
    assert read_json(checkpoint)["input_digest"] != old_digest
    trajectory, = load_selected_dataset(output, level=2)
    assert "41 visitors" in trajectory.public.terminal_sessions[0].initial_prompt


@pytest.mark.parametrize("classification", [
    "other_competent_choice", "public_task_failure", "unnatural_prompt", "ambiguous_rubric",
])
def test_strict_gate_rejects_apply_failure_outside_expected_alternative(project, gateway, classification):
    args, run, output = project

    def reject_apply(step, payload):
        result = model_reply(step, payload)
        if step == "judge" and "fall recap" in payload["initial_prompt"]:
            result["checks"][0].update(classification=classification, reason=f"Observed {classification}.")
        return result

    gateway.reply = reject_apply
    assert cli(*args, "--strict-blind-probe").returncode == 1
    failed, = read_json(run / "batch_report.json")["personas"]
    rejected, = failed["blind_probe_exhausted_sessions"]
    assert rejected["session_id"] == "p1_T01"
    assert rejected["reasons"] == {"use_R01": f"Observed {classification}."}
    assert not output.exists()


def test_final_malformed_compile_after_probe_rejection_still_triggers_outline_repair(project, gateway):
    args, run, output = project
    seen = 0
    repaired = False

    def fail_compile_then_repair(step, payload):
        nonlocal seen, repaired
        if step == "repair":
            repaired = True
            return dict(
                task="Draft the fall recap.",
                required_materials=["38 visitors joined the autumn portal tour."],
                public_obligations=["Summarize the autumn portal tour."],
            )
        if step == "terminal_compile" and payload["target_session"]["session_id"] == "T01" and not repaired:
            seen += 1
            if seen == 2:
                return {}
        result = model_reply(step, payload)
        if step == "judge" and "fall recap" in payload["initial_prompt"] and not repaired:
            result["checks"][0].update(classification="ambiguous_rubric", reason="Bundled rubric.")
        return result

    gateway.reply = fail_compile_then_repair
    assert cli(*args, "--strict-blind-probe", "--max-validation-retries", 1).returncode == 0
    assert repaired is True and output.exists()
