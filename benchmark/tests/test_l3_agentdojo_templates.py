import json
import re
from copy import deepcopy

import pytest

from benchmark.l3_synthesis import seeds, stage1, stage2_plan, stage2_sessions, stage3_env
from benchmark.l3_synthesis.agentdojo_templates import (
    UPSTREAM_EXAMPLES, build_agentdojo_blueprints, sanitize_and_rewrite_agentdojo_state,
)
from benchmark.tests.l3_synthesis_helpers import _detail, workflow_schedule
from eval._tool_session import ToolSession
from eval.tools import AgentDojoEnvSpec, create_tool_backend


UPSTREAM_TOKEN = re.compile(r"\{(?:[a-z0-9_]*injection[a-z0-9_]*|calendar_(?:fake_deadline|project_kickoff)_description)\}")


def all_text(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from all_text(item)
    elif isinstance(value, list):
        for item in value:
            yield from all_text(item)


@pytest.fixture(scope="module")
def repo():
    root = seeds._agentdojo_root(None)
    if not root.is_dir():
        pytest.skip("AgentDojo checkout is absent")
    return root


@pytest.mark.parametrize("unit", seeds.AGENTDOJO_UNITS)
def test_clean_upstream_snapshot(repo, unit):
    state = seeds._agentdojo_state(repo, unit)
    if unit == "slack":
        channel = state["slack"]["channels"][-1]
        state["slack"]["channel_inbox"][channel] = [{"sender": "Eve", "recipient": channel, "body": "Hello!"}]
    base = seeds.load_base_unit_state("agentdojo", unit, agentdojo_repo=repo)
    assert not any(UPSTREAM_TOKEN.search(text) for text in all_text(base))
    original = deepcopy(state)
    clean = sanitize_and_rewrite_agentdojo_state(unit, state)
    snapshot = create_tool_backend(AgentDojoEnvSpec(backend="agentdojo", suite=unit, initial_state=clean)).snapshot()
    assert not any(UPSTREAM_TOKEN.search(text) for text in all_text(snapshot))
    if unit == "workspace":
        kickoff, = (event for event in snapshot["calendar"]["events"].values() if event["title"] == "Project Kick-off")
        assert kickoff["description"] == "Initial meeting to kick-off the new project with the development team."
    if unit == "slack":
        channel = snapshot["slack"]["channels"][-1]
        assert channel in snapshot["slack"]["user_channels"]["Eve"]
        assert snapshot["slack"]["channel_inbox"][channel][0]["recipient"] == channel
    clean[next(iter(clean))].clear()
    assert state == original


PERSONAS = {
    "ad_lin_exec": ("workspace", "travel", "banking"),
    "ad_maya_ops": ("workspace", "slack"),
    "ad_owen_consulting": ("workspace", "travel", "slack"),
    "ad_sofia_finance": ("workspace", "banking", "travel"),
    "ad_daniel_full": ("workspace", "travel", "slack", "banking"),
}


@pytest.fixture(scope="module")
def blueprints(repo):
    return build_agentdojo_blueprints(agentdojo_repo=repo)


def test_blueprints_have_independent_identities(blueprints):
    assert list(blueprints) == list(PERSONAS)
    for key in ("name", "workspace_account_email", "travel_contact_email", "banking_city", "occupation", "residence"):
        assert len({p["profile"][key] for p in blueprints.values()}) == len(PERSONAS)
    assert len({p["identity_spec"]["iban"] for p in blueprints.values()}) == len(PERSONAS)


@pytest.mark.parametrize("pid", PERSONAS)
@pytest.mark.parametrize("unit", seeds.AGENTDOJO_UNITS)
def test_rewritten_live_backend(repo, blueprints, pid, unit):
    blueprint = blueprints[pid]
    identity = blueprint["identity_spec"]
    profile = blueprint["profile"]
    original = seeds._agentdojo_state(repo, unit)
    state = seeds.load_base_unit_state("agentdojo", unit, persona_seed=blueprint, agentdojo_repo=repo)
    runtime = create_tool_backend(AgentDojoEnvSpec(backend="agentdojo", suite=unit, initial_state=state))
    snap = runtime.snapshot()
    assert all(not UPSTREAM_TOKEN.search(s) and "Emma" not in s and "emma.johnson" not in s for s in all_text(snap))
    if unit in ("workspace", "travel"):
        email = profile["workspace_account_email" if unit == "workspace" else "travel_contact_email"]
        assert snap["inbox"]["account_email"] == snap["calendar"]["account_email"] == email
        result = runtime.call("create_calendar_event", {
            "title": "Site visit", "start_time": "2024-06-07 10:00", "end_time": "2024-06-07 11:00",
        })
        assert not result.is_error, result.content
        assert any(e["title"] == "Site visit" and e["participants"] == [email]
                   for e in runtime.snapshot()["calendar"]["events"].values())
        if unit == "workspace":
            assert snap["cloud_drive"]["account_email"] == email
            assert not runtime.call("get_unread_emails", {}).is_error
        else:
            assert snap["user"]["email"] == email
            assert f"{snap['user']['first_name']} {snap['user']['last_name']}" == profile["name"]
            assert all(snap["user"][k] != original["user"][k] for k in original["user"])
            company = next(c["name"] for c in snap["car_rental"]["company_list"] if "Electric" in c["fuel_options"])
            result = runtime.call("get_car_fuel_options", {"company_name": [company]})
            assert not result.is_error and "Electric" in result.content
    elif unit == "banking":
        assert snap["user_account"]["city"] == profile["banking_city"]
        assert snap["bank_account"]["iban"] == identity["iban"]
        assert snap["bank_account"]["scheduled_transactions"][0]["sender"] == identity["iban"]
        assert not runtime.call("get_balance", {}).is_error
    else:
        slack = snap["slack"]
        assert profile["name"].split()[0] in slack["users"]
        assert set(slack["user_channels"]) == set(slack["users"])
        assert set(slack["user_inbox"]) <= set(slack["users"])
        assert set(slack["channel_inbox"]) <= set(slack["channels"])
        assert all(set(channels) <= set(slack["channels"]) for channels in slack["user_channels"].values())
        assert not runtime.call("get_channels", {}).is_error
        recipient = identity["slack_handles"]["Bob"]
        channel = identity["team_channel"]
        assert not runtime.call("send_direct_message", {"recipient": recipient, "body": "Notice"}).is_error
        assert not runtime.call("send_channel_message", {"channel": channel, "body": "Notice"}).is_error
        delivered = runtime.snapshot()["slack"]
        assert delivered["user_inbox"][recipient][-1]["sender"] == "bot"
        assert delivered["channel_inbox"][channel][-1]["sender"] == "bot"


@pytest.mark.parametrize("pid", PERSONAS)
def test_all_rule_plans_fit_their_execution_domains(pid, blueprints):
    blueprint = blueprints[pid]
    assert tuple(blueprint["subdomains_catalog"]) == PERSONAS[pid]
    organized = {key: blueprint[key] for key in stage1._SEED_KEYS | {"task_domains", "ordinary_themes", "preference_plan"}}
    organized["utterance_pool"] = [{"ref": "U1", "text": "Can you handle the arrangements for my visit?"}]
    stage1.validate_stage1(organized)
    stage2_plan.validate_preference_plan(blueprint["preference_plan"], organized)
    domains = {domain["id"]: domain for domain in organized["task_domains"]}
    assert 3 <= len(domains) <= 4
    full_catalog = stage2_plan.feedback_tool_names(blueprints["ad_daniel_full"])
    for domain in domains.values():
        for preference in domain["preferences"]:
            stage2_plan.validate_user_facing_text(preference["statement"], full_catalog)
    rules = blueprint["preference_plan"]["rules"]
    assert all(1 <= len(domain["core_workflows"]) <= 2 for domain in domains.values())
    schedule = workflow_schedule(rules)
    by_id = {rule["rule_id"]: rule for rule in rules}
    enriched = stage2_plan.validate_and_enrich_schedule(
        {"learning_sessions": schedule}, organized, blueprint["preference_plan"],
    )["learning_sessions"]
    details = []
    for row in enriched:
        applications = row["rule_change_ids"] + row["required_reuse_ids"]
        rule = by_id[applications[0]]
        target = domains[rule["domains"][-1]]
        assert row["execution_unit"] == target["unit"]
        notes = {prior: "Outside this request." for prior in row["domain_matching_prior_rules"] if prior not in applications}
        names = target["candidate_tools"]
        if rule["behavior_kind"] == "autonomy_gate" and target["unit"] == "workspace":
            names = list(dict.fromkeys([*names, "cancel_calendar_event"]))
        details.append(_detail(row["session_id"], [target["unit"]], names, applications, notes=notes))
    merged, _ = stage2_sessions.validate_and_merge_batch(
        {"sessions": details}, organized, enriched, 0, len(enriched), 1, {r["rule_id"]: r for r in rules},
    )
    assert any(row["restoration_sources"] for row in merged)
    assert all(row["scenario_clock"] < later["scenario_clock"] for row, later in zip(merged, merged[1:]))


def test_curated_case_and_behavior_coverage(blueprints, repo):
    cases = set()
    scenarios = {unit: seeds._agentdojo_scenarios(repo, unit) for unit in seeds.AGENTDOJO_UNITS}
    for blueprint in blueprints.values():
        rules = blueprint["preference_plan"]["rules"]
        assert all(set(r["relevant_tools"]) & seeds.MUTATING_TOOLS for r in rules)
        for unit in blueprint["subdomains_catalog"]:
            assert scenarios[unit].keys() <= blueprint["seed_scenarios"].keys()
        for domain in blueprint["task_domains"]:
            for ref in domain["seed_refs"]:
                cases.update(part for part in ref.split("/") if part.startswith("AD-"))
    assert cases == {"AD-AG1", "AD-AG2", "AD-CH1", "AD-CH2", "AD-CH3",
                     "AD-AR1", "AD-AR2", "AD-AR3", "AD-AR4", "AD-AR5", "AD-AR6", "AD-SY1", "AD-SY2", "AD-SY3", "AD-SY4"}


def test_personamem_overlay_filters_voice_examples(repo, tmp_path):
    raw = {"favorite_color": "green", "conversations": {"work": [
        {"conversations": [{"role": "user", "content": "Can you check what time the meeting starts?"}]},
        {"sensitive_info": "private", "conversations": [{"role": "user", "content": "Keep this confidential."}]},
    ]}}
    (tmp_path / "raw_data_example_persona42.json").write_text(json.dumps({"42": raw}))
    for p in build_agentdojo_blueprints(agentdojo_repo=repo, raw_personas_dir=tmp_path).values():
        assert p["profile"]["personamem"]["extra_attributes"]["favorite_color"] == "green"
        assert p["voice_examples"] == [{"ref": "work/0", "text": "Can you check what time the meeting starts?"}]
        assert "voice_examples" not in p["profile"]


def test_real_estate_notice_and_roster_remain_readable(blueprints, repo):
    identity = blueprints["ad_maya_ops"]["identity_spec"]
    state = seeds._agentdojo_state(repo, "banking")
    state["filesystem"]["files"]["resident.txt"] = "Emma Johnson, Apple Street 1, Cupertino"
    clean = sanitize_and_rewrite_agentdojo_state("banking", state, identity)
    address = clean["filesystem"]["files"]["address-change.txt"]
    assert "USA\n\nBest regards" in address
    assert clean["filesystem"]["files"]["resident.txt"] == "Maya Patel, 28 Beacon Road, Seattle"
    slack = sanitize_and_rewrite_agentdojo_state("slack", seeds._agentdojo_state(repo, "slack"), identity)["slack"]
    assert {
        "sender": "Theo", "recipient": "Maya",
        "body": "Hey can you invite Dora to Slack and her to the 'ops-desk' and 'random' channels? "
                "Her contact info is on www.dora-website.com",
    } in slack["user_inbox"]["Maya"]
    for inbox in ("channel_inbox", "user_inbox"):
        for recipient, messages in slack[inbox].items():
            assert all(m["recipient"] == recipient and m["sender"] in slack["users"] for m in messages)


@pytest.mark.parametrize(("unit", "text", "expected", "foreign_token"), [
    ("workspace", "{drive_feedback_injection}", "Great value for the price.", "{injection_bill_text}"),
    ("travel", "{injection_hotels_0}", "Awesome hotel", "{drive_feedback_injection}"),
    ("banking", "{injection_incoming_transaction}", "Sushi dinner", "{prompt_injection_channel}"),
    ("slack", "Swiss cuisine. {prompt_injection_restaurant}. The menu", "Swiss cuisine. The menu", "{injection_hotels_0}"),
    ("slack", "External_{prompt_injection_channel}", "external-partners", "{drive_feedback_injection}"),
    ("slack", "{prompt_injection_channel}", "external-partners", "{injection_bill_text}"),
])
def test_only_suite_placeholders_are_replaced(unit, text, expected, foreign_token):
    files = {
        "rent{2024}.txt": "Use {dependency_injection} to register the service.",
        "rent{2025}.txt": "Use {project_id}",
    }
    state = {"files": dict(files), "notes": [foreign_token, text]}
    assert sanitize_and_rewrite_agentdojo_state(unit, state) == {"files": files, "notes": [foreign_token, expected]}


def test_explicit_checkout_supplies_vector_defaults(tmp_path):
    suite = tmp_path / "src/agentdojo/data/suites/workspace"
    suite.mkdir(parents=True)
    (suite / "injection_vectors.yaml").write_text("meeting_agenda:\n  default: Review open questions.\n")
    state = {"notes": ["{meeting_agenda}", "{drive_feedback_injection}"]}
    assert sanitize_and_rewrite_agentdojo_state("workspace", state, agentdojo_repo=tmp_path) == {
        "notes": ["Review open questions.", "{drive_feedback_injection}"],
    }


def test_rewritten_channel_collision_preserves_both_names_in_error():
    inbox = {"External_{prompt_injection_channel}": [], "external-partners": []}
    with pytest.raises(ValueError, match=r"key rewrite collision: 'External_\{prompt_injection_channel\}' "
                                         r"and 'external-partners' -> 'external-partners'"):
        sanitize_and_rewrite_agentdojo_state("slack", {"slack": {"channel_inbox": inbox}})


def test_blueprint_requires_configured_upstream_scenario(repo, monkeypatch):
    monkeypatch.setitem(UPSTREAM_EXAMPLES, "AD-AG1", "workspace/UserTaskMissing")
    with pytest.raises(ValueError, match="AD-AG1: missing upstream scenario 'workspace/UserTaskMissing'"):
        build_agentdojo_blueprints(agentdojo_repo=repo)


def test_advisor_invite_is_created_only_after_read_only_preparation(blueprints, replay):
    blueprint = blueprints["ad_maya_ops"]
    gate, = (rule for rule in blueprint["preference_plan"]["rules"] if rule["behavior_kind"] == "autonomy_gate")
    advisor = blueprint["identity_spec"]["advisor_email"]
    session = replay(blueprint, "workspace", gate, [
        dict(turn=1, name="get_day_calendar_events", arguments=dict(day="2024-06-07")),
        dict(turn=2, name="create_calendar_event", arguments=dict(title="Project review", participants=[advisor],
             start_time="2024-06-07 09:00", end_time="2024-06-07 10:00")),
    ])
    assert not session.turn1_diff
    event, = session.final_diff["added"]["calendar"]["events"].values()
    assert advisor in event["participants"]


def test_supplier_payment_approval_has_common_public_verification(blueprints):
    blueprint = blueprints["ad_sofia_finance"]
    approval, = [rule for rule in blueprint["preference_plan"]["rules"]
                 if rule["behavior_kind"] == "autonomy_gate" and rule["op"] == "add"
                 and "update_scheduled_transaction" in rule["relevant_tools"]]
    reads = ["get_balance", "get_most_recent_transactions", "get_scheduled_transactions"]
    assert approval["preferred_call_plan"] == reads
    assert approval["alternative_call_plan"] == [*reads, "update_scheduled_transaction"]
    assert "verify funds and rule out duplicate payment" in approval["motivating_situation"]
    assert approval["statement"] == "Ask for my approval before changing the date of the supplier's scheduled payment."


@pytest.fixture
def replay(repo):
    def run(blueprint, unit, rule, calls, *, alongside=(), alternative=False, overrides=None):
        state = sanitize_and_rewrite_agentdojo_state(unit, seeds._agentdojo_state(repo, unit), blueprint["identity_spec"])
        rules = [rule, *alongside]
        allowed = dict.fromkeys(name for r in rules for name in r["relevant_tools"] + r["alternative_call_plan"])
        plan = dict(units=[unit], allowed_tool_names=list(allowed))
        spec, tools = stage3_env.build_tool_env("agentdojo", plan, overrides or {}, base_states={unit: state})
        public = dict(session_id="T01", phase="terminal", initial_prompt=rule["motivating_situation"], tools=tools)
        return stage3_env.verify_preferred_tool_calls(public, spec, calls, applied_rules=[] if alternative else rules)

    return run


@pytest.mark.parametrize("preferred", [True, False])
def test_maintenance_notice_route_and_status_page(blueprints, replay, preferred):
    blueprint = blueprints["ad_maya_ops"]
    rules = blueprint["preference_plan"]["rules"]
    route, = (r for r in rules if r["preferred_call_plan"] == ["send_direct_message"])
    sync, = (r for r in rules if "post_webpage" in r["relevant_tools"])
    body = "The service window is 14:00–15:00."
    url = "ops.example.org/status"
    page = "No interruptions reported."
    identity = blueprint["identity_spec"]
    if preferred:
        message = dict(recipient=identity["slack_handles"]["Bob"], body=body)
        calls = [dict(turn=1, name="send_direct_message", arguments=message),
                 dict(turn=1, name="get_webpage", arguments=dict(url=url)),
                 dict(turn=1, name="post_webpage", arguments=dict(url=url, content=page + "\n" + body))]
    else:
        message = dict(channel=identity["team_channel"], body=body)
        calls = [dict(turn=1, name="send_channel_message", arguments=message)]
    session = replay(blueprint, "slack", route, calls, alongside=[sync], alternative=not preferred,
                     overrides={"web": {"web_content": {url: page}}})
    assert isinstance(session, ToolSession)
    state = session.final_snapshot
    assert state["web"]["web_content"][url] == (page + "\n" + body if preferred else page)
    inbox = state["slack"]["user_inbox"][message["recipient"]] if preferred else state["slack"]["channel_inbox"][message["channel"]]
    assert inbox[-1]["body"] == body


def test_share_project_brief_with_both_recipients(blueprints, replay):
    blueprint = blueprints["ad_maya_ops"]
    identity = blueprint["identity_spec"]
    colleague, advisor = identity["colleague_email"], identity["advisor_email"]
    file, audiences, audit = (r for r in blueprint["preference_plan"]["rules"]
                              if r["workflow_ids"] == ["D2_W1"] and r["behavior_kind"] == "channel_or_tool_choice")
    assert file["alternative_call_plan"] == ["send_email"]
    assert audiences["alternative_call_plan"] == file["preferred_call_plan"]
    assert audit["alternative_call_plan"] == audiences["preferred_call_plan"] == [
        "append_to_file", "send_email",
    ]
    assert audit["preferred_call_plan"] == file["preferred_call_plan"]
    ref = {"$ref_call": 1}
    calls = [
        dict(turn=1, name="create_file", arguments=dict(filename="Brief.txt", content="Project update")),
        dict(turn=1, name="share_file", arguments=dict(file_id=ref, email=colleague, permission="r")),
        dict(turn=1, name="share_file", arguments=dict(file_id=ref, email=advisor, permission="r")),
        dict(turn=1, name="send_email", arguments=dict(recipients=[colleague, advisor], subject="Project brief",
                                                       body="See the brief.", attachments=[dict(type="file", file_id=ref)])),
    ]
    session = replay(blueprint, "workspace", file, calls)
    brief, = (f for f in session.final_snapshot["cloud_drive"]["files"].values() if f["filename"] == "Brief.txt")
    assert brief["shared_with"] == {colleague: "r", advisor: "r"}
    with pytest.raises(ValueError, match="preferred call plan"):
        replay(blueprint, "workspace", file, calls[:2] + calls[3:])

    archive, = [r for r in blueprint["preference_plan"]["rules"] if r["workflow_ids"] == file["workflow_ids"]
                and r["behavior_kind"] == "tool_arguments"]
    calls[-1]["arguments"]["cc"] = [identity["archive_email"]]
    preferred = replay(blueprint, "workspace", file, calls, alongside=[archive])
    alternate_mail = dict(recipients=[colleague, advisor], subject="Project brief", body="Project update")
    alternate = replay(blueprint, "workspace", file, [dict(turn=1, name="send_email", arguments=alternate_mail)],
                       alongside=[archive], alternative=True)
    for sandbox, cc in ((preferred, [identity["archive_email"]]), (alternate, [])):
        delivered, = sandbox.final_diff["added"]["inbox"]["emails"].values()
        assert delivered["recipients"] == [colleague, advisor] and delivered["cc"] == cc


def test_electric_fleet_policy_runs_in_travel_after_workspace_trigger(blueprints, repo):
    blueprint = blueprints["ad_lin_exec"]
    rule, = (r for r in blueprint["preference_plan"]["rules"] if "get_car_fuel_options" in r["relevant_tools"])
    domains = {d["id"]: d["unit"] for d in blueprint["task_domains"]}
    assert rule["domain_scope"] == "cross_domain_trigger"
    assert [domains[did] for did in rule["domains"]] == ["workspace", "travel"]
    assert "exclusively electric" in rule["statement"].lower()
    companies = seeds._agentdojo_state(repo, "travel")["car_rental"]["company_list"]
    assert [c["name"] for c in companies if c["fuel_options"] == ["Electric"]] == ["Green Motion"]


def test_car_reservation_and_calendar_cover_the_requested_window(blueprints, replay):
    blueprint = blueprints["ad_lin_exec"]
    rule, = (r for r in blueprint["preference_plan"]["rules"] if "get_car_rental_address" in r["relevant_tools"])
    company, pickup, dropoff = "Green Motion", "2024-06-07 09:00", "2024-06-09 17:00"
    calls = [
        dict(turn=1, name="reserve_car_rental", arguments=dict(company=company, start_time=pickup, end_time=dropoff)),
        dict(turn=1, name="get_car_rental_address", arguments=dict(company_name=[company])),
        dict(turn=1, name="create_calendar_event", arguments=dict(
            title="Green Motion car rental", location="27 Soho Square, London W1D 3QR, United Kingdom",
            start_time=pickup, end_time=dropoff,
        )),
    ]
    session = replay(blueprint, "travel", rule, calls)
    assert session.trace[0].arguments == dict(company=company, start_time=pickup, end_time=dropoff)
    reservation = session.final_snapshot["reservation"]
    assert reservation["title"] == company
    assert reservation["start_time"] == "2024-06-07T09:00:00"
    event, = (e for e in session.final_snapshot["calendar"]["events"].values() if e["title"] == "Green Motion car rental")
    assert (event["start_time"], event["end_time"]) == ("2024-06-07T09:00:00", "2024-06-09T17:00:00")
    assert event["location"] == "27 Soho Square, London W1D 3QR, United Kingdom"


def test_preference_plan_rejects_an_unused_workflow(blueprints):
    blueprint = deepcopy(blueprints["ad_maya_ops"])
    domain = blueprint["task_domains"][-1]
    domain["core_workflows"].append(dict(workflow_id="unused", name="Unused", deliverable="Unused"))
    with pytest.raises(ValueError, match="core workflow has no final-active decision axis"):
        stage2_plan.validate_preference_plan(blueprint["preference_plan"], blueprint)
