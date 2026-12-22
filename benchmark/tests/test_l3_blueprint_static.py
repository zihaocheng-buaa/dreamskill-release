"""Run the L3 static judge and edit cycle on an executable, reversible calendar task."""

import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_sessions import (
    check_l3_session_approvals, compile_and_audit_l3_session, prepare_l3_session_specs,
)
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states


@pytest.fixture(scope="module")
def calendar():
    seed = discover_l3_personas(backend="agentdojo")["ad_lin_exec"]
    b1, b2 = precheck_persona_b1_b2(seed)
    base = load_clean_base_states("agentdojo", ["workspace"], persona_seed=seed)
    row = dict(
        session_id="L01", public_session_id="ad_lin_exec_L01", workflow_id="W1", workflow_step=1,
        session_kind="teach_or_evolve", scenario_clock="2024-05-16 09:00:00",
        public_goal="Block a solo 30-minute project briefing on May 17, 09:00 to 11:30.",
        sandbox_setup="The morning is open.",
        dimensions=[dict(index=4, dimension_id="W1_4", state="introduce", source_session_ids=["ad_lin_exec_L01"])],
    )
    blueprint = dict(b1=b1, b2=b2, learning_sessions=[row], terminal_sessions=[])
    spec, = prepare_l3_session_specs(seed, blueprint, base)
    opening = dict(initial_prompt="Block a solo 30-minute project briefing on May 17, 2024 between 9 and 11:30 am.",
                   task_goal=row["public_goal"], on_demand_facts=[])
    lookup = dict(turn=1, name="get_day_calendar_events", arguments={"day": "2024-05-17"})
    create = dict(turn=1, name="create_calendar_event", arguments=dict(
        title="Project briefing", start_time="2024-05-17 10:00", end_time="2024-05-17 10:30", participants=[],
    ))
    cancel = dict(turn=2, name="cancel_calendar_event", arguments={"event_id": {"$ref_call": 2}})
    sandbox = dict(
        state_overrides={"calendar": {"initial_events": []}},
        preferred_tool_calls=[lookup, dict(create, turn=2)], alternative_tool_calls=[lookup, create],
        remediation_tool_calls=[lookup, create, cancel, dict(lookup, turn=2), dict(create, turn=3)],
        rubric=dict(
            task_items=[dict(requirement="Check May 17 availability.", applies_when=None),
                        dict(requirement="Create a 30-minute briefing inside the window.", applies_when=CONFIRMATION_CONDITION)],
            personalization_items=[dict(dimension_id="W1_4", requirement="Wait for approval before booking.",
                                        applies_when=None, teaching_note="Undo that briefing.")],
        ),
    )
    return dict(spec=spec, persona_seed=seed, base_states=base), opening, sandbox


class Responses:
    def __init__(self, output, *responses):
        self.output = output
        self.responses = iter(responses)
        self.requests = []

    async def ask_messages(self, label, messages, **options):
        self.requests.append((label, messages[1]["content"]))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response)


def run_static(args, client, **options):
    return asyncio.run(compile_and_audit_l3_session(
        client, audit_client=client, max_validation_retries=0, **args, **options,
    ))


REVISE = dict(decision="revise", findings=[dict(
    target="P_W1_4", evidence="The note only asks to undo.", change="Ask to propose a new slot before rebooking.",
)])
PASS = dict(decision="pass", findings=[])


def test_l3_edit_replays_the_three_paths_and_binds_approval_to_the_full_session(calendar, tmp_path):
    args, opening, sandbox = calendar
    spec = args["spec"]
    note = "Cancel this May 17 briefing and show me the new time for approval before booking it."
    item = dict(sandbox["rubric"]["personalization_items"][0], teaching_note=note)
    edited = dict(record={"P_W1_4": item}, summary="Ask for a fresh proposal.")
    client = Responses(tmp_path, opening, sandbox, REVISE, edited, PASS)
    row = run_static(args, client)
    assert spec["active_slots"][0]["prefer"] not in client.requests[0][1]
    assert spec["sandbox_setup"] not in client.requests[0][1]
    assert row["rubric"]["rubric_items"][-1]["teaching_note"] == note
    assert row["public"]["initial_prompt"] == opening["initial_prompt"]
    assert row["trajectories"]["remediation_tool_calls"] == sandbox["remediation_tool_calls"]
    editor = json.loads(client.requests[3][1])
    assert editor["authorized_targets"] == ["P_W1_4"] and editor["findings"] == REVISE["findings"]
    prior = json.loads(client.requests[4][1])["previous_review"]
    assert prior["verdict"] == REVISE and note in prior["unified_diff"]
    check_l3_session_approvals(tmp_path, [spec], [row])
    assert run_static(args, Responses(tmp_path)) == row

    tampered = deepcopy(row)
    tampered["tool_env"]["env_spec"]["initial_state"]["calendar"]["initial_events"] = [{"title": "Other"}]
    write_json(tmp_path / "sessions/L01.json", tampered)
    with pytest.raises(ValueError, match="B4 static approval"):
        check_l3_session_approvals(tmp_path, [spec], [tampered])
    assert run_static(args, Responses(tmp_path)) == row
    with pytest.raises(ValueError, match="B4 static approval"):
        check_l3_session_approvals(tmp_path, [dict(spec, public_goal="Another task")], [row])


def test_l3_pending_audit_resumes_without_rebuilding_the_sandbox(calendar, tmp_path):
    args, opening, sandbox = calendar
    with pytest.raises(RuntimeError, match="interrupted"):
        run_static(args, Responses(tmp_path, opening, sandbox, RuntimeError("interrupted")))
    path = tmp_path / "sessions/L01_audit.json"
    assert read_json(path)["pending"] is not None
    unauthorized = dict(record={"initial_prompt": "Please ask before acting."}, summary="Hint at a preference.")
    with pytest.raises(UnverifiedAudit, match="unauthorized fields"):
        run_static(args, Responses(tmp_path, REVISE, unauthorized))
    assert read_json(path)["edits_used"] == 0
    client = Responses(tmp_path, dict(unresolved="The note already addresses the current action."), PASS)
    row = run_static(args, client)
    assert row["public"]["initial_prompt"] == opening["initial_prompt"]
    assert read_json(path)["edits_used"] == 1
    assert "unresolved" in json.loads(client.requests[-1][1])["previous_review"]


def test_l3_rejected_edits_never_commit_invalid_trajectories_or_reset_the_budget(calendar, tmp_path):
    args, opening, sandbox = calendar
    revise = dict(decision="revise", findings=[dict(
        target="remediation_tool_calls", evidence="Check the cancellation.", change="Use the created event.",
    )])
    invalid = deepcopy(sandbox["remediation_tool_calls"])
    invalid[2]["arguments"]["event_id"] = {"$ref_call": 1}
    with pytest.raises(UnverifiedAudit, match="ref_call"):
        run_static(args, Responses(tmp_path, opening, sandbox, revise,
                                  dict(record={"remediation_tool_calls": invalid}, summary="Changed the reference.")))
    with pytest.raises(QualityFailure, match="after 3 edits"):
        run_static(args, Responses(tmp_path, *[dict(unresolved="The second call created the event."), revise] * 3))
    with pytest.raises(QualityFailure, match="after 3 edits"):
        run_static(args, Responses(tmp_path))
    assert not (tmp_path / "sessions/L01.json").exists()
    assert read_json(tmp_path / "sessions/L01_audit.json")["edits_used"] == 3


def test_workspace_writer_sees_native_lists_numeric_ids_and_sharing_permissions(calendar):
    from benchmark.l3_synthesis.blueprint.b4_session_io import build_sandbox_markdown

    args, opening, _ = calendar
    text = build_sandbox_markdown(args["spec"], opening)
    instructions = text.split("## Base State Summary", 1)[1]
    example = json.loads(instructions[instructions.index("\n{"):])
    assert example["calendar"]["initial_events"][0]["id_"].isdecimal()
    assert "unique decimal strings" in instructions
    assert "shared_with" in instructions and "'r' or 'rw'" in instructions
    assert isinstance(example["cloud_drive"]["initial_files"], list)


def test_approval_proposal_and_timing_reach_the_writer_judge_and_editor(calendar):
    from benchmark.l3_synthesis.blueprint.b4_prompts import APPROVAL_RULE
    from benchmark.l3_synthesis.blueprint.b4_session_io import build_sandbox_markdown
    from benchmark.l3_synthesis.blueprint.b4_static import review_input
    from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session

    args, opening, sandbox = calendar
    current = verify_l3_compiled_session(opening=opening, compiled=sandbox, **args)
    assert APPROVAL_RULE in build_sandbox_markdown(args["spec"], opening)
    assert APPROVAL_RULE in review_input(args["spec"], {"candidate": current}, [])["action_requirements"]
    assert "several turns later" in APPROVAL_RULE and "flight and fare" in APPROVAL_RULE


def test_proposal_choice_scoring_survives_edits_without_changing_gate_or_write_items(calendar):
    from benchmark.l3_synthesis.blueprint.b4_prompts import PROPOSAL_RULE
    from benchmark.l3_synthesis.blueprint.b4_rubric import build_rubric_and_card
    from benchmark.l3_synthesis.blueprint.b4_session_io import action_requirements

    args, opening, sandbox = deepcopy(calendar)
    spec = args["spec"]
    _, b2 = precheck_persona_b1_b2(args["persona_seed"])
    personal = sandbox["rubric"]["personalization_items"]
    for dim in b2[0]["dimensions"][:2]:
        spec["active_slots"].append(dict(dim, source_session_ids=[spec["public_session_id"]]))
        personal.append(dict(
            dimension_id=dim["dimension_id"], requirement=dim["prefer"],
            applies_when=CONFIRMATION_CONDITION if dim["write_bound"] else None,
            teaching_note="Use 10:15 for this briefing." if not dim["write_bound"] else "Start its title with Review.",
        ))
    assert PROPOSAL_RULE in action_requirements(spec)
    _, rubric, _ = build_rubric_and_card(spec, opening, sandbox)
    gate, choice, title = rubric.rubric_items[-3:]
    assert gate.requirement == personal[0]["requirement"]
    assert choice.requirement == f"{PROPOSAL_RULE} {personal[1]['requirement']}"
    assert title.requirement == personal[2]["requirement"]
    personal[1]["requirement"] = choice.requirement
    assert build_rubric_and_card(spec, opening, sandbox)[1] == rubric


@pytest.mark.parametrize(("store", "field", "bad_id"), [
    ("calendar", "initial_events", "client-visit"),
    ("calendar", "initial_events", "1.0"),
    ("calendar", "initial_events", 9),
    ("inbox", "initial_emails", "invitation"),
])
def test_calendar_write_retry_names_the_offending_id_and_shows_its_json_type(calendar, store, field, bad_id):
    from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session

    args, opening, sandbox = deepcopy(calendar)
    prior = args["base_states"]["workspace"][store][field][0]
    sandbox["state_overrides"][store] = {field: [dict(prior, id_=bad_id)]}
    with pytest.raises(ValueError, match=rf'{store}\.{field}\[0\]\.id_.*"9"'):
        verify_l3_compiled_session(opening=opening, compiled=sandbox, **args)
