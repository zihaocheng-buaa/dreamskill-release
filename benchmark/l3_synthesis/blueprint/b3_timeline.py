"""Stage B3 3-state monotonic timeline generation, validation, interleaving, and scenario clock assignment."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta
from random import Random
from typing import Any

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b3_audit import review_workflow
from benchmark.l1_synthesis.blueprint.b3_inputs import enrich_outlines
from benchmark.l1_synthesis.blueprint.common import ask_checked, fields, is_text, normalized
from benchmark.l1_synthesis.blueprint.b3_timeline import validate_workflow_timeline
from benchmark.l1_synthesis.blueprint.b3_terminal import validate_workflow_terminal
from benchmark.l3_synthesis.blueprint.b3_prompts import L3_WORKFLOW_TERMINAL, L3_WORKFLOW_TIMELINE

SESSION_FIELDS = {"public_goal", "sandbox_setup", "dimensions"}


def _base_morning_clock(b1: dict[str, Any]) -> datetime:
    clocks = b1["profile"].get("sandbox_clocks") or {}
    raw = min(clocks.values(), default="2024-05-15 09:00:00")
    dt = datetime.fromisoformat(raw)
    return dt.replace(hour=9, minute=0, second=0, microsecond=0)


def assign_scenario_clocks(b1, ledger, learning, terminal):
    clock = _base_morning_clock(b1)
    next_trip = clock
    for phase in (learning, terminal):
        for row in phase:
            if any(d["state"] != "not_applicable" and ledger[d["dimension_id"]]["template_id"] == "VB-AG1"
                   for d in row["dimensions"]):
                clock = max(clock, next_trip)
                next_trip = clock + timedelta(weeks=1)
            row["scenario_clock"] = clock.isoformat(sep=" ", timespec="seconds")
            clock += timedelta(days=2)
        clock += timedelta(days=2)


def _project_sessions(value):
    fields(value, {"sessions"}, "L3 workflow")
    require(isinstance(value["sessions"], list), "sessions must be a list")
    projected = []
    for step, session in enumerate(value["sessions"], 1):
        fields(session, SESSION_FIELDS, f"session {step}")
        projected.append(dict(query=session["public_goal"], materials=session["sandbox_setup"],
                              dimensions=session["dimensions"]))
    return dict(sessions=projected)


def _check_actions(phase, rows, dimensions):
    gates = {d["index"] for d in dimensions if d["behavior_kind"] == "autonomy_gate"}
    templates = {d["template_id"]: d["index"] for d in dimensions}
    reuse_counts = Counter()
    for step, row in enumerate(rows, 1):
        label = f"{phase}/{step}"
        require(is_text(row["materials"]), f"{label}: missing sandbox setup")
        intro = {d["index"] for d in row["dimensions"] if d["state"] == "introduce"}
        reuse = {d["index"] for d in row["dimensions"] if d["state"] == "reuse"}
        if templates.get("AD-AR2") in intro | reuse:
            inactive = {d["index"] for d in row["dimensions"] if d["state"] == "not_applicable"}
            require(templates.get("AD-SY1") not in inactive,
                    f"{label}: AD-AR2 requires a client visit booking, which also activates the established AD-SY1")
        active_gates = (intro | reuse) & gates
        if len(active_gates) > 1:
            names = " and ".join(d["template_id"] for d in dimensions if d["index"] in active_gates)
            raise ValueError(f"{label}: {names} require separate sessions")
        require(not (intro - gates and active_gates), f"{label}: non-gate preferences must be introduced in an ungated session")
        require(len(intro) <= 1, f"{label}: introduce at most 1 preference per learning session")
        reuse_counts.update(reuse)
    if phase == "learning":
        missing = [d["index"] for d in dimensions if reuse_counts[d["index"]] < 2]
        require(not missing, f"every preference requires >= 2 reuse sessions in Learning; missing reuse for {missing}")


def validate_l3_workflow_timeline(
    value: dict[str, Any],
    b2_dimensions: list[dict[str, Any]],
    used_goals: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    projected = _project_sessions(value)
    validate_workflow_timeline(projected, len(b2_dimensions), level=3)
    _check_actions("learning", projected["sessions"], b2_dimensions)
    goals = {normalized(s["query"]) for s in projected["sessions"]}
    require(goals.isdisjoint(normalized(g) for g in used_goals), "duplicate public_goal")
    return value


def validate_l3_workflow_terminal(
    value: dict[str, Any],
    count: int,
    used_goals: set[str],
    b2_dimensions: list[dict[str, Any]],
) -> dict[str, Any]:
    projected = _project_sessions(value)
    validate_workflow_terminal(projected, count, {normalized(goal) for goal in used_goals}, level=3)
    _check_actions("terminal", projected["sessions"], b2_dimensions)
    return value


def _workflow_markdown(b1: dict[str, Any], workflow: dict[str, Any], b2_workflow: dict[str, Any], phase: str = "learning") -> str:
    profile = b1["profile"]
    context = workflow["generation_context"]
    lines = [
        "## Persona & Environment",
        f"- Persona ID: {b1['persona_id']}",
        f"- Tool Backend: {b1['backend']} (units: {', '.join(workflow['units'])})",
        f"- Role / Profile: {profile.get('name', b1['persona_id'])} — {profile.get('occupation', 'User')} in {profile.get('residence', 'city')}",
        "Tool signatures and behavior:",
        *context["tool_signatures"], *context["tool_notes"],
        "Sandbox identities and values:", json.dumps(context["values"], ensure_ascii=False),
        f"Use entities from the {phase} pool for the current sessions:",
        json.dumps(context["entity_pools"][phase], ensure_ascii=False),
        "Public request standards:", *context["public_standards"],
    ]
    lines.extend([
        "",
        "## Target Workflow",
        f"- Workflow ID: {workflow['workflow_id']}",
        f"- Name: {workflow['name']}",
        f"- Deliverable: {workflow['deliverable']}",
        "",
        "## Final Orthogonal Preferences (1..N)",
    ])
    dimensions = list(b2_workflow["dimensions"])
    if phase == "learning":
        Random(f"{b1['persona_id']}:{workflow['workflow_id']}:presentation").shuffle(dimensions)
    for dim in dimensions:
        lines.extend([
            f"### Preference {dim['index']} (`{dim['dimension_id']}` · `{dim['template_id']}` · `{dim['behavior_kind']}`)",
            f"- Scope: {dim['scope']}",
            f"- Prefer: {dim['prefer']}",
            f"- Competent Alternative: {dim['competent_alternative']}",
            f"- Write-bound: {'yes' if dim.get('write_bound') else 'no'}",
            f"- Preferred Tools: {', '.join(dim['preferred_tools'] + dim['deferred_tools'])}",
            f"- Remediation Tools: {', '.join(dim['remediation_tools'])}",
        ])
        if dim.get("learning_guidance"):
            lines.append(f"- Learning guidance: {dim['learning_guidance']}")
    return "\n".join(lines)


def review_inputs(b1, workflow, b2_workflow):
    profile = b1["profile"]
    context = workflow["generation_context"]
    role = dict(identity=dict(name=profile.get("name", b1["persona_id"])), career=profile.get("occupation"),
                family_and_location=profile.get("residence"))
    subject = dict(workflow, typical_matters=[
        f"{b1['backend']} ({', '.join(workflow['units'])}). Available operations:",
        *context["tool_signatures"], *context["tool_notes"],
        "Sandbox identities and values: " + json.dumps(context["values"], ensure_ascii=False),
        *context["public_standards"],
    ])
    rules = []
    for dim in b2_workflow["dimensions"]:
        choice = [
            f"{dim['prefer']} ({dim['template_id']}, {dim['behavior_kind']})",
            f"Competent alternative: {dim['competent_alternative']}",
        ]
        if dim["learning_guidance"]:
            choice.append(f"Action constraints: {dim['learning_guidance']}")
        rules.append(dict(index=dim["index"], dimension_id=dim["dimension_id"], scope=dim["scope"],
                          prefer="\n".join(choice), earlier_prefer=None))

    def check_plan(plan, _):
        for phase, section in plan.items():
            _check_actions(phase, section["sessions"], b2_workflow["dimensions"])

    return dict(profile=role), subject, dict(workflow_id=workflow["workflow_id"], dimensions=rules), check_plan


def tool_outlines(outline):
    return dict(workflow_id=outline["workflow_id"], sessions=[
        dict(workflow_step=row["workflow_step"], public_goal=row["query"], sandbox_setup=row["materials"],
             dimensions=row["dimensions"]) for row in outline["sessions"]
    ])


async def run_l3_b3_workflow(
    client, b1, workflow, b2_workflow, *, audit_client=None, session_concurrency=8, max_validation_retries=3,
    extra_used_goals=frozenset(), force_refresh=False, force_refresh_terminal=False,
):
    wid = workflow["workflow_id"]
    dims = b2_workflow["dimensions"]
    audit_path = client.output / f"b3_{wid}_audit.json"
    saved = read_json(audit_path) if audit_path.exists() and not force_refresh else None
    if saved and not extra_used_goals:
        extra_used_goals = set(saved["excluded"])
    avoid = ""
    if extra_used_goals:
        avoid = "\n\n## Other Workflow Goals to Avoid\n" + "\n".join(f"- {g}" for g in sorted(extra_used_goals))

    learning_path = client.output / f"b3_draft_{wid}.json"
    if saved and force_refresh_terminal:
        approved = saved["rounds"][-1]["candidate"]["learning"]
        learning = dict(sessions=[
            dict(public_goal=s["query"], sandbox_setup=s["materials"], dimensions=s["dimensions"])
            for s in approved["sessions"]
        ])
        validate_l3_workflow_timeline(learning, dims, extra_used_goals)
    elif learning_path.exists() and not force_refresh:
        learning = validate_l3_workflow_timeline(read_json(learning_path), dims, extra_used_goals)
    else:
        learning = await ask_checked(
            client, f"b3-{wid}-learning", L3_WORKFLOW_TIMELINE,
            _workflow_markdown(b1, workflow, b2_workflow) + avoid,
            lambda val: validate_l3_workflow_timeline(val, dims, extra_used_goals), max_validation_retries,
        )
        if not force_refresh:
            write_json(learning_path, learning)

    used = {s["public_goal"] for s in learning["sessions"]} | set(extra_used_goals)
    terminal_path = client.output / f"b3_draft_terminal_{wid}.json"
    if terminal_path.exists() and not (force_refresh or force_refresh_terminal):
        terminal = validate_l3_workflow_terminal(read_json(terminal_path), len(dims), used, dims)
    else:
        prior = "\n\n".join(
            f"### Learning {step}\n- Public goal: {row['public_goal']}\n- Sandbox setup: {row['sandbox_setup']}"
            for step, row in enumerate(learning["sessions"], 1)
        )
        terminal = await ask_checked(
            client, f"b3-{wid}-terminal", L3_WORKFLOW_TERMINAL,
            f"## Prior Sessions\n{prior}\n\n" + _workflow_markdown(b1, workflow, b2_workflow, "terminal") + avoid,
            lambda val: validate_l3_workflow_terminal(val, len(dims), used, dims), max_validation_retries,
        )
        if force_refresh or force_refresh_terminal:
            write_json(learning_path, learning)
        write_json(terminal_path, terminal)

    role, subject, rules, check_plan = review_inputs(b1, workflow, b2_workflow)
    outlines = tuple(enrich_outlines(_project_sessions(section), wid) for section in (learning, terminal))
    _, learning, terminal = await review_workflow(
        client, role, subject, rules, level=3, check_plan=check_plan, outlines=outlines,
        audit_client=audit_client or client, session_concurrency=session_concurrency,
        max_validation_retries=max_validation_retries, extra_used_queries=extra_used_goals, fresh=force_refresh,
    )
    return tool_outlines(learning), tool_outlines(terminal)
