"""Stage B3 global timeline interleaving, monotonic scenario clock binding, and blueprint compilation."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b2_final import approved_b1
from benchmark.l1_synthesis.blueprint.b3_audit_history import audit_digest, review_exhausted
from benchmark.l1_synthesis.blueprint.b3_audit_io import plan_from_outlines, sessions, workflow_intro
from benchmark.l1_synthesis.blueprint.b3_inputs import workflow_dimensions
from benchmark.l1_synthesis.blueprint.b3_terminal import TerminalQueryCollision
from benchmark.l1_synthesis.blueprint.common import gather_approved_workflows, normalized
from benchmark.l1_synthesis.blueprint.contracts import WorkflowReviewExhausted

from .b3_timeline import assign_scenario_clocks, review_inputs, run_l3_b3_workflow, tool_outlines


def compile_l3_blueprint(
    b1: dict[str, Any],
    b2_list: list[dict[str, Any]],
    b3_learnings: list[dict[str, Any]],
    b3_terminals: list[dict[str, Any]],
) -> dict[str, Any]:
    pid = b1["persona_id"]
    b2_by_wid = {row["workflow_id"]: row for row in b2_list}
    learn_by_wid = {row["workflow_id"]: row for row in b3_learnings}
    term_by_wid = {row["workflow_id"]: row for row in b3_terminals}
    workflows, _ = workflow_dimensions(b1, b2_list)
    require(learn_by_wid.keys() == term_by_wid.keys() == workflows.keys()
            and len(b3_learnings) == len(workflows) == len(b3_terminals),
            "each retained workflow needs exactly one learning and one terminal outline")
    ranks = {wid: rank for rank, wid in enumerate(workflows)}

    scheduled = [
        (Fraction(2 * idx + 1, 2 * len(row["sessions"])), ranks[wid], wid, session)
        for wid, row in learn_by_wid.items()
        for idx, session in enumerate(row["sessions"])
    ]
    scheduled.sort(key=lambda item: (item[0], item[1]))

    ledger: dict[str, dict[str, Any]] = {
        dim["dimension_id"]: dict(
            workflow_id=wid,
            template_id=dim["template_id"],
            behavior_kind=dim["behavior_kind"],
            introduced_in=None,
            reused_in=[],
            not_applicable_in=[],
            support_session_ids=[],
        )
        for wid, row in b2_by_wid.items()
        for dim in row["dimensions"]
    }

    learning_sessions = []
    seen_global_goals: dict[str, str] = {}
    for global_idx, (_, _, wid, session) in enumerate(scheduled, 1):
        sid = f"L{global_idx:02d}"
        pub_sid = f"{pid}_{sid}"
        g_norm = normalized(session["public_goal"])
        if g_norm in seen_global_goals:
            err = TerminalQueryCollision(wid, session["public_goal"], seen_global_goals[g_norm])
            err.is_learning_collision = True
            raise err
        seen_global_goals[g_norm] = wid

        has_intro = False
        compiled_dims = []
        for entry in session["dimensions"]:
            dim_id, state = entry["dimension_id"], entry["state"]
            rec = ledger[dim_id]
            if state == "introduce":
                rec["introduced_in"] = sid
                sources = [pub_sid]
                rec["support_session_ids"].append(pub_sid)
                has_intro = True
            elif state == "reuse":
                prior_supports = list(rec["support_session_ids"])
                require(bool(prior_supports), f"{pid} {sid} {dim_id}: reuse without prior support")
                sources = prior_supports
                rec["reused_in"].append(sid)
                rec["support_session_ids"].append(pub_sid)
            else:
                rec["not_applicable_in"].append(sid)
                sources = []
            compiled_dims.append(dict(
                dimension_id=dim_id,
                index=entry["index"],
                state=state,
                source_session_ids=sources,
            ))
        learning_sessions.append(dict(
            session_id=sid,
            public_session_id=pub_sid,
            workflow_id=wid,
            workflow_step=session["workflow_step"],
            session_kind="teach_or_evolve" if has_intro else "reuse",
            public_goal=session["public_goal"],
            sandbox_setup=session["sandbox_setup"],
            dimensions=compiled_dims,
        ))

    for dim_id, rec in ledger.items():
        require(
            rec["introduced_in"] is not None and len(rec["reused_in"]) >= 2,
            f"{pid} {dim_id}: expected an introduction and >= 2 reuse Learning sessions, got {rec['support_session_ids']}",
        )

    terminal_sessions = []
    t_idx = 0
    for wf in b1["workflows"]:
        wid = wf["workflow_id"]
        for session in term_by_wid[wid]["sessions"]:
            t_idx += 1
            sid = f"T{t_idx:02d}"
            pub_sid = f"{pid}_{sid}"
            g_norm = normalized(session["public_goal"])
            if g_norm in seen_global_goals:
                raise TerminalQueryCollision(wid, session["public_goal"], seen_global_goals[g_norm])
            seen_global_goals[g_norm] = wid
            compiled_dims = [
                dict(
                    dimension_id=entry["dimension_id"],
                    index=entry["index"],
                    state=entry["state"],
                    source_session_ids=(
                        list(ledger[entry["dimension_id"]]["support_session_ids"])
                        if entry["state"] == "reuse"
                        else []
                    ),
                )
                for entry in session["dimensions"]
            ]
            terminal_sessions.append(dict(
                session_id=sid,
                public_session_id=pub_sid,
                workflow_id=wid,
                workflow_step=session["workflow_step"],
                session_kind="reuse",
                public_goal=session["public_goal"],
                sandbox_setup=session["sandbox_setup"],
                dimensions=compiled_dims,
            ))

    assign_scenario_clocks(b1, ledger, learning_sessions, terminal_sessions)
    return dict(
        persona_id=pid,
        b1=b1,
        b2=b2_list,
        learning_sessions=learning_sessions,
        terminal_sessions=terminal_sessions,
        dimension_ledger=ledger,
    )


async def run_l3_b3(
    client,
    b1: dict[str, Any],
    b2_list: list[dict[str, Any]],
    *,
    audit_client=None,
    session_concurrency: int = 8,
    max_validation_retries: int = 3,
    force_refresh: bool = False,
) -> dict[str, Any]:
    bp_path = client.output / "blueprint.json"
    b2_by_wid = {row["workflow_id"]: row for row in b2_list}
    wf_by_wid = {wf["workflow_id"]: wf for wf in b1["workflows"]}

    async def run_one(wf, *, refresh_learning=False, **options):
        return await run_l3_b3_workflow(
            client, b1, wf, b2_by_wid[wf["workflow_id"]], audit_client=audit_client,
            max_validation_retries=max_validation_retries, session_concurrency=session_concurrency,
            force_refresh=force_refresh or refresh_learning, **options,
        )

    pairs = await gather_approved_workflows(b1["workflows"], run_one, session_concurrency)
    repaired = set()
    while True:
        retained = [b2_by_wid[learning["workflow_id"]] for learning, _ in pairs]
        learnings, terminals = [list(rows) for rows in zip(*pairs, strict=True)]
        try:
            blueprint = compile_l3_blueprint(approved_b1(b1, retained), retained, learnings, terminals)
            write_json(bp_path, blueprint)
            return blueprint
        except TerminalQueryCollision as exc:
            wid = exc.workflow_id
            if wid in repaired:
                raise
            is_learn = bool(getattr(exc, "is_learning_collision", False))
        repaired.add(wid)
        idx = next(i for i, wf in enumerate(retained) if wf["workflow_id"] == wid)
        other_goals = {s["public_goal"] for i, pair in enumerate(pairs) if i != idx
                       for phase in pair for s in phase["sessions"]}
        try:
            pairs[idx] = await run_one(wf_by_wid[wid], extra_used_goals=other_goals,
                                       refresh_learning=is_learn, force_refresh_terminal=True)
        except WorkflowReviewExhausted:
            if len(pairs) == 1:
                raise
            pairs.pop(idx)


def check_l3_workflow_approvals(output, b1, b2_list, blueprint):
    require(read_json(output / "b1_domains.json") == b1, "stale L3 workflow inventory")
    retained = []
    learning, terminal = [], []
    for workflow, b2 in zip(b1["workflows"], b2_list, strict=True):
        wid = workflow["workflow_id"]
        require(wid == b2["workflow_id"] and read_json(output / f"b2_{wid}.json") == b2, f"{wid}: stale tool bindings")
        role, subject, rules, check_plan = review_inputs(b1, workflow, b2)
        audit = read_json(output / f"b3_{wid}_audit.json")
        require(audit["audit_prompt_digest"] == audit_digest(level=3)
                and audit["b2"] == rules and audit["intro"] == workflow_intro(role, subject),
                f"{wid}: stale B3 inputs")
        if audit["status"] == "exhausted":
            require(review_exhausted(audit), f"{wid}: missing workflow without exhausted B3 review")
            continue
        require(audit["status"] == "passed", f"{wid}: unfinished B3 review")
        outlines = read_json(output / f"b3_{wid}.json"), read_json(output / f"b3_terminal_{wid}.json")
        plan = plan_from_outlines(outlines, rules, set(audit["excluded"]), level=3, check_plan=check_plan)
        final = audit["rounds"][-1]
        passed = dict(decision="pass", findings=[])
        require(final["candidate"] == plan and final["audit"] == passed, f"{wid}: stale B3 workflow verdict")
        for key, row in sessions(plan).items():
            approval = audit["session_reviews"][final["session_ids"][key]][-1]
            require(approval["audit"] == passed and approval["candidate"] == {
                "query": row["query"], "materials": row["materials"],
            }, f"{wid} {key}: stale B3 session verdict")
        retained.append(b2)
        learning.append(tool_outlines(outlines[0]))
        terminal.append(tool_outlines(outlines[1]))
    require(retained and compile_l3_blueprint(approved_b1(b1, retained), retained, learning, terminal)
            == blueprint == read_json(output / "blueprint.json"),
            "L3 blueprint does not match approved workflow checkpoints")
