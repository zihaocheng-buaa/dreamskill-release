from benchmark.data import read_json, require, write_json

from .b3_audit_history import audit_digest, audit_rounds, edits_used
from .b3_audit_io import (
    check_plan_edit, plan_from_outlines, plan_input, query_history, restored_ids, session_ids, validate_plan, workflow_intro,
)
from .b3_inputs import enrich_outlines, raw_outlines
from .b3_session_audit import _review_sessions
from .b3_terminal import run_b3_terminal_workflow
from .b3_timeline import run_b3_workflow
from .common import normalized
from .contracts import WorkflowReviewExhausted, compute_unified_field_diffs


async def review_workflow(
    client, b1, workflow, b2, *, audit_client, max_validation_retries,
    session_concurrency=16, outlines=None, findings=(), preference_feedback=None, fresh=False, force_rebuild=False,
    extra_used_queries=frozenset(), task_feedback=None, level=1, check_plan=None,
):
    wid = workflow["workflow_id"]
    require(b2["workflow_id"] == wid, "B2 workflow mismatch")
    require(level != 3 or (outlines is not None and check_plan is not None),
            "L3 review requires tool workflow outlines and a sandbox plan check")
    checks = dict(level=level, check_plan=check_plan)
    path = client.output / f"b3_{wid}_audit.json"
    intro = workflow_intro(b1, workflow)
    excluded = {normalized(q) for q in extra_used_queries}
    saved = read_json(path) if path.exists() else None
    digest = audit_digest(level=level)
    if saved and (saved.get("audit_prompt_digest") != digest
                  or saved["b2"] != b2 or saved["intro"] != intro):
        saved = None
        fresh = True
    bound = (saved["rounds"][saved["source_round"]]["candidate"], saved["rounds"][-1]["candidate"]) if saved else ()
    if saved and saved["status"] != "passed":
        excluded.update(saved["excluded"])
        if outlines is not None and not extra_used_queries:
            require(plan_from_outlines(outlines, b2, excluded, **checks) in bound,
                    "cannot replace an unfinished workflow draft")
    elif saved and not fresh and excluded == set(saved["excluded"]) and (
        outlines is None or (
            raw_outlines(outlines[0], wid, with_uses=level == 2) in [plan["learning"] for plan in bound]
            if excluded and level != 3 else plan_from_outlines(outlines, b2, excluded, **checks) in bound
        )
    ):
        approved = validate_plan(bound[-1], b2, excluded, **checks)
        return b2, enrich_outlines(approved["learning"], wid), enrich_outlines(approved["terminal"], wid)
    else:
        if outlines is None:
            learning = await run_b3_workflow(
                client, b1, workflow, b2, max_validation_retries=max_validation_retries, fresh=fresh, level=level,
            )
        else:
            learning = outlines[0]
        if outlines is None or (extra_used_queries and level != 3):
            terminal = await run_b3_terminal_workflow(
                client, b1, workflow, b2, learning, max_validation_retries=max_validation_retries,
                extra_used_queries=extra_used_queries, fresh=fresh, level=level,
            )
            outlines = learning, terminal
        draft = plan_from_outlines(outlines, b2, excluded, **checks)
        if not saved:
            saved = dict(audit_prompt_digest=digest, b2=b2, intro=intro, rounds=[], session_reviews={})
        if not bound or draft != bound[-1]:
            previous = saved["rounds"][-1] if saved["rounds"] else None
            saved["source_round"] = len(saved["rounds"])
            diff = compute_unified_field_diffs(previous["candidate"], draft) if previous else ""
            ids = session_ids(previous, draft, len(saved["rounds"]) + 1, history=query_history(saved["rounds"]))
            saved["rounds"].append(dict(candidate=draft, session_ids=ids, unified_diff=diff))
    receipt = saved

    def render(entry):
        return plan_input(intro, b2, entry["candidate"])

    def check_edit(value, before, targets):
        edited_ids = {sid for sid, entries in receipt["session_reviews"].items() if edits_used(entries)}
        return check_plan_edit(value, before, targets, b2, excluded, len(rounds) + 1,
                               history=query_history(rounds), edited_ids=edited_ids, **checks)

    receipt.update(status="reviewing", excluded=sorted(excluded))
    receipt.pop("error", None)
    rounds = receipt["rounds"]
    try:
        validate_plan(rounds[-1]["candidate"], b2, excluded, **checks)
        while True:
            approved = await audit_rounds(
                client, audit_client, path, receipt, rounds, f"b3-{wid}", render,
                check_edit, max_validation_retries, level=level,
            )
            merged, changes = await _review_sessions(
                client, audit_client, path, receipt, max_validation_retries, session_concurrency, level=level,
            )
            if not changes:
                break
            validate_plan(merged, b2, excluded, **checks)
            diff = compute_unified_field_diffs(approved["candidate"], merged)
            ids = approved["session_ids"]
            restored = restored_ids(query_history(rounds), merged, ids)
            rounds.append(dict(candidate=merged, session_ids=ids | restored, session_changes=changes, unified_diff=diff))
        learning = enrich_outlines(merged["learning"], wid)
        terminal = enrich_outlines(merged["terminal"], wid)
        write_json(client.output / f"b3_{wid}.json", learning)
        write_json(client.output / f"b3_terminal_{wid}.json", terminal)
        receipt["status"] = "passed"
        write_json(path, receipt)
        return b2, learning, terminal
    except Exception as exc:
        receipt.update(status="exhausted" if isinstance(exc, WorkflowReviewExhausted) else "failed", error=str(exc))
        write_json(path, receipt)
        raise
