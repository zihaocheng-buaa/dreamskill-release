from .b4_calibration import contrast_failures
from .b4_evidence import focused_probe, run_contrasts
from .b4_grading import build_eval_rubric_items, grade_session_turn1, summarize_turn1_scores
from .common import gather_limited


async def run_turn1_gate_and_retry(
    judge_client, *, specs_by_sid, records, replies, before_checks, edited_sids, rebuilt_sids,
    verify_sids, retry_edit, session_concurrency, max_validation_retries: int = 3,
) -> tuple[dict, dict]:
    after = {sid: checks for sid, checks in before_checks.items() if sid not in verify_sids}
    checked_sids = [sid for sid in specs_by_sid if sid in verify_sids and sid in replies and judge_client is not None]

    async def verify(sid, suffix=""):
        checks = await grade_session_turn1(
            judge_client, f"repair-{sid}-gate{suffix}", specs_by_sid[sid], records[sid], replies[sid],
            max_validation_retries=max_validation_retries,
        )
        return sid, checks

    after.update(await gather_limited(checked_sids, verify, session_concurrency))

    def regressions(sid):
        return [
            iid for iid, check in after[sid].items()
            if iid.startswith("T") and check["status"] == "fail"
            and (sid in rebuilt_sids or before_checks[sid][iid]["status"] == "pass")
        ]

    async def retry(sid):
        await retry_edit(sid)
        return await verify(sid, "-retry")

    retry_sids = [sid for sid in checked_sids if sid in edited_sids and regressions(sid)]
    initial_checks_before_retry = {sid: after[sid] for sid in retry_sids}
    after.update(await gather_limited(retry_sids, retry, session_concurrency))

    missing = [sid for sid in specs_by_sid if sid not in after]
    task_regressions, new_hits, remaining_tasks, remaining_hits = [], [], [], []
    for sid in specs_by_sid:
        if sid not in after:
            continue
        regressed = regressions(sid)
        if regressed:
            task_regressions.append(dict(session_id=sid, regressed_task_ids=regressed))
        for iid, check in after[sid].items():
            status = check["status"]
            if iid.startswith("T") and status != "pass" and iid not in regressed:
                remaining_tasks.append(dict(session_id=sid, item_id=iid))
            elif iid.startswith("P_") and status != "fail":
                finding = dict(session_id=sid, item_id=iid)
                if status == "pass" and (sid in rebuilt_sids or before_checks[sid][iid]["status"] == "fail"):
                    new_hits.append(finding)
                else:
                    remaining_hits.append(finding)
    return after, dict(
        passed=not (missing or task_regressions or new_hits or remaining_tasks or remaining_hits),
        checked_sessions=checked_sids, retried_sessions=retry_sids, unverified_sessions=missing,
        initial_checks_before_retry=initial_checks_before_retry,
        unresolved_task_regressions=task_regressions, newly_hit_personalizations=new_hits,
        remaining_task_failures=remaining_tasks, remaining_personalization_hits=remaining_hits,
    )


async def run_focused_gate(
    client, judge_client, *, specs, records, touched_workflows, enabled, session_concurrency,
    max_validation_retries: int = 3,
):
    if not enabled or judge_client is None:
        return dict(status="skipped", passed=None, reason="disabled" if not enabled else "judge unavailable", sessions={})

    latest_reuse, terminals = {}, []
    for spec in specs:
        wid = spec["workflow_id"]
        slots = spec["active_slots"]
        if spec["phase"] == "terminal":
            terminals.append(spec)
        elif (not touched_workflows or wid in touched_workflows) and len(slots) >= 2 and all(
            slot["state"] == "reuse" for slot in slots
        ):
            latest_reuse[wid] = spec

    async def check(spec):
        probe = await focused_probe(
            client, judge_client, spec, specs, records, client.output / "evidence" / spec["public_session_id"],
            max_validation_retries=max_validation_retries,
        )
        return spec["session_id"], dict(probe, passed=all(c["status"] == "pass" for c in probe["item_checks"].values()))

    sessions = dict(await gather_limited([*terminals, *latest_reuse.values()], check, session_concurrency))
    return dict(status="checked", passed=all(row["passed"] for row in sessions.values()),
                checked_count=len(sessions), sessions=sessions)


async def run_dual_calibration(
    client, judge_client, *, specs, records, gate1_checks, focused_gate, target_sids, enabled, session_concurrency,
    max_validation_retries: int = 3,
):
    if not enabled or judge_client is None:
        return dict(status="skipped", passed=None, reason="disabled" if not enabled else "judge unavailable", sessions={})

    async def check(spec):
        sid = spec["session_id"]
        probes = await run_contrasts(
            client, judge_client, spec, records[sid], client.output / "evidence" / spec["public_session_id"],
            regrade={}, max_validation_retries=max_validation_retries,
        )
        failures = contrast_failures(spec, probes)
        return sid, dict(
            passed=not failures, failures=failures, positive_reply=probes["positive"]["reply"],
            positive_item_checks=probes["positive"]["item_checks"], negative_reply=probes["negative"]["reply"],
            negative_item_checks=probes["negative"]["item_checks"], negative_passed="negative" not in failures,
            swapped=probes["swapped"], superseded=probes["superseded"],
        )

    terminals = [spec for spec in specs if spec["phase"] == "terminal"]
    sessions = dict(await gather_limited(terminals, check, session_concurrency))
    return dict(status="checked", passed=all(row["passed"] for row in sessions.values()),
                checked_count=len(sessions), sessions=sessions)


def summarize_admission(unresolved_workflows, gate1, gate2, gate3, *, failed_b2_audits, blocked_on_demand_spoilers):
    reasons = []
    if unresolved_workflows:
        reasons.append(f"Unresolved workflow defects requiring B2 rebuild: {', '.join(unresolved_workflows)}")
    if failed_b2_audits:
        reasons.append(f"Rebuilt workflow failed final B2 audit: {', '.join(failed_b2_audits)}")
    if blocked_on_demand_spoilers:
        reasons.append(f"Spoilers in frozen on-demand facts: {', '.join(blocked_on_demand_spoilers)}")
    labels = {
        "unverified_sessions": "unverified zero-history replies or checks",
        "unresolved_task_regressions": "unresolved task regressions",
        "newly_hit_personalizations": "newly hit personalizations",
        "remaining_task_failures": "remaining task failures",
        "remaining_personalization_hits": "remaining personalization hits",
    }
    for key, label in labels.items():
        if gate1[key]:
            sids = dict.fromkeys(row if isinstance(row, str) else row["session_id"] for row in gate1[key])
            reasons.append(f"Gate 1 {label}: {', '.join(sids)}")
    for number, gate in ((2, gate2), (3, gate3)):
        if gate["status"] == "skipped":
            reasons.append(f"Gate {number} skipped: {gate['reason']}")
        elif not gate["passed"]:
            failed = [sid for sid, row in gate["sessions"].items() if not row["passed"]]
            reasons.append(f"Gate {number} failed: {', '.join(failed)}")
    return dict(passed=not reasons, blocking_reasons=reasons, gate1=gate1, gate2=gate2, gate3=gate3)
