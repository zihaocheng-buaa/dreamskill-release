from benchmark.data import read_json, require, write_json

from .b4_audit import review_session
from .b4_sessions import (
    approved_session_round, prepare_session_specs, run_b4_session, session_candidate_checkpoint,
    session_location, with_teaching_notes,
)
from .b4_verify import review_inputs
from .common import gather_limited


def session_review_snapshot(raw, blueprint, *, level=1):
    specs = {tuple(session_location(spec)): spec for spec in prepare_session_specs(raw, blueprint, level=level)}
    return specs, {location: review_inputs(spec, specs.values()) for location, spec in specs.items()}


async def audit_sessions(
    client, raw, blueprint, *, audit_client, session_concurrency, max_validation_retries, session_ids=None,
    checkpoint_client=None, rebuild_workflows=frozenset(), reuse_approved=False, level=1,
):
    specs, inputs = session_review_snapshot(raw, blueprint, level=level)
    if session_ids is not None:
        known = {sid for spec in specs.values() for sid in (spec["session_id"], spec["public_session_id"])}
        require(session_ids <= known, f"unknown sessions: {sorted(session_ids - known)}")
    selected = [
        loc for loc, spec in specs.items()
        if session_ids is None or spec["session_id"] in session_ids or spec["public_session_id"] in session_ids
    ]
    require(selected, f"no matching sessions for {sorted(session_ids or ())}")
    directory = client.output / "sessions"
    records = {}

    async def review(loc):
        spec = specs[loc]
        sid = spec["session_id"]
        evidence = inputs[loc]
        path = directory / f"{sid}_audit.json"
        record = None
        if not (directory / f"{sid}.json").exists() and path.exists():
            saved = read_json(path)
            if saved.get("inputs") == evidence and saved.get("status") == "passed":
                final = saved["rounds"][-1]["candidate"]
                if approved_session_round(saved, final):
                    record = final
        if record is None:
            record = await run_b4_session(client, spec, max_validation_retries=max_validation_retries)
        approved = await review_session(
            client, dict(spec, active_slots=evidence["spec"]["active_slots"]), record,
            audit_client=audit_client, max_validation_retries=max_validation_retries,
            inputs=evidence,
        )
        write_json(directory / f"{sid}.json", session_candidate_checkpoint(spec, approved))
        records[loc] = approved

        if loc[1] == "learning":
            specs[loc] = with_teaching_notes(spec, approved)

    for phase in ("learning", "terminal"):
        batch = [loc for loc in selected if loc[1] == phase]
        if batch:
            await gather_limited(batch, review, session_concurrency, prefer_technical=True)

    if checkpoint_client is not None:
        from .pipeline import _save_blueprint, _workflow_checkpoints

        for path in _workflow_checkpoints(checkpoint_client.output):
            path.replace(client.output / path.name)
        _save_blueprint(client, blueprint)
    return [specs[loc] for loc in selected], [records[loc] for loc in selected]
