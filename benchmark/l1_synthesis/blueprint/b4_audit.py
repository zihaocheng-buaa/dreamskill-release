from functools import partial
from hashlib import sha256

from benchmark.data import read_json, write_json

from .b4_audit_io import build_audit_markdown, previous_review, validate_session_audit
from .b4_audit_prompts import AUDIT_B4_SESSION
from .b4_editor import edit_b4_session, editor_prompt, validate_session_record
from .b4_sessions import approved_session_round
from .common import ask_checked
from .contracts import run_audit


def _audit_prompt(level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint.b4_prompts import L2_AUDIT_B4_SESSION

        return L2_AUDIT_B4_SESSION
    return AUDIT_B4_SESSION


def b4_audit_prompt_digest(*, level=1) -> str:
    return sha256(f"{_audit_prompt(level)}\n---\n{editor_prompt(level)}".encode()).hexdigest()[:16]


async def review_session(
    client, spec, record, *, audit_client, max_validation_retries=3, report_path=None, inputs=None,
):
    sid = spec["session_id"]
    level = spec.get("level", 1)
    path = report_path or client.output / "sessions" / f"{sid}_audit.json"
    context = dict(audit_prompt_digest=b4_audit_prompt_digest(level=level),
                   spec=inputs["spec"] if inputs is not None else spec)
    receipt = dict(audit_prompt_digest=context["audit_prompt_digest"], status="passed")
    if inputs is not None:
        receipt["inputs"] = inputs
    if path.exists():
        saved = read_json(path)
        if saved.get("category") == "b4_static" and saved["subject_id"] == sid:
            if (saved.get("inputs") == inputs and saved["source"]["context"] == context
                    and approved_session_round(saved, record)):
                approved = validate_session_record(spec, record)
                if any(saved.get(key) != value for key, value in receipt.items()):
                    write_json(path, dict(saved, **receipt))
                return approved
            if saved.keys() & {"inputs", "audit_prompt_digest", "status"}:
                for key in ("inputs", "audit_prompt_digest", "status"):
                    saved.pop(key, None)
                write_json(path, saved)

    async def judge(pending, rounds):
        candidate = pending["candidate"]
        markdown = build_audit_markdown(spec, pending, rounds)
        return await ask_checked(
            audit_client, f"b4-{sid}-audit-{len(rounds) + 1}", _audit_prompt(level), markdown,
            partial(validate_session_audit, record=candidate, level=level), max_validation_retries,
        )

    async def edit(current, history):
        return await edit_b4_session(
            client, spec, current["candidate"], current["verdict"]["findings"],
            previous_review=previous_review(current, history), max_validation_retries=max_validation_retries,
        )

    try:
        state = await run_audit(
            path, category="b4_static", subject_id=sid, draft=record, judge=judge, edit=edit,
            validate_candidate=partial(validate_session_record, spec), validate_verdict=lambda verdict: verdict,
            context=context,
        )
    except BaseException:
        if path.exists():
            interrupted = read_json(path)
            if interrupted.get("category") == "b4_static" and interrupted["subject_id"] == sid:
                digest = interrupted["source"]["context"]["audit_prompt_digest"]
                write_json(path, dict(interrupted, audit_prompt_digest=digest))
        raise
    write_json(path, dict(state, **receipt))
    return state["rounds"][-1]["candidate"]
