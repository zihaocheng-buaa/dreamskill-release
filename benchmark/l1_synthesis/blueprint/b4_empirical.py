from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from benchmark.data import read_json, require

from ..client import validation_attempt
from .b4_editor import edit_b4_session, validate_session_record
from .b4_empirical_review import review_round, update_rubric_scores
from .b4_repair_io import teaching_sources, validate_evidence
from .b4_repair_prompts import DIAGNOSE_SESSION, VERIFY_LESSON
from .contracts import (
    CalibrationEvidence, ProbeEvidence, SessionRecord, SessionSpec, UnverifiedAudit, fields, run_audit,
)


def _dependencies(spec, specs):
    sources = {pub for slot in spec["active_slots"] for pub in slot["source_session_ids"]}
    return sorted(
        (s for s in specs if s["workflow_id"] == spec["workflow_id"] and s["phase"] == "learning"
         and (spec["phase"] == "terminal" or s["workflow_step"] < spec["workflow_step"]
              and s["public_session_id"] in sources)),
        key=lambda s: s["workflow_step"],
    )


def _lesson(record):
    return dict(initial_prompt=record["prompt"]["initial_prompt"], teaching_notes=record["rubric"]["teaching_notes"])


async def _edit_lesson(client, spec, record, findings, index, retries):
    """Share the editor's validation budget with the per-note permission check."""
    attempts = 0
    feedback = ""

    async def ask_messages(label, messages, **options):
        nonlocal attempts
        if feedback:
            system, user = messages
            messages = [system, dict(user, content=f"{user['content']}\n\n## Validation Feedback\n{feedback}")]
        token = validation_attempt.set(attempts)
        attempts += 1
        try:
            return await client.ask_messages(label, messages, **options)
        finally:
            validation_attempt.reset(token)

    editor = SimpleNamespace(ask_messages=ask_messages)
    original = record["rubric"]["teaching_notes"]
    while True:
        result = await edit_b4_session(editor, spec, record, findings, max_validation_retries=retries - attempts)
        if "unresolved" in result:
            return result
        updated = result["record"]["rubric"]["teaching_notes"]
        changed = [f"teaching_notes[{i}]" for i, note in enumerate(original) if i != index and note != updated[i]]
        if not changed:
            return result
        feedback = (f"Editor changed an unrelated teaching note: {', '.join(changed)}. "
                    f"Only teaching_notes[{index}] may change in this list. Keep all other notes unchanged.")
        if attempts > retries:
            raise UnverifiedAudit(feedback)


def pending_empirical_reviews(out_dir: Path, specs, records):
    """Compare applied B4 drafts with the last reviewed versions, including after a restarted run."""
    pending = []
    for spec in specs:
        sid = spec["session_id"]
        path = out_dir / "edit_reviews" / f"{sid}.json"
        if not path.exists():
            pending.append(sid)
            continue
        state = read_json(path)
        context = state["source"]["context"]
        if (state["pending"] is not None or state["rounds"][-1]["verdict"]["decision"] != "pass"
                or context.get("verify_lesson") != VERIFY_LESSON or context["prompt"] != DIAGNOSE_SESSION):
            pending.append(sid)
            continue
        reviewed = state["rounds"][-1]["candidate"]
        if reviewed[sid] != records[sid] or any(
            s["session_id"] not in reviewed or _lesson(reviewed[s["session_id"]]) != _lesson(records[s["session_id"]])
            for s in _dependencies(spec, specs)
        ):
            pending.append(sid)
    return pending


async def run_empirical_repair(
    client, judge_client, *, out_dir: Path, session_id: str, specs: list[SessionSpec],
    records: dict[str, SessionRecord], evidence: CalibrationEvidence | ProbeEvidence, refresh,
    max_validation_retries: int = 3,
):
    """Audit one session and return approved record changes, evidence and dependent sessions to review.

    Supply a zero-memory ProbeEvidence for learning or full CalibrationEvidence for terminal.
    refresh(spec, records, *, focused_only) returns the same shape for a changed opening,
    or just a focused ProbeEvidence for a changed lesson. Use the input-bound probe cache.
    Apply changed_records before processing the next session in this workflow.
    """
    sid = session_id
    by_id = {s["session_id"]: s for s in specs}
    spec = by_id[sid]
    learning = _dependencies(spec, specs)
    subjects = [spec, *learning]
    draft = {s["session_id"]: records[s["session_id"]] for s in subjects}
    path = out_dir / "edit_reviews" / f"{sid}.json"
    original = validate_evidence(spec, draft[sid], evidence)
    context = dict(specs=subjects, evidence=original, prompt=DIAGNOSE_SESSION, verify_lesson=VERIFY_LESSON,
                   models=[getattr(c, "model", None) for c in (client, judge_client)])

    def validate_candidate(candidate):
        fields(candidate, draft.keys(), "B4 empirical records")
        for key, record in candidate.items():
            require(validate_session_record(by_id[key], record) == record, f"{key}: expected normalized record")
        return candidate

    def validate_verdict(value):
        fields(value, {"decision", "diagnosis", "evidence", "regrades"}, "empirical verdict")
        require((value["decision"] == "pass") == (value["diagnosis"]["action"] == "accept"),
                "empirical verdict disagrees with diagnosis")
        return value

    async def edit(current, history):
        candidate = current["candidate"]
        verdict = current["verdict"]
        diagnosis = verdict["diagnosis"]
        target = diagnosis.get("session_id", sid)
        before = candidate[target]
        if diagnosis["action"] == "teaching":
            sources = teaching_sources(spec, verdict["evidence"], learning)
            index = sources[diagnosis["dimension_id"]]["note_index"]
            result = await _edit_lesson(client, by_id[target], before, diagnosis["findings"], index,
                                        max_validation_retries)
        else:
            result = await edit_b4_session(client, by_id[target], before, diagnosis["findings"],
                                           max_validation_retries=max_validation_retries)
        if "unresolved" in result:
            return result
        candidate[target] = result["record"]
        return dict(record=candidate, summary=result["summary"])

    async def judge(pending, history):
        candidate = pending["candidate"]
        current = candidate[sid]
        if "summary" in pending or "unresolved" in pending:
            before = history[-1]["candidate"]
            observed = deepcopy(history[-1]["verdict"]["evidence"])
        else:
            before, observed = draft, deepcopy(original)
        if current["prompt"]["initial_prompt"] != before[sid]["prompt"]["initial_prompt"]:
            refreshed = await refresh(spec, {**records, **candidate}, focused_only=False)
            observed = validate_evidence(spec, current, refreshed)
        else:
            if spec["phase"] == "terminal" and any(
                _lesson(before[key]) != _lesson(candidate[key]) for key in candidate if key != sid
            ):
                observed["focused"] = await refresh(spec, {**records, **candidate}, focused_only=True)
            await update_rubric_scores(judge_client, spec, current, observed,
                                       out_dir / "scores" / f"{sid}-{len(history)}", max_validation_retries)
            validate_evidence(spec, current, observed if spec["phase"] == "terminal" else observed["zero_memory"])
        if spec["phase"] == "terminal" and "related_learning" in observed["focused"]["inputs"]:
            require(observed["focused"]["inputs"]["related_learning"] ==
                    [_lesson(candidate[s["session_id"]]) for s in learning], "stale focused learning evidence")
        return await review_round(judge_client, spec=spec, learning=learning, pending=pending, history=history,
                                  evidence=observed, out_dir=out_dir, retries=max_validation_retries)

    state = await run_audit(
        path, category="b4_empirical", subject_id=sid, draft=draft, judge=judge, edit=edit,
        validate_candidate=validate_candidate, validate_verdict=validate_verdict, context=context,
    )
    approved = state["rounds"][-1]
    changed = {key: value for key, value in approved["candidate"].items() if value != draft[key]}
    lessons = {key for key in changed if by_id[key]["phase"] == "learning"
               and _lesson(draft[key]) != _lesson(changed[key])}
    stale = [s["session_id"] for s in specs if s["session_id"] != sid and (
        s["session_id"] in lessons or any(t["session_id"] in lessons for t in _dependencies(s, specs))
    )]
    observed = approved["verdict"]["evidence"]
    return dict(changed_records=changed, edits_used=state["edits_used"], review_required=stale,
                evidence=observed if spec["phase"] == "terminal" else observed["zero_memory"])
