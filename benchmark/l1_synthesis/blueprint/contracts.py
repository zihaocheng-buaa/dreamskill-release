import json
from copy import deepcopy
from difflib import unified_diff
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from benchmark.data import read_json, require, write_json


MAX_AUDIT_REVISIONS = 3
AUDIT_CATEGORIES = ("b2_workflow", "b3_workflow", "b3_session", "b4_static", "b4_empirical")


class UnverifiedAudit(RuntimeError):
    pass


class QualityFailure(ValueError):
    workflow_id: str | None = None


class WorkflowReviewExhausted(QualityFailure):
    pass


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def fields(value, expected, label):
    require(isinstance(value, dict) and value.keys() == expected,
            f"{label}: expected fields {', '.join(sorted(expected))}")


def compute_unified_field_diffs(before: dict, after: dict) -> str:
    def lines(obj, key):
        if key not in obj:
            return []
        return json.dumps(obj[key], ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).split("\n")

    return "\n".join(
        line
        for key in sorted(before.keys() | after.keys())
        for line in unified_diff(lines(before, key), lines(after, key), f"a/{key}", f"b/{key}", lineterm="")
    )


def _checked_verdict(value, validate):
    try:
        verdict = validate(value)
        require(isinstance(verdict, dict) and verdict.get("decision") in ("pass", "revise"),
                "expected a pass or revise decision")
        return verdict
    except ValueError as exc:
        raise UnverifiedAudit(f"invalid verdict: {exc}") from exc


def _pending_edit(before, result, validate):
    try:
        require(isinstance(result, dict), "expected an edit object")
        if "unresolved" in result:
            require(result.keys() <= {"unresolved", "unified_diff"} and is_text(result["unresolved"]),
                    "unresolved edit requires a reason and no changes")
            return dict(candidate=before, unresolved=result["unresolved"], unified_diff="")
        require({"record", "summary"} <= result.keys() <= {"record", "summary", "unified_diff"}
                and is_text(result["summary"]), "expected the edited record and a summary")
        candidate = validate(result["record"])
        for key in ("workflow_id", "session_id"):
            require(before.get(key) == candidate.get(key), f"edit changed {key}")
        diff = compute_unified_field_diffs(before, candidate)
        require(diff, "empty edit requires an unresolved reason")
        return dict(candidate=candidate, summary=result["summary"], unified_diff=diff)
    except ValueError as exc:
        raise UnverifiedAudit(f"invalid edit: {exc}") from exc


async def run_audit(
    path: Path, *, category: str, subject_id: str, draft: dict, judge, edit,
    validate_candidate, validate_verdict, context=None,
) -> dict:
    """Use one path per category and subject. Judge and Editor each receive the current round and preceding rounds.

    A changed draft or context after approval starts a recheck with the same edit count.
    Both validators return the checked object. The returned checkpoint includes the full approved round.
    """
    require(category in AUDIT_CATEGORIES and is_text(subject_id), "unknown audit category or subject")
    source = dict(draft=validate_candidate(deepcopy(draft)), context=deepcopy(context))
    state = dict(category=category, subject_id=subject_id, source=source, rounds=[], edits_used=0, pending=None)
    if path.exists():
        saved = read_json(path)
        fields(saved, state.keys(), "audit checkpoint")
        require(saved["category"] == category and saved["subject_id"] == subject_id, "audit subject mismatch")
        state = saved
        rounds = state["rounds"]
        require(isinstance(rounds, list) and type(state["edits_used"]) is int
                and state["edits_used"] == sum("summary" in r or "unresolved" in r for r in rounds)
                <= MAX_AUDIT_REVISIONS, "invalid audit edit count")
        draft_changed = state["source"]["draft"] != source["draft"]
        context_changed = state["source"]["context"] != source["context"]
        if draft_changed or context_changed:
            require(state["pending"] is None and rounds and rounds[-1]["verdict"]["decision"] == "pass",
                    "cannot replace an unfinished audit draft")
            approved = rounds[-1]["candidate"]
            if draft_changed:
                pending = dict(candidate=source["draft"], unified_diff=compute_unified_field_diffs(approved, source["draft"]))
            else:
                pending = dict(candidate=deepcopy(approved), unified_diff="")
            state.update(source=source, pending=pending)
            write_json(path, state)
    rounds = state["rounds"]
    while True:
        if state["pending"] is None:
            if not rounds:
                pending = dict(candidate=source["draft"], unified_diff="")
            else:
                last = rounds[-1]
                if last["verdict"]["decision"] == "pass":
                    validate_candidate(last["candidate"])
                    _checked_verdict(last["verdict"], validate_verdict)
                    return state
                if state["edits_used"] == MAX_AUDIT_REVISIONS:
                    raise QualityFailure(f"{category} {subject_id}: still requires revision after {MAX_AUDIT_REVISIONS} edits")
                result = await edit(deepcopy(last), deepcopy(rounds[:-1]))
                pending = _pending_edit(last["candidate"], result, validate_candidate)
            state["pending"] = pending
            write_json(path, state)
        pending = state["pending"]
        validate_candidate(pending["candidate"])
        response = await judge(deepcopy(pending), deepcopy(rounds))
        verdict = _checked_verdict(response, validate_verdict)
        rounds.append(dict(pending, verdict=verdict))
        if "summary" in pending or "unresolved" in pending:
            state["edits_used"] += 1
        state["pending"] = None
        write_json(path, state)


class B2Dimension(TypedDict):
    dimension_id: str
    index: int
    scope: str
    prefer: str
    earlier_prefer: str | None


def validate_b2_dimensions(workflow_id: str, dimensions: list, *, level=1) -> list[B2Dimension]:
    minimum = 1 if level == 2 else 2
    require(is_text(workflow_id) and isinstance(dimensions, list) and len(dimensions) >= minimum,
            "expected a workflow with at least one dimension" if level == 2
            else "expected a workflow with at least two dimensions")
    for index, dim in enumerate(dimensions, 1):
        fields(dim, {"dimension_id", "index", "scope", "prefer", "earlier_prefer"}, "B2 dimension")
        require(type(dim["index"]) is int and dim["index"] == index and dim["dimension_id"] == f"{workflow_id}_{index}",
                "invalid B2 dimension index or ID")
        require(is_text(dim["scope"]) and is_text(dim["prefer"]), "invalid scope or prefer")
        earlier = dim["earlier_prefer"]
        require(level != 2 or earlier is None, "L2 cannot have an earlier preference")
        require(earlier is None or is_text(earlier) and earlier.strip() != dim["prefer"].strip(),
                "expected a distinct earlier_prefer or null")
    require(sum(d["earlier_prefer"] is not None for d in dimensions) <= 1, "at most one earlier_prefer per workflow")
    return dimensions


def validate_b2_workflow(workflow, *, level=1):
    fields(workflow, {"workflow_id", "dimensions", "queries"}, "B2 workflow")
    dimensions = validate_b2_dimensions(workflow["workflow_id"], workflow["dimensions"], level=level)
    queries = workflow["queries"]
    require(isinstance(queries, list) and queries, "expected B2 queries")
    for query in queries:
        fields(query, {"query", "triggered_preferences"}, "B2 query")
        refs = query["triggered_preferences"]
        require(is_text(query["query"]) and isinstance(refs, list) and refs, "invalid B2 query")
        seen = set()
        for ref in refs:
            fields(ref, {"index", "reason"}, "B2 query reference")
            index = ref["index"]
            require(type(index) is int and 1 <= index <= len(dimensions) and index not in seen
                    and is_text(ref["reason"]), "invalid B2 query reference")
            seen.add(index)
    return workflow


def validate_b3_slot(slot, count: int, *, terminal=False):
    fields(slot, {"index", "state"}, "B3 slot")
    require(type(slot["index"]) is int and 1 <= slot["index"] <= count, "invalid B3 dimension index")
    states = ("reuse", "not_applicable") if terminal else ("introduce", "reuse", "replace", "not_applicable")
    require(slot["state"] in states, "invalid B3 state")
    return slot


def resolve_effective_rule(dimension: B2Dimension, *, replaced: bool) -> str:
    earlier = dimension["earlier_prefer"]
    require(not replaced or earlier is not None, "cannot replace a stable preference")
    return dimension["prefer"] if earlier is None or replaced else earlier


def compile_dimension_states(workflows, learning_sessions, terminal_sessions, *, level=1):
    """Derive the ledger and compiled slots in session order, using public IDs for teaching references."""
    dimensions = {w["workflow_id"]: validate_b2_dimensions(w["workflow_id"], w["dimensions"], level=level)
                  for w in workflows}
    ledger = {
        dim["dimension_id"]: dict(dim, workflow_id=wid, introduced_in=None, replaced_in=None,
                                  reused_in=[], not_applicable_in=[], source_session_ids=[])
        for wid, dims in dimensions.items() for dim in dims
    }

    def compile_rows(rows, terminal):
        result = []
        for row in rows:
            sid, wid = row["session_id"], row["workflow_id"]
            require(wid in dimensions and is_text(sid) and is_text(row["public_session_id"]), "invalid session reference")
            slots = []
            seen = set()
            for slot in row["dimensions"]:
                validate_b3_slot(slot, len(dimensions[wid]), terminal=terminal)
                index, state = slot["index"], slot["state"]
                require(index not in seen, f"{sid}: duplicate dimension")
                seen.add(index)
                dim = dimensions[wid][index - 1]
                did = dim["dimension_id"]
                entry = ledger[did]
                sources = entry["source_session_ids"]
                if state == "introduce":
                    require(not sources, f"{did}: duplicate introduction")
                    entry["introduced_in"] = sid
                    sources.append(row["public_session_id"])
                elif state == "replace":
                    require(entry["earlier_prefer"] is not None and entry["replaced_in"] is None and entry["reused_in"],
                            f"{did}: replace requires an earlier rule and prior reuse")
                    entry["replaced_in"] = sid
                    sources.append(row["public_session_id"])
                elif state == "reuse":
                    require(sources, f"{did}: reuse before introduction")
                    if terminal:
                        require(entry["earlier_prefer"] is None or entry["replaced_in"] is not None,
                                f"{did}: terminal before replacement")
                    else:
                        entry["reused_in"].append(sid)
                else:
                    if not terminal:
                        entry["not_applicable_in"].append(sid)
                    sources = []
                slots.append(dict(slot, dimension_id=did, source_session_ids=list(sources)))
                if level == 2 and not terminal and state == "reuse":
                    sources.append(row["public_session_id"])
            result.append(dict(row, dimensions=slots))
        return result

    learning = compile_rows(learning_sessions, False)
    terminal = compile_rows(terminal_sessions, True)
    return dict(dimension_ledger=ledger, learning_sessions=learning, terminal_sessions=terminal,
                final_active_policies={did: entry["prefer"] for did, entry in ledger.items()})


def identity_facts(raw: dict) -> list[str]:
    name = (raw["profile"].get("identity") or {}).get("name")
    return [f"User's name: {name.strip()}"] if is_text(name) else []


class ActiveSlot(TypedDict):
    dimension_id: str
    state: Literal["introduce", "reuse", "replace"]
    scope: str
    prefer: str
    superseded_prefer: str | None
    teaching_note: str | None
    source_session_ids: list[str]


class SessionSpec(TypedDict):
    pid: int | str
    level: NotRequired[Literal[2]]
    session_id: str
    public_session_id: str
    workflow_id: str
    workflow_step: int
    workflow_name: str
    deliverable: str
    query: str
    materials: str | None
    phase: Literal["learning", "terminal"]
    session_kind: str
    voice_samples: NotRequired[list[str]]
    identity_facts: list[str]
    active_facts: list[str]
    active_slots: list[ActiveSlot]
    inactive_slots: list[dict[str, str]]


class PromptRecord(TypedDict):
    initial_prompt: str
    task_goal: str
    on_demand_facts: list[str]


class TaskItem(TypedDict):
    requirement: str


class PersonalizationItem(TaskItem):
    dimension_id: str


class RubricRecord(TypedDict):
    task_items: list[TaskItem]
    personalization_items: list[PersonalizationItem]
    teaching_notes: list[str]


class SessionRecord(TypedDict):
    session_id: str
    prompt: PromptRecord
    rubric: RubricRecord


class SessionBundle(TypedDict):
    spec: SessionSpec
    record: SessionRecord
    approval: dict | None


class ProbeEvidence(TypedDict):
    inputs: dict
    reply: str
    rubric_items: list[dict]
    item_checks: dict[str, dict]


class SwappedCheck(TypedDict):
    rubric_items: list[dict]
    positive_checks: dict[str, dict]
    negative_checks: dict[str, dict]


class CalibrationEvidence(TypedDict):
    session_id: str
    zero_memory: ProbeEvidence
    focused: ProbeEvidence
    positive: ProbeEvidence
    negative: ProbeEvidence
    swapped: SwappedCheck
    superseded: ProbeEvidence | None


CLAUSE_PREFIXES = ("when ", "whenever ", "if ", "while ", "where ")


def _inline_clause(text: str) -> str:
    s = text.strip().rstrip(".")
    if len(s) > 1 and s[0].isupper() and not s[:2].isupper():
        s = s[0].lower() + s[1:]
    return s


def format_teaching_note(op: str, scope: str, rule: str) -> str:
    clause = _inline_clause(scope)
    where = clause if clause.startswith(CLAUSE_PREFIXES) else f"for {clause}"
    if op == "introduce":
        return f"Ongoing habit {where}: {rule}"
    if op == "replace":
        return f"Updated habit {where} (replacing the earlier way of handling this choice): {rule}"
    raise ValueError(f"unsupported teaching_note op {op!r}")


def effective_slot(slot: dict, ledger: dict) -> ActiveSlot:
    did = slot["dimension_id"]
    entry = ledger[did]
    sources = slot["source_session_ids"]
    require(slot["state"] != "not_applicable" and sources, f"{did}: expected an active slot")
    replaced = entry["replaced_in"] is not None and sources[-1] == entry["source_session_ids"][-1]
    rule = resolve_effective_rule(entry, replaced=replaced)
    note = None
    if slot["state"] in ("introduce", "replace"):
        note = format_teaching_note(slot["state"], entry["scope"], rule)
    return dict(dimension_id=did, state=slot["state"], scope=entry["scope"], prefer=rule,
                superseded_prefer=entry["earlier_prefer"] if replaced else None,
                source_session_ids=list(sources), teaching_note=note)
