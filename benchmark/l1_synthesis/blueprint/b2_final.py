import json
from collections import Counter
from hashlib import sha256

from benchmark.data import read_json, require, write_json

from .b2_probe import _resolve_probe_client, complete_probes, probe_candidate, probe_key, probe_markdown
from .common import (
    InsufficientSource, ask_checked, fields, gather_approved_workflows, is_text, normalized, profile_section, strings,
)
from .contracts import (
    MAX_AUDIT_REVISIONS, UnverifiedAudit, WorkflowReviewExhausted, compute_unified_field_diffs, validate_b2_workflow,
)
from .probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from .prompts import AUDIT_B2_WORKFLOW, B2_EDIT_FOCUS, EDIT_B2_WORKFLOW, WORKFLOW_FINAL


PREFERENCE_FIELDS = {"scope", "prefer", "earlier_prefer"}
FINAL_FIELDS = {"preferences", "queries"}
AUDIT_FIELDS = {
    "decision", "dimension_findings", "coherence_ok", "coherence_finding", "query_findings", "revision_instructions",
}


class B2RevisionRequired(WorkflowReviewExhausted):
    def __init__(self, workflow_id, instructions):
        super().__init__(f"{workflow_id}: B2 audit still requires revision")
        self.workflow_id = workflow_id
        self.instructions = instructions


def _workflow_prompts(level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint import b2_prompts as l2

        return l2.WORKFLOW_FINAL, l2.EDIT_B2_WORKFLOW, l2.AUDIT_B2_WORKFLOW, l2.B2_EDIT_FOCUS
    return WORKFLOW_FINAL, EDIT_B2_WORKFLOW, AUDIT_B2_WORKFLOW, B2_EDIT_FOCUS


def build_workflow_markdown_input(b1, workflow, *, level=1, review=False):
    matters = "\n".join(f"- {matter}" for matter in workflow["typical_matters"])
    sections = [
        profile_section(b1["profile"], "User Role"),
        f"## Target Workflow\n- Name: {workflow['name']}\n- Deliverable: {workflow['deliverable']}"
        f"\n\n### Typical matters\n{matters}",
    ]
    others = [other for other in b1.get("workflows", ()) if other.get("workflow_id") != workflow.get("workflow_id")]
    if others:
        siblings = "\n".join(f"- {other['name']}: {other['deliverable']}" for other in others)
        sections.append(f"## Other Workflows for This User\n{siblings}")
    if workflow.get("preferences"):
        seeds = []
        if level == 2:
            for seed in workflow["preferences"]:
                if not review:
                    seeds.append(f"- {seed['statement']}")
                for item in seed["evidence"]:
                    quote = json.dumps(item["quote"], ensure_ascii=False)
                    seeds.append(f"  - User [{item['ref']}, turn {item['turn']}]: {quote}")
            if review:
                seeds = sorted(set(seeds))
        else:
            seeds = [f"- [P{index}] {seed['statement']}" for index, seed in enumerate(workflow["preferences"], 1)]
        sections.append("## Seed Preferences\n" + "\n".join(seeds))
    return "\n\n".join(sections)


def _enrich(value, wid):
    dimensions = [dict(pref, index=i, dimension_id=f"{wid}_{i}") for i, pref in enumerate(value["preferences"], 1)]
    return dict(workflow_id=wid, dimensions=dimensions, queries=value["queries"])


def _unpack_raw_candidate(value, wid, *, level=1):
    fields(value, {"workflow_id", "dimensions", "queries"}, f"{wid} checkpoint")
    require(value["workflow_id"] == wid, f"{wid}: invalid checkpoint workflow_id")
    validate_b2_workflow(value, level=level)
    return dict(preferences=[{k: d[k] for k in ("scope", "prefer", "earlier_prefer")} for d in value["dimensions"]],
                queries=value["queries"])


def _validate_final(value, wid, *, level=1):
    fields(value, FINAL_FIELDS, "workflow final")
    preferences = value["preferences"]
    minimum = 1 if level == 2 else 2
    require(isinstance(preferences, list) and len(preferences) >= minimum,
            "preferences: expected a non-empty list" if level == 2 else "preferences: expected at least two preferences")
    for index, pref in enumerate(preferences, 1):
        fields(pref, PREFERENCE_FIELDS, f"preference {index}")
    validate_b2_workflow(_enrich(value, wid), level=level)
    _validate_query_coverage(value)
    return value


def _validate_query_coverage(value):
    bundles = [{r["index"] for r in q["triggered_preferences"]} for q in value["queries"]]
    count = len(value["preferences"])
    seen_prefers, seen_queries = set(), set()
    for index, pref in enumerate(value["preferences"], 1):
        p_norm = normalized(pref["prefer"])
        require(p_norm not in seen_prefers, f"preference {index}: duplicate prefer")
        seen_prefers.add(p_norm)
    for index, item in enumerate(value["queries"], 1):
        q_norm = normalized(item["query"])
        require(q_norm not in seen_queries, f"query {index}: duplicate query")
        seen_queries.add(q_norm)
    counts = Counter(idx for bundle in bundles for idx in bundle)
    expected_all = set(range(1, count + 1))
    require(counts.keys() == expected_all,
            f"queries must cover every preference; missing {sorted(expected_all - counts.keys())}")
    if count >= 2:
        multi_covered = {idx for bundle in bundles if len(bundle) >= 2 for idx in bundle}
        require(multi_covered == expected_all,
                f"queries must combine every preference inside a multi-preference bundle; isolated {sorted(expected_all - multi_covered)}")
        min_peak = 3 if count >= 4 else 2
        require(max(map(len, bundles)) >= min_peak,
                f"queries must include a high-density bundle combining at least {min_peak} preferences")
    under_probed = sorted(idx for idx, hits in counts.items() if hits < 2)
    require(not under_probed, f"queries must test every preference in at least two distinct queries; under-tested {under_probed}")
    singletons = [idx for bundle in bundles if len(bundle) == 1 for idx in bundle]
    require(count == 1 or len(singletons) == len(set(singletons)), "queries: repeated single-preference active set")


def _final_rules_pass(audit):
    return audit["coherence_ok"] and not audit["query_findings"] and all(
        f["status"] == "pass" and not f["hit_queries"] for f in audit["dimension_findings"]
    )


def _validate_b2_audit(value, candidate):
    fields(value, AUDIT_FIELDS, "workflow audit")
    decision = value["decision"]
    require(decision in ("pass", "revise"), "decision: expected pass or revise")
    findings = value["dimension_findings"]
    preferences = candidate["preferences"]
    require(isinstance(findings, list) and len(findings) == len(preferences),
            "dimension_findings: expected one finding per preference")
    for index, finding in enumerate(findings, 1):
        label = f"dimension finding {index}"
        fields(finding, {"index", "status", "reason", "earlier_status", "hit_queries"}, label)
        require(type(finding["index"]) is int and finding["index"] == index,
                f"{label}: expected matching index in preference order")
        require(finding["status"] in ("pass", "revise", "drop_or_merge") and is_text(finding["reason"]),
                f"{label}: invalid status or reason")
        earlier = preferences[index - 1]["earlier_prefer"]
        allowed = ("not_applicable",) if earlier is None else ("pass", "drop")
        require(finding["earlier_status"] in allowed, f"{label}: earlier_status must be one of {allowed}")
        active = {i for i, q in enumerate(candidate["queries"], 1)
                  if any(t["index"] == index for t in q["triggered_preferences"])}
        hits = finding["hit_queries"]
        require(isinstance(hits, list) and all(type(i) is int and i in active for i in hits)
                and len(set(hits)) == len(hits), f"{label}: hit_queries must be unique query numbers from {sorted(active)}")
        require(not hits or finding["status"] != "pass",
                f"{label}: hit_queries require revise or drop_or_merge, even when the workflow needs revision")
    coherence_ok = value["coherence_ok"]
    require(type(coherence_ok) is bool and is_text(value["coherence_finding"]),
            "coherence: expected a boolean and a non-empty finding")
    strings(value["query_findings"], "query_findings", minimum=0)
    instructions = value["revision_instructions"]
    clean = _final_rules_pass(value)
    if decision == "pass":
        require(clean and instructions is None, "pass requires clean findings, empty hit_queries and null revision_instructions")
    else:
        require(not clean and is_text(instructions),
                "revise requires at least one issue with final rules, coherence or queries and non-empty "
                "revision_instructions. If only the earlier practice fails, use pass and null instructions.")
    return value


def _approval(row, wid):
    audit = row["audit"]
    if audit["decision"] != "pass" or not _final_rules_pass(audit):
        return None, None
    result = _enrich(row["candidate"], wid)
    for finding, dim in zip(audit["dimension_findings"], result["dimensions"], strict=True):
        if finding["earlier_status"] == "drop":
            cleared = dict(index=dim["index"], earlier_prefer=dim["earlier_prefer"])
            dim["earlier_prefer"] = None
            return result, cleared
    return result, None


def _audit_prompt_digest(markdown, prober, *, level=1):
    probe = None if prober is None else [
        NOSKILL_TURN1_SYSTEM_PROMPT,
        getattr(prober, "model", None),
        getattr(prober, "reasoning_effort", getattr(prober, "effort", None)),
        getattr(prober, "max_tokens", None),
        str(getattr(getattr(prober, "api", None), "base_url", "") or ""),
    ]
    contract = [*_workflow_prompts(level), probe, markdown]
    return sha256(json.dumps(contract, ensure_ascii=False).encode()).hexdigest()[:16]


def _candidate_markdown(candidate):
    return f"```json\n{json.dumps(candidate, ensure_ascii=False, indent=2)}\n```"


def _review_history(rounds, current):
    rules = current["candidate"]["preferences"]
    choices = {rule["prefer"]: i for i, rule in enumerate(rules, 1)}
    queries = [probe_key(q["query"]) for q in current["candidate"]["queries"]]
    parts = []
    retained_hits = []
    for number, row in enumerate([*rounds, current], 1):
        if "unified_diff" in row:
            parts.append(f"## Editor Summary or Objection\n{row.get('summary') or row['unresolved']}")
            parts.append(f"## Actual Changes\n{row['unified_diff'] or 'The candidate is unchanged.'}")
        if row is current:
            break
        old = row["candidate"]
        findings = row["audit"]["dimension_findings"]
        parts.append(f"### Review {number} (numbers refer to this draft only)")
        for i, (rule, finding) in enumerate(zip(old["preferences"], findings, strict=True), 1):
            label = f"current P{rules.index(rule) + 1}" if rule in rules else rule["prefer"]
            parts.append(f"P{i}: {label}")
            if finding["hit_queries"]:
                hits = ", ".join(f"Q{q}" for q in finding["hit_queries"])
                if rule["prefer"] in choices:
                    index = choices[rule["prefer"]]
                    requests = [f"Q{q}: {old['queries'][q - 1]['query']}" for q in finding["hit_queries"]]
                    retained_hits.extend([f"### Current P{index} matched in review {number} (P{i}, {hits})",
                                          *requests, finding["reason"]])
                elif number < len(rounds):
                    parts.append(f"Earlier hit for P{i} on {hits}: {finding['reason']}")
        for i, item in enumerate(old["queries"], 1):
            query = probe_key(item["query"])
            label = f"current Q{queries.index(query) + 1}" if query in queries else "changed or removed"
            triggers = ", ".join(f"P{t['index']}" for t in item["triggered_preferences"])
            parts.append(f"Q{i} ({triggers}): {label}")
        if number == len(rounds):
            parts.append("## Previous Audit\n" + _candidate_markdown([row["audit"]]))
        else:
            parts.append(row["audit"]["revision_instructions"] or "Passed.")
    if retained_hits:
        parts.append("## Prior blind hits on retained choices\n"
                     "Apply the current scope to each original request below. Explain any exclusion or test defect. "
                     "If the original hit still holds, the rule needs revision even when the new example misses. "
                     "Use only current requests in hit_queries.")
        parts.extend(retained_hits)
    return "\n".join(parts)


def b2_edit_budget(rounds, limit=MAX_AUDIT_REVISIONS, *, level=1):
    edits = [r for r in rounds if "summary" in r or "unresolved" in r]
    if limit == MAX_AUDIT_REVISIONS and len(edits) >= limit:
        audit = edits[limit - 1]["audit"]
        minimum = 1 if level == 2 else 2
        if audit["decision"] == "revise" and sum(f["status"] == "pass" for f in audit["dimension_findings"]) >= minimum:
            limit += 1
    return len(edits), limit


def _edit_context(used, regular, focus_by_round, *, editor=False):
    remaining = max(0, regular - used)
    if remaining:
        focus = focus_by_round["regular"][used]
    elif used == regular == MAX_AUDIT_REVISIONS:
        focus = focus_by_round["targeted" if editor else "review"]
    else:
        focus = focus_by_round["final"]
    return f"\n\n## Edit budget\nRegular edits remaining: {remaining}. {focus}"


def _audit_view(candidate, level):
    if level == 1:
        return candidate
    queries = [dict(query=q["query"], triggered_preferences=[t["index"] for t in q["triggered_preferences"]])
               for q in candidate["queries"]]
    preferences = [dict(index=index, **rule) for index, rule in enumerate(candidate["preferences"], 1)]
    return dict(preferences=preferences, queries=queries)


def _validate_edit(value, before, wid, *, level=1):
    if "unresolved" in value:
        _validate_final(before, wid, level=level)
        fields(value, {"unresolved"}, "objection")
        require(is_text(value["unresolved"]), "expected a specific objection")
        return dict(candidate=before, unresolved=value["unresolved"], unified_diff="")
    fields(value, {"record", "summary"}, "edit")
    require(is_text(value["summary"]), "expected an edit summary")
    candidate = _validate_final(value["record"], wid, level=level)
    diff = compute_unified_field_diffs(_audit_view(before, level), _audit_view(candidate, level))
    require(diff, "empty edit requires an unresolved reason")
    return dict(candidate=candidate, summary=value["summary"], unified_diff=diff)


async def run_b2_workflow(client, b1: dict, workflow: dict,
                          *, max_validation_retries: int = 3, audit_client=None, max_audit_revisions: int = MAX_AUDIT_REVISIONS,
                          empirical_feedback=None, force: bool = False, previous=None, probe_client=None,
                          retained_b1=None, level=1) -> dict:
    wid = workflow["workflow_id"]
    path = client.output / f"b2_{wid}.json"
    audit_path = client.output / f"b2_{wid}_audit.json"
    require(type(max_audit_revisions) is int and 0 <= max_audit_revisions <= MAX_AUDIT_REVISIONS,
            f"max_audit_revisions must be between 0 and {MAX_AUDIT_REVISIONS}")
    if level == 2 and not workflow["preferences"]:
        raise InsufficientSource(f"{wid}: no quoted user choices in B1")
    generate_prompt, edit_prompt, audit_prompt, focus = _workflow_prompts(level)
    markdown = build_workflow_markdown_input(b1, workflow, level=level)
    review_input = build_workflow_markdown_input(b1, workflow, level=level, review=True) if level == 2 else markdown
    prober = _resolve_probe_client(client, audit_client, probe_client)
    digest = _audit_prompt_digest(markdown, prober, level=level)
    if empirical_feedback is not None:
        feedback = empirical_feedback if isinstance(empirical_feedback, str) else json.dumps(
            empirical_feedback, ensure_ascii=False, indent=2, allow_nan=False,
        )
        markdown += f"\n\n## Empirical Feedback\n{feedback}"
        review_input += f"\n\n## Empirical Feedback\n{feedback}"

    receipt = read_json(audit_path) if audit_path.exists() else {}
    require(isinstance(receipt, dict), f"{wid}: invalid B2 audit checkpoint")
    matches = receipt.get("audit_prompt_digest") == digest
    if not matches and retained_b1 is not None:
        retained = build_workflow_markdown_input(retained_b1, workflow, level=level)
        matches = receipt.get("audit_prompt_digest") == _audit_prompt_digest(retained, prober, level=level)
    fresh = force and previous is None
    if previous is not None and (receipt.get("pending") is not None or (
        not receipt.get("audit_passed") and receipt.get("rounds")
    )):
        require(previous == receipt.get("previous"), f"{wid}: cannot replace an unfinished audit draft")
    same_feedback = empirical_feedback is None or receipt.get("empirical_feedback") == empirical_feedback
    candidate = None
    if previous is not None or (not fresh and path.exists()):
        saved = previous if previous is not None else read_json(path)
        candidate = _unpack_raw_candidate(saved, wid, level=level)
    instructions = ""
    if previous is not None or (matches and receipt["audit_passed"] and candidate is not None):
        try:
            _validate_final(candidate, wid, level=level)
        except ValueError as exc:
            if previous is None:
                raise
            instructions = f"Revise the previous candidate to meet the current requirements. Validation feedback: {exc}"
    else:
        candidate = None
    if matches and receipt["audit_passed"] and candidate is not None and not instructions:
        last = receipt["rounds"][-1]
        if not force and same_feedback and (prober is None or complete_probes(last)):
            _validate_b2_audit(last["audit"], last["candidate"])
            if _approval(last, wid) == (saved, receipt.get("cleared_earlier_prefer")):
                return saved
    if force and candidate is not None and not instructions:
        instructions = "Revise the candidate in response to the supplied feedback."

    if not matches or fresh:
        receipt = dict(audit_prompt_digest=digest, rounds=[], edits_used=0, pending=None)
    if receipt.get("audit_passed") or not receipt["rounds"] and receipt["pending"] is None:
        receipt["previous"] = previous
    receipt.update(empirical_feedback=empirical_feedback, audit_passed=False)
    receipt.pop("cleared_earlier_prefer", None)
    rounds = receipt["rounds"]
    used, limit = b2_edit_budget(rounds, level=level)
    require(type(receipt["edits_used"]) is int and receipt["edits_used"] == used <= limit,
            f"{wid}: invalid saved edit count")
    if receipt["pending"] is not None:
        _validate_final(receipt["pending"]["candidate"], wid, level=level)
    receipt.pop("error", None)
    try:
        while True:
            if receipt["pending"] is None:
                if rounds and rounds[-1]["audit"]["decision"] == "revise":
                    last = rounds[-1]
                    candidate = last["candidate"]
                    instructions = last["audit"]["revision_instructions"]
                if instructions:
                    used, limit = b2_edit_budget(rounds, max_audit_revisions, level=level)
                    if used >= limit:
                        raise B2RevisionRequired(wid, instructions)
                    editor_input = markdown + _edit_context(used, max_audit_revisions, focus, editor=True)
                    last = rounds[-1] if rounds and rounds[-1]["candidate"] == candidate else None
                    if last:
                        editor_input += "\n\n" + _review_history(rounds[:-1], last)
                        findings = {k: v for k, v in last["audit"].items() if k != "revision_instructions"}
                        editor_input += f"\n\n## Current Findings\n{_candidate_markdown(findings)}"
                    editor_input += f"\n\n## Previous Candidate\n{_candidate_markdown(candidate)}"
                    if last and prober is not None and complete_probes(last):
                        editor_input += ("\n\n## Observed Zero-History Replies on Previous Candidate\n"
                                         + probe_markdown(candidate, last["probe_replies"]))
                    editor_input += f"\n\n## Revision Instructions\n{instructions}"
                    pending = await ask_checked(
                        client, f"b2-{wid}-revision-{receipt['edits_used'] + 1}", edit_prompt, editor_input,
                        lambda value: _validate_edit(value, candidate, wid, level=level), max_validation_retries,
                    )
                else:
                    if candidate is None:
                        candidate = await ask_checked(
                            client, f"b2-{wid}-final", generate_prompt, markdown,
                            lambda value: _validate_final(value, wid, level=level), max_validation_retries,
                        )
                    pending = dict(candidate=candidate)
                receipt["pending"] = pending
                write_json(audit_path, receipt)
            pending = receipt["pending"]
            candidate = pending["candidate"]
            after_edit = receipt["edits_used"] + int("unified_diff" in pending)
            audit_input = review_input + _edit_context(after_edit, max_audit_revisions, focus)
            if "unified_diff" in pending:
                if not rounds:
                    audit_input += f"\n\n## Revision Instructions\n{instructions}"
                audit_input += "\n\n" + _review_history(rounds, pending)
            audit_input += f"\n\n## Current Workflow Candidate\n{_candidate_markdown(_audit_view(candidate, level))}"
            if prober is not None:
                await probe_candidate(prober, wid, receipt, audit_path, max_validation_retries)
                audit_input += "\n\n## Current Observed Zero-History Assistant Replies\n" + probe_markdown(
                    candidate, pending["probe_replies"],
                )
            try:
                audit = await ask_checked(
                    audit_client or client, f"b2-{wid}-audit-{len(rounds) + 1}", audit_prompt, audit_input,
                    lambda value: _validate_b2_audit(value, candidate), max_validation_retries,
                )
            except UnverifiedAudit as exc:
                raise UnverifiedAudit(f"{wid}: B2 audit unverified: {exc}") from exc
            pending["audit"] = audit
            rounds.append(pending)
            receipt["pending"] = None
            if "unified_diff" in pending:
                receipt["edits_used"] += 1
            result, cleared = _approval(pending, wid)
            if result is not None:
                receipt["audit_passed"] = True
                if cleared:
                    receipt["cleared_earlier_prefer"] = cleared
                write_json(path, result)
                write_json(audit_path, receipt)
                return result
            write_json(audit_path, receipt)
    except Exception as exc:
        if receipt["pending"] is not None or not rounds or rounds[-1]["audit"]["decision"] == "revise":
            write_json(audit_path, dict(receipt, error=str(exc)))
        raise


def approved_b1(b1, b2_list):
    ids = {row["workflow_id"] for row in b2_list}
    return dict(b1, workflows=[w for w in b1["workflows"] if w["workflow_id"] in ids])


async def run_b2_all(client, b1: dict, *, session_concurrency: int = 16,
                     max_validation_retries: int = 3, audit_client=None, max_audit_revisions: int = MAX_AUDIT_REVISIONS,
                     force: bool = False, probe_client=None, level=1) -> list[dict]:
    async def run(workflow):
        return await run_b2_workflow(
            client, b1, workflow, max_validation_retries=max_validation_retries,
            audit_client=audit_client, max_audit_revisions=max_audit_revisions, force=force,
            probe_client=probe_client, level=level,
        )

    return await gather_approved_workflows(b1["workflows"], run, session_concurrency)
