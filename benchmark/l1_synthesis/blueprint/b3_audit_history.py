import json
from hashlib import sha256

from benchmark.data import write_json

from .audit_io import block, requested_edits, validate_decision
from .b3_audit_io import plan_targets
from .common import ask_checked
from .contracts import MAX_AUDIT_REVISIONS, WorkflowReviewExhausted


def _audit_prompts(level):
    if level == 3:
        from benchmark.l3_synthesis.blueprint import b3_prompts as prompts
    elif level == 2:
        from benchmark.l2_synthesis.blueprint import prompts
    else:
        from . import b3_audit_prompts as prompts
    return prompts


def audit_digest(*, level=1):
    p = _audit_prompts(level)
    prompts = (p.AUDIT_B3_WORKFLOW, p.EDIT_B3_OUTLINES, p.AUDIT_B3_SESSION, p.EDIT_B3_SESSION)
    return sha256("\n".join(prompts).encode()).hexdigest()


def edits_used(history):
    return sum("audit" in entry and ("summary" in entry or "unresolved" in entry) for entry in history)


def review_exhausted(receipt):
    rounds = receipt["rounds"]
    if rounds[-1]["audit"]["decision"] == "revise":
        return edits_used(rounds) == MAX_AUDIT_REVISIONS
    return any(
        history[-1]["batch"] == len(rounds) and history[-1]["audit"]["decision"] == "revise"
        and edits_used(history) == MAX_AUDIT_REVISIONS
        for sid in rounds[-1]["session_ids"].values() if (history := receipt["session_reviews"].get(sid))
    )


def review_markdown(history):
    details = []
    start = max((i + 1 for i, row in enumerate(history[:-1]) if row["audit"]["decision"] == "pass"), default=0)
    for number, row in enumerate(history[start:], start + 1):
        if row.get("session_changes"):
            details.append("## Merged session reviews\n" + block(json.dumps(row["session_changes"], ensure_ascii=False)))
        if "summary" in row:
            details.append("## Editor summary\n" + block(row["summary"]))
        if "unresolved" in row:
            details.append("## Editor objection\n" + block(row["unresolved"]))
        if row["unified_diff"]:
            details.append("## unified_diff\n" + block(row["unified_diff"]))
        if number < len(history):
            verdict = json.dumps(row["audit"], ensure_ascii=False)
            details.append(f"### Prior decision {number}\n{block(verdict)}")
    return "\n\n".join(details)


async def audit_rounds(client, auditor, path, receipt, history, label, render, check_edit, retries, *,
                       local=False, level=1):
    p = _audit_prompts(level)
    judge, editor = (p.AUDIT_B3_SESSION, p.EDIT_B3_SESSION) if local else (p.AUDIT_B3_WORKFLOW, p.EDIT_B3_OUTLINES)
    while True:
        current = history[-1]
        if "audit" not in current:
            write_json(path, receipt)
            markdown = render(current) + "\n\n" + review_markdown(history)
            targets = {"query", "materials"} if local else plan_targets(current["candidate"])
            current["audit"] = await ask_checked(
                auditor, f"{label}-audit-{len(history)}", judge, markdown,
                lambda value: validate_decision(value, targets), retries,
            )
            write_json(path, receipt)
        findings = current["audit"]["findings"]
        if not findings:
            return current
        count = edits_used(history)
        if count >= MAX_AUDIT_REVISIONS:
            raise WorkflowReviewExhausted(f"{label}: still requires revision after {count} edits")
        editable = {item["target"] for item in findings}
        markdown = "\n\n".join([
            render(current), review_markdown(history), "## Requested Edits", requested_edits(findings),
        ])
        edited = await ask_checked(
            client, f"{label}-edit-{count + 1}", editor, markdown,
            lambda value: check_edit(value, current, editable), retries,
        )
        if local:
            edited["batch"] = len(receipt["rounds"])
        history.append(edited)
