import re

from benchmark.data import require

from .common import fields, is_text
from .contracts import MAX_AUDIT_REVISIONS


def block(text):
    if text is None:
        return "None"
    size = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, size + 1)
    return f"{fence}\n{text}\n{fence}"


def requested_edits(findings):
    return "\n\n".join(
        f"### [{row['target']}]\n"
        + f"Evidence:\n{block(row['evidence'])}\n"
        + f"Change:\n{block(row['change'])}"
        for row in findings
    )


def validate_decision(value, targets):
    fields(value, {"decision", "findings"}, "audit decision")
    decision, findings = value["decision"], value["findings"]
    require(decision in ("pass", "revise") and isinstance(findings, list)
            and bool(findings) == (decision == "revise"), "audit decision and findings disagree")
    for row in findings:
        fields(row, {"target", "evidence", "change"}, "audit finding")
        require(is_text(row["target"]) and row["target"] in targets,
                f"audit finding references an unknown target {row['target']!r}. Allowed targets: {', '.join(sorted(targets))}")
        require(is_text(row["evidence"]) and is_text(row["change"]), "audit finding requires evidence and change")
    return value


def unresolved(value):
    if isinstance(value, dict) and "unresolved" in value:
        fields(value, {"unresolved"}, "unresolved repair")
        require(is_text(value["unresolved"]), "unresolved repair requires a reason")
        return value["unresolved"]
    return None
