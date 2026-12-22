from benchmark.data import read_json, require

from .b1_domains import _load_checkpoint, b1_prompt_digest
from .b2_final import (
    _approval, _audit_prompt_digest, _validate_b2_audit, approved_b1, b2_edit_budget, build_workflow_markdown_input,
)
from .b2_probe import complete_probes
from .b3_audit_history import audit_digest, review_exhausted
from .b3_audit_io import plan_from_outlines, sessions, workflow_intro
from .b3_timeline import LEARNING_OUTPUT
from .b4_publish import digest
from .pipeline import compile_blueprint, validate_workflow_retention


def _live_b2(directory, source, workflow, finals, prober, level):
    wid = workflow["workflow_id"]
    receipt = read_json(directory / f"b2_{wid}_audit.json")
    prompt = build_workflow_markdown_input(source, workflow, level=level)
    require(receipt["pending"] is None and receipt["rounds"]
            and receipt["audit_prompt_digest"] == _audit_prompt_digest(prompt, prober, level=level),
            f"{wid}: missing or stale B2 approval")
    last = receipt["rounds"][-1]
    _validate_b2_audit(last["audit"], last["candidate"])
    used, limit = b2_edit_budget(receipt["rounds"], level=level)
    require(used == receipt["edits_used"] and used <= limit, f"{wid}: invalid B2 edit count")
    if wid not in finals and not receipt["audit_passed"]:
        require(used == limit and last["audit"]["decision"] == "revise",
                f"{wid}: missing workflow without exhausted B2 review")
        return None
    b2 = read_json(directory / f"b2_{wid}.json")
    require(receipt["audit_passed"] and complete_probes(last)
            and _approval(last, wid) == (b2, receipt.get("cleared_earlier_prefer")),
            f"{wid}: B2 approval differs from candidate")
    return b2


def check_workflow_approvals(directory, raw, blueprint, prober, *, level=1, reviewed_digest=None):
    if reviewed_digest is not None:
        source = read_json(directory / "b1_workflows.json")
        groups = {w["workflow_id"]: read_json(directory / f"b2_{w['workflow_id']}.json")
                  for w in source["workflows"]}
        review = read_json(directory / "b2_reviewed.json")
        require(digest(dict(b1=source, b2=groups, review=review)) == reviewed_digest,
                "workflow checkpoints differ from independently reviewed seeds")
    else:
        source = _load_checkpoint(directory / "b1_workflows.json", raw, b1_prompt_digest(level=level), level=level)
        require(source is not None, "stale B1 checkpoint")
    b1 = approved_b1(source, blueprint["b2"])
    validate_workflow_retention(b1, blueprint)
    finals = {row["workflow_id"]: row for row in blueprint["b2"]}
    work = []
    for workflow in source["workflows"]:
        wid = workflow["workflow_id"]
        if level == 2 and not workflow["preferences"]:
            require(wid not in finals, f"{wid}: L2 approval without quoted user choices in B1")
            continue
        b2 = groups[wid] if reviewed_digest is not None else _live_b2(directory, source, workflow, finals, prober, level)
        if b2 is None:
            continue
        audit = read_json(directory / f"b3_{wid}_audit.json")
        require(audit["audit_prompt_digest"] == audit_digest(level=level)
                and audit["b2"] == b2 and audit["intro"] == workflow_intro(b1, workflow),
                f"{wid}: missing or stale B3 approval")
        if wid not in finals:
            require(audit["status"] == "exhausted" and review_exhausted(audit),
                    f"{wid}: missing workflow without exhausted B3 review")
            continue
        require(b2 == finals[wid], f"{wid}: B2 approval differs from candidate")
        require(audit["status"] == "passed", f"{wid}: missing or stale B3 approval")
        outlines = read_json(directory / f"b3_{wid}.json"), read_json(directory / f"b3_terminal_{wid}.json")
        plan = plan_from_outlines(outlines, b2, set(audit["excluded"]), level=level)
        final = audit["rounds"][-1]
        passed = dict(decision="pass", findings=[])
        require(final["candidate"] == plan and final["audit"] == passed, f"{wid}: stale B3 workflow verdict")
        for key, row in sessions(plan).items():
            approved = audit["session_reviews"][final["session_ids"][key]][-1]
            require(approved["audit"] == passed and approved["candidate"] == {
                "query": row["query"], "materials": row["materials"],
            }, f"{wid} {key}: stale B3 session verdict")
        work.append((b2, *outlines))
    require(compile_blueprint(raw["pid"], b1, work, level=level) == blueprint == read_json(directory / "blueprint.json"),
            "blueprint does not match approved workflow checkpoints")
    learning = dict(pid=raw["pid"], **{key: blueprint[key] for key in LEARNING_OUTPUT})
    require(read_json(directory / "b3_learning.json") == learning, "stale B3 learning timeline")
