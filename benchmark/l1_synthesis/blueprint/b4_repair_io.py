from benchmark.data import require

from .audit_io import validate_decision
from .b4_grading import build_eval_rubric_items
from .contracts import CalibrationEvidence, ProbeEvidence, SessionRecord, SessionSpec, fields, is_text


def probe_views(evidence):
    for name in ("zero_memory", "focused", "positive", "negative", "superseded"):
        if evidence.get(name) is not None:
            yield name, evidence[name]
    if "swapped" in evidence:
        swap = evidence["swapped"]
        for name in ("positive", "negative"):
            yield f"swapped_{name}", dict(reply=evidence[name]["reply"], rubric_items=swap["rubric_items"],
                                          item_checks=swap[f"{name}_checks"])


def validate_evidence(spec: SessionSpec, record: SessionRecord, evidence: CalibrationEvidence | ProbeEvidence):
    sid = spec["session_id"]
    items = build_eval_rubric_items(spec, record["rubric"])
    pref_ids = {i["item_id"] for i in items if i["category"] == "personalization"}
    if spec["phase"] == "learning":
        evidence = dict(session_id=sid, zero_memory=evidence)
    else:
        fields(evidence, CalibrationEvidence.__annotations__.keys(), sid)
        require(evidence["session_id"] == sid, "calibration session mismatch")
        replaced = any(s["superseded_prefer"] is not None for s in spec["active_slots"])
        require(replaced == (evidence["superseded"] is not None), "superseded probe mismatch")
        require(all(isinstance(evidence[name], dict) for name in ("focused", "positive", "negative")),
                "incomplete terminal probes")
        swap = evidence["swapped"]
        fields(swap, {"rubric_items", "positive_checks", "negative_checks"}, "swapped")
        criteria = swap["rubric_items"]
        require(isinstance(criteria, list) and all(isinstance(i, dict) and is_text(i.get("item_id"))
                and is_text(i.get("requirement")) for i in criteria), "invalid swapped criteria")
        ids = {i["item_id"] for i in criteria}
        require(len(ids) == len(criteria) and ids == pref_ids and all(
            i.get("category") == "personalization" and "applies_when" in i and i["applies_when"] is None
            for i in criteria),
                "swapped criteria must cover the active dimensions")
    require(isinstance(evidence["zero_memory"], dict), "missing zero-memory probe")
    for name, probe in probe_views(evidence):
        if not name.startswith("swapped_"):
            fields(probe, ProbeEvidence.__annotations__.keys(), name)
            require(isinstance(probe["inputs"], dict)
                    and probe["inputs"].get("initial_prompt") == record["prompt"]["initial_prompt"],
                    f"{name}: stale initial_prompt")
            require(probe["rubric_items"] == items, f"{name}: stale rubric")
            if name == "negative":
                rules = probe["inputs"].get("active_preferences")
                require(isinstance(rules, list) and len(rules) == len(spec["active_slots"]) and all(
                    isinstance(rule, dict) and rule.get("scope") == slot["scope"] and is_text(rule.get("prefer"))
                    for rule, slot in zip(rules, spec["active_slots"], strict=True)), "invalid competing preferences")
        checks = probe["item_checks"]
        require(is_text(probe["reply"]) and isinstance(checks, dict)
                and checks.keys() == {i["item_id"] for i in probe["rubric_items"]},
                f"{name}: incomplete reply or grades")
        for iid, check in checks.items():
            require(isinstance(check, dict) and check.get("item_id") == iid
                    and check.get("status") in ("pass", "fail") and is_text(check.get("reason")),
                    f"{name}: invalid grade for {iid}")
    return evidence


def anomalies(spec, evidence):
    old = {f"P_{s['dimension_id']}" for s in spec["active_slots"] if s["superseded_prefer"] is not None}
    result = []
    for name, probe in probe_views(evidence):
        for iid, check in probe["item_checks"].items():
            expect_fail = iid.startswith("P_") and (
                name in ("zero_memory", "negative", "swapped_positive") or name == "superseded" and iid in old
            )
            expected = "fail" if expect_fail else "pass"
            if check["status"] != expected:
                result.append(dict(probe=name, item_id=iid, expected=expected))
    return result


def teaching_sources(spec, evidence, learning):
    if spec["phase"] != "terminal" or "related_learning" not in evidence["focused"]["inputs"]:
        return {}
    sources = {}
    for slot in spec["active_slots"]:
        did = slot["dimension_id"]
        iid = f"P_{did}"
        if (evidence["focused"]["item_checks"][iid]["status"] != "fail"
                or evidence["positive"]["item_checks"][iid]["status"] != "pass"):
            continue
        for source in learning:
            if (source["phase"] != "learning" or source["workflow_id"] != spec["workflow_id"]
                    or source["public_session_id"] != slot["source_session_ids"][-1]):
                continue
            notes = [s for s in source["active_slots"] if s["state"] in ("introduce", "replace")]
            for index, taught in enumerate(notes):
                if taught["dimension_id"] == did and taught["prefer"] == slot["prefer"]:
                    sources[did] = dict(session_id=source["session_id"], note_index=index)
    return sources


def validate_session_diagnosis(value, *, evidence, sources, issues, rechecked):
    require(isinstance(value, dict) and is_text(value.get("summary")), "diagnosis requires evidence in summary")
    action = value.get("action")
    base = {"action", "summary"}
    if action == "accept":
        fields(value, base, action)
        require(not any(r["probe"] == "positive" and r["item_id"].startswith("P_") for r in issues),
                "resolve the positive preference failure locally before acceptance")
        return value
    if action == "regrade":
        fields(value, base | {"probe", "item_id"}, action)
        key = value["probe"], value["item_id"]
        require(any(key == (r["probe"], r["item_id"]) for r in issues), "regrade one observed anomaly")
        require(key not in rechecked, "item already independently regraded on this answer and criterion")
        return value
    require(action in ("rubric", "prompt", "teaching"), "unknown repair action")
    extra = {"dimension_id", "session_id", "gap"} if action == "teaching" else set()
    fields(value, base | {"findings"} | extra, action)
    targets = {item["item_id"] for item in evidence["zero_memory"]["rubric_items"]} | {"add_task_item"}
    public = {"initial_prompt", "task_goal", "on_demand_facts"}
    if action == "teaching":
        did = value["dimension_id"]
        require(is_text(did) and did in sources and sources[did]["session_id"] == value["session_id"],
                "teaching requires a listed source for the same focused-fail and positive-pass dimension")
        require(is_text(value["gap"]), "explain the missing teaching fact or boundary")
        targets = {"teaching_notes", "initial_prompt"}
    elif action == "prompt":
        targets |= public
    validate_decision(dict(decision="revise", findings=value["findings"]), targets)
    if action == "prompt":
        require(any(f["target"] in public for f in value["findings"]), "identify the affected public field")
    return value
