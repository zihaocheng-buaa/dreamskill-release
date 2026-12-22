"""Load independently reviewed B1/B2 records for an explicitly selected seed directory."""

from benchmark.data import read_json, require, write_json

from .b1_domains import _preferences, _workflows, domain_prefixes
from .b2_final import _unpack_raw_candidate, _validate_query_coverage
from .b4_publish import digest
from .common import fields, is_text, strings


def load_reviewed_seeds(path, raw, *, level):
    package = read_json(path)
    fields(package, {"data", "review"}, "reviewed seeds")
    data, review = package["data"], package["review"]
    fields(data, {"pid", "level", "source_digest", "workflows", "b2"}, "seed data")
    require(type(data["level"]) is int and data["level"] == level
            and type(data["pid"]) is type(raw["pid"]) and data["pid"] == raw["pid"],
            "seed level or persona differs from source")
    require(data["source_digest"] == digest(raw), "seed conversations differ from source")
    sessions = raw["sessions"]
    require(all(t["ref"] not in sessions for t in raw["withdrawn_topics"]), "withdrawn seed conversation")
    workflows, groups = data["workflows"], data["b2"]
    assigned = _workflows(workflows, sessions.keys(), compiled=True)
    require(isinstance(groups, list) and len(groups) == len(workflows), "expected one B2 group per seed workflow")

    fields(review, {"author", "reviewer", "approved_digest", "workflows"}, "seed review")
    require(is_text(review["author"]) and is_text(review["reviewer"]) and review["author"] != review["reviewer"],
            "seed review needs a separate reviewer")
    require(review["approved_digest"] == digest(data), "seed data differs from reviewed version")
    decisions = review["workflows"]
    require(isinstance(decisions, list) and len(decisions) == len(workflows), "incomplete seed review")
    for workflow, group, row in zip(workflows, groups, decisions, strict=True):
        wid = workflow["workflow_id"]
        refs = workflow["session_refs"]
        _preferences(workflow["preferences"], wid, sessions, {ref: ref for ref in refs}, compiled=True)
        if level == 2:
            require(workflow["preferences"], f"{wid}: L2 seed requires quoted user choices")
            if raw.get("required_domain_prefixes"):
                require(len(domain_prefixes(refs)) == 1, f"{wid}: mixed seed domains")
        _validate_query_coverage(_unpack_raw_candidate(group, wid, level=level))
        fields(row, {"workflow_id", "challenge", "findings", "resolution", "decision"}, f"{wid} seed review")
        require(row["workflow_id"] == wid and row["decision"] == "accept" and is_text(row["challenge"]),
                f"{wid}: missing independent review or unresolved workflow")
        strings(row["findings"], f"{wid} findings", minimum=0)
        require(is_text(row["resolution"]) if row["findings"] else row["resolution"] is None,
                f"{wid}: record how review findings were resolved")

    b1 = dict(pid=raw["pid"], profile=raw["profile"], workflows=workflows, other_sessions=sorted(sessions.keys() - assigned))
    if raw.get("materials_by_ref"):
        b1["materials_by_ref"] = raw["materials_by_ref"]
    return dict(b1=b1, b2={g["workflow_id"]: g for g in groups}, review=review)


def save_reviewed_seeds(directory, seeds):
    write_json(directory / "b1_workflows.json", seeds["b1"])
    for wid, group in seeds["b2"].items():
        write_json(directory / f"b2_{wid}.json", group)
    write_json(directory / "b2_reviewed.json", seeds["review"])
