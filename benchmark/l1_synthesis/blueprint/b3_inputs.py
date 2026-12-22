from itertools import islice

from benchmark.data import require

from .common import fields, is_text, normalized, profile_section


def workflow_dimensions(b1, b2_list):
    definitions = {w["workflow_id"]: w for w in b1["workflows"]}
    dimensions = {row["workflow_id"]: {dim["dimension_id"]: dim for dim in row["dimensions"]} for row in b2_list}
    require(definitions.keys() == dimensions.keys() and len(dimensions) == len(b2_list),
            "workflow finals must cover every workflow exactly once")
    return definitions, dimensions


def _target_workflow_markdown(workflow: dict) -> str:
    matters = "\n".join(f"- {matter}" for matter in workflow["typical_matters"])
    return (
        f"## Target Workflow\n- Name: {workflow['name']}\n- Deliverable: {workflow['deliverable']}"
        f"\n\n### Typical matters\n{matters}"
    )


def _preferences_markdown(b2_workflow: dict) -> str:
    return "\n\n".join(
        f"### [{index}] {dim['dimension_id']}\n- Scope: {dim['scope']}\n- Prefer: {dim['prefer']}"
        + (f"\n- Earlier Prefer: {dim['earlier_prefer']}" if dim.get("earlier_prefer") is not None else "")
        for index, dim in enumerate(b2_workflow["dimensions"], 1)
    )


def _trigger_combinations_markdown(b2_workflow: dict) -> str:
    seen_combos = []
    for item in b2_workflow["queries"]:
        combo = sorted({entry["index"] for entry in item["triggered_preferences"]})
        if combo not in seen_combos:
            seen_combos.append(combo)
    combos = "\n".join(
        f"- Pattern {idx}: active preferences {', '.join(str(i) for i in combo)}"
        for idx, combo in enumerate(seen_combos, 1)
    )
    return f"## Reference Trigger Combinations\n{combos}"


def generation_prompts(level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint import prompts
    else:
        from . import b3_prompts as prompts
    return prompts


def _source_samples(b1, workflow):
    materials = b1.get("materials_by_ref", {})
    available = ((ref, text) for ref in workflow.get("session_refs", ()) for text in materials.get(ref, ()))
    samples = [f"[{ref}]\n{text if len(text) <= 600 else text[:599] + '…'}" for ref, text in islice(available, 2)]
    if not samples:
        return []
    return ["## Source Artifact Reference Samples\nUse these only to understand the type of work and source. "
            "Write original materials with fresh facts and an open choice.\n\n" + "\n\n".join(samples)]


def build_timeline_markdown_input(b1: dict, workflow: dict, b2_workflow: dict) -> str:
    return "\n\n".join([
        profile_section(b1["profile"], "User Role"),
        _target_workflow_markdown(workflow),
        f"## Final Preferences\n{_preferences_markdown(b2_workflow)}",
        _trigger_combinations_markdown(b2_workflow),
        *_source_samples(b1, workflow),
    ])


def build_terminal_markdown_input(b1: dict, workflow: dict, b2_workflow: dict, b3_workflow: dict, *,
                                  extra_used_queries: set[str] | frozenset[str] = frozenset()) -> str:
    prior_lines = [
        f"### [S{session['workflow_step']}]\n- Query: {session['query']}"
        + (f"\n- Materials: {materials}" if (materials := session["materials"]) is not None else "")
        for session in b3_workflow["sessions"]
    ]
    sections = [
        "## Prior Learning Sessions\n" + "\n\n".join(prior_lines),
        profile_section(b1["profile"], "User Role"),
        _target_workflow_markdown(workflow),
        f"## Final Preferences\n{_preferences_markdown(b2_workflow)}",
        _trigger_combinations_markdown(b2_workflow),
    ]
    if extra_used_queries:
        sections.append("## Other Workflow Queries to Avoid Repeating\n" + "\n".join(sorted(extra_used_queries)))
    sections.extend(_source_samples(b1, workflow))
    return "\n\n".join(sections)


def check_public_requests(rows, b2, level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint.policy import check_public_text

        ids = {dim["dimension_id"] for dim in b2["dimensions"]}
        for row in rows:
            check_public_text(row["query"], ids)
            if row["materials"] is not None:
                check_public_text(row["materials"], ids)


def validate_request(row, label, used_queries, *, with_uses=False):
    fields(row, {"query", "materials", "dimensions"} | ({"uses"} if with_uses else set()), label)
    require(is_text(row["query"]), f"{label}: empty query")
    query = normalized(row["query"])
    require(query not in used_queries, f"{label}: duplicate query repeats a learning session or another terminal session")
    used_queries.add(query)
    require(row["materials"] is None or is_text(row["materials"]),
            f"{label}: materials must be a non-empty string or null")


def enrich_outlines(value, wid):
    return dict(workflow_id=wid, sessions=[
        dict(row, workflow_step=step, dimensions=[
            dict(slot, dimension_id=f"{wid}_{slot['index']}") for slot in row["dimensions"]
        ])
        for step, row in enumerate(value["sessions"], 1)
    ])


def raw_outlines(value, wid, *, with_uses=False):
    fields(value, {"workflow_id", "sessions"}, f"{wid} checkpoint")
    require(value["workflow_id"] == wid and isinstance(value["sessions"], list), f"{wid}: invalid checkpoint")
    sessions = []
    for step, row in enumerate(value["sessions"], 1):
        fields(row, {"workflow_step", "query", "materials", "dimensions"} | ({"uses"} if with_uses else set()),
               f"{wid} session")
        require(type(row["workflow_step"]) is int and row["workflow_step"] == step
                and isinstance(row["dimensions"], list), f"{wid}: invalid step or dimensions")
        slots = []
        for slot in row["dimensions"]:
            fields(slot, {"dimension_id", "index", "state"}, f"{wid} checkpoint dimension")
            require(slot["dimension_id"] == f"{wid}_{slot['index']}", f"{wid}: invalid dimension ID")
            slots.append(dict(index=slot["index"], state=slot["state"]))
        sessions.append(dict(query=row["query"], materials=row["materials"], dimensions=slots))
        if with_uses:
            sessions[-1]["uses"] = row["uses"]
    return dict(sessions=sessions)
