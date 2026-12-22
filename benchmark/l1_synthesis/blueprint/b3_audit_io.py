import json
from copy import deepcopy

from benchmark.data import require

from .audit_io import block, unresolved
from .b3_inputs import _preferences_markdown, _target_workflow_markdown, check_public_requests, raw_outlines
from .b3_terminal import validate_workflow_terminal
from .b3_timeline import validate_workflow_timeline
from .common import fields, is_text, normalized, profile_section
from .contracts import compile_dimension_states, compute_unified_field_diffs, effective_slot


EMPTY_EDIT_FEEDBACK = (
    'empty edit requires an unresolved objection: return {"unresolved": "<specific objection>"} '
    'when the candidate already satisfies the finding'
)


def workflow_intro(b1, workflow):
    return profile_section(b1["profile"], "User Role") + "\n\n" + _target_workflow_markdown(workflow)


def sessions(plan):
    return {
        f"{phase}/{step}": row
        for phase in ("learning", "terminal")
        for step, row in enumerate(plan[phase]["sessions"], 1)
    }


def query_history(rounds):
    return {
        normalized(row["query"]): (key.split("/")[0], entry["session_ids"][key])
        for entry in rounds
        for key, row in sessions(entry["candidate"]).items()
    }


def _prior_identity(history, phase, query):
    source, identity = history.get(normalized(query), (phase, None))
    require(source == phase, "cannot move a query across phases")
    return identity


def restored_ids(history, plan, current_ids):
    active = set(current_ids.values())
    restored = {}
    for key, row in sessions(plan).items():
        identity = _prior_identity(history, key.split("/")[0], row["query"])
        if identity and identity not in active:
            restored[key] = identity
    require(len(set(restored.values())) == len(restored), "cannot restore the same session twice")
    return restored


def _phase_origins(phase, old, rows, targets, origins):
    positions = {normalized(row["query"]): i for i, row in enumerate(old, 1)}
    matched = [positions.get(normalized(row["query"])) for row in rows]
    explicit = phase in origins
    steps = origins.get(phase, matched)
    if targets is not None and f"{phase}/sessions" not in targets:
        fixed = list(range(1, len(old) + 1))
        require(not explicit or (steps == fixed and all(type(i) is int for i in steps)),
                f"Omit origin_steps for {phase} (delete origin_steps.{phase}) "
                f"because {phase}/sessions is not an authorized target")
        require(len(matched) == len(old), f"untargeted {phase} composition change")
        require(all(i is None or i == j for i, j in zip(matched, fixed, strict=True)),
                f"moving a query requires {phase}/sessions")
        return fixed
    if explicit:
        require(isinstance(steps, list) and len(steps) == len(matched), f"expected one origin per {phase} session")
        retained = [i for i in steps if i is not None]
        require(all(type(i) is int and 1 <= i <= len(old) for i in retained)
                and len(set(retained)) == len(retained), f"invalid retained {phase} origins")
        require(all(i is None or i == j for i, j in zip(matched, steps, strict=True)),
                f"changed origin for an existing {phase} query")
    return steps


def session_ids(previous, plan, batch, targets=None, origins=None, *, history=None, edited_ids=()):
    if not previous:
        return {key: key for key in sessions(plan)}
    if history is None:
        history = query_history([previous])
    identities = restored_ids(history, plan, previous["session_ids"])
    origins = origins or {}
    for phase in ("learning", "terminal"):
        old = previous["candidate"][phase]["sessions"]
        rows = plan[phase]["sessions"]
        prior = {i: previous["session_ids"][f"{phase}/{i}"] for i in range(1, len(old) + 1)}
        steps = _phase_origins(phase, old, rows, targets, origins)
        remaining = [sid for i, sid in prior.items() if i not in steps]
        missing = sum(origin is None and f"{phase}/{i}" not in identities for i, origin in enumerate(steps, 1))
        if phase in origins:
            remaining = [sid for sid in remaining if sid in edited_ids]
        elif targets and remaining and missing and not (len(remaining) == missing == 1):
            require(not any(sid in edited_ids for sid in remaining),
                    f'Provide top-level "origin_steps": {{"{phase}": [...]}} alongside "summary". '
                    f'For each of the {len(rows)} {phase} sessions give the old step number, or null only if new.')
            remaining = []
        unused = iter(remaining)
        for step, origin in enumerate(steps, 1):
            key = f"{phase}/{step}"
            if key not in identities:
                identities[key] = prior.get(origin) or next(unused, f"{key}@{batch}")
    return identities


def validate_plan(plan, b2, excluded, *, level=1, check_plan=None):
    fields(plan, {"learning", "terminal"}, "workflow outlines")
    earlier = [dim["earlier_prefer"] for dim in b2["dimensions"]]
    validate_workflow_timeline(plan["learning"], len(earlier), earlier, level=level)
    used = {normalized(row["query"]) for row in plan["learning"]["sessions"]}
    require(used.isdisjoint(excluded), "learning query repeats another workflow")
    validate_workflow_terminal(plan["terminal"], len(earlier), used | excluded, level=level)
    check_public_requests(sessions(plan).values(), b2, level)
    if check_plan is not None:
        check_plan(plan, b2)
    return plan


def plan_from_outlines(outlines, b2, excluded, *, level=1, check_plan=None):
    wid = b2["workflow_id"]
    learning, terminal = outlines
    plan = dict(learning=raw_outlines(learning, wid, with_uses=level == 2), terminal=raw_outlines(terminal, wid))
    return validate_plan(plan, b2, excluded, level=level, check_plan=check_plan)


def session_rules(plan, b2, *, level=1):
    rows = [dict(row, workflow_id=b2["workflow_id"], session_id=key, public_session_id=key)
            for key, row in sessions(plan).items()]
    split = len(plan["learning"]["sessions"])
    compiled = compile_dimension_states([b2], rows[:split], rows[split:], level=level)
    ledger = compiled["dimension_ledger"]
    result = {}
    for row in compiled["learning_sessions"] + compiled["terminal_sessions"]:
        rules = []
        for slot in row["dimensions"]:
            did = slot["dimension_id"]
            rule = dict(dimension_id=did, state=slot["state"], scope=ledger[did]["scope"])
            if slot["state"] != "not_applicable":
                if level == 1:
                    active = effective_slot(slot, ledger)
                    rule.update(prefer=active["prefer"], superseded_prefer=active["superseded_prefer"])
                else:
                    rule["prefer"] = ledger[did]["prefer"]
            rules.append(rule)
        result[row["session_id"]] = rules
    return result


def plan_input(intro, b2, plan):
    evolving = {d["dimension_id"] for d in b2["dimensions"] if d["earlier_prefer"] is not None}
    versions = [
        f"- {key} {rule['dimension_id']}: {'Prefer' if rule['superseded_prefer'] else 'Earlier Prefer'}"
        for key, rules in session_rules(plan, b2).items() for rule in rules
        if rule["dimension_id"] in evolving and "prefer" in rule
    ] if evolving else []
    return "\n\n".join([
        intro, "## Final Preferences\n" + _preferences_markdown(b2),
        *(["## Practice in effect for changing preferences", *versions] if versions else []),
        "## Complete Outlines\n" + block(json.dumps(plan, ensure_ascii=False, indent=2)),
    ])


def plan_targets(plan):
    return {"learning/sessions", "terminal/sessions"} | {
        f"{key}/{field}" for key, row in sessions(plan).items() for field in row
    }


def _states(row):
    return {d["index"]: d["state"] for d in row["dimensions"]}


def _apply_tool_edits(value, before, targets):
    fields(value, {"changes", "summary"}, "L3 workflow edit")
    phases = {target for target in targets if target.endswith("/sessions")}
    expected = phases | {target for target in targets if target.split("/")[0] + "/sessions" not in phases}
    fields(value["changes"], expected, "changes")
    plan = deepcopy(before)
    rows = sessions(plan)
    for target, replacement in value["changes"].items():
        path, field = target.rsplit("/", 1)
        if target in phases:
            plan[path]["sessions"] = replacement
        else:
            rows[path][field] = replacement
    return dict(plan, summary=value["summary"])


def check_plan_edit(value, previous, targets, b2, excluded, batch, *, history=None, edited_ids=(),
                    level=1, check_plan=None):
    before = previous["candidate"]
    if conflict := unresolved(value):
        return dict(candidate=before, session_ids=previous["session_ids"], unresolved=conflict, unified_diff="")
    origins = {}
    if isinstance(value, dict) and "origin_steps" in value:
        origins = value["origin_steps"]
        require(isinstance(origins, dict) and origins.keys() <= before.keys(),
                "origin_steps must map learning or terminal to original step numbers")
        value = {k: v for k, v in value.items() if k != "origin_steps"}
    if level == 3:
        value = _apply_tool_edits(value, before, targets)
    fields(value, {"learning", "terminal", "summary"}, "workflow edit")
    for phase in ("learning", "terminal"):
        if isinstance(value[phase], dict) and "origin_steps" in value[phase]:
            require(phase not in origins, f"give {phase} origins only once, under top-level origin_steps")
            section = value[phase].copy()
            origins = origins | {phase: section.pop("origin_steps")}
            value = value | {phase: section}
    require(is_text(value["summary"]), "expected an edit summary")
    if level == 2 and "learning/sessions" in targets:
        from benchmark.l2_synthesis.blueprint.policy import remap_retained_sources

        old = before["learning"]["sessions"]
        fields(value["learning"], {"sessions"}, "learning")
        updated = value["learning"]["sessions"]
        require(isinstance(updated, list) and all(isinstance(row, dict) and is_text(row.get("query")) for row in updated),
                "learning sessions must each have a query")
        steps = _phase_origins("learning", old, updated, targets, origins)
        remap_retained_sources(old, updated, steps, targets)
    after = validate_plan(dict(learning=value["learning"], terminal=value["terminal"]), b2, excluded,
                          level=level, check_plan=check_plan)
    ids = session_ids(previous, after, batch, targets, origins, history=history, edited_ids=edited_ids)
    by_position = sessions(before)
    originals = {previous["session_ids"][key]: row for key, row in by_position.items()}
    for key, new in sessions(after).items():
        phase, _ = key.split("/")
        movable = f"{phase}/sessions" in targets
        old = originals.get(ids[key]) if movable else by_position[key]
        if old is None:
            continue
        if _states(old) == _states(new):
            new["dimensions"] = old["dimensions"]
        if movable:
            continue
        for field in old:
            target = f"{key}/{field}"
            if old[field] != new[field] and target not in targets:
                original_value = json.dumps(old[field], ensure_ascii=False)
                raise ValueError(f"untargeted change to {target}. Restore this exact JSON value: {original_value}")
    diff = compute_unified_field_diffs(before, after)
    require(diff, EMPTY_EDIT_FEEDBACK)
    return dict(candidate=after, session_ids=ids, summary=value["summary"], unified_diff=diff)


def check_session_edit(value, before, targets, queries, key, history, *, b2, level=1):
    if conflict := unresolved(value):
        return dict(candidate=before, unresolved=conflict, unified_diff="")
    fields(value, {"query", "materials", "summary"}, "session edit")
    require(is_text(value["summary"]), "expected an edit summary")
    if level == 3:
        require(is_text(value["materials"]), "a tool task requires a non-empty sandbox setup in materials")
    require(is_text(value["query"]) and (value["materials"] is None or is_text(value["materials"])),
            "expected a non-empty query and non-empty materials or null")
    after = dict(query=value["query"], materials=value["materials"])
    check_public_requests((after,), b2, level)
    for field in after:
        require(after[field] == before[field] or field in targets, f"untargeted change to {field}")
    query = normalized(after["query"])
    _prior_identity(history, key.split("/")[0], after["query"])
    require(query not in queries or queries[query] == key, "duplicate query across sessions")
    diff = compute_unified_field_diffs(before, after)
    require(diff, EMPTY_EDIT_FEEDBACK)
    del queries[normalized(before["query"])]
    queries[query] = key
    return dict(candidate=after, summary=value["summary"], unified_diff=diff)
