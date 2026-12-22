from fractions import Fraction

from benchmark.data import read_json, require, write_json

from .b2_final import approved_b1
from .b3_inputs import (
    build_timeline_markdown_input, check_public_requests, enrich_outlines, generation_prompts, raw_outlines,
    validate_request, workflow_dimensions,
)
from .b3_terminal import compile_terminal_blueprints, run_b3_terminal_workflows
from .common import ask_checked, fields, gather_limited, is_text, normalized, user_id_for
from .contracts import compile_dimension_states, validate_b3_slot


LEARNING_OUTPUT = {"learning_sessions", "final_active_policies", "dimension_ledger"}


def validate_workflow_timeline(value: dict, count: int, earlier_prefers: list[str | None] | None = None, *,
                               level=1) -> dict:
    fields(value, {"sessions"}, "workflow timeline")
    require(isinstance(value["sessions"], list) and value["sessions"], "sessions: expected non-empty list")
    if earlier_prefers is None:
        earlier_prefers = [None] * count
    require(len(earlier_prefers) == count and all(s is None or is_text(s) for s in earlier_prefers),
            "expected one earlier rule or null per preference")
    evolving = {i for i, rule in enumerate(earlier_prefers, 1) if rule is not None}
    require(level == 1 or not evolving, "only L1 supports earlier preferences")
    introduced, reused, replaced, seen_queries = set(), set(), set(), set()
    intro_sessions = 0
    combined = False

    for step, row in enumerate(value["sessions"], 1):
        label = f"session {step}"
        validate_request(row, label, seen_queries, with_uses=level == 2)
        dims = row["dimensions"]
        require(isinstance(dims, list) and dims, f"{label}: expected non-empty dimensions list of {{index, state}} objects")
        prior = introduced.copy()
        seen = set()
        active = 0
        for slot in dims:
            validate_b3_slot(slot, count)
            idx, state = slot["index"], slot["state"]
            require(idx not in seen, f"{label}: duplicate preference index {idx}")
            seen.add(idx)
            if state == "introduce":
                require(idx not in prior, f"{label}: preference {idx} was already introduced")
                introduced.add(idx)
            else:
                require(idx in prior, f"{label}: preference {idx} cannot use '{state}' before it is introduced")
                if state == "reuse":
                    reused.add(idx)
                elif state == "replace":
                    require(idx in evolving, f"{label}: cannot replace stable preference {idx}")
                    require(idx not in replaced, f"{label}: preference {idx} was already replaced")
                    require(idx in reused, f"{label}: preference {idx} must be reused before replace")
                    replaced.add(idx)
                    reused.remove(idx)
            active += state != "not_applicable"

        require(prior <= seen, f"{label}: missing already-introduced preferences {sorted(prior - seen)}")
        require(active, f"{label}: at least one preference must be introduced, reused, or replaced")
        combined |= active >= 2
        new = introduced - prior
        require(len(new) <= 2, f"{label}: introduce at most two preferences together")
        intro_sessions += bool(new)

    expected = set(range(1, count + 1))
    require(introduced == expected, f"timeline must introduce every preference; missing {sorted(expected - introduced)}")
    if count >= 2:
        require(intro_sessions >= 2, "preferences must be introduced across at least two distinct sessions")
        require(combined, "at least one learning session must combine multiple active preferences")
    require(replaced == evolving, f"missing required replace for preferences {sorted(evolving - replaced)}")
    require(reused == expected, f"missing learning reuse after introduce or replace for preferences {sorted(expected - reused)}")
    if level == 2:
        from benchmark.l2_synthesis.blueprint.policy import check_learning_support

        check_learning_support(value["sessions"], count)
    return value


async def run_b3_workflow(client, b1: dict, workflow: dict, b2_workflow: dict,
                          *, max_validation_retries: int = 3, fresh: bool = False, level=1) -> dict:
    wid = workflow["workflow_id"]
    earlier_prefers = [dim.get("earlier_prefer") for dim in b2_workflow["dimensions"]]
    path = client.output / f"b3_{wid}.json"

    def validate(value):
        validate_workflow_timeline(value, len(earlier_prefers), earlier_prefers, level=level)
        check_public_requests(value["sessions"], b2_workflow, level)
        return value

    if path.exists() and not fresh:
        cached = read_json(path)
        validate(raw_outlines(cached, wid, with_uses=level == 2))
        return cached
    markdown = build_timeline_markdown_input(b1, workflow, b2_workflow)
    candidate = await ask_checked(
        client, f"b3-{wid}-timeline", generation_prompts(level).WORKFLOW_TIMELINE, markdown,
        validate, max_validation_retries,
    )
    learning = enrich_outlines(candidate, wid)
    write_json(path, learning)
    return learning


async def run_b3_workflows(client, b1: dict, b2_list: list[dict], *, session_concurrency: int = 16,
                           max_validation_retries: int = 3, level=1) -> list[dict]:
    _, by_workflow = workflow_dimensions(b1, b2_list)
    b2_by_wid = {row["workflow_id"]: row for row in b2_list}
    items = [
        (workflow, b2_by_wid[workflow["workflow_id"]])
        for workflow in b1["workflows"]
        if workflow["workflow_id"] in by_workflow
    ]

    async def run(item):
        workflow, b2_row = item
        return await run_b3_workflow(client, b1, workflow, b2_row,
                                     max_validation_retries=max_validation_retries, level=level)

    return await gather_limited(items, run, session_concurrency)


def compile_learning_timeline(pid: int | str, b1: dict, b2_list: list[dict], b3_workflows: list[dict],
                              *, level=1) -> dict:
    _, by_workflow = workflow_dimensions(b1, b2_list)
    b2_by_wid = {row["workflow_id"]: row for row in b2_list}
    by_wid = {row["workflow_id"]: row for row in b3_workflows}
    require(by_wid.keys() == by_workflow.keys() and len(by_wid) == len(b3_workflows),
            "workflow timelines must cover every workflow exactly once")

    scheduled = []
    uid = user_id_for(pid)
    used_queries = set()
    for rank, workflow in enumerate(b1["workflows"]):
        wid = workflow["workflow_id"]
        earlier = [d["earlier_prefer"] for d in b2_by_wid[wid]["dimensions"]]
        raw = raw_outlines(by_wid[wid], wid, with_uses=level == 2)
        validate_workflow_timeline(raw, len(earlier), earlier, level=level)
        total = len(raw["sessions"])
        for step, row in enumerate(raw["sessions"], 1):
            query = normalized(row["query"])
            require(query not in used_queries, f"{wid}: duplicate learning query across workflows")
            used_queries.add(query)
            scheduled.append((Fraction(2 * step - 1, 2 * total), rank, wid, step, row))

    learning = []
    for idx, (_, _, wid, step, row) in enumerate(sorted(scheduled), 1):
        sid = f"L{idx:02d}"
        teaches = any(slot["state"] in ("introduce", "replace") for slot in row["dimensions"])
        learning.append(dict(
            row, session_id=sid, public_session_id=f"{uid}_{sid}", workflow_id=wid,
            workflow_step=step, session_kind="teach_or_evolve" if teaches else "reuse",
        ))
    if level == 2:
        from benchmark.l2_synthesis.blueprint.policy import bind_material_sources

        bind_material_sources(learning)
    compiled = compile_dimension_states(b2_list, learning, [], level=level)
    return {key: compiled[key] for key in LEARNING_OUTPUT}


def _persist_learning(path, pid: int | str, compiled: dict) -> dict:
    expected = dict(pid=pid, **compiled)
    if not path.exists():
        write_json(path, expected)
    saved = read_json(path)
    require(saved == expected, "b3_learning checkpoint does not match compiled workflow timelines")
    return compiled


async def run_b3_learning(client, pid: int | str, b1: dict, b2_list: list[dict], *, session_concurrency: int = 16,
                          max_validation_retries: int = 3, level=1) -> dict:
    b1 = approved_b1(b1, b2_list)
    b3_workflows = await run_b3_workflows(client, b1, b2_list, session_concurrency=session_concurrency,
                                          max_validation_retries=max_validation_retries, level=level)
    compiled = compile_learning_timeline(pid, b1, b2_list, b3_workflows, level=level)
    return _persist_learning(client.output / "b3_learning.json", pid, compiled)


async def run_b3(client, pid: int, b1: dict, b2_list: list[dict], *, session_concurrency: int = 16,
                 max_validation_retries: int = 3) -> dict:
    b1 = approved_b1(b1, b2_list)
    b3_workflows = await run_b3_workflows(client, b1, b2_list, session_concurrency=session_concurrency,
                                          max_validation_retries=max_validation_retries)
    learning = _persist_learning(
        client.output / "b3_learning.json", pid, compile_learning_timeline(pid, b1, b2_list, b3_workflows),
    )
    b3_terminals = await run_b3_terminal_workflows(
        client, b1, b2_list, b3_workflows,
        session_concurrency=session_concurrency, max_validation_retries=max_validation_retries,
    )
    terminals = compile_terminal_blueprints(pid, b1, b2_list, learning, b3_terminals)
    return dict(learning, terminal_sessions=terminals)
