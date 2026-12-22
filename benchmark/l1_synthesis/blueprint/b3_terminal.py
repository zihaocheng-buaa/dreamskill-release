from collections import Counter

from benchmark.data import read_json, require, write_json

from .b3_inputs import (
    build_terminal_markdown_input, check_public_requests, enrich_outlines, generation_prompts, raw_outlines,
    validate_request, workflow_dimensions,
)
from .common import QualityFailure, ask_checked, fields, gather_limited, is_text, normalized, user_id_for
from .contracts import validate_b3_slot


def validate_workflow_terminal(value: dict, count: int, used_queries: set[str], *, level=1) -> dict:
    fields(value, {"sessions"}, "workflow terminal")
    sessions = value["sessions"]
    require(isinstance(sessions, list) and sessions, "sessions: expected non-empty list")
    if level == 2 and count == 1:
        require(len(sessions) >= 2, "a single L2 preference requires at least two distinct terminal occasions")
    expected_all = set(range(1, count + 1))
    covered, multi_covered, seen_queries = set(), set(), set(used_queries)
    singleton_counts = Counter()
    max_bundle = 0

    for s_idx, session in enumerate(sessions, 1):
        label = f"terminal session {s_idx}"
        validate_request(session, label, seen_queries)
        dims = session["dimensions"]
        require(
            isinstance(dims, list) and len(dims) == count,
            f"{label}: expected all {count} preferences in dimensions list of {{index, state}} objects (got {type(dims).__name__})",
        )
        seen_indices, reused_here = set(), set()

        for entry in dims:
            validate_b3_slot(entry, count, terminal=True)
            idx = entry["index"]
            require(idx not in seen_indices, f"{label}: duplicate preference index {idx}")
            seen_indices.add(idx)
            if entry["state"] == "reuse":
                reused_here.add(idx)

        require(seen_indices == expected_all, f"{label}: dimensions must cover every preference 1..{count}")
        require(bool(reused_here), f"{label}: at least one preference must have state 'reuse'")
        covered.update(reused_here)
        if len(reused_here) >= 2:
            multi_covered.update(reused_here)
        elif count >= 2:
            singleton_index, = reused_here
            singleton_counts[singleton_index] += 1
        if len(reused_here) > max_bundle:
            max_bundle = len(reused_here)

    require(covered == expected_all,
            f"terminal sessions must exercise every preference as reuse; missing {sorted(expected_all - covered)}")
    if count >= 2:
        require(multi_covered == expected_all,
                f"terminal sessions must combine every preference inside a multi-preference bundle; isolated {sorted(expected_all - multi_covered)}")
        min_peak = min(count, 3) if count >= 4 else 2
        require(max_bundle >= min_peak,
                f"terminal sessions must include a high-density bundle combining at least {min_peak} preferences")
        for index, appearances in singleton_counts.items():
            require(appearances == 1, f"terminal sessions must not repeat the same single-preference active set {{{index}}}")
    return value


async def run_b3_terminal_workflow(client, b1: dict, workflow: dict, b2_workflow: dict,
                                   b3_workflow: dict, *, max_validation_retries: int = 3,
                                   extra_used_queries: set[str] | frozenset[str] = frozenset(),
                                   fresh: bool = False, level=1) -> dict:
    wid = workflow["workflow_id"]
    count = len(b2_workflow["dimensions"])
    used_queries = {normalized(s["query"]) for s in b3_workflow["sessions"]}
    path = client.output / f"b3_terminal_{wid}.json"
    excluded = {normalized(q) for q in extra_used_queries}

    def validate(value):
        validate_workflow_terminal(value, count, used_queries, level=level)
        check_public_requests(value["sessions"], b2_workflow, level)
        return value

    if path.exists() and not fresh:
        saved = read_json(path)
        validate(raw_outlines(saved, wid))
        if all(normalized(row["query"]) not in excluded for row in saved["sessions"]):
            return saved
    used_queries.update(excluded)
    markdown = build_terminal_markdown_input(b1, workflow, b2_workflow, b3_workflow, extra_used_queries=extra_used_queries)
    candidate = await ask_checked(
        client, f"b3-{wid}-terminal", generation_prompts(level).WORKFLOW_TERMINAL, markdown,
        validate, max_validation_retries,
    )
    terminal = enrich_outlines(candidate, wid)
    write_json(path, terminal)
    return terminal


async def run_b3_terminal_workflows(client, b1: dict, b2_list: list[dict], b3_workflows: list[dict],
                                    *, session_concurrency: int = 16, max_validation_retries: int = 3) -> list[dict]:
    _, by_workflow = workflow_dimensions(b1, b2_list)
    b2_by_wid = {row["workflow_id"]: row for row in b2_list}
    b3_by_wid = {row["workflow_id"]: row for row in b3_workflows}
    require(b3_by_wid.keys() == by_workflow.keys() and len(b3_by_wid) == len(b3_workflows),
            "workflow learning timelines must cover every workflow exactly once")
    items = [
        (workflow, b2_by_wid[workflow["workflow_id"]], b3_by_wid[workflow["workflow_id"]])
        for workflow in b1["workflows"]
    ]

    async def run(item):
        workflow, b2_row, b3_row = item
        return await run_b3_terminal_workflow(
            client, b1, workflow, b2_row, b3_row, max_validation_retries=max_validation_retries,
        )

    return await gather_limited(items, run, session_concurrency)


class TerminalQueryCollision(QualityFailure):
    def __init__(self, workflow_id, query, previous_terminal):
        super().__init__(f"{workflow_id}: query repeats a learning session or another terminal session: {query}")
        self.workflow_id = workflow_id
        self.previous_terminal = previous_terminal


def compile_terminal_blueprints(pid: int | str, b1: dict, b2_list: list[dict],
                                learning_compiled: dict, b3_terminals: list[dict], *, level=1) -> list[dict]:
    _, by_workflow = workflow_dimensions(b1, b2_list)
    ordered_wids = [w["workflow_id"] for w in b1["workflows"]]
    by_wid = {row["workflow_id"]: row for row in b3_terminals}
    require(by_wid.keys() == by_workflow.keys() and len(by_wid) == len(b3_terminals),
            "workflow terminal blueprints must cover every workflow exactly once")

    ledger = learning_compiled["dimension_ledger"]
    uid = user_id_for(pid)
    global_used = {normalized(row["query"]) for row in learning_compiled["learning_sessions"]}
    previous_terminals = {}
    terminals = []
    global_idx = 0

    for wid in ordered_wids:
        row = by_wid[wid]
        candidate = raw_outlines(row, wid)
        for session in candidate["sessions"]:
            query = session["query"]
            if is_text(query) and normalized(query) in global_used:
                raise TerminalQueryCollision(wid, query, previous_terminals.get(normalized(query)))
        validate_workflow_terminal(candidate, len(by_workflow[wid]), global_used, level=level)
        for session in row["sessions"]:
            global_idx += 1
            sid = f"T{global_idx:02d}"
            pub_sid = f"{uid}_{sid}"
            global_used.add(normalized(session["query"]))
            previous_terminals[normalized(session["query"])] = wid
            compiled_dims = [
                dict(
                    dimension_id=entry["dimension_id"],
                    index=entry["index"],
                    state=entry["state"],
                    source_session_ids=(
                        list(ledger[entry["dimension_id"]]["source_session_ids"])
                        if entry["state"] == "reuse"
                        else []
                    ),
                )
                for entry in session["dimensions"]
            ]
            terminals.append(dict(
                session_id=sid,
                public_session_id=pub_sid,
                workflow_id=wid,
                workflow_step=session["workflow_step"],
                session_kind="reuse",
                query=session["query"],
                materials=session["materials"],
                dimensions=compiled_dims,
            ))

    return terminals
