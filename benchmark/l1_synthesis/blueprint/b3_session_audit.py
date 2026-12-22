import json
from copy import deepcopy

from .audit_io import block
from .b3_audit_history import audit_rounds
from .b3_audit_io import check_session_edit, query_history, session_rules, sessions
from .common import gather_limited, normalized
from .contracts import compute_unified_field_diffs


def _public(row):
    return dict(query=row["query"], materials=row["materials"])


async def _review_sessions(client, auditor, path, receipt, retries, concurrency, *, level=1):
    rounds = receipt["rounds"]
    batch = len(rounds)
    plan = rounds[-1]["candidate"]
    b2 = receipt["b2"]
    rows = sessions(plan)
    ids = rounds[-1]["session_ids"]
    reviews = receipt["session_reviews"]
    previous_queries = query_history(rounds)
    contexts = {batch: session_rules(plan, b2, level=level)}
    queries = {q: None for q in receipt["excluded"]}
    for key, row in rows.items():
        history = reviews.get(ids[key])
        active = history[-1]["candidate"] if history and history[-1]["batch"] == batch else row
        queries[normalized(active["query"])] = key

    async def review_one(key):
        history = reviews.setdefault(ids[key], [])
        prior = history[-1] if history else None
        current = _public(rows[key])
        if prior is None or prior["batch"] != batch:
            if prior and prior["candidate"] == current:
                previous = prior["batch"]
                old = rounds[previous - 1]
                old_key = next(k for k, sid in old["session_ids"].items() if sid == ids[key])
                if previous not in contexts:
                    contexts[previous] = session_rules(old["candidate"], b2, level=level)
                if contexts[previous][old_key] == contexts[batch][key]:
                    return prior
            diff = compute_unified_field_diffs(prior["candidate"], current) if prior else ""
            history.append(dict(batch=batch, candidate=current, unified_diff=diff))

        def render(entry):
            return "\n\n".join([
                receipt["intro"], f"## Session Outline ({key})",
                block(json.dumps(entry["candidate"], ensure_ascii=False, indent=2)),
                "## Rules in effect", block(json.dumps(contexts[batch][key], ensure_ascii=False, indent=2)),
            ])

        def check_edit(value, before, targets):
            return check_session_edit(value, before["candidate"], targets, queries, key, previous_queries,
                                      b2=b2, level=level)

        label = f"b3-{b2['workflow_id']}-{key.replace('/', '-')}"
        return await audit_rounds(
            client, auditor, path, receipt, history, label, render, check_edit, retries, local=True, level=level,
        )

    results = await gather_limited(rows, review_one, concurrency, prefer_technical=True)
    merged = deepcopy(plan)
    changes = {}
    for (key, row), result in zip(sessions(merged).items(), results, strict=True):
        if result["batch"] != batch:
            continue
        if result["candidate"] != _public(row):
            row.update(result["candidate"])
            changes[key] = [
                {field: entry[field] for field in ("audit", "summary", "unresolved") if field in entry}
                for entry in reviews[ids[key]] if entry["batch"] == batch
            ]
    return merged, changes
