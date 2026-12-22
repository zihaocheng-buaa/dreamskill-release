from benchmark.data import require, write_json
from benchmark.l1_synthesis.client import Client

from .common import gather_limited, is_text, retry_incomplete
from .probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT


def _has_live_transport(client):
    return (
        getattr(client, "api", None) is not None
        and hasattr(client, "stream")
        and hasattr(getattr(client, "limit", None), "__aenter__")
    )


def _resolve_probe_client(client, audit_client, probe_client):
    if probe_client is False:
        return None
    if probe_client is not None:
        return probe_client
    transport = client if _has_live_transport(client) else audit_client if _has_live_transport(audit_client) else None
    if transport is None:
        return None
    probe_root = audit_client.output if getattr(audit_client, "output", None) is not None else client.output
    return Client(
        probe_root / "b2_probe", model=transport.model, reasoning_effort="low", use_response_format=False,
        stream=transport.stream, max_tokens=transport.max_tokens, api=transport.api, limit=transport.limit,
        request_deadline_seconds=getattr(transport, "request_deadline_seconds", None),
    )


def probe_key(query):
    return " ".join(query.split())


def complete_probes(row):
    replies = row.get("probe_replies")
    return isinstance(replies, list) and len(replies) == len(row["candidate"]["queries"]) and all(map(is_text, replies))


async def probe_candidate(prober, wid, receipt, path, max_validation_retries):
    rounds = receipt["rounds"]
    pending = receipt["pending"]
    queries = pending["candidate"]["queries"]
    replies = pending.setdefault("probe_replies", [None] * len(queries))
    require(isinstance(replies, list) and len(replies) == len(queries), "invalid pending probe replies")
    cache = {
        probe_key(item["query"]): reply
        for row in rounds if complete_probes(row)
        for item, reply in zip(row["candidate"]["queries"], row["probe_replies"], strict=True)
    }

    async def probe_one(index):
        if is_text(replies[index]):
            return
        query = queries[index]["query"]
        key = probe_key(query)
        if key in cache:
            replies[index] = cache[key]
        else:
            replies[index] = await retry_incomplete(lambda: prober.ask_text(
                f"b2-{wid}-r{len(rounds) + 1}-q{index + 1}-probe",
                NOSKILL_TURN1_SYSTEM_PROMPT, query, cache=False,
            ), max_validation_retries=max_validation_retries, label=f"{wid} probe {index + 1}")
            write_json(path, receipt)

    await gather_limited(range(len(queries)), probe_one, len(queries))


def probe_markdown(candidate: dict, probe_replies: list[str]) -> str:
    blocks = []
    for q_idx, (item, reply) in enumerate(zip(candidate["queries"], probe_replies, strict=True), 1):
        indices = ", ".join(str(entry["index"]) for entry in item["triggered_preferences"])
        blocks.append(
            f"### Query {q_idx} (triggered preferences: {indices})\n"
            f"User request:\n{item['query']}\n\n"
            f"Observed zero-history assistant reply:\n{reply}"
        )
    return "\n\n".join(blocks)
