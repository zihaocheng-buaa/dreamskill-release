import asyncio
import json
from collections import Counter
from pathlib import Path

from benchmark.data import read_json, require, write_json

from .client import Client
from .stage1_prompts import CLUSTER, DOMAIN


DOMAIN_REQUIRED_KEYS = {"id", "name", "description", "typical_deliverables", "session_refs", "core_workflows"}
DOMAIN_OPTIONAL_KEYS = {"explanation"}


def strings(obj, *keys):
    for key in keys:
        require(isinstance(obj.get(key), str) and obj[key].strip(), f"empty or invalid {key}")


def array(values):
    require(isinstance(values, list), "expected array")
    return values


def refs(values, allowed, minimum=1):
    array(values)
    require(
        all(isinstance(v, str) and v.strip() for v in values)
        and len(values) == len(set(values)) >= minimum
        and set(values) <= set(allowed),
        f"invalid or duplicate references: {values}",
    )


def validate_cluster(cluster, sessions, *, merged: bool = False):
    require(isinstance(cluster, dict), "expected cluster JSON object")
    if not merged:
        require(set(cluster.keys()) == {"task_domains", "other_sessions"},
                f"unexpected top-level cluster keys: {sorted(cluster.keys())}")
    domains = array(cluster["task_domains"])
    require(domains, "expected at least one domain")
    expected_ids = [f"D{i}" for i in range(1, len(domains) + 1)]
    ids = []
    coverage = Counter()
    allowed_domain_keys = DOMAIN_REQUIRED_KEYS | DOMAIN_OPTIONAL_KEYS | ({"preferences"} if merged else set())
    for d in domains:
        require(isinstance(d, dict), "expected domain object")
        require(DOMAIN_REQUIRED_KEYS <= set(d.keys()) <= allowed_domain_keys,
                f"unexpected domain keys: {sorted(d.keys())}")
        strings(d, "id", "name", "description")
        if "explanation" in d:
            strings(d, "explanation")
        ids.append(d["id"])
        deliverables = array(d["typical_deliverables"])
        require(deliverables and all(isinstance(s, str) and s.strip() for s in deliverables), "bad deliverables")
        refs(d["session_refs"], sessions)
        workflows = array(d["core_workflows"])
        require(1 <= len(workflows) <= 2, f"{d['id']}: expected one or two core workflows")
        for index, workflow in enumerate(workflows, 1):
            require(isinstance(workflow, dict) and set(workflow) == {"workflow_id", "name", "deliverable"},
                    f"{d['id']}: invalid workflow fields")
            strings(workflow, "workflow_id", "name", "deliverable")
            require(workflow["workflow_id"] == f"{d['id']}_W{index}", f"{d['id']}: invalid workflow ID")
        coverage.update(d["session_refs"])
    require(ids == expected_ids, f"expected sequential domain IDs {expected_ids}, got {ids}")

    other = array(cluster["other_sessions"])
    for item in other:
        require(isinstance(item, str) and item.strip(), f"other_sessions must be strings, got {item!r}")
        coverage[item] += 1

    missing = sorted(sessions.keys() - coverage.keys())
    unexpected = sorted(coverage.keys() - sessions.keys())
    duplicates = sorted(ref for ref, n in coverage.items() if n > 1)
    require(not (missing or unexpected or duplicates), f"{missing=} {unexpected=} {duplicates=}")


def validate_domain_preferences(preferences, sessions, allowed, did, *, with_ids: bool = False):
    fields = {"statement", "evidence"}
    if with_ids:
        fields.add("id")
    prefix = f"{did}_P"
    for index, row in enumerate(array(preferences), 1):
        label = f"{prefix}{index}"
        require(isinstance(row, dict) and set(row.keys()) == fields,
                f"{label}: expected fields {sorted(fields)}, got {sorted(row.keys()) if isinstance(row, dict) else type(row).__name__}")
        if with_ids:
            require(row["id"] == label, f"expected ID {label}, got {row['id']}")
        strings(row, "statement")
        evidence = array(row["evidence"])
        require(evidence, f"{label}: expected at least one evidence entry")
        for item in evidence:
            require(isinstance(item, dict) and set(item.keys()) == {"ref", "turn", "quote"},
                    f"{label}: evidence must contain ref, turn and quote")
            strings(item, "ref", "quote")
            ref, turn = item["ref"], item["turn"]
            require(ref in allowed, f"{label}: invalid session ref {ref}")
            transcript = sessions[ref]
            require(type(turn) is int and 1 <= turn <= len(transcript),
                    f"{label}: invalid turn {turn} in {ref}")
            message = transcript[turn - 1]
            require(message["role"] == "user" and item["quote"] in message["content"],
                    f"{label}: expected an exact user quote at {ref} turn {turn}")


def validate_stage1(result):
    expected_keys = {
        "pid",
        "raw_session_count",
        "profile",
        "sessions",
        "utterance_pool",
        "withdrawn_topics",
        "task_domains",
        "other_sessions",
    }
    require(isinstance(result, dict), "expected stage1 JSON object")
    require(set(result.keys()) == expected_keys,
            f"unexpected stage1 keys: {sorted(result.keys())}")
    sessions = result["sessions"]
    for row in array(result["withdrawn_topics"]):
        require(isinstance(row, dict) and set(row) == {"ref", "reason", "topic"}
                and all(isinstance(value, str) for value in row.values())
                and row["ref"] not in sessions, "invalid withdrawn topic")
    validate_cluster(result, sessions, merged=True)
    for domain in result["task_domains"]:
        validate_domain_preferences(
            domain["preferences"], sessions, domain["session_refs"], domain["id"], with_ids=True
        )


def _record_validation_retry(output_dir: Path, stage: str, label: str, error: str):
    path = output_dir / "validation_retries.jsonl"
    entry = dict(stage=stage, label=label, error=error)
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(entry, ensure_ascii=False), file=stream)


async def extract_domain(client: Client, did: str, payload: dict, *, max_validation_retries: int = 1):
    require(max_validation_retries >= 0, "max_validation_retries must be non-negative")
    sessions = payload["sessions"]
    checkpoint = client.output / f"stage1_{did}.json"
    if checkpoint.exists():
        rows = read_json(checkpoint)
        validate_domain_preferences(rows, sessions, sessions, did, with_ids=True)
        return rows
    for attempt in range(max_validation_retries + 1):
        label = f"{did}-{attempt + 1}"
        response = None
        try:
            response = await client.ask(label, DOMAIN, payload, cache=False)
            require(isinstance(response, dict) and set(response.keys()) == {"preferences"},
                    f"{did}: expected top-level key 'preferences' only")
            preferences = response["preferences"]
            validate_domain_preferences(preferences, sessions, sessions, did)
            rows = [
                dict(id=f"{did}_P{index}", statement=row["statement"], evidence=row["evidence"])
                for index, row in enumerate(preferences, 1)
            ]
        except (ValueError, KeyError, TypeError) as exc:
            _record_validation_retry(client.output, "1", label, str(exc))
            if attempt == max_validation_retries:
                raise
            payload = dict(payload, previous_response=response, correction=str(exc))
            continue
        write_json(checkpoint, rows)
        return rows


async def run(
    client: Client, raw: dict, *, session_concurrency: int = 16, max_validation_retries: int = 1
) -> dict:
    require(session_concurrency > 0, "session_concurrency must be positive")
    require(max_validation_retries >= 0, "max_validation_retries must be non-negative")
    client.stage = "1"
    sessions = raw["sessions"]
    profile = raw["profile"]

    role_keys = ("career",) if profile.get("career") else ("education", "summary", "family_and_location")
    role_profile = {key: profile[key] for key in role_keys if profile.get(key)}

    cluster_path = client.output / "stage1_cluster.json"
    if cluster_path.exists():
        cluster = read_json(cluster_path)
        validate_cluster(cluster, sessions)
    else:
        cluster_keys = ("career", "education", "family_and_location", "personality_and_interests")
        if not profile.get("career"):
            cluster_keys += ("summary",)
        cluster_profile = {key: profile[key] for key in cluster_keys if profile.get(key)}
        payload = dict(profile=cluster_profile or role_profile, sessions=sessions)
        for attempt in range(max_validation_retries + 1):
            label = f"cluster-{attempt + 1}"
            cluster = None
            try:
                cluster = await client.ask(label, CLUSTER, payload, cache=False)
                validate_cluster(cluster, sessions)
            except (ValueError, KeyError, TypeError) as exc:
                _record_validation_retry(client.output, "1", label, str(exc))
                if attempt == max_validation_retries:
                    raise
                payload = dict(payload, previous_response=cluster, correction=str(exc))
                continue
            write_json(cluster_path, cluster)
            break

    numbered = {
        ref: [dict(message, turn=index) for index, message in enumerate(transcript, 1)]
        for ref, transcript in sessions.items()
    }
    domains = cluster["task_domains"]
    limit = asyncio.Semaphore(session_concurrency)

    async def extract(domain):
        definition = {
            key: domain[key] for key in sorted(DOMAIN_REQUIRED_KEYS)
        }
        payload = dict(
            profile=role_profile,
            domain=definition,
            sessions={ref: numbered[ref] for ref in definition["session_refs"]},
        )
        async with limit:
            return await extract_domain(
                client, domain["id"], payload, max_validation_retries=max_validation_retries
            )

    responses = await asyncio.gather(*(extract(domain) for domain in domains), return_exceptions=True)
    for response in responses:
        if isinstance(response, BaseException):
            raise response
    result = dict(
        raw,
        task_domains=[dict(domain, preferences=rows) for domain, rows in zip(domains, responses)],
        other_sessions=cluster["other_sessions"],
    )
    validate_stage1(result)
    return result
