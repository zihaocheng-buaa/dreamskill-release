import json
from hashlib import sha256

from benchmark.data import read_json, require, write_json

from .common import (
    InsufficientSource, ask_checked, fields, gather_limited, is_persona_id, is_text, profile_section,
    quote_normalized, refs, strings,
)
from .prompts import CLUSTER_WORKFLOWS, EXTRACT_SEEDS, MAX_WORKFLOWS


WORKFLOW_FIELDS = {"name", "deliverable", "typical_matters"}
CHECKPOINT_FIELDS = {"pid", "profile", "workflows", "other_sessions"}


def _b1_prompts(level):
    if level == 2:
        from benchmark.l2_synthesis.blueprint import b2_prompts

        return b2_prompts.CLUSTER_WORKFLOWS, b2_prompts.EXTRACT_SEEDS, b2_prompts.MAX_WORKFLOWS
    return CLUSTER_WORKFLOWS, EXTRACT_SEEDS, MAX_WORKFLOWS


def b1_prompt_digest(*, level=1):
    cluster_prompt, seed_prompt, _ = _b1_prompts(level)
    return sha256(f"{cluster_prompt}\n---\n{seed_prompt}".encode()).hexdigest()[:16]


def domain_prefixes(session_refs):
    domains = set()
    for ref in session_refs:
        domain, _, episode = ref.partition("__")
        if domain and episode:
            domains.add(domain)
    return domains


def _validate_materials(materials, refs):
    require(isinstance(materials, dict) and materials.keys() <= refs,
            "B1 materials_by_ref: expected a mapping of source session references")
    for ref, samples in materials.items():
        strings(samples, f"B1 materials_by_ref[{ref}]")


def _conversations(sessions, by_tag, tags, *, numbered, materials, openings_only=False):
    blocks = []
    for tag in tags:
        lines = [f"### [{tag}]"]
        ref = by_tag[tag]
        if samples := materials.get(ref):
            lines.extend(["Materials:", *samples])
        for index, turn in enumerate(sessions[ref], 1):
            role = turn["role"].upper()
            if openings_only and role != "USER":
                continue
            label = f"Turn {index} ({role})" if numbered else role
            lines.append(f"- {label}: {turn['content']}")
            if openings_only:
                break
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _workflows(values, allowed, *, compiled, max_workflows=MAX_WORKFLOWS):
    require(
        isinstance(values, list) and len(values) >= 1 and (max_workflows is None or len(values) <= max_workflows),
        f"workflows: expected 1 to {max_workflows} workflows" if max_workflows is not None else "workflows: expected non-empty list",
    )
    session_key = "session_refs" if compiled else "sessions"
    workflow_fields = WORKFLOW_FIELDS | {session_key} | ({"workflow_id", "preferences"} if compiled else set())
    assigned = set()
    for index, workflow in enumerate(values, 1):
        wid = f"W{index}"
        fields(workflow, workflow_fields, wid)
        require(is_text(workflow["name"]) and is_text(workflow["deliverable"]),
                f"{wid}: invalid name or deliverable")
        strings(workflow["typical_matters"], f"{wid} typical_matters")
        members = refs(workflow[session_key], allowed, f"{wid} {session_key}", minimum=2)
        require(assigned.isdisjoint(members), f"{wid} {session_key}: invalid or duplicate references")
        assigned.update(members)
        if compiled:
            require(workflow["workflow_id"] == wid, f"{wid}: invalid workflow ID")
    return assigned


def _preferences(values, wid, sessions, by_key, *, compiled):
    require(isinstance(values, list), f"{wid}: expected preferences list")
    session_key = "ref" if compiled else "session"
    preference_fields = {"statement", "evidence", "id"} if compiled else {"statement", "evidence"}
    enriched = []
    for index, row in enumerate(values, 1):
        pid = f"{wid}_P{index}"
        fields(row, preference_fields, pid)
        require(is_text(row["statement"]), f"{pid}: empty statement")
        if compiled:
            require(row["id"] == pid, f"{pid}: invalid seed ID")
        evidence = row["evidence"]
        require(isinstance(evidence, list) and evidence, f"{pid}: expected non-empty evidence")
        verified = []
        for item in evidence:
            fields(item, {session_key, "turn", "quote"}, f"{pid} evidence")
            key, turn, quote = item[session_key], item["turn"], item["quote"]
            require(is_text(key) and key in by_key, f"{pid}: evidence outside the workflow")
            ref = by_key[key]
            require(type(turn) is int and turn >= 1, f"{pid}: invalid turn in {key}")
            require(is_text(quote) and any(ch.isalnum() for ch in quote),
                    f"{pid}: expected a verbatim user quote in {key} turn {turn}")
            if sessions is not None:
                transcript = sessions[ref]
                require(turn <= len(transcript), f"{pid}: invalid turn in {key}")
                message = transcript[turn - 1]
                content = message["content"]
                require(message["role"] == "user" and (
                    quote in content or quote_normalized(quote) in quote_normalized(content)
                ),
                    f"{pid}: expected a verbatim user quote in {key} turn {turn}")
            verified.append(dict(ref=ref, turn=turn, quote=quote))
        enriched.append(dict(id=pid, statement=row["statement"], evidence=verified))
    return enriched


def _source_digest(raw, level):
    content = raw["sessions"]
    if level == 2:
        content = dict(profile=raw["profile"], sessions=content, materials=raw.get("materials_by_ref", {}))
    transcript = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(transcript.encode()).hexdigest()


def _load_checkpoint(path, raw, prompt_digest, *, level=1):
    checkpoint = read_json(path)
    require(isinstance(checkpoint, dict), "B1 checkpoint: expected an object")
    for key in ("prompt_digest", "source_digest"):
        if key in checkpoint:
            require(is_text(checkpoint[key]), f"B1 checkpoint: invalid {key}")
    source_digest = checkpoint.pop("source_digest", None)
    current = checkpoint.pop("prompt_digest", None) == prompt_digest and source_digest == _source_digest(raw, level)
    optional = {"materials_by_ref"} & checkpoint.keys() if level == 2 else set()
    fields(checkpoint, CHECKPOINT_FIELDS | optional, "B1 checkpoint")
    pid = checkpoint["pid"]
    require((is_persona_id(pid) if level == 2 else type(pid) is int) and type(pid) is type(raw["pid"]) and pid == raw["pid"],
            "B1 checkpoint: persona differs from source")
    require(isinstance(checkpoint["profile"], dict), "B1 checkpoint: invalid profile")
    if current:
        require(checkpoint["profile"] == raw["profile"],
                "B1 checkpoint: persona or profile differs from source")
    sessions = raw["sessions"] if current else None
    _, _, cap = _b1_prompts(level)
    assigned = _workflows(checkpoint["workflows"], sessions.keys() if current else None,
                          compiled=True, max_workflows=cap if current else None)
    other = refs(checkpoint["other_sessions"], None, "B1 checkpoint other_sessions", minimum=0)
    remaining = sessions.keys() - assigned if current else set(other) - assigned
    require(other == sorted(remaining), "B1 checkpoint: invalid other_sessions complement")
    if level == 2:
        materials = checkpoint.get("materials_by_ref", {})
        _validate_materials(materials, assigned | set(other))
        if current:
            require(materials == raw.get("materials_by_ref", {}), "B1 checkpoint: source materials differ")
            if raw.get("required_domain_prefixes"):
                current = all(len(domain_prefixes(w["session_refs"])) == 1 for w in checkpoint["workflows"])
    for workflow in checkpoint["workflows"]:
        _preferences(workflow["preferences"], workflow["workflow_id"], sessions,
                     {ref: ref for ref in workflow["session_refs"]}, compiled=True)
    return checkpoint if current else None


async def run_b1(client, raw: dict, *, session_concurrency: int = 16, max_validation_retries: int = 3, level=1) -> dict:
    sessions, profile = raw["sessions"], raw["profile"]
    require(all(row["ref"] not in sessions for row in raw["withdrawn_topics"]),
            "withdrawn_topics contains a reference present in source sessions")
    require(type(session_concurrency) is int and session_concurrency > 0,
            "session_concurrency must be a positive integer")
    path = client.output / "b1_workflows.json"
    cluster_prompt, seed_prompt, cap = _b1_prompts(level)
    materials = raw.get("materials_by_ref", {}) if level == 2 else {}
    domains = raw.get("required_domain_prefixes", ()) if level == 2 else ()
    if level == 2:
        require(is_persona_id(raw["pid"]), "invalid persona ID")
        _validate_materials(materials, sessions.keys())
    digest = b1_prompt_digest(level=level)
    if path.exists():
        checkpoint = _load_checkpoint(path, raw, digest, level=level)
        if checkpoint is not None:
            return checkpoint

    by_tag = {f"S{index:02d}": ref for index, ref in enumerate(sorted(sessions), 1)}
    cluster_input = (
        f"{profile_section(profile, 'User Profile')}\n\n## Past Conversations\n\n"
        f"{_conversations(sessions, by_tag, by_tag, numbered=False, materials=materials, openings_only=level == 2)}"
    )
    if domains:
        groups = [f"- {domain}: " + ", ".join(tag for tag, ref in by_tag.items() if ref.startswith(domain + "__"))
                  for domain in domains]
        cluster_input += ("\n\nConsider every source domain. Keep each workflow within one domain. "
                          "A domain may support several recurring workflows or none.\n" + "\n".join(groups))

    def cluster_result(value):
        fields(value, {"workflows"}, "cluster")
        assigned = set() if value["workflows"] == [] else _workflows(
            value["workflows"], by_tag.keys(), compiled=False, max_workflows=cap,
        )
        if domains:
            for idx, wf in enumerate(value["workflows"], 1):
                require(len(domain_prefixes(by_tag[tag] for tag in wf["sessions"])) == 1,
                        f"W{idx}: keep each workflow within a single source domain")
        return value["workflows"], sorted(by_tag[tag] for tag in by_tag.keys() - assigned)

    candidates, other = await ask_checked(
        client, "b1-cluster", cluster_prompt, cluster_input, cluster_result, max_validation_retries,
    )

    if not candidates:
        raise InsufficientSource("B1 found no qualifying repeated workflows")

    async def extract(item):
        index, candidate = item
        wid = f"W{index}"
        tags = candidate["sessions"]
        markdown = (
            f"{profile_section(profile, 'User Role')}\n\n"
            f"## Target Workflow\n- Name: {candidate['name']}\n- Deliverable: {candidate['deliverable']}\n\n"
            f"## Workflow Conversations\n\n{_conversations(sessions, by_tag, tags, numbered=True, materials=materials)}"
        )

        def seed_result(value):
            fields(value, {"preferences"}, wid)
            return _preferences(value["preferences"], wid, sessions, {tag: by_tag[tag] for tag in tags},
                                compiled=False)

        preferences = await ask_checked(
            client, f"b1-seeds-{wid}", seed_prompt, markdown, seed_result, max_validation_retries,
        )
        return dict(workflow_id=wid, name=candidate["name"], deliverable=candidate["deliverable"],
                    typical_matters=candidate["typical_matters"],
                    session_refs=[by_tag[tag] for tag in tags], preferences=preferences)

    workflows = await gather_limited(enumerate(candidates, 1), extract, session_concurrency)
    checkpoint = dict(pid=raw["pid"], profile=profile, workflows=workflows, other_sessions=other,
                      prompt_digest=digest, source_digest=_source_digest(raw, level))
    if materials:
        checkpoint["materials_by_ref"] = materials
    write_json(path, checkpoint)
    return _load_checkpoint(path, raw, digest, level=level)
