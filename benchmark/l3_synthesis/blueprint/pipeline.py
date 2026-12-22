"""Compile executable L3 workflows and publish the statically approved sessions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b3_audit_history import audit_digest
from benchmark.l1_synthesis.blueprint.b4_publish import candidate_client, digest, recover_install, verified_result

from . import b3_prompts, b4_prompts
from .b1_b2 import precheck_persona_b1_b2, write_l3_b1_b2
from .b3_compile import run_l3_b3
from .b4_publish import publish_l3_user_dataset
from .b4_sessions import compile_all_l3_sessions, prepare_l3_session_specs
from .env import load_clean_base_states


def _counts(b1, b2_list):
    kinds = Counter(dim["behavior_kind"] for row in b2_list for dim in row["dimensions"])
    return dict(persona_id=b1["persona_id"], backend=b1["backend"], workflows=len(b2_list),
                dimensions=kinds.total(), behavior_kinds=dict(sorted(kinds.items())))


def _inputs(b1, b2, base_states, client, audit_client):
    prompts = [
        b3_prompts.L3_WORKFLOW_TIMELINE, b3_prompts.L3_WORKFLOW_TERMINAL, audit_digest(level=3),
        b4_prompts.L3_OPENING_PROMPT, b4_prompts.L3_SANDBOX_RUBRIC_PROMPT,
        b4_prompts.L3_AUDIT_SESSION_PROMPT, b4_prompts.L3_EDIT_SESSION_PROMPT,
        b4_prompts.APPROVAL_RULE, b4_prompts.PROPOSAL_GUIDE, b4_prompts.PROPOSAL_RULE, b4_prompts.SYNC_RULE,
    ]
    if b1["backend"] == "vitabench":
        prompts.extend([b4_prompts.VITA_PUBLIC_IDENTIFIERS, b4_prompts.VITA_IDENTIFIERS,
                        b4_prompts.VITA_DINING, b4_prompts.VITABENCH_RULES,
                        b4_prompts.VITA_DELIVERY, b4_prompts.VITA_TRAVEL_LEGS,
                        b4_prompts.VITA_CANCEL_NOTE, b4_prompts.VITA_CHANNEL_NOTE])
    else:
        prompts.extend([b4_prompts.AGENTDOJO_RULES, b4_prompts.SLACK_SENDER])
    models = [dict(model=c.model, effort=c.effort, stream=c.stream, max_tokens=c.max_tokens,
                   json_mode=c.use_response_format, base_url=str(c.api.base_url)) for c in (client, audit_client)]
    return dict(level=3, source=digest([b1, b2, base_states]), prompts=digest(prompts), models=models)


async def run_l3_persona(
    client,
    audit_client,
    persona_seed: dict[str, Any],
    *,
    dataset_dir: Path,
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
    session_concurrency: int = 8,
    max_validation_retries: int = 3,
    stop_after: Literal["b2", "b3", "b4_static"] | None = None,
    session_ids: set[str] | None = None,
) -> dict[str, Any]:
    live = client.output
    pid = persona_seed["persona_id"]
    recover_install(live, dataset_dir)
    repos = dict(agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo)
    b1, b2_list = precheck_persona_b1_b2(persona_seed, **repos)
    if stop_after == "b2":
        inventory = live.parent.parent / "candidates" / pid / "inventory"
        write_l3_b1_b2(inventory, b1, b2_list)
        return dict(_counts(b1, b2_list), stage="b2", checkpoint_dir=str(inventory))

    units = list(dict.fromkeys(unit for wf in b1["workflows"] for unit in wf["units"]))
    base_states = load_clean_base_states(b1["backend"], units, persona_seed=persona_seed, **repos)
    inputs = _inputs(b1, b2_list, base_states, client, audit_client)
    if not stop_after and not session_ids:
        published = verified_result(live, dataset_dir, pid, inputs)
        if published:
            return dict(published, resumed=True)

    candidate = candidate_client(client, inputs)
    write_l3_b1_b2(candidate.output, b1, b2_list)
    options = dict(audit_client=audit_client, session_concurrency=session_concurrency,
                   max_validation_retries=max_validation_retries)
    blueprint = await run_l3_b3(candidate, b1, b2_list, **options)
    counts = _counts(blueprint["b1"], blueprint["b2"])
    if stop_after == "b3":
        return dict(counts, stage="b3", learning_sessions=len(blueprint["learning_sessions"]),
                    terminal_sessions=len(blueprint["terminal_sessions"]), checkpoint_dir=str(candidate.output))

    specs = prepare_l3_session_specs(persona_seed, blueprint, base_states, vitabench_repo=vitabench_repo)
    if session_ids:
        known = {sid for spec in specs for sid in (spec["session_id"], spec["public_session_id"])}
        require(session_ids <= known, f"unknown sessions: {sorted(session_ids - known)}")
        specs = [s for s in specs if s["session_id"] in session_ids or s["public_session_id"] in session_ids]
    compiled = await compile_all_l3_sessions(
        candidate, specs, persona_seed=persona_seed, base_states=base_states, **options, **repos,
    )
    if stop_after == "b4_static" or session_ids:
        return dict(counts, stage="b4_static", expanded_sessions=[s["session_id"] for s in compiled],
                    checkpoint_dir=str(candidate.output))

    return publish_l3_user_dataset(
        pid, compiled, dataset_dir, candidate=candidate.output, live=live, inputs=inputs, b1=b1,
        b2_list=b2_list, blueprint=blueprint, specs=specs, counts=counts,
    )


async def report_noskill(auditor, live, persona_seed, probe, simulator, *, session_concurrency,
                         agentdojo_repo=None, vitabench_repo=None, max_validation_retries=3):
    from .b4_gates import run_noskill_diagnostics

    path = auditor.output / "noskill_report.json"
    path.unlink(missing_ok=True)
    blueprint = read_json(live / "blueprint.json")
    b1 = blueprint["b1"]
    units = list(dict.fromkeys(unit for wf in b1["workflows"] for unit in wf["units"]))
    base_states = load_clean_base_states(
        b1["backend"], units, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo,
        vitabench_repo=vitabench_repo,
    )
    specs = prepare_l3_session_specs(persona_seed, blueprint, base_states, vitabench_repo=vitabench_repo)
    records = [read_json(live / "sessions" / f"{spec['session_id']}.json") for spec in specs]
    report = await run_noskill_diagnostics(
        auditor, records, user_id=b1["persona_id"], specs_by_sid={s["session_id"]: s for s in specs},
        probe_model_config=probe, simulator_model_config=simulator, session_concurrency=session_concurrency,
        max_validation_retries=max_validation_retries,
    )
    write_json(path, report)
    return dict(path=str(path), **{key: value for key, value in report.items() if key != "results"})
