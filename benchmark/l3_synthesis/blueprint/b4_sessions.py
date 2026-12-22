"""Stage B4 scope-blind opening generation, sandbox compilation, cache verification, and session audit loop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b4_voices import _dedupe_texts, _rotate
from benchmark.l1_synthesis.blueprint.common import ask_checked, gather_limited
from benchmark.l3_synthesis.blueprint.b4_prompts import (
    L3_AUDIT_SESSION_PROMPT,
    L3_EDIT_SESSION_PROMPT,
    L3_OPENING_PROMPT,
    L3_SANDBOX_RUBRIC_PROMPT,
)
from benchmark.l3_synthesis.blueprint.b4_session_io import (
    build_opening_markdown,
    build_sandbox_markdown,
    validate_opening,
)
from benchmark.l3_synthesis.blueprint.b4_static import compiled_inputs, replay_evidence, review_l3_session
from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session
from benchmark.l3_synthesis.blueprint.env import collect_tool_param_keys, summarize_clean_states

_IDENTITY_LABELS = (
    ("name", "Name"),
    ("user id", "Account ID"),
    ("occupation", "Occupation"),
    ("residence", "Residence"),
    ("home address", "Home address"),
    ("work address", "Work address"),
    ("workspace_account_email", "Workspace email"),
    ("travel_contact_email", "Travel email"),
)


def _identity_facts(profile: dict[str, Any]) -> list[str]:
    facts = []
    for key, label in _IDENTITY_LABELS:
        val = profile.get(key)
        if isinstance(val, str) and val.strip():
            facts.append(f"{label}: {val.strip()}")
    return facts


def _audit_context(spec):
    inputs = {key: value for key, value in spec.items() if key not in ("b1", "generation_context")}
    inputs["identity"] = spec["b1"]["identity_spec"]
    inputs["opening"] = build_opening_markdown(spec)
    inputs["sandbox"] = build_sandbox_markdown(spec, {"initial_prompt": ""})
    inputs["prompts"] = [L3_OPENING_PROMPT, L3_SANDBOX_RUBRIC_PROMPT, L3_AUDIT_SESSION_PROMPT, L3_EDIT_SESSION_PROMPT]
    payload = json.dumps(inputs, sort_keys=True, ensure_ascii=False)
    return dict(spec_digest=hashlib.sha256(payload.encode()).hexdigest())


def prepare_l3_session_specs(
    persona_seed: dict[str, Any],
    blueprint: dict[str, Any],
    base_states: dict[str, dict[str, Any]],
    *,
    vitabench_repo: Path | None = None,
) -> list[dict[str, Any]]:
    b1 = blueprint["b1"]
    wf_by_id = {wf["workflow_id"]: wf for wf in b1["workflows"]}
    dims_by_id = {
        dim["dimension_id"]: dim
        for row in blueprint["b2"]
        for dim in row["dimensions"]
    }
    catalog = [tool for entry in persona_seed["subdomains_catalog"].values() for tool in entry["tools"]]
    all_persona_tool_names = sorted({tool["name"] for tool in catalog})
    all_persona_param_keys = sorted(collect_tool_param_keys(catalog))
    voice_pool = _dedupe_texts(b1["voice_pool"])
    id_facts = _identity_facts(b1["profile"])
    established_rules: dict[str, str] = {}
    specs: list[dict[str, Any]] = []

    all_rows = [
        *(("learning", row) for row in blueprint["learning_sessions"]),
        *(("terminal", row) for row in blueprint["terminal_sessions"]),
    ]
    for idx, (phase, row) in enumerate(all_rows):
        wf = wf_by_id[row["workflow_id"]]
        units = list(wf["units"])
        voices = _rotate(voice_pool, idx)[:5]

        if phase == "learning":
            active_facts = [
                *id_facts,
                *(f"{dims_by_id[d_id]['scope']}: {prefer}" for d_id, prefer in established_rules.items()),
            ]
        else:
            active_facts = [
                *id_facts,
                *(f"{dim['scope']}: {dim['prefer']}" for dim in dims_by_id.values()),
            ]

        active_slots = []
        for entry in row["dimensions"]:
            if entry["state"] == "not_applicable":
                continue
            dim = dims_by_id[entry["dimension_id"]]
            if phase == "learning" and entry["state"] == "introduce":
                established_rules[dim["dimension_id"]] = dim["prefer"]
            active_slots.append(dict(
                dimension_id=dim["dimension_id"],
                template_id=dim["template_id"],
                behavior_kind=dim["behavior_kind"],
                state=entry["state"],
                scope=dim["scope"],
                prefer=dim["prefer"],
                competent_alternative=dim["competent_alternative"],
                preferred_tools=list(dim["preferred_tools"]),
                deferred_tools=list(dim["deferred_tools"]),
                alternative_tools=list(dim["alternative_tools"]),
                remediation_tools=list(dim["remediation_tools"]),
                write_bound=bool(dim.get("write_bound")),
                learning_guidance=dim.get("learning_guidance", ""),
                source_session_ids=list(entry["source_session_ids"]),
            ))
            if dim["template_id"] == "VB-WALK":
                active_slots[-1]["walk_range_m"] = dim["walk_range_m"]

        require(bool(active_slots), f"{row['public_session_id']}: expected >= 1 active preference")
        has_active_gate = any(slot["behavior_kind"] == "autonomy_gate" for slot in active_slots)
        tool_defs = [
            tool
            for unit in units
            for tool in persona_seed["subdomains_catalog"][unit]["tools"]
            if tool["name"] in set(wf["allowed_tool_names"])
        ]
        summary = summarize_clean_states(
            {u: base_states[u] for u in units},
            units,
            vitabench_repo=vitabench_repo,
        )
        specs.append(dict(
            b1=b1,
            session_id=row["session_id"],
            public_session_id=row["public_session_id"],
            phase=phase,
            session_kind=row["session_kind"],
            workflow_id=wf["workflow_id"],
            workflow_name=wf["name"],
            generation_context=wf["generation_context"],
            deliverable=wf["deliverable"],
            units=units,
            allowed_tool_names=list(wf["allowed_tool_names"]),
            available_tools=tool_defs,
            all_persona_tool_names=all_persona_tool_names,
            all_persona_param_keys=all_persona_param_keys,
            scenario_clock=row["scenario_clock"],
            public_goal=row["public_goal"],
            sandbox_setup=row["sandbox_setup"],
            voice_samples=voices,
            active_facts=active_facts,
            active_slots=active_slots,
            has_active_gate=has_active_gate,
            base_state_summary=summary,
        ))
    return specs


def check_l3_session_approvals(output, specs, compiled):
    for spec, record in zip(specs, compiled, strict=True):
        sid = spec["session_id"]
        path = output / "sessions" / f"{sid}_audit.json"
        audit = read_json(path)
        require(
            audit.get("category") == "b4_static" and audit["subject_id"] == sid
            and audit["source"]["context"] == _audit_context(spec)
            and audit["pending"] is None and audit["rounds"]
            and audit["rounds"][-1]["verdict"] == {"decision": "pass", "findings": []}
            and audit["rounds"][-1]["candidate"] == record == read_json(path.with_name(f"{sid}.json")),
            f"{sid}: missing or mismatched B4 static approval",
        )


async def compile_and_audit_l3_session(
    client,
    spec: dict[str, Any],
    *,
    audit_client,
    persona_seed: dict[str, Any],
    base_states: dict[str, dict[str, Any]],
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
    max_validation_retries: int = 3,
    force_refresh: bool = False,
) -> dict[str, Any]:
    sid = spec["session_id"]
    context = _audit_context(spec)
    sessions_dir = client.output / "sessions"
    audit_path = sessions_dir / f"{sid}_audit.json"
    saved = read_json(audit_path) if audit_path.exists() and not force_refresh else None
    verified = None
    verified_inputs = None

    def verify(opening, compiled):
        nonlocal verified, verified_inputs
        if verified_inputs != (opening, compiled):
            valid_opening = validate_opening(opening, spec)
            evidence = {}

            def capture_replay(preferred, alternative, remediation):
                paths = (("preferred_tool_calls", preferred), ("alternative_tool_calls", alternative),
                         ("remediation_tool_calls", remediation))
                for name, session in paths:
                    if session is not None and (facts := replay_evidence(session)):
                        evidence[name] = facts

            try:
                record = verify_l3_compiled_session(
                    spec, valid_opening, compiled, persona_seed=persona_seed, base_states=base_states,
                    agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
                    capture_replay=capture_replay,
                )
            except (TypeError, KeyError) as exc:
                raise ValueError(f"invalid tool session fields: {exc}") from exc
            verified = (record, evidence)
            verified_inputs = compiled_inputs(record)
        return verified

    if saved and saved.get("category") == "b4_static" and saved["source"]["context"] == context:
        draft = saved["source"]["draft"]
    else:
        prompt_path = sessions_dir / f"{sid}_prompt.json"
        prior = read_json(prompt_path) if prompt_path.exists() and not force_refresh else None
        if prior and prior["context"] == context:
            opening = validate_opening(prior["opening"], spec)
        else:
            opening = await ask_checked(
                client, f"b4-{sid}-opening", L3_OPENING_PROMPT, build_opening_markdown(spec),
                lambda value: validate_opening(value, spec), max_validation_retries,
            )
            write_json(prompt_path, dict(context=context, opening=opening))
        draft = await ask_checked(
            client, f"b4-{sid}-sandbox", L3_SANDBOX_RUBRIC_PROMPT,
            build_sandbox_markdown(spec, opening), lambda value: verify(opening, value)[0], max_validation_retries,
        )
        audit_path.unlink(missing_ok=True)

    approved = await review_l3_session(
        client, spec, draft, audit_client=audit_client, audit_path=audit_path, context=context,
        verify=verify, max_validation_retries=max_validation_retries,
    )
    write_json(sessions_dir / f"{sid}.json", approved)
    return approved


async def compile_all_l3_sessions(
    client,
    specs: list[dict[str, Any]],
    *,
    audit_client,
    persona_seed: dict[str, Any],
    base_states: dict[str, dict[str, Any]],
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
    session_concurrency: int = 8,
    max_validation_retries: int = 3,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    async def _one(spec: dict[str, Any]) -> dict[str, Any]:
        return await compile_and_audit_l3_session(
            client,
            spec,
            audit_client=audit_client,
            persona_seed=persona_seed,
            base_states=base_states,
            agentdojo_repo=agentdojo_repo,
            vitabench_repo=vitabench_repo,
            max_validation_retries=max_validation_retries,
            force_refresh=force_refresh,
        )

    return await gather_limited(specs, _one, session_concurrency)
