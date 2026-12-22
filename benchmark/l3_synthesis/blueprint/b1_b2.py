"""Stage B1 and B2 persona discovery, workflow checkpoints, and real-backend feasibility pre-checks."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis import source
from benchmark.l3_synthesis import seeds, stage3_env
from .sandbox_context import build_generation_contexts
from benchmark.l3_synthesis.blueprint.env import (
    bind_tool_checkouts,
    collect_tool_param_keys,
    load_clean_base_states,
    validate_clean_user_text,
)
from benchmark.l3_synthesis.blueprint.preferences import BEHAVIOR_KINDS
from benchmark.l3_synthesis.blueprint.templates_ad import build_agentdojo_persona_blueprints
from benchmark.l3_synthesis.blueprint.templates_vb import build_vitabench_persona_blueprints

SEED_SETS = ("original", "expanded", "study", "reserve")

NATIVE_CONFIRMATION_PAYMENTS = frozenset({
    "pay_attraction_order",
    "pay_delivery_order",
    "pay_flight_order",
    "pay_hotel_order",
    "pay_instore_order",
    "pay_train_order",
})


def discover_l3_personas(
    *,
    backend: Literal["agentdojo", "vitabench", "all"] = "all",
    seed_set: Literal["original", "expanded", "study", "reserve"] = "original",
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
    raw_personas_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    require(backend in {"agentdojo", "vitabench", "all"}, f"unknown backend {backend!r}")
    require(seed_set in SEED_SETS, f"unknown seed set {seed_set!r}")
    bound = bind_tool_checkouts(backend=backend, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo)
    personas: dict[str, dict[str, Any]] = {}
    if backend in {"agentdojo", "all"}:
        personas.update(
            build_agentdojo_persona_blueprints(
                agentdojo_repo=bound["agentdojo"],
                raw_personas_dir=raw_personas_dir,
                seed_set=seed_set,
            )
        )
    if backend in {"vitabench", "all"}:
        personas.update(build_vitabench_persona_blueprints(
            vitabench_repo=bound["vitabench"], seed_set=seed_set,
        ))
    return deepcopy(personas)


def select_l3_personas(
    available_ids: Sequence[str],
    *,
    personas: Sequence[str] | None = None,
    sample: int | None = None,
    select_all: bool = False,
    exclude: Sequence[str] = (),
    seed: int = 20261202,
) -> list[str]:
    return source.select_personas(
        available_ids,
        personas=personas,
        sample=sample,
        select_all=select_all,
        exclude=exclude,
        seed=seed,
    )


def _clean_voice_pool(persona_seed: dict[str, Any]) -> list[str]:
    all_tools = [
        tool
        for entry in persona_seed["subdomains_catalog"].values()
        for tool in entry["tools"]
    ]
    tool_names = {tool["name"] for tool in all_tools}
    param_keys = collect_tool_param_keys(all_tools)
    seen: set[str] = set()
    clean: list[str] = []
    for row in persona_seed.get("voice_examples", ()):
        text = row["text"] if isinstance(row, dict) else str(row)
        try:
            validated = validate_clean_user_text(
                text,
                tool_names=tool_names,
                param_keys=param_keys,
                label="voice_sample",
            )
        except ValueError:
            continue
        norm = " ".join(validated.casefold().split())
        if norm not in seen:
            seen.add(norm)
            clean.append(validated)
    if not clean:
        clean = [
            "Please handle that for today and share a brief summary.",
            "Thanks, check the records first and let me know.",
            "Keep it crisp and straightforward.",
        ]
    return clean


def precheck_persona_b1_b2(
    persona_seed: dict[str, Any],
    *,
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = persona_seed["persona_id"]
    backend = persona_seed["backend"]
    workflows = persona_seed["workflows"]
    require(isinstance(workflows, list) and 1 <= len(workflows) <= 4, f"{pid}: expected 1–4 workflows")
    require(len({wf["workflow_id"] for wf in workflows}) == len(workflows), f"{pid}: duplicate workflow ID")
    all_units = list(dict.fromkeys(unit for wf in workflows for unit in wf["units"]))
    base_states = load_clean_base_states(
        backend,
        all_units,
        persona_seed=persona_seed,
        agentdojo_repo=agentdojo_repo,
        vitabench_repo=vitabench_repo,
    )

    b1_workflows = []
    b2_list = []
    for wf in workflows:
        wid = wf["workflow_id"]
        units = list(wf["units"])
        if backend == "agentdojo":
            require(len(units) == 1 and units[0] in seeds.AGENTDOJO_UNITS, f"{pid} {wid}: single AgentDojo suite required")
        else:
            require(bool(units) and set(units) <= set(seeds.VITABENCH_UNITS), f"{pid} {wid}: invalid VitaBench units")
        allowed = list(wf["allowed_tool_names"])
        require(seeds.FORBIDDEN_PUBLIC_TOOLS.isdisjoint(allowed), f"{pid} {wid}: forbidden public tool in allowlist")

        spec, wire_tools = stage3_env.build_tool_env(
            backend,
            dict(units=units, allowed_tool_names=allowed),
            {},
            base_states={u: base_states[u] for u in units},
            persona_seed=persona_seed,
            agentdojo_repo=agentdojo_repo,
            vitabench_repo=vitabench_repo,
        )
        wire_names = {tool["name"] for tool in wire_tools}
        require(wire_names == set(allowed), f"{pid} {wid}: backend tool mismatch")
        if backend == "vitabench":
            states = [spec.initial_state] if len(units) == 1 else list(spec.initial_state.values())
            for st in states:
                require(st.get("orders") == {}, f"{pid} {wid}: historical orders must be empty in base state")
                if "books" in st:
                    require(st["books"] == {} and st["reservations"] == {}, f"{pid} {wid}: instore history must be empty")

        dims = wf["dimensions"]
        require(isinstance(dims, list) and len(dims) >= 2, f"{pid} {wid}: expected >= 2 orthogonal dimensions")
        b2_dims = []
        for idx, dim in enumerate(dims, 1):
            require(dim["dimension_id"] == f"{wid}_{idx}" and dim["index"] == idx, f"{pid} {wid}: non-sequential dimension")
            require(dim["behavior_kind"] in BEHAVIOR_KINDS, f"{pid} {wid}: invalid behavior_kind {dim['behavior_kind']!r}")
            for group in ("preferred_tools", "deferred_tools", "alternative_tools", "remediation_tools"):
                require(set(dim[group]) <= wire_names, f"{pid} {wid} {dim['dimension_id']}: {group} outside allowlist")
            if dim["behavior_kind"] == "autonomy_gate":
                require(bool(dim["deferred_tools"]), f"{pid} {wid} {dim['dimension_id']}: autonomy_gate requires deferred_tools")
                require(
                    NATIVE_CONFIRMATION_PAYMENTS.isdisjoint(dim["deferred_tools"]),
                    f"{pid} {wid} {dim['dimension_id']}: personal gate forbidden on native confirmation payment tools",
                )
                require(
                    bool(set(dim["deferred_tools"]) & seeds.MUTATING_TOOLS),
                    f"{pid} {wid} {dim['dimension_id']}: deferred_tools must mutate sandbox state",
                )
            b2_dims.append(deepcopy(dim))

        b1_workflows.append(dict(
            workflow_id=wid,
            name=wf["name"],
            deliverable=wf["deliverable"],
            units=units,
            allowed_tool_names=allowed,
        ))
        b2_list.append(dict(
            workflow_id=wid,
            dimensions=b2_dims,
        ))

    contexts = build_generation_contexts(persona_seed, base_states, vitabench_repo)
    for workflow in b1_workflows:
        workflow["generation_context"] = contexts[workflow["workflow_id"]]
    b1 = dict(
        persona_id=pid,
        backend=backend,
        profile=deepcopy(persona_seed["profile"]),
        identity_spec=deepcopy(persona_seed.get("identity_spec")),
        voice_pool=_clean_voice_pool(persona_seed),
        workflows=b1_workflows,
    )
    return b1, b2_list


def run_l3_b1_b2(
    output_dir: Path,
    persona_seed: dict[str, Any],
    *,
    agentdojo_repo: Path | None = None,
    vitabench_repo: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    b1, b2_list = precheck_persona_b1_b2(
        persona_seed,
        agentdojo_repo=agentdojo_repo,
        vitabench_repo=vitabench_repo,
    )
    write_l3_b1_b2(output_dir, b1, b2_list)
    return b1, b2_list


def write_l3_b1_b2(output_dir: Path, b1: dict, b2_list: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    b1_path = output_dir / "b1_domains.json"
    if not b1_path.exists() or read_json(b1_path) != b1:
        write_json(b1_path, b1)
    for row in b2_list:
        b2_path = output_dir / f"b2_{row['workflow_id']}.json"
        if not b2_path.exists() or read_json(b2_path) != row:
            write_json(b2_path, row)
