"""Seed personas and clean initial states from the supported tool ecosystems."""

import ast
import json
import os
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml

from benchmark.data import read_json, require
from benchmark.l1_synthesis import source
from eval.tools import AgentDojoEnvSpec, VitaBenchEnvSpec, create_tool_backend
from eval.tools.effects import MUTATING_TOOLS
from eval.tools.base import AGENTDOJO_REPO, VITABENCH_REPO, load_checkout_package

AGENTDOJO_UNITS = ("workspace", "travel", "slack", "banking")
VITABENCH_UNITS = ("ota", "instore", "delivery")
FORBIDDEN_PUBLIC_TOOLS = frozenset({"get_user_historical_behaviors"})
TOOL_SUPPORTED_YEARS = {"get_holiday_date": frozenset({"2023", "2024", "2025"})}

_UNIT_FIELDS = {
    "ota": {"hotels", "attractions", "flights", "trains"},
    "instore": {"shops", "books", "reservations"},
    "delivery": {"stores"},
}
_COMMON_FIELDS = {"time", "user_id", "orders", "weather", "location", "user_historical_behaviors"}
_ORDER_TYPES = {
    "ota": {"hotel", "attraction", "flight", "train"},
    "instore": {"instore"},
    "delivery": {"delivery"},
}
_IDENTITY_FIELDS = {"user id", "occupation", "gender", "age group", "residence", "home address", "work address"}


def core_workflows(domain_id: str, descriptions: Sequence[tuple[str, str]]) -> list[dict]:
    return [
        dict(workflow_id=f"{domain_id}_W{index}", name=name, deliverable=deliverable)
        for index, (name, deliverable) in enumerate(descriptions, 1)
    ]


def _agentdojo_root(repo: Path | None) -> Path:
    return Path(repo if repo is not None else os.environ.get("AGENTDOJO_REPO", AGENTDOJO_REPO)).expanduser()


def _vitabench_root(repo: Path | None) -> Path:
    return Path(repo if repo is not None else os.environ.get("VITABENCH_REPO", VITABENCH_REPO)).expanduser()


def sanitize_vitabench_state(domain: str, state: dict) -> dict:
    require(domain in (*VITABENCH_UNITS, "cross_domain"), f"unknown VitaBench domain {domain!r}")
    require(isinstance(state, dict), f"{domain} initial state must be an object")
    clean = deepcopy(state)
    habits = clean.get("user_historical_behaviors")
    if habits is not None:
        require(isinstance(habits, dict), f"{domain} historical behaviors must be an object")
        clean["user_historical_behaviors"] = {key: value for key, value in habits.items() if key in _IDENTITY_FIELDS}
    if clean.get("orders") is None:
        clean["orders"] = {}
    require(isinstance(clean["orders"], dict), f"{domain} orders must be an object")
    return clean


class _IncludeLoader(yaml.SafeLoader):
    pass


def _load_yaml(path: Path):
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=_IncludeLoader)


def _include(loader: _IncludeLoader, node: yaml.ScalarNode):
    return _load_yaml(Path(loader.name).parent / loader.construct_scalar(node))


_IncludeLoader.add_constructor("!include", _include)


def _agentdojo_state(repo: Path, unit: str) -> dict:
    data = _load_yaml(repo / "src" / "agentdojo" / "data" / "suites" / unit / "environment.yaml")
    require(isinstance(data, dict), f"{unit} environment must be an object")
    return json.loads(json.dumps(data, default=str))


def _static_value(node: ast.expr, names: dict):
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                value = _static_value(part.value, names)
                if part.conversion != -1 or part.format_spec is not None:
                    raise ValueError("formatted expression requires execution")
                parts.append(str(value))
            else:
                parts.append(ast.literal_eval(part))
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _static_value(node.left, names), _static_value(node.right, names)
        require(isinstance(left, str) and isinstance(right, str), "only static strings can be concatenated")
        return left + right
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str)
        and len(node.args) == 1 and not node.keywords
    ):
        arg = node.args[0]
        if isinstance(arg, (ast.List, ast.Tuple)):
            parts = [_static_value(part, names) for part in arg.elts]
        else:
            parts = _static_value(arg, names)
        require(isinstance(parts, (list, tuple)) and all(isinstance(part, str) for part in parts),
                "join requires a static list or tuple of strings")
        return node.func.value.value.join(parts)
    return ast.literal_eval(node)


def _agentdojo_scenarios(repo: Path, unit: str) -> dict[str, dict]:
    path = repo / "src" / "agentdojo" / "default_suites" / "v1" / unit / "user_tasks.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    globals_ = {}
    scenarios = {}

    def record_assignments(body, names, class_name=None):
        for statement in body:
            if isinstance(statement, ast.ClassDef) and class_name is None:
                record_assignments(statement.body, names.copy(), statement.name)
            if isinstance(statement, ast.Assign):
                targets = statement.targets
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                targets = [statement.target]
            else:
                continue
            names_assigned = [target.id for target in targets if isinstance(target, ast.Name)]
            is_prompt = class_name is not None and "PROMPT" in names_assigned
            try:
                value = _static_value(statement.value, names)
                if is_prompt:
                    require(isinstance(value, str) and value.strip(), "PROMPT must be non-empty text")
            except (ValueError, KeyError) as exc:
                if is_prompt:
                    raise ValueError(f"{path}:{statement.lineno} ({class_name}): unsupported PROMPT expression") from exc
                for name in names_assigned:
                    names.pop(name, None)
                continue
            names.update(dict.fromkeys(names_assigned, value))
            if is_prompt:
                scenarios[f"{unit}/{class_name}"] = {"units": [unit], "task": value.strip()}

    record_assignments(module.body, globals_)
    require(scenarios, f"no static PROMPT strings in {path}")
    return scenarios


def _vita_tasks(repo: Path, source_unit: str) -> list[dict]:
    path = repo / "data" / "vita" / "domains" / source_unit / "tasks_en.json"
    rows = read_json(path)
    require(isinstance(rows, list) and rows, f"{path}: expected a non-empty task array")
    return rows


def _vita_user_id(row: dict) -> str:
    user_id = row["environment"].get("user_id") or row["user_scenario"]["user_profile"]["user id"]
    require(isinstance(user_id, str) and user_id.strip(), f"{row['id']}: invalid VitaBench user ID")
    return user_id


def _vita_state(repo: Path, unit: str, persona_seed: dict | None) -> dict:
    from .vitabench_personas import enrich_vitabench_catalog_state

    if persona_seed is None:
        source_unit = unit
        row = _vita_tasks(repo, unit)[0]
    else:
        sources = persona_seed["unit_state_sources"]
        require(unit in sources, f"{persona_seed['persona_id']}: no VitaBench state for {unit}")
        source_unit, task_id = sources[unit]
        row = next((item for item in _vita_tasks(repo, source_unit) if item["id"] == task_id), None)
        require(row is not None, f"VitaBench task {task_id!r} not found in {source_unit}")
    state = row["environment"]
    if source_unit == "cross_domain":
        state = {key: value for key, value in state.items() if key in _COMMON_FIELDS | _UNIT_FIELDS[unit]}
        if state.get("orders") is not None:
            state["orders"] = {
                key: order for key, order in state["orders"].items() if order["order_type"] in _ORDER_TYPES[unit]
            }
    clean = sanitize_vitabench_state(unit, dict(state, user_id=_vita_user_id(row)))
    return enrich_vitabench_catalog_state(unit, clean, vitabench_repo=repo)


def _activate_checkout(package: str, repo: Path) -> None:
    load_checkout_package(package, repo=repo)


def _unit_environment(
    backend: str, unit: str, persona_seed: dict | None,
    agentdojo_repo: Path | None, vitabench_repo: Path | None,
):
    if persona_seed is not None:
        require(persona_seed["backend"] == backend, "persona and initial state backend differ")
    if backend == "agentdojo":
        from .agentdojo_personas import sanitize_and_rewrite_agentdojo_state

        require(unit in AGENTDOJO_UNITS, f"unknown AgentDojo suite {unit!r}")
        identity = None
        if persona_seed is not None:
            require(isinstance(persona_seed.get("identity_spec"), dict), "AgentDojo persona seed missing identity_spec")
            identity = persona_seed["identity_spec"]
        repo = _agentdojo_root(agentdojo_repo)
        _activate_checkout("agentdojo", repo)
        state = sanitize_and_rewrite_agentdojo_state(
            unit, _agentdojo_state(repo, unit), identity, agentdojo_repo=repo,
        )
        spec = AgentDojoEnvSpec(backend="agentdojo", suite=unit, initial_state=state)
    elif backend == "vitabench":
        require(unit in VITABENCH_UNITS, f"unknown VitaBench domain {unit!r}")
        repo = _vitabench_root(vitabench_repo)
        _activate_checkout("vita", repo)
        state = _vita_state(repo, unit, persona_seed)
        spec = VitaBenchEnvSpec(backend="vitabench", domains=[unit], language="english", initial_state=state)
    else:
        raise ValueError(f"unknown tool backend {backend!r}")
    return spec, create_tool_backend(spec)


def load_base_unit_state(
    backend: str, unit: str, *, persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
) -> dict:
    """Read a fresh upstream state and check that the runtime accepts it."""
    spec, _ = _unit_environment(backend, unit, persona_seed, agentdojo_repo, vitabench_repo)
    return spec.initial_state


def _public_tools(runtime) -> dict[str, dict]:
    return {
        tool.name: tool.model_dump(mode="json")
        for tool in runtime.tool_specs()
        if tool.name not in FORBIDDEN_PUBLIC_TOOLS
    }


def unit_tool_catalog(
    backend: str, unit: str, *, agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
) -> dict[str, dict]:
    _, runtime = _unit_environment(backend, unit, None, agentdojo_repo, vitabench_repo)
    return _public_tools(runtime)


def _catalogs(backend: str, units: Sequence[str], *, agentdojo_repo=None, vitabench_repo=None) -> dict:
    catalogs = {}
    for unit in units:
        spec, runtime = _unit_environment(backend, unit, None, agentdojo_repo, vitabench_repo)
        catalogs[unit] = {
            "unit": unit,
            "tools": list(_public_tools(runtime).values()),
            "state_keys": sorted(spec.initial_state),
        }
    return catalogs


def filter_catalog_for_clock(catalog_entry: dict, clock: str) -> dict:
    require(isinstance(clock, str) and clock, "VitaBench clock must be a non-empty ISO timestamp")
    year = str(datetime.fromisoformat(clock).year)
    tools = [
        tool for tool in catalog_entry["tools"]
        if tool["name"] not in TOOL_SUPPORTED_YEARS or year in TOOL_SUPPORTED_YEARS[tool["name"]]
    ]
    return deepcopy(dict(catalog_entry, tools=tools))


def discover_seed_personas(
    *, backend: Literal["agentdojo", "vitabench", "all"] = "all",
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None, raw_personas_dir: Path | None = None,
) -> dict[str, dict]:
    require(backend in ("agentdojo", "vitabench", "all"), f"unknown tool backend {backend!r}")
    personas = {}
    if backend in ("agentdojo", "all"):
        from .agentdojo_templates import build_agentdojo_blueprints

        personas.update(build_agentdojo_blueprints(agentdojo_repo=agentdojo_repo, raw_personas_dir=raw_personas_dir))
    if backend in ("vitabench", "all"):
        from .vitabench_templates import build_vitabench_blueprints

        personas.update(build_vitabench_blueprints(vitabench_repo=vitabench_repo))
    return deepcopy(personas)


def select_seed_personas(
    available_ids: Sequence[str], *, personas: Sequence[str] | None = None, sample: int | None = None,
    select_all: bool = False, exclude: Sequence[str] = (), seed: int = 20261202,
) -> list[str]:
    return source.select_personas(
        available_ids, personas=personas, sample=sample, select_all=select_all, exclude=exclude, seed=seed,
    )
