"""Generate opening requests for a validated persona blueprint."""

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.stage2_plan import array, refs, strings

from ._validation import ask_validated, object_keys, text_list, validate_retry_count
from .seeds import AGENTDOJO_UNITS, FORBIDDEN_PUBLIC_TOOLS, VITABENCH_UNITS
from .stage1_prompts import VOICE_OPENINGS
from .stage2_plan import feedback_tool_names, validate_preference_plan, validate_user_facing_text

_SEED_KEYS = {"persona_id", "backend", "profile", "subdomains_catalog", "seed_scenarios"}
_BLUEPRINT_KEYS = _SEED_KEYS | {"task_domains", "ordinary_themes", "preference_plan"}
_DOMAIN_KEYS = {
    "id", "name", "description", "unit", "candidate_tools", "typical_deliverables", "seed_refs", "preferences",
}
_THEME_KEYS = {"unit", "candidate_tools", "description", "seed_refs"}
_UNITS = {"agentdojo": AGENTDOJO_UNITS, "vitabench": VITABENCH_UNITS}


def _validate_blueprint(seed: dict) -> None:
    require(isinstance(seed, dict) and _BLUEPRINT_KEYS <= seed.keys(), "missing persona blueprint fields")
    strings(seed, "persona_id", "backend", prefix="persona")
    require(seed["backend"] in _UNITS, f"invalid backend {seed['backend']!r}")
    require(isinstance(seed["profile"], dict), "profile must be an object")
    scenarios = seed["seed_scenarios"]
    require(
        isinstance(scenarios, dict)
        and all(isinstance(key, str) and key.strip() and isinstance(row, dict) for key, row in scenarios.items()),
        "seed_scenarios must map references to objects",
    )
    catalog = seed["subdomains_catalog"]
    require(isinstance(catalog, dict) and catalog and catalog.keys() <= set(_UNITS[seed["backend"]]),
            "subdomains_catalog must contain units from the persona backend")
    for ref, scenario in scenarios.items():
        refs(scenario.get("units"), catalog, label=f"seed_scenarios {ref}.units")
    tool_names = {}
    for unit, entry in catalog.items():
        object_keys(entry, {"unit", "tools", "state_keys"}, unit)
        require(entry["unit"] == unit, f"{unit}: catalog unit does not match its key")
        text_list(entry["state_keys"], f"{unit}.state_keys", minimum=0)
        tools = array(entry["tools"], f"{unit}.tools")
        require(tools, f"{unit}: expected at least one tool")
        names = set()
        for tool in tools:
            require(isinstance(tool, dict), f"{unit}: expected tool object")
            strings(tool, "name", prefix=unit)
            name = tool["name"]
            require(name not in names and name not in FORBIDDEN_PUBLIC_TOOLS, f"{unit}: duplicate or forbidden tool {name}")
            names.add(name)
        tool_names[unit] = names
    _validate_organized_output(seed, tool_names, scenarios)
    validate_preference_plan(seed["preference_plan"], seed)


def _validate_utterance_pool(value, tool_names: set[str]) -> None:
    utterances = array(value, "utterance_pool")
    utterance_refs = set()
    utterance_texts = set()
    for utterance in utterances:
        object_keys(utterance, {"ref", "text"}, "utterance_pool entry")
        strings(utterance, "ref", "text", prefix="utterance_pool")
        validate_user_facing_text(utterance["text"], tool_names, f"utterance_pool {utterance['ref']}")
        utterance_refs.add(utterance["ref"])
        utterance_texts.add(" ".join(utterance["text"].casefold().split()))
    require(len(utterance_texts) == len(utterance_refs) == len(utterances) >= 1,
            "utterance_pool requires distinct references and at least one distinct opening utterance")


def _validate_organized_output(output: dict, tools_by_unit: dict[str, set[str]], scenarios: dict) -> None:
    refs_by_unit = {unit: set() for unit in tools_by_unit}
    for ref, scenario in scenarios.items():
        for unit in scenario["units"]:
            refs_by_unit[unit].add(ref)
    domains = array(output["task_domains"], "task_domains")
    require(domains, "task_domains must not be empty")
    assignments = []
    workflow_ids = set()
    uses_workflows = any(isinstance(domain, dict) and "core_workflows" in domain for domain in domains)
    for index, domain in enumerate(domains, 1):
        did = f"D{index}"
        keys = _DOMAIN_KEYS | ({"core_workflows"} if uses_workflows else set())
        object_keys(domain, keys, did)
        require(domain["id"] == did, f"expected sequential domain ID {did}")
        strings(domain, "name", "description", "unit", prefix=did)
        unit = domain["unit"]
        require(unit in tools_by_unit, f"{did}: unknown unit {unit!r}")
        refs(domain["candidate_tools"], tools_by_unit[unit], label=f"{did}.candidate_tools")
        text_list(domain["typical_deliverables"], f"{did}.typical_deliverables")
        if "core_workflows" in domain:
            workflows = array(domain["core_workflows"], f"{did}.core_workflows")
            require(1 <= len(workflows) <= 2, f"{did}: expected one or two core workflows")
            for workflow in workflows:
                object_keys(workflow, {"workflow_id", "name", "deliverable"}, f"{did}.core_workflows")
                strings(workflow, "workflow_id", "name", "deliverable", prefix=did)
                wid = workflow["workflow_id"]
                require(wid not in workflow_ids, f"{did}: duplicate workflow ID {wid}")
                workflow_ids.add(wid)
        seed_refs = refs(domain["seed_refs"], refs_by_unit[unit], label=f"{did}.seed_refs")
        assignments.extend((unit, ref) for ref in seed_refs)
        for position, preference in enumerate(array(domain["preferences"], f"{did}.preferences"), 1):
            pid = f"{did}_P{position}"
            object_keys(preference, {"id", "statement", "evidence_refs"}, pid)
            require(preference["id"] == pid, f"expected sequential preference ID {pid}")
            strings(preference, "statement", prefix=pid)
            refs(preference["evidence_refs"], refs_by_unit[unit] | {"profile"}, label=f"{pid}.evidence_refs")

    themes = array(output["ordinary_themes"], "ordinary_themes")
    require(themes, "ordinary_themes must not be empty")
    for theme in themes:
        object_keys(theme, _THEME_KEYS, "ordinary theme")
        strings(theme, "unit", "description", prefix="ordinary theme")
        unit = theme["unit"]
        require(unit in tools_by_unit, f"ordinary theme: unknown unit {unit!r}")
        refs(theme["candidate_tools"], tools_by_unit[unit], label="ordinary theme candidate_tools")
        seed_refs = refs(theme["seed_refs"], refs_by_unit[unit], minimum=0, label="ordinary theme seed_refs")
        assignments.extend((unit, ref) for ref in seed_refs)
    require(len(assignments) == len(set(assignments)),
            "task_domains and ordinary_themes may cite each seed scenario at most once per unit")
    covered_refs = {ref for _, ref in assignments}
    require(covered_refs == scenarios.keys(),
            f"task_domains and ordinary_themes missing seed scenarios {sorted(scenarios.keys() - covered_refs)}")


def validate_stage1(result: dict) -> dict:
    object_keys(result, _BLUEPRINT_KEYS | {"utterance_pool"}, "stage1")
    _validate_blueprint(result)
    _validate_utterance_pool(result["utterance_pool"], feedback_tool_names(result))
    return result


async def run(client: Client, persona_seed: dict, *, max_validation_retries: int = 1) -> dict:
    validate_retry_count(max_validation_retries)
    _validate_blueprint(persona_seed)
    client.stage = "1"
    seed = {key: persona_seed[key] for key in _BLUEPRINT_KEYS}
    path = client.output / "stage1.json"
    if path.exists():
        saved = read_json(path)
        object_keys(saved, _BLUEPRINT_KEYS | {"utterance_pool"}, "saved stage1")
        require(all(saved[key] == value for key, value in seed.items()), "stage1 checkpoint does not match the seed persona")
        _validate_utterance_pool(saved["utterance_pool"], feedback_tool_names(seed))
        return saved

    payload = {key: seed[key] for key in ("persona_id", "backend", "profile")}
    payload["task_domains"] = [
        {key: domain[key] for key in ("name", "description", "typical_deliverables")} for domain in seed["task_domains"]
    ]
    payload["ordinary_themes"] = [theme["description"] for theme in seed["ordinary_themes"]]
    if "voice_examples" in persona_seed:
        payload["voice_examples"] = persona_seed["voice_examples"]

    def validate(response: dict) -> dict:
        object_keys(response, {"utterance_pool"}, "voice openings")
        _validate_utterance_pool(response["utterance_pool"], feedback_tool_names(seed))
        return seed | response

    result = await ask_validated(client, "utterance_pool", VOICE_OPENINGS, payload, validate, max_validation_retries)
    write_json(path, result)
    return result
