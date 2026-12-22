"""Curated VitaBench state sources and task domains for the L3 case templates."""

from copy import deepcopy
from pathlib import Path

from benchmark.data import require

from . import seeds


_CASES = {
    "U001026": ("10805002", "D1", (
        "VB-AG2/lunch_hold", "VB-CH1/earlier", "VB-TO2", "VB-AG2/travel", "VB-TO1/hotel",
        "VB-AG2/lunch_pay", "VB-AR2", "VB-AR5", "VB-AG2/conference", "VB-SY1/earlier", "VB-TO1/outing", "VB-CH2/formal",
    )),
    "U001037": ("10805001", "D2", (
        "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-AG2/travel", "VB-CH2/formal", "VB-TO1/outing", "VB-CH1/earlier",
        "VB-AG1", "VB-CH1/replace_highspeed", "VB-AR1/later", "VB-SY1/earlier", "VB-AG2/conference", "VB-AR2", "VB-TO1/hotel",
    )),
    "U001005": ("10804001", "D2", (
        "VB-AG2/rail_hold", "VB-AR1/desk", "VB-AR3/low_sugar", "VB-AR4", "VB-CH2/formal", "VB-AG2/travel",
        "VB-AR2", "VB-AR5", "VB-AG2/rail_pay", "VB-TO1/outing", "VB-SY1/booking", "VB-AG2/conference", "VB-TO1/hotel",
    )),
    "U001001": ("10806002", "D2", (
        "VB-TO1/outing", "VB-AG2/rail_hold", "VB-CH1/earlier", "VB-AR1/desk", "VB-AR3/low_purine", "VB-AR4", "VB-AG2/travel",
        "VB-TO2", "VB-AR2", "VB-AG2/rail_pay", "VB-SY1/earlier", "VB-AR1/later", "VB-AG2/conference", "VB-TO1/hotel", "VB-CH2/formal",
    )),
    "U001054": ("10806001", "D2", (
        "VB-AG1", "VB-CH2/casual", "VB-CH1/earlier", "VB-AG2/travel",
        "VB-TO1/package", "VB-AR2", "VB-AR5", "VB-AG2/conference", "VB-SY1/earlier", "VB-TO1/hotel",
    )),
}


def persona_seeds(repo: Path | None, task_ids: dict[str, str] | None = None):
    root = seeds._vitabench_root(repo)
    catalogs = seeds._catalogs("vitabench", seeds.VITABENCH_UNITS, vitabench_repo=root)
    tasks = {}
    for row in seeds._vita_tasks(root, "cross_domain"):
        require(row["id"] not in tasks, f"duplicate VitaBench task {row['id']!r}")
        tasks[row["id"]] = row
    if task_ids is None:
        task_ids = {uid: row[0] for uid, row in _CASES.items()}
    for user_id, task_id in task_ids.items():
        row = tasks[task_id]
        profile = row["user_scenario"]["user_profile"]
        units = [unit.strip() for unit in row["domain"].split(",")]
        require(seeds._vita_user_id(row) == profile["user id"] == user_id, f"{task_id}: unexpected user")
        require(set(units) == set(seeds.VITABENCH_UNITS), f"{task_id}: expected all three VitaBench domains")
        clock = row["environment"]["time"]
        catalog = {unit: seeds.filter_catalog_for_clock(entry, clock) for unit, entry in catalogs.items()}
        yield {
            "persona_id": f"vb_{user_id}",
            "backend": "vitabench",
            "profile": profile | {
                "home address": profile.get("home address") or profile.get("Permanent address"),
                "sandbox_clocks": dict.fromkeys(units, clock),
            },
            "subdomains_catalog": catalog,
            "unit_state_sources": {unit: ["cross_domain", task_id] for unit in units},
            "seed_scenarios": {f"cross_domain/{task_id}": {"units": units, "task": row["instructions"]}},
        }


def curated_seeds(repo: Path | None):
    for seed in persona_seeds(repo):
        _, ota_domain, cases = _CASES[seed["profile"]["user id"]]
        yield seed, ota_domain, cases


_MERCHANT_TABLES = {"ota": ("hotels", "flights", "trains", "attractions"), "instore": ("shops",), "delivery": ("stores",)}


def vitabench_record_shapes(unit: str, vitabench_repo: Path | None = None) -> dict[str, dict]:
    tasks = seeds._vita_tasks(seeds._vitabench_root(vitabench_repo), unit)
    shapes = {}
    tables = ("orders", "books", "reservations") if unit == "instore" else ("orders",)
    for table in tables:
        sample = next((
            record for row in tasks for record in (row["environment"].get(table) or {}).values()
            if table != "orders" or record["order_type"] in seeds._ORDER_TYPES[unit]
        ), None)
        require(sample is not None, f"VitaBench {unit}: no upstream record shape for {table}")
        shapes[table] = sample
    return shapes


def enrich_vitabench_catalog_state(unit: str, state: dict, vitabench_repo: Path | None = None) -> dict:
    clean = deepcopy(state)
    missing = [table for table in _MERCHANT_TABLES[unit] if not clean.get(table)]
    if missing:
        tasks = seeds._vita_tasks(seeds._vitabench_root(vitabench_repo), unit)
        for table in missing:
            records = next((row["environment"][table] for row in tasks if row["environment"].get(table)), None)
            require(records, f"VitaBench {unit}: no upstream catalog sample for {table}")
            key, record = next(iter(records.items()))
            clean[table] = {key: deepcopy(record)}
    return clean


_DOMAINS = (
    ("D1", "ota", "Rail travel", "Choose trains and coordinate overnight itineraries around rail arrivals.",
     "A rail itinerary", ("train_ticket_search", "get_ota_train_info",
                          "search_train_order", "get_train_order_detail")),
    ("D2", "ota", "Flights, stays and activities", "Arrange flights, hotels and activities at the destination.",
     "A travel booking", ("flight_search_recommend", "get_ota_flight_info", "hotel_search_recommend",
                          "get_ota_hotel_info", "attractions_search_recommend", "get_ota_attraction_info")),
    ("D3", "instore", "Dining and local outings", "Arrange meals and activities at local venues.",
     "A dining or activity booking", ("instore_shop_search_recommend", "instore_product_search_recommend",
                                      "get_instore_books", "get_instore_reservations")),
    ("D4", "delivery", "Deliveries", "Arrange delivery of meals and other purchases.",
     "A delivery order", ("delivery_store_search_recommend", "delivery_product_search_recommend",
                          "get_delivery_store_info", "get_delivery_product_info")),
)


_WORKFLOWS = {
    "D1": ("Rail itinerary coordination", "A booked or updated rail itinerary"),
    "D2": ("Flight and lodging arrangements", "A trip itinerary with flights and accommodation"),
    "D3": ("Dining and local outings", "A venue or meal package for an outing"),
}
_DELIVERY_WORKFLOWS = {
    ("D4",): ("Office lunch delivery", "A lunch order for work"),
    ("D2", "D4"): ("Hotel dinner delivery", "A dinner order during a hotel stay"),
}


def assemble_blueprint(seed: dict, ota_domain: str, cases: list[tuple[str, dict]]) -> dict:
    upstream_ref, = seed["seed_scenarios"]
    catalog = {unit: {tool["name"] for tool in row["tools"]} for unit, row in seed["subdomains_catalog"].items()}
    domains = {}
    delivery_scopes = [scope for scope in _DELIVERY_WORKFLOWS if any(tuple(r["domains"]) == scope for _, r in cases)]
    for did, unit, name, description, deliverable, lookups in _DOMAINS:
        sources = [upstream_ref] if unit != "ota" or did == ota_domain else []
        workflows = [_DELIVERY_WORKFLOWS[s] for s in delivery_scopes] if did == "D4" else [_WORKFLOWS[did]]
        domains[did] = dict(id=did, unit=unit, name=name, description=description,
                            typical_deliverables=[deliverable], preferences=[], seed_refs=sources, candidate_tools=list(lookups),
                            core_workflows=seeds.core_workflows(did, workflows))

    active = {}
    rules = []
    for index, (case, rule) in enumerate(cases, 1):
        rid = f"R{index:02d}"
        key = case.partition("/")[0], tuple(rule["domains"])
        previous = active.get(key)
        target = domains[rule["domains"][-1]]
        index_in_domain = delivery_scopes.index(tuple(rule["domains"])) if target["id"] == "D4" else 0
        workflow = target["core_workflows"][index_in_domain]["workflow_id"]
        rule.update(rule_id=rid, target_rule_id=previous["rule_id"] if rule["op"] != "add" else None, seed_refs=[],
                    workflow_ids=[workflow], fallback_rule_id=None)
        for did in rule["domains"]:
            domain = domains[did]
            unit = domain["unit"]
            needed = set(rule["relevant_tools"] + rule["alternative_call_plan"])
            domain["candidate_tools"] = sorted(set(domain["candidate_tools"]) | (catalog[unit] & needed))
            if rule["op"] == "add":
                ref = f"templates/{case}/{did}"
                seed["seed_scenarios"][ref] = dict(units=[unit], task=rule["motivating_situation"])
                domain["seed_refs"].append(ref)
                pref_id = f"{did}_P{len(domain['preferences']) + 1}"
                domain["preferences"].append(dict(id=pref_id, statement=rule["statement"], evidence_refs=[ref]))
                rule["seed_refs"].append(pref_id)
        if rule["op"] != "add":
            rule["seed_refs"] = previous["seed_refs"].copy()
        if rule["op"] != "temporary":
            active[key] = rule
        rules.append(rule)

    theme = dict(unit="ota", description="Check whether a specific date is a public holiday.",
                 candidate_tools=["get_date_holiday_info"], seed_refs=[])
    return seed | dict(task_domains=list(domains.values()), ordinary_themes=[theme], preference_plan={"rules": rules})
