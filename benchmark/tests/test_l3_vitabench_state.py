from copy import deepcopy

import pytest

from benchmark.l3_synthesis import seeds
from benchmark.l3_synthesis.stage3_env import build_tool_env, load_base_states, summarize_base_state, summarize_states
from benchmark.l3_synthesis.vitabench_personas import enrich_vitabench_catalog_state, vitabench_record_shapes
from benchmark.tests.l3_synthesis_helpers import vitabench_personas


@pytest.mark.parametrize("units", [["ota"], ["instore"], ["delivery"], ["ota", "instore"]])
def test_scenario_clock_override(vitabench_personas, units):
    clock = "2024-08-04 09:30:00"
    overrides = {"time": clock} if len(units) == 1 else {unit: {"time": clock} for unit in units}
    spec, _ = build_tool_env("vitabench", dict(units=units, allowed_tool_names=["weather"]), overrides,
                             persona_seed=vitabench_personas["vb_U001026"])
    states = [spec.initial_state] if len(units) == 1 else [spec.initial_state[unit] for unit in units]
    assert all(state["time"] == clock for state in states)


def test_merchant_catalog_samples_preserve_persona_state(vitabench_personas):
    repo = seeds._vitabench_root(None)
    tables = {"ota": ["hotels", "flights", "trains", "attractions"], "instore": ["shops"], "delivery": ["stores"]}
    samples = {}
    for unit, names in tables.items():
        tasks = seeds._vita_tasks(repo, unit)
        for table in names:
            records = next(row["environment"][table] for row in tasks if row["environment"].get(table))
            samples[table] = dict([next(iter(records.items()))])
    sources = {row["id"]: row["environment"] for row in seeds._vita_tasks(repo, "cross_domain")}
    order_types = {"ota": {"hotel", "flight", "train", "attraction"}, "instore": {"instore"}, "delivery": {"delivery"}}
    mixed = dict(vitabench_personas["vb_U001026"], unit_state_sources={
        unit: vitabench_personas[pid]["unit_state_sources"][unit]
        for unit, pid in zip(seeds.VITABENCH_UNITS, ("vb_U001026", "vb_U001037", "vb_U001005"), strict=True)
    })
    for bp in [*vitabench_personas.values(), mixed]:
        summary = summarize_base_state("vitabench", seeds.VITABENCH_UNITS, persona_seed=bp, vitabench_repo=repo)
        for unit, names in tables.items():
            source = sources[bp["unit_state_sources"][unit][1]]
            state = seeds.load_base_unit_state("vitabench", unit, persona_seed=bp, vitabench_repo=repo)
            assert state["time"] == source["time"] and state["user_id"] == source["user_id"]
            assert state["orders"] == {key: order for key, order in source["orders"].items()
                                       if order["order_type"] in order_types[unit]}
            if unit == "instore":
                assert state["books"] == source["books"]
                assert state["reservations"] == source["reservations"]
            for table in names:
                assert state[table] == (source.get(table) or samples[table])
                assert summary[unit][table]["sample_record"]
            raw = state | {table: source.get(table, {}) for table in names}
            original = deepcopy(raw)
            enriched = enrich_vitabench_catalog_state(unit, raw, repo)
            assert raw == original and enriched == state and enriched["orders"] is not raw["orders"]


def test_empty_collections_have_shapes_only_in_compiler_summary(vitabench_personas):
    units = seeds.VITABENCH_UNITS
    base = load_base_states("vitabench", units, persona_seed=vitabench_personas["vb_U001026"])
    original = deepcopy(base)
    summary = summarize_states(base, units)
    plan = dict(units=list(units), allowed_tool_names=["weather"])
    spec, _ = build_tool_env("vitabench", plan, {}, base_states=base)
    for unit in units:
        assert summary[unit].keys() == spec.initial_state[unit].keys() - {"user_historical_behaviors"}
        fields = {"orders": {"store_id", "order_type", "products"}}
        if unit == "instore":
            fields.update(books={"shop_id", "book_time"}, reservations={"shop_id", "reservation_time"})
        for table, required in fields.items():
            assert spec.initial_state[unit][table] == {}
            hint = summary[unit][table]
            assert hint.keys() == {"size", "sample_record"} and hint["size"] == 0
            assert required <= hint["sample_record"].keys()
        assert summary[unit]["orders"]["sample_record"]["order_type"] in seeds._ORDER_TYPES[unit]
    instore_samples = vitabench_record_shapes("instore")
    for table in ("reservations", "orders"):
        assert summary["instore"][table]["sample_record"]["status"] == instore_samples[table]["status"]
    assert base == original
