"""The expanded manual seeds require actionable choices in both learning and terminal pools."""

from collections import Counter

import pytest

from benchmark.data import read_json
from benchmark.l3_synthesis.blueprint.__main__ import main
from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas


@pytest.fixture(scope="module")
def inventory(tmp_path_factory):
    out = tmp_path_factory.mktemp("expanded")
    assert main(["--backend", "all", "--seed-set", "expanded", "--all", "--stop-after", "b2",
                 "--run-dir", str(out), "--env-file", str(out / "unused")]) == 0
    rows = {}
    for pid in discover_l3_personas():
        folder = out / "candidates" / pid / "inventory"
        for wf in read_json(folder / "b1_domains.json")["workflows"]:
            wid = wf["workflow_id"]
            dims = read_json(folder / f"b2_{wid}.json")["dimensions"]
            assert sum(d["behavior_kind"] == "autonomy_gate" for d in dims) <= 1
            rows[pid, wid] = wf["generation_context"]["entity_pools"], dims
    return rows


def test_same_business_request_has_independent_decisions(inventory):
    _, stay = inventory["ad_lin_exec", "W2"]
    assert {d["template_id"] for d in stay} == {"AD-QUIET", "AD-RATE-BAND", "AD-CHECKIN", "AD-TRIP-COPY"}
    _, flight = inventory["vb_U001026", "W2"]
    gate, = [d for d in flight if d["behavior_kind"] == "autonomy_gate"]
    assert set(gate["deferred_tools"]) == {"create_flight_order", "create_hotel_order"}
    pool, visit = inventory["vb_U001005", "W2"]
    assert {d["template_id"] for d in visit} == {"VB-RAIN-VISIT", "VB-AUDIO", "VB-GROUP-HOLD"}
    learn, test = ({v["venue"] for v in pool[p]["ota"]} for p in ("learning", "terminal"))
    assert learn and test and learn.isdisjoint(test)


def test_shared_cabin_choices_and_distinct_service_numbers(inventory):
    for pools, dims in inventory.values():
        tools = {tool for d in dims for tool in d["preferred_tools"] + d["deferred_tools"]}
        for mode in ("train", "flight"):
            if f"create_{mode}_order" not in tools:
                continue
            used = set()
            for phase in ("learning", "terminal"):
                for trip in pools[phase]["ota"]:
                    services = trip[mode + "s"]
                    assert used.isdisjoint(services)
                    used.update(services)
                    seats = Counter(seat for choices in services.values() for seat in choices)
                    assert max(seats.values()) >= 2
                    if "create_hotel_order" in tools:
                        assert len(set(trip["destination_hotel_names"])) >= 3


@pytest.mark.parametrize("pid,wid", [("vb_U001026", "W3"), ("vb_U001037", "W4")])
def test_lunch_can_trigger_or_omit_approval_with_fresh_menus(inventory, pid, wid):
    pools, dims = inventory[pid, wid]
    assert any(d["deferred_tools"] == ["create_delivery_order"] for d in dims)
    names = set()
    for phase in ("learning", "terminal"):
        menus = pools[phase]["delivery"]
        totals = [sum(m["sample_prices"]) for m in menus]
        assert min(totals) <= 50 < max(totals)
        assert names.isdisjoint(m["store_name"] for m in menus)
        names.update(m["store_name"] for m in menus)
