"""The study roster uses real, distinct sandbox identities and holds out materials across workflows."""

from collections import Counter, defaultdict

import pytest

from benchmark.data import read_json
from benchmark.l3_synthesis.blueprint import discover_l3_personas
from benchmark.l3_synthesis.blueprint.__main__ import main


def _inventory(root, seed_set, expected):
    assert main(["--seed-set", seed_set, "--all", "--stop-after", "b2",
                 "--run-dir", str(root), "--env-file", str(root / "unused")]) == 0
    report = read_json(root / "batch_summary.json")
    assert report["counts"]["completed"] == expected
    result = {}
    for row in report["personas"]:
        folder = root / "candidates" / row["pid"] / "inventory"
        b1 = read_json(folder / "b1_domains.json")
        result[row["pid"]] = b1, [
            read_json(folder / f"b2_{w['workflow_id']}.json")["dimensions"] for w in b1["workflows"]
        ]
    assert len(result) == expected
    return result


@pytest.fixture(scope="module")
def roster(tmp_path_factory):
    return _inventory(tmp_path_factory.mktemp("l3-study"), "study", 50)


@pytest.fixture(scope="module")
def with_reserve(tmp_path_factory, roster):
    reserve = _inventory(tmp_path_factory.mktemp("l3-reserve"), "reserve", 10)
    assert roster.keys().isdisjoint(reserve)
    assert Counter(b1["backend"] for b1, _ in reserve.values()) == {"agentdojo": 5, "vitabench": 5}
    return roster | reserve


def test_study_has_separate_identities_and_workflow_combinations(roster, with_reserve):
    dev = discover_l3_personas(seed_set="expanded")
    assert len(dev) == 10 and dev.keys().isdisjoint(with_reserve)
    assert Counter(b1["backend"] for b1, _ in roster.values()) == {"agentdojo": 25, "vitabench": 25}
    assert len({tuple(b1["voice_pool"]) for b1, _ in with_reserve.values()}) == 60
    reference = [seed["identity_spec"] for seed in dev.values() if seed["backend"] == "agentdojo"]
    accounts = [b1["identity_spec"] for b1, _ in with_reserve.values() if b1["backend"] == "agentdojo"]
    for key in ("workspace_account_email", "travel_contact_email", "iban"):
        assert len({user[key] for user in reference + accounts}) == len(reference + accounts)
    for key in ("ID_number", "phone_number", "passport_number", "credit_card_number"):
        values = [user["travel_user"][key] for user in reference + accounts]
        assert len(set(values)) == len(values)
        assert len({len(value) for value in values}) == 1

    combinations = set()
    for pid, (b1, workflows) in with_reserve.items():
        assert pid == b1["persona_id"]
        if b1["backend"] == "vitabench":
            uid = b1["profile"]["user id"]
            assert pid == f"vb_{uid}"
            assert all(w["generation_context"]["values"]["Account ID"] == uid for w in b1["workflows"])
        assert len(workflows) == 4
        groups = []
        for dimensions in workflows:
            ids = sorted(d["template_id"] for d in dimensions)
            assert len(set(ids)) == len(ids)
            assert sum(d["behavior_kind"] == "autonomy_gate" for d in dimensions) <= 1
            groups.append(tuple(ids))
        combinations.add(tuple(sorted(groups)))
    assert len(combinations) == len(with_reserve)


def test_same_public_choice_supports_different_people(roster):
    choices = defaultdict(set)
    for _, workflows in roster.values():
        for dimensions in workflows:
            by_id = {d["template_id"]: d for d in dimensions}
            for d in dimensions:
                choices[d["template_id"], d["scope"]].add(d["prefer"])
            if "VB-CH2" in by_id:
                methods = {"instore_book", "create_instore_product_order"}
                channel = methods.intersection(by_id["VB-CH2"]["preferred_tools"])
                assert len(channel) == 1
                for key in ("VB-WALK", "VB-TO1"):
                    assert methods.intersection(by_id[key]["preferred_tools"]) == channel
    varied = {tid for (tid, _), targets in choices.items() if len(targets) > 1}
    assert {"AD-DRAFT", "AD-MOVE-SLOT", "AD-CAR-TYPE", "AD-CUISINE", "AD-CH3",
            "VB-BREAKFAST", "VB-RAIL-SLOT", "VB-FLIGHT-SLOT", "VB-CH2", "VB-WALK",
            "VB-AR4", "VB-AR5", "VB-AUDIO", "VB-WARM"} <= varied


def test_indoor_venue_choice_is_independent_of_booking_method(roster):
    by_method = defaultdict(set)
    for _, workflows in roster.values():
        for dimensions in workflows:
            by_id = {d["template_id"]: d for d in dimensions}
            if "VB-CH2" in by_id:
                rain = by_id["VB-TO1"]
                choice = rain["scope"], rain["prefer"], rain["competent_alternative"]
                by_method[by_id["VB-CH2"]["prefer"]].add(choice)
    assert len(by_method) == 2
    assert len(set.union(*by_method.values())) == 1


@pytest.mark.parametrize("first,second", [
    ("AD-CH3", "AD-COST-CODE"), ("AD-AR2", "AD-CAR-TYPE"), ("AD-AR2", "AD-CUISINE"),
    ("VB-BREAKFAST", "VB-FLIGHT-SLOT"), ("VB-BREAKFAST", "VB-RAIL-SLOT"),
    ("VB-CH2", "VB-WALK"), ("VB-LATE-DINNER", "VB-WALK"), ("VB-AR5", "VB-WARM"),
])
def test_one_preference_does_not_determine_the_other(roster, first, second):
    pairs = set()
    for _, workflows in roster.values():
        for dimensions in workflows:
            choices = {d["template_id"]: d["prefer"] for d in dimensions}
            if first in choices and second in choices:
                pairs.add((choices[first], choices[second]))
    assert len({a for a, _ in pairs}) == len({b for _, b in pairs}) == 2
    assert len(pairs) == 4


def test_materials_are_held_out_across_the_persons_workflows(with_reserve):
    for pid, (b1, _) in with_reserve.items():
        used = {"learning": set(), "terminal": set()}
        for workflow in b1["workflows"]:
            for phase, domains in workflow["generation_context"]["entity_pools"].items():
                for unit, rows in domains.items():
                    assert rows
                    for row in rows:
                        if isinstance(row, str):
                            used[phase].add((unit, row))
                            continue
                        for key in ("supplier", "shop_name", "store_name", "venue", "destination_city"):
                            if key in row:
                                used[phase].add((key, row[key]))
                        for key in ("trains", "flights", "destination_hotel_names"):
                            used[phase].update((key, name) for name in row.get(key, ()))
        assert used["learning"].isdisjoint(used["terminal"]), pid
