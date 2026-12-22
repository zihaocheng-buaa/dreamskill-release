from collections import Counter

import pytest

from benchmark.data import write_json
from benchmark.l1_synthesis.blueprint.b4_voices import _build_voice_pool
from benchmark.l1_synthesis.blueprint.common import user_id_for
from benchmark.l2_synthesis.adapters import cross_domain, cupid
from benchmark.l2_synthesis.blueprint.source import discover_unified_sources
from benchmark.l2_synthesis.unified_source import SourceEpisode, load_unified_user


def test_cupid_inventory_uses_distinct_people_and_activity_sets():
    domains = {name: a.domain for name, a in cross_domain.ACTIVITIES.items()}
    donors = set()
    for person, name, indices, domain, _ in cupid.ACTIVITIES:
        assert name not in domains and person not in donors and person not in cupid.PROFILES
        assert tuple(sorted(set(indices))) == indices and len(indices) == 4 and 1 <= min(indices) <= max(indices) <= 8
        donors.add(person)
        domains[name] = f"cupid_{domain}"
    settings = list(cupid.PROFILES.values())
    assert len({frozenset(group) for group in settings}) == len(settings) >= 50
    assert all(len(set(group)) == 3 and len({domains[name] for name in group}) >= 2 for group in settings)
    uses = Counter(name for group in settings for name in group)
    assert uses.keys() == domains.keys()
    assert max(uses[name] for _, name, *_ in cupid.ACTIVITIES) <= 3
    ids = [user_id_for("cupid_" + person.replace("+", "_")) for person in cupid.PROFILES]
    assert len(set(map(str.casefold, ids))) == len(ids)


def _entry(person, index):
    history = [
        dict(context_factor="Hidden factor", contextual_preference="Hidden preference", dialogue=[
            dict(role="user", content=f"Help me draft document {index} version {i}."),
            dict(role="assistant", content=f"Draft {index} version {i}.\n  Keep these spaces."),
            dict(role="user", content=f"Move footnote {i} to the end."),
        ]) for i in range(1, 9)
    ]
    return dict(row_idx=index, truncated_cells=[], row=dict(
        persona_id=person, instance_type="contrastive", prior_interactions=history,
        current_request="Hidden test", current_checklist=["Hidden answer"], current_contextual_preference="Hidden rule",
    ))


def test_cupid_import_preserves_source_positions_and_excludes_hidden_content(tmp_path, monkeypatch):
    owner = _entry("11+art_teacher", 17)
    donor = _entry("22+pianist", 7)
    changing = _entry("11+art_teacher", 2)
    changing["row"]["instance_type"] = "changing"
    write_json(tmp_path / "rows-0.json", dict(rows=[changing, donor]))
    write_json(tmp_path / "rows-1.json", dict(rows=[owner]))
    monkeypatch.setattr(cupid, "PROFILES", {"11+art_teacher": ("concerts", "retrospectives", "returns")})
    monkeypatch.setattr(cupid, "ACTIVITIES", [
        ("22+pianist", "concerts", (2, 3, 6, 8), "music", "Plans community concerts."),
    ])

    def local_slices(_):
        activities = {}
        for name in ("retrospectives", "returns"):
            spec = cross_domain.ACTIVITIES[name]
            episodes = [SourceEpisode(
                ref=f"{spec.domain}__ep_{i:02d}", domain_hint=name, materials=[f"WorkBench document {i}."],
                messages=[dict(role="user", content=f"Check this {name} item {i}.")],
            ) for i in spec.episodes]
            if name == "retrospectives":
                episodes[1].materials.append("CUPID reference [row_idx=41]: Hidden context")
                episodes[2].materials.append("CUPID changing delivery metrics [row_idx=576]: Hidden test")
            activities[name] = spec, episodes
        return activities, "Hidden role"

    monkeypatch.setattr(cupid, "_load_activities", local_slices)
    output = tmp_path / "out"
    cupid.main(["--raw-sources-dir", str(tmp_path), "--cupid-dir", str(tmp_path), "--output-dir", str(output)])
    uid = "cupid_11_art_teacher"
    source = output / f"{uid}.json"
    assert "Hidden" not in source.read_text()
    user = load_unified_user(source)
    assert user.source_datasets.count("kixlab/CUPID") == 1
    assert "olly-styles/WorkBench" in user.source_datasets and "kixlab/CUPID-Raw" not in user.source_datasets
    raw = discover_unified_sources(output, sample_rich=1)[uid]
    assert raw["required_domain_prefixes"] == ["cupid", "cupid_music", "office", "shop"]
    for number in (5, 6):
        assert raw["materials_by_ref"][f"office__ep_{number:02d}"] == [f"WorkBench document {number}."]
    assert raw["profile"]["summary"]["role"] == "art teacher"
    expected = {f"cupid__17:{i}": owner["row"]["prior_interactions"][i - 1]["dialogue"] for i in range(1, 9)}
    expected.update({f"cupid_music__7:{i}": donor["row"]["prior_interactions"][i - 1]["dialogue"]
                     for i in (2, 3, 6, 8)})
    assert {k: v for k, v in raw["sessions"].items() if k.startswith("cupid")} == expected
    assert list(raw["sessions"])[:12] == list(expected)
    ref = "cupid_music__7:2"
    evidence = dict(ref=ref, turn=1)
    workflow = dict(workflow_id="W1", session_refs=[ref], preferences=[dict(evidence=[evidence])])
    voices, other = _build_voice_pool(raw, dict(workflows=[workflow]), level=2)
    assert expected[ref][0]["content"] not in voices["W1"] + other


@pytest.mark.parametrize("case,reason", [
    ("missing", "missing"), ("duplicate", "duplicate"), ("truncated", "incomplete"), ("short", "eight"),
])
def test_cupid_rejects_ambiguous_or_partial_histories(tmp_path, monkeypatch, case, reason):
    person = "19+curator"
    monkeypatch.setattr(cupid, "PROFILES", {person: ("papers", "scheduling", "returns")})
    monkeypatch.setattr(cupid, "ACTIVITIES", ())
    entry = _entry(person, 10)
    if case == "truncated":
        entry["truncated_cells"] = ["prior_interactions"]
    if case == "short":
        entry["row"]["prior_interactions"].pop()
    rows = {"missing": [], "duplicate": [entry, entry]}.get(case, [entry])
    write_json(tmp_path / "rows-0.json", dict(rows=rows))
    with pytest.raises(ValueError, match=reason):
        cupid.build_users(tmp_path, tmp_path)
