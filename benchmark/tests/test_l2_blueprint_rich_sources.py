import pytest

from benchmark.data import write_json
from benchmark.l2_synthesis.adapters.realmem import main as import_realmem
from benchmark.l2_synthesis.blueprint.source import discover_unified_sources
from benchmark.tests.l2_blueprint_fixtures import small_source


def test_same_person_projects_exclude_shared_travel_and_evaluation_turns(tmp_path):
    def conversation(name, project, num):
        return dict(session_identifier=f"{project}:S{num}", dialogue_turns=[
            dict(speaker="User", content=f"Help {name} with {project} request {num}.", is_query=False, query_id=None),
            dict(speaker="Assistant", content="Here is a draft.", is_query=False, query_id=None),
            dict(speaker="User", content="Move the quote.", is_query=False, query_id=None),
            dict(speaker="User", content="Memory test", is_query=num == 1, query_id=None if num == 1 else "q2"),
            dict(speaker="Assistant", content="Secret answer", is_query=False, query_id=None),
            dict(speaker="User", content="After the test", is_query=False, query_id=None),
        ])
    for name in ("Nora", "Ali"):
        projects = ["Academic_Writing_1", "Knowledge_Learning_3", "Travel_Planning_1", "Enhanced"]
        dialogues = [conversation(name, project, num) for project in projects for num in (1, 2)]
        dialogues.append(conversation(name, "Literary_Creation_8", 3))
        write_json(tmp_path / f"{name}_dialogues_256k.json",
                   dict(_metadata=dict(person_name=name), dialogues=dialogues))
    output = tmp_path / "converted"
    import_realmem(["--raw-dir", str(tmp_path), "--output-dir", str(output)])
    users = discover_unified_sources(output)
    assert set(users) == {"rmb_Nora", "rmb_Ali"}
    for uid, raw in users.items():
        assert raw["required_domain_prefixes"] == ["Academic_Writing", "Knowledge_Learning"]
        assert set(raw["sessions"]) == {f"{p}:S{i}" for p in ("Academic_Writing__1", "Knowledge_Learning__3")
                                        for i in (1, 2)}
        assert all(len(turns) == 3 and turns[2]["content"] == "Move the quote." for turns in raw["sessions"].values())
        assert all(uid[4:] in v["text"] for v in raw["utterance_pool"])
        text = (output / f"{uid}.json").read_text()
        assert all(s not in text for s in ("Memory test", "Secret answer", "After the test", "Enhanced"))


def test_rich_selection_prefers_different_domains_and_excludes_noise(tmp_path):
    for uid, domains in [("first", ["code", "books", "travel"]), ("same", ["books", "travel"]),
                         ("new", ["code", "office"])]:
        user = small_source(uid)
        user["episodes"] = [dict(user["episodes"][0], domain_hint=d, ref=f"{d}__{i}", is_noise=False)
                            for d in domains for i in (1, 2)]
        if uid == "same":
            user["episodes"].extend(dict(user["episodes"][0], domain_hint=d, ref=f"{d}__3", is_noise=True)
                                    for d in ("sports", "school", "office"))
        write_json(tmp_path / f"{uid}.json", user)
    assert list(discover_unified_sources(tmp_path, sample_rich=2, seed=7)) == ["first", "new"]
    assert list(discover_unified_sources(tmp_path, sample_rich=1, exclude=["same", "first"])) == ["new"]
    assert set(discover_unified_sources(tmp_path)) == {"same", "first", "new"}
    with pytest.raises(ValueError, match="only 2 eligible"):
        discover_unified_sources(tmp_path, sample_rich=3, exclude=["first"])


def test_rich_selection_favors_repeated_work_over_more_unrelated_requests(tmp_path):
    for uid, activities in [("series", ["draft", "draft", "review", "review"]),
                            ("unrelated", ["draft", "review", "plan", "slides", "email"])]:
        user = small_source(uid)
        user["episodes"] = [dict(user["episodes"][0], ref=f"office__{i}", domain_hint=activity, is_noise=False)
                            for i, activity in enumerate(activities)]
        write_json(tmp_path / f"{uid}.json", user)
    assert list(discover_unified_sources(tmp_path, sample_rich=1, seed=2)) == ["series"]


def test_rich_selection_favors_viable_profiles_then_new_activities_within_domains(tmp_path):
    for uid, domains, kinds in [
        ("thin", ["sport", "news", "art"], ["run", "read", "paint"]),
        ("broad", ["office", "shop", "math", "lab"], ["plan", "return", "teach", "research"]),
        ("overlap", ["office", "shop"], ["plan", "return", "compare", "report"]),
        ("different", ["office", "shop"], ["repair", "schedule", "compare", "report"]),
    ]:
        user = small_source(uid)
        user["episodes"] = [
            dict(user["episodes"][0], domain_hint=kind, is_noise=False,
                 ref=f"{domains[i % len(domains)]}__{kind}_{n}")
            for i, kind in enumerate(kinds) for n in (1, 2)
        ]
        write_json(tmp_path / f"{uid}.json", user)
    assert list(discover_unified_sources(tmp_path, sample_rich=2, seed=2)) == ["broad", "different"]
