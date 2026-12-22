import asyncio
import subprocess
import sys
from collections import Counter
from itertools import combinations

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint.b1_domains import run_b1
from benchmark.l1_synthesis.blueprint.b4_flow import audit_sessions
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.common import UnverifiedAudit
from benchmark.l1_synthesis.blueprint.pipeline import run_blueprint
from benchmark.l2_synthesis.adapters import cross_domain
from benchmark.l2_synthesis.blueprint import b2_prompts, b4_prompts, prompts
from benchmark.l2_synthesis.blueprint.source import blueprint_source
from benchmark.l2_synthesis.unified_source import UnifiedSourceUser, load_unified_user, save_unified_user
from benchmark.tests.l1_blueprint_fixtures import _b2_audit
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l2_blueprint_fixtures import final, quoted_seed, small_source, terminals, timeline
from benchmark.tests.test_l2_blueprint_multisource import DOMAINS, WORKSPACE


EXPECTED = {
    "u_rebuttal_office": (
        "academic_rebuttal_and_office_operations", {"rebuttal": [1, 2, 3, 4, 9], "office": [1, 2, 3, 7, 8, 10]},
        ["shwu22/RMR-75K", "allenai/aries", "deepscholar-bench/DeepScholarBench",
         "olly-styles/WorkBench", "kixlab/CUPID", "sangyon/BenchPreS"],
    ),
    "u_research_tutor": (
        "ml_literature_research_and_math_tutoring", {"rebuttal": [5, 6, 7, 8, 10], "tutor": [1, 2, 3, 4, 9]},
        ["deepscholar-bench/DeepScholarBench", "shwu22/RMR-75K", "eth-nlped/mathdial", "rose-e-wang/bridge"],
    ),
    "u_office_shop": (
        "engineering_retrospectives_and_home_shopping", {"office": [4, 5, 6, 9], "shop": [4, 5, 6, 7, 8, 9]},
        ["olly-styles/WorkBench", "kixlab/CUPID", "kixlab/CUPID-Raw", "huaixiao/ShoppingComp",
         "sierra-research/tau-bench:retail"],
    ),
    "u_tutor_repair": (
        "writing_tutoring_and_home_equipment_repair", {"tutor": [5, 6, 7, 8, 10], "shop": [1, 2, 3, 10]},
        ["EducationalTestingService/LEAF", "rub-ksv/MyFixit-Dataset",
         "amazon-science/Wizard-of-Tasks:diy", "huaixiao/ShoppingComp"],
    ),
}


@pytest.mark.skipif(not (WORKSPACE / "raw_sources").is_dir(), reason="external raw source slices unavailable")
def test_build_and_write_exact_cross_domain_partition(tmp_path):
    raw_dir = WORKSPACE / "raw_sources"
    users = cross_domain.build_cross_domain_users(raw_dir)
    assert [u.user_id for u in users] == list(EXPECTED)
    originals = {}
    datasets = set()
    for domain in DOMAINS:
        base = load_unified_user(WORKSPACE / "unified_sources" / f"u_{domain}.json")
        prefix = domain.split("_")[0]
        originals.update({(prefix, e.ref): e for e in base.episodes})
        datasets.update(base.source_datasets)
        assert "required_domain_prefixes" not in blueprint_source(base)

    subprocess.run([sys.executable, "-m", "benchmark.l2_synthesis.adapters.cross_domain",
                    "--raw-sources-dir", str(raw_dir), "--output-dir", str(tmp_path)], check=True)
    assert {path.stem for path in tmp_path.glob("*.json")} == set(EXPECTED)
    seen = Counter()
    for user in users:
        domain, groups, sources = EXPECTED[user.user_id]
        assert isinstance(user, UnifiedSourceUser) and user.primary_domain == domain and user.source_datasets == sources
        path = tmp_path / f"{user.user_id}.json"
        assert load_unified_user(path) == user
        copy = tmp_path / "repeat" / path.name
        save_unified_user(user, copy)
        assert copy.read_bytes() == path.read_bytes()
        assert {e.ref for e in user.episodes} == {f"{d}__ep_{i:02d}" for d, ids in groups.items() for i in ids}
        raw = blueprint_source(user)
        assert raw["required_domain_prefixes"] == sorted(groups)
        assert set(raw["sessions"]) == {e.ref for e in user.episodes if not e.is_noise}
        for episode in user.episodes:
            prefix, ref = episode.ref.split("__")
            assert episode.model_copy(update={"ref": ref}) == originals[prefix, ref]
            seen[prefix, ref] += 1
    assert seen == Counter(originals.keys()) and len(seen) == 40
    assert sum(e.is_noise for user in users for e in user.episodes) == 8
    assert set.union(*(set(user.source_datasets) for user in users)) == datasets and len(datasets) == 14
    assert len(users[0].utterance_pool) == 6


def test_profiles_recombine_distinct_activities_across_domains():
    selections = {uid: set(names) for uid, _, names, *_ in cross_domain.COMBINATIONS}
    assert len(selections) == len(cross_domain.COMBINATIONS) == 24
    assert all(len(s) == 5 for s in selections.values())
    assert all(len(a & b) <= 3 for a, b in combinations(selections.values(), 2))
    assert Counter(name for s in selections.values() for name in s) == dict.fromkeys(cross_domain.ACTIVITIES, 12)
    assert {len({cross_domain.ACTIVITIES[name].domain for name in s}) for s in selections.values()} == {3, 4}


@pytest.mark.skipif(not (WORKSPACE / "raw_sources").is_dir(), reason="external raw source slices unavailable")
def test_recombined_users_retain_complete_activities_and_provenance(tmp_path):
    raw_dir = WORKSPACE / "raw_sources"
    original = cross_domain.build_cross_domain_users(raw_dir)
    expected = {e.ref: e for u in original for e in u.episodes}
    cross_domain.main(["--recombine", "--raw-sources-dir", str(raw_dir), "--output-dir", str(tmp_path)])
    users = [load_unified_user(path) for path in sorted(tmp_path.glob("*.json"))]
    assert len(users) == 24
    assert Counter(e.ref for u in users for e in u.episodes) == dict.fromkeys(expected, 12)
    for user in users:
        raw = blueprint_source(user)
        assert len(raw["required_domain_prefixes"]) in (3, 4)
        assert all(e == expected[e.ref] for e in user.episodes)
        assert len(raw["sessions"]) == sum(not e.is_noise for e in user.episodes)
        assert ("reference_roles" in user.profile) == ("office__ep_04" in raw["sessions"])
        for activity in cross_domain.ACTIVITIES.values():
            refs = {f"{activity.domain}__ep_{n:02d}" for n in activity.episodes}
            assigned = refs.intersection(e.ref for e in user.episodes)
            assert not assigned or assigned == refs
            assert set(activity.requests).issubset(user.utterance_pool) == bool(assigned)
            if assigned:
                assert set(activity.datasets) <= set(user.source_datasets)


def composite_source():
    source = small_source("u_office_shop")
    refs = ["office__a", "office__b", "office__c", "office__d", "shop__a", "shop__b", "unrelated__a"]
    source["episodes"] = [
        dict(ref=ref, domain_hint=ref.partition("__")[0], is_noise=ref == "unrelated__a",
             messages=[dict(role="user", content=f"Please help with record {ref}.")])
        for ref in refs
    ]
    raw = blueprint_source(UnifiedSourceUser.model_validate(source))
    assert raw["required_domain_prefixes"] == ["office", "shop"]
    return raw


def cluster():
    return dict(workflows=[
        dict(name=name, deliverable=name, typical_matters=[name], sessions=tags)
        for name, tags in [("Scheduling", ["S01", "S02"]), ("Retrospectives", ["S03", "S04"]),
                           ("Shopping", ["S05", "S06"])]
    ])


def test_b1_can_leave_a_domain_unused_but_cannot_mix_domains(tmp_path):
    raw = composite_source()
    incomplete = dict(workflows=cluster()["workflows"][:2])
    mixed = dict(workflows=[dict(name="Mixed", deliverable="Mixed", typical_matters=["Mixed"], sessions=["S01", "S05"])])

    def run(replies):
        client = OfflineRepairClient(tmp_path, {
            b2_prompts.CLUSTER_WORKFLOWS: replies, b2_prompts.EXTRACT_SEEDS: lambda *_: dict(preferences=[]),
        })
        return asyncio.run(run_b1(client, raw, level=2, max_validation_retries=0))

    with pytest.raises(UnverifiedAudit, match="single source domain"):
        run([mixed])
    result = run([incomplete])
    assert len(result["workflows"]) == 2 and result["other_sessions"] == ["shop__a", "shop__b"]
    assert run([]) == result


def workflow_client(directory, *, fail=None, collide=False):
    def generate_outline(label, markdown):
        wid = label.split("-")[1]
        terminal = "-terminal-" in label
        value = terminals() if terminal else timeline()
        if collide and wid == "W2" and terminal and "Other Workflow Queries to Avoid Repeating" not in markdown:
            wid = "W1"
        for session in value["sessions"]:
            session["query"] = f"{wid} {session['query']}"
        return value

    def audit_final(label, markdown):
        return _b2_audit(1, drop_last=label.split("-")[1] == fail)

    def passed(*_):
        return dict(decision="pass", findings=[])

    return OfflineRepairClient(directory, {
        b2_prompts.CLUSTER_WORKFLOWS: [cluster()], b2_prompts.EXTRACT_SEEDS: lambda _, md: quoted_seed(md),
        b2_prompts.WORKFLOW_FINAL: lambda *_: final(), b2_prompts.AUDIT_B2_WORKFLOW: audit_final,
        b2_prompts.EDIT_B2_WORKFLOW: lambda *_: dict(unresolved="The first choice is independent."),
        prompts.WORKFLOW_TIMELINE: generate_outline, prompts.WORKFLOW_TERMINAL: generate_outline,
        prompts.AUDIT_B3_WORKFLOW: passed, prompts.AUDIT_B3_SESSION: passed,
    })


def build(client, raw):
    return asyncio.run(run_blueprint(client, raw, level=2, max_validation_retries=0))


@pytest.mark.parametrize(("failed", "retained"), [("W1", ["W2", "W3"]), ("W3", ["W1", "W2"])])
def test_only_rejected_workflow_is_dropped_even_when_a_domain_disappears(tmp_path, failed, retained):
    raw = composite_source()
    blueprint = build(workflow_client(tmp_path, fail=failed), raw)
    assert [w["workflow_id"] for w in blueprint["b1"]["workflows"]] == retained
    receipt = read_json(tmp_path / f"b2_{failed}_audit.json")
    assert receipt["edits_used"] == 3 and receipt["audit_passed"] is False
    specs = prepare_session_specs(raw, blueprint, level=2)
    assert {s["workflow_id"] for s in specs} == set(retained)
    assert sum(s["phase"] == "learning" for s in specs) == 6
    assert build(OfflineRepairClient(tmp_path), raw) == blueprint


def test_resume_retains_approved_workflows_and_rebuilds_after_source_change(tmp_path):
    raw = composite_source()
    previous = build(workflow_client(tmp_path, fail="W3"), raw)
    assert len(previous["b1"]["workflows"]) == 2
    assert build(OfflineRepairClient(tmp_path), raw) == previous
    raw["profile"]["summary"]["role"] = "Bookings and purchasing coordinator"
    restored = build(workflow_client(tmp_path), raw)
    assert len(restored["b1"]["workflows"]) == 3


def test_approved_collision_replacement_survives_clean_rerun(tmp_path):
    raw = composite_source()
    client = workflow_client(tmp_path, collide=True)
    material = "The hall is available on Friday, and the gallery is available on Saturday."

    def audit_session(label, markdown):
        if "-W1-learning-1-" in label and material not in markdown:
            return dict(decision="revise", findings=[
                dict(target="materials", evidence="The venue dates are missing.", change="Supply both available dates.")])
        return dict(decision="pass", findings=[])

    client.responses[prompts.AUDIT_B3_SESSION] = audit_session
    client.responses[prompts.EDIT_B3_SESSION] = lambda *_: dict(query="W1 Hall selection", materials=material,
                                                               summary="Supply both dates.")
    blueprint = build(client, raw)
    assert any(s["materials"] == material for s in blueprint["learning_sessions"])
    retry, = [md for _, prompt, md in client.calls
              if prompt == prompts.WORKFLOW_TERMINAL and "Other Workflow Queries to Avoid Repeating" in md]
    queries = [s["query"] for s in blueprint["terminal_sessions"]]
    assert "w1 library selection" in retry.lower() and len(set(queries)) == len(queries) == 6
    offline = OfflineRepairClient(tmp_path)
    assert build(offline, raw) == blueprint and offline.calls == []


def test_cross_domain_b4_repairs_only_the_affected_record(tmp_path):
    raw = composite_source()
    client = workflow_client(tmp_path)
    blueprint = build(client, raw)
    by_sid = {s["session_id"]: s for s in prepare_session_specs(raw, blueprint, level=2)}
    note = "Use East Gallery in the venue recommendation."
    revised_note = "Replace the recommended venue with Maple Hall."

    def generate_card(label, markdown):
        return dict(initial_prompt=markdown.split("- Draft Request: ")[1].splitlines()[0],
                    task_goal="Recommend the venue.", on_demand_facts=[])

    def generate_rubric(label, markdown):
        spec = by_sid[label.split("-")[1]]
        item = dict(dimension_id=f"{spec['workflow_id']}_1", requirement="Name a venue.")
        if spec["phase"] == "learning":
            item["teaching_note"] = note
        return dict(task_items=[dict(requirement="Deliver a venue recommendation.")], personalization_items=[item])

    def audit_session(label, markdown):
        assert "## Observed first-turn evidence" not in markdown
        if "-L01-audit-1-" in label:
            return dict(decision="revise", findings=[
                dict(target="P_W1_1", evidence="Naming a venue alone also credits Central.",
                     change="Check the particular recommendation specified by the rule."),
                dict(target="teaching_note/W1_1", evidence="East Gallery is for a different request.",
                     change="Ask for Maple Hall in the recommendation."),
            ])
        return dict(decision="pass", findings=[])

    def revise_rubric(label, markdown):
        assert "-L01-edit-" in label
        return dict(record=dict(session_id="L01", rubric=dict(
            personalization_items=[dict(dimension_id="W1_1", requirement="Recommend Maple Hall.")],
            teaching_notes=[revised_note],
        )), summary="Make the criterion and feedback specific.")

    client.responses.update({
        b4_prompts.L2_SESSION_PROMPT: generate_card, b4_prompts.L2_SESSION_RUBRIC_LEARNING: generate_rubric,
        b4_prompts.L2_SESSION_RUBRIC_TERMINAL: generate_rubric, b4_prompts.L2_AUDIT_B4_SESSION: audit_session,
        b4_prompts.L2_EDIT_B4_SESSION: revise_rubric,
    })
    client.calls.clear()
    options = dict(audit_client=client, level=2, session_concurrency=4, max_validation_retries=0)
    specs, records = asyncio.run(audit_sessions(client, raw, blueprint, **options))
    assert len(records) == len(by_sid)
    assert all(label.startswith("b4-") for label, _, _ in client.calls)
    assert read_json(tmp_path / "blueprint.json") == blueprint
    for spec, record in zip(specs, records, strict=True):
        rubric = record["rubric"]
        expected = revised_note if spec["session_id"] == "L01" else note
        assert rubric["teaching_notes"] == ([expected] if spec["phase"] == "learning" else [])
        assert rubric["personalization_items"][0]["requirement"] == (
            "Recommend Maple Hall." if spec["session_id"] == "L01" else "Name a venue."
        )
    offline = OfflineRepairClient(tmp_path)
    _, repeated = asyncio.run(audit_sessions(offline, raw, blueprint, **dict(options, audit_client=offline)))
    assert repeated == records and not offline.calls
