import asyncio
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from eval.dataset import load_selected_dataset

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b1_domains import run_b1
from benchmark.l1_synthesis.blueprint.b2_final import _validate_final, run_b2_workflow
from benchmark.l1_synthesis.blueprint.b3_inputs import (
    build_terminal_markdown_input, build_timeline_markdown_input, check_public_requests,
)
from benchmark.l1_synthesis.blueprint.b4_editor import edit_b4_session
from benchmark.l1_synthesis.blueprint.b4_publish import candidate_client, publication_inputs
from benchmark.l1_synthesis.blueprint.b4_voices import _build_voice_pool
from benchmark.l1_synthesis.blueprint.common import is_persona_id, profile_section, user_id_for
from benchmark.l2_synthesis.blueprint import b2_prompts
from benchmark.l2_synthesis.blueprint.source import blueprint_source, discover_unified_sources
from benchmark.l2_synthesis.blueprint.subset import export_self_contained_l2_subset
from benchmark.l2_synthesis.unified_source import load_unified_user, save_unified_user
from benchmark.tests.l1_blueprint_fixtures import OfflineClient, _b2_audit, _cluster, _seed, _source
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l2_blueprint_fixtures import final, materialize, small_source


WORKSPACE = Path(__file__).resolve().parents[2] / "workspace/l2-multisource-20261210"
DOMAINS = ("office_retro", "rebuttal_research", "shop_repair", "tutor_exam")


@pytest.mark.parametrize("domain", DOMAINS)
def test_domain_adapter_reproduces_source(domain, tmp_path):
    if not WORKSPACE.exists():
        pytest.skip("multi-source workspace is absent")
    adapter = import_module(f"benchmark.l2_synthesis.adapters.{domain}")
    user = adapter.build_user(WORKSPACE / "raw_sources" / domain)
    expected = WORKSPACE / "unified_sources" / f"u_{domain}.json"
    save_unified_user(user, tmp_path / expected.name)
    assert (tmp_path / expected.name).read_bytes() == expected.read_bytes()
    assert user == load_unified_user(expected)
    raw = blueprint_source(user)
    active = [e for e in user.episodes if not e.is_noise]
    assert raw["pid"] == user.user_id and raw["profile"] == {"summary": user.profile}
    assert raw["raw_session_count"] == len(active)
    assert raw["sessions"] == {e.ref: [m.model_dump() for m in e.messages] for e in active}
    assert raw["materials_by_ref"] == {e.ref: e.materials for e in active if e.materials}
    standalone = {v["text"] for v in raw["utterance_pool"] if v["ref"] is None}
    assert standalone >= set(user.utterance_pool)
    for e in user.episodes:
        first = next(m.content for m in e.messages if m.role == "user")
        assert {"ref": None if e.is_noise else e.ref, "text": first} in raw["utterance_pool"]
    profile = profile_section(raw["profile"], "User Role")
    assert all(k.replace("_", " ").capitalize() in profile for k in user.profile)


@pytest.mark.parametrize("pid", [True, False, 1.0, -1, "", "007", "p07", "p1", ".dot", "-a", "a/b", "a\n", "a"*129])
def test_persona_id_rejects_ambiguous_or_unsafe_names(pid):
    assert not is_persona_id(pid)
    with pytest.raises(ValueError, match="persona ID"):
        user_id_for(pid)


def test_public_user_ids():
    for pid, uid in [(0, "p0"), (27, "p27"), ("pilot", "pilot"), ("P-a_1.2", "P-a_1.2"), ("a"*128, "a"*128)]:
        assert user_id_for(pid) == uid


@pytest.mark.parametrize("field", ["query", "materials"])
def test_public_requests_exclude_exact_private_ids(field):
    blueprint, _, _ = materialize()
    row = dict(query="请查询车次AW1_1B。", materials=None)
    check_public_requests([row], blueprint["b2"][0], level=2)
    for private in ("W1_1", "P_W1_1"):
        row[field] = f"请按{private}调整。"
        with pytest.raises(ValueError, match="private dimension IDs"):
            check_public_requests([row], blueprint["b2"][0], level=2)


def test_discovery_requires_valid_schema_and_matching_filename(tmp_path):
    path = tmp_path / "different.json"
    write_json(path, small_source("pilot"))
    with pytest.raises(ValueError, match="filename"):
        discover_unified_sources(tmp_path)
    path = path.rename(tmp_path / "pilot.json")
    raw, = discover_unified_sources(tmp_path).values()
    assert raw["pid"] == "pilot"
    bad = read_json(path)
    bad["episodes"][0]["messages"][0]["role"] = "tool"
    write_json(path, bad)
    with pytest.raises(ValueError, match="role"):
        discover_unified_sources(tmp_path)


def test_materials_prompt_digest_evidence_and_checkpoint(tmp_path):
    cluster, seeds = b2_prompts.CLUSTER_WORKFLOWS, b2_prompts.EXTRACT_SEEDS
    raw = _source()
    seed = _seed(turn=3, quote="transport constraints")

    def run(raw):
        client = OfflineClient(tmp_path, {cluster: [_cluster()], seeds: [seed]})
        return asyncio.run(run_b1(client, raw, level=2)), client.calls

    path = tmp_path / "b1_workflows.json"
    b1, _ = run(raw)
    initial = read_json(path)
    assert "materials_by_ref" not in b1
    materials = {"work/0": ["票价单" * 300], "work/1": ["A second artifact"], "archive/0": ["Unrelated source"]}
    raw["materials_by_ref"] = materials
    b1, ((_, cluster_md), (_, seeds_md)) = run(raw)
    assert read_json(path)["source_digest"] != initial["source_digest"]
    assert b1["materials_by_ref"] == materials
    prefix = "### [S02]\nMaterials:\n" + materials["work/0"][0]
    assert prefix + "\n- USER:" in cluster_md and prefix + "\n- Turn 1 (USER):" in seeds_md
    assert "Keep a note of the transport constraints." not in cluster_md
    assert "I chose the cheapest." not in cluster_md and "I chose the cheapest." in seeds_md
    assert "Turn 3 (USER): Keep a note of the transport constraints." in seeds_md
    workflow, = b1["workflows"]
    assert workflow["preferences"][0]["evidence"] == [dict(ref="work/0", turn=3, quote="transport constraints")]
    raw["materials_by_ref"] = dict(reversed(materials.items()))
    assert run(raw) == (b1, [])

    blueprint, _, _ = materialize()
    for prompt in [build_timeline_markdown_input(b1, workflow, blueprint["b2"][0]),
                   build_terminal_markdown_input(b1, workflow, blueprint["b2"][0], {"sessions": []})]:
        samples = prompt.split("## Source Artifact Reference Samples")[1]
        assert materials["work/0"][0][:599] + "…" in samples and materials["work/0"][0] not in samples
        assert "A second artifact" in samples and "Unrelated source" not in samples

    raw["materials_by_ref"]["work/1"] = ["Updated artifact"]
    updated, calls = run(raw)
    assert len(calls) == 2 and updated != b1
    saved = read_json(path)
    saved["materials_by_ref"]["work/1"] = "malformed"
    write_json(path, saved)
    with pytest.raises(ValueError, match="materials_by_ref"):
        run(raw)


def test_blueprint_rejects_wrong_id_type_and_invalidates_changed_b1(tmp_path):
    raw = dict(_source(), materials_by_ref={"work/0": ["record"]})
    client = OfflineClient(tmp_path, {b2_prompts.CLUSTER_WORKFLOWS: [_cluster()], b2_prompts.EXTRACT_SEEDS: [_seed()]})
    asyncio.run(run_b1(client, raw, level=2))
    path = tmp_path / "b1_workflows.json"
    saved = read_json(path)
    write_json(path, dict(saved, pid=str(raw["pid"])))
    with pytest.raises(ValueError, match="persona differs"):
        asyncio.run(run_b1(client, raw, level=2))
    write_json(path, dict(saved, materials_by_ref={"work/0": []}))
    with pytest.raises(ValueError, match="materials_by_ref"):
        asyncio.run(run_b1(client, raw, level=2))


def test_voice_sources_for_later_evidence_and_noise():
    raw = dict(_source(), voice_turn1_only_exclusion=True)
    opening = raw["sessions"]["work/0"][0]["content"]
    fallback = "Please check today's opening times."
    raw["utterance_pool"].extend([dict(ref=None, text=text) for text in (fallback, fallback.upper(), "test")])
    workflow = dict(workflow_id="W1", session_refs=["work/0"], preferences=[dict(evidence=[dict(ref="work/0", turn=3)])])
    b1 = dict(workflows=[workflow])
    workflows, other = _build_voice_pool(raw, b1, level=2)
    assert workflows["W1"] == [opening] and other.count(fallback) == 1 and "test" not in other
    workflow["preferences"][0]["evidence"][0]["turn"] = 1
    raw["utterance_pool"].append(dict(ref=None, text=opening))
    workflows, other = _build_voice_pool(raw, b1, level=2)
    assert workflows["W1"] == [] and opening not in other
    raw["utterance_pool"] = [dict(ref="work/0", text=opening)]
    assert _build_voice_pool(raw, b1, level=2) == ({"W1": []}, [])


@pytest.mark.parametrize("punctuation", tuple("。！？；："))
def test_card_edit_preserves_supplied_material_and_untargeted_fields(tmp_path, punctuation):
    from benchmark.l2_synthesis.blueprint.b4_prompts import L2_EDIT_B4_SESSION

    original = f"列车十八时发车{punctuation}"
    _, specs, records = materialize()
    spec, record = specs[0], records[0]
    record["prompt"]["initial_prompt"] = original
    revised = f"车次如下{punctuation}{original}请核对。"
    changes = dict(session_id=spec["session_id"], prompt=dict(initial_prompt=revised))
    client = OfflineClient(tmp_path, {L2_EDIT_B4_SESSION: [dict(record=changes, summary="State the task.")]})
    result = asyncio.run(edit_b4_session(client, spec, record, [dict(target="initial_prompt")]))
    assert result["record"]["prompt"] == dict(record["prompt"], initial_prompt=revised)
    assert result["record"]["rubric"] == record["rubric"]


def test_p_prefixed_source_preserves_learning_evidence(tmp_path):
    from benchmark.tests.test_l2_blueprint_evidence import dense_dataset

    uid = "pilot"
    dataset = tmp_path / "dataset"
    dense_dataset(dataset, pid=uid)
    evidence = {"W1_1": [uid + "_L01", uid + "_L03"], "W1_2": [uid + "_L02", uid + "_L04"]}
    subset = export_self_contained_l2_subset(dataset, tmp_path / "five", minimal_evidence={uid: evidence})
    bundle, = load_selected_dataset(subset, level=2)
    assert bundle.user_id == uid and len(bundle.public.all_sessions()) == 5
    for item in bundle.rubrics[uid + "_T01"].rubric_items[1:]:
        assert set(evidence[item.item_id[2:]]) <= set(item.source_session_ids)


def test_l2_clusters_by_domain():
    assert "AT MOST ONE outward" not in b2_prompts.CLUSTER_WORKFLOWS
    assert "generic format catch-alls" in b2_prompts.CLUSTER_WORKFLOWS
    assert "Select 1 to 5" in b2_prompts.CLUSTER_WORKFLOWS
    assert "Prefer **4 to 5** workflows" in b2_prompts.CLUSTER_WORKFLOWS


def test_assistant_led_first_user_evidence_excludes_opening_and_duplicate():
    raw = dict(_source(), voice_turn1_only_exclusion=True)
    turns = raw["sessions"]["work/0"]
    opening = turns[0]["content"]
    turns.insert(0, dict(role="assistant", content="What should we compare?"))
    raw["utterance_pool"].append(dict(ref=None, text=opening))
    evidence = dict(ref="work/0", turn=2)
    b1 = dict(workflows=[dict(workflow_id="W1", session_refs=["work/0"], preferences=[dict(evidence=[evidence])])])
    workflows, other = _build_voice_pool(raw, b1, level=2)
    assert opening not in workflows["W1"] and opening not in other
    evidence["turn"] = 4
    assert _build_voice_pool(raw, b1, level=2)[0]["W1"] == [opening]


@pytest.mark.parametrize("materials", [True, False])
def test_b1_rebuilds_when_profile_or_session_text_changes(tmp_path, materials):
    raw = _source()
    if materials:
        raw["materials_by_ref"] = {"work/0": ["Source artifact"]}
    cluster, seeds = b2_prompts.CLUSTER_WORKFLOWS, b2_prompts.EXTRACT_SEEDS
    def run():
        client = OfflineClient(tmp_path, {cluster: [_cluster()], seeds: [_seed()]})
        asyncio.run(run_b1(client, raw, level=2))
        return read_json(tmp_path / "b1_workflows.json")["source_digest"], len(client.calls)

    first, calls = run()
    assert calls == 2 and run() == (first, 0)
    raw["profile"]["summary"] = "Coordinates bookings."
    second, calls = run()
    assert second != first and calls == 2
    raw["sessions"]["work/0"][1]["content"] = "The second proposal is cheaper."
    third, calls = run()
    assert third != second and calls == 2 and run() == (third, 0)


@pytest.mark.parametrize("key", ["b3_prompts.py", "l2/prompts.py"])
def test_outline_prompt_change_selects_a_fresh_candidate(tmp_path, key):
    client = OfflineClient(tmp_path / "personas" / "pilot")
    client.api = SimpleNamespace(base_url="offline")
    args = SimpleNamespace(model=client.model, reasoning_effort=client.effort, max_tokens=None,
                           no_stream=True, no_json_mode=False)
    current = publication_inputs(small_source("pilot"), client, args, level=2)
    old_prompts = dict(current["prompt_digests"])
    old_prompts[key] = "previous"
    old = candidate_client(client, dict(current, prompt_digests=old_prompts))
    write_json(old.output / "b3_W1.json", dict(sessions=[]))
    active = candidate_client(client, current)
    assert active.output != old.output and not (active.output / "b3_W1.json").exists()
    assert candidate_client(client, current).output == active.output


def test_b2_singleton_and_orthogonal_sets():
    for count in (1, 2, 3, 4, 7):
        assert _validate_final(final(count), "W1", level=2) == final(count)
    for count in (1, 2):
        sample = final(count)
        sample["queries"].pop()
        with pytest.raises(ValueError, match="two distinct"):
            _validate_final(sample, "W1", level=2)
    sample = final(2)
    for q in ("Some other brief", "Another brief"):
        sample["queries"].append(dict(query=q, triggered_preferences=[dict(index=1, reason="a choice")]))
    with pytest.raises(ValueError, match="repeated single"):
        _validate_final(sample, "W1", level=2)
    sample = final()
    sample["preferences"][0]["earlier_prefer"] = "Use a different order."
    with pytest.raises(ValueError, match="earlier"):
        _validate_final(sample, "W1", level=2)


def test_b2_last_edit_can_retain_a_single_passed_preference(tmp_path):
    objection = dict(unresolved="The second decision is independent of the first.")
    client = OfflineRepairClient(tmp_path, {
        b2_prompts.CLUSTER_WORKFLOWS: [_cluster()], b2_prompts.EXTRACT_SEEDS: [_seed()],
        b2_prompts.WORKFLOW_FINAL: [final(2)],
        b2_prompts.AUDIT_B2_WORKFLOW: [_b2_audit(2, drop_last=True)] * 4 + [_b2_audit(1)],
        b2_prompts.EDIT_B2_WORKFLOW: [objection] * 3 + [dict(record=final(), summary="Remove the duplicate.")],
    })
    b1 = asyncio.run(run_b1(client, _source(), level=2))
    workflow, = b1["workflows"]
    result = asyncio.run(run_b2_workflow(client, b1, workflow, level=2))
    assert len(result["dimensions"]) == 1
    edits = [md for _, p, md in client.calls if p == b2_prompts.EDIT_B2_WORKFLOW]
    reviews = [md for _, p, md in client.calls if p == b2_prompts.AUDIT_B2_WORKFLOW]
    assert len(edits) == 4 and "one final targeted edit" in edits[-1]
    assert "at least one preference passes" in reviews[-2] and "No edits remain" in reviews[-1]
    offline = OfflineRepairClient(tmp_path)
    assert asyncio.run(run_b2_workflow(offline, b1, workflow, level=2)) == result
    assert not offline.calls


def test_b2_quotes_and_reasons_stay_with_their_intended_readers(tmp_path):
    candidate = final()
    revised = final()
    revised["queries"][0]["query"] = "Recommend a rehearsal venue."
    revised["queries"][0]["triggered_preferences"][0]["reason"] = "Private revised activation rationale"
    rejection = dict(_b2_audit(1), decision="revise", query_findings=["Sharpen the first query."],
                     revision_instructions="Name the occasion.")
    rejection["dimension_findings"][0].update(status="revise", hit_queries=[1], reason="The original choice matched.")
    client = OfflineRepairClient(tmp_path, {
        b2_prompts.CLUSTER_WORKFLOWS: [_cluster()],
        b2_prompts.EXTRACT_SEEDS: [_seed(turn=3, quote="transport constraints")],
        b2_prompts.WORKFLOW_FINAL: [candidate],
        b2_prompts.AUDIT_B2_WORKFLOW: [rejection, _b2_audit(1)],
        b2_prompts.EDIT_B2_WORKFLOW: [dict(record=revised, summary="Changed the first occasion.")],
    }, text=lambda _, system, query: "Reply to " + query)
    b1 = asyncio.run(run_b1(client, _source(), level=2))
    workflow, = b1["workflows"]
    result = asyncio.run(run_b2_workflow(client, b1, workflow, level=2, probe_client=client))
    generator, first_audit, revision, final_audit = client.calls[2:]
    for _, _, markdown in (generator, first_audit, revision, final_audit):
        assert 'User [work/0, turn 3]: "transport constraints"' in markdown
        assert "I chose the cheapest." not in markdown
        assert "[P1]" not in markdown
    statement = workflow["preferences"][0]["statement"]
    assert statement in generator[2] and statement in revision[2]
    for _, _, review in (first_audit, final_audit):
        assert statement not in review
        current = review.split("## Current Workflow Candidate", 1)[1].split('"queries"', 1)[0]
        assert '"index": 1' in current and candidate["preferences"][0]["prefer"] in current
    assert '"reason": "Fits the occasion"' in revision[2].split("## Previous Candidate", 1)[1]
    assert "Fits the occasion" not in first_audit[2]
    assert "Private revised activation rationale" not in final_audit[2] and "Fits the occasion" not in final_audit[2]
    assert 'Current P1 matched in review 1' in final_audit[2]
    assert 'The original choice matched.' in final_audit[2]
    assert [query for _, _, query in client.text_calls] == [
        "Recommend a venue.", "Select a supplier.", "Recommend a rehearsal venue.",
    ]
    assert result["queries"] == revised["queries"]
    receipt = read_json(tmp_path / "b2_W1_audit.json")
    assert receipt["rounds"][-1]["candidate"] == revised
    assert receipt["rounds"][-1]["probe_replies"] == ["Reply to Recommend a rehearsal venue.", "Reply to Select a supplier."]
    resumed = OfflineRepairClient(tmp_path)
    assert asyncio.run(run_b2_workflow(resumed, b1, workflow, level=2, probe_client=resumed)) == result
    assert not resumed.calls and not resumed.text_calls


@pytest.mark.parametrize("changed", ["quote", "prompt"])
def test_changed_user_evidence_or_b2_contract_rechecks_candidate(tmp_path, monkeypatch, changed):
    client = OfflineClient(tmp_path, {
        b2_prompts.CLUSTER_WORKFLOWS: [_cluster()],
        b2_prompts.EXTRACT_SEEDS: [_seed()],
        b2_prompts.WORKFLOW_FINAL: [final()],
        b2_prompts.AUDIT_B2_WORKFLOW: [_b2_audit(1)],
    })
    b1 = asyncio.run(run_b1(client, _source(), level=2))
    workflow, = b1["workflows"]
    asyncio.run(run_b2_workflow(client, b1, workflow, level=2))
    if changed == "quote":
        workflow["preferences"][0]["evidence"][0]["quote"] = "check setup risk first"
    else:
        monkeypatch.setattr(b2_prompts, "WORKFLOW_FINAL", b2_prompts.WORKFLOW_FINAL + "\nUse an updated brief.")
    updated = OfflineClient(tmp_path, {
        b2_prompts.WORKFLOW_FINAL: [final(2)], b2_prompts.AUDIT_B2_WORKFLOW: [_b2_audit(2)],
    })
    result = asyncio.run(run_b2_workflow(updated, b1, workflow, level=2))
    assert len(result["dimensions"]) == 2
    assert [prompt for prompt, _ in updated.calls] == [b2_prompts.WORKFLOW_FINAL, b2_prompts.AUDIT_B2_WORKFLOW]
