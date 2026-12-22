import asyncio
import json
from pathlib import Path
from shutil import copytree

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b4_calibration import focused_reply_input
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import COMPETING_PREFERENCES
from benchmark.l1_synthesis.blueprint.b4_editor import edit_b4_session
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_evidence import run_session_evidence
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import (
    inspect_persona_anomalies, load_source_bundle, summarize_api_metrics,
)
from benchmark.l1_synthesis.blueprint.b4_repair_gate import run_dual_calibration
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.tests.l1_blueprint_repair_fixtures import (
    A, B, FACTS, PRIVATE, SPOILER, OfflineRepairClient, _card, _judge, _noskill, _repair_judge, _rubric, workspace,
)


def test_repeated_hits_retain_session_evidence_without_workflow_rebuild(tmp_path, workspace):
    _, bp, source = workspace
    hits = {("L01", A), ("L03", A), ("T01", A)}
    noskill = _noskill(tmp_path, bp, source, hits)
    before = (source / "personas/7/blueprint.json").read_bytes()
    _, _, _, records, answers, anomalies = load_source_bundle(source, noskill, 7)
    actual = set()
    for sid, result in anomalies.items():
        sample = answers[f"p7_{sid}"]
        assert sample["initial_prompt"] == records[sid]["prompt"]["initial_prompt"]
        assert sample["reply"] == f"Original zero-history reply for {sid}."
        for hit in result["hit_personalizations"]:
            actual.add((sid, hit["dimension_id"]))
            assert hit["requirement"] == records[sid]["rubric"]["personalization_items"][0]["requirement"]
            assert hit["check_reason"] == sample["checks"][hit["item_id"]]["reason"]
    assert actual == hits
    assert (source / "personas/7/blueprint.json").read_bytes() == before


@pytest.mark.parametrize("field", ["initial_prompt", "task_goal", "task_items"])
def test_single_preference_correction_rejects_private_edits_outside_its_target(tmp_path, field):
    spec = dict(session_id="T01", active_slots=[dict(dimension_id=did, state="reuse") for did in (A, B)])
    record = dict(session_id="T01", prompt=_card("Help with this update."),
                  rubric=dict(_rubric([A, B]), teaching_notes=[]))
    changed = json.loads(json.dumps(record))
    if field == "task_items":
        changed["rubric"][field][0]["requirement"] = PRIVATE
    else:
        changed["prompt"][field] += f" {PRIVATE}"
    client = OfflineRepairClient(tmp_path, {EDIT_B4_SESSION: [dict(record=changed, summary="Changed private criterion.")]})
    with pytest.raises(UnverifiedAudit, match="unauthorized edit"):
        asyncio.run(edit_b4_session(client, spec, record, [dict(target=f"P_{A}", change="Clarify the criterion.")],
                                    max_validation_retries=0))


def test_prefilter_rejects_noskill_full_history(tmp_path, workspace):
    _, bp, source = workspace
    noskill = _noskill(tmp_path, bp, source, set(), system_name="noskill_full_history")
    with pytest.raises(ValueError, match="expected zero-history system_name 'noskill'"):
        inspect_persona_anomalies(source, noskill, 7)


def _alternatives(label, text):
    return dict(alternatives=[dict(dimension_id=s["dimension_id"], prefer=f"Use another approach for {s['scope']}.")
                              for s in json.loads(text)["decisions"]])


def _contrast_grade(label, payload):
    if "swapped_positive" in label or "-calibration-negative-" in label:
        return _judge("competing", payload)
    return _judge(label, payload)


def test_calibration_includes_singleton_even_when_only_learning_was_edited(tmp_path):
    client = OfflineRepairClient(tmp_path, {COMPETING_PREFERENCES: _alternatives}, text=lambda label, *_: label)
    judge = _repair_judge(tmp_path, _contrast_grade)
    spec = dict(phase="terminal", session_id="T01", public_session_id="p7_T01", session_kind="reuse",
                identity_facts=[], active_facts=[], active_slots=[dict(dimension_id=A, scope="Draft", prefer="Email.")])
    record = dict(prompt=_card("Draft a note."), rubric=_rubric([A]))
    gate = asyncio.run(run_dual_calibration(
        client, judge, specs=[spec], records={"T01": record}, gate1_checks={},
        focused_gate=dict(sessions={"T01": dict(reply="Focused reply.")}), target_sids={"L01"},
        enabled=True, session_concurrency=1,
    ))
    assert gate["passed"] and gate["checked_count"] == 1
    row = gate["sessions"]["T01"]
    assert row["positive_reply"] != "Focused reply." and row["negative_passed"]
    assert row["swapped"]["positive_checks"][f"P_{A}"]["status"] == "fail"
    assert row["swapped"]["negative_checks"][f"P_{A}"]["status"] == "pass"


@pytest.mark.parametrize("state", ["introduce", "replace"])
def test_focused_reply_input_excludes_same_session_teaching(state):
    old_rule = dict(scope="When contacting editors", prefer="Use email.", teaching_note="Ongoing habit: Use email.")
    new_rule = dict(scope="When making a handoff", prefer="Use a draft.", teaching_note=f"{state}: Use a draft.")
    prior = dict(workflow_id="W1", session_id="L01", phase="learning", workflow_step=1, active_slots=[old_rule])
    target = dict(workflow_id="W1", session_id="L02", phase="learning", workflow_step=2, active_slots=[old_rule, new_rule],
                  identity_facts=["User's name: Lee"],
                  active_facts=["When contacting editors: Use email.", "When making a handoff: Use a draft."])
    records = {sid: dict(prompt=dict(initial_prompt=sid), rubric=_rubric([A])) for sid in ("L01", "L02")}
    payload = focused_reply_input(target, [prior, target], records)
    assert payload == dict(related_learning=[dict(initial_prompt="L01", teaching_notes=[old_rule["teaching_note"]])],
                           identity_facts=["User's name: Lee"], initial_prompt="L02")


@pytest.mark.parametrize("items", ["task_items", "personalization_items"])
def test_prefilter_rejects_changed_session_rubric(tmp_path, workspace, items):
    _, bp, source = workspace
    noskill = _noskill(tmp_path, bp, source, set())
    path = source / "personas" / "7" / "sessions" / "T01.json"
    saved = read_json(path)
    saved["rubric"][items][0]["requirement"] += " "
    write_json(path, saved)
    with pytest.raises(ValueError, match="p7_T01: B4 session rubric differs from assembled dataset rubric"):
        inspect_persona_anomalies(source, noskill, 7)


@pytest.mark.parametrize("file", ["public/p7.json", "private/rubrics/p7.json"])
def test_prefilter_checks_locally_available_noskill_dataset(tmp_path, workspace, file):
    _, bp, source = workspace
    noskill = _noskill(tmp_path, bp, source, set())
    evaluated = copytree(source / "dataset", tmp_path / "evaluated")
    meta = read_json(noskill / "run.json")
    meta["dataset_dir"] = str(evaluated)
    write_json(noskill / "run.json", meta)
    inspect_persona_anomalies(source, noskill, 7)
    path = evaluated / file
    data = read_json(path)
    if file.startswith("public"):
        data["terminal_sessions"][0]["initial_prompt"] += " Additional text."
    else:
        data["rubrics"][0]["rubric_items"][0]["requirement"] += " Additional requirement."
    write_json(path, data)
    with pytest.raises(ValueError, match=f"NoSkill dataset differs from source dataset: {file}"):
        inspect_persona_anomalies(source, noskill, 7)
    meta["dataset_dir"] = str(tmp_path / "unmounted_remote_dataset")
    write_json(noskill / "run.json", meta)
    assert inspect_persona_anomalies(source, noskill, 7)["anomalous_sessions"] == []


@pytest.mark.parametrize("workspace", ["task_goal", "on_demand_facts"], indirect=True)
def test_spoiler_outside_initial_prompt_is_hidden_and_removal_reuses_answers(tmp_path, workspace):
    _, bp, source = workspace
    noskill = _noskill(tmp_path, bp, source, {("T01", B)})
    _, _, specs, records, _, _ = load_source_bundle(source, noskill, 7)
    spec = next(s for s in specs if s["session_id"] == "T01")
    prompt = records["T01"]["prompt"]
    client = OfflineRepairClient(tmp_path, {COMPETING_PREFERENCES: _alternatives}, text=lambda label, *_: label)
    judge = _repair_judge(tmp_path, _contrast_grade)

    def run():
        return asyncio.run(run_session_evidence(client, client, judge, spec, records, specs=specs, out_dir=tmp_path))

    before = run()
    assert SPOILER in json.dumps(prompt)
    for _, _, text in [*client.calls, *client.text_calls]:
        assert all(secret not in text for secret in (SPOILER, prompt["task_goal"], *FACTS))
        assert prompt["initial_prompt"] in text or prompt["initial_prompt"] == json.loads(text)["initial_prompt"]
    prompt.update(task_goal="I want a complete update.", on_demand_facts=FACTS)
    assert SPOILER not in json.dumps(prompt)
    client.calls.clear()
    client.text_calls.clear()
    judge.calls.clear()
    assert run() == before
    assert client.calls == client.text_calls == judge.calls == []


@pytest.mark.parametrize("missing", [False, True])
def test_api_metrics_count_retry_failures_and_incomplete_usage_separately(tmp_path, missing):
    path = tmp_path / "api_metrics.jsonl"
    rows = [
        dict(label="repair-T01-diagnose-1", retry=False, failure="network error", missing_usage=missing,
             input_tokens=None if missing else 10, output_tokens=None if missing else 2),
        dict(label="repair-T01-diagnose-2", retry=True, failure="", input_tokens=20, output_tokens=3),
        dict(label="repair-T01-rubric-1", retry=False, failure=None, input_tokens=40, output_tokens=5),
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    usage = summarize_api_metrics([("auto", path)])
    assert (usage["total_calls"], usage["total_retries"], usage["total_failures"]) == (3, 1, 2)
    assert usage["missing_usage_calls"] == int(missing) and usage["usage_complete"] is (not missing)
    assert (usage["total_input_tokens"], usage["total_output_tokens"], usage["total_tokens"]) == (
        (None, None, None) if missing else (70, 10, 80)
    )
    diagnose = usage["by_stage"]["1_session_diagnose"]
    assert (diagnose["calls"], diagnose["retries"], diagnose["failures"]) == (2, 1, 2)
    assert diagnose["missing_usage_calls"] == int(missing) and diagnose["usage_complete"] is (not missing)
    assert (diagnose["input_tokens"], diagnose["output_tokens"], diagnose["total_tokens"]) == (
        (None, None, None) if missing else (30, 5, 35)
    )
    assert usage["by_stage"]["2c_patch_rubric"]["total_tokens"] == 45
    assert usage["total_cached_input_tokens"] is None and usage["total_uncached_input_tokens"] is None


def test_client_records_cache_and_reasoning_tokens_for_cost_accounting(tmp_path):
    from types import SimpleNamespace
    from benchmark.l1_synthesis.client import Client

    usage_obj = SimpleNamespace(
        prompt_tokens=2438,
        completion_tokens=140,
        prompt_tokens_details=SimpleNamespace(cached_tokens=2304, cache_write_tokens=64),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=120),
    )

    class FakeAPI:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    client = Client(tmp_path, 1, api=FakeAPI(), model="deepseek-v4.1-flash-tencent", reasoning_effort="high",
                    stream=False)

    async def fake_complete(_request):
        return '{"ok": true}', "stop", usage_obj

    client._complete = fake_complete
    result = asyncio.run(client.ask("b4-T14-audit-1", "system", {"x": 1}, cache=False))
    assert result == {"ok": True}
    metrics_path = tmp_path / "api_metrics.jsonl"
    row = json.loads(metrics_path.read_text(encoding="utf-8").strip())
    assert (row["input_tokens"], row["output_tokens"]) == (2438, 140)
    assert (row["cached_input_tokens"], row["cache_write_tokens"], row["reasoning_tokens"]) == (2304, 64, 120)
    summary = summarize_api_metrics([("auto", metrics_path)])
    assert summary["total_input_tokens"] == 2438
    assert summary["total_cached_input_tokens"] == 2304
    assert summary["total_uncached_input_tokens"] == 134
    assert summary["total_cache_write_tokens"] == 64
    assert summary["total_output_tokens"] == 140
    assert summary["total_reasoning_tokens"] == 120


def test_p117_prefilter_loads_real_workspace_artifacts_without_api_calls():
    source_run = Path("workspace/b4-dataset-v2-2p-20261205")
    noskill_dir = Path("workspace/noskill-v2-p117-maxturns8-low")
    if not (source_run.exists() and noskill_dir.exists()):
        pytest.skip("p117 workspace artifacts not present")
    summary = inspect_persona_anomalies(source_run, noskill_dir, 117)
    assert len(summary["clean_session_ids"]) == 22
    assert len(summary["anomalous_sessions"]) == 38
    assert summary["total_failed_task_items"] == 17
    assert summary["total_hit_personalization_items"] == 39


def test_load_source_bundle_rejects_modified_rubric_against_noskill_report_scores(tmp_path, workspace):
    _, bp, source = workspace
    sessions = source / "personas/7/sessions"
    (sessions / "L01_audit.json").unlink()
    (sessions / "L01_audit_attempt.json").unlink(missing_ok=True)
    noskill = _noskill(tmp_path, bp, source, set())
    rubric_file = source / "dataset" / "private" / "rubrics" / "p7.json"
    rubrics_doc = read_json(rubric_file)
    for idx, row in enumerate(rubrics_doc["rubrics"]):
        write_json(noskill / "report" / "scores" / f"{idx:04d}_{row['session_id']}.json",
                   dict(user_id="p7", session_id=row["session_id"], rubric_items=row["rubric_items"]))
    run_meta = read_json(noskill / "run.json")
    run_meta["dataset_dir"] = str(tmp_path / "remote_unreachable_dataset")
    write_json(noskill / "run.json", run_meta)
    l01_path = source / "personas" / "7" / "sessions" / "L01.json"
    l01 = read_json(l01_path)
    l01["rubric"]["task_items"][0]["requirement"] = "Completely changed requirement."
    write_json(l01_path, l01)
    rubrics_doc["rubrics"][0]["rubric_items"][0]["requirement"] = "Completely changed requirement."
    write_json(rubric_file, rubrics_doc)
    with pytest.raises(ValueError, match="NoSkill report score rubric differs"):
        inspect_persona_anomalies(source, noskill, 7)
