import asyncio
import json
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from eval.prompts import RUBRIC_CHECK_PROMPT

from benchmark.l1_synthesis.blueprint import run_b4_selected_sessions
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_noskill_t1 import run_parallel_noskill_turn1
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import inspect_persona_anomalies, load_source_bundle
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs, session_candidate_checkpoint
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, _judge, workspace

pytest_fixture_workspace = workspace


def test_parallel_noskill_turn1_produces_compatible_bundle(tmp_path, workspace):
    _, bp, source = workspace
    out_dir = tmp_path / "noskill_t1"
    ns = OfflineRepairClient(out_dir / "ns", text=lambda label, _, __: f"Baseline reply for {label}.")

    def judge_reply(_label, payload):
        checks = []
        for item in payload["rubric"]:
            iid = item["item_id"]
            hit = payload["messages"][0]["content"].startswith("Draft the plant terminal update 1.") and iid == "P_W1_2"
            status = "pass" if (iid.startswith("T") or hit) else "fail"
            checks.append(dict(item_id=iid, status=status, reason=f"{iid} -> {status}"))
        return dict(item_checks=checks)

    judge = OfflineRepairClient(out_dir / "jg", {RUBRIC_CHECK_PROMPT: judge_reply})
    summary = asyncio.run(run_parallel_noskill_turn1(
        ns, judge, source_run_dir=source, pid=7, out_dir=out_dir, concurrency=4, max_validation_retries=1,
    ))
    assert summary["sessions"] == len(bp["learning_sessions"]) + len(bp["terminal_sessions"])
    assert summary["scores"]["task"]["overall"]["rate"] == 1.0
    assert summary["scores"]["personalization"]["overall"]["passed"] == 1
    assert (out_dir / "run.json").exists()
    loaded = load_source_bundle(source, out_dir, 7)
    assert len(loaded[2]) == summary["sessions"]
    anomalies = inspect_persona_anomalies(source, out_dir, 7)
    assert anomalies["total_failed_task_items"] == 0
    assert anomalies["total_hit_personalization_items"] == 1
    assert json.loads((out_dir / "turn1_summary.json").read_text())["user_id"] == "p7"


def test_parallel_noskill_selects_only_requested_session(tmp_path, workspace):
    bp, source = workspace[1:]
    out_dir = tmp_path / "selected"
    ns = OfflineRepairClient(out_dir / "ns", text=lambda *_: "A first reply.")
    judge = OfflineRepairClient(out_dir / "jg", {RUBRIC_CHECK_PROMPT: lambda _, payload: dict(
        item_checks=[dict(item_id=item["item_id"], status="pass", reason="Observed.") for item in payload["rubric"]],
    )})
    summary = asyncio.run(run_parallel_noskill_turn1(
        ns, judge, source_run_dir=source, pid=7, out_dir=out_dir, session_ids={"p7_T02"},
    ))
    assert summary["sessions"] == 1
    assert len(ns.text_calls) == 1 and ns.text_calls[0][0] == "noskill-t1-T02-reply"
    assert len(judge.calls) == 1
    manifest = json.loads((out_dir / "run.json").read_text())
    assert manifest["session_ids"] == ["p7_T02"]
    index = len(bp["learning_sessions"]) + 1
    assert (out_dir / "trajectories" / "p7" / "sessions" / f"{index:04d}_p7_T02.json").exists()


def test_full_persona_repair_rejects_reused_partial_noskill_output(tmp_path, workspace):
    _, blueprint, source = workspace
    out_dir = tmp_path / "reused"
    ns = OfflineRepairClient(out_dir / "ns", text=lambda *_: "A first reply.")
    judge = OfflineRepairClient(out_dir / "judge", {RUBRIC_CHECK_PROMPT: lambda _, payload: dict(
        item_checks=[dict(item_id=item["item_id"], status="pass", reason="Observed.") for item in payload["rubric"]],
    )})

    def run(selection=None):
        return asyncio.run(run_parallel_noskill_turn1(
            ns, judge, source_run_dir=source, pid=7, out_dir=out_dir, session_ids=selection,
        ))

    total = run()["sessions"]
    assert len(load_source_bundle(source, out_dir, 7)[2]) == total
    first_trajectory = out_dir / "trajectories" / "p7" / "sessions" / "0000_p7_L01.json"
    first_score = out_dir / "report" / "scores" / "0000_p7_L01.json"
    stale, stale_score = read_json(first_trajectory), read_json(first_score)
    assert run({"T02"})["sessions"] == 1
    with pytest.raises(ValueError, match="selection does not cover the full persona"):
        load_source_bundle(source, out_dir, 7)
    full_selection = {row["session_id"] for phase in ("learning", "terminal") for row in blueprint[f"{phase}_sessions"]}
    assert run(full_selection)["sessions"] == total
    assert len(ns.text_calls) == len(judge.calls) == total
    with pytest.raises(ValueError, match="NoSkill repair requires a run without --sessions"):
        load_source_bundle(source, out_dir, 7)

    def fail_one(label, *_):
        if label == "noskill-t1-T02-reply":
            raise RuntimeError("answer service unavailable")
        return "Another first reply."

    ns.model = "another-blind-model"
    ns.text = fail_one
    summary_path = out_dir / "turn1_summary.json"
    assert read_json(summary_path)["run_id"] == read_json(out_dir / "run.json")["run_id"]
    with pytest.raises(RuntimeError, match="answer service unavailable"):
        run()
    assert not summary_path.exists()
    with pytest.raises(ValueError, match="NoSkill run is not complete"):
        load_source_bundle(source, out_dir, 7)

    ns.text = lambda *_: "A first reply after recovery."
    ns.text_calls.clear()
    assert run()["sessions"] == total
    assert read_json(summary_path)["run_id"] == read_json(out_dir / "run.json")["run_id"]
    assert [label for label, _, _ in ns.text_calls] == ["noskill-t1-T02-reply"]
    assert len(load_source_bundle(source, out_dir, 7)[2]) == total
    score = read_json(first_score)
    write_json(first_score, stale_score)
    with pytest.raises(ValueError, match="score belongs to a different NoSkill run"):
        load_source_bundle(source, out_dir, 7)
    write_json(first_score, score)
    write_json(first_trajectory, stale)
    with pytest.raises(ValueError, match="trajectory belongs to a different NoSkill run"):
        load_source_bundle(source, out_dir, 7)


@pytest.mark.parametrize("teaching_source", [False, True])
def test_parallel_noskill_requires_current_b4_after_b3_revision(tmp_path, workspace, teaching_source):
    raw, blueprint, source = workspace
    persona = source / "personas/7"
    out = tmp_path / "noskill"
    ns = OfflineRepairClient(out / "ns", text=lambda *_: "An independent first reply.")
    judge = OfflineRepairClient(out / "judge", {RUBRIC_CHECK_PROMPT: _judge})

    def run(selection=None):
        return asyncio.run(run_parallel_noskill_turn1(ns, judge, source_run_dir=source, pid=7, out_dir=out,
                                                      session_ids=selection))

    run()
    assert load_source_bundle(source, out, 7)[4]["p7_T01"]["checks"]["T1"]["status"] == "pass"
    old_session = (persona / "sessions/T01.json").read_bytes()
    revised = read_json(persona / "blueprint.json")
    if teaching_source:
        revised["learning_sessions"][0]["materials"] = "The workshop audience already has access to the dashboard."
    else:
        revised["terminal_sessions"][0]["query"] = "Draft the April plant update for the regional editors."
    write_json(persona / "blueprint.json", revised)
    assert revised != blueprint
    assert (persona / "sessions/T01.json").read_bytes() == old_session
    ns.text_calls.clear()
    judge.calls.clear()
    with pytest.raises(ValueError, match=r"(?:L01|T01): B4 audit is stale"):
        load_source_bundle(source, out, 7)
    if teaching_source:
        with pytest.raises(ValueError, match="L01: B4 audit is stale"):
            run({"L01"})
        assert run({"T01"})["token_usage"]["total_calls"] == 0
    else:
        with pytest.raises(ValueError, match="T01: B4 audit is stale"):
            run({"T01"})
    assert ns.text_calls == judge.calls == []

    if not teaching_source:
        prior = json.loads(old_session)
        auditor = OfflineRepairClient(persona, {
            SESSION_PROMPT: [prior["prompt"]],
            SESSION_RUBRIC: [{key: prior["rubric"][key] for key in ("task_items", "personalization_items")}],
            AUDIT_B4_SESSION: [dict(decision="pass", findings=[])],
        })
        asyncio.run(run_b4_selected_sessions(auditor, raw, revised, {"T01"}, max_validation_retries=0))
        assert read_json(persona / "sessions/T01_audit.json")["status"] == "passed"
        with pytest.raises(ValueError, match="NoSkill source binding differs from the current source"):
            load_source_bundle(source, out, 7)
        assert run()["sessions"] == len(load_source_bundle(source, out, 7)[2])
        assert ns.text_calls == judge.calls == []


def test_parallel_noskill_loads_p117_frozen_published_source(tmp_path):
    source = Path("workspace/b4-dataset-v2-2p-20261205")
    if not source.exists():
        pytest.skip("p117 frozen source is unavailable")
    out = tmp_path / "frozen"
    ns = OfflineRepairClient(out / "ns", text=lambda *_: "An independent first reply.")
    judge = OfflineRepairClient(out / "judge", {RUBRIC_CHECK_PROMPT: _judge})
    summary = asyncio.run(run_parallel_noskill_turn1(ns, judge, source_run_dir=source, pid=117, out_dir=out))
    assert summary["sessions"] == 60
    prefilter = inspect_persona_anomalies(source, out, 117)
    assert len(prefilter["clean_session_ids"]) == 60
    assert prefilter["sessions_requiring_regrade"] == []


def test_parallel_noskill_still_matches_after_b4_reapproval_of_same_inputs(tmp_path, workspace):
    raw, blueprint, source = workspace
    persona = source / "personas/7"
    out = tmp_path / "noskill"
    ns = OfflineRepairClient(out / "ns", text=lambda *_: "An independent first reply.")
    judge = OfflineRepairClient(out / "judge", {RUBRIC_CHECK_PROMPT: _judge})
    asyncio.run(run_parallel_noskill_turn1(ns, judge, source_run_dir=source, pid=7, out_dir=out))
    receipt = persona / "sessions/T01_audit.json"
    evidence = load_source_bundle(source, out, 7)[4]
    write_json(receipt, dict(read_json(receipt), status="stale"))
    before = receipt.read_bytes()
    auditor = OfflineRepairClient(persona, {AUDIT_B4_SESSION: [dict(decision="pass", findings=[])]})
    asyncio.run(run_b4_selected_sessions(auditor, raw, blueprint, {"T01"}))
    assert receipt.read_bytes() != before
    assert read_json(receipt)["status"] == "passed"
    assert load_source_bundle(source, out, 7)[4] == evidence


def test_parallel_noskill_selection_can_use_audited_prompt_before_dataset_assembly(tmp_path, workspace):
    raw, blueprint, source = workspace
    persona = source / "personas/7"
    old, new = "Audience is external.", "The regional partners will receive this update."
    path = persona / "sessions/T01.json"
    draft = read_json(path)
    draft["prompt"]["initial_prompt"] = draft["prompt"]["initial_prompt"].replace(old, new)
    spec = next(s for s in prepare_session_specs(raw, blueprint) if s["session_id"] == "T01")
    write_json(path, session_candidate_checkpoint(spec, {k: draft[k] for k in ("session_id", "prompt", "rubric")}))
    auditor = OfflineRepairClient(persona, {AUDIT_B4_SESSION: [dict(decision="pass", findings=[])]})
    published_path = source / "dataset/public/p7.json"
    published = published_path.read_bytes()
    record, = asyncio.run(run_b4_selected_sessions(auditor, raw, blueprint, {"T01"}))
    assert new in record["prompt"]["initial_prompt"]
    assert published_path.read_bytes() == published
    out = tmp_path / "noskill"
    ns = OfflineRepairClient(out / "ns", text=lambda *_: "An independent first reply.")
    judge = OfflineRepairClient(out / "judge", {RUBRIC_CHECK_PROMPT: _judge})
    args = dict(source_run_dir=source, pid=7, out_dir=out)
    assert asyncio.run(run_parallel_noskill_turn1(ns, judge, session_ids={"T01"}, **args))["sessions"] == 1
    assert ns.text_calls[0][2] == record["prompt"]["initial_prompt"]
    with pytest.raises(ValueError, match="selection does not cover the full persona"):
        load_source_bundle(source, out, 7)
    with pytest.raises(ValueError, match="B4 session prompt or user card differs from assembled dataset"):
        asyncio.run(run_parallel_noskill_turn1(ns, judge, **args))


def test_nested_audit_checks_local_brief_and_rejects_conflicting_prompt_digests(tmp_path, workspace):
    _, blueprint, source = workspace
    folder = source / "personas/7/sessions"
    path = folder / "T01_audit.json"
    old = read_json(path)
    inputs = old["inputs"]
    digest = old["audit_prompt_digest"]
    context = dict(spec=dict(inputs["spec"]), audit_prompt_digest=digest)
    saved = read_json(folder / "T01.json")
    record = {key: saved[key] for key in ("session_id", "prompt", "rubric")}
    audit = dict(category="b4_static", subject_id="T01", pending=None, edits_used=0,
                 rounds=[dict(candidate=record, verdict=dict(decision="pass", findings=[]), unified_diff="")],
                 source=dict(context=context, draft=record))
    client = OfflineRepairClient(tmp_path, text=lambda *_: "A fresh reply.")
    judge = OfflineRepairClient(tmp_path, {RUBRIC_CHECK_PROMPT: _judge})

    def run():
        write_json(path, audit)
        return asyncio.run(run_parallel_noskill_turn1(
            client, judge, source_run_dir=source, pid=7, out_dir=tmp_path, session_ids={"T01"},
        ))

    assert run()["sessions"] == 1
    audit.update(inputs=inputs, audit_prompt_digest=digest)
    assert run()["token_usage"]["total_calls"] == 0
    for row in (audit, context):
        row["audit_prompt_digest"] = "expired"
        with pytest.raises(ValueError, match="audit prompt digest is stale"):
            run()
        row["audit_prompt_digest"] = digest
    audit["status"] = "stale"
    with pytest.raises(ValueError, match="B4 audit is stale"):
        run()
    audit["status"] = "passed"
    source_path = folder / "L01.json"
    lesson = read_json(source_path)
    revised = dict(lesson, rubric=dict(lesson["rubric"], teaching_notes=["A revised teaching boundary."]))
    write_json(source_path, revised)
    assert run()["token_usage"]["total_calls"] == 0
    write_json(source_path, lesson)
    context["spec"]["query"] = "A superseded task."
    with pytest.raises(ValueError, match="B4 audit is stale"):
        run()
    assert len(client.text_calls) == len(judge.calls) == 1
