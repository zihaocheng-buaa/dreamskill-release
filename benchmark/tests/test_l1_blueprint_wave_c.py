import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from openai import APIError

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint import run_blueprint
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL
from benchmark.l1_synthesis.blueprint.b4_publish import assemble_user_dataset
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.common import QualityFailure
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.tests.l1_blueprint_fixtures import B3_PASS, _judge_finding, _revise, workflows
from benchmark.tests.l1_blueprint_repair_fixtures import workspace
from eval.dataset import load_selected_dataset


pytest_fixture_workspace = workspace


def test_atomic_publication_over_existing_user(workspace):
    raw, blueprint, root = workspace
    specs = prepare_session_specs(raw, blueprint)
    records = [read_json(root / "personas/7/sessions" / f"{s['session_id']}.json") for s in specs]
    dataset = root / "dataset"
    before = {p: (p.stat().st_ino, p.read_bytes()) for p in dataset.rglob("*.json")}
    assert len(before) == 3
    invalid = [dict(s, public_session_id="p7_duplicate") for s in specs]
    with pytest.raises(ValueError):
        assemble_user_dataset(7, invalid, records, dataset)
    assert before == {p: (p.stat().st_ino, p.read_bytes()) for p in dataset.rglob("*.json")}
    assert set(p.name for p in dataset.iterdir()) == {"public", "private"}
    assert assemble_user_dataset(7, specs, records, dataset)["user_id"] == "p7"
    assert all(p.stat().st_ino != inode for p, (inode, _) in before.items())
    assert len(load_selected_dataset(dataset, level=1, user_ids=["p7"])) == 1


def test_b2_exhaustion_keeps_approved_workflows_in_original_order(tmp_path):
    raw, client = workflows(tmp_path, 5, failures={"W2": "b2", "W4": "b2"})
    for attempt in range(2):
        client.calls.clear()
        bp = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
        assert len(read_json(tmp_path / "b1_workflows.json")["workflows"]) == 5
        for rows in (bp["b1"]["workflows"], bp["b2"], bp["terminal_sessions"]):
            assert [row["workflow_id"] for row in rows] == ["W1", "W3", "W5"]
        assert {row["workflow_id"] for row in bp["learning_sessions"]} == {"W1", "W3", "W5"}
        for wid in ("W2", "W4"):
            failed = read_json(tmp_path / f"b2_{wid}_audit.json")
            assert failed["error"] and failed["edits_used"] == 3 and len(failed["rounds"]) == 4
            assert failed["rounds"][-1]["audit"]["decision"] == "revise"
            assert not (tmp_path / f"b3_{wid}.json").exists()
        if attempt:
            assert not client.calls


def test_failed_b3_preserves_approved_siblings_and_exhausted_edits(tmp_path):
    raw, client = workflows(tmp_path, 3, failures={"W2": "b3"})
    for attempt in range(2):
        client.calls.clear()
        bp = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
        assert bp == read_json(tmp_path / "blueprint.json")
        assert [row["workflow_id"] for row in bp["b2"]] == ["W1", "W3"]
        assert not (tmp_path / "dataset").exists()
        assert not (tmp_path / "verified_publish.json").exists()
        assert len(read_json(tmp_path / "b1_workflows.json")["workflows"]) == 3
        for wid in ("W1", "W3"):
            assert read_json(tmp_path / f"b2_{wid}_audit.json")["audit_passed"]
            assert read_json(tmp_path / f"b3_{wid}_audit.json")["status"] == "passed"
        failed = read_json(tmp_path / "b3_W2_audit.json")
        assert failed["status"] == "exhausted" and failed["error"] and len(failed["rounds"]) == 4
        assert failed["rounds"][-1]["audit"]["decision"] == "revise"
        if attempt:
            assert not client.calls


@pytest.mark.parametrize(("n", "failures", "expected"), [
    (2, {"W1": "b2", "W2": "b2"}, QualityFailure),
    (2, {"W1": "b3", "W2": "b3"}, QualityFailure),
    (2, {"W1": "b3", "W2": "b2"}, QualityFailure),
    (3, {"W2": TimeoutError("timeout")}, UnverifiedAudit),
    (3, {"W1": "b3", "W2": APIError("down", httpx.Request("POST", "https://test"), body=None)}, UnverifiedAudit),
    (3, {"W2": asyncio.CancelledError()}, asyncio.CancelledError),
])
def test_persona_fails_on_technical_errors_or_no_remaining_workflow(tmp_path, n, failures, expected):
    raw, client = workflows(tmp_path, n, failures=failures)
    with pytest.raises(expected):
        asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert not (tmp_path / "blueprint.json").exists()
    assert not (tmp_path / "dropped_workflows.json").exists()


def test_mixed_rejections_keep_only_passed_workflows(tmp_path):
    raw, client = workflows(tmp_path, 3, failures={"W1": "b3", "W3": "b2"})
    result = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert [w["workflow_id"] for w in result["b2"]] == ["W2"]
    assert {row["workflow_id"] for row in result["learning_sessions"] + result["terminal_sessions"]} == {"W2"}


def test_terminal_collision_revisits_only_the_owner(tmp_path):
    raw, client = workflows(tmp_path, 2, collisions=True)
    bp = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert len({r["query"] for r in bp["terminal_sessions"]}) == 2
    calls = [(label, md) for label, prompt, md in client.calls if prompt == WORKFLOW_TERMINAL]
    extra, = [md for _, md in calls if "## Other Workflow Queries to Avoid Repeating" in md]
    assert all(r["query"] in extra for r in bp["learning_sessions"] + bp["terminal_sessions"] if r["workflow_id"] == "W1")
    assert [label.split("-")[1] for label, _ in calls].count("W1") == 1
    assert sum(prompt == AUDIT_B3_WORKFLOW and "W2" in label for label, prompt, _ in client.calls) == 2


def test_exhausted_collision_repair_preserves_the_other_workflow_on_resume(tmp_path):
    raw, client = workflows(tmp_path, 2, collisions=True)
    client.responses[AUDIT_B3_WORKFLOW] = lambda label, md: (
        _revise(_judge_finding("terminal/1/query")) if "W2" in label and "unified_diff" in md else B3_PASS
    )
    bp = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert [w["workflow_id"] for w in bp["b2"]] == ["W1"]
    assert read_json(tmp_path / "b3_W2_audit.json")["status"] == "exhausted"
    client.calls.clear()
    assert asyncio.run(run_blueprint(client, raw, max_validation_retries=0)) == bp
    assert not client.calls


def test_local_timeout_is_not_a_workflow_rejection(tmp_path):
    raw, client = workflows(tmp_path, 2)

    def judge(label, md):
        if "W2-learning-1" in label:
            raise TimeoutError("Session judge unavailable")
        return B3_PASS

    client.responses[AUDIT_B3_SESSION] = judge
    with pytest.raises(UnverifiedAudit, match="Session judge unavailable"):
        asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert read_json(tmp_path / "b3_W2_audit.json")["status"] == "failed"
    assert not (tmp_path / "blueprint.json").exists()
    client.calls.clear()
    client.responses[AUDIT_B3_SESSION] = lambda *_: B3_PASS
    bp = asyncio.run(run_blueprint(client, raw, max_validation_retries=0))
    assert [w["workflow_id"] for w in bp["b2"]] == ["W1", "W2"]
    assert [p for _, p, _ in client.calls] == [AUDIT_B3_SESSION]


def test_staging_validator_rejection_preserves_live_files(workspace, monkeypatch, tmp_path):
    from benchmark.l1_synthesis.blueprint import b4_publish

    raw, bp, root = workspace
    specs = prepare_session_specs(raw, bp)
    records = [read_json(root / "personas/7/sessions" / f"{s['session_id']}.json") for s in specs]
    records[0]["prompt"]["initial_prompt"] += " Provide the final version."
    live = root / "dataset"
    before = {p: p.read_bytes() for p in live.rglob("*.json")}

    def reject(stage, **selection):
        assert stage.parent == target.parent
        assert len(load_selected_dataset(live, **selection)) == 1
        assert stage.name.startswith(".publish-p7-") and len(load_selected_dataset(stage, **selection)) == 1
        assert all(p.read_bytes() == data for p, data in before.items())
        return []

    with monkeypatch.context() as patch:
        patch.setattr(b4_publish, "load_selected_dataset", reject)
        for target in (live, tmp_path / "new"):
            with pytest.raises(ValueError, match="expected one validated dataset bundle"):
                assemble_user_dataset(7, specs, records, target)
            assert not list(target.glob(".publish-*"))
    assert not (tmp_path / "new").exists() and {p: p.read_bytes() for p in before} == before

    obstructed = tmp_path / "obstructed"
    (obstructed / "private").mkdir(parents=True)
    (obstructed / "private/rubrics").write_text("existing file")
    with pytest.raises(FileExistsError):
        assemble_user_dataset(7, specs, records, obstructed)
    assert (obstructed / "private/rubrics").read_text() == "existing file"
    assert not list(obstructed.rglob("*.json"))


def test_terminal_collision_recovery_has_a_fixed_retry_budget(tmp_path):
    raw, client = workflows(tmp_path, 2)
    client.responses[WORKFLOW_TERMINAL] = lambda *_: dict(sessions=[dict(query="Same task", materials=None, dimensions=[
        dict(index=1, state="reuse"), dict(index=2, state="reuse"),
    ])])
    with pytest.raises(UnverifiedAudit, match="query repeats"):
        asyncio.run(run_blueprint(client, raw, max_validation_retries=1))
    repairs = [md for _, p, md in client.calls if p == WORKFLOW_TERMINAL and "Other Workflow Queries" in md]
    assert len(repairs) == 2
    assert not (tmp_path / "blueprint.json").exists()


@pytest.mark.parametrize("existing", [True, False])
def test_failed_second_replace_restores_user_bundle(workspace, tmp_path, monkeypatch, existing):
    raw, bp, root = workspace
    dataset = root / "dataset" if existing else tmp_path / "empty"
    specs = prepare_session_specs(raw, bp)
    records = [read_json(root / "personas/7/sessions" / f"{s['session_id']}.json") for s in specs]
    records[0]["prompt"]["initial_prompt"] += " Return the full report."
    before = {p: (p.stat().st_ino, p.read_bytes()) for p in dataset.rglob("*.json")}
    replaced = []
    replace = os.replace

    def fail_second(src, dst):
        if dataset in dst.parents and ".backup" not in src.parts:
            replaced.append(dst)
            if len(replaced) == 2:
                assert replaced[0].exists() and replaced[0].read_bytes() != before.get(replaced[0], (0, None))[1]
                raise OSError("second replacement failed")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="second replacement failed"):
        assemble_user_dataset(7, specs, records, dataset)
    assert {p: (p.stat().st_ino, p.read_bytes()) for p in dataset.rglob("*.json")} == before


def test_failed_publisher_keeps_other_publishers_directories(workspace, tmp_path, monkeypatch):
    from benchmark.l1_synthesis.blueprint import b4_publish

    raw, bp, root = workspace
    specs = prepare_session_specs(raw, bp)
    records = [read_json(root / "personas/7/sessions" / f"{s['session_id']}.json") for s in specs]
    other_specs = [
        dict(spec, public_session_id=f"p8_{spec['session_id']}", active_slots=[
            dict(slot, source_session_ids=[sid.replace("p7_", "p8_") for sid in slot["source_session_ids"]])
            for slot in spec["active_slots"]]) for spec in specs
    ]
    dataset = tmp_path / "fresh"
    validating, committing, rejected = Event(), Event(), Event()
    replace = os.replace

    def validate(stage, **kwargs):
        if kwargs["user_ids"] == ["p7"]:
            assert not dataset.exists()
            validating.set()
            assert committing.wait(5)
            raise ValueError("rejected A")
        return load_selected_dataset(stage, **kwargs)

    def pause(src, dst):
        if dataset in dst.parents:
            inode = dataset.stat().st_ino
            committing.set()
            assert rejected.wait(5)
            assert dataset.stat().st_ino == inode
        replace(src, dst)

    monkeypatch.setattr(b4_publish, "load_selected_dataset", validate)
    monkeypatch.setattr(os, "replace", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(assemble_user_dataset, 7, specs, records, dataset)
        assert validating.wait(5)
        second = pool.submit(assemble_user_dataset, 8, other_specs, records, dataset)
        try:
            with pytest.raises(ValueError, match="rejected A"):
                first.result()
        finally:
            rejected.set()
        assert second.result()["user_id"] == "p8"
    assert len(load_selected_dataset(dataset, user_ids=["p8"])) == 1
