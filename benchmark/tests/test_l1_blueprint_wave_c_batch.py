import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint.b1_domains import run_b1
from benchmark.l1_synthesis.blueprint.batch_run import run_batch
from benchmark.l1_synthesis.blueprint.common import InsufficientSource, QualityFailure, gather_limited
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint.pipeline import run_blueprint
from benchmark.l1_synthesis.blueprint.prompts import EXTRACT_SEEDS, WORKFLOW_FINAL
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway, workflows
from benchmark.tests.l1_blueprint_replay import gateway, holdout
from eval.dataset import load_selected_dataset


@pytest.mark.parametrize("holdout", ["b2", "b2_query", "global", "local"], indirect=True)
def test_partial_results_continue_through_publication_and_resume(tmp_path, holdout):
    args, requests, rejected_at = holdout
    initial = ["W1", "W3"] if rejected_at in ("b2", "b2_query") else ["W1", "W2", "W3"]
    args.remove("--verify-turn1")
    assert cli.main([*args, "--stop-after", "b2"]) == 0
    row, = read_json(tmp_path / "batch_summary.json")["completed"]
    assert [r["workflow_id"] for r in row["b2_results"]] == initial
    assert cli.main([*args, "--stop-after", "b3_learning"]) == 0
    assert read_json(tmp_path / "batch_summary.json")["completed"][0]["workflows"] == len(initial)
    assert cli.main(args) == 0
    live = tmp_path / "personas/1"
    assert len(read_json(live / "b1_workflows.json")["workflows"]) == 3
    if rejected_at in ("b2", "b2_query"):
        assert read_json(live / "b2_W2_audit.json")["edits_used"] == (4 if rejected_at == "b2_query" else 3)
    else:
        rejected = read_json(live / "b3_W2_audit.json")
        assert rejected["status"] == "exhausted"
        if rejected_at == "local":
            assert len(rejected["rounds"]) == 1
            assert len(rejected["session_reviews"]["learning/2"]) == 4
        else:
            assert len(rejected["rounds"]) == 4 and rejected["session_reviews"] == {}
    assert [w["workflow_id"] for w in read_json(live / "blueprint.json")["b2"]] == ["W1", "W3"]
    assert len(load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])) == 1
    requests.clear()
    assert cli.main(args) == 0
    row, = read_json(tmp_path / "batch_summary.json")["completed"]
    assert row["resumed"] and row["workflows"] == 2 and not requests
    assert cli.main([*args, "--stop-after", "b3_learning"]) == 0
    draft, = read_json(tmp_path / "batch_summary.json")["completed"]
    assert draft["workflows"] == 2 and draft["learning_sessions"] == row["learning_sessions"]
    assert read_json(Path(draft["checkpoint_dir"]) / "b3_learning.json") == read_json(live / "b3_learning.json")
    assert not requests


def test_batch_real_client_shares_one_pool_and_isolates_failures(tmp_path, calibrated_gateway, monkeypatch, capsys):
    args, clients, requests, peak = calibrated_gateway
    monkeypatch.setattr(sys, "argv", ["blueprint", *args, "--all", "--verify-turn1",
                                      "--verify-model", "blind", "--verify-judge-model", "judge"])
    assert cli.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result == read_json(tmp_path / "batch_summary.json")
    assert result["published_user_ids"] == ["p1", "p2"]
    assert result["counts"] == dict(published=2, completed=0, insufficient_source=2, quality_failed=0, technical_failed=2)
    good, other, empty, invalid, technical, raw_empty = result["personas"]
    assert good["workflows"] == 1 and good["dimensions"] == 2 and good["terminal_sessions"] == 1
    assert "dropped_workflows" not in good and len(other["verify_turn1"]) == 1
    assert good["api_usage"]["total_calls"] == other["api_usage"]["total_calls"] > 0
    assert sum(row["api_usage"]["total_calls"] for row in result["personas"]) == len(requests)
    assert raw_empty["api_usage"]["total_calls"] == 0 and empty["error_type"] == "InsufficientSource"
    assert invalid["error_type"] == "UnverifiedAudit" and "b2-W1-final" in invalid["error"]
    assert technical["error_type"] == "BadRequestError" and "test service rejected request" in technical["error"]
    assert peak() == 2
    assert len({id(c.api) for c in clients}) == len({id(c.limit) for c in clients}) == 1
    assert sum(c._owns_api for c in clients) == 1 and clients[0].api.is_closed()
    assert all(c.request_deadline_seconds == 3 and not c.stream and c.max_tokens == 2048 for c in clients)
    assert any(c.output.name == "b2_probe" and not c.use_response_format for c in clients)
    assert any(c.effort == "high" and c.model == "main" for c in clients)
    assert any(c.model == "blind" and not c.use_response_format for c in clients)
    assert any(c.model == "judge" and c.use_response_format for c in clients)


@pytest.mark.parametrize("selection", [
    ["--personas", "2,1"], ["--personas", "2", "1"], ["--sample", "2", "--seed", "10", "--exclude", "3,4", "5,6"],
    ["--all", "--exclude", "3,4,5,6"],
])
def test_batch_selection_and_success_status(tmp_path, calibrated_gateway, selection):
    args = calibrated_gateway[0]
    assert cli.main([*args, *selection, "--stop-after", "b1"]) == 0
    result = read_json(tmp_path / "batch_summary.json")
    assert result["counts"]["completed"] == 2 and result["published_user_ids"] == []
    assert {r["pid"] for r in result["completed"]} == {1, 2}


@pytest.mark.parametrize("flags", [
    ["--sample", "0"], ["--all", "--workflows", "W1"], ["--sample", "1", "--sessions", "T01"],
    ["--personas", "1,2", "--workflows", "W1"], ["--all", "--verify-turn1", "--stop-after", "b1"],
    ["--personas", "1", "--verify-turn1", "--sessions", "T01"], ["--all", "--concurrency", "0"],
    ["--all", "--max-validation-retries", "-1"], ["--all", "--persona-concurrency", "0"],
    ["--all", "--session-concurrency", "0"], ["--all", "--request-deadline-seconds", "nan"],
    ["--all", "--timeout-seconds", "inf"],
])
def test_invalid_batch_flags_are_usage_errors(tmp_path, flags):
    with pytest.raises(SystemExit) as error:
        cli.main(["--raw-personas-dir", str(tmp_path), "--run-dir", str(tmp_path), *flags])
    assert error.value.code == 2 and not (tmp_path / "batch_summary.json").exists()


@pytest.mark.parametrize("failure", ["sessions/T01.json", "private/user_cards/p1.json", "verified_publish.json", None])
def test_install_checkpoints_dataset_and_receipt_together(tmp_path, calibrated_gateway, monkeypatch, failure):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main(args) == 0
    live, dataset = tmp_path / "personas/1", tmp_path / "dataset"
    obsolete = live / "sessions/T99.json"
    write_json(obsolete, {"session_id": "T99"})

    def snapshot():
        return {p: (p.stat().st_ino, p.read_bytes()) for root in (live, dataset) for p in root.rglob("*.json")}

    before = snapshot()
    initial = len(requests)
    args.extend(["--base-url", "http://new-endpoint.local/v1"])
    if failure:
        target = (dataset if failure.startswith("private") else live) / failure
        replace = os.replace

        def fail_publish(src, dst):
            if dst == target and ".backup" not in src.parts:
                raise OSError("publication interrupted")
            replace(src, dst)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail_publish)
            with pytest.raises(OSError, match="publication interrupted"):
                cli.main(args)
        assert snapshot() == before
        row, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert row["status"] == "technical_failed"
        assert row["api_usage"]["total_calls"] == len(requests) - initial > 0
        assert read_json(Path(row["checkpoint_dir"]) / "sessions/T01_audit.json")["status"] == "passed"
        initial = len(requests)
    assert cli.main(args) == 0
    assert not obsolete.exists()
    assert read_json(live / "verified_publish.json")["inputs"]["options"]["base_url"].startswith("http://new-endpoint")
    bundle, = load_selected_dataset(dataset, level=1, user_ids=["p1"])
    for session in bundle.public.all_sessions():
        record = read_json(live / "sessions" / f"{session.session_id.removeprefix('p1_')}.json")
        assert record["prompt"]["initial_prompt"] == session.initial_prompt
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "published" and row["api_usage"]["total_calls"] == len(requests) - initial
    if failure:
        assert row["api_usage"]["total_calls"] == 0


@pytest.mark.parametrize("stage", ["b1", "b2"])
def test_batch_reports_concurrent_workflow_timeout_before_quality_failure(tmp_path, stage):
    raw, client = workflows(tmp_path / "personas/7", 2)
    failed = []

    def fail(label, md):
        failed.append(label)
        if "W1" in label:
            raise QualityFailure("W1 rejected after review")
        raise TimeoutError("W2 transport timeout")

    client.responses[EXTRACT_SEEDS if stage == "b1" else WORKFLOW_FINAL] = fail

    async def run(_, row):
        operation = run_b1 if stage == "b1" else run_blueprint
        await operation(client, raw, max_validation_retries=0)

    args = SimpleNamespace(run_dir=tmp_path, stop_after=stage, sessions=None, persona_concurrency=1)
    result, errors = asyncio.run(run_batch(args, [7], run))
    assert len(failed) == 2 and isinstance(errors[7], UnverifiedAudit)
    assert result["personas"][0]["status"] == "technical_failed"
    assert "W2 transport timeout" in result["personas"][0]["error"]


def test_concurrent_cancelled_request_precedes_insufficient_source():
    async def run(error):
        raise error

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gather_limited([InsufficientSource("empty"), asyncio.CancelledError()], run, 2))


def kill_installer(staging, live, dataset, target):
    import signal
    from benchmark.l1_synthesis.blueprint.b4_publish import _install_verified, checkpoint_paths

    replace = os.replace

    def interrupt(source, destination):
        replace(source, destination)
        if destination == target:
            os.kill(os.getpid(), signal.SIGKILL)

    os.replace = interrupt
    receipt = read_json(staging / "checkpoints/verified_publish.json")
    _install_verified(staging, live, dataset, checkpoint_paths(staging / "checkpoints"), list(map(Path, receipt["dataset"])))


@pytest.mark.parametrize("point", ["first", "public", "complete", "corrupt"])
def test_restart_after_sigkill_recovers_whole_publication(tmp_path, calibrated_gateway, monkeypatch, point):
    import multiprocessing
    import shutil
    import signal

    from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT
    from benchmark.tests import l1_blueprint_replay as replay
    from benchmark.tests.l1_blueprint_fixtures import synthesis_response

    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    live, dataset = tmp_path / "personas/1", tmp_path / "dataset"
    if point != "first":
        assert cli.main(args) == 0

    def snapshot():
        return {p: (p.stat().st_ino, p.read_bytes()) for root in (live, dataset) for p in root.rglob("*.json")}

    before = snapshot()

    def revise(prompt, text):
        result = synthesis_response(prompt, text)
        if prompt.startswith(SESSION_PROMPT):
            result["initial_prompt"] += " Send this as a complete draft."
        return result

    new_run = tmp_path / "new"
    new_args = [*args, "--model", "other"]
    monkeypatch.setattr(replay, "_response", revise)
    assert cli.main([*new_args, "--run-dir", str(new_run)]) == 0
    stage = tmp_path / ".publish-p1-crash"
    shutil.copytree(new_run / "dataset", stage)
    shutil.copytree(new_run / "personas/1", stage / "checkpoints")
    public = dataset / "public/p1.json"
    target = public if point in ("first", "public") else live / "verified_publish.json"
    installer = multiprocessing.get_context("spawn").Process(target=kill_installer, args=(stage, live, dataset, target))
    installer.start()
    try:
        installer.join(20)
        assert installer.exitcode == -signal.SIGKILL
    finally:
        if installer.is_alive():
            installer.kill()
            installer.join()
    assert (live / ".install_backup/prepared.json").is_file()
    assert public.read_bytes() == (new_run / "dataset/public/p1.json").read_bytes()
    if point == "corrupt":
        write_json(dataset / "private/rubrics/p1.json", {})
    requests.clear()
    if point == "first":
        assert cli.main([*args, "--stop-after", "b1"]) == 0
        assert snapshot() == {}
    else:
        assert cli.main(new_args if point == "complete" else args) == 0
        assert not requests
        if point == "complete":
            assert read_json(live / "verified_publish.json")["inputs"]["options"]["model"] == "other"
        else:
            assert snapshot() == before
        assert len(load_selected_dataset(dataset, level=1, user_ids=["p1"])) == 1
    assert not (live / ".install_backup").exists()
