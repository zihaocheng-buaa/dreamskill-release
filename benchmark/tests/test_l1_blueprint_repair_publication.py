import json
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint import b4_repair
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT
from benchmark.l1_synthesis.blueprint.b4_publish import checkpoint_digests
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway
from benchmark.tests.l1_blueprint_replay import gateway
from eval.dataset import load_selected_dataset


@pytest.fixture
def standalone(tmp_path, calibrated_gateway):
    base, _, requests, _ = calibrated_gateway
    assert cli.main([*base, "--personas", "1", "--stop-after", "b4_static"]) == 0
    row, = read_json(tmp_path / "batch_summary.json")["completed"]
    source = Path(row["checkpoint_dir"])
    requests.clear()
    out = tmp_path / "repair"
    args = ["--source-run-dir", str(tmp_path), "--persona", "1", "--raw-personas-dir", str(tmp_path),
            "--out-run-dir", str(out), "--env-file", str(tmp_path / "missing"), "--base-url", "http://test.local/v1",
            "--model", "main", "--reasoning-effort", "low", "--max-tokens", "2048", "--max-validation-retries", "0"]
    return source, out, args, requests


def test_standalone_uses_static_approvals_and_repeats_without_requests(standalone, capsys):
    source, out, args, requests = standalone
    before = checkpoint_digests(source)
    capsys.readouterr()
    b4_repair.main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["terminal_sessions"] == 1 and "verify_turn1" not in report
    systems = [r["messages"][0]["content"] for r in requests]
    assert NOSKILL_TURN1_SYSTEM_PROMPT not in systems
    assert CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT not in systems and not requests
    assert checkpoint_digests(source) == before and not (source / "verified_publish.json").exists()
    live = out / "personas/1"
    assert read_json(live / "verified_publish.json")["checkpoints"] == checkpoint_digests(live)
    assert len(load_selected_dataset(out / "dataset", level=1, user_ids=["p1"])) == 1
    requests.clear()
    b4_repair.main(args)
    assert json.loads(capsys.readouterr().out)["resumed"] and not requests


@pytest.mark.parametrize("name,field,value,message", [
    ("b2_W1_audit", "audit_passed", False, "B2 approval"),
    ("b3_W1_audit", "status", "failed", "B3 approval"),
    ("blueprint", "b2", [], "B1 workflow mismatch"),
])
def test_invalid_source_cannot_start_standalone_publication(standalone, name, field, value, message):
    source, out, args, requests = standalone
    path = source / f"{name}.json"
    write_json(path, dict(read_json(path), **{field: value}))
    with pytest.raises(ValueError, match=message):
        b4_repair.main(args)
    assert not requests and not (out / "dataset").exists()
    assert not (out / "personas/1/verified_publish.json").exists()


def test_standalone_cannot_replace_its_source(standalone, tmp_path):
    source, _, args, requests = standalone
    before = checkpoint_digests(source)
    with pytest.raises(ValueError, match="must differ"):
        b4_repair.main([*args, "--out-run-dir", str(tmp_path)])
    assert not requests and checkpoint_digests(source) == before


def test_standalone_reports_originals_without_editing_or_resampling(tmp_path, calibrated_gateway, capsys):
    from benchmark.l1_synthesis.blueprint import b4_noskill_t1

    base, _, requests, _ = calibrated_gateway
    assert cli.main([*base, "--personas", "1"]) == 0
    source = tmp_path / "personas/1"
    before = checkpoint_digests(source)
    originals, out = tmp_path / "noskill", tmp_path / "repaired"
    common = ["--source-run-dir", str(tmp_path), "--persona", "1", "--model", "main",
              "--env-file", str(tmp_path / "missing"), "--base-url", "http://test.local/v1", "--max-tokens", "2048"]
    b4_noskill_t1.main([*common, "--out-dir", str(originals)])
    capsys.readouterr()
    requests.clear()
    args = [*common, "--noskill-dir", str(originals), "--raw-personas-dir", str(tmp_path), "--out-run-dir", str(out)]
    b4_repair.main(args)
    systems = [r["messages"][0]["content"] for r in requests]
    assert NOSKILL_TURN1_SYSTEM_PROMPT not in systems
    assert CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT not in systems and not requests
    assert json.loads(capsys.readouterr().out)["turn1_report"]["pid"] == 1
    assert checkpoint_digests(out / "personas/1") == before
    assert checkpoint_digests(source) == before
    assert len(load_selected_dataset(out / "dataset", level=1, user_ids=["p1"])) == 1
    requests.clear()
    b4_repair.main(args)
    assert not requests


def test_failed_turn1_cannot_block_standalone_publication_or_resume(tmp_path, calibrated_gateway, capsys):
    base, _, requests, _ = calibrated_gateway
    assert cli.main([*base, "--personas", "1"]) == 0
    originals, out = tmp_path / "noskill", tmp_path / "published"
    write_json(originals / "run.json", dict(system_name="noskill", run_status="failed"))
    args = ["--source-run-dir", str(tmp_path), "--persona", "1", "--raw-personas-dir", str(tmp_path),
            "--out-run-dir", str(out), "--noskill-dir", str(originals), "--env-file", str(tmp_path / "missing"),
            "--base-url", "http://test.local/v1", "--model", "main", "--max-tokens", "2048"]
    requests.clear()
    capsys.readouterr()
    for resumed in (False, True):
        assert b4_repair.main(args) == 1
        report = json.loads(capsys.readouterr().out)
        assert report.get("resumed", False) is resumed
        assert "NoSkill run is not complete" in report["verify_turn1_error"]
        assert "turn1_report" not in report
        assert len(load_selected_dataset(out / "dataset", level=1, user_ids=["p1"])) == 1
        receipt = read_json(out / "personas/1/verified_publish.json")
        assert "verify_turn1_error" not in receipt["result"] and not requests


def test_standalone_reuses_verified_source_when_the_probe_inputs_match(tmp_path, calibrated_gateway):
    base, _, requests, _ = calibrated_gateway
    assert cli.main([*base, "--personas", "1"]) == 0
    requests.clear()
    out = tmp_path / "repair"
    args = ["--source-run-dir", str(tmp_path), "--persona", "1", "--raw-personas-dir", str(tmp_path),
            "--out-run-dir", str(out), "--env-file", str(tmp_path / "missing"), "--base-url", "http://test.local/v1",
            "--model", "main", "--reasoning-effort", "low", "--max-tokens", "2048"]
    b4_repair.main(args)
    assert not requests
    assert len(load_selected_dataset(out / "dataset", level=1, user_ids=["p1"])) == 1
    assert checkpoint_digests(tmp_path / "personas/1") == checkpoint_digests(out / "personas/1")
