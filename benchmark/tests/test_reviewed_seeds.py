"""Exercise imported B1/B2 through the same B3 audit and publication path as live synthesis."""

from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint import b4_repair
from benchmark.l1_synthesis.blueprint.audit_changes import check_workflow_approvals
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.b4_publish import digest
from benchmark.l1_synthesis.blueprint.reviewed_seeds import load_reviewed_seeds
from benchmark.l1_synthesis.source import load_persona
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway
from benchmark.tests.l1_blueprint_replay import gateway


@pytest.fixture
def reviewed(tmp_path, calibrated_gateway):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main([*args, "--stop-after", "b2"]) == 0
    folder = Path(read_json(tmp_path / "batch_summary.json")["personas"][0]["checkpoint_dir"])
    raw = load_persona(1, tmp_path / "raw_data_example_persona1.json")
    data = dict(pid=1, level=1, source_digest=digest(raw),
                workflows=read_json(folder / "b1_workflows.json")["workflows"], b2=[read_json(folder / "b2_W1.json")])
    review = dict(author="author", reviewer="reviewer", approved_digest=digest(data), workflows=[
        dict(workflow_id="W1", challenge="Keep the public release intact while changing the order.",
             findings=[], resolution=None, decision="accept"),
    ])
    path = tmp_path / "seeds" / "1.json"
    write_json(path, dict(data=data, review=review))
    requests.clear()
    return [*args, "--reviewed-seeds-dir", str(path.parent)], raw, requests, path


def test_reviewed_seed_starts_at_b3_and_preserves_publication_checks(tmp_path, reviewed):
    args, raw, requests, _ = reviewed
    assert cli.main([*args, "--stop-after", "b2"]) == 0
    assert not requests
    assert cli.main(args) == 0
    assert requests[0]["messages"][0]["content"].startswith(WORKFLOW_TIMELINE)
    live = tmp_path / "personas/1"
    receipt = read_json(live / "verified_publish.json")
    assert "b2_reviewed.json" in receipt["checkpoints"] and not (live / "b2_W1_audit.json").exists()
    requests.clear()
    assert cli.main(args) == 0
    assert not requests
    blueprint = read_json(live / "blueprint.json")
    approval = receipt["inputs"]["reviewed_seed_digest"]
    audit = read_json(live / "b3_W1_audit.json")
    write_json(live / "b3_W1_audit.json", dict(audit, status="pending"))
    with pytest.raises(ValueError, match="B3 approval"):
        check_workflow_approvals(live, raw, blueprint, None, reviewed_digest=approval)
    write_json(live / "b3_W1_audit.json", audit)
    write_json(live / "b2_W1.json", dict(blueprint["b2"][0], queries=[]))
    with pytest.raises(ValueError, match="independently reviewed"):
        check_workflow_approvals(live, raw, blueprint, None, reviewed_digest=approval)


@pytest.mark.parametrize("static", [True, False])
def test_standalone_preserves_reviewed_seed_approval(tmp_path, reviewed, static):
    args, raw, requests, path = reviewed
    assert cli.main([*args, "--stop-after", "b4_static"] if static else args) == 0
    row, = read_json(tmp_path / "batch_summary.json")["completed"]
    source = Path(row["checkpoint_dir"])
    approval = digest(load_reviewed_seeds(path, raw, level=1))
    out = tmp_path / "published"
    publish = ["--source-run-dir", str(tmp_path), "--persona", "1", "--raw-personas-dir", str(tmp_path),
               "--out-run-dir", str(out), "--env-file", str(tmp_path / "missing"), "--base-url", "http://test.local/v1",
               "--model", "main", "--reasoning-effort", "low", "--max-tokens", "2048"]
    requests.clear()
    assert b4_repair.main(publish) == 0
    receipt = read_json(out / "personas/1/verified_publish.json")
    assert receipt["inputs"]["reviewed_seed_digest"] == approval
    assert (out / "dataset/public/p1.json").is_file()
    assert b4_repair.main(publish) == 0
    persona = tmp_path / "raw_data_example_persona1.json"
    original = read_json(persona)
    write_json(persona, {"1": dict(original["1"], name="Another person")})
    with pytest.raises(ValueError, match="raw persona differs"):
        b4_repair.main(publish)
    write_json(persona, original)
    edited = source / "b2_W1.json"
    write_json(edited, dict(read_json(edited), queries=[]))
    with pytest.raises(ValueError, match="independently reviewed"):
        b4_repair.main(publish)
    assert not requests


def test_reviewed_seed_rejects_drift_and_unresolved_findings(reviewed):
    args, raw, requests, path = reviewed
    record = read_json(path)
    with pytest.raises(ValueError, match="differ from source"):
        load_reviewed_seeds(path, dict(raw, profile={"name": "New role"}), level=1)
    record["review"]["workflows"][0]["findings"] = ["The user has not made this choice."]
    write_json(path, record)
    with pytest.raises(ValueError, match="resolved"):
        cli.main([*args, "--stop-after", "b2"])
    record["data"]["b2"][0]["dimensions"][0]["prefer"] = "Changed after review"
    write_json(path, record)
    with pytest.raises(ValueError, match="reviewed version"):
        cli.main([*args, "--stop-after", "b2"])
    assert not requests


def test_reviewed_l2_requires_genuine_user_evidence(reviewed):
    _, raw, _, path = reviewed
    record = read_json(path)
    group = record["data"]["workflows"][0]
    record["data"]["level"] = 2
    group["preferences"] = []
    record["review"]["approved_digest"] = digest(record["data"])
    write_json(path, record)
    with pytest.raises(ValueError, match="quoted user choices"):
        load_reviewed_seeds(path, raw, level=2)
    group["preferences"] = [dict(id="W1_P1", statement="Choice", evidence=[
        dict(ref=group["session_refs"][0], turn=1, quote="An invented quotation")
    ])]
    record["review"]["approved_digest"] = digest(record["data"])
    write_json(path, record)
    with pytest.raises(ValueError, match="verbatim user quote"):
        load_reviewed_seeds(path, raw, level=2)
