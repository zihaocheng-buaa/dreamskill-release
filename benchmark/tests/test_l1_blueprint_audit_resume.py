import json
from pathlib import Path

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.tests import l1_blueprint_replay as replay
from benchmark.tests.l1_blueprint_b3_fixtures import audit_client, review, session_edit
from benchmark.tests.l1_blueprint_fixtures import B3_PASS, calibrated_gateway, synthesis_response
from benchmark.tests.l1_blueprint_replay import gateway


@pytest.mark.parametrize("editor", [EDIT_B3_OUTLINES, EDIT_B3_SESSION], ids=["workflow", "session"])
def test_empty_b3_edit_retry_explains_top_level_objection(tmp_path, editor):
    learning, terminal = replay.make_spec97_b3_outlines()
    local = editor == EDIT_B3_SESSION
    target = "query" if local else "learning/1/query"
    finding = dict(target=target, evidence="Missing context.", change="Add context.")
    revise = dict(decision="revise", findings=[finding])
    objection = dict(unresolved="The opening already states the requested context.")

    def judge(label, text):
        return revise if local and "-learning-1-audit-1-" in label else B3_PASS

    client = audit_client(
        tmp_path, plans=[B3_PASS] if local else [revise, B3_PASS], sessions=judge,
        global_edits=[dict(learning=learning, terminal=terminal, summary="No change."), objection],
        local_edits=[session_edit(learning["sessions"][0]), objection],
    )
    review(client, retries=1)
    _, retry = [text for _, prompt, text in client.calls if prompt == editor]
    assert 'empty edit requires an unresolved objection: return {"unresolved": "<specific objection>"}' in retry
    state = read_json(tmp_path / "b3_W1_audit.json")
    rounds = state["session_reviews"]["learning/1"] if local else state["rounds"]
    assert state["status"] == "passed" and rounds[1]["unresolved"] == objection["unresolved"]
    assert rounds[0]["candidate"] == rounds[1]["candidate"]


@pytest.mark.parametrize(("selection", "expected"), [
    (["--stop-after", "b1"], "b1_workflows.json"),
    (["--stop-after", "b2"], "b2_W1_audit.json"),
    (["--stop-after", "b2", "--workflows", "W1"], "b2_W1.json"),
    (["--stop-after", "b3_learning"], "b3_learning.json"),
    (["--stop-after", "b3_learning", "--workflows", "W1"], "b3_W1.json"),
    (["--stop-after", "b3"], "blueprint.json"),
    (["--stop-after", "b4_static"], "sessions/T01_audit.json"),
    (["--sessions", "L02"], "sessions/L02_audit.json"),
    (["--sessions", "p1_T01"], "sessions/T01_audit.json"),
])
def test_debug_uses_candidate_checkpoints_without_publishing(tmp_path, calibrated_gateway, selection, expected):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1", *selection]
    assert cli.main(args) == 0
    summary = read_json(tmp_path / "batch_summary.json")
    row, = summary["completed"]
    assert row["status"] == "completed" and summary["published_user_ids"] == []
    assert not summary["config"]["verify_turn1"]
    draft = Path(row["checkpoint_dir"])
    assert (draft / expected).is_file()
    assert not list(tmp_path.rglob("verified_publish.json")) and not (tmp_path / "dataset").exists()
    assert not (draft / "empirical").exists()
    if selection[0] == "--sessions":
        assert row["expanded_sessions"] == [selection[1].removeprefix("p1_")]
        assert sorted(p.name for p in (draft / "sessions").glob("*_audit.json")) == [Path(expected).name]
        assert read_json(draft / expected)["status"] == "passed"
    requests.clear()
    assert cli.main(args) == 0
    assert not requests


@pytest.mark.parametrize("selection", [
    ["--stop-after", "b3_learning"], ["--stop-after", "b4_static"], ["--sessions", "L01"],
])
def test_partial_run_keeps_formal_dataset_and_approvals(tmp_path, calibrated_gateway, selection):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main(args) == 0
    paths = [*tmp_path.glob("personas/1/**/*.json"), *tmp_path.glob("dataset/**/*.json")]
    before = {path: (path.stat().st_ino, path.read_bytes()) for path in paths}
    requests.clear()
    assert cli.main([*args, *selection]) == 0
    assert not requests
    assert {p: (p.stat().st_ino, p.read_bytes()) for p in paths} == before
    assert not read_json(tmp_path / "batch_summary.json")["published_user_ids"]


@pytest.mark.parametrize(("stage", "receipt"), [
    (AUDIT_B3_WORKFLOW, "b3_W1_audit.json"), (AUDIT_B3_SESSION, "b3_W1_audit.json"),
    (AUDIT_B4_SESSION, "sessions/T01_audit.json"),
])
def test_unverified_review_keeps_pending_candidate_and_resumes(tmp_path, calibrated_gateway, monkeypatch, stage, receipt):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1", "--stop-after", "b4_static"]

    def interrupt(prompt, text):
        if prompt.startswith(stage) and (stage != AUDIT_B4_SESSION or "terminal 1" in text):
            return dict(decision="revise", findings=[dict(target="preferences/W1_1", change="Rebuild.", evidence="x")])
        return synthesis_response(prompt, text)

    with monkeypatch.context() as patch:
        patch.setattr(replay, "_response", interrupt)
        with pytest.raises(UnverifiedAudit, match="unknown target"):
            cli.main(args)
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "technical_failed"
    path = Path(row["checkpoint_dir"]) / receipt
    saved = read_json(path)
    if stage == AUDIT_B4_SESSION:
        assert saved["pending"] and not saved["edits_used"]
    else:
        assert saved["status"] == "failed" and saved["error"]
    requests.clear()
    assert cli.main(args) == 0
    assert read_json(path)["status"] == "passed"
    assert all(request["messages"][0]["content"].startswith((
        AUDIT_B3_WORKFLOW, AUDIT_B3_SESSION, AUDIT_B4_SESSION, SESSION_PROMPT, SESSION_RUBRIC,
    )) for request in requests)
    if stage == AUDIT_B4_SESSION:
        assert len(requests) == 1
        assert json.loads(requests[0]["messages"][1]["content"].split("## Current record\n")[1]) == saved["pending"]["candidate"]
