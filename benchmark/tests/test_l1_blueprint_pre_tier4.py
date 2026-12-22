import asyncio
from pathlib import Path

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint import __main__ as cli, common
from benchmark.l1_synthesis.blueprint.b2_probe import probe_candidate
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_noskill_t1 import run_parallel_noskill_turn1
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient, workspace
from benchmark.tests.l1_blueprint_replay import gateway
from eval.dataset import load_selected_dataset
from eval.prompts import RUBRIC_CHECK_PROMPT


def test_turn1_retries_incomplete_reply_and_grade_for_the_same_session(workspace, tmp_path, monkeypatch):
    _, blueprint, source = workspace
    monkeypatch.setattr(common, "RETRY_DELAYS", (0,))
    out = tmp_path / "turn1"
    attempts = {}

    def count_attempt(label):
        attempts[label] = attempts.get(label, 0) + 1
        if attempts[label] == 1 and label in ("noskill-t1-L01-reply", "noskill-t1-L01-grade-a1"):
            raise ValueError("incomplete response: length")

    def reply(label, *_):
        count_attempt(label)
        return "Independent reply."

    def grade(label, payload):
        count_attempt(label)
        return dict(item_checks=[dict(item_id=i["item_id"], reason="Observed.",
                                    status="pass" if i["category"] == "task" else "fail") for i in payload["rubric"]])

    noskill = OfflineRepairClient(out, text=reply)
    judge = OfflineRepairClient(out, {RUBRIC_CHECK_PROMPT: grade})
    summary = asyncio.run(run_parallel_noskill_turn1(
        noskill, judge, source_run_dir=source, pid=7, out_dir=out, max_validation_retries=1,
    ))
    assert summary["sessions"] == len(blueprint["learning_sessions"]) + len(blueprint["terminal_sessions"])
    assert summary["failed_task_items"] == {}
    assert read_json(out / "run.json")["run_status"] == "completed"
    assert {label for label, n in attempts.items() if n == 2} == {"noskill-t1-L01-reply", "noskill-t1-L01-grade-a1"}
    first = read_json(out / "trajectories/p7/sessions/0000_p7_L01.json")
    assert first["assistant_replies"][0]["metadata"]["attempts"] == 2


@pytest.mark.parametrize("error", ["incomplete response: length", "invalid endpoint"])
def test_b2_probe_retries_only_incomplete_responses(tmp_path, monkeypatch, error):
    monkeypatch.setattr(common, "RETRY_DELAYS", (0,))

    def reply(label, *_):
        if len(client.text_calls) == 1:
            raise ValueError(error)
        return "An independent answer."

    client = OfflineRepairClient(tmp_path, text=reply)
    pending = dict(candidate=dict(queries=[dict(query="Compare both offers.")]))
    receipt = dict(rounds=[], pending=pending)
    path = tmp_path / "b2_W1_audit.json"
    probe = probe_candidate(client, "W1", receipt, path, 1)
    if error.startswith("incomplete"):
        asyncio.run(probe)
        assert read_json(path)["pending"]["probe_replies"] == ["An independent answer."]
        asyncio.run(probe_candidate(client, "W1", receipt, path, 1))
        assert len(client.text_calls) == 2
    else:
        with pytest.raises(ValueError, match=error):
            asyncio.run(probe)
        assert len(client.text_calls) == 1 and not path.exists()


@pytest.mark.parametrize("error", [TimeoutError, asyncio.CancelledError])
@pytest.mark.parametrize("measure", [False, True], ids=["static", "turn1"])
def test_resume_keeps_all_completed_evidence(tmp_path, calibrated_gateway, monkeypatch, error, measure):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    if measure:
        args.append("--verify-turn1")
    interrupted = "noskill-t1-T01-grade" if measure else "b4-T01-audit"
    original = Client.ask_messages

    async def interrupt_judge(client, label, *args, **kwargs):
        if label.startswith(interrupted):
            raise error("terminal judge interrupted")
        return await original(client, label, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Client, "ask_messages", interrupt_judge)
        with pytest.raises(common.UnverifiedAudit if error is TimeoutError else error):
            cli.main(args)
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    draft = Path(row["checkpoint_dir"])
    assert read_json(draft / "b3_W1_audit.json")["status"] == "passed"
    for sid in ("L01", "L02", "L03"):
        assert read_json(draft / "sessions" / f"{sid}_audit.json")["status"] == "passed"
    receipt = draft / "verified_publish.json"
    terminal = read_json(draft / "sessions/T01_audit.json")
    if measure:
        assert row["status"] == "published" and "verify_turn1_error" in row
        assert terminal["status"] == "passed"
        assert read_json(tmp_path / "turn1/p1/run.json")["run_status"] == "failed"
        assert len(load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])) == 1
        before = receipt.read_bytes()
    else:
        assert row["status"] == "technical_failed"
        assert not receipt.exists() and not (tmp_path / "dataset").exists()
        assert terminal["pending"] is not None
    requests.clear()
    assert cli.main(args) == 0
    last, = requests
    assert last["messages"][0]["content"].startswith(RUBRIC_CHECK_PROMPT if measure else AUDIT_B4_SESSION)
    if measure:
        assert receipt.read_bytes() == before
        assert read_json(tmp_path / "turn1/p1/run.json")["run_status"] == "completed"
    assert len(load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])) == 1
