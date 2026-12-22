import asyncio
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint.pipeline import run_blueprint
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway, workflows
from benchmark.tests.l1_blueprint_replay import gateway
from eval.dataset import load_selected_dataset


def test_multiple_reuse_occurrences_resume_from_approved_review(tmp_path):
    raw, client = workflows(tmp_path, 2)
    original = client.responses[WORKFLOW_TIMELINE]

    def extended(label, md):
        plan = original(label, md)
        if "W1" in label:
            last = plan["sessions"][-1]
            plan["sessions"].append(dict(last, query="Summarize a new set of findings."))
        return plan

    client.responses[WORKFLOW_TIMELINE] = extended
    approved = asyncio.run(run_blueprint(client, raw))
    assert len(approved["dimension_ledger"]["W1_1"]["reused_in"]) == 3
    client.calls.clear()
    assert asyncio.run(run_blueprint(client, raw)) == approved
    assert not client.calls
    assert all(set(d) == {"dimension_id", "index", "state", "source_session_ids"}
               for s in approved["learning_sessions"] + approved["terminal_sessions"] for d in s["dimensions"])


@pytest.mark.parametrize("change", ["model", "effort", "raw", "prompt"])
def test_verified_publish_binds_current_source_and_settings(tmp_path, calibrated_gateway, change):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main(args) == 0
    receipt = tmp_path / "personas/1/verified_publish.json"
    before = read_json(receipt)
    if change == "raw":
        path = tmp_path / "raw_data_example_persona1.json"
        raw = read_json(path)
        raw["1"]["conversations"]["work"][0]["conversations"][0]["content"] += " Include details."
        write_json(path, raw)
    elif change == "prompt":
        before["inputs"]["prompt_digests"]["b4_prompts.py"] = "obsolete"
        write_json(receipt, before)
    else:
        args.extend(["--model", "revised"] if change == "model" else ["--reasoning-effort", "xhigh"])
    requests.clear()
    assert cli.main(args) == 0
    assert requests and read_json(receipt)["inputs"] != before["inputs"]
    assert read_json(tmp_path / "batch_summary.json")["personas"][0]["api_usage"]["total_calls"] == len(requests)


@pytest.mark.parametrize("change", ["missing", "different"])
def test_dataset_digest_mismatch_reinstalls_from_approved_checkpoints(tmp_path, calibrated_gateway, change):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main(args) == 0
    path = tmp_path / "dataset/private/rubrics/p1.json"
    published = path.read_bytes()
    if change == "missing":
        path.unlink()
    else:
        data = read_json(path)
        data["rubrics"][0]["rubric_items"][0]["requirement"] = "A different task."
        write_json(path, data)
    requests.clear()
    assert cli.main(args) == 0
    assert not requests and path.read_bytes() == published
    assert len(load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])) == 1


def test_invalid_judge_scores_keep_publication_and_reuse_original_reply(tmp_path, calibrated_gateway, monkeypatch):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1", "--verify-turn1", "--max-validation-retries", "2"]
    ask = Client.ask_messages
    attempts = []

    async def invalid(client, label, messages, **kwargs):
        if label.startswith("noskill-t1-T01-grade"):
            attempts.append(label)
            return '{"item_checks":[]}'
        return await ask(client, label, messages, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Client, "ask_messages", invalid)
        with pytest.raises(UnverifiedAudit, match="item_checks order mismatch"):
            cli.main(args)
    assert attempts == [f"noskill-t1-T01-grade-a{n}" for n in (1, 2, 3)]
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "published" and not row["verify_turn1"]
    assert "item_checks order mismatch" in row["verify_turn1_error"]
    draft = Path(row["checkpoint_dir"])
    assert read_json(draft / "b3_W1_audit.json")["status"] == "passed"
    assert len(load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])) == 1
    receipt = (draft / "verified_publish.json").read_bytes()
    cached, = (tmp_path / "turn1/p1/cache/p1_T01").glob("zero_memory-*.json")
    reply = read_json(cached)["reply"]
    requests.clear()
    assert cli.main(args) == 0
    assert requests[0]["messages"][1]["content"].find(reply) >= 0
    assert read_json(cached)["reply"] == reply and (draft / "verified_publish.json").read_bytes() == receipt
    assert read_json(tmp_path / "turn1/p1/run.json")["run_status"] == "completed"
