import json
from pathlib import Path

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.tests import l1_blueprint_replay as replay
from benchmark.tests.l1_blueprint_fixtures import calibrated_gateway, synthesis_response
from benchmark.tests.l1_blueprint_replay import gateway
from eval.dataset import load_selected_dataset
from eval.prompts import RUBRIC_CHECK_PROMPT


def snapshot(root):
    return {p: p.read_bytes() for folder in ("personas/1", "dataset") for p in (root / folder).rglob("*.json")}


def test_full_run_stops_at_static_approval_then_publishes_without_answers(tmp_path, calibrated_gateway, monkeypatch):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main([*args, "--stop-after", "b4_static"]) == 0
    row, = read_json(tmp_path / "batch_summary.json")["completed"]
    draft = Path(row["checkpoint_dir"]) / "sessions"
    approved = {p.name: p.read_bytes() for p in draft.glob("*.json")}
    assert len(list(draft.glob("*_audit.json"))) == 4
    assert not (tmp_path / "dataset").exists()
    requests.clear()
    assert cli.main(args) == 0 and not requests
    live = tmp_path / "personas/1"
    assert approved == {p.name: p.read_bytes() for p in (live / "sessions").glob("*.json")}
    assert not (live / "empirical").exists() and not (tmp_path / "turn1").exists()
    assert "verify_turn1" not in read_json(live / "verified_publish.json")["result"]
    bundle, = load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])
    assert len(bundle.public.all_sessions()) == 4
    before = snapshot(tmp_path)
    assert cli.main(args) == 0 and not requests and before == snapshot(tmp_path)


@pytest.mark.parametrize("task,personal", [("pass", "pass"), ("fail", "pass"), ("pass", "fail"), ("fail", "fail")])
def test_turn1_never_changes_published_sessions_even_on_all_hits_or_misses(
    tmp_path, calibrated_gateway, monkeypatch, task, personal,
):
    base, _, requests, _ = calibrated_gateway
    args = [*base, "--personas", "1"]
    assert cli.main(args) == 0
    before = snapshot(tmp_path)
    requests.clear()

    def observe(prompt, text):
        assert (tmp_path / "personas/1/verified_publish.json").is_file()
        if prompt.startswith(NOSKILL_TURN1_SYSTEM_PROMPT):
            return "A frozen first reply."
        assert prompt.startswith(RUBRIC_CHECK_PROMPT)
        payload = json.loads(text)
        assert payload["messages"][-1]["content"] == "A frozen first reply."
        return dict(item_checks=[
            dict(item_id=item["item_id"], reason="Observed reply.",
                 status=task if item["category"] == "task" else personal)
            for item in payload["rubric"]
        ])

    monkeypatch.setattr(replay, "_response", observe)
    args.extend(["--verify-turn1", "--verify-model", "blind", "--verify-judge-model", "judge"])
    assert cli.main(args) == 0
    assert len(requests) == 8 and before == snapshot(tmp_path)
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "published" and row["resumed"]
    report, = row["verify_turn1"]
    assert report == read_json(tmp_path / "turn1/p1/turn1_summary.json")
    assert report["scores"]["task"]["overall"]["rate"] == float(task == "pass")
    assert report["scores"]["personalization"]["overall"]["rate"] == float(personal == "pass")
    assert report["sessions"] == 4 and not (tmp_path / "personas/1/empirical").exists()
    requests.clear()
    assert cli.main(args) == 0 and not requests
    assert cli.main([*args, "--verify-judge-effort", "xhigh"]) == 0
    assert len(requests) == 4 and all(p["model"] == "judge" for p in requests)
    requests.clear()
    assert cli.main([*args, "--verify-model", "another"]) == 0
    assert len(requests) == 4 and all(p["model"] == "another" for p in requests)
    assert snapshot(tmp_path) == before


def test_static_revisions_still_run_before_optional_blind_measurement(tmp_path, calibrated_gateway, monkeypatch):
    base, _, requests, _ = calibrated_gateway
    changes = []

    def respond(prompt, text):
        if prompt.startswith(AUDIT_B4_SESSION) and "plant learning update 1" in text and not changes:
            return dict(decision="revise", findings=[dict(target="initial_prompt", evidence="Unclear deliverable.",
                                                         change="Ask for the finished draft.")])
        if prompt.startswith(EDIT_B4_SESSION):
            edit = json.loads(text.split("\n", 1)[1])
            record = edit["record"]
            record["prompt"]["initial_prompt"] += " Please send the complete draft."
            changes.append(record)
            return dict(record=record, summary="Specified the deliverable.")
        if prompt.startswith(RUBRIC_CHECK_PROMPT):
            assert (tmp_path / "personas/1/verified_publish.json").is_file()
        return synthesis_response(prompt, text)

    monkeypatch.setattr(replay, "_response", respond)
    assert cli.main([*base, "--personas", "1", "--verify-turn1"]) == 0
    assert len(changes) == 1
    state = read_json(tmp_path / "personas/1/sessions/L01_audit.json")
    assert state["edits_used"] == 1 and state["rounds"][-1]["verdict"]["decision"] == "pass"
    assert state["rounds"][-1]["candidate"] == changes[0]
    bundle, = load_selected_dataset(tmp_path / "dataset", level=1, user_ids=["p1"])
    opening = bundle.public.learning_sessions[0].initial_prompt
    assert opening == changes[0]["prompt"]["initial_prompt"]
    assert sum(r["messages"][1]["content"] == opening for r in requests) == 1


@pytest.mark.parametrize("checkpoint,field,value,message", [
    ("sessions/L01_audit", "status", "failed", "B4 audit is stale"),
    ("sessions/T01", "prompt_input", "obsolete", "stale session checkpoint"),
    ("sessions/T01_audit", "pending", {}, "B4 audit is stale"),
    ("sessions/L02_audit", "subject_id", "L01", "B4 audit is stale"),
    ("b3_learning", "learning_sessions", [], "stale B3 learning timeline"),
    ("blueprint", "learning_sessions", [], "blueprint does not match"),
])
def test_recheck_before_install_rejects_unapproved_versions(
    tmp_path, calibrated_gateway, monkeypatch, checkpoint, field, value, message,
):
    base, _, requests, _ = calibrated_gateway
    publish = cli.publish_verified

    def invalidate(candidate, *args):
        path = candidate / f"{checkpoint}.json"
        write_json(path, dict(read_json(path), **{field: value}))
        return publish(candidate, *args)

    monkeypatch.setattr(cli, "publish_verified", invalidate)
    with pytest.raises(ValueError, match=message):
        cli.main([*base, "--personas", "1"])
    assert requests and not (tmp_path / "dataset").exists()
    assert not (tmp_path / "personas/1/verified_publish.json").exists()
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "technical_failed" and (Path(row["checkpoint_dir"]) / f"{checkpoint}.json").is_file()
