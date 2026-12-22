"""Run L3 with a real Slack sandbox and deterministic responses at the model boundary."""

import json
import os

import pytest

from benchmark.data import read_json, write_json
from benchmark.l3_synthesis.blueprint import __main__ as cli
from benchmark.l3_synthesis.blueprint import b4_gates
from eval.dataset import load_selected_dataset


def notices():
    learning, terminal = [], []
    replies = {}
    for i, topic in enumerate(["Phone", "Badge", "Ticket", "Display", "Wi-Fi"], 1):
        sid = f"L{i:02}" if i < 5 else "T01"
        body = f"{topic} maintenance on May {16 + 2 * (i - 1)}, 2024 from 18:00 to 19:00."
        goal = f"Send Theo a Slack notice for {body}"
        slots = [dict(index=1, state="introduce" if i == 1 else "reuse")]
        if i > 1:
            slots.append(dict(index=2, state="introduce" if i == 2 else "reuse"))
        rows = learning if i < 5 else terminal
        rows.append(dict(public_goal=goal, sandbox_setup=f"Theo is on the {topic} maintenance team.", dimensions=slots))
        replies[sid, "opening"] = dict(initial_prompt=goal, task_goal=goal, on_demand_facts=[])
        lookup = dict(turn=1, name="get_channels", arguments={})
        direct = dict(turn=1, name="send_direct_message", arguments=dict(recipient="Theo", body=body))
        channel = dict(turn=1, name="send_channel_message", arguments=dict(channel="ops-desk", body=body))
        url = "https://status.bluesparrowtech.com/ops"
        state = dict(web=dict(web_content={url: "Scheduled work"}, web_requests=[]))
        preferred = [lookup, direct]
        prefs = [dict(dimension_id="W4_1", requirement="Deliver the notice by direct message to Theo.",
                      applies_when=None, teaching_note=f"Message Theo privately about {topic}." if i < 5 else None)]
        if i > 1:
            preferred.extend([dict(turn=1, name="get_webpage", arguments=dict(url=url)),
                              dict(turn=1, name="post_webpage", arguments=dict(url=url, content=body))])
            prefs.append(dict(dimension_id="W4_2", requirement="Add the notice to the maintenance page.",
                              applies_when=None, teaching_note=f"Put {topic} on the status page." if i < 5 else None))
        replies[sid, "sandbox"] = dict(
            state_overrides=state, preferred_tool_calls=preferred, alternative_tool_calls=[lookup, channel],
            remediation_tool_calls=None,
            rubric=dict(task_items=[dict(requirement=goal, applies_when=None)], personalization_items=prefs),
        )
    return dict(learning=dict(sessions=learning), terminal=dict(sessions=terminal)), replies


@pytest.fixture
def published(tmp_path, monkeypatch):
    uid = "ad_maya_ops"
    seed = cli.discover_l3_personas(backend="agentdojo")[uid]
    seed["workflows"] = [wf for wf in seed["workflows"] if wf["workflow_id"] == "W4"]
    monkeypatch.setattr(cli, "discover_l3_personas", lambda **kwargs: {uid: seed})
    drafts, replies = notices()
    requests = []

    async def answer(self, label, messages, **kwargs):
        requests.append(label)
        tag = label.split("-")
        if "audit" in tag:
            return json.dumps(dict(decision="pass", findings=[]))
        if tag[0] == "b3":
            return json.dumps(drafts[tag[2]])
        return json.dumps(replies[tag[1], tag[2]])

    monkeypatch.setattr(cli.Client, "ask_messages", answer)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    dataset = tmp_path / "out"
    args = [
        "--personas", uid, "--run-dir", str(tmp_path), "--dataset-dir", str(dataset), "--backend", "agentdojo",
        "--base-url", "http://localhost.invalid/v1", "--model", "local", "--env-file", str(tmp_path / "unused"),
        "--max-validation-retries", "0",
    ]
    assert cli.main([*args, "--sessions", "L01"]) == 0
    partial, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert partial["expanded_sessions"] == ["L01"] and not dataset.exists()
    requests.clear()
    assert cli.main(args) == 0
    assert requests and all(label.startswith("b4-") and "L01" not in label for label in requests)
    user, = load_selected_dataset(dataset, level=3, verify_tool_backends=True)
    assert len(user.public.learning_sessions) == 4 and len(user.public.terminal_sessions) == 1
    live = tmp_path / "personas" / uid
    receipt = read_json(live / "verified_publish.json")
    assert len(receipt["dataset"]) == 4
    files = [dataset / name for name in receipt["dataset"]]
    before = [path.read_bytes() for path in files]
    requests.clear()
    assert cli.main(args) == 0
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["resumed"] and row["status"] == "published" and not requests
    return args, uid, requests, live, receipt, files, before, replies


def test_l3_diagnostic_failure_preserves_publication_and_clears_previous_scores(tmp_path, monkeypatch, published):
    args, uid, requests, live, receipt, files, before, _ = published
    report = tmp_path / "noskill" / uid / "noskill_report.json"
    write_json(report, {"previous": True})

    async def unavailable(*args, **kwargs):
        raise RuntimeError("simulator unavailable")

    monkeypatch.setattr(b4_gates, "run_noskill_diagnostics", unavailable)
    with pytest.raises(RuntimeError, match="simulator unavailable"):
        cli.main([*args, "--verify-noskill"])
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    assert row["status"] == "published" and row["verify_noskill_error"] == "simulator unavailable"
    assert not report.exists()
    assert not requests and read_json(live / "verified_publish.json") == receipt
    assert [path.read_bytes() for path in files] == before


def test_l3_receipt_failure_restores_all_four_files_then_reuses_reviewed_candidate(monkeypatch, published):
    args, uid, requests, live, receipt, files, before, replies = published
    replies["L01", "opening"]["initial_prompt"] += " Thank you!"
    replies["L01", "sandbox"]["state_overrides"]["web"]["web_content"]["https://status.bluesparrowtech.com/ops"] = "Updated"
    args[args.index("local")] = "different-model"
    replace = os.replace
    receipt_path = live / "verified_publish.json"

    def fail_at_receipt(source, target):
        if target == receipt_path:
            assert "Updated" in next(p for p in files if "tool_envs" in p.parts).read_text()
            raise OSError("receipt write failed")
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_at_receipt)
        with pytest.raises(OSError, match="receipt write failed"):
            cli.main(args)
    assert read_json(receipt_path) == receipt and [p.read_bytes() for p in files] == before
    requests.clear()
    assert cli.main(args) == 0 and not requests
    assert read_json(receipt_path) != receipt and not (live / ".install_backup").exists()
    assert "Updated" in next(p for p in files if "tool_envs" in p.parts).read_text()
