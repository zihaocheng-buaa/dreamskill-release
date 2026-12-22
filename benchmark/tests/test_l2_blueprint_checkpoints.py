from copy import deepcopy
from pathlib import Path

import pytest
from eval.dataset import load_selected_dataset

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b1_domains import b1_prompt_digest
from benchmark.l1_synthesis.blueprint.b3_audit_history import audit_digest
from benchmark.l1_synthesis.blueprint.b4_audit import b4_audit_prompt_digest
from benchmark.l1_synthesis.blueprint.b4_publish import verified_result
from benchmark.l2_synthesis.blueprint import b4_prompts, prompts
from benchmark.tests.l2_blueprint_fixtures import L2Gateway, command, run_cli, serve, small_source, synthesis_args


@pytest.mark.parametrize(("sid", "damage", "message"), [
    ("L01", "prompt", "task_goal"),
    ("T01", "rubric", "empty requirement"),
    ("L02", "reuse", "teaching_note"),
])
def test_invalid_session_cannot_be_published_under_old_passing_audit(tmp_path, sid, damage, message):
    gate = L2Gateway()
    with serve(gate) as url:
        row = run_cli(tmp_path, url, extra=("--stop-after", "b4_static"))
        directory = Path(row["checkpoint_dir"]) / "sessions"
        full, audit = directory / f"{sid}.json", directory / f"{sid}_audit.json"
        original, receipt = read_json(full), read_json(audit)
        assert receipt["status"] == "passed" and receipt["category"] == "b4_static"
        assert receipt["rounds"][-1]["candidate"] == {k: original[k] for k in ("session_id", "prompt", "rubric")}
        broken = deepcopy(original)
        if damage == "prompt":
            broken["prompt"]["task_goal"] = ""
        elif damage == "rubric":
            broken["rubric"]["personalization_items"][0]["requirement"] = ""
        else:
            broken["rubric"]["teaching_notes"] = []
        write_json(full, broken)
        gate.requests.clear()
        failure = run_cli(tmp_path, url, expect_failure=True)
        assert failure["status"] == "technical_failed" and message in failure["error"]
        assert not (tmp_path / "dataset/public/p7.json").exists()
        assert not (tmp_path / "personas/7/verified_publish.json").exists()
        assert read_json(audit) == receipt
        write_json(full, original)
        assert run_cli(tmp_path, url)["status"] == "published" and not gate.requests


def test_partial_static_review_and_two_preference_publication(tmp_path):
    gate = L2Gateway(count=2)
    with serve(gate) as url:
        selected = run_cli(tmp_path, url, extra=("--sessions", "L01", "p7_T01"))
        assert selected["status"] == "completed" and selected["expanded_sessions"] == ["L01", "T01"]
        directory = Path(selected["checkpoint_dir"]) / "sessions"
        assert {p.name for p in directory.glob("*_audit.json")} == {"L01_audit.json", "T01_audit.json"}
        approved = read_json(directory / "L01.json")
        standalone = directory / "L01_prompt.json"
        write_json(standalone, dict(read_json(standalone), task_goal=""))
        gate.requests.clear()
        complete = run_cli(tmp_path, url, extra=("--stop-after", "b4_static"))
        assert complete["expanded_sessions"] == ["L01", "L02", "L03", "T01", "T02"]
        assert read_json(directory / "L01.json") == approved
        systems = [r["messages"][0]["content"] for r in gate.requests]
        assert sum(s.startswith(b4_prompts.L2_AUDIT_B4_SESSION) for s in systems) == 3
        assert len(systems) == 9 and not (tmp_path / "dataset/public/p7.json").exists()
        gate.requests.clear()
        result = run_cli(tmp_path, url)
        assert result["status"] == "published" and result["dimensions"] == 2
        assert result["api_usage"]["total_calls"] == 0 and not gate.requests
    live = Path(result["checkpoint_dir"])
    with pytest.raises(ValueError, match="separate run directory"):
        verified_result(live, tmp_path / "dataset", 7, {})
    for name, key, digest in (
        ("b1_workflows.json", "prompt_digest", b1_prompt_digest),
        ("b3_W1_audit.json", "audit_prompt_digest", audit_digest),
        ("sessions/L02_audit.json", "audit_prompt_digest", b4_audit_prompt_digest),
    ):
        assert read_json(live / name)[key] == digest(level=2)
        assert digest() == digest(level=1) != digest(level=2)
    user, = load_selected_dataset(tmp_path / "dataset", level=2)
    for session in user.public.all_sessions():
        assert "Private decision" not in session.initial_prompt
        assert "Private decision" not in str(user.rubrics[session.session_id].active_facts)
    for sid in ("p7_L02", "p7_L03"):
        p1, p2 = user.rubrics[sid].rubric_items[1:]
        assert (p1.teaching_note, p2.teaching_note) == ("Move the booking to East Gallery.", "Put the quote in the subject line.")
    for sid in ("p7_T01", "p7_T02"):
        p1, p2 = user.rubrics[sid].rubric_items[1:]
        assert p1.source_session_ids == ["p7_L01", "p7_L02", "p7_L03"]
        assert p2.source_session_ids == ["p7_L02", "p7_L03"]
        assert p1.teaching_note is p2.teaching_note is None


@pytest.mark.parametrize("selected", [False, True])
def test_b3_learning_draft_reuses_only_actual_material_input(tmp_path, selected):
    uid, source = "venue", tmp_path / "source"
    path = source / f"{uid}.json"
    sample = small_source(uid)
    write_json(path, sample)
    gate = L2Gateway()
    args = synthesis_args(source, tmp_path, uid) + ["--stop-after", "b3_learning"]
    if selected:
        args += ["--workflows", "W1"]
    with serve(gate) as url:
        def draft():
            gate.requests.clear()
            command(args, url)
            row, = read_json(tmp_path / "batch_summary.json")["personas"]
            assert row["status"] == "completed"
            return Path(row["checkpoint_dir"])

        first = draft()
        assert (first / "b3_W1.json").exists()
        assert draft() == first and not gate.requests
        fresh = "Two fresh lease offers are available."
        sample["episodes"][0]["materials"][0] = fresh
        write_json(path, sample)
        second = draft()
        assert second != first and (second / "b3_W1.json").exists()
        timeline, = [r["messages"][1]["content"] for r in gate.requests
                     if r["messages"][0]["content"].startswith(prompts.WORKFLOW_TIMELINE)]
        assert fresh in timeline and "Record 1" not in timeline
        assert draft() == second and not gate.requests


def test_changed_materials_and_interrupted_static_review_leave_previous_publication_intact(tmp_path):
    class Gateway(L2Gateway):
        interrupt = False

        def response(self, payload):
            system, request = (m["content"] for m in payload["messages"])
            if self.interrupt and system.startswith(b4_prompts.L2_AUDIT_B4_SESSION) and "Library selection" in request:
                return None
            return super().response(payload)

    uid, source = "pilot", tmp_path / "source"
    path, live = source / f"{uid}.json", tmp_path / "personas" / uid
    sample = small_source(uid)
    write_json(path, sample)
    gate = Gateway()
    args = synthesis_args(source, tmp_path, uid)
    with serve(gate) as url:
        command(args, url)
        receipt = read_json(live / "verified_publish.json")
        inputs = receipt["inputs"]
        assert inputs["level"] == 2
        assert {"l2/b2_prompts.py", "l2/prompts.py", "l2/b4_prompts.py"} <= inputs["prompt_digests"].keys()
        files = [*(live / p for p in receipt["checkpoints"]), *(tmp_path / "dataset" / p for p in receipt["dataset"])]
        before = [p.read_bytes() for p in files]
        fresh = "Two fresh lease offers are available."
        sample["episodes"][0]["materials"][0] = fresh
        write_json(path, sample)
        gate.requests.clear()
        gate.interrupt = True
        command(args, url, expect_failure=True)
        failure, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert failure["status"] == "technical_failed"
        for prompt in (prompts.WORKFLOW_TIMELINE, prompts.WORKFLOW_TERMINAL):
            text, = [r["messages"][1]["content"] for r in gate.requests if r["messages"][0]["content"].startswith(prompt)]
            assert fresh in text and "Record 1" not in text
        assert read_json(live / "verified_publish.json") == receipt and [p.read_bytes() for p in files] == before
        gate.requests.clear()
        gate.interrupt = False
        command(args, url)
        request, = gate.requests
        assert request["messages"][0]["content"].startswith(b4_prompts.L2_AUDIT_B4_SESSION)
        assert "Library selection" in request["messages"][1]["content"]
        current = read_json(live / "verified_publish.json")["inputs"]
        assert current["raw_persona_digest"] != inputs["raw_persona_digest"]
        assert current["prompt_digests"] == inputs["prompt_digests"]
        assert read_json(live / "b1_workflows.json")["materials_by_ref"]["ep_1"] == [fresh]
