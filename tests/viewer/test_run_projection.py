"""Seam tests for strict eval-run-v3 loading, PA method adapters, and role-isolated projection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.viewer.helpers import (
    make_dreamskill_v3_run,
    make_minimal_dataset as _make_minimal_dataset,
    make_v3_run as _make_v3_run,
    write_json as _write_json,
)
from viewer.models import ViewerError
from viewer.paths import PathGuard
from viewer.projection import build_session_timeline, project_session_state
from viewer.run_loader import build_run_summary, open_run

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY_DIR = REPO_ROOT / "workspace/eval-online-rubric-replay-20261203"


def test_open_run_rejects_legacy_v1_v2_and_handles_running_and_missing_dataset(tmp_path: Path) -> None:
    guard = PathGuard([tmp_path])

    for bad_ver in ("eval-run-v1", "eval-run-v2"):
        legacy = tmp_path / bad_ver
        _write_json(legacy / "run.json", {"format_version": bad_ver, "run_status": "completed"})
        with pytest.raises(ViewerError) as exc:
            open_run(guard, legacy)
        assert exc.value.code == "unsupported_format_version"
        assert exc.value.status_code == 400

    ds_dir = _make_minimal_dataset(tmp_path / "ds", level=1)
    running_dir = _make_v3_run(tmp_path / "running_run", ds_dir, run_status="running", include_session=False)
    loaded_running = open_run(guard, running_dir)
    summary_running = build_run_summary(loaded_running, run_id="r_run")
    assert summary_running.run_status == "running"
    assert summary_running.users[0].sessions[0].status == "unexecuted"

    missing_ds_run = _make_v3_run(
        tmp_path / "partial_run",
        tmp_path / "nonexistent_ds",
        run_status="partial",
        include_session=True,
        include_incomplete=True,
    )
    loaded_missing = open_run(guard, missing_ds_run)
    summary_missing = build_run_summary(loaded_missing, run_id="r_part")
    assert summary_missing.dataset_bound is False
    assert summary_missing.dataset_warning is not None
    statuses = {s.session_id: s.status for s in summary_missing.users[0].sessions}
    assert statuses == {"u_L01": "completed", "u_L02": "incomplete", "u_T01": "unexecuted"}

    rebound = open_run(guard, missing_ds_run, dataset_path=ds_dir)
    assert rebound.dataset is not None
    assert rebound.dataset.path == ds_dir.resolve()


def test_fixed_acceptance_is_visible_only_at_the_user_reply(tmp_path: Path) -> None:
    guard = PathGuard([tmp_path])
    run = _make_v3_run(tmp_path / "run", _make_minimal_dataset(tmp_path / "ds", level=1))
    path = run / "trajectories/u_demo/sessions/0000_u_L01.json"
    session = json.loads(path.read_text())
    closing = "Thanks, that works for me."
    session["messages"][-1]["content"] = closing
    session["simulator_turns"][-1].update(reply_generation={"reply": closing}, reply_skipped=True)
    _write_json(path, session)
    loaded = open_run(guard, run)
    timeline = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r")
    reply = next(e for e in timeline.events if e.kind == "user_reply" and e.turn == 2)
    for index in (reply.index - 1, reply.index):
        state = project_session_state(loaded, "u_demo", "u_L01", cursor=index, run_id="r", guard=guard)
        panel = state.user_workspace.reply_generation
        assert panel.reply_skipped and panel.recorded_input is None and panel.reconstructed_input is None
        assert panel.recorded_reply == (closing if index == reply.index else None)
        assert (closing in state.pa_workspace.model_dump_json()) == (index == reply.index)


def test_pa_workspace_strict_isolation_and_dreamskill_snapshot_evolution(tmp_path: Path) -> None:
    _, run_dir, snap_before, snap_after = make_dreamskill_v3_run(tmp_path, run_name="ds_run")

    guard = PathGuard([tmp_path])
    loaded = open_run(guard, run_dir)
    timeline = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r_ds")
    kinds = [ev.kind for ev in timeline.events]
    assert "post_session_learn" in kinds
    learn_idx = kinds.index("post_session_learn")
    reply1_idx = next(ev.index for ev in timeline.events if ev.kind == "assistant_reply" and ev.turn == 1)

    forbidden_private_tokens = [
        "Old title",
        "Do not use old title.",
        "Quarter is Q4.",
        "Ask to move the summary to line one.",
        "Opens with a one-line conclusion.",
    ]

    for idx in range(len(timeline.events)):
        cur = project_session_state(loaded, "u_demo", "u_L01", cursor=idx, run_id="r_ds", guard=guard)
        pa_blob = json.dumps(cur.pa_workspace.model_dump(mode="json"), ensure_ascii=False)
        for secret in forbidden_private_tokens:
            assert secret not in pa_blob, f"Private token {secret!r} leaked into PA workspace at cursor {idx}"
        if idx == 0:
            assert "FIRST_DRAFT_BODY" not in pa_blob
            assert "SECOND_DRAFT_WITH_SUMMARY" not in pa_blob
            assert "use_run_id" not in cur.pa_workspace.method_state
            assert "selection" not in cur.pa_workspace.method_state
        if idx >= reply1_idx:
            assert cur.pa_workspace.method_state.get("artifact_status") is None
            assert cur.pa_workspace.method_state.get("use_run_id") == "use-001"
            assert cur.pa_workspace.method_state["selection"]["skills"][0]["skill_id"] == "base-writing"
        if idx < learn_idx:
            assert cur.pa_workspace.learning_update is None
            assert cur.pa_workspace.method_state.get("snapshot_id") == snap_before
            assert [s["skill_id"] for s in cur.pa_workspace.method_state.get("skills", [])] == ["base-writing"]
        else:
            assert cur.pa_workspace.learning_update is not None
            assert cur.pa_workspace.learning_update.get("artifact_status") is None
            assert cur.pa_workspace.learning_update["learn_run_id"] == "learn-001"
            assert cur.pa_workspace.learning_update["decisions"][0]["skill_topic"] == "status-summary"
            assert cur.pa_workspace.learning_update["published"] is True
            assert "status-summary" in cur.pa_workspace.learning_update["added_skills"]
            assert cur.pa_workspace.method_state.get("snapshot_id") == snap_after


@pytest.mark.skipif(not REPLAY_DIR.is_dir(), reason="real eval-online-rubric-replay-20261203 unavailable")
def test_real_l1_l2_l3_v3_replays_protocol_boundaries() -> None:
    guard = PathGuard([REPO_ROOT / "workspace", REPO_ROOT / "benchmark"])

    l1 = open_run(guard, REPLAY_DIR / "e2e_level1")
    l1_tl = build_session_timeline(l1, "478", "p478_L01", run_id="l1")
    assert len(l1_tl.events) >= 4
    l1_end = project_session_state(l1, "478", "p478_L01", cursor=len(l1_tl.events) - 1, run_id="l1", guard=guard)
    assert l1_end.user_workspace.scoring.available is True
    assert l1_end.user_workspace.scoring.judge_mode == "online_checks"

    l2 = open_run(guard, REPLAY_DIR / "clarify_level2")
    l2_tl = build_session_timeline(l2, "478", "p478_L01", run_id="l2")
    assert max(ev.turn for ev in l2_tl.events) == 4
    first_reply_idx = next(ev.index for ev in l2_tl.events if ev.kind == "user_reply")
    l2_state = project_session_state(l2, "478", "p478_L01", cursor=first_reply_idx, run_id="l2", guard=guard)
    rg_input = l2_state.user_workspace.reply_generation.reconstructed_input
    assert rg_input is not None
    assert set(rg_input.keys()) == {"raw_user_utterances", "prior_user_replies", "rubric_check"}
    rc_input = l2_state.user_workspace.rubric_check.reconstructed_input
    assert rc_input is not None
    assert "on_demand_facts" in rc_input

    l3 = open_run(guard, REPLAY_DIR / "agentdojo_level3")
    l3_tl = build_session_timeline(l3, "ad_emma_exec", "ad_emma_exec_L01", run_id="l3")
    tool_events = [ev for ev in l3_tl.events if ev.kind == "tool_call"]
    assert len(tool_events) == 4
    assert len({ev.call_id for ev in tool_events}) == 4

    t2_check = next(ev.index for ev in l3_tl.events if ev.kind == "rubric_check" and ev.turn == 2)
    l3_t2 = project_session_state(l3, "ad_emma_exec", "ad_emma_exec_L01", cursor=t2_check, run_id="l3", guard=guard)
    assert l3_t2.user_workspace.rubric_check.env_diff is None
    assert l3_t2.user_workspace.rubric_check.env_diff_note is not None
    assert "env_diff" not in json.dumps(l3_t2.pa_workspace.model_dump(mode="json"))

    l3_t0 = project_session_state(l3, "ad_emma_exec", "ad_emma_exec_L01", cursor=0, run_id="l3", guard=guard)
    assert len(l3_t0.conversation_messages) == 1
    assert len(l3_t0.conversation_tools) == 0
    assert l3_t0.user_workspace.scoring.available is False

    l3_end = project_session_state(l3, "ad_emma_exec", "ad_emma_exec_L01", cursor=len(l3_tl.events) - 1, run_id="l3", guard=guard)
    assert l3_end.user_workspace.rubric_check.env_diff is not None


def test_method_adapters_and_blocked_symlink_native_run_dir(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret_dir = outside / "secret_run"
    secret_dir.mkdir()
    _write_json(secret_dir / "respond.json", {"query": "SECRET_OUTSIDE_QUERY"})

    ds_dir = _make_minimal_dataset(allowed / "ds", level=1)
    guard = PathGuard([allowed])

    rag_run = allowed / "rag_run"
    resp_dir = rag_run / "method/users/u_demo/state/runs/memory-rag-respond-1"
    _write_json(
        resp_dir / "respond.json",
        {"query": "status note one", "retrieved_sessions": [{"session_id": "u_L01", "score": 4.2}]},
    )
    _make_v3_run(
        rag_run,
        ds_dir,
        level=1,
        system_name="memory_rag",
        run_status="partial",
        assistant_metadata={"native_run_dir": str(resp_dir)},
    )
    loaded_rag = open_run(guard, rag_run)
    st_rag = project_session_state(loaded_rag, "u_demo", "u_L01", cursor=1, run_id="rag", guard=guard)
    assert st_rag.pa_workspace.method_state["query"] == "status note one"
    assert st_rag.pa_workspace.method_state["retrieved_sessions"][0]["session_id"] == "u_L01"

    escaped_run = allowed / "escaped_run"
    sym_dir = escaped_run / "method/users/u_demo/state/runs/escape"
    sym_dir.parent.mkdir(parents=True, exist_ok=True)
    sym_dir.symlink_to(secret_dir)
    _make_v3_run(
        escaped_run,
        ds_dir,
        level=1,
        system_name="memory_rag",
        run_status="partial",
        assistant_metadata={"native_run_dir": str(sym_dir)},
    )
    loaded_esc = open_run(guard, escaped_run)
    st_esc = project_session_state(loaded_esc, "u_demo", "u_L01", cursor=1, run_id="esc", guard=guard)
    assert st_esc.pa_workspace.method_state.get("artifact_status") == "blocked_or_missing"
    assert "SECRET_OUTSIDE_QUERY" not in json.dumps(st_esc.pa_workspace.model_dump(mode="json"))

    ns_run = allowed / "ns_run"
    _make_v3_run(ns_run, ds_dir, level=1, system_name="noskill_full_history", run_status="partial")
    loaded_ns = open_run(guard, ns_run)
    st_ns = project_session_state(loaded_ns, "u_demo", "u_T01", cursor=0, run_id="ns", guard=guard)
    assert st_ns.pa_workspace.method_state["prior_session_count"] == 1
    assert st_ns.pa_workspace.method_state["prior_session_ids"] == ["u_L01"]
