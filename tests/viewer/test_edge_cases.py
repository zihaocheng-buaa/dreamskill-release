"""Regression tests for Round 2 review edge cases: null JSON, duplicate scores, corrupted snapshots, symlinks, IPv6."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from tests.viewer.helpers import make_dreamskill_v3_run, make_minimal_dataset, make_v3_run, write_json
from viewer.models import ViewerError
from viewer.paths import PathGuard, classify_directory, discover_presets
from viewer.projection import build_session_timeline, project_session_state
from viewer.run_loader import list_run_session_statuses, open_run
from viewer.server import ViewerState, create_server, is_loopback_host


def test_null_json_report_summary_and_duplicate_score_files_rejected(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    null_report = make_v3_run(tmp_path / "null_report", ds_dir, level=1)
    (null_report / "report").mkdir(parents=True)
    (null_report / "report/report.json").write_text("null", encoding="utf-8")
    with pytest.raises(ViewerError) as rep_exc:
        open_run(guard, null_report)
    assert rep_exc.value.code == "corrupted_artifact"

    null_method = make_v3_run(tmp_path / "null_method", ds_dir, level=1)
    (null_method / "method").mkdir(parents=True)
    (null_method / "method/summary.json").write_text("null", encoding="utf-8")
    with pytest.raises(ViewerError) as m_exc:
        open_run(guard, null_method)
    assert m_exc.value.code == "corrupted_artifact"

    dup_scores = make_v3_run(tmp_path / "dup_scores", ds_dir, level=1)
    score_doc = {
        "user_id": "u_demo",
        "session_id": "u_L01",
        "phase": "learning",
        "session_kind": "teach_or_evolve",
        "turns": 2,
        "max_turns": 3,
        "stop_reason": "user_stopped",
        "outcome": "passed",
        "turn1_score_status": "scored",
        "final_score_status": "scored",
        "turn1_passed_items": 1,
        "turn1_applicable_items": 1,
        "turn1_all_passed": True,
        "penalized_turns": 2,
        "rubric_items": [
            {"item_id": "task_1", "category": "task", "requirement": "R1", "source_session_ids": [], "applies_when": None},
        ],
        "grades": [{"item_id": "task_1", "reason": "OK", "status": "pass"}],
    }
    write_json(dup_scores / "report/scores/u_demo/a_u_L01.json", score_doc)
    write_json(dup_scores / "report/scores/u_demo/b_u_L01.json", {**score_doc, "outcome": "early_stop_fail"})
    with pytest.raises(ViewerError) as dup_exc:
        open_run(guard, dup_scores)
    assert dup_exc.value.code == "corrupted_artifact"
    assert "Duplicate score file" in dup_exc.value.message


def test_list_run_session_statuses_rejects_corrupted_session_record(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    run_dir = make_v3_run(tmp_path / "corrupt_sess", ds_dir, level=1)
    write_json(run_dir / "trajectories/u_demo/sessions/0000_u_L01.json", {"session_id": "u_L01"})
    guard = PathGuard([tmp_path])
    assert list_run_session_statuses(guard, run_dir, "u_demo") == {}


def test_corrupted_pre_learning_snapshot_surfaces_error_instead_of_unchanged(tmp_path: Path) -> None:
    _, run_dir, snap_before, _ = make_dreamskill_v3_run(tmp_path, run_name="corrupt_before_snap")
    snap_file = run_dir / f"method/users/u_demo/state/libraries/personal/snapshots/{snap_before}.json"
    snap_file.write_text("{corrupt", encoding="utf-8")

    guard = PathGuard([tmp_path])
    loaded = open_run(guard, run_dir)
    tl = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r_cb")
    st_end = project_session_state(loaded, "u_demo", "u_L01", cursor=len(tl.events) - 1, run_id="r_cb", guard=guard)
    lu = st_end.pa_workspace.learning_update
    assert lu is not None
    assert lu.get("artifact_status") == "corrupted"
    assert lu.get("diff_unavailable") is True
    assert snap_before in str(lu.get("artifact_error", ""))


def test_symlinked_datasets_index_and_tool_envs_stay_within_bounds(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    workspace = repo / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir(parents=True)
    outside.mkdir()

    outside_index = outside / "index.md"
    outside_index.write_text("## Level 2\n| `ds_sym` | 1 | 2 | 1 | - | leaked |\n", encoding="utf-8")
    (workspace / "DATASETS_INDEX.md").symlink_to(outside_index)

    ds_dir = make_minimal_dataset(workspace / "ds_sym", level=1)
    outside_envs = outside / "tool_envs"
    outside_envs.mkdir()
    (ds_dir / "private/tool_envs").symlink_to(outside_envs)

    guard = PathGuard([workspace])
    kind, detail = classify_directory(ds_dir, guard=guard)
    assert kind == "dataset"
    assert "L3 tools" not in detail

    presets = discover_presets(repo, guard)
    assert len(presets.datasets) == 1
    assert presets.datasets[0].level is None
    assert presets.datasets[0].has_tool_envs is False


def test_ipv6_loopback_server_binds_cleanly(tmp_path: Path) -> None:
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("10.0.0.1") is False

    if not socket.has_ipv6:
        pytest.skip("IPv6 unavailable")
    workspace = tmp_path / "workspace"
    ds_dir = make_minimal_dataset(workspace / "ds", level=1)
    guard = PathGuard([workspace])
    state = ViewerState(repo_root=tmp_path, guard=guard, default_dataset=ds_dir)
    try:
        server = create_server(state, host="::1", port=0)
    except OSError:
        pytest.skip("IPv6 loopback bind unavailable in environment")
    try:
        assert server.address_family == socket.AF_INET6
        sock_host, sock_port = server.socket.getsockname()[:2]
        assert sock_host == "::1"
        assert sock_port > 0
    finally:
        server.server_close()
