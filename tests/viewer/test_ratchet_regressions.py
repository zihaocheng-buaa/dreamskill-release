"""Deterministic regression tests covering strict validation, symlink bounds, cursor isolation, and UI edge cases."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.viewer.helpers import make_minimal_dataset, make_v3_run, write_json
from viewer.dataset_loader import open_dataset
from viewer.models import ViewerError
from viewer.paths import PathGuard, discover_presets, list_directory
from viewer.projection import build_session_timeline, project_session_state
from viewer.run_loader import build_run_summary, open_run
from viewer.server import ViewerState, create_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_duplicate_key_and_nan_run_json_rejected_in_discovery_and_listing(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    dup_run = workspace / "dup_run"
    dup_run.mkdir(parents=True)
    (dup_run / "run.json").write_text(
        '{"format_version": "eval-run-v3", "format_version": "eval-run-v3", "run_status": "completed"}',
        encoding="utf-8",
    )
    nan_run = workspace / "nan_run"
    nan_run.mkdir(parents=True)
    (nan_run / "run.json").write_text(
        '{"format_version": "eval-run-v3", "level": NaN, "run_status": "completed"}',
        encoding="utf-8",
    )

    guard = PathGuard([workspace])
    listing = list_directory(guard, workspace)
    by_name = {entry.name: entry for entry in listing.entries}
    assert by_name["dup_run"].kind == "unsupported-run"
    assert by_name["nan_run"].kind == "unsupported-run"

    presets = discover_presets(tmp_path, guard)
    assert presets.runs == []


def test_nested_symlink_escape_in_dataset_and_run_blocked(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    ds_dir = make_minimal_dataset(allowed / "ds_escape", level=1)
    outside_rubrics = outside / "rubrics"
    shutil.move(str(ds_dir / "private/rubrics"), str(outside_rubrics))
    (ds_dir / "private/rubrics").symlink_to(outside_rubrics)

    guard = PathGuard([allowed])
    with pytest.raises(ViewerError) as ds_exc:
        open_dataset(guard, ds_dir)
    assert ds_exc.value.status_code == 403
    assert ds_exc.value.code == "path_out_of_bounds"

    clean_ds = make_minimal_dataset(allowed / "ds_clean", level=1)
    run_dir = make_v3_run(allowed / "run_escape", clean_ds, level=1)
    outside_manifest = outside / "run.json"
    shutil.move(str(run_dir / "run.json"), str(outside_manifest))
    (run_dir / "run.json").symlink_to(outside_manifest)

    with pytest.raises(ViewerError) as run_exc:
        open_run(guard, run_dir)
    assert run_exc.value.status_code == 403
    assert run_exc.value.code == "path_out_of_bounds"

    presets = discover_presets(tmp_path, guard)
    assert all(Path(r.path) != run_dir.resolve() for r in presets.runs)


def test_corrupted_report_score_and_method_artifacts_never_silently_degrade(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    bad_report_run = make_v3_run(tmp_path / "bad_report", ds_dir, level=1, run_status="partial")
    (bad_report_run / "report").mkdir(parents=True)
    (bad_report_run / "report/report.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ViewerError) as rep_exc:
        open_run(guard, bad_report_run)
    assert rep_exc.value.code == "corrupted_artifact"

    bad_score_run = make_v3_run(tmp_path / "bad_score", ds_dir, level=1, run_status="partial")
    write_json(bad_score_run / "report/scores/u_demo/u_L01.json", {"broken": True})
    with pytest.raises(ViewerError) as sc_exc:
        open_run(guard, bad_score_run)
    assert sc_exc.value.code == "corrupted_artifact"

    bad_method_run = tmp_path / "bad_method"
    resp_dir = bad_method_run / "method/users/u_demo/state/runs/turn1"
    resp_dir.mkdir(parents=True)
    (resp_dir / "respond.json").write_text("{corrupt", encoding="utf-8")
    learn_dir = bad_method_run / "method/users/u_demo/state/runs/learn1"
    learn_dir.mkdir(parents=True)
    (learn_dir / "learn.json").write_text("{corrupt", encoding="utf-8")
    make_v3_run(
        bad_method_run,
        ds_dir,
        level=1,
        system_name="autoskill",
        run_status="partial",
        assistant_metadata={"native_run_dir": str(resp_dir)},
    )
    write_json(
        bad_method_run / "method/users/u_demo/trajectory.json",
        {
            "learning_records": [
                {
                    "session_id": "u_L01",
                    "status": "completed",
                    "published": False,
                    "native_run_dir": str(learn_dir),
                }
            ]
        },
    )
    loaded = open_run(guard, bad_method_run)
    tl = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r_bad_m")
    st_end = project_session_state(loaded, "u_demo", "u_L01", cursor=len(tl.events) - 1, run_id="r_bad_m", guard=guard)
    assert st_end.pa_workspace.method_state["artifact_status"] == "corrupted"
    assert "respond.json" in st_end.pa_workspace.method_state["artifact_error"]
    assert st_end.pa_workspace.learning_update is not None
    assert st_end.pa_workspace.learning_update["artifact_status"] == "corrupted"
    assert "learn.json" in st_end.pa_workspace.learning_update["artifact_error"]


def test_rubric_check_validation_and_reply_generation_failure_isolation(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    empty_rc_run = make_v3_run(
        tmp_path / "empty_rc",
        ds_dir,
        level=1,
        run_status="partial",
        session_override={
            "turns": 1,
            "stop_reason": "simulator_error",
            "messages": [
                {"message_id": "m0", "role": "user", "content": "Draft status note one."},
                {"message_id": "m1", "role": "assistant", "content": "FIRST_DRAFT"},
            ],
            "assistant_replies": [
                {
                    "turn": 1,
                    "status": "completed",
                    "content": "FIRST_DRAFT",
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 1, "missing_usage_calls": 0},
                    "metadata": {},
                }
            ],
            "simulator_turns": [
                {
                    "turn": 1,
                    "status": "succeeded",
                    "rubric_check": {},
                    "reply_generation": None,
                    "reply_skipped": True,
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 1, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                }
            ],
        },
    )
    loaded_empty = open_run(guard, empty_rc_run)
    tl_empty = build_session_timeline(loaded_empty, "u_demo", "u_L01", run_id="r_e")
    rc_ev = next(e for e in tl_empty.events if e.kind == "rubric_check")
    assert rc_ev.status == "warn"
    st_empty = project_session_state(loaded_empty, "u_demo", "u_L01", cursor=rc_ev.index, run_id="r_e", guard=guard)
    assert st_empty.conversation_rubric_checks[0].status == "error"
    assert st_empty.user_workspace.rubric_check.status == "failed"

    rg_fail_run = make_v3_run(
        tmp_path / "rg_fail",
        ds_dir,
        level=1,
        run_status="partial",
        session_override={
            "turns": 1,
            "stop_reason": "simulator_error",
            "messages": [
                {"message_id": "m0", "role": "user", "content": "Draft status note one."},
                {"message_id": "m1", "role": "assistant", "content": "FIRST_DRAFT"},
            ],
            "assistant_replies": [
                {
                    "turn": 1,
                    "status": "completed",
                    "content": "FIRST_DRAFT",
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 1, "missing_usage_calls": 0},
                    "metadata": {},
                }
            ],
            "simulator_turns": [
                {
                    "turn": 1,
                    "status": "failed",
                    "rubric_check": {
                        "item_checks": [
                            {"item_id": "task_1", "reason": "Covered.", "status": "pass"},
                            {"item_id": "pref_1", "reason": "Missing summary.", "status": "fail"},
                        ],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": "pref_1",
                        "rubric_feedback": "Ask for summary.",
                    },
                    "reply_generation": None,
                    "reply_skipped": False,
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 1, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": "reply generation timeout",
                }
            ],
        },
    )
    loaded_rg = open_run(guard, rg_fail_run)
    tl_rg = build_session_timeline(loaded_rg, "u_demo", "u_L01", run_id="r_rg")
    rc_rg = next(e for e in tl_rg.events if e.kind == "rubric_check")
    assert rc_rg.status == "fail"
    st_rg = project_session_state(loaded_rg, "u_demo", "u_L01", cursor=rc_rg.index, run_id="r_rg", guard=guard)
    assert st_rg.user_workspace.rubric_check.status == "succeeded"
    assert st_rg.user_workspace.rubric_check.raw_error is None
    assert st_rg.user_workspace.reply_generation.raw_error == "reply generation timeout"


def test_full_session_scoring_preserves_withdrawn_fact_fail_and_unscorable_nulls(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    run_withdrawn = make_v3_run(tmp_path / "run_withdrawn", ds_dir, level=1, run_status="partial")
    write_json(
        run_withdrawn / "report/scores/u_demo/u_L01.json",
        {
            "user_id": "u_demo",
            "session_id": "u_L01",
            "phase": "learning",
            "session_kind": "teach_or_evolve",
            "turns": 2,
            "max_turns": 3,
            "stop_reason": "user_stopped",
            "outcome": "early_stop_fail",
            "turn1_score_status": "scored",
            "final_score_status": "scored",
            "turn1_passed_items": 1,
            "turn1_applicable_items": 2,
            "turn1_all_passed": False,
            "penalized_turns": 4,
            "rubric_items": [
                {"item_id": "task_1", "category": "task", "requirement": "R1", "source_session_ids": [], "applies_when": None},
            ],
            "grades": [{"item_id": "task_1", "reason": "Passed item but misused withdrawn fact.", "status": "pass"}],
        },
    )
    loaded_w = open_run(guard, run_withdrawn)
    tl_w = build_session_timeline(loaded_w, "u_demo", "u_L01", run_id="r_w")
    st_w = project_session_state(loaded_w, "u_demo", "u_L01", cursor=len(tl_w.events) - 1, run_id="r_w", guard=guard)
    assert st_w.user_workspace.scoring.full_session is not None
    assert st_w.user_workspace.scoring.full_session.all_passed is False

    run_unsc = make_v3_run(tmp_path / "run_unsc", ds_dir, level=1, run_status="partial")
    write_json(
        run_unsc / "report/scores/u_demo/u_L01.json",
        {
            "user_id": "u_demo",
            "session_id": "u_L01",
            "phase": "learning",
            "session_kind": "teach_or_evolve",
            "turns": 2,
            "max_turns": 3,
            "stop_reason": "user_stopped",
            "outcome": "unscorable",
            "unscorable_reason": "no_applicable_items",
            "turn1_score_status": "unscorable",
            "final_score_status": "unscorable",
            "turn1_unscorable_reason": "no_applicable_items",
            "final_unscorable_reason": "no_applicable_items",
            "penalized_turns": None,
            "rubric_items": [
                {"item_id": "task_1", "category": "task", "requirement": "R1", "source_session_ids": [], "applies_when": None},
            ],
            "grades": [{"item_id": "task_1", "reason": "Not applicable.", "status": "not_applicable"}],
        },
    )
    loaded_u = open_run(guard, run_unsc)
    tl_u = build_session_timeline(loaded_u, "u_demo", "u_L01", run_id="r_u")
    st_u = project_session_state(loaded_u, "u_demo", "u_L01", cursor=len(tl_u.events) - 1, run_id="r_u", guard=guard)
    full_u = st_u.user_workspace.scoring.full_session
    assert full_u is not None
    assert full_u.status == "unscorable"
    assert full_u.passed_items is None
    assert full_u.applicable_items is None
    assert full_u.all_passed is None


def test_running_run_loads_persisted_completed_sessions_and_failed_learn_status(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    run_dir = make_v3_run(tmp_path / "running_with_saved", ds_dir, level=1, run_status="running", include_session=True)
    write_json(
        run_dir / "method/users/u_demo/trajectory.json",
        {
            "learning_records": [
                {"session_id": "u_L01", "status": "failed", "published": False, "usable": False, "error": "llm timeout"}
            ]
        },
    )
    loaded = open_run(guard, run_dir)
    summary = build_run_summary(loaded, run_id="r_live")
    assert summary.run_status == "running"
    assert summary.users[0].completed_learning == 1
    statuses = {s.session_id: s.status for s in summary.users[0].sessions}
    assert statuses == {"u_L01": "completed", "u_L02": "unexecuted", "u_T01": "unexecuted"}

    tl = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r_live")
    learn_ev = next(e for e in tl.events if e.kind == "post_session_learn")
    assert learn_ev.status == "fail"
    assert "llm timeout" in learn_ev.summary


def test_cursor_boundaries_duplicate_tool_ids_l3_env_diff_and_skillopt_edits(tmp_path: Path) -> None:
    ds_dir = make_minimal_dataset(tmp_path / "ds", level=1)
    guard = PathGuard([tmp_path])

    rag_dir = tmp_path / "cursor_run"
    turn1_dir = rag_dir / "method/users/u_demo/state/runs/t1"
    write_json(turn1_dir / "respond.json", {"query": "TURN1_ONLY_QUERY", "retrieved_sessions": [{"session_id": "u_L01", "score": 3.1}]})
    learn_dir = rag_dir / "method/users/u_demo/state/runs/l1"
    write_json(
        learn_dir / "learn.json",
        {
            "accepted": True,
            "applied_edits": [{"op": "add", "section": "rules"}],
            "rejected_edits": [{"op": "drop", "reason": "low confidence"}],
            "unmatched_edits": [{"op": "replace", "target": "missing"}],
        },
    )
    make_v3_run(
        rag_dir,
        ds_dir,
        level=1,
        system_name="skillopt",
        run_status="partial",
        assistant_metadata={"native_run_dir": str(turn1_dir)},
        session_override={
            "simulator_turns": [
                {
                    "turn": 1,
                    "status": "succeeded",
                    "rubric_check": {
                        "item_checks": [
                            {"item_id": "task_1", "reason": "OK", "status": "pass"},
                            {"item_id": "pref_1", "reason": "Missing summary", "status": "fail"},
                        ],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": "pref_1",
                        "rubric_feedback": "Add summary",
                    },
                    "reply_generation": {"reply": "Please open with a one-line summary."},
                    "reply_skipped": False,
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 2, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                },
                {
                    "turn": 2,
                    "status": "succeeded",
                    "rubric_check": {
                        "item_checks": [
                            {"item_id": "task_1", "reason": "OK", "status": "pass"},
                            {"item_id": "pref_1", "reason": "Done", "status": "pass"},
                        ],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    },
                    "reply_generation": None,
                    "reply_skipped": True,
                    "usage": {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20, "calls": 1, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                },
            ],
            "messages": [
                {"message_id": "m0", "role": "user", "content": "Draft status note one."},
                {"message_id": "m1", "role": "assistant", "content": "FIRST_DRAFT_BODY"},
                {"message_id": "m2", "role": "user", "content": "Please open with a one-line summary."},
                {"message_id": "m3", "role": "assistant", "content": "SECOND_DRAFT_WITH_SUMMARY"},
            ],
            "tool_trace": [
                {"turn_index": 1, "call_index": 1, "call_id": "dup_call", "name": "lookup", "arguments": {"q": "t1"}, "output": "OUT_TURN_1", "is_error": False},
                {"turn_index": 2, "call_index": 1, "call_id": "dup_call", "name": "lookup", "arguments": {"q": "t2"}, "output": "OUT_TURN_2", "is_error": False},
            ],
            "turn1_env_diff": {"step": "t1"},
            "final_env_diff": {"step": "final"},
        },
    )
    write_json(
        rag_dir / "method/users/u_demo/trajectory.json",
        {
            "learning_sessions": [{"session_id": "u_L01", "native_run_dirs": [str(turn1_dir)]}],
            "learning_records": [{"session_id": "u_L01", "status": "completed", "published": True, "native_run_dir": str(learn_dir)}],
        },
    )
    loaded = open_run(guard, rag_dir)
    tl = build_session_timeline(loaded, "u_demo", "u_L01", run_id="r_cur")

    st0 = project_session_state(loaded, "u_demo", "u_L01", cursor=0, run_id="r_cur", guard=guard)
    assert "query" not in st0.pa_workspace.method_state
    assert "retrieved_sessions" not in st0.pa_workspace.method_state

    rc1_ev = next(e for e in tl.events if e.kind == "rubric_check" and e.turn == 1)
    st_rc1 = project_session_state(loaded, "u_demo", "u_L01", cursor=rc1_ev.index, run_id="r_cur", guard=guard)
    assert st_rc1.user_workspace.reply_generation.recorded_reply is None
    assert st_rc1.user_workspace.reply_generation.reconstructed_input is None

    u1_ev = next(e for e in tl.events if e.kind == "user_reply" and e.turn == 1)
    st_u1 = project_session_state(loaded, "u_demo", "u_L01", cursor=u1_ev.index, run_id="r_cur", guard=guard)
    assert st_u1.user_workspace.reply_generation.recorded_reply == "Please open with a one-line summary."
    assert st_u1.user_workspace.reply_generation.reconstructed_input is not None

    rc2_ev = next(e for e in tl.events if e.kind == "rubric_check" and e.turn == 2)
    st_rc2 = project_session_state(loaded, "u_demo", "u_L01", cursor=rc2_ev.index, run_id="r_cur", guard=guard)
    assert st_rc2.user_workspace.reply_generation.reply_skipped is True
    assert st_rc2.user_workspace.reply_generation.reconstructed_input is None
    assert st_rc2.user_workspace.reply_generation.recorded_reply is None

    assert [t.output for t in st_rc2.conversation_tools] == ["OUT_TURN_1", "OUT_TURN_2"]

    st_end = project_session_state(loaded, "u_demo", "u_L01", cursor=len(tl.events) - 1, run_id="r_cur", guard=guard)
    lu = st_end.pa_workspace.learning_update
    assert lu is not None
    assert lu["applied_edits"] == [{"op": "add", "section": "rules"}]
    assert lu["rejected_edits"] == [{"op": "drop", "reason": "low confidence"}]
    assert lu["unmatched_edits"] == [{"op": "replace", "target": "missing"}]

    l3_single = make_v3_run(
        tmp_path / "l3_single",
        tmp_path / "missing_l3_ds",
        level=3,
        run_status="partial",
        session_override={
            "turns": 1,
            "stop_reason": "user_stopped",
            "messages": [
                {"message_id": "m0", "role": "user", "content": "Run tool."},
                {"message_id": "m1", "role": "assistant", "content": "Done."},
            ],
            "assistant_replies": [
                {
                    "turn": 1,
                    "status": "completed",
                    "content": "Done.",
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "calls": 1, "missing_usage_calls": 0},
                    "metadata": {},
                }
            ],
            "simulator_turns": [
                {
                    "turn": 1,
                    "status": "succeeded",
                    "rubric_check": {
                        "item_checks": [{"item_id": "task_1", "reason": "OK", "status": "pass"}],
                        "misused_withdrawn_facts": [],
                        "selected_item_id": None,
                        "rubric_feedback": None,
                    },
                    "reply_generation": None,
                    "reply_skipped": True,
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "calls": 1, "missing_usage_calls": 0},
                    "attempts": 1,
                    "attempt_errors": [],
                    "error": None,
                }
            ],
            "turn1_env_diff": {"stage": "turn1"},
            "final_env_diff": {"stage": "final"},
        },
    )
    loaded_l3 = open_run(guard, l3_single)
    tl_l3 = build_session_timeline(loaded_l3, "u_demo", "u_L01", run_id="r_l3")
    rc_l3 = next(e for e in tl_l3.events if e.kind == "rubric_check")
    end_l3 = next(e for e in tl_l3.events if e.kind == "session_end")
    st_l3_rc = project_session_state(loaded_l3, "u_demo", "u_L01", cursor=rc_l3.index, run_id="r_l3", guard=guard)
    st_l3_end = project_session_state(loaded_l3, "u_demo", "u_L01", cursor=end_l3.index, run_id="r_l3", guard=guard)
    assert st_l3_rc.user_workspace.rubric_check.env_diff == {"stage": "turn1"}
    assert st_l3_end.user_workspace.rubric_check.env_diff == {"stage": "final"}


def test_matching_runs_filtered_per_session_loopback_host_and_no_health_route(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    ds_dir = make_minimal_dataset(workspace / "ds", level=1)
    make_v3_run(workspace / "partial_run", ds_dir, level=1, run_status="partial", include_session=True)
    guard = PathGuard([workspace])
    state = ViewerState(repo_root=tmp_path, guard=guard, default_dataset=ds_dir)

    with pytest.raises(ViewerError) as host_exc:
        create_server(state, host="0.0.0.0", port=0)
    assert host_exc.value.code == "invalid_host"

    server = create_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        st_health, _ = _http_json(f"{base}/api/health")
        assert st_health == 404

        st_open, opened = _http_json(f"{base}/api/datasets/open", method="POST", payload={"path": str(ds_dir)})
        assert st_open == 200
        sid = opened["source_id"]

        st_l01, s_l01 = _http_json(f"{base}/api/datasets/{sid}/users/u_demo/sessions/u_L01")
        st_l02, s_l02 = _http_json(f"{base}/api/datasets/{sid}/users/u_demo/sessions/u_L02")
        st_t01, s_t01 = _http_json(f"{base}/api/datasets/{sid}/users/u_demo/sessions/u_T01")
        assert st_l01 == 200 and len(s_l01["matching_runs"]) == 1
        assert s_l01["matching_runs"][0]["completed_session"] is True
        assert st_l02 == 200 and s_l02["matching_runs"] == []
        assert st_t01 == 200 and s_t01["matching_runs"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.skipif(shutil.which("node") is None, reason="node executable unavailable")
def test_render_markdown_empty_headings_terminate_cleanly() -> None:
    src = (REPO_ROOT / "src/viewer/static/renderers.js").read_text(encoding="utf-8")
    b64 = base64.b64encode(src.encode("utf-8")).decode("ascii")
    mod_url = f"data:text/javascript;base64,{b64}"
    script = (
        f"import {{ renderMarkdown }} from {json.dumps(mod_url)};\n"
        "const html = renderMarkdown('# \\n##   \\n###\\nHello\\n# \\nWorld');\n"
        "if (!html.includes('Hello') || !html.includes('World')) process.exit(2);\n"
        "console.log(html);\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "<p>Hello</p>" in proc.stdout
    assert "<p>World</p>" in proc.stdout
