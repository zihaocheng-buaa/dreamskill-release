"""Loopback HTTP seam tests for eval-run-v3 replay endpoints and wire-level PA isolation."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.viewer.helpers import (
    make_dreamskill_v3_run,
    make_minimal_dataset as _make_minimal_dataset,
    make_v3_run as _make_v3_run,
    write_json as _write_json,
)
from viewer.paths import PathGuard
from viewer.server import ViewerState, create_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_replay_dir() -> Path | None:
    direct = REPO_ROOT / "workspace/eval-online-rubric-replay-20261203"
    if direct.is_dir():
        return direct
    git_pointer = REPO_ROOT / ".git"
    if git_pointer.is_file():
        first_line = git_pointer.read_text(encoding="utf-8").splitlines()[0].strip()
        if first_line.startswith("gitdir:"):
            git_dir = Path(first_line.split(":", 1)[1].strip())
            if not git_dir.is_absolute():
                git_dir = (REPO_ROOT / git_dir).resolve()
            if git_dir.parent.name == "worktrees" and git_dir.parent.parent.name == ".git":
                main_root = git_dir.parent.parent.parent
                candidate = main_root / "workspace/eval-online-rubric-replay-20261203"
                if candidate.is_dir():
                    return candidate
    return None


REPLAY_DIR = _resolve_replay_dir()


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _http_text(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def _start_server(repo_root: Path, allowed_roots: list[Path]):
    guard = PathGuard(allowed_roots)
    state = ViewerState(repo_root=repo_root, guard=guard)
    server = create_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    return server, thread, base_url


def _stop_server(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_http_replay_error_codes_rebind_and_running_status(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ds_dir = _make_minimal_dataset(workspace / "ds_l1", level=1)

    for bad_ver in ("eval-run-v1", "eval-run-v2"):
        _write_json(workspace / bad_ver / "run.json", {"format_version": bad_ver, "run_status": "completed"})

    running_dir = _make_v3_run(workspace / "running_run", ds_dir, run_status="running", include_session=False)
    missing_ds_run = _make_v3_run(
        workspace / "missing_ds_run",
        workspace / "moved_dataset",
        run_status="partial",
        include_session=True,
        include_incomplete=True,
    )

    server, thread, base_url = _start_server(tmp_path, [workspace])
    try:
        for bad_ver in ("eval-run-v1", "eval-run-v2"):
            status, body = _http_json(
                f"{base_url}/api/runs/open",
                method="POST",
                payload={"path": str(workspace / bad_ver)},
            )
            assert status == 400
            assert body["code"] == "unsupported_format_version"

        status, body = _http_json(f"{base_url}/api/runs/run_nonexistent")
        assert status == 404
        assert body["code"] == "run_not_found"

        status, running_summary = _http_json(
            f"{base_url}/api/runs/open",
            method="POST",
            payload={"path": str(running_dir)},
        )
        assert status == 200
        assert running_summary["run_status"] == "running"
        assert running_summary["users"][0]["sessions"][0]["status"] == "unexecuted"

        status, run_summary = _http_json(
            f"{base_url}/api/runs/open",
            method="POST",
            payload={"path": str(missing_ds_run)},
        )
        assert status == 200
        assert run_summary["dataset_bound"] is False
        assert run_summary["dataset_warning"]
        run_id = run_summary["run_id"]

        status, fetched = _http_json(f"{base_url}/api/runs/{run_id}")
        assert status == 200
        assert fetched["run_id"] == run_id

        status, tl = _http_json(f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/timeline")
        assert status == 200
        assert len(tl["events"]) >= 4

        for bad_cursor in ("-1", "999", "not_an_int"):
            st, err = _http_json(
                f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/state?cursor={bad_cursor}"
            )
            assert st == 400
            assert err["code"] == "invalid_cursor"

        status, rebound = _http_json(
            f"{base_url}/api/runs/open",
            method="POST",
            payload={"path": str(missing_ds_run), "dataset_path": str(ds_dir)},
        )
        assert status == 200
        assert rebound["dataset_bound"] is True
        assert rebound["dataset_warning"] is None
        rebound_id = rebound["run_id"]

        status, st0 = _http_json(f"{base_url}/api/runs/{rebound_id}/users/u_demo/sessions/u_L01/state?cursor=0")
        assert status == 200
        assert st0["user_workspace"]["private_materials"]["dataset_bound"] is True

        for asset, mime in [
            ("/static/replay-view.js", "javascript"),
            ("/static/replay-panes.js", "javascript"),
            ("/static/replay-pa-pane.js", "javascript"),
            ("/static/workbench.css", "text/css"),
        ]:
            st, ct, content = _http_text(f"{base_url}{asset}")
            assert st == 200
            assert mime in ct
            assert len(content) > 100
    finally:
        _stop_server(server, thread)


def test_http_dreamskill_learning_update_forward_and_rewind(tmp_path: Path) -> None:
    _, run_dir, snap_before, snap_after = make_dreamskill_v3_run(tmp_path)
    server, thread, base_url = _start_server(tmp_path, [tmp_path])
    try:
        status, summary = _http_json(
            f"{base_url}/api/runs/open",
            method="POST",
            payload={"path": str(run_dir)},
        )
        assert status == 200
        run_id = summary["run_id"]
        assert summary["system_name"] == "dreamskill"

        status, tl = _http_json(f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/timeline")
        assert status == 200
        events = tl["events"]
        learn_idx = next(ev["index"] for ev in events if ev["kind"] == "post_session_learn")

        forbidden = [
            "Old title",
            "Do not use old title.",
            "Quarter is Q4.",
            "Ask to move the summary to line one.",
            "Opens with a one-line conclusion.",
            "env_diff",
        ]

        for idx in range(len(events)):
            st, cur = _http_json(f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/state?cursor={idx}")
            assert st == 200
            pa_blob = json.dumps(cur["pa_workspace"], ensure_ascii=False)
            for secret in forbidden:
                assert secret not in pa_blob, f"Leaked {secret!r} into pa_workspace at cursor {idx}"
            if idx < learn_idx:
                assert cur["pa_workspace"]["learning_update"] is None
                assert cur["pa_workspace"]["method_state"]["snapshot_id"] == snap_before
                assert [s["skill_id"] for s in cur["pa_workspace"]["method_state"]["skills"]] == ["base-writing"]
            else:
                lu = cur["pa_workspace"]["learning_update"]
                assert lu is not None
                assert lu["published"] is True
                assert "status-summary" in lu["added_skills"]
                assert cur["pa_workspace"]["method_state"]["snapshot_id"] == snap_after

        st_rewound, cur_rewound = _http_json(
            f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/state?cursor={learn_idx - 1}"
        )
        assert st_rewound == 200
        assert cur_rewound["pa_workspace"]["learning_update"] is None
        assert cur_rewound["pa_workspace"]["method_state"]["snapshot_id"] == snap_before

        st_start, cur_start = _http_json(
            f"{base_url}/api/runs/{run_id}/users/u_demo/sessions/u_L01/state?cursor=0"
        )
        assert st_start == 200
        assert len(cur_start["conversation_messages"]) == 1
        assert "FIRST_DRAFT_BODY" not in json.dumps(cur_start["pa_workspace"], ensure_ascii=False)
    finally:
        _stop_server(server, thread)


@pytest.mark.skipif(REPLAY_DIR is None, reason="real eval-online-rubric-replay-20261203 unavailable")
def test_http_real_l1_l2_l3_replays_and_wire_isolation() -> None:
    assert REPLAY_DIR is not None
    workspace_root = REPLAY_DIR.parent
    server, thread, base_url = _start_server(workspace_root.parent, [workspace_root])
    try:
        cases = [
            ("e2e_level1", "478", "p478_L01", 1),
            ("clarify_level2", "478", "p478_L01", 2),
            ("agentdojo_level3", "ad_emma_exec", "ad_emma_exec_L01", 3),
        ]
        for folder, uid, sid, expected_level in cases:
            st, opened = _http_json(
                f"{base_url}/api/runs/open",
                method="POST",
                payload={"path": str(REPLAY_DIR / folder)},
            )
            assert st == 200
            assert opened["level"] == expected_level
            assert opened["dataset_bound"] is True
            run_id = opened["run_id"]

            st, summary = _http_json(f"{base_url}/api/runs/{run_id}")
            assert st == 200
            assert summary["run_id"] == run_id

            st, tl = _http_json(f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/timeline")
            assert st == 200
            events = tl["events"]
            assert len(events) >= 4

            st_end, end_state = _http_json(
                f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor={len(events) - 1}"
            )
            assert st_end == 200
            all_public_text = "\n".join(m["content"] for m in end_state["conversation_messages"])
            pm = end_state["user_workspace"]["private_materials"]
            private_secrets: list[str] = ["env_diff", "turn1_env_diff", "final_env_diff", "withdrawn_facts", "on_demand_facts"]
            for w in pm["withdrawn_facts"]:
                private_secrets.extend([w["fact"], w["rule"]])
            for fact in pm["on_demand_facts"]:
                if fact not in all_public_text:
                    private_secrets.append(fact)
            for item in pm["rubric_items"]:
                if item["requirement"] not in all_public_text:
                    private_secrets.append(item["requirement"])

            for idx in range(len(events)):
                st_c, cur = _http_json(
                    f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor={idx}"
                )
                assert st_c == 200
                pa_wire = json.dumps(cur["pa_workspace"], ensure_ascii=False)
                for secret in private_secrets:
                    assert secret not in pa_wire, f"{folder} cursor {idx} leaked private string {secret[:40]!r}"
                rc_fb = cur["user_workspace"]["rubric_check"].get("rubric_feedback")
                if rc_fb and rc_fb not in all_public_text:
                    assert rc_fb not in pa_wire, f"{folder} cursor {idx} leaked rubric_feedback into pa_workspace"

            if expected_level == 1:
                assert end_state["user_workspace"]["scoring"]["available"] is True
                assert end_state["user_workspace"]["scoring"]["judge_mode"] == "online_checks"
                st0, s0 = _http_json(f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor=0")
                assert st0 == 200
                assert s0["user_workspace"]["scoring"]["available"] is False

            if expected_level == 2:
                assert max(ev["turn"] for ev in events) == 4
                reply_idx = next(ev["index"] for ev in events if ev["kind"] == "user_reply")
                st_r, cur_r = _http_json(
                    f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor={reply_idx}"
                )
                assert st_r == 200
                rg_in = cur_r["user_workspace"]["reply_generation"]["reconstructed_input"]
                assert set(rg_in.keys()) == {"raw_user_utterances", "prior_user_replies", "rubric_check"}
                assert "on_demand_facts" in cur_r["user_workspace"]["rubric_check"]["reconstructed_input"]

            if expected_level == 3:
                tool_evs = [ev for ev in events if ev["kind"] == "tool_call"]
                assert len(tool_evs) == 4
                assert len({ev["call_id"] for ev in tool_evs}) == 4
                t2_idx = next(ev["index"] for ev in events if ev["kind"] == "rubric_check" and ev["turn"] == 2)
                st_t2, cur_t2 = _http_json(
                    f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor={t2_idx}"
                )
                assert st_t2 == 200
                assert cur_t2["user_workspace"]["rubric_check"]["env_diff"] is None
                assert cur_t2["user_workspace"]["rubric_check"]["env_diff_note"]
                assert end_state["user_workspace"]["rubric_check"]["env_diff"] is not None
                st0, cur0 = _http_json(f"{base_url}/api/runs/{run_id}/users/{uid}/sessions/{sid}/state?cursor=0")
                assert st0 == 200
                assert len(cur0["conversation_messages"]) == 1
                assert len(cur0["conversation_tools"]) == 0
    finally:
        _stop_server(server, thread)
