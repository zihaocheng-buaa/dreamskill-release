"""Loopback HTTP seam tests for viewer server presets, directory browsing, and dataset endpoints."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from tests.viewer.helpers import make_minimal_dataset as _make_minimal_dataset
from viewer.paths import PathGuard
from viewer.server import ViewerState, create_server


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _http_text(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


@pytest.fixture()
def viewer_server(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ds_l2 = _make_minimal_dataset(workspace / "demo-l2/dataset", level=2, multi_source_terminal=True)
    _make_minimal_dataset(workspace / "demo-ambig/dataset", level=None, multi_source_terminal=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    guard = PathGuard([workspace])
    state = ViewerState(repo_root=tmp_path, guard=guard, default_dataset=ds_l2)
    server = create_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base_url, workspace, outside, ds_l2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_presets_fs_list_and_path_bounds(viewer_server) -> None:
    base_url, workspace, outside, ds_l2 = viewer_server

    status, presets = _http_json(f"{base_url}/api/presets")
    assert status == 200
    assert Path(presets["default_dataset_path"]) == ds_l2.resolve()
    assert len(presets["datasets"]) == 2

    q_ok = urllib.parse.urlencode({"path": str(workspace)})
    status, listing = _http_json(f"{base_url}/api/fs/list?{q_ok}")
    assert status == 200
    assert {e["name"] for e in listing["entries"]} == {"demo-l2", "demo-ambig"}

    q_bad = urllib.parse.urlencode({"path": str(outside)})
    status, err = _http_json(f"{base_url}/api/fs/list?{q_bad}")
    assert status == 403
    assert err["code"] == "path_out_of_bounds"


def test_dataset_open_user_session_and_error_codes(viewer_server) -> None:
    base_url, workspace, outside, ds_l2 = viewer_server

    status, opened = _http_json(f"{base_url}/api/datasets/open", method="POST", payload={"path": str(ds_l2)})
    assert status == 200
    source_id = opened["source_id"]
    assert opened["resolved_level"] == 2
    assert opened["user_count"] == 1

    status, user_view = _http_json(f"{base_url}/api/datasets/{source_id}/users/u_demo")
    assert status == 200
    assert [s["session_id"] for s in user_view["learning_sessions"]] == ["u_L01", "u_L02"]
    assert [s["session_id"] for s in user_view["terminal_sessions"]] == ["u_T01"]

    status, sess_view = _http_json(f"{base_url}/api/datasets/{source_id}/users/u_demo/sessions/u_T01")
    assert status == 200
    assert sess_view["essential"]["initial_prompt"] == "Draft quarterly update."
    assert sess_view["secondary_shells"]["on_demand_facts"] == ["Audience is engineering."]

    status, ambig = _http_json(
        f"{base_url}/api/datasets/open",
        method="POST",
        payload={"path": str(workspace / "demo-ambig/dataset")},
    )
    assert status == 409
    assert ambig["code"] == "ambiguous_level"
    assert ambig["details"]["candidate_levels"] == [1, 2]

    status, resolved = _http_json(
        f"{base_url}/api/datasets/open",
        method="POST",
        payload={"path": str(workspace / "demo-ambig/dataset"), "level": 1},
    )
    assert status == 200
    assert resolved["resolved_level"] == 1

    status, missing = _http_json(f"{base_url}/api/datasets/unknown_id/users/u_demo")
    assert status == 404
    assert missing["code"] == "source_not_found"

    status, oob = _http_json(f"{base_url}/api/datasets/open", method="POST", payload={"path": str(outside)})
    assert status == 403
    assert oob["code"] == "path_out_of_bounds"


def test_static_assets_served_cleanly(viewer_server) -> None:
    base_url, *_ = viewer_server
    status, content_type, body = _http_text(f"{base_url}/")
    assert status == 200
    assert "text/html" in content_type
    assert "DreamSkill" in body

    for asset, expected_mime in [
        ("/static/styles.css", "text/css"),
        ("/static/renderers.js", "javascript"),
        ("/static/app.js", "javascript"),
        ("/static/dataset-view.js", "javascript"),
    ]:
        st, ct, text = _http_text(f"{base_url}{asset}")
        assert st == 200
        assert expected_mime in ct
        assert len(text) > 50
