"""Zero-dependency local loopback HTTP server for the DreamSkill dataset and eval-run-v3 viewer."""

from __future__ import annotations

import ipaddress
import json
import mimetypes
import socket
import threading
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .dataset_loader import (
    LoadedDataset,
    build_dataset_summary,
    build_session_view,
    build_user_view,
    open_dataset,
)
from .models import MatchingRunRef, PresetsResponse, ViewerError
from .paths import PathGuard, discover_presets, list_directory
from .projection import build_session_timeline, project_session_state
from .run_loader import LoadedRun, build_run_summary, list_run_session_statuses, open_run

STATIC_DIR = Path(__file__).resolve().parent / "static"


def is_loopback_host(host: str) -> bool:
    """Allow only loopback addresses so the local viewer is never exposed externally."""
    cleaned = host.strip().lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


class ViewerState:
    """Thread-safe registry holding allowlisted PathGuard, presets, and registered dataset/run handles."""

    def __init__(
        self,
        *,
        repo_root: Path,
        guard: PathGuard,
        default_dataset: Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.guard = guard
        self.default_dataset = default_dataset.resolve() if default_dataset is not None else None
        self._lock = threading.RLock()
        self._datasets: dict[str, LoadedDataset] = {}
        self._dataset_ids_by_key: dict[tuple[Path, int], str] = {}
        self._runs: dict[str, LoadedRun] = {}
        self._run_ids_by_key: dict[tuple[Path, Path | None], str] = {}
        self._presets_cache: PresetsResponse | None = None

    def get_presets(self, *, refresh: bool = False) -> PresetsResponse:
        with self._lock:
            if self._presets_cache is None or refresh:
                self._presets_cache = discover_presets(
                    self.repo_root,
                    self.guard,
                    default_dataset=self.default_dataset,
                )
            return self._presets_cache

    def _preset_levels(self) -> dict[Path, int]:
        presets = self.get_presets()
        return {Path(item.path).resolve(): item.level for item in presets.datasets if item.level is not None}

    def open_dataset(self, path: str | Path, *, level: int | None = None) -> tuple[str, LoadedDataset]:
        loaded = open_dataset(self.guard, path, level=level, preset_levels=self._preset_levels())
        key = (loaded.path, loaded.resolved_level)
        with self._lock:
            existing_id = self._dataset_ids_by_key.get(key)
            if existing_id is not None:
                self._datasets[existing_id] = loaded
                return existing_id, loaded
            source_id = f"ds_{uuid.uuid4().hex[:10]}"
            self._datasets[source_id] = loaded
            self._dataset_ids_by_key[key] = source_id
            return source_id, loaded

    def get_dataset(self, source_id: str) -> LoadedDataset:
        with self._lock:
            loaded = self._datasets.get(source_id)
        if loaded is None:
            raise ViewerError("source_not_found", f"Unknown dataset source_id: {source_id}", status_code=404)
        return loaded

    def matching_runs_for_user(
        self,
        loaded: LoadedDataset,
        user_id: str,
    ) -> tuple[list[MatchingRunRef], dict[str, list[MatchingRunRef]]]:
        presets = self.get_presets()
        user_refs: list[MatchingRunRef] = []
        session_refs: dict[str, list[MatchingRunRef]] = {}
        for run in presets.runs:
            if run.level != loaded.resolved_level or user_id not in run.user_ids:
                continue
            if not run.dataset_dir:
                continue
            try:
                run_ds = Path(run.dataset_dir).resolve()
            except OSError:
                continue
            if run_ds != loaded.path:
                continue
            statuses = list_run_session_statuses(self.guard, Path(run.path), user_id)
            if not statuses:
                continue
            user_refs.append(
                MatchingRunRef(
                    path=run.path,
                    label=run.label,
                    system_name=run.system_name,
                    run_status=run.run_status,
                    level=run.level,
                    completed_session=any(st == "completed" for st in statuses.values()),
                    has_method=run.has_method,
                )
            )
            for sid, st in statuses.items():
                session_refs.setdefault(sid, []).append(
                    MatchingRunRef(
                        path=run.path,
                        label=run.label,
                        system_name=run.system_name,
                        run_status=run.run_status,
                        level=run.level,
                        completed_session=(st == "completed"),
                        has_method=run.has_method,
                    )
                )
        return user_refs, session_refs

    def open_run(self, path: str | Path, *, dataset_path: str | Path | None = None) -> tuple[str, LoadedRun]:
        loaded = open_run(
            self.guard,
            path,
            dataset_path=dataset_path,
            preset_levels=self._preset_levels(),
        )
        ds_key = loaded.dataset.path if loaded.dataset is not None else None
        key = (loaded.path, ds_key)
        with self._lock:
            existing_id = self._run_ids_by_key.get(key)
            if existing_id is not None:
                self._runs[existing_id] = loaded
                return existing_id, loaded
            run_id = f"run_{uuid.uuid4().hex[:10]}"
            self._runs[run_id] = loaded
            self._run_ids_by_key[key] = run_id
            return run_id, loaded

    def get_run(self, run_id: str) -> LoadedRun:
        with self._lock:
            loaded = self._runs.get(run_id)
        if loaded is None:
            raise ViewerError("run_not_found", f"Unknown run_id: {run_id}", status_code=404)
        return loaded


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    raw_len = handler.headers.get("Content-Length", "0")
    try:
        length = int(raw_len)
    except ValueError as exc:
        raise ViewerError("invalid_request", "Invalid Content-Length header.", status_code=400) from exc
    if length < 0 or length > 2_000_000:
        raise ViewerError("invalid_request", "Request body size out of bounds.", status_code=400)
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ViewerError("invalid_json", f"Invalid JSON body: {exc}", status_code=400) from exc
    if not isinstance(data, dict):
        raise ViewerError("invalid_json", "JSON request body must be an object.", status_code=400)
    return data


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_static(handler: BaseHTTPRequestHandler, rel_name: str) -> None:
    cleaned = rel_name.lstrip("/")
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned.startswith("."):
        _send_json(handler, HTTPStatus.NOT_FOUND, {"code": "not_found", "message": "Static asset not found."})
        return
    file_path = (STATIC_DIR / cleaned).resolve()
    if file_path.parent != STATIC_DIR.resolve() or not file_path.is_file():
        _send_json(handler, HTTPStatus.NOT_FOUND, {"code": "not_found", "message": "Static asset not found."})
        return
    mime, _ = mimetypes.guess_type(str(file_path))
    if file_path.suffix == ".js":
        mime = "application/javascript"
    elif file_path.suffix == ".css":
        mime = "text/css"
    elif file_path.suffix == ".html":
        mime = "text/html"
    content = file_path.read_bytes()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(content)))
    handler.end_headers()
    handler.wfile.write(content)


def _route_get(state: ViewerState, path: str, query: dict[str, list[str]]) -> tuple[int, Any]:
    if path == "/api/presets":
        refresh = query.get("refresh", ["0"])[0] in {"1", "true", "yes"}
        return 200, state.get_presets(refresh=refresh).model_dump(mode="json")
    if path == "/api/fs/list":
        target = query.get("path", [None])[0]
        return 200, list_directory(state.guard, target).model_dump(mode="json")

    parts = [urllib.parse.unquote(seg) for seg in path.strip("/").split("/") if seg]
    if len(parts) >= 3 and parts[0] == "api" and parts[1] == "datasets":
        source_id = parts[2]
        loaded = state.get_dataset(source_id)
        if len(parts) == 3:
            return 200, build_dataset_summary(loaded, source_id=source_id).model_dump(mode="json")
        if len(parts) == 5 and parts[3] == "users":
            user_id = parts[4]
            user_runs, session_runs = state.matching_runs_for_user(loaded, user_id)
            return 200, build_user_view(
                loaded,
                user_id,
                source_id=source_id,
                matching_runs=user_runs,
                session_runs=session_runs,
            ).model_dump(mode="json")
        if len(parts) == 7 and parts[3] == "users" and parts[5] == "sessions":
            user_id, session_id = parts[4], parts[6]
            _, session_runs = state.matching_runs_for_user(loaded, user_id)
            return 200, build_session_view(
                loaded,
                user_id,
                session_id,
                source_id=source_id,
                matching_runs=session_runs.get(session_id, ()),
            ).model_dump(mode="json")

    if len(parts) >= 3 and parts[0] == "api" and parts[1] == "runs":
        run_id = parts[2]
        loaded_run = state.get_run(run_id)
        if len(parts) == 3:
            return 200, build_run_summary(loaded_run, run_id=run_id).model_dump(mode="json")
        if len(parts) == 8 and parts[3] == "users" and parts[5] == "sessions":
            user_id, session_id, leaf = parts[4], parts[6], parts[7]
            if leaf == "timeline":
                return 200, build_session_timeline(
                    loaded_run,
                    user_id,
                    session_id,
                    run_id=run_id,
                ).model_dump(mode="json")
            if leaf == "state":
                raw_cursor = query.get("cursor", ["0"])[0]
                try:
                    cursor = int(raw_cursor)
                except ValueError as exc:
                    raise ViewerError("invalid_cursor", f"Cursor must be an integer: {raw_cursor!r}", status_code=400) from exc
                return 200, project_session_state(
                    loaded_run,
                    user_id,
                    session_id,
                    cursor=cursor,
                    run_id=run_id,
                    guard=state.guard,
                ).model_dump(mode="json")

    raise ViewerError("not_found", f"Unknown API endpoint: {path}", status_code=404)


def _route_post(state: ViewerState, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    if path == "/api/datasets/open":
        ds_path = body.get("path")
        if not isinstance(ds_path, str) or not ds_path.strip():
            raise ViewerError("invalid_request", "Field 'path' must be a non-empty string.", status_code=400)
        level = body.get("level")
        if level is not None and type(level) is not int:
            raise ViewerError("invalid_level", "Field 'level' must be an integer when provided.", status_code=400)
        source_id, loaded = state.open_dataset(ds_path, level=level)
        return 200, build_dataset_summary(loaded, source_id=source_id).model_dump(mode="json")

    if path == "/api/runs/open":
        run_path = body.get("path")
        if not isinstance(run_path, str) or not run_path.strip():
            raise ViewerError("invalid_request", "Field 'path' must be a non-empty string.", status_code=400)
        dataset_path = body.get("dataset_path")
        if dataset_path is not None and (not isinstance(dataset_path, str) or not dataset_path.strip()):
            raise ViewerError("invalid_request", "Field 'dataset_path' must be a non-empty string when provided.", status_code=400)
        run_id, loaded_run = state.open_run(run_path, dataset_path=dataset_path)
        return 200, build_run_summary(loaded_run, run_id=run_id).model_dump(mode="json")

    raise ViewerError("not_found", f"Unknown API endpoint: {path}", status_code=404)


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _is_ipv6_host(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip()).version == 6
    except ValueError:
        return False


def create_server(state: ViewerState, *, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a loopback ThreadingHTTPServer serving static assets and read-only JSON endpoints."""
    if not is_loopback_host(host):
        raise ViewerError(
            "invalid_host",
            f"Viewer binds only to loopback hosts (127.0.0.1, localhost, ::1); got {host!r}.",
            status_code=400,
        )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in {"/", "/index.html"}:
                _send_static(self, "index.html")
                return
            if parsed.path.startswith("/static/"):
                _send_static(self, parsed.path[len("/static/"):])
                return
            if parsed.path.startswith("/api/"):
                query = urllib.parse.parse_qs(parsed.query)
                try:
                    status, payload = _route_get(state, parsed.path, query)
                except ViewerError as exc:
                    _send_json(self, exc.status_code, exc.to_dict())
                    return
                except Exception as exc:
                    _send_json(self, HTTPStatus.INTERNAL_SERVER_ERROR, {"code": "internal_error", "message": str(exc)})
                    return
                _send_json(self, status, payload)
                return
            _send_json(self, HTTPStatus.NOT_FOUND, {"code": "not_found", "message": f"Not found: {parsed.path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            try:
                body = _read_json_body(self)
                status, payload = _route_post(state, parsed.path, body)
            except ViewerError as exc:
                _send_json(self, exc.status_code, exc.to_dict())
                return
            except Exception as exc:
                _send_json(self, HTTPStatus.INTERNAL_SERVER_ERROR, {"code": "internal_error", "message": str(exc)})
                return
            _send_json(self, status, payload)

    server_cls = _IPv6ThreadingHTTPServer if _is_ipv6_host(host) else ThreadingHTTPServer
    return server_cls((host, port), _Handler)
