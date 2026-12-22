"""Allowlisted filesystem path guard, directory browsing, and workspace preset discovery."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

from eval.dataset import read_json
from eval.recorder import SUPPORTED_RUN_FORMATS
from eval.types import EvalConfigError

from .models import (
    DatasetPreset,
    DirectoryEntry,
    DirectoryListing,
    PresetsResponse,
    RunPreset,
    ViewerError,
)

DEFAULT_DATASET_REL = Path("workspace/l1-main-pipeline-verify3-20261202/dataset")
_LEVEL_HEADING_RE = re.compile(r"^##\s+Level\s+(\d+)\b")
_INDEX_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]*)\|")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_allowed_roots(root: Path | None = None, extra_roots: Sequence[str | Path] = ()) -> list[Path]:
    base = (root or repo_root()).resolve()
    candidates = [base / "workspace", base / "benchmark", *(Path(p) for p in extra_roots)]
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in candidates:
        expanded = Path(os.path.expanduser(str(item))).resolve()
        if expanded.exists() and expanded not in seen:
            resolved.append(expanded)
            seen.add(expanded)
    return resolved


class PathGuard:
    """Restricts all viewer filesystem reads to canonical paths inside allowlisted roots."""

    def __init__(self, allowed_roots: Sequence[str | Path]) -> None:
        roots: list[Path] = []
        seen: set[Path] = set()
        for raw in allowed_roots:
            resolved = Path(os.path.expanduser(str(raw))).resolve()
            if resolved not in seen:
                roots.append(resolved)
                seen.add(resolved)
        if not roots:
            raise ViewerError("invalid_roots", "At least one allowlisted root directory is required.", status_code=500)
        self._roots = tuple(roots)

    @property
    def allowed_roots(self) -> tuple[Path, ...]:
        return self._roots

    def is_allowed(self, candidate: str | Path) -> bool:
        try:
            self.resolve(candidate, must_exist=False)
        except ViewerError:
            return False
        return True

    def resolve(self, candidate: str | Path, *, must_exist: bool = True, base_dir: Path | None = None) -> Path:
        raw_text = str(candidate).strip()
        if not raw_text:
            raise ViewerError("invalid_path", "Path must not be empty.", status_code=400)
        path = Path(os.path.expanduser(raw_text))
        if not path.is_absolute():
            anchor = base_dir if base_dir is not None else repo_root()
            path = anchor / path
        try:
            resolved = path.resolve(strict=must_exist)
        except OSError as exc:
            raise ViewerError("path_not_found", f"Path does not exist: {candidate}", status_code=404) from exc
        if not any(resolved == root or resolved.is_relative_to(root) for root in self._roots):
            raise ViewerError(
                "path_out_of_bounds",
                f"Path is outside allowlisted roots: {candidate}",
                status_code=403,
                details={"allowed_roots": [str(r) for r in self._roots]},
            )
        return resolved

    def resolve_dir(self, candidate: str | Path, *, base_dir: Path | None = None) -> Path:
        resolved = self.resolve(candidate, must_exist=True, base_dir=base_dir)
        if not resolved.is_dir():
            raise ViewerError("not_a_directory", f"Path is not a directory: {candidate}", status_code=400)
        return resolved

    def assert_tree_within_bounds(self, directory: Path, subpaths: Sequence[str] = ()) -> None:
        root = self.resolve_dir(directory)
        targets = [root / name for name in subpaths] if subpaths else [root]
        for target in targets:
            if not target.exists() and not target.is_symlink():
                continue
            resolved_target = self.resolve(target, must_exist=True)
            if not resolved_target.is_dir():
                continue
            stack: list[Path] = [resolved_target]
            visited: set[Path] = set()
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                for child in sorted(current.iterdir(), key=lambda p: p.name):
                    child_resolved = self.resolve(child, must_exist=True)
                    if child_resolved.is_dir():
                        stack.append(child_resolved)


def is_dataset_dir(directory: Path, guard: PathGuard | None = None) -> bool:
    required = (directory / "public", directory / "private" / "user_cards", directory / "private" / "rubrics")
    if guard is not None:
        for part in required:
            try:
                guard.resolve_dir(part)
            except ViewerError:
                return False
        return True
    return all(part.is_dir() for part in required)


def inspect_run_manifest_header(directory: Path, guard: PathGuard | None = None) -> dict[str, object] | None:
    manifest_path = directory / "run.json"
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return None
    if guard is not None:
        try:
            manifest_path = guard.resolve(manifest_path, must_exist=True)
        except ViewerError:
            return None
    if not manifest_path.is_file():
        return None
    try:
        data = read_json(manifest_path)
    except EvalConfigError:
        return {"format_version": "corrupted", "run_status": "corrupted"}
    if not isinstance(data, dict) or "format_version" not in data:
        return None
    return data


def _is_allowed_dir(path: Path, guard: PathGuard | None) -> bool:
    if guard is not None:
        try:
            guard.resolve_dir(path)
            return True
        except ViewerError:
            return False
    return path.is_dir()


def _is_allowed_file(path: Path, guard: PathGuard | None) -> bool:
    if guard is not None:
        try:
            return guard.resolve(path, must_exist=True).is_file()
        except ViewerError:
            return False
    return path.is_file()


def classify_directory(directory: Path, guard: PathGuard | None = None) -> tuple[str, str]:
    if is_dataset_dir(directory, guard=guard):
        users = len(list((directory / "public").glob("*.json")))
        tool_tag = " · L3 tools" if _is_allowed_dir(directory / "private" / "tool_envs", guard) else ""
        return "dataset", f"{users} users{tool_tag}"
    manifest = inspect_run_manifest_header(directory, guard=guard)
    if manifest is not None:
        version = str(manifest.get("format_version", ""))
        status = str(manifest.get("run_status", "unknown"))
        if version in SUPPORTED_RUN_FORMATS:
            level = manifest.get("level")
            sys_name = manifest.get("system_name") or "unspecified"
            if status == "running":
                return f"running-{version}", f"L{level} · {sys_name} · running"
            return version, f"L{level} · {sys_name} · {status}"
        return "unsupported-run", f"{version} (supports eval-run-v3 and eval-run-v4)"
    return "folder", ""


def list_directory(guard: PathGuard, target: str | Path | None = None) -> DirectoryListing:
    if target is None or not str(target).strip():
        root = guard.allowed_roots[0]
        entries = [
            DirectoryEntry(
                name=r.name or str(r),
                path=str(r),
                kind=classify_directory(r, guard=guard)[0],
                detail=classify_directory(r, guard=guard)[1],
            )
            for r in guard.allowed_roots
            if r.is_dir()
        ]
        return DirectoryListing(
            path=str(root),
            parent_path=None,
            allowed_roots=[str(r) for r in guard.allowed_roots],
            entries=entries,
        )

    resolved = guard.resolve_dir(target)
    parent = resolved.parent
    parent_str = str(parent) if guard.is_allowed(parent) and parent != resolved else None
    entries: list[DirectoryEntry] = []
    for child in sorted(resolved.iterdir(), key=lambda p: p.name.casefold()):
        if child.name.startswith("."):
            continue
        try:
            child_resolved = guard.resolve(child, must_exist=True)
        except ViewerError:
            continue
        if not child_resolved.is_dir():
            continue
        kind, detail = classify_directory(child_resolved, guard=guard)
        entries.append(DirectoryEntry(name=child.name, path=str(child_resolved), kind=kind, detail=detail))
    return DirectoryListing(
        path=str(resolved),
        parent_path=parent_str,
        allowed_roots=[str(r) for r in guard.allowed_roots],
        entries=entries,
    )


def _parse_int_prefix(cell: str) -> int | None:
    match = re.search(r"\d[\d,]*", cell)
    return int(match.group(0).replace(",", "")) if match else None


def parse_datasets_index(root: Path, guard: PathGuard) -> list[DatasetPreset]:
    index_path = root / "workspace" / "DATASETS_INDEX.md"
    if not index_path.exists() and not index_path.is_symlink():
        return []
    try:
        resolved_index = guard.resolve(index_path, must_exist=True)
    except ViewerError:
        return []
    if not resolved_index.is_file():
        return []
    default_resolved = (root / DEFAULT_DATASET_REL).resolve()
    current_level: int | None = None
    presets: list[DatasetPreset] = []
    for line in resolved_index.read_text(encoding="utf-8").splitlines():
        level_match = _LEVEL_HEADING_RE.match(line.strip())
        if level_match:
            current_level = int(level_match.group(1))
            continue
        row_match = _INDEX_ROW_RE.match(line.strip())
        if not row_match:
            continue
        rel_dir = row_match.group(1).strip()
        candidate = root / "workspace" / rel_dir
        try:
            resolved = guard.resolve_dir(candidate)
        except ViewerError:
            continue
        if not is_dataset_dir(resolved, guard=guard):
            continue
        presets.append(
            DatasetPreset(
                path=str(resolved),
                label=rel_dir,
                level=current_level,
                user_count=_parse_int_prefix(row_match.group(2)),
                learning_sessions=_parse_int_prefix(row_match.group(3)),
                terminal_sessions=_parse_int_prefix(row_match.group(4)),
                has_tool_envs=_is_allowed_dir(resolved / "private" / "tool_envs", guard),
                description=row_match.group(6).strip(),
                is_default=(resolved == default_resolved),
            )
        )
    return presets


def _walk_bounded(root: Path, *, max_depth: int) -> list[Path]:
    found: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        found.append(current)
        if depth >= max_depth:
            continue
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name.casefold(), reverse=True)
        except OSError:
            continue
        for child in children:
            if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                continue
            if child.name in {"public", "private", "trajectories", "report", "method", "calls", "node_modules"}:
                continue
            stack.append((child, depth + 1))
    return found


def _display_label(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def discover_presets(
    root: Path,
    guard: PathGuard,
    *,
    default_dataset: Path | None = None,
) -> PresetsResponse:
    base = root.resolve()
    target_default = (default_dataset or (base / DEFAULT_DATASET_REL)).resolve()
    indexed = parse_datasets_index(base, guard)
    datasets_by_path: dict[Path, DatasetPreset] = {}
    for preset in indexed:
        resolved = Path(preset.path).resolve()
        datasets_by_path[resolved] = preset.model_copy(update={"is_default": resolved == target_default})

    runs_by_path: dict[Path, RunPreset] = {}
    for allowed_root in guard.allowed_roots:
        if not allowed_root.is_dir():
            continue
        for directory in _walk_bounded(allowed_root, max_depth=4):
            try:
                resolved = guard.resolve_dir(directory)
            except ViewerError:
                continue
            if is_dataset_dir(resolved, guard=guard) and resolved not in datasets_by_path:
                user_files = list((resolved / "public").glob("*.json"))
                has_tools = _is_allowed_dir(resolved / "private" / "tool_envs", guard)
                datasets_by_path[resolved] = DatasetPreset(
                    path=str(resolved),
                    label=_display_label(resolved, base),
                    level=3 if has_tools else None,
                    user_count=len(user_files),
                    has_tool_envs=has_tools,
                    is_default=(resolved == target_default),
                )
            manifest = inspect_run_manifest_header(resolved, guard=guard)
            if manifest is not None and manifest.get("format_version") in SUPPORTED_RUN_FORMATS and resolved not in runs_by_path:
                raw_users = manifest.get("user_ids")
                user_ids = [str(u) for u in raw_users] if isinstance(raw_users, list) else []
                raw_level = manifest.get("level")
                level_val = raw_level if isinstance(raw_level, int) else None
                raw_ds = manifest.get("dataset_dir")
                runs_by_path[resolved] = RunPreset(
                    path=str(resolved),
                    label=_display_label(resolved, base),
                    format_version=manifest["format_version"],
                    level=level_val,
                    system_name=str(manifest["system_name"]) if manifest.get("system_name") else None,
                    run_status=str(manifest.get("run_status", "unknown")),
                    user_ids=user_ids,
                    has_method=_is_allowed_file(resolved / "method" / "summary.json", guard),
                    has_report=_is_allowed_file(resolved / "report" / "report.json", guard),
                    dataset_dir=str(raw_ds) if raw_ds else None,
                )

    datasets = sorted(
        datasets_by_path.values(),
        key=lambda d: (not d.is_default, d.level or 99, d.label),
    )
    runs = sorted(
        runs_by_path.values(),
        key=lambda r: (not r.has_method, r.run_status == "running", r.level or 99, r.label),
    )
    resolved_default = str(target_default) if target_default.is_dir() and guard.is_allowed(target_default) else (
        datasets[0].path if datasets else None
    )
    return PresetsResponse(
        default_dataset_path=resolved_default,
        allowed_roots=[str(r) for r in guard.allowed_roots],
        datasets=datasets,
        runs=runs,
    )
