"""Focused regression tests for init snapshot isolation and publication pointer failure recovery."""

import asyncio
import os
from pathlib import Path

import pytest

from dreamskill import (
    DataError,
    LibrarySnapshot,
    LibraryState,
    SkillVersion,
    init,
    load_config,
    read_library,
)
from dreamskill.storage.library import learning_writer

SKILL_REPORT_V1 = (
    "---\n"
    "name: Weekly Report\n"
    "description: Use when writing weekly status updates for a manager.\n"
    "---\n"
    "Lead with the conclusion and preserve key metrics.\n"
)


def _minimal_config(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("workspace: ws\n", encoding="utf-8")
    return load_config(cfg_path)


def _working_v2(initial: LibraryState, *, version: str = "v2", run_id: str = "learn-2") -> LibraryState:
    updated = SkillVersion(
        skill_id="weekly",
        version=version,
        name="Weekly Report",
        description="Use when writing weekly status updates for a manager.",
        content=f"Updated weekly report rules for {version}.",
    )
    return LibraryState(
        snapshot=LibrarySnapshot(
            library_id=initial.snapshot.library_id,
            snapshot_id="working",
            parent_snapshot_id=initial.snapshot.snapshot_id,
            source_run_id=run_id,
            skills={"weekly": version},
        ),
        skills=[updated],
    )


def test_init_returns_verified_initial_snapshot_independent_of_later_publish(tmp_path, monkeypatch):
    cfg = _minimal_config(tmp_path)
    seed = tmp_path / "weekly.md"
    seed.write_text(SKILL_REPORT_V1, encoding="utf-8")

    real_rename = Path.rename
    target = cfg.libraries_dir / "work"
    later_snapshot_id: list[str] = []

    def rename_then_publish(self: Path, dst: Path) -> Path:
        moved = real_rename(self, dst)
        if Path(dst) == target:
            with learning_writer(cfg.libraries_dir, "work") as writer:
                working = _working_v2(writer.initial, version="v2", run_id="learn-concurrent")
                published = asyncio.run(writer.publish(working, run_id="learn-concurrent"))
                later_snapshot_id.append(published.snapshot.snapshot_id)
        return moved

    monkeypatch.setattr(Path, "rename", rename_then_publish)
    initial = init(cfg, library_id="work", skill_files={"weekly": seed})

    assert len(later_snapshot_id) == 1
    assert initial.snapshot.parent_snapshot_id is None
    assert initial.snapshot.source_run_id is None
    assert initial.snapshot.skills == {"weekly": "v1"}
    assert initial.snapshot.snapshot_id != later_snapshot_id[0]

    current = read_library(cfg, library_id="work")
    assert current.snapshot.snapshot_id == later_snapshot_id[0]
    assert current.snapshot.skills == {"weekly": "v2"}
    assert read_library(cfg, library_id="work", snapshot_id=initial.snapshot.snapshot_id) == initial


def test_publish_failure_before_pointer_update_keeps_old_snapshot_and_releases_lock(tmp_path, monkeypatch):
    cfg = _minimal_config(tmp_path)
    seed = tmp_path / "weekly.md"
    seed.write_text(SKILL_REPORT_V1, encoding="utf-8")
    initial = init(cfg, library_id="work", skill_files={"weekly": seed})

    real_replace = os.replace

    def fail_pointer_replace(src, dst):
        if Path(dst).name == "current.json":
            raise OSError("simulated pointer replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_pointer_replace)
    with pytest.raises(OSError, match="simulated pointer replace failure"):
        with learning_writer(cfg.libraries_dir, "work") as writer:
            asyncio.run(writer.publish(_working_v2(writer.initial, version="v2", run_id="learn-fail-pre"), run_id="learn-fail-pre"))
    monkeypatch.undo()

    assert read_library(cfg, library_id="work") == initial
    assert list((cfg.libraries_dir / "work").glob(".publication-*")) == []

    with learning_writer(cfg.libraries_dir, "work") as writer:
        assert writer.initial == initial
        published = asyncio.run(writer.publish(_working_v2(writer.initial, version="v3", run_id="learn-ok"), run_id="learn-ok"))

    assert published.snapshot.parent_snapshot_id == initial.snapshot.snapshot_id
    assert published.snapshot.source_run_id == "learn-ok"
    assert read_library(cfg, library_id="work") == published
    assert read_library(cfg, library_id="work", snapshot_id=initial.snapshot.snapshot_id) == initial


def test_publish_cancellation_before_and_after_pointer_update_releases_lock(tmp_path, monkeypatch):
    cfg = _minimal_config(tmp_path)
    seed = tmp_path / "weekly.md"
    seed.write_text(SKILL_REPORT_V1, encoding="utf-8")
    initial = init(cfg, library_id="work", skill_files={"weekly": seed})

    real_sleep = asyncio.sleep

    async def run_cancel_on_sleep(target_call: int, version: str, run_id: str) -> None:
        calls = 0

        async def cancel_sleep(delay):
            nonlocal calls
            calls += 1
            if calls == target_call:
                raise asyncio.CancelledError(f"cancelled at sleep {target_call}")
            await real_sleep(delay)

        monkeypatch.setattr(asyncio, "sleep", cancel_sleep)
        try:
            with learning_writer(cfg.libraries_dir, "work") as writer:
                await writer.publish(_working_v2(writer.initial, version=version, run_id=run_id), run_id=run_id)
        finally:
            monkeypatch.setattr(asyncio, "sleep", real_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_cancel_on_sleep(3, "v2", "learn-cancel-before"))

    assert read_library(cfg, library_id="work") == initial
    assert list((cfg.libraries_dir / "work").glob(".publication-*")) == []

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_cancel_on_sleep(4, "v3", "learn-cancel-after"))

    after = read_library(cfg, library_id="work")
    assert after.snapshot.snapshot_id != initial.snapshot.snapshot_id
    assert after.snapshot.parent_snapshot_id == initial.snapshot.snapshot_id
    assert after.snapshot.source_run_id == "learn-cancel-after"
    assert after.snapshot.skills == {"weekly": "v3"}
    assert read_library(cfg, library_id="work", snapshot_id=initial.snapshot.snapshot_id) == initial

    with pytest.raises(RuntimeError, match="post-publish archive write failed"):
        with learning_writer(cfg.libraries_dir, "work") as writer:
            assert writer.initial == after
            v4 = asyncio.run(writer.publish(_working_v2(writer.initial, version="v4", run_id="learn-after-v4"), run_id="learn-after-v4"))
            raise RuntimeError("post-publish archive write failed")

    assert v4.snapshot.parent_snapshot_id == after.snapshot.snapshot_id
    assert v4.snapshot.source_run_id == "learn-after-v4"
    assert read_library(cfg, library_id="work") == v4
    assert read_library(cfg, library_id="work", snapshot_id=initial.snapshot.snapshot_id) == initial

    with learning_writer(cfg.libraries_dir, "work") as writer:
        assert writer.initial == v4
