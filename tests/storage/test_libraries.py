"""Seam and cross-process live tests for named skill libraries, parse_skill, flock, and atomic snapshots."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dreamskill import (
    AppConfig,
    DataError,
    LibrarySnapshot,
    LibraryState,
    SkillVersion,
    init,
    load_config,
    parse_skill,
    read_library,
)
from dreamskill.storage.library import learning_writer, load_or_init_personal


SKILL_REPORT_V1 = (
    "---\n"
    "name: Weekly Report\n"
    "description: Use when writing weekly status updates for a manager.\n"
    "---\n"
    "Lead with the conclusion and preserve key metrics.\n"
)

SKILL_EMAIL_V1 = (
    "---\n"
    "name: Concise Email\n"
    "description: Use when drafting concise work emails.\n"
    "---\n"
    "Keep each work email under five sentences.\n"
)


def _minimal_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("workspace: ws\n", encoding="utf-8")
    return cfg_path


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k}


def _write_skill_file(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _wait_for_files(paths: list[Path], procs: list[subprocess.Popen], *, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not all(path.exists() for path in paths):
        for proc in procs:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(f"subprocess exited early ({proc.returncode}): stdout={out!r} stderr={err!r}")
        if time.monotonic() >= deadline:
            missing = [str(p) for p in paths if not p.exists()]
            raise TimeoutError(f"timed out waiting for subprocess signal files: {missing}")
        time.sleep(0.01)


def _terminate_procs(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
    for proc in procs:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def test_parse_skill_valid_and_invalid_inputs():
    parsed = parse_skill(SKILL_REPORT_V1.encode("utf-8"), "weekly-report", "v1")
    assert parsed == SkillVersion(
        skill_id="weekly-report",
        version="v1",
        name="Weekly Report",
        description="Use when writing weekly status updates for a manager.",
        content="Lead with the conclusion and preserve key metrics.",
    )

    for bad_raw, sid, ver in [
        (b"\xff\xfe", "weekly", "v1"),
        (b"Plain markdown without frontmatter\n", "weekly", "v1"),
        (b"---\n- a\n- b\n---\nBody\n", "weekly", "v1"),
        (b"---\nname: Weekly\nname: Dup\ndescription: Desc\n---\nBody\n", "weekly", "v1"),
        (b"---\nname: 123\ndescription: Desc\n---\nBody\n", "weekly", "v1"),
        (b"---\nname: Weekly\ndescription: '   '\n---\nBody\n", "weekly", "v1"),
        (b"---\nname: Weekly\ndescription: Desc\n---\n   \n", "weekly", "v1"),
        (SKILL_REPORT_V1.encode("utf-8"), "../escape", "v1"),
        (SKILL_REPORT_V1.encode("utf-8"), "weekly", "../v1"),
    ]:
        with pytest.raises(DataError):
            parse_skill(bad_raw, sid, ver)


def test_init_read_library_and_only_personal_auto_creation(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = load_config(_minimal_config(tmp_path))

    with pytest.raises(DataError):
        read_library(cfg)
    with pytest.raises(DataError):
        read_library(cfg, library_id="work")
    assert not cfg.libraries_dir.exists()

    with pytest.raises(DataError):
        with learning_writer(cfg.libraries_dir, "work", auto_init_personal=True):
            pass
    assert not (cfg.libraries_dir / "work").exists()

    seed = _write_skill_file(tmp_path / "weekly.md", SKILL_REPORT_V1)
    work = init(cfg, library_id="work", skill_files={"weekly": seed})
    assert work.snapshot.library_id == "work"
    assert work.snapshot.skills == {"weekly": "v1"}
    assert work.skills[0].name == "Weekly Report"
    assert read_library(cfg, library_id="work") == work

    with pytest.raises(DataError, match="already exists"):
        init(cfg, library_id="work")

    bad_seed = _write_skill_file(tmp_path / "bad.md", "no frontmatter\n")
    with pytest.raises(DataError):
        init(cfg, library_id="broken", skill_files={"bad": bad_seed})
    assert not (cfg.libraries_dir / "broken").exists()

    personal = load_or_init_personal(cfg.libraries_dir)
    assert personal.snapshot.library_id == "personal"
    assert personal.skills == []
    assert read_library(cfg) == personal


def test_baseline_formal_library_fixture_and_corruption_detection(tmp_path):
    """Exact baseline formal layout (v1 -> v2 with deletion) remains readable; tampered content fails checksum."""
    cfg = AppConfig(workspace=tmp_path / "ws")
    root = cfg.libraries_dir / "baseline-lib"
    raw_report = SKILL_REPORT_V1.encode("utf-8")
    raw_email = SKILL_EMAIL_V1.encode("utf-8")

    for sid, raw, parent_ver, source_run in [
        ("weekly", raw_report, None, None),
        ("email", raw_email, None, None),
    ]:
        vdir = root / "skills" / sid / "versions" / "v1"
        vdir.mkdir(parents=True)
        (vdir / "SKILL.md").write_bytes(raw)
        (vdir / "metadata.json").write_text(
            json.dumps(
                {
                    "skill_id": sid,
                    "version": "v1",
                    "parent_version": parent_ver,
                    "source_run_id": source_run,
                    "skill_sha256": hashlib.sha256(raw).hexdigest(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    snap1 = {
        "library_id": "baseline-lib",
        "snapshot_id": "snapshot-0001",
        "parent_snapshot_id": None,
        "source_run_id": None,
        "skills": {"weekly": "v1", "email": "v1"},
    }
    snap2 = {
        "library_id": "baseline-lib",
        "snapshot_id": "snapshot-0002",
        "parent_snapshot_id": "snapshot-0001",
        "source_run_id": "learn-0001",
        "skills": {"weekly": "v1"},
    }
    (root / "snapshots").mkdir(parents=True)
    (root / "snapshots" / "snapshot-0001.json").write_text(json.dumps(snap1) + "\n", encoding="utf-8")
    (root / "snapshots" / "snapshot-0002.json").write_text(json.dumps(snap2) + "\n", encoding="utf-8")
    (root / "current.json").write_text(
        json.dumps({"library_id": "baseline-lib", "snapshot_id": "snapshot-0002"}) + "\n",
        encoding="utf-8",
    )

    current = read_library(cfg, library_id="baseline-lib")
    assert current.snapshot.snapshot_id == "snapshot-0002"
    assert [s.skill_id for s in current.skills] == ["weekly"]

    (root / "current.json").write_text("{corrupt", encoding="utf-8")
    old = read_library(cfg, library_id="baseline-lib", snapshot_id="snapshot-0001")
    assert old.snapshot.snapshot_id == "snapshot-0001"
    assert [s.skill_id for s in old.skills] == ["weekly", "email"]

    with pytest.raises(DataError):
        read_library(cfg, library_id="baseline-lib")

    (root / "current.json").write_text(
        json.dumps({"library_id": "baseline-lib", "snapshot_id": "snapshot-0002"}) + "\n",
        encoding="utf-8",
    )
    skill_md = root / "skills" / "weekly" / "versions" / "v1" / "SKILL.md"
    skill_md.write_bytes(raw_report + b"\nTampered.\n")
    with pytest.raises(DataError, match="checksum"):
        read_library(cfg, library_id="baseline-lib")


@pytest.mark.parametrize("damage", ["empty_dir", "missing_pointer", "corrupt_json", "regular_file"])
def test_damaged_personal_library_is_never_overwritten(tmp_path, damage):
    cfg = AppConfig(workspace=tmp_path / "ws")
    personal = cfg.libraries_dir / "personal"
    cfg.libraries_dir.mkdir(parents=True)
    if damage == "empty_dir":
        personal.mkdir()
    elif damage == "missing_pointer":
        (personal / "snapshots").mkdir(parents=True)
    elif damage == "corrupt_json":
        personal.mkdir()
        (personal / "current.json").write_text("{bad json", encoding="utf-8")
    elif damage == "regular_file":
        personal.write_text("not a directory", encoding="utf-8")

    with pytest.raises(DataError):
        load_or_init_personal(cfg.libraries_dir)
    with pytest.raises(DataError):
        init(cfg, library_id="personal")


def test_concurrent_first_time_personal_creation_and_duplicate_init_across_processes(tmp_path):
    """Multiple processes racing on first-time personal auto-init yield exactly one formal snapshot."""
    cfg_path = _minimal_config(tmp_path)
    auto_script = tmp_path / "race_personal.py"
    auto_script.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "from dreamskill import load_config\n"
        "from dreamskill.storage.library import load_or_init_personal\n"
        "cfg = load_config(sys.argv[1])\n"
        "ready = Path(sys.argv[2])\n"
        "go = Path(sys.argv[3])\n"
        "ready.write_text('1', encoding='utf-8')\n"
        "deadline = time.monotonic() + 15.0\n"
        "while not go.exists():\n"
        "    if time.monotonic() >= deadline:\n"
        "        sys.exit(2)\n"
        "    time.sleep(0.01)\n"
        "state = load_or_init_personal(cfg.libraries_dir)\n"
        "print(json.dumps({'snapshot_id': state.snapshot.snapshot_id}))\n",
        encoding="utf-8",
    )

    go_file = tmp_path / "go-personal"
    procs = []
    readies = []
    try:
        for idx in range(4):
            ready_file = tmp_path / f"ready-{idx}"
            readies.append(ready_file)
            procs.append(
                subprocess.Popen(
                    [sys.executable, str(auto_script), str(cfg_path), str(ready_file), str(go_file)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=_clean_env(),
                )
            )
        _wait_for_files(readies, procs)
        go_file.write_text("go", encoding="utf-8")

        snapshot_ids = []
        for proc in procs:
            out, err = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"stderr={err}"
            snapshot_ids.append(json.loads(out)["snapshot_id"])
    finally:
        _terminate_procs(procs)
    assert len(set(snapshot_ids)) == 1
    cfg = load_config(cfg_path)
    snapshots_on_disk = list((cfg.libraries_dir / "personal" / "snapshots").glob("*.json"))
    assert len(snapshots_on_disk) == 1

    init_script = tmp_path / "race_init.py"
    init_script.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "from dreamskill import DataError, init, load_config\n"
        "cfg = load_config(sys.argv[1])\n"
        "ready = Path(sys.argv[2])\n"
        "go = Path(sys.argv[3])\n"
        "ready.write_text('1', encoding='utf-8')\n"
        "deadline = time.monotonic() + 15.0\n"
        "while not go.exists():\n"
        "    if time.monotonic() >= deadline:\n"
        "        sys.exit(2)\n"
        "    time.sleep(0.01)\n"
        "try:\n"
        "    state = init(cfg, library_id='team')\n"
        "    print(json.dumps({'ok': True, 'snapshot_id': state.snapshot.snapshot_id}))\n"
        "except DataError as exc:\n"
        "    print(json.dumps({'ok': False, 'error': str(exc)}))\n",
        encoding="utf-8",
    )
    go_init = tmp_path / "go-init"
    init_procs = []
    init_readies = []
    try:
        for idx in range(3):
            rf = tmp_path / f"init-ready-{idx}"
            init_readies.append(rf)
            init_procs.append(
                subprocess.Popen(
                    [sys.executable, str(init_script), str(cfg_path), str(rf), str(go_init)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=_clean_env(),
                )
            )
        _wait_for_files(init_readies, init_procs)
        go_init.write_text("go", encoding="utf-8")
        outcomes = []
        for proc in init_procs:
            out, err = proc.communicate(timeout=15)
            assert proc.returncode == 0, f"stderr={err}"
            outcomes.append(json.loads(out))
    finally:
        _terminate_procs(init_procs)
    assert sum(1 for item in outcomes if item["ok"]) == 1
    assert sum(1 for item in outcomes if not item["ok"]) == 2
    assert len(list((cfg.libraries_dir / "team" / "snapshots").glob("*.json"))) == 1


def test_named_library_across_processes(tmp_path):
    """Live verification: two OS processes coordinate lock, atomic publish, and old/new snapshot reads."""
    cfg_path = _minimal_config(tmp_path)
    cfg = load_config(cfg_path)
    seed = _write_skill_file(tmp_path / "weekly.md", SKILL_REPORT_V1)
    initial = init(cfg, library_id="work", skill_files={"weekly": seed})

    locked_flag = tmp_path / "locked"
    release_flag = tmp_path / "release"
    writer_script = tmp_path / "writer_proc.py"
    writer_script.write_text(
        "import asyncio, json, sys, time\n"
        "from pathlib import Path\n"
        "from dreamskill import LibrarySnapshot, LibraryState, SkillVersion, load_config\n"
        "from dreamskill.storage.library import learning_writer\n"
        "cfg = load_config(sys.argv[1])\n"
        "locked_flag = Path(sys.argv[2])\n"
        "release_flag = Path(sys.argv[3])\n"
        "async def run():\n"
        "    with learning_writer(cfg.libraries_dir, 'work') as writer:\n"
        "        locked_flag.write_text(writer.initial.snapshot.snapshot_id, encoding='utf-8')\n"
        "        deadline = time.monotonic() + 15.0\n"
        "        while not release_flag.exists():\n"
        "            if time.monotonic() >= deadline:\n"
        "                sys.exit(2)\n"
        "            time.sleep(0.01)\n"
        "        v2 = SkillVersion(\n"
        "            skill_id='weekly',\n"
        "            version='v2',\n"
        "            name='Weekly Report',\n"
        "            description='Use when writing weekly status updates for a manager.',\n"
        "            content='Lead with conclusion, keep key numbers, and list blockers last.',\n"
        "        )\n"
        "        working = LibraryState(\n"
        "            snapshot=LibrarySnapshot(\n"
        "                library_id='work',\n"
        "                snapshot_id='working',\n"
        "                parent_snapshot_id=writer.initial.snapshot.snapshot_id,\n"
        "                source_run_id='learn-proc-1',\n"
        "                skills={'weekly': 'v2'},\n"
        "            ),\n"
        "            skills=[v2],\n"
        "        )\n"
        "        published = await writer.publish(working, run_id='learn-proc-1')\n"
        "        print(json.dumps({'snapshot_id': published.snapshot.snapshot_id}))\n"
        "asyncio.run(run())\n",
        encoding="utf-8",
    )

    reader_script = tmp_path / "reader_proc.py"
    reader_script.write_text(
        "import json, sys\n"
        "from dreamskill import DataError, load_config, read_library\n"
        "from dreamskill.storage.library import learning_writer\n"
        "cfg = load_config(sys.argv[1])\n"
        "mode = sys.argv[2]\n"
        "if mode == 'contend_and_read':\n"
        "    try:\n"
        "        with learning_writer(cfg.libraries_dir, 'work'):\n"
        "            contended = False\n"
        "    except DataError as exc:\n"
        "        contended = 'already has a learning writer' in str(exc)\n"
        "    cur = read_library(cfg, library_id='work')\n"
        "    print(json.dumps({\n"
        "        'contended': contended,\n"
        "        'snapshot_id': cur.snapshot.snapshot_id,\n"
        "        'version': cur.skills[0].version,\n"
        "    }))\n"
        "elif mode == 'verify_published':\n"
        "    old_id = sys.argv[3]\n"
        "    cur = read_library(cfg, library_id='work')\n"
        "    old = read_library(cfg, library_id='work', snapshot_id=old_id)\n"
        "    with learning_writer(cfg.libraries_dir, 'work') as writer:\n"
        "        reacquired = writer.initial.snapshot.snapshot_id == cur.snapshot.snapshot_id\n"
        "    print(json.dumps({\n"
        "        'current_snapshot_id': cur.snapshot.snapshot_id,\n"
        "        'parent_snapshot_id': cur.snapshot.parent_snapshot_id,\n"
        "        'source_run_id': cur.snapshot.source_run_id,\n"
        "        'current_version': cur.skills[0].version,\n"
        "        'current_content': cur.skills[0].content,\n"
        "        'old_snapshot_id': old.snapshot.snapshot_id,\n"
        "        'old_version': old.skills[0].version,\n"
        "        'old_content': old.skills[0].content,\n"
        "        'reacquired': reacquired,\n"
        "    }))\n",
        encoding="utf-8",
    )

    writer_proc = subprocess.Popen(
        [sys.executable, str(writer_script), str(cfg_path), str(locked_flag), str(release_flag)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_clean_env(),
    )
    try:
        _wait_for_files([locked_flag], [writer_proc])

        mid = subprocess.run(
            [sys.executable, str(reader_script), str(cfg_path), "contend_and_read"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
            env=_clean_env(),
        )
        mid_data = json.loads(mid.stdout)
        assert mid_data == {
            "contended": True,
            "snapshot_id": initial.snapshot.snapshot_id,
            "version": "v1",
        }

        release_flag.write_text("go", encoding="utf-8")
        writer_out, writer_err = writer_proc.communicate(timeout=15)
        assert writer_proc.returncode == 0, f"writer failed: {writer_err}"
        published_id = json.loads(writer_out)["snapshot_id"]
    finally:
        _terminate_procs([writer_proc])

    after = subprocess.run(
        [sys.executable, str(reader_script), str(cfg_path), "verify_published", initial.snapshot.snapshot_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        env=_clean_env(),
    )
    after_data = json.loads(after.stdout)
    assert after_data["current_snapshot_id"] == published_id
    assert after_data["parent_snapshot_id"] == initial.snapshot.snapshot_id
    assert after_data["source_run_id"] == "learn-proc-1"
    assert after_data["current_version"] == "v2"
    assert "list blockers last" in after_data["current_content"]
    assert after_data["old_snapshot_id"] == initial.snapshot.snapshot_id
    assert after_data["old_version"] == "v1"
    assert after_data["old_content"] == "Lead with the conclusion and preserve key metrics."
    assert after_data["reacquired"] is True

    tampered = SkillVersion(
        skill_id="weekly",
        version="v2",
        name="Weekly Report",
        description="Changed without version bump",
        content="Tampered content",
    )
    bad_working = LibraryState(
        snapshot=LibrarySnapshot(
            library_id="work",
            snapshot_id="working",
            parent_snapshot_id=published_id,
            source_run_id="learn-bad",
            skills={"weekly": "v2"},
        ),
        skills=[tampered],
    )
    with learning_writer(cfg.libraries_dir, "work") as writer:
        with pytest.raises(DataError, match="immutable"):
            asyncio.run(writer.publish(bad_working, run_id="learn-bad"))


def test_flock_released_after_writer_crash_and_exception(tmp_path):
    cfg_path = _minimal_config(tmp_path)
    cfg = load_config(cfg_path)
    init(cfg, library_id="crash-lib")

    with pytest.raises(RuntimeError, match="boom"):
        with learning_writer(cfg.libraries_dir, "crash-lib"):
            raise RuntimeError("boom")
    with learning_writer(cfg.libraries_dir, "crash-lib"):
        pass

    locked = tmp_path / "crash-locked"
    holder = tmp_path / "hold_lock.py"
    holder.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "from dreamskill import load_config\n"
        "from dreamskill.storage.library import learning_writer\n"
        "cfg = load_config(sys.argv[1])\n"
        "with learning_writer(cfg.libraries_dir, 'crash-lib'):\n"
        "    Path(sys.argv[2]).write_text('held', encoding='utf-8')\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(holder), str(cfg_path), str(locked)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_clean_env(),
    )
    try:
        _wait_for_files([locked], [proc])
        with pytest.raises(DataError, match="already has a learning writer"):
            with learning_writer(cfg.libraries_dir, "crash-lib"):
                pass
        proc.kill()
        proc.wait(timeout=5)
    finally:
        _terminate_procs([proc])

    with learning_writer(cfg.libraries_dir, "crash-lib") as writer:
        assert writer.initial.snapshot.library_id == "crash-lib"
