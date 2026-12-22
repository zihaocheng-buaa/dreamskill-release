"""Immutable named skill libraries, shared SKILL.md parsing, POSIX flock, and atomic snapshots."""

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import frontmatter
from frontmatter.default_handlers import YAMLHandler
from pydantic import TypeAdapter, ValidationError
import yaml

from dreamskill.config import AppConfig, DataError, _UniqueKeyLoader
from dreamskill.contracts.library import (
    CurrentSnapshot,
    LibrarySnapshot,
    LibraryState,
    SkillMetadata,
    SkillVersion,
    StorageID,
)
from dreamskill.storage.runs import write_json

DEFAULT_LIBRARY_ID = "personal"


class LibraryExistsError(DataError):
    """Raised when attempting to initialize a library directory that already exists."""


class _SkillYAMLHandler(YAMLHandler):
    def load(self, fm: str, **kwargs):
        return yaml.load(fm, Loader=_UniqueKeyLoader)


def storage_id(value: str) -> str:
    try:
        return TypeAdapter(StorageID).validate_python(value)
    except ValidationError as exc:
        raise DataError(f"invalid storage identifier: {exc}") from exc


def render_skill(skill: SkillVersion) -> str:
    return frontmatter.dumps(
        frontmatter.Post(skill.content, name=skill.name, description=skill.description)
    ) + "\n"


def parse_skill(raw: bytes, skill_id: str, version: str) -> SkillVersion:
    """Validate and parse SKILL.md bytes into a SkillVersion; shared by init, reads, and FixedSkill."""
    if not isinstance(raw, (bytes, bytearray)):
        raise DataError(f"invalid SKILL.md for {skill_id}/{version}: expected bytes")
    try:
        text = bytes(raw).decode("utf-8")
        post = frontmatter.loads(text, handler=_SkillYAMLHandler())
        return SkillVersion(
            skill_id=skill_id,
            version=version,
            name=post.get("name"),
            description=post.get("description"),
            content=post.content,
        )
    except (UnicodeError, ValueError, TypeError, yaml.YAMLError, DataError) as exc:
        raise DataError(f"invalid SKILL.md for {skill_id}/{version}: {exc}") from exc


def _read(path: Path, model):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def bad_constant(token: str):
        raise ValueError(f"invalid JSON constant: {token}")

    return model.model_validate(
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=bad_constant)
    )


def load_library(
    libraries_dir: str | Path,
    library_id: str,
    *,
    snapshot_id: str | None = None,
) -> LibraryState:
    """Read current pointer once (or an explicit historical snapshot) and verify every skill checksum."""
    library_id = storage_id(library_id)
    root = Path(libraries_dir) / library_id
    try:
        if snapshot_id is None:
            current = _read(root / "current.json", CurrentSnapshot)
            if current.library_id != library_id:
                raise ValueError("current pointer library_id differs from requested library")
            snapshot_id = current.snapshot_id
        snapshot_id = storage_id(snapshot_id)
        snapshot = _read(root / "snapshots" / f"{snapshot_id}.json", LibrarySnapshot)
        if snapshot.library_id != library_id or snapshot.snapshot_id != snapshot_id:
            raise ValueError("snapshot identity differs from requested library/snapshot")
        skills = []
        for skill_id, version in snapshot.skills.items():
            folder = root / "skills" / skill_id / "versions" / version
            metadata = _read(folder / "metadata.json", SkillMetadata)
            raw = (folder / "SKILL.md").read_bytes()
            if metadata.skill_id != skill_id or metadata.version != version:
                raise ValueError("skill metadata differs from snapshot version reference")
            if metadata.skill_sha256 != hashlib.sha256(raw).hexdigest():
                raise ValueError(f"SKILL.md checksum differs for {skill_id}/{version}")
            skills.append(parse_skill(raw, skill_id, version))
        return LibraryState(snapshot=snapshot, skills=skills)
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, DataError) as exc:
        raise DataError(f"library {library_id!r} could not be read: {exc}") from exc


def initialize_library(
    libraries_dir: str | Path,
    library_id: str,
    *,
    skill_files: Mapping[str, str | Path] | None = None,
) -> LibraryState:
    """Explicitly initialize an empty or seeded named library at v1 without overwriting."""
    library_id = storage_id(library_id)
    libraries_root = Path(libraries_dir)
    target = libraries_root / library_id
    if target.exists() or target.is_symlink():
        raise LibraryExistsError(f"library already exists; refusing to reinitialize: {target}")
    seed_map = dict(skill_files) if skill_files is not None else {}
    raw_skills: dict[str, bytes] = {}
    try:
        for skill_id, path in seed_map.items():
            storage_id(skill_id)
            raw = Path(path).read_bytes()
            parse_skill(raw, skill_id, "v1")
            raw_skills[skill_id] = raw
        snapshot = LibrarySnapshot(
            library_id=library_id,
            snapshot_id=f"snapshot-{uuid.uuid4().hex}",
            parent_snapshot_id=None,
            source_run_id=None,
            skills={sid: "v1" for sid in raw_skills},
        )
        libraries_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".library-", dir=libraries_root) as temporary:
            staging = Path(temporary) / library_id
            (staging / "snapshots").mkdir(parents=True)
            for skill_id, raw in raw_skills.items():
                folder = staging / "skills" / skill_id / "versions" / "v1"
                folder.mkdir(parents=True)
                (folder / "SKILL.md").write_bytes(raw)
                metadata = SkillMetadata(
                    skill_id=skill_id,
                    version="v1",
                    parent_version=None,
                    source_run_id=None,
                    skill_sha256=hashlib.sha256(raw).hexdigest(),
                )
                (folder / "metadata.json").write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
            (staging / "snapshots" / f"{snapshot.snapshot_id}.json").write_text(
                snapshot.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            current = CurrentSnapshot(library_id=library_id, snapshot_id=snapshot.snapshot_id)
            (staging / "current.json").write_text(current.model_dump_json(indent=2) + "\n", encoding="utf-8")
            initial = load_library(temporary, library_id)
            if target.exists() or target.is_symlink():
                raise LibraryExistsError(f"library appeared during initialization: {target}")
            try:
                staging.rename(target)
            except OSError as exc:
                if exc.errno in {errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR}:
                    raise LibraryExistsError(f"library appeared during initialization: {target}") from exc
                raise
        return initial
    except LibraryExistsError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, DataError) as exc:
        raise DataError(f"library {library_id!r} initialization failed: {exc}") from exc


def _initialize_personal_if_absent(libraries_root: Path) -> LibraryState | None:
    target = libraries_root / DEFAULT_LIBRARY_ID
    if not target.exists() and not target.is_symlink():
        try:
            return initialize_library(libraries_root, DEFAULT_LIBRARY_ID)
        except LibraryExistsError:
            pass
    return None


def load_or_init_personal(libraries_dir: str | Path) -> LibraryState:
    """Auto-create absent personal library (race-safe); never overwrite a damaged personal directory."""
    libraries_root = Path(libraries_dir)
    return _initialize_personal_if_absent(libraries_root) or load_library(libraries_root, DEFAULT_LIBRARY_ID)


def init(
    config: AppConfig,
    *,
    library_id: str = DEFAULT_LIBRARY_ID,
    skill_files: Mapping[str, str | Path] | None = None,
) -> LibraryState:
    """Public entrypoint: initialize a named skill library under config.workspace without model credentials."""
    return initialize_library(config.libraries_dir, library_id, skill_files=skill_files)


def read_library(
    config: AppConfig,
    *,
    library_id: str = DEFAULT_LIBRARY_ID,
    snapshot_id: str | None = None,
) -> LibraryState:
    """Public read-only entrypoint: read current or historical snapshot without auto-creating any library."""
    return load_library(config.libraries_dir, library_id, snapshot_id=snapshot_id)


@contextmanager
def learning_writer(
    libraries_dir: str | Path,
    library_id: str,
    *,
    auto_init_personal: bool = False,
):
    """Hold one non-blocking POSIX flock for the entire learning batch, including atomic publication.

    The lock file stays in place so waiting processes always lock the same inode.
    Closing the descriptor (including on crash) releases the OS lock.
    """
    library_id = storage_id(library_id)
    libraries_root = Path(libraries_dir)
    root = libraries_root / library_id
    if auto_init_personal and library_id == DEFAULT_LIBRARY_ID:
        _initialize_personal_if_absent(libraries_root)
    if not root.is_dir():
        raise DataError(f"library {library_id!r} does not exist: {root}")
    try:
        lock = (root / ".learning.lock").open("a")
    except OSError as exc:
        raise DataError(f"library {library_id!r} lock could not be opened: {exc}") from exc
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DataError(f"library {library_id!r} already has a learning writer") from exc
        try:
            yield LibraryWriter(root, load_library(libraries_root, library_id))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class LibraryWriter:
    """Exclusive publication handle owned by learning_writer's context."""

    def __init__(self, root: Path, initial: LibraryState):
        self.root, self.initial = root, initial

    async def publish(
        self, working: LibraryState, *, run_id: str, intermediate_skills: Sequence[SkillVersion] = (),
    ) -> LibraryState:
        """Publish the final mapping and preserve adopted parent versions in batch order."""
        await asyncio.sleep(0)
        storage_id(run_id)
        initial = self.initial
        if working.snapshot.library_id != initial.snapshot.library_id:
            raise DataError("working library differs from publication target")
        if working == initial:
            return initial
        written = {skill.skill_id: skill for skill in initial.skills}
        snapshot = LibrarySnapshot(
            library_id=initial.snapshot.library_id,
            snapshot_id=f"snapshot-{uuid.uuid4().hex}",
            parent_snapshot_id=initial.snapshot.snapshot_id,
            source_run_id=run_id,
            skills=working.snapshot.skills,
            history=working.snapshot.history,
            episodes=working.snapshot.episodes,
        )
        with tempfile.TemporaryDirectory(prefix=".publication-", dir=self.root) as temporary:
            staging = Path(temporary)
            for skill in (*intermediate_skills, *working.skills):
                parent = written.get(skill.skill_id)
                if parent is not None and parent.version == skill.version:
                    if skill != parent:
                        raise DataError(
                            f"refusing to modify immutable skill version without version bump: {skill.skill_id}/{skill.version}"
                        )
                    continue
                folder = staging / skill.skill_id
                folder.mkdir()
                raw = render_skill(skill).encode("utf-8")
                (folder / "SKILL.md").write_bytes(raw)
                metadata = SkillMetadata(
                    skill_id=skill.skill_id,
                    version=skill.version,
                    parent_version=parent.version if parent else None,
                    source_run_id=run_id,
                    skill_sha256=hashlib.sha256(raw).hexdigest(),
                )
                write_json(folder / "metadata.json", metadata.model_dump(mode="json"))
                destination = self.root / "skills" / skill.skill_id / "versions" / skill.version
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise DataError(f"refusing to overwrite immutable skill version: {destination}")
                folder.rename(destination)
                written[skill.skill_id] = skill
                await asyncio.sleep(0)
            snapshot_path = self.root / "snapshots" / f"{snapshot.snapshot_id}.json"
            with snapshot_path.open("x", encoding="utf-8") as stream:
                stream.write(snapshot.model_dump_json(indent=2) + "\n")
            published = load_library(self.root.parent, snapshot.library_id, snapshot_id=snapshot.snapshot_id)
            current = CurrentSnapshot(library_id=snapshot.library_id, snapshot_id=snapshot.snapshot_id)
            pointer = staging / "current.json"
            write_json(pointer, current.model_dump(mode="json"))
            await asyncio.sleep(0)
            os.replace(pointer, self.root / "current.json")
        await asyncio.sleep(0)
        return published
