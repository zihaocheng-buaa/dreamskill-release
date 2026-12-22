"""Versioned local inputs shared by checkpoint preparation and the study runner."""

import hashlib
import shutil
from pathlib import Path

from eval.dataset import read_json as read
from eval.recorder import write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
POINTS = tuple(f"p{i:03}" for i in range(0, 101, 10))
EPOCHS = ("p100", "e02", "e03", "e04")


def digest(root):
    """Bind both relative paths and bytes. Empty directories carry no method data."""
    result = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {path}")
        if path.is_file():
            result.update(path.relative_to(root).as_posix().encode() + b"\0")
            result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def filtered_library(source, staging, state):
    """Copy only this snapshot and its referenced skill revisions."""
    library = Path("libraries") / state["library_id"]
    relative = library / "snapshots" / (state["snapshot_id"] + ".json")
    (staging / relative).parent.mkdir(parents=True)
    shutil.copyfile(source / relative, staging / relative)
    (staging / "runs").mkdir()
    for name, rev in read(staging / relative)["skills"].items():
        folder = library / "skills" / name / "versions" / rev
        (staging / folder).mkdir(parents=True)
        for part in ["SKILL.md", "metadata.json"]:
            shutil.copyfile(source / folder / part, staging / folder / part)


def save_seed(dest, method, state, source, origins=()):
    """Export only the method-facing state. Return how many older packages were required."""
    dest.mkdir(parents=True)
    workspace = dest / "workspace"
    workspace.mkdir()
    older = 0
    if method == "dreamskill":
        filtered_library(source, workspace, state)
    elif method == "skillnet_dsh":
        for rec in state["skills"].values():
            sub = Path(rec["path"]) / "SKILL.md"
            if sub.is_absolute() or ".." in sub.parts:
                raise ValueError("Invalid package path")
            prior = next(p for p in (source, *reversed(origins)) if (p / sub).is_file())
            older += int(prior != source)
            (workspace / sub).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(prior / sub, workspace / sub)
    elif method not in {"full_history", "autoskill"}:
        raise ValueError(method)
    write_json(dest / "state.json", state)
    return older
