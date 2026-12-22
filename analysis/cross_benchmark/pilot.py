import subprocess
from pathlib import Path

import dreamskill

from pilot_core import HERE, digest
from prepare_pilots import verify as verify_revision
from settings import MODEL, QWEN


def plan(name, root, jobs):
    if name != "perma":
        raise ValueError(name)
    repo = root / "src" / "PERMA"
    commit = verify_revision(root, name)
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "-uno"]):
        raise RuntimeError("upstream modified")
    hashes = {}
    for folder in [Path(dreamskill.__file__).parent, HERE / name]:
        for path in sorted(folder.rglob("*.py")):
            hashes[str(path)] = digest(path)
    for f in ("pilot.py", "pilot_core.py", "pilot_check.py", "prepare_pilots.py", "settings.py", "relay.py"):
        hashes[f] = digest(HERE / f)
    for path in sorted((root / "data").rglob("*.json")):
        hashes[str(path)] = digest(path)
    return dict(
        benchmark=name,
        revision=commit,
        files=hashes,
        jobs=list(jobs),
        model=MODEL,
        judge=QWEN,
        temperature=1,
        judge_effort="high",
        thinking=False,
        decision_mode="joint_history",
        verification=False,
    )
