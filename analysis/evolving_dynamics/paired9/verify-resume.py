"""Audit the retry boundary and counters without reading user content or grading inputs."""

import json
import sys
from pathlib import Path

from states import HERE, read

root = HERE / "runs/deepseek/evo9-1221"
for target in sys.argv[1:]:
    assert Path(target).parent.parent.parent == Path(".")
    base = root / target
    (row,) = read(base / "run.json")["trajectories"]
    prior = base / row["attempts"][-1]["directory"]
    (original,) = read(prior / "resume-input/run.json")["trajectories"]
    active = base / row["directory"]
    calls = (prior / "calls.jsonl").read_bytes()
    now = (active / "calls.jsonl").read_bytes()
    assert now.startswith(calls)
    fresh = [
        json.loads(line)
        for line in now[len(calls) :].splitlines(keepends=True)
        if line.endswith(b"\n")
    ]
    remaining = [original["errors"][0]["session_id"], *original["unexecuted"]]
    assert fresh and fresh[0]["session_id"] == remaining[0]
    assert all(
        c["phase"] == "terminal"
        and c["session_id"] in remaining
        and not c["outcome_unknown"]
        for c in fresh
    )
    assert all(c["usage"]["status"] == "complete" for c in fresh if c["sent"])
    n = 0
    if (active / "checkpoint.json").is_file():
        updated = read(active / "checkpoint.json")
        assert updated["frozen_version"] == original["frozen_version"]
        n = len(updated["completed"]) - len(original["completed"])
        assert n >= 0 and updated["completed"] == original["completed"] + remaining[:n]
    last = json.loads(calls.splitlines()[-1])
    # A new dialogue can end successfully before it needs the same turn.
    assert n > 0 or any(
        c["role"] == last["role"]
        and c["session_id"] == remaining[0]
        and c["turn"] == last["turn"]
        and c["status"] == "succeeded"
        for c in fresh
    )
    print(
        target,
        "prior calls",
        len(calls.splitlines()),
        "new calls",
        len(fresh),
        "terminal advances",
        n,
        "last turn",
        fresh[-1]["turn"],
    )
