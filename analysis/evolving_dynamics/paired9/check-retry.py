"""Check the retry summary on a local synthetic terminal cell without any requests."""

from tempfile import TemporaryDirectory
from pathlib import Path
from reconcile import reconcile
from metrics import COUNTS
from states import read, write_json

with TemporaryDirectory() as name:
    root = Path(name)
    tag = "demo/u01/p040"
    cell = root / tag
    state = dict(method="demo", alias="u01", level=3, terminal=2, learning=1)
    old = dict(
        status="failed",
        completed=["s0", "t1"],
        unexecuted=[],
        directory="attempt",
        initial_version="1",
        frozen_version="1",
        errors=[dict(session_id="t2")],
    )
    row = dict(
        old,
        status="completed",
        completed=["s0", "t1", "t2"],
        directory="new",
        errors=[],
        costs={},
        attempts=[old],
    )
    original = dict(failed=[tag, "other"], time="t", stopped=False)
    for folder in [
        root / "logs",
        cell / "attempt/resume-input",
        cell / "new/environment/report",
    ]:
        folder.mkdir(parents=True)
    for folder in (root, cell):
        (folder / ".run.lock").touch()
    write_json(root / "study.json", dict(participants=[state]))
    write_json(root / "finished.json", original)
    write_json(cell / "attempt/resume-input/run.json", dict(trajectories=[old]))
    write_json(cell / "attempt/resume-input/review.json", dict())
    write_json(cell / "run.json", dict(trajectories=[row]))
    (cell / "attempt/calls.jsonl").write_bytes(b"prior\n")
    (cell / "new/calls.jsonl").write_bytes(b"prior\nnew\n")
    report = dict(
        score_status="completed",
        run_status="completed",
        terminal=dict(dict.fromkeys(COUNTS, 2), planned=2, completed=2, avg_turns=1),
    )
    path = cell / "new/environment/report/report.json"
    write_json(path, dict(report, score_status="incomplete"))
    reconcile(root, [tag])
    assert read(root / "finished.json") == original
    write_json(path, report)
    reconcile(root, [tag])
    reconcile(root, [tag])
    assert read(root / "logs/finished-original.json") == original
    result = read(root / "finished.json")
    assert result["failed"] == ["other"] and result["recovered"] == [tag]
    print("Unscored, recovered, unchanged, backup and idempotent recheck verified")
