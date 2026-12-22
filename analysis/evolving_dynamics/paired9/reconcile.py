"""Reconcile the original launcher's failure list with manually resumed terminal cells."""

import argparse
import fcntl
from contextlib import ExitStack

from eval.recorder import utc_timestamp, write_json
from metrics import measurement
from states import HERE, read


def inspect(root, targets):
    specs = {
        (s["method"], s["alias"]): s for s in read(root / "study.json")["participants"]
    }
    recovered = []
    for target in targets:
        method, alias, point = target.split("/")
        folder = root / target
        (current,) = read(folder / "run.json")["trajectories"]
        previous = current["attempts"][-1]
        saved = folder / previous["directory"] / "resume-input"
        if not (saved / "review.json").is_file():
            continue
        (old,) = read(saved / "run.json")["trajectories"]
        assert old["status"] == "failed" and old["directory"] == previous["directory"]
        if measurement(root, specs[method, alias], point)["status"] != "completed":
            continue
        assert (
            current["completed"]
            == old["completed"] + [old["errors"][0]["session_id"]] + old["unexecuted"]
        )
        assert current["frozen_version"] == old["frozen_version"]
        assert current["initial_version"] == old["initial_version"]
        calls = (folder / current["directory"] / "calls.jsonl").read_bytes()
        assert calls.startswith((saved.parent / "calls.jsonl").read_bytes())
        recovered.append(target)
    return recovered


def reconcile(root, targets):
    # The original study keeps failures in memory until the last worker exits.
    with ExitStack() as locks:
        for folder in [root, *(root / target for target in sorted(set(targets)))]:
            stream = locks.enter_context((folder / ".run.lock").open("r"))
            fcntl.flock(stream, fcntl.LOCK_EX)
        marker = root / "finished.json"
        summary = read(marker)
        recovered = inspect(root, [t for t in targets if t in summary["failed"]])
        if recovered:
            backup = root / "logs" / "finished-original.json"
            if not backup.exists():
                with backup.open("xb") as f:
                    f.write(marker.read_bytes())
            summary.setdefault("recovered", []).extend(recovered)
            summary["failed"] = [t for t in summary["failed"] if t not in recovered]
            summary["rechecked_at"] = utc_timestamp()
            write_json(marker, summary)
        print(
            "Verified completed retries",
            recovered,
            "remaining failures",
            summary["failed"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="+")
    parser.add_argument("--after-run", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Requires normal validation")
    root = HERE / "runs/deepseek/evo9-1221"
    if args.after_run:
        reconcile(root, args.targets)
    else:
        print("Verified completed retries", inspect(root, args.targets))
