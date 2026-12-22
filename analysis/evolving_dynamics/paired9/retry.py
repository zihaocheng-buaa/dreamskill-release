"""Manually resume reviewed, paused terminal cells of the paired9 study."""

import argparse
import asyncio
import fcntl
import json
import shutil
from contextlib import ExitStack
from hashlib import sha256

from dreamskill_eval import checkpoint, recovery, runner
from eval.recorder import utc_timestamp, write_json
from execution import cell_manifest, seed_for
from launch import OUT, PROBES, ROUNDS, base, plan9, spec
from metrics import measurement
from states import digest, read


def prepare(plan, item, point, fp, expected):
    method = item["method"]
    output = OUT / method / item["alias"]
    root = output / point
    seed, meta = seed_for(base(item), output, item, point)
    assert digest(seed) == meta["sha256"]
    case = next(
        c
        for c in plan.cases
        if (c.user_id, c.level) == (item["case"]["user_id"], item["case"]["level"])
    )
    manifest = cell_manifest(root, plan, case, item, point, meta, fp)
    original = read(root / "run.json")
    (old,) = original["trajectories"]
    assert original["status"] == old["status"] == "failed" and original["closed_at"]
    assert old["directory"] == expected and old["recovery"]["status"] == "paused"
    assert original["study"] == manifest["study"] and original["auto_recover"]
    before = root / old["directory"]
    assert not recovery.pending(before)
    # A retry that never finished a session has no checkpoint of its own.
    # Read exactly the boundary the SDK will restore in previous_checkpoint.
    saved = next(
        root / attempt["directory"] / "checkpoint.json"
        for attempt in (old, *reversed(old["attempts"]))
        if (root / attempt["directory"] / "checkpoint.json").is_file()
    )
    ck = read(saved)
    assert not ck["pending"] and ck["completed"] == old["completed"]
    assert old["initial_version"] == ck["initial_version"] == meta["version"]
    assert ck["version"] == ck["frozen_version"] == old["frozen_version"]
    if point in PROBES:
        assert ck["version"] == meta["version"]
    elif point in ("e02", "e03"):
        assert ck["version"] == read(root / "handoff.json")["version"]
    n = len(old["completed"]) - len(case.learning_session_ids)
    assert 0 <= n < len(case.terminal_session_ids)
    (error,) = old["errors"]
    # The runner removes the active session from unexecuted when it starts.
    remaining = [error["session_id"], *old["unexecuted"]]
    assert old["completed"] + remaining == manifest["trajectories"][0]["unexecuted"]
    assert error["phase"] == "terminal" and remaining == list(
        case.terminal_session_ids[n:]
    )
    assert error["stage"] == "step" and error["reason"] == "simulator_error"
    calls = (before / "calls.jsonl").read_bytes()
    assert calls.endswith(b"\n")
    history = [json.loads(line) for line in calls.splitlines()]
    assert not any(c["outcome_unknown"] for c in history)
    last = history[-1]
    assert last["status"] == "failed" and last["error"] == "ValueError"
    assert (
        last["role"] in {"rubric_check", "reply_generation"}
        and last["status_code"] == 200
    )
    assert last["session_id"] == error["session_id"] and last["turn"] == error["turn"]
    assert (
        last["response"]["model_check"] == "matched"
        and last["response"]["finish_reason"] == "stop"
    )
    # Select the SDK's explicit manual-resume policy for this checkpoint only.
    # Preserve normal attempt accounting and request behavior during execution.
    manifest["auto_recover"] = False
    checkpoint.resume_rows(root, manifest)
    manifest["auto_recover"] = True
    (row,) = manifest["trajectories"]
    assert (
        row["status"] == "queued"
        and row["attempts"][-1]["directory"] == old["directory"]
    )
    assert not (root / row["directory"]).exists()
    print(
        root.relative_to(OUT),
        "verified terminal",
        n,
        "confirmed,",
        len(remaining),
        "remaining",
        len(history),
        "previous attempts",
    )
    return root, manifest, case, old, calls, remaining


async def execute(exp, plan, secrets, root, manifest, case, old, calls, remaining):
    def progress(event):
        write_json(root / "progress.json", event)

    tag = str(root.relative_to(OUT))
    archive = root / old["directory"] / "resume-input"
    archive.mkdir()
    for name in ["run.json", "progress.json"]:
        shutil.copyfile(root / name, archive / name)
    write_json(
        archive / "review.json",
        dict(
            at=utc_timestamp(),
            previous=old["directory"],
            boundary=len(old["completed"]),
            prior_calls_sha256=sha256(calls).hexdigest(),
        ),
    )
    print(utc_timestamp(), "resume", tag)
    await runner._schedule(
        root, manifest, [(old["method"], case, 1)], exp, plan, secrets, progress, None
    )
    (row,) = manifest["trajectories"]
    current = (root / row["directory"] / "calls.jsonl").read_bytes()
    assert current.startswith(calls)
    added = [json.loads(line) for line in current[len(calls) :].splitlines()]
    assert all(c["phase"] == "terminal" and c["session_id"] in remaining for c in added)
    print(utc_timestamp(), tag, row["status"], len(added), "new calls")
    if row["status"] != "completed":
        return False
    assert row["completed"] == old["completed"] + remaining
    assert (
        row["initial_version"] == old["initial_version"]
        and row["frozen_version"] == old["frozen_version"]
    )
    assert not any(c["outcome_unknown"] for c in added)
    s = next(
        s
        for s in read(OUT / "study.json")["participants"]
        if s["alias"] == root.parent.name and s["method"] == row["method"]
    )
    assert measurement(OUT, s, root.name)["status"] == "completed"
    print(utc_timestamp(), tag, "verified all scores and preserved call history")
    return True


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "targets", nargs="+", help="method/alias/point/previous-attempt"
    )
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args()
    if not __debug__ or (OUT / "STOP").exists():
        raise ValueError("Retry disabled")
    with ExitStack() as stack:
        if args.allow_paid:
            for target in sorted(set(args.targets)):
                method, alias, point, _ = target.split("/")
                root = OUT / method / alias / point
                assert (
                    root.resolve().is_relative_to(OUT.resolve())
                    and (root / "run.json").is_file()
                )
                print(utc_timestamp(), "acquiring", root.relative_to(OUT))
                handle = stack.enter_context((root / ".run.lock").open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX)
        if (OUT / "STOP").exists():
            raise ValueError("Retry disabled")
        await run_reviewed(args)


async def run_reviewed(args):
    exp, plan, items, secrets = plan9()
    study = OUT / "study.json"
    current = json.loads(json.dumps(spec(plan, items)))
    original = read(study)
    if current != original:
        raise ValueError(
            "Changed preflight fields: "
            + str([k for k in current if current[k] != original[k]])
        )
    fp = sha256(study.read_bytes()).hexdigest()
    jobs = []
    for target in args.targets:
        method, alias, point, attempt = target.split("/")
        item = next(i for i in items if i["alias"] == alias and i["method"] == method)
        assert point in (*PROBES, *ROUNDS)
        root = OUT / method / alias / point
        assert (root / "run.json").is_file()
        jobs.append(prepare(plan, item, point, fp, attempt))
    assert len({job[0] for job in jobs}) == len(jobs)
    if args.allow_paid:
        results = await asyncio.gather(
            *(execute(exp, plan, secrets, *j) for j in jobs), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if not all(results):
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
