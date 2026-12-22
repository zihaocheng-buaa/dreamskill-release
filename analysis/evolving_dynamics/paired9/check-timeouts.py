"""Verify timeout checkpoints offline. Never replay inference or change active runs."""

import json
from hashlib import sha256

from dreamskill_eval import checkpoint
from eval.recorder import utc_timestamp, write_json
from execution import cell_manifest, seed_for
from launch import OUT, base, plan9, spec
from states import digest, read


def review(plan, item, case, point, fp, root, old):
    attempt = root / old["directory"]
    (pending,) = list(attempt.glob("pending-*.json"))
    assert not (attempt / "no-checkpoint.json").exists()
    assert old["status"] == "failed" and old["recovery"]["status"] == "paused"
    assert old["recovery"]["reason"] == "outcome_unknown"
    (error,) = old["errors"]
    calls = (attempt / "calls.jsonl").read_bytes()
    assert calls.endswith(b"\n")
    (unknown,) = [
        c for c in map(json.loads, calls.splitlines()) if c["outcome_unknown"]
    ]
    assert (
        unknown["sent"]
        and unknown["status_code"] is None
        and unknown["status"] == "failed"
    )
    assert (
        unknown["error"] == "TimeoutError" and unknown["usage"]["status"] == "unknown"
    )
    assert unknown["request"]["model"] == "deepseek-v4.1-flash-tencent"
    assert all(unknown[k] == value for k, value in read(pending).items())
    seed, meta = seed_for(base(item), root.parent, item, point)
    assert digest(seed) == meta["sha256"]
    manifest = cell_manifest(root, plan, case, item, point, meta, fp)
    ck = read(attempt / "checkpoint.json")
    assert ck["completed"] == old["completed"] and not ck["pending"]
    assert ck["initial_version"] == old["initial_version"] == meta["version"]
    assert ck["frozen_version"] == old["frozen_version"]
    assert (root / ck["workspace"]).is_dir()
    for journal, offset in ck["offsets"].items():
        assert (attempt / (journal + ".jsonl")).stat().st_size >= offset
    expected = manifest["trajectories"][0]["unexecuted"]
    assert old["completed"] + [error["session_id"]] + old["unexecuted"] == expected
    terminal = error["phase"] == "terminal"
    assert terminal == (len(old["completed"]) >= len(case.learning_session_ids))
    if terminal:
        assert ck["version"] == ck["frozen_version"]
    else:
        assert point == "e04" and ck["frozen_version"] is None
    manifest["auto_recover"] = False
    checkpoint.resume_rows(root, manifest)
    (candidate,) = manifest["trajectories"]
    assert (
        candidate["status"] == "queued"
        and candidate["attempts"][-1]["directory"] == old["directory"]
    )
    return dict(
        target=str(root.relative_to(OUT)),
        attempt=old["directory"],
        phase=error["phase"],
        confirmed=len(old["completed"]),
        remaining=len(expected) - len(old["completed"]),
        remaining_learning=max(
            len(case.learning_session_ids) - len(old["completed"]), 0
        ),
        checkpoint_sha256=sha256(
            (attempt / "checkpoint.json").read_bytes()
        ).hexdigest(),
        journal_sha256=sha256(calls).hexdigest(),
        role=unknown["role"],
        started_at=unknown["started_at"],
        request_sha256=unknown["request"]["sha256"],
        call_id=unknown["call_id"],
        billing="unknown",
    )


def main():
    assert __debug__
    _, plan, items, _ = plan9()
    study = OUT / "study.json"
    assert json.loads(json.dumps(spec(plan, items))) == read(study)
    fp = sha256(study.read_bytes()).hexdigest()
    pending = []
    for item in items:
        case = next(
            c
            for c in plan.cases
            if (c.user_id, c.level) == (item["case"]["user_id"], item["case"]["level"])
        )
        for path in sorted((OUT / item["method"] / item["alias"]).glob("*/run.json")):
            cell = read(path)
            (old,) = cell["trajectories"]
            if (
                cell["status"] == "failed"
                and old.get("recovery", {}).get("reason") == "outcome_unknown"
            ):
                audit = review(plan, item, case, path.parent.name, fp, path.parent, old)
                print(
                    audit["target"],
                    audit["phase"],
                    audit["confirmed"],
                    audit["remaining"],
                    audit["role"],
                )
                pending.append(audit)
    write_json(
        OUT / "logs" / "timeout-review.json",
        dict(at=utc_timestamp(), study_sha256=fp, rows=pending),
    )
    print(
        len(pending),
        "checkpoint boundaries verified offline, remaining sessions",
        sum(r["remaining"] for r in pending),
    )


if __name__ == "__main__":
    main()
