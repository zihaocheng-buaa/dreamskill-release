"""Export each paid measurement once and construct the two curves from the same p100."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from paired import effects
from states import EPOCHS, POINTS, read

COUNTS = (
    "scored",
    "turn1_scored",
    "turn1_personalization_passed_items",
    "turn1_personalization_applicable_items",
    "turn1_task_passed_items",
    "turn1_task_applicable_items",
    "passed",
    "penalized_turns",
)


def save_csv(path, records):
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)
    Path(stream.name).replace(path)


def measurement(root, spec, point):
    level = f"L{spec['level']}"
    source = root / spec["method"] / spec["alias"] / point
    out = dict(
        method=spec["method"],
        alias=spec["alias"],
        level=level,
        point=point,
        cumulative_learning=(
            spec["learning"] * int(point[1:]) // 100 if point in POINTS else spec["learning"] * int(point[1:])
        ),
        planned_new_learning=0 if point in POINTS else spec["learning"],
        planned=spec["terminal"],
        status="not_started",
    )
    if not (source / "run.json").exists():
        return out
    manifest = read(source / "run.json")
    (row,) = manifest["trajectories"]
    status = row["status"]
    out.update(
        status=status,
        initial_version=row["initial_version"],
        frozen_version=row["frozen_version"],
        pause_reason=row.get("recovery", {}).get("reason"),
    )
    if status in {"queued", "running"} and (source / "progress.json").exists():
        progress = read(source / "progress.json")
        out["confirmed_sessions"] = progress["completed"]
        if progress["status"] == "running":
            out["status"] = "running"
    else:
        out["confirmed_sessions"] = len(row["completed"])
    out["terminal_done"] = max(0, out["confirmed_sessions"] - spec["learning"])
    out["learning_done"] = min(out["confirmed_sessions"], out["planned_new_learning"])
    if status not in {"queued", "running"}:
        for key in ("calls", "missing_usage_calls", "unknown_outcomes", "retries"):
            out[key] = sum(bucket[key] for bucket in row["costs"].values())
        for key in ("input_tokens", "output_tokens"):
            out["known_" + key] = sum(bucket[key] or 0 for bucket in row["costs"].values())
    if status != "completed":
        return out
    report = read(source / row["directory"] / "environment/report/report.json")
    t = report["terminal"]
    if not (
        report["score_status"] == "completed"
        and report["run_status"] == "completed"
        and t["planned"] == t["scored"] == t["turn1_scored"] == t["completed"] == out["planned"]
    ):
        out["status"] = "incomplete_scores"
        return out
    out.update({k: t[k] for k in COUNTS if k != "penalized_turns"})
    out["penalized_turns"] = round(t["avg_turns"] * t["scored"])
    return out


def pool(rows):
    """Never insert a missing participant's score into a fixed-cohort estimate."""
    complete = [r for r in rows if r["status"] == "completed"]
    out = dict(users=len(rows), complete_users=len(complete), planned=sum(r["planned"] for r in rows))
    out.update({k: sum(r[k] for r in complete) for k in COUNTS})

    def rate(numerator, denominator):
        if len(rows) == len(complete) and out[denominator]:
            return out[numerator] / out[denominator]

    out.update(
        fsr=rate("turn1_personalization_passed_items", "turn1_personalization_applicable_items"),
        turns=rate("penalized_turns", "scored"),
        completion=rate("passed", "scored"),
        first_task=rate("turn1_task_passed_items", "turn1_task_applicable_items"),
    )
    return out


def summarize(root):
    study = read(root / "study.json")
    panels = {"A": POINTS, "B": EPOCHS}
    active = read(root / "panels.json")
    points = list(dict.fromkeys(p for arm in active for p in panels[arm]))
    progress = [measurement(root, s, p) for s in study["participants"] for p in points]
    groups = defaultdict(list)
    for item in progress:
        for level in (item["level"], "Overall"):
            groups[item["method"], level, item["point"]].append(item)
    curves = []
    methods = sorted({x["method"] for x in progress})
    levels = sorted({x["level"] for x in progress}) + ["Overall"]
    for method in methods:
        for level in levels:
            for arm in active:
                for i, point in enumerate(panels[arm]):
                    stats = pool(groups[method, level, point])
                    curves.append(
                        dict(
                            engine=study["engine"],
                            method=method,
                            level=level,
                            experiment=arm,
                            x=i * 10 if arm == "A" else i + 1,
                            point=point,
                            **stats,
                        )
                    )
    save_csv(root / "progress.csv", progress)
    save_csv(root / "curve.csv", curves)
    save_csv(root / "paired.csv", list(effects(progress, active)))
    print(root, dict(Counter(r["status"] for r in progress)), flush=True)
