"""Export paired9 results from complete local reports, including shared historical endpoints."""

import argparse
import time
from collections import Counter, defaultdict

import paired
from metrics import measurement, pool, save_csv
from states import HERE, read

ROOT = HERE / "runs/deepseek/evo9-1221"


def endpoint(spec, point, archived, finished):
    method = "current_session" if point == "p000" else spec["method"]
    row = dict(
        method=spec["method"],
        alias=spec["alias"],
        level=f"L{spec['level']}",
        point=point,
        cumulative_learning=0 if point == "p000" else spec["learning"],
        planned_new_learning=0,
        planned=spec["terminal"],
        status="incomplete_scores" if finished else "regrading",
        source=f"archive/{method}",
        first_judge="Qwen4 High",
        turns_judge="DeepSeek High",
    )
    item = archived.get((method, spec["alias"]))
    if item is not None:
        if item["nt"] != spec["terminal"] or item["l"] != spec["level"]:
            raise ValueError("Historical participant mismatch")
        row.update(
            status="completed",
            scored=item["nt"],
            turn1_scored=item["nt"],
            turn1_personalization_passed_items=item["ps"],
            turn1_personalization_applicable_items=item["pn"],
            turn1_task_passed_items=item["ts"],
            turn1_task_applicable_items=item["tn"],
            passed=item["passed"],
            penalized_turns=item["turns"],
        )
    return row


def export(root):
    study = read(root / "study.json")
    regrade = read(root / "regrade.json")
    archived = {(r["m"], r["u"]): r for r in regrade["rows"]}
    if len(archived) != len(regrade["rows"]):
        raise ValueError("Duplicate regraded entry")
    panels = {"A": ["p000", *study["probes"], "p100"], "B": ["p100", *study["epochs"]]}
    points = list(dict.fromkeys(panels["A"] + panels["B"]))
    progress, curves = [], []
    groups = defaultdict(list)
    methods = sorted({s["method"] for s in study["participants"]})
    for spec in study["participants"]:
        for point in points:
            if point in ("p000", "p100"):
                row = endpoint(spec, point, archived, regrade["finished"])
            else:
                row = measurement(root, spec, point)
                row.update(
                    source="new", first_judge="Qwen4 High", turns_judge="Qwen4 High"
                )
            progress.append(row)
            for level in (row["level"], "Overall"):
                groups[row["method"], level, point].append(row)
    for method in methods:
        for level in ("L1", "L2", "L3", "Overall"):
            for panel, schedule in panels.items():
                for point in schedule:
                    x = int(point[1:]) if panel == "A" or point != "p100" else 1
                    group = groups[method, level, point]
                    curves.append(
                        dict(
                            engine=study["engine"],
                            method=method,
                            level=level,
                            experiment=panel,
                            x=x,
                            point=point,
                            first_judge=group[0]["first_judge"],
                            turns_judge=group[0]["turns_judge"],
                            **pool(group),
                        )
                    )
    # Keep only the original comparisons that were measured in this reduced grid.
    paired.CONTRASTS = [
        c for c in paired.CONTRASTS if c[1] in points and c[2] in points
    ]
    done = (root / "finished.json").exists() and regrade["finished"]
    comparisons = list(paired.effects(progress, panels, repeats=10000 if done else 0))
    save_csv(root / "progress.csv", progress)
    save_csv(root / "curve.csv", curves)
    save_csv(root / "paired.csv", comparisons)
    print(regrade["valid"], dict(Counter(r["status"] for r in progress)), flush=True)
    return done


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    while not export(ROOT) and args.watch:
        time.sleep(60)
