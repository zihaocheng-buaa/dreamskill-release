"""Recompute the paired main table from a selection ledger or verified reports."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

METHODS = {
    "current_session": "Current Session", "full_history": "Full History",
    "naive_rag": "Naive RAG", "agentic_rag": "Agentic RAG", "a_mem": "A-MEM", "mem0": "Mem0",
    "autoskill": "AutoSkill", "skillopt_sleep": "SkillOpt-Sleep", "skillnet_dsh": "SkillNet-DSH",
    "dreamskill": "DreamSkill (Ours)",
}
MODELS = {"qwen": "Qwen4", "deepseek": "DeepSeek", "muse": "Muse"}
LEVELS = ("1", "2", "3")
INDEX = Path(__file__).resolve().parents[1] / "experiments/source_versions/index.json"


def check_report(root, row):
    relative = Path(row["report"])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or row["run"] not in relative.parts:
        raise ValueError("Report must be under the archive root and its named run")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Report digest mismatch: {relative}")
    doc = json.loads(data)
    t = doc["terminal"]
    if not (doc["run_status"] == doc["score_status"] == "completed"
            and doc["user_ids"] == [row["u"]] and str(doc["level"]) == row["l"]
            and doc["completed_learning_sessions"] == int(row["nl"])
            and t["planned"] == t["completed"] == t["turn1_scored"] == t["scored"] == int(row["nt"])
            and t["turn1_personalization_passed_items"] == row["ps"]
            and t["turn1_personalization_applicable_items"] == row["pn"]
            and abs(t["avg_turns"] * t["scored"] - row["turns"]) < 0.001):
        raise ValueError(f"Report and ledger disagree: {relative}")


def read_ledger(path, root=None, snapshot=False):
    if snapshot:
        index = json.loads(INDEX.read_bytes())
        if sha256(path.read_bytes()).hexdigest() != index["ledger_sha256"]:
            raise ValueError("This ledger is not the recorded main-table snapshot")
    scheduled, completed, reports = set(), [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["engine"], row["m"], row["l"], row["u"]
            if key in scheduled or not row["u"]:
                raise ValueError(f"Duplicate or incomplete trajectory: {key}")
            scheduled.add(key)
            if row["st"] in ("cancelled", "failed", "pending", "running", "staged"):
                continue
            if row["st"] != "completed" or not row["run"] or not row["report"] or row["report"] in reports:
                raise ValueError(f"Invalid selection or reused report: {key}")
            reports.add(row["report"])
            for field in ("ps", "pn", "turns", "scored"):
                row[field] = int(row[field])
            if not (0 <= row["ps"] <= row["pn"] and 0 < row["scored"] == int(row["nt"])
                    and row["scored"] <= row["turns"] <= 9 * row["scored"]):
                raise ValueError(f"Invalid terminal counts: {key}")
            if root:
                check_report(root.resolve(), row)
            completed.append(row)
    people = {(level, uid) for _, _, level, uid in scheduled}
    if (Counter(level for level, _ in people) != {level: 10 for level in LEVELS}
            or scheduled != {(e, m, *p) for e, m, p in product(MODELS, METHODS, people)}):
        raise ValueError("Expected one row per model, method and person for the same 10 people per level")
    if snapshot:
        runs = {r: n for v in index["versions"].values() for r, n in v["runs"].items()}
        if Counter(row["run"] for row in completed) != runs:
            raise ValueError("Run coverage differs from the recorded source versions")
    return completed


def ratio(numerator, denominator):
    return f"{Decimal(numerator) / Decimal(denominator):.2f}" if denominator else "--"


def summarize(rows):
    for method, engine, level in product(METHODS, MODELS, (*LEVELS, "Overall")):
        group = [r for r in rows if r["m"] == method and r["engine"] == engine
                 and level in ("Overall", r["l"])]
        passed, applicable, turns, scored = (sum(r[k] for r in group) for k in ("ps", "pn", "turns", "scored"))
        yield dict(method=METHODS[method], model=MODELS[engine], level="L"+level if level in LEVELS else level,
                   people=len(group), planned=30 if level == "Overall" else 10, sessions=scored,
                   passed_items=passed, applicable_items=applicable, turns_sum=turns,
                   FSR_pct=ratio(100*passed, applicable), Turns=ratio(turns, scored))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, help="External sources.csv, including incomplete rows")
    parser.add_argument("--reports", type=Path, help="Verify each selected report under this archive root")
    parser.add_argument("--snapshot", action="store_true", help="Require the pinned ledger and per-run counts")
    args = parser.parse_args()
    rows = read_ledger(args.ledger, args.reports, args.snapshot)
    print(f"Completed {len(rows)}/900. Excluded {900-len(rows)}. "
          f"Reports checked: {len(rows) if args.reports else 0}.", file=sys.stderr)
    results = list(summarize(rows))
    sys.stdout.reconfigure(encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
