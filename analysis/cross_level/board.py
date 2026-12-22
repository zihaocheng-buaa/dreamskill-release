"""Publish a local dashboard from the plan, run status and completed request meters."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import json
import os
import time
import traceback
from zoneinfo import ZoneInfo

from results import summary
from study import HERE, NAMES, OUT

LOCAL = ZoneInfo("Asia/Shanghai")


def peak(at):
    return at.weekday() < 5 and (9 <= at.hour < 12 or 14 <= at.hour < 18)


class Meter:
    """Read only complete records. A second poll never bills the same line twice."""

    def __init__(self):
        self.inode = None
        self.offset = 0
        self.count = Counter()
        self.last = ""

    def read(self, path):
        if not path.exists():
            return
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            if self.inode != stat.st_ino or stat.st_size < self.offset:
                self.__init__()
                self.inode = stat.st_ino
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if row["sent"]:
                    self.add(row)
                self.offset = stream.tell()

    def add(self, row):
        at = datetime.fromisoformat(row["started_at"]).astimezone(LOCAL)
        end = at + timedelta(milliseconds=row["latency_ms"])
        self.last = max(self.last, end.isoformat(timespec="seconds"))
        c = self.count
        c["requests"] += 1
        c["retries"] += row["attempt"] > 1
        c["errors"] += row["status"] != "succeeded"
        c["unknown"] += bool(row["outcome_unknown"])
        usage = row["usage"]
        if usage["status"] != "complete":
            c["missing"] += 1
            return
        cached = row["cached_input_tokens"]
        c["no_cache_info"] += cached is None
        subtotal = usage["input_tokens"] - 0.98 * (cached or 0) + 4 * usage["output_tokens"]
        c["yuan"] += subtotal * (2 if peak(at) else 1) / 1_000_000
        c["tokens"] += usage["input_tokens"] + usage["output_tokens"]


def load_reference(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("level", "hit", "applicable", "turn_sum", "scored"):
            row[key] = int(row[key]) if row[key] else None
    return rows


def snapshot(out, meters):
    source = max((out / "runs").glob("*/run.json"), key=lambda p: p.stat().st_mtime_ns, default=None)
    run = json.loads(source.read_bytes()) if source else {}
    plan = run["plan"] if source else json.loads((out / "prepared/plan.json").read_bytes())
    state = run.get("status", "waiting")
    if state == "running":
        try:
            os.kill(run["pid"], 0)
        except ProcessLookupError:
            state = "interrupted"
    rows = {(r["method"], r["user_id"]): r for r in run.get("trajectories", [])}
    jobs, mixed, amounts = [], [], Counter()
    for method in plan["design"]["methods"]:
        for group in plan["design"]["groups"]:
            people = [p for p in plan["roster"] if p["group"] == group]
            left = sum(p["learning"] for p in people)
            tests = sum(p["terminal"] for p in people)
            job = rows.get((method, group), {})
            by_id = job.get("terminal", {})
            counts = Counter(task["status"] for task in by_id.values())
            status = job.get("status", "waiting")
            if state == "interrupted" and status in ("running", "queued"):
                status = state
            meter = Meter()
            if job:
                path = source.parent / job["directory"] / "calls.jsonl"
                meter = meters.setdefault(path, meter)
                meter.read(path)
                amounts.update(meter.count)
            if status == "completed":
                for person in people:
                    level = person["level"]
                    scores = [t["score"] for t in by_id.values() if t["level"] == level and t["status"] == "completed"]
                    if len(scores) == person["terminal"]:
                        totals = {k: sum(s[k] for s in scores) for k in ("hit", "applicable", "turn_sum", "scored")}
                        mixed.append(dict(method=method, group=group, level=level, **totals))
            jobs.append(dict(
                method=NAMES[method], group=group, status=status, learning=left, terminal=tests,
                learned=min(left, len(job.get("completed", []))), tested=counts["completed"],
                active=counts["running"] if status == "running" else 0, failed=counts["failed"],
                last=meter.last, yuan=meter.count["yuan"], calls=meter.count["requests"],
            ))
    ref = load_reference(out / "prepared/independent.csv")
    scores = [row for row in summary(ref, mixed) if row["group"] == "All"]
    now = datetime.now(LOCAL)
    return dict(time=now.isoformat(timespec="seconds"), peak=peak(now), status=state, started=run.get("started_at"),
                jobs=jobs, totals=dict(amounts), scores=scores)


def publish(out, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    page = (HERE / "board.html").read_text(encoding="utf-8").replace("__SNAPSHOT__", payload)
    for ext, content in (("json", payload), ("js", f"refreshBoard({payload});"), ("html", page)):
        file = out / f"live.{ext}"
        temp = out / f".live.{os.getpid()}.{ext}"
        temp.write_text(content, encoding="utf-8")
        temp.replace(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    options = parser.parse_args()
    meters = {}
    while True:
        try:
            publish(OUT, snapshot(OUT, meters))
        except Exception:
            if options.once:
                raise
            traceback.print_exc()
        if options.once:
            break
        time.sleep(5)
