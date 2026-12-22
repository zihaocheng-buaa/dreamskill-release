"""Local read-only monitor. Only aggregates and anonymous progress go into the page."""

import json, time, shutil, sys, traceback, os
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from states import HERE, read
from metrics import measurement

root = HERE / "runs/deepseek/evo9-1221"
china = timezone(timedelta(hours=8))
points = ["p020", "p040", "p060", "p080", "e02", "e03", "e04"]


def current(p):
    if p.exists():
        try:
            return read(p)
        except Exception:
            return {}
    return {}


def write(p, text):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def money(when, ti, to, hit):
    dt = datetime.fromisoformat(when).astimezone(china)
    peak = dt.weekday() < 5 and (9 <= dt.hour < 12 or 14 <= dt.hour < 18)
    return ((ti - 0.98 * hit) + to * 4) * (2 if peak else 1) / 1e6


meter = {}


def costs(f):
    if not f.is_file():
        return Counter()
    pos, c = meter.setdefault(f, (0, Counter()))
    size = f.stat().st_size
    if size == pos:
        return c
    if size < pos:
        pos = 0
        c = Counter()
    with f.open("rb") as h:
        h.seek(pos)
        for line in h:
            if not line.endswith(b"\n"):
                break
            x = json.loads(line)
            pos = h.tell()
            if not x["sent"]:
                continue
            u = x["usage"]
            a = u["input_tokens"] or 0
            b = u["output_tokens"] or 0
            r = x["request"]
            j = x["role"] == "rubric_check"
            k = "judge" if j else "sim" if x["bucket"] == "environment" else "pa"
            right = (
                (r["model"] == "Qwen4-35B-A3B" and r.get("reasoning_effort") == "high")
                if j
                else (
                    r["model"] == "deepseek-v4.1-flash-tencent"
                    and r.get("thinking", {}).get("type") == "disabled"
                )
            )
            c[k] += 1
            c[k + "_ok"] += int(x["status"] == "succeeded")
            c.update(
                calls=1,
                ti=a,
                to=b,
                mismatch=int(not right),
                unknown=int(bool(x.get("outcome_unknown"))),
                retry=int(x["attempt"] > 1),
                errors=int(x["status"] != "succeeded"),
                missing=int(u["status"] != "complete"),
            )
            if not j:
                c["cost"] += money(
                    x["started_at"], a, b, x.get("cached_input_tokens") or 0
                )
    meter[f] = (pos, c)
    return c


def snapshot():
    now = datetime.now(china)
    study = read(root / "study.json")
    rows = []
    cost = Counter()
    times = []
    for s in study["participants"]:
        for p in points:
            loc = root / s["method"] / s["alias"] / p
            ml = 0 if p[0] == "p" else s["learning"]
            nt = s["terminal"]
            info = current(loc / "progress.json")
            manifest = current(loc / "run.json")
            row = manifest["trajectories"][0] if manifest else {}
            if manifest:
                times.append(manifest["started_at"])
            state = row.get("status", "pending")
            if state == "queued":
                state = "running"
            if state == "running" and info:
                state = info["status"]
            n = info.get("completed", len(row.get("completed", [])))
            if state == "completed":
                n = s["learning"] + nt
            a = min(n, ml)
            b = max(0, min(nt, n - s["learning"]))
            stage = info.get("stage", "init")
            f = loc / row.get("directory", "attempt") / "calls.jsonl"
            if f.exists():
                cost.update(costs(f))
            detail = dict(
                m=s["method"],
                u=s["alias"],
                l=s["level"],
                p=p,
                a=a,
                b=b,
                nl=ml,
                nt=nt,
                stage=stage,
                status=state,
                recovery=row.get("recovery", {}).get("reason", ""),
                error=[x.get("type", "") for x in info.get("errors", [])],
            )
            if state == "completed" and row.get("status") == "completed":
                v = measurement(root, s, p)
                if v["status"] == "completed":
                    detail.update(
                        ps=v["turn1_personalization_passed_items"],
                        pn=v["turn1_personalization_applicable_items"],
                        turns=v["penalized_turns"],
                    )
            rows.append(detail)
    return dict(
        at=now.isoformat(timespec="seconds"),
        start=min(times) if times else None,
        free=round(shutil.disk_usage(root).free / 2**30, 1),
        rows=rows,
        cost=cost,
        states=Counter(x["status"] for x in rows),
        anchors=current(root / "regrade.json"),
        finished=(root / "finished.json").exists(),
    )


if __name__ == "__main__":
    while True:
        try:
            data = snapshot()
            blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            write(root / "live.json", blob)
            write(root / "live.js", "window.draw(" + blob + ");\n")
            print(
                data["at"],
                data["states"],
                data["cost"]["calls"],
                round(data["cost"]["cost"], 3),
                flush=True,
            )
            if data["finished"] and data["anchors"].get("finished"):
                break
        except Exception:
            traceback.print_exc()
        if "--once" in sys.argv:
            break
        time.sleep(8)
