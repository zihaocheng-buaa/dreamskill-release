"""Recompute the six review tables without model calls, SDKs or plotting libraries."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

from analysis.ablation.compare import CONDITIONS, compare
from scripts.recompute_main import LEVELS, METHODS, ratio, read_ledger, summarize

VOLUMES = {
    "main": ("main/deepseek", "main/qwen", "main/qwen-amem-server", "main/muse-server",
             "main/continuations", "main/muse-mem0"),
    "rq1": ("analysis/rq1", "main/deepseek"),
    "rq2": ("analysis/rq2-1", "analysis/rq2-2", "analysis/rq2-3", "main/deepseek"),
    "rq3": ("main/deepseek",),
    "rq4": ("analysis/rq4",),
    "rq5": ("analysis/rq5", "analysis/rq5-seeds", "main/deepseek"),
}
TITLES = {
    "main": "主实验", "rq1": "RQ1 消融", "rq2": "RQ2 混合学习", "rq3": "RQ3 用量与表现",
    "rq4": "RQ4 PERMA Clean", "rq5": "RQ5 学习曲线",
}


def checked(root, name):
    manifest = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {path: digest for digest, path in (line.split("  ", 1) for line in manifest)}
    path = root / name
    if sha256(path.read_bytes()).hexdigest() != files[name]:
        raise ValueError(f"Input digest mismatch: {path}")
    return path


def read(root, name):
    path = checked(root, name)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def totals(rows, *fields):
    return tuple(sum(int(r[k]) for r in rows) for k in fields)


def relative(value, base):
    return f"{100 * (value / base - 1):.2f}" if base else "--"


def ablation(ledger, data, records):
    reference = {}
    labels = {label: key for key, label in CONDITIONS.items()}
    study = json.loads(checked(data, "workspace/review/show.json").read_bytes())
    for row in compare(ledger, study):
        level, fsr, turns = row["level"], row["fsr_pct"], row["turns"]
        if row["condition"] == "Full":
            reference[level] = fsr, turns
        else:
            key = labels[row["condition"]]
            group = [r for r in records if r["method"] == key and level in ("Overall", "L" + r["level"])]
            if totals(group, "passed", "applicable", "turns", "terminal") != (
                row["hits"], row["applicable"], row["turn_sum"], row["scored"]
            ):
                raise ValueError(f"RQ1 counts disagree for {key}, {level}")
        base_fsr, base_turns = reference[level]
        yield dict(row, fsr_pct=f"{fsr:.2f}", turns=f"{turns:.2f}",
                   delta_fsr_pp=f"{row['delta_fsr_pp']:.2f}", delta_turns=f"{row['delta_turns']:.2f}",
                   relative_fsr_pct=relative(fsr, base_fsr), relative_turns_pct=relative(turns, base_turns))


def mixed(data, records):
    fields = ("hit", "applicable", "turn_sum", "scored")
    independent = read(data, "index/mixed/independent.csv")
    for method in METHODS:
        for level in (*LEVELS, "All"):
            a, b = (
                totals([r for r in rows if r["method"] == method and level in ("All", r["level"])], *fields)
                for rows in (independent, records)
            )
            if a[3] != b[3] or not a[3]:
                raise ValueError(f"RQ2 session counts disagree for {method}, {level}")
            x, y = Decimal(100 * a[0]) / a[1], Decimal(100 * b[0]) / b[1]
            yield dict(method=method, level=level, sessions=a[3], independent_FSR=f"{x:.2f}",
                       mixed_FSR=f"{y:.2f}", relative_FSR=relative(y, x),
                       independent_Turns=ratio(a[2], a[3]), mixed_Turns=ratio(b[2], b[3]))


def usage(ledger, records):
    for method in METHODS:
        rows = [r for r in records if r["method"] == method]
        main = [r for r in ledger if r["engine"] == "deepseek" and r["m"] == method]
        users = {(r["level"], r["user_id"]) for r in rows}
        if len(users) != len(rows) or users != {(r["l"], r["u"]) for r in main}:
            raise ValueError(f"RQ3 cohort mismatch for {method}")
        calls, inp, out, total, answer, update, test = totals(
            rows, "pa_calls", "input_tokens", "output_tokens", "total_tokens",
            "learning_answer", "learning_update", "terminal"
        )
        if inp + out != total or answer + update + test != total:
            raise ValueError(f"RQ3 token counts disagree for {method}")
        hits, items = totals(main, "ps", "pn")
        yield dict(method=method, calls=calls, learning_answer=answer, learning_update=update,
                   terminal=test, input_tokens=inp, output_tokens=out, total=total,
                   per_person_m=total / len(users) / 1e6, FSR=ratio(100 * hits, items))


def perma(data, records):
    jobs = {r["job"] for r in read(data, "perma/checks/jobs.csv")}
    for method in sorted({r["method"] for r in records}):
        rows = [r for r in records if r["method"] == method]
        if len(rows) != len(jobs) or {r["job"] for r in rows} != jobs:
            raise ValueError(f"RQ4 missing or duplicate job for {method}")
        a, b, c = totals(rows, "end1", "end2", "success2")
        n = len(rows)
        yield dict(method=method, total=n, end1_pct=ratio(100 * a, n), end2_pct=ratio(100 * b, n),
                   success2_pct=ratio(100 * c, n), overall=ratio(100 * (a + b + c), 3 * n))


def learning(records):
    for method, point in sorted({(r["method"], r["point"]) for r in records}):
        rows = [r for r in records if r["method"] == method and r["point"] == point
                and r["status"] == "completed"]
        passed, applicable, penalty, sessions = totals(
            rows, "turn1_personalization_passed_items", "turn1_personalization_applicable_items",
            "penalized_turns", "scored"
        )
        yield dict(method=method, pct=int(point[1:]), completed=len(rows), passed=passed,
                   applicable=applicable, penalty=penalty, sessions=sessions,
                   FSR=ratio(100 * passed, applicable), Turns=ratio(penalty, sessions))


def compute(root, section):
    data = root / "02-data"
    if section in ("main", "rq1", "rq3"):
        ledger = read_ledger(data / "workspace/review/sources.csv", snapshot=True)
    if section == "main":
        return summarize(ledger)
    records = read(root / "03-traces", f"index/{section}.csv")
    if section == "rq1":
        return ablation(ledger, data, records)
    if section == "rq2":
        return mixed(data, records)
    if section == "rq3":
        return usage(ledger, records)
    if section == "rq4":
        return perma(data, records)
    return learning(records)


def write_csv(stream, rows):
    rows = list(rows)
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)


def navigation(traces, output):
    def link(name, path):
        return f"[{name}]({quote(os.path.relpath(path, output))})"

    yield "# DreamSkill 复现结果与日志"
    yield ""
    yield " · ".join(link(name, traces / path) for name, path in (
        ("主表报告", "main/reports.zip"), ("逐场评分索引", "index/sessions.csv.gz"),
        ("未完成项", "index/incomplete.csv"), ("运行选择", "REVIEW.md"), ("分析说明", "ANALYSIS.md")
    ))
    for section, volumes in VOLUMES.items():
        yield ""
        yield "## " + TITLES[section]
        yield ""
        yield f"[复算结果]({section}.csv) · " + link("日志索引", traces / f"index/{section}.csv")
        yield ""
        for volume in volumes:
            path = traces / f"{volume}.tar.zst"
            files = traces / f"index/files/{Path(volume).name}.csv.gz"
            archive = link(path.name, path) if path.is_file() else f"未下载 `{volume}.tar.zst`"
            yield f"- {archive} · {link('卷内文件清单', files)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="Directory containing 02-data and 03-traces")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--only", choices=VOLUMES, help="Print one CSV to stdout")
    mode.add_argument("--output", type=Path, help="New directory for all tables and a local log index")
    args = parser.parse_args()
    if args.only:
        sys.stdout.reconfigure(encoding="utf-8-sig", newline="")
        write_csv(sys.stdout, compute(args.review, args.only))
        return
    tables = {section: list(compute(args.review, section)) for section in VOLUMES}
    args.output.mkdir()
    for section, rows in tables.items():
        path = args.output / f"{section}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            write_csv(stream, rows)
        print(path)
    traces = args.review / "03-traces"
    if (args.output / "main.csv").read_bytes() != (traces / "index/results.csv").read_bytes():
        raise ValueError("Main table differs from archived results")
    guide = args.output / "README.md"
    guide.write_text("\n".join(navigation(traces, args.output)) + "\n", encoding="utf-8")
    print(guide)


if __name__ == "__main__":
    main()
