"""Import one paired reference per person and pool the official scores by denominator."""

from dataclasses import replace

from eval.dataset import read_json
from study import DESIGN, METHODS, NAMES, ROOT, check_roles, digest, write_csv


def references(groups):
    original = ROOT / DESIGN["source"]
    source = original / "full/live.json"
    if digest(source) != DESIGN["snapshot_sha256"]:
        raise ValueError("Main-study archive changed")
    rows = {}
    for r in read_json(source)["rows"]:
        if r["engine"] != DESIGN["engine"] or r["m"] not in METHODS:
            continue
        key = r["m"], r["l"], r["u"]
        if key in rows:
            raise ValueError(f"Duplicate main-study result {key}")
        rows[key] = r
    selected = []
    for group in groups:
        for method in METHODS:
            for c in group.cases:
                r = rows[method, c.level, c.user_id]
                size = len(c.learning_session_ids), len(c.terminal_session_ids)
                if (r["nl"], r["nt"]) != size:
                    raise ValueError("Reference session counts differ")
                valid = r["st"] == "completed" and r["scored"] == size[1]
                directory = (original / r["path"]).resolve()
                run = read_json(directory.parents[1] / "run.json")
                check_roles(run["effective_models"])
                settings = run["effective_models"]["method"]
                if valid:
                    job = dict(directory=directory.name, method=method, user_id=group.user_id)
                    check = report_score(directory / "environment/report/report.json", job, c)
                    if [check[k] for k in ("hit", "applicable", "turn_sum", "scored")] != [
                        r[k] for k in ("ps", "pn", "turns", "scored")
                    ]:
                        raise ValueError("Dashboard and original scored report disagree")
                selected.append(
                    dict(
                        method=method,
                        group=group.user_id,
                        level=c.level,
                        user_id=c.user_id,
                        status=r["st"],
                        learned=r["a"],
                        tested=r["b"],
                        planned=size[1],
                        hit=r["ps"] if valid else None,
                        applicable=r["pn"] if valid else None,
                        turn_sum=r["turns"] if valid else None,
                        scored=r["scored"] if valid else None,
                        output_limit=settings["max_completion_tokens"],
                        method_concurrency=settings["concurrency"],
                        eval_sha256=run["versions"]["source_sha256"]["dreamskill_eval"],
                        source_dir=str(directory.relative_to(ROOT)),
                    )
                )
    return selected


def terminal_dir(directory, level, index):
    return directory / "terminal" / f"L{level}" / f"{index:03d}"


def terminal_score(directory, job, case, index):
    env = terminal_dir(directory, case.level, index) / "environment"
    sid = case.terminal_session_ids[index]
    plan = read_json(env / "run.json")["plan"][case.user_id]
    if plan["terminal_session_ids"] != [sid] or plan["learning_session_ids"] != list(case.learning_session_ids):
        raise ValueError("Unexpected session in terminal archive")
    return report_score(env / "report/report.json", job, replace(case, terminal_session_ids=(sid,)))


def mixed_score(root, job, case):
    # Each subset report contains the same learning prefix. Pool only terminal denominators.
    rows = [terminal_score(root / job["directory"], job, case, i) for i in range(len(case.terminal_session_ids))]
    totals = {k: sum(row[k] for row in rows) for k in ("hit", "applicable", "turn_sum", "scored")}
    return dict(rows[0], **totals)


def report_score(path, job, case):
    data = read_json(path)
    t = data["terminal"]
    n = len(case.terminal_session_ids)
    if (
        data["level"] != case.level
        or data["user_ids"] != [case.user_id]
        or data["system_name"] != job["method"]
        or data["run_status"] != "completed"
        or data["score_status"] != "completed"
        or t["scored"] != n
        or t["turn1_scored"] != n
        or data["completed_learning_sessions"] != len(case.learning_session_ids)
    ):
        raise ValueError(f"Unmatched or incomplete mixed report {path}")
    turns = t["avg_turns"] * n
    if abs(turns - round(turns)) > 1e-5:
        raise ValueError("Cannot recover the penalized turn sum")
    return dict(
        method=job["method"],
        group=job["user_id"],
        level=case.level,
        user_id=case.user_id,
        hit=t["turn1_personalization_passed_items"],
        applicable=t["turn1_personalization_applicable_items"],
        turn_sum=round(turns),
        scored=n,
    )


def pooled(rows, expected):
    if len(rows) != expected or any(r["scored"] is None for r in rows):
        return None
    n = sum(r["applicable"] for r in rows)
    if not n:
        return None
    return (
        100 * sum(r["hit"] for r in rows) / n,
        sum(r["turn_sum"] for r in rows) / sum(r["scored"] for r in rows),
    )


def summary(ref, mixed):
    records = []
    for group in ("All", *DESIGN["groups"]):
        for method in METHODS:
            cells = {
                k: dict(group=group, method=NAMES[method], setting=k)
                for k in ("Independent", "Mixed", "Mixed - Independent")
            }
            for level in (1, 2, 3, None):
                scope = f"L{level}" if level else "Overall"
                expected = (len(DESIGN["groups"]) if group == "All" else 1) * (1 if level else 3)
                values = []
                for source in (ref, mixed):
                    part = [
                        r
                        for r in source
                        if r["method"] == method
                        and (group == "All" or r["group"] == group)
                        and (level is None or r["level"] == level)
                    ]
                    values.append(pooled(part, expected))
                a, b = values
                change = (b[0] - a[0], b[1] - a[1]) if a and b else None
                for record, pair in zip(cells.values(), (a, b, change), strict=True):
                    record[f"{scope} FSR"] = f"{pair[0]:.2f}" if pair else ""
                    record[f"{scope} Turns"] = f"{pair[1]:.3f}" if pair else ""
            records.extend(cells.values())
    return records


def export(groups, root, jobs=()):
    ref = references(groups)
    write_csv(root / "independent.csv", ref)
    mixed = []
    for job in jobs:
        if job["status"] == "completed":
            group = next(g for g in groups if g.user_id == job["user_id"])
            mixed.extend(mixed_score(root, job, case) for case in group.cases)
    if mixed:
        write_csv(root / "mixed.csv", mixed)
    records = summary(ref, mixed)
    write_csv(root / "scores.csv", records)
    lines = [
        "# 6.5 Mixed-Level Learning",
        "",
        "DeepSeek V4.1 Flash 非思考模式 · Independent 使用历史主实验。Mixed 减 Independent 得到差值。",
        "FSR 用百分数，差值用百分点。Turns 用惩罚轮数。缺项用 — 表示，缺少任意一人的结果时不计算该组汇总。",
        "历史对照含不同方法版本，供描述性比较。逐条来源见 [independent.csv](independent.csv)。",
        "",
    ]
    for group in ("All", *DESIGN["groups"]):
        lines += [
            f"## {group}",
            "",
            "| " + " | ".join(list(records[0])[1:]) + " |",
            "|---" * 10 + "|",
        ]
        for r in records:
            if r["group"] == group:
                lines.append("| " + " | ".join(x or "—" for x in list(r.values())[1:]) + " |")
        lines.append("")
    (root / "table.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Independent {sum(r['scored'] is not None for r in ref)}/{len(ref)}; Mixed {len(mixed)}/{len(ref)}")
