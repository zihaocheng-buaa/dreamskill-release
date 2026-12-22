"""Reconcile the selected cumulative PA ledgers with the run and public score summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from csv import DictWriter
from functools import cache
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "workspace" / "l123-paired30-h20-20261220-1450-pQSBfZ"
PHASES = ("learning_answer", "learning_update", "terminal")
NAMES = {
    "current_session": "Current Session",
    "full_history": "Full History",
    "naive_rag": "Naive RAG",
    "agentic_rag": "Agentic RAG",
    "a_mem": "A-MEM",
    "mem0": "Mem0",
    "autoskill": "AutoSkill",
    "skillopt_sleep": "SkillOpt-Sleep",
    "skillnet_dsh": "SkillNet-DSH",
    "dreamskill": "DreamSkill",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


@cache
def manifest(root):
    data = read(root / "run.json")
    plan = data["plan"]
    require(
        plan["dataset"] in {"DreamSkill-100-r3", "DreamSkill-150-r3"},
        "Unexpected split",
    )
    require(plan["max_turns"] == 8 and plan["repeats"] == 1, "Unexpected protocol")
    cases = {(c["level"], c["user_id"]): c for c in plan["cases"]}
    traj = {t["directory"]: t for t in data["trajectories"]}
    return cases, traj, data["effective_models"]["method"]["model"]


def count_calls(path, costs):
    """Read one final cumulative journal per trajectory, including metered retries."""
    sums = {key: Counter() for key in PHASES}
    with path.open("rb") as fp:
        for line in fp:
            c = json.loads(line)
            if not c["sent"] or c["bucket"] == "environment":
                continue
            s = sums[c["bucket"]]
            u = c["usage"]
            s["calls"] += 1
            s["unknown"] += int(c["outcome_unknown"])
            s["missing"] += int(u["status"] != "complete")
            if u["status"] == "complete":
                require(
                    u["input_tokens"] + u["output_tokens"] == u["total_tokens"],
                    "Token components disagree",
                )
                for k in ["input_tokens", "output_tokens", "total_tokens"]:
                    s[k] += u[k]
    out = Counter()
    for phase, s in sums.items():
        for k, field in [
            ("calls", "calls"),
            ("missing", "missing_usage_calls"),
            ("input_tokens", "input_tokens"),
            ("output_tokens", "output_tokens"),
            ("total_tokens", "total_tokens"),
        ]:
            expected = costs[phase][field]
            require(
                s[k] == expected or (s[k] == 0 and expected is None and s["missing"]),
                f"{path} {phase} {k} journal={s[k]} manifest={expected}",
            )
        out[phase] = s["total_tokens"]
        out.update(s)
    return out


def measure(row, assigned):
    d = (RUN / row["path"]).resolve()
    root = next(f for f in d.parents if (f / "run.json").is_file())
    cases, trajectories, model = manifest(root)
    engine, method, level, user = (row[k] for k in ("engine", "m", "l", "u"))
    expected = {"deepseek": "deepseek-v4.1-flash-tencent", "qwen": "Qwen4-35B-A3B"}
    require(model == expected[engine], f"Check backbone {engine} {model}")
    t = trajectories[str(d.relative_to(root))]
    require(
        (t["method"], t["level"], t["user_id"], t["status"])
        == (method, level, user, "completed"),
        "Wrong trajectory",
    )
    case = cases[level, user]
    learn, test = case["learning_session_ids"], case["terminal_session_ids"]
    require(t["completed"] == learn + test, "Order or completion mismatch")
    schedule = (learn, test)
    require(
        assigned.setdefault((level, user), schedule) == schedule, "Different sessions"
    )
    s = read(d / "environment/report/report.json")["terminal"]
    require(
        s["turn1_scored"]
        == s["completed"]
        == s["scored"]
        == s["planned"]
        == len(test)
        == row["nt"],
        "Incomplete terminal evaluation",
    )
    require(
        (
            s["turn1_personalization_passed_items"],
            s["turn1_personalization_applicable_items"],
        )
        == (row["ps"], row["pn"]),
        "Report and board disagree",
    )
    stats = count_calls(d / "calls.jsonl", t["costs"])
    stats.update(
        people=1,
        learning_sessions=len(learn),
        terminal_sessions=len(test),
        hit=row["ps"],
        applicable=row["pn"],
        turns=round(s["avg_turns"] * len(test)),
        all_met=s["turn1_personalization_all_passed"],
        personal_scored=s["turn1_personalization_scored"],
    )
    return stats


def summarize(key, c):
    engine, level, method = key
    n, t = c["people"], c["terminal_sessions"]
    return dict(
        backbone=engine,
        level=level,
        method=NAMES[method],
        users=n,
        learning_sessions=c["learning_sessions"],
        terminal_sessions=t,
        first_met=c["hit"],
        first_applicable=c["applicable"],
        fsr_pct=100 * c["hit"] / c["applicable"],
        turns=c["turns"] / t,
        full_pct=100 * c["all_met"] / c["personal_scored"],
        pa_calls=c["calls"],
        missing_usage=c["missing"],
        unknown_outcomes=c["unknown"],
        **{p: c[p] for p in PHASES},
        pa_input=c["input_tokens"],
        pa_output=c["output_tokens"],
        recorded_tokens=c["total_tokens"],
        tokens_per_user=c["total_tokens"] / n,
        terminal_tokens_per_session=c["terminal"] / t,
    )


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as fp:
        w = DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    snapshot = read(RUN / "full/live.json")
    rows = snapshot["rows"]
    require(snapshot["stage"] == "full" and len(rows) == 570, "Unexpected study")
    require(
        len({(r["engine"], r["m"], r["l"], r["u"]) for r in rows}) == len(rows),
        "Non-unique selection",
    )
    groups, assigned, coverage = defaultdict(Counter), {}, []
    for engine in ["deepseek", "qwen"]:
        people = {(r["l"], r["u"]) for r in rows if r["engine"] == engine}
        require(
            Counter(level for level, _ in people) == {1: 10, 2: 10, 3: 10},
            "Expected 10 per level",
        )
        for key, name in NAMES.items():
            if engine == "qwen" and key == "a_mem":
                continue
            cohort = [r for r in rows if r["engine"] == engine and r["m"] == key]
            require({(r["l"], r["u"]) for r in cohort} == people, "Unmatched users")
            done = [r for r in cohort if r["st"] == "completed"]
            missing = unknown = 0
            for r in done:
                stats = measure(r, assigned)
                missing += stats["missing"]
                unknown += stats["unknown"]
                for level in ["All", "L" + str(r["l"])]:
                    groups[engine, level, key].update(stats)
            coverage.append(
                dict(
                    snapshot=snapshot["time"],
                    backbone=engine,
                    method=name,
                    completed=len(done),
                    planned=len(cohort),
                    missing_pa_usage=missing,
                    unknown_pa_outcomes=unknown,
                )
            )
    require(len(assigned) == 30, "Unexpected number of unique personal schedules")
    totals = [
        summarize(k, v)
        for k, v in groups.items()
        if v["people"] == (30 if k[1] == "All" else 10)
    ]
    primary = [v for v in totals if v["backbone"] == "deepseek" and v["level"] == "All"]
    require(
        len(primary) == 10
        and all(not v["missing_usage"] and not v["unknown_outcomes"] for v in primary),
        "DeepSeek is not ready for a full comparison",
    )
    save("coverage.csv", coverage)
    save("metrics.csv", totals)
    print(
        "Paired sessions checked against plans. Aggregates verified against call ledgers."
    )
    for s in totals:
        if s["level"] == "All":
            print(
                s["backbone"],
                s["method"],
                s["recorded_tokens"],
                s["missing_usage"],
                f"FSR {s['fsr_pct']:.2f}  Turns {s['turns']:.3f}",
            )


if __name__ == "__main__":
    main()
