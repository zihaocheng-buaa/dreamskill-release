"""Fixed, score-independent sample and session schedule for the mixed-level study."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import random

from dreamskill_eval.evidence import provenance
from dreamskill_eval.experiment import Experiment
from dreamskill_eval.selection import CheckedCase, Selection
from eval.dataset import read_json
from eval.recorder import write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN = read_json(HERE / "design.json")
OUT = ROOT / "workspace/analysis/cross_level" / DESIGN["engine"]
METHODS = DESIGN["methods"]
NAMES = {
    "full_history": "Full History",
    "naive_rag": "Naive RAG",
    "mem0": "Mem0",
    "skillnet_dsh": "SkillNet-DSH",
    "dreamskill": "DreamSkill",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sample(cases):
    rng = random.Random(int(DESIGN["seed"]))
    groups = {name: [] for name in DESIGN["groups"]}
    for level in (1, 2, 3):
        pool = sorted((c for c in cases if c.level == level), key=lambda c: c.user_id)
        if len(pool) != 10 or len({c.user_id for c in pool}) != len(pool):
            raise ValueError(f"Expected the 10 distinct L{level} main-study users")
        for members, case in zip(groups.values(), rng.sample(pool, len(groups)), strict=True):
            members.append(case)
    return groups


@dataclass(frozen=True)
class Group:
    user_id: str
    cases: tuple[CheckedCase, ...]

    @property
    def learning_session_ids(self):
        slots = []
        for case in self.cases:
            ids = case.learning_session_ids
            for i, sid in enumerate(ids):
                slots.append((Fraction(2 * i + 1, 2 * len(ids)), case.level, sid))
        return tuple(sid for _, _, sid in sorted(slots))

    @property
    def terminal_session_ids(self):
        return tuple(s for c in self.cases for s in c.terminal_session_ids)

    def routes(self):
        by_id = {}
        for c in self.cases:
            for sid in (*c.learning_session_ids, *c.terminal_session_ids):
                if sid in by_id:
                    raise ValueError("Mixed trajectory requires distinct source session IDs")
                by_id[sid] = c.level
        return by_id


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_roles(models):
    for role in ("method", "simulator", "rubric_check"):
        cfg = models[role]
        judge = role == "rubric_check"
        if (cfg["model"], cfg["thinking"], cfg["reasoning_effort"], cfg["temperature"], cfg["max_completion_tokens"]) != (
            "deepseek-v4.1-flash-tencent", None if judge else False, "high" if judge else None,
            1.0, 65536 if judge else 12000,
        ):
            raise ValueError(f"Unexpected {role} model settings")
    if models.get("rubric_check_reasoning_effort") not in (None, "high"):
        raise ValueError("Unexpected judge override")


def parallel_models(models, groups):
    slots = max(len(g.terminal_session_ids) for g in groups)
    return models.model_copy(update={
        role: config.model_copy(update={"concurrency": slots})
        for role, config in models.roles().items()
    })


def inspect_study():
    source = ROOT / DESIGN["source"] / "full"
    config = source / DESIGN["engine"] / "batch-01/run.yaml"
    history = source / "history/cases.json"
    if digest(config) != DESIGN["config_sha256"] or digest(history) != DESIGN["history_sha256"]:
        raise ValueError("Source study config changed")
    exp = Experiment.load(config, output_dir=OUT)
    if exp.dataset != DESIGN["dataset"] or exp.repeats != 1:
        raise ValueError("Unexpected study source")
    check_roles(exp.models.model_dump(mode="json"))
    # DeepSeek's main run reused L1/L2 and scheduled only L3 in its YAML.
    earlier = [Selection(level=c["level"], user_id=c["user_id"]) for c in read_json(history)]
    draw = sample([*earlier, *exp.cases])
    selected = [c for members in draw.values() for c in members]
    exp = exp.model_copy(
        update={
            "cases": selected,
            "methods": {m: exp.methods[m] for m in METHODS},
            "concurrency": len(draw) * len(METHODS),
        }
    )
    check = exp.check()
    if not check.ok:
        raise ValueError("\n".join(check.errors))
    by_user = {(c.level, c.user_id): c for c in check.cases}
    groups = [Group(name, tuple(by_user[c.level, c.user_id] for c in cases)) for name, cases in draw.items()]
    # Each learner has a dedicated client. Allow every frozen session one outstanding request.
    exp = exp.model_copy(update={"models": parallel_models(exp.models, groups)})
    check = exp.check()
    if not check.ok:
        raise ValueError("\n".join(check.errors))
    schedule = []
    roster = []
    for group in groups:
        levels = group.routes()
        for c in group.cases:
            roster.append(
                dict(
                    group=group.user_id,
                    level=c.level,
                    user_id=c.user_id,
                    learning=len(c.learning_session_ids),
                    terminal=len(c.terminal_session_ids),
                )
            )
        for phase, ids in (
            ("learning", group.learning_session_ids),
            ("terminal", group.terminal_session_ids),
        ):
            for i, sid in enumerate(ids, 1):
                schedule.append(
                    dict(
                        group=group.user_id,
                        phase=phase,
                        position=i,
                        level=levels[sid],
                        session_id=sid,
                    )
                )
    count = len(METHODS)
    versions = provenance(check)
    manifest = {
        "design": DESIGN,
        "roster": roster,
        "schedule": schedule,
        "jobs": len(groups) * count,
        "terminal_concurrency": {g.user_id: len(g.terminal_session_ids) for g in groups},
        "learning": sum(row["learning"] for row in roster) * count,
        "terminal": sum(row["terminal"] for row in roster) * count,
        "source_sha256": versions["source_sha256"],
        "driver_sha256": {
            name: digest(HERE / name) for name in ("study.py", "mixed.py", "terminals.py", "results.py", "cross-level.sh")
        },
    }
    return exp, check, groups, manifest


def prepare():
    from results import export

    exp, check, groups, manifest = inspect_study()
    out = OUT / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", manifest)
    write_json(out / "sdk-check.json", check.to_dict())
    write_csv(out / "roster.csv", manifest["roster"])
    write_csv(out / "sessions.csv", manifest["schedule"])
    export(groups, out)
    print(out)
    for row in manifest["roster"]:
        print(row)
    print({k: manifest[k] for k in ("jobs", "learning", "terminal")})


if __name__ == "__main__":
    prepare()
