"""Reconstruct archived method snapshots and verify each through its native adapter."""

import asyncio
import csv
import gzip
import json
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from states import DATA, POINTS, digest, read, save_seed

from dreamskill_eval.events import Experience, Message, ToolRequest, ToolResult
from dreamskill_eval.methods import dreamskill as dr
from dreamskill_eval.methods import full_history as fh
from dreamskill_eval.methods import skillnet_dsh as sn
from eval.dataset import loads_strict
from eval.recorder import safe_filename_component, write_json

INDEX = Path("workspace/results-viewer-handoff-20261220/trajectory-index.json")
PAIR = Path("workspace/l123-paired30-h20-20261220-1450-pQSBfZ")
QWEN = PAIR / "parallel32-revised/runs/run-aaa26fa69c4d41579b65fbb8099be337"
METHODS = {"dreamskill": dr, "full_history": fh, "skillnet_dsh": sn}


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            yield loads_strict(line.decode())


def locate(row, extra):
    origins = [Path(d) for d in row["attempt_workspaces"]]
    if row["st"] == "completed":
        return Path(row["trajectory"]), Path(row["checkpoint_workspace"]), row["history_dirs"], origins
    assert row["m"] == "skillnet_dsh" and row["engine"] == "qwen"
    t = extra[row["l"], row["u"]]
    assert t["method"] == row["m"] and len(t["completed"]) >= row["nl"]
    path = QWEN / t["directory"]
    histories = [
        QWEN.parent.parent / "offline/history" / Path(a["directory"]).name for a in [*t.get("attempts", []), t]
    ]
    origins.extend(QWEN / a["workspace"] for a in [*t.get("attempts", []), t])
    return path, QWEN / t["workspace"], histories, origins


def context(path, person):
    return SimpleNamespace(
        workspace=path,
        person_ref=person,
        model=SimpleNamespace(model="offline"),
        record=lambda *args, **kwargs: "offline",
    )


async def rebuild(method, state, versions, decisions, refs, cuts, resources):
    if method == "dreamskill":
        return {i: dict(state, snapshot_id=versions[i]) for i in cuts}
    if method == "skillnet_dsh":
        current = {}
        by_version = {"empty": current}
        for event in decisions:
            if event["kind"] != "skillnet_adoption":
                continue
            edit = event["data"]
            assert edit["previous"] == next(reversed(by_version))
            current = current.copy()
            for part in edit["changes"]:
                assert part["previous"] == current.get(part["name"])
                current[part["name"]] = part["current"]
            by_version[edit["version"]] = current
        return {i: dict(skills=by_version[versions[i]], version=versions[i]) for i in cuts}
    learner = await fh.Method.init(fh.Method.Settings(max_history_tokens=32768), resources)
    snapshots = {0: learner.checkpoint()}
    events = {"user": Message, "assistant": Message, "tool_call": ToolRequest, "tool_result": ToolResult}
    for i, (ref, groups) in enumerate(groupby(state["groups"], key=lambda g: g[0]), 1):
        assert ref == refs[i - 1]
        units = [events[item["kind"]].model_validate(item) for _, group in groups for item in group]
        exp = Experience(person_ref=resources.person_ref, session_ref=ref, events=tuple(units))
        await learner.learn_session(await learner.open_session(), exp)
        assert learner.version == versions[i]
        if i in cuts:
            snapshots[i] = learner.checkpoint()
    return snapshots


@lru_cache(maxsize=32)
def schedule(run):
    plan = read(run / "run.json")["plan"]
    assert plan["max_turns"] == 8
    return {(x["level"], x["user_id"]): x for x in plan["cases"]}


def copy_environment(source, target, case):
    """Keep sealed learning records separate, for EvalEnv.restore_sessions only."""
    directory = Path("trajectories") / safe_filename_component(case["user_id"]) / "sessions"
    (target / directory).mkdir(parents=True)
    for i, sid in enumerate(case["learning_session_ids"]):
        path = directory / f"{i:04d}_{safe_filename_component(sid)}.json"
        shutil.copyfile(source / "environment" / path, target / path)


async def check(row, extra, alias, dest):
    source, workspace, dirs, origins = locate(row, extra)
    ck = read(source / "checkpoint.json")
    n, method = row["nl"], row["m"]
    cuts = [n * k // 10 for k in range(11)]
    assert len(ck["completed"]) >= n and not ck["pending"]
    journal = list(records(source / "versions.jsonl"))
    learned = [x for x in journal if x["stage"] == "learn_session"]
    assert [x["session_id"] for x in learned] == ck["completed"][:n]
    versions = [journal[0]["data"]["version"]]
    for entry in learned:
        assert entry["data"]["before"] == versions[-1]
        versions.append(entry["data"]["receipt"]["version"])
    assert ck["version"] == versions[-1]
    if ck["frozen_version"] is not None:
        assert ck["frozen_version"] == versions[-1]
    refs = [x["data"]["session_ref"] for x in journal if x["stage"] == "open_session"][:n]
    decisions = [x["data"] for x in records(source / "decisions.jsonl") if x["stage"] == "learn_session"]
    with TemporaryDirectory(dir=DATA) as tmp:
        snapshots = await rebuild(
            method, ck["state"], versions, decisions, refs, cuts, context(Path(tmp), ck["person_ref"])
        )
    assert snapshots[n] == ck["state"]
    mod = METHODS[method]
    settings = mod.Method.Settings(**({"max_history_tokens": 32768} if method == "full_history" else {}))
    if method == "dreamskill":
        raw = next(records(source / "decisions.jsonl"))["data"]["data"]["settings"]
        settings = dr.Method.Settings(**raw)
        assert settings.decision_mode == "joint_history" and not settings.verification.enabled
    history = {int(p.name[6:9]): p for d in dirs for p in Path(d).glob("learn-*.json.gz")}
    from_older = 0
    case = schedule(source.parent.parent)[row["l"], row["u"]]
    assert ck["completed"][:n] == case["learning_session_ids"]
    assert len(case["terminal_session_ids"]) == row["nt"] and not case["subset"]
    copy_environment(source, dest / "environment", case)
    points = {}
    for label, i in zip(POINTS, cuts, strict=True):
        state = snapshots[i]
        if i in history:
            with gzip.open(history[i]) as f:
                saved = loads_strict(f.read().decode())
            assert saved["state"] == state and saved["completed"] == ck["completed"][:i]
            assert not saved["pending"] and saved["version"] == versions[i]
        point = dest / label
        from_older += save_seed(point, method, state, workspace, origins)
        with TemporaryDirectory(dir=DATA) as tmp:
            path = Path(tmp)
            learner = await mod.Method.init(settings, context(path, ck["person_ref"]))
            learner.restore(read(point / "state.json"), point / "workspace")
            assert learner.checkpoint() == state
            frozen = await learner.freeze()
            assert frozen.version == versions[i]
            if method == "skillnet_dsh":
                for rec in frozen.skills.values():
                    file = path / rec["path"] / "SKILL.md"
                    assert file.resolve().is_relative_to(path.resolve())
                    assert sha256(file.read_text(encoding="utf-8-sig").encode()).hexdigest() == rec["sha256"]
            session = await frozen.open_session()
            await session.aclose()
        points[label] = dict(learned=i, version=versions[i], sha256=digest(point))
    return dict(
        engine=row["engine"],
        method=method,
        alias=alias,
        case=case,
        points=points,
        source=str(source),
        older_packages=from_older,
        archived_points=sum(i in history for i in cuts),
        environment_sha256=digest(dest / "environment"),
        person_ref=ck["person_ref"],
    )


async def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    DATA.mkdir(exist_ok=True, mode=0o700)
    if (DATA / "manifest.json").exists():
        raise FileExistsError("Sealed inputs already exist. Use run.sh check.")
    extra = {(t["level"], t["user_id"]): t for t in read(QWEN / "run.json")["trajectories"]}
    rows = [r for r in read(INDEX)["rows"] if r["m"] in METHODS]
    assert len({(r["engine"], r["m"], r["l"], r["u"]) for r in rows}) == len(rows) == 180
    aliases = {k: f"u{i:02}" for i, k in enumerate(sorted({(r["l"], r["u"]) for r in rows}), 1)}
    assert Counter(level for level, _ in aliases) == {1: 10, 2: 10, 3: 10}
    counts = defaultdict(Counter)
    cases = {}
    packed = []
    for row in sorted(rows, key=lambda x: (x["engine"], x["m"], x["l"], x["u"])):
        key = row["engine"] + " " + row["m"]
        alias = aliases[row["l"], row["u"]]
        dest = DATA / row["engine"] / row["m"] / alias
        if not dest.exists():
            with TemporaryDirectory(dir=DATA) as tmp:
                stage = Path(tmp) / alias
                item = await check(row, extra, alias, stage)
                write_json(stage / "index.json", item)
                dest.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(dest)
        else:
            item = read(dest / "index.json")
            assert item["source"] == str(locate(row, extra)[0])
            assert all(digest(dest / k) == v["sha256"] for k, v in item["points"].items())
            assert digest(dest / "environment") == item["environment_sha256"]
        assert cases.setdefault(alias, item["case"]) == item["case"]
        packed.append(item)
        counts[key].update(
            users=1,
            points=len(POINTS),
            archived_points=item["archived_points"],
            learning=row["nl"],
            terminal=row["nt"],
            prior_attempts_needed=int(item["older_packages"] > 0),
        )
        if counts[key]["users"] % 10 == 0:
            print(key, counts[key], flush=True)
    assert all(c["users"] == 30 and c["learning"] == 882 and c["terminal"] == 213 for c in counts.values())
    with (DATA / "schedule.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["alias", "level", "terminal", *POINTS])
        for item in packed[:30]:
            c = item["case"]
            writer.writerow(
                [
                    item["alias"],
                    c["level"],
                    len(c["terminal_session_ids"]),
                    *(item["points"][key]["learned"] for key in POINTS),
                ]
            )
    write_json(DATA / "manifest.json", dict(dataset="DreamSkill-150-r3", counts=dict(counts), rows=packed))
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
