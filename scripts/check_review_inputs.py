"""Replay the mixed-study draws and reconstruct the curve's judge requests offline."""

import argparse
import asyncio
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import zipfile

from restore_review import BATCHES, restore

CODE = Path(__file__).resolve().parents[1]

DYNAMICS = Path("analysis/evolving_dynamics")
STUDY = DYNAMICS / "runs/deepseek/evo9-1221"

ADAPTER = Path("workspace/judge-effort-20261220-1520-1lSpi8/inputs.py")


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Network disabled during offline review")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def mixed(data, tmp):
    sessions = {}
    for row in rows(data / "index/sessions.csv"):
        if row["paired30"] == "1":
            key = int(row["level"]), row["user_id"], row["phase"]
            ids = sessions.setdefault(key, [])
            assert int(row["position"]) == len(ids) + 1
            ids.append(row["session_id"])
    plans = []
    first = None
    for i, batch in enumerate(BATCHES):
        plan = read(data / f"index/mixed/{batch}.json")
        plans.append(plan)
        design = plan["design"]
        assert design["source"] == "workspace/l123-paired30-h20-20261220-1450-pQSBfZ"
        source = Path(design["source"]) / "full"
        for key, name in (
            ("history", "history/cases.json"),
            ("snapshot", "live.json"),
            ("config", "deepseek/batch-01/run.yaml"),
        ):
            src = data / source / name
            assert digest(src) == design[key + "_sha256"], name
            copy(src, tmp / source / name)
        code = tmp / "drivers" / "rq2" / batch
        assert read(code / "design.json") == design
        for name, sha in plan["driver_sha256"].items():
            assert digest(code / name) == sha, name
        target = tmp / "analysis/cross_level"
        if i:
            target = tmp / "workspace/analysis/cross_level/deepseek" / batch / "driver"
        for name in ("study.py", "design.json"):
            copy(code / name, target / name)
        module = load(f"historical_study_{i}", target / "study.py")
        cases = [
            module.Selection(level=c["level"], user_id=c["user_id"])
            for c in read(source / "history/cases.json")
        ]
        cases += list(
            module.Experiment.load(source / "deepseek/batch-01/run.yaml").cases
        )
        draw = module.sample(cases)
        if i:
            earlier, rest = draw
            assert earlier == first
            draw = rest if i == 1 else {**earlier, **rest}
        else:
            first = draw
        roster, schedule = [], []
        for group, people in draw.items():
            members = []
            for user in people:
                level, uid = user.level, user.user_id
                learning = sessions[level, uid, "learning"]
                terminal = sessions[level, uid, "terminal"]
                roster.append(
                    dict(
                        group=group,
                        level=level,
                        user_id=uid,
                        learning=len(learning),
                        terminal=len(terminal),
                    )
                )
                members.append(
                    SimpleNamespace(
                        level=level,
                        user_id=uid,
                        learning_session_ids=learning,
                        terminal_session_ids=terminal,
                    )
                )
            obj = module.Group(group, tuple(members))
            routes = obj.routes()
            for phase, ids in (
                ("learning", obj.learning_session_ids),
                ("terminal", obj.terminal_session_ids),
            ):
                for j, sid in enumerate(ids, 1):
                    schedule.append(
                        dict(
                            group=group,
                            phase=phase,
                            position=j,
                            level=routes[sid],
                            session_id=sid,
                        )
                    )
        assert roster == plan["roster"] and schedule == plan["schedule"], batch
        assert plan["jobs"] == len(design["methods"]) * len(draw)
        print(
            "RQ2",
            batch,
            len(draw),
            "groups,",
            len(schedule),
            "ordered sessions verified",
            flush=True,
        )
    for key in ("roster", "schedule"):
        assert plans[0][key] + plans[1][key] == plans[2][key]
    assert sum(p["jobs"] for p in plans) == 100


def unpack(volume, dest, wanted):
    seen = set()
    with subprocess.Popen(
        ["zstd", "-qdc", str(volume)], stdout=subprocess.PIPE
    ) as process:
        with tarfile.open(mode="r|", fileobj=process.stdout, bufsize=524288) as archive:
            for info in archive:
                if not info.isfile() or not wanted(info.name):
                    continue
                target = (dest / info.name).resolve()
                if not target.is_relative_to(dest) or target in seen:
                    raise ValueError("Unexpected archive member")
                seen.add(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        while process.stdout.read(524288):
            pass
        if process.wait():
            raise RuntimeError(f"Decompression failed for {volume.name}")


def perma(data):
    source = data / "perma"
    prompt = source / "src/PERMA/code/src/prompt.py"
    pin = "cc980f7b5c381b623f2ed2978e4cb9b7d1833c8e5de518f21f98ad04b7f5a038"
    assert (
        digest(prompt)
        == pin
        == read(data / "inventory.json")["inputs"]["perma"]["prompt_sha256"]
    )
    directory = CODE / "analysis/cross_benchmark"
    sys.path.insert(0, str(directory))
    module = load("perma_timeline", directory / "perma/timeline.py")
    series, jobs = module.sample(source, source)
    assert set(jobs) == {r["job"] for r in rows(source / "checks/jobs.csv")}
    print(
        "RQ4",
        len(series),
        "users,",
        len(jobs),
        "jobs, verified inputs and prompt formatting",
    )


def curve(data, traces, tmp):
    inputs = data / DYNAMICS / "data"
    manifest = read(inputs / "paired9/manifest.json")
    selected = {
        x["path"]: x
        for x in rows(traces / "index/main.csv")
        if x["engine"] == "deepseek"
    }
    sources = {
        str(Path(src).relative_to("workspace")) for src in manifest["reuse"].values()
    }
    assert len(sources) == 45 and sources <= selected.keys()
    unpack(
        traces / "analysis/rq5.tar.zst",
        tmp,
        lambda n: n == str(STUDY / "anchor-plan.json")
        or n.startswith(f"{STUDY}/anchors/"),
    )
    plan = read(STUDY / "anchor-plan.json")
    script = CODE / DYNAMICS / "paired9/anchors.py"
    copy(tmp / "drivers" / "rq5/inputs.py", ADAPTER)
    assert plan["code"] == digest(script) and plan["adapter"] == digest(ADAPTER)
    with zipfile.ZipFile(data / "benchmark/releases/DreamSkill-150-r3.zip") as archive:
        archive.extractall(tmp / "benchmark/data")

    def needed(name):
        if name.endswith("/calls.jsonl"):
            return name.rpartition("/")[0] in sources
        return name.partition("/environment/")[0] in sources and "/environment/" in name

    unpack(traces / "main/deepseek.tar.zst", tmp / "workspace", needed)
    for path in sources:
        assert (
            digest(tmp / "workspace" / path / "environment/report/report.json")
            == selected[path]["report_sha256"]
        )
    envs = read(traces / "index/rq5-environments.json")
    assert envs.keys() == manifest["reuse"].keys()
    for key, src in manifest["reuse"].items():
        env = envs[key]["manifest"]
        assert (
            env["system_name"] == key.split("/")[0] and env["run_status"] == "completed"
        )
        path = tmp / src / "environment/run.json"
        path.write_text(json.dumps(env), encoding="utf-8")
    module = load("archived_anchors", script)
    module.DATA = inputs
    actual, _ = asyncio.run(module.prepare())
    assert actual == plan, "Reconstructed judge request digests differ"
    catalog = {r["label"]: r for r in rows(traces / "index/review/rq5-anchors.csv")}
    assert catalog.keys() == actual["hashes"].keys()
    totals = {}
    for label, record in actual["hashes"].items():
        item = read(STUDY / "anchors" / f"{label}.json")
        line = catalog[label]
        assert line["original_request_sha256"] == record["original"]
        assert line["qwen_request_sha256"] == record["request"]
        assert line["result_sha256"] == digest(STUDY / "anchors" / f"{label}.json")
        assert [
            int(line["qwen_personalization_" + k]) for k in ("passed", "applicable")
        ] == item["counts"][2:]
        assert (
            item["valid"]
            and record["request"] == item["request"] == item["meter"][0]["request"]
        )
        assert item["meter"][-1]["status"] == "succeeded"
        pair = totals.setdefault(record["key"], [0, 0])
        pair[0] += item["counts"][2]
        pair[1] += item["counts"][3]
    endpoints = [
        x for x in rows(traces / "index/rq5.csv") if x["point"] in {"p000", "p100"}
    ]
    assert len(endpoints) == 72
    for row in endpoints:
        method = "current_session" if row["point"] == "p000" else row["method"]
        key = method + "/" + row["alias"]
        assert totals[key] == [
            int(row["turn1_personalization_" + part + "_items"])
            for part in ("passed", "applicable")
        ]
        assert plan["spec"][key]["turns"] == int(row["penalized_turns"])
    print(
        "RQ5 345 pairs of request digests and 72 endpoint totals verified. No Qwen item verdicts replayed."
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep historical assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument(
        "--traces", type=Path, help="Also check RQ5 with the two required volumes"
    )
    args = parser.parse_args()
    data = args.data.resolve()
    traces = args.traces.resolve() if args.traces else None
    sys.addaudithook(offline)
    sys.path[:0] = [str(CODE / "src"), str(CODE / DYNAMICS), str(CODE)]
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory).resolve()
        old = Path.cwd()
        try:
            os.chdir(tmp)
            restore(tmp / "drivers")
            mixed(data, tmp)
            perma(data)
            if traces:
                curve(data, traces, tmp)
        finally:
            os.chdir(old)


if __name__ == "__main__":
    main()
