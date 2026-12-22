"""Run the paired 9-person study. Only the run command may start live tasks."""

import argparse
import asyncio
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from execution import run_cell
from states import DATA, HERE, ROOT, digest, read
from dreamskill_eval import Experiment, checkpoint
from dreamskill_eval.evidence import provenance
from eval import EvalEnv, RunConfig
from eval.recorder import write_json, utc_timestamp

CODE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "deepseek" / "evo9-1221"
SOURCE = DATA / "paired9"
PROBES = ("p020", "p040", "p060", "p080")
ROUNDS = ("e02", "e03", "e04")
METHODS = ("dreamskill", "skillnet_dsh", "autoskill", "full_history")
CONCURRENCY = 96


def base(item):
    return (
        (SOURCE if item["method"] == "autoskill" else DATA)
        / "deepseek"
        / item["method"]
        / item["alias"]
    )


def plan9():
    assert __debug__
    manifest = read(SOURCE / "manifest.json")
    cfg = yaml.safe_load((CODE / "protocol.yaml").read_text())
    items = manifest["rows"]
    people = {r["alias"]: r["case"] for r in items}
    assert sorted(people) == manifest["aliases"] and Counter(
        r["level"] for r in people.values()
    ) == {1: 3, 2: 3, 3: 3}
    assert Counter((r["alias"], r["method"]) for r in items) == Counter(
        (a, m) for a in people for m in METHODS
    )
    exp = Experiment(
        dataset=manifest["dataset"],
        dataset_dir=ROOT / "benchmark/data" / manifest["dataset"],
        output_dir=OUT,
        cases=[dict(level=c["level"], user_id=c["user_id"]) for c in people.values()],
        **cfg,
    )
    secrets = []
    endpoints = {}
    for name, settings in exp.models.roles().items():
        url, key = settings.resolve_endpoint()
        assert url and key
        endpoints[name] = settings.model_copy(update={"base_url": url})
        secrets.append(key)
    assert (
        endpoints["method"].base_url
        == endpoints["simulator"].base_url
        != endpoints["rubric_check"].base_url
    )
    assert (
        endpoints["rubric_check"].reasoning_effort == "high"
        and endpoints["rubric_check"].model == "Qwen4-35B-A3B"
    )
    assert endpoints["method"].thinking is endpoints["simulator"].thinking is False
    exp = exp.model_copy(update={"models": exp.models.model_copy(update=endpoints)})
    plan = exp.check()
    if not plan.ok:
        raise ValueError(plan.errors)
    assert set(plan.methods) == set(METHODS)
    checked = {(x["level"], x["user_id"]): x for x in plan.to_dict()["cases"]}
    for item in items:
        c = item["case"]
        assert (
            item["engine"] == "deepseek"
            and c == checked[c["level"], c["user_id"]] == people[item["alias"]]
        )
        src = base(item)
        assert (
            read(src / "index.json") == item
            and digest(src / "environment") == item["environment_sha256"]
        )
        for p in (*PROBES, "p100"):
            meta = item["points"][p]
            assert meta["learned"] == len(c["learning_session_ids"]) * int(p[1:]) // 100
            assert digest(src / p) == meta["sha256"]
    return exp, plan, items, tuple(secrets)


def spec(plan, items):
    files = [
        CODE / "launch.py",
        CODE / "inputs.py",
        CODE / "protocol.yaml",
        HERE / "execution.py",
        HERE / "states.py",
        SOURCE / "manifest.json",
    ]
    return dict(
        engine="deepseek",
        plan=plan.to_dict(),
        versions=provenance(plan),
        code={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        concurrency=CONCURRENCY,
        probes=PROBES,
        epochs=ROUNDS,
        participants=[
            dict(
                alias=i["alias"],
                method=i["method"],
                level=i["case"]["level"],
                terminal=len(i["case"]["terminal_session_ids"]),
                learning=len(i["case"]["learning_session_ids"]),
            )
            for i in items
        ],
    )


async def offline(exp, plan, items):
    cases = {(c.level, c.user_id): c for c in plan.cases}
    os.environ["EVO9_OFFLINE"] = "offline"
    for i in items:
        c = i["case"]
        obj = cases[c["level"], c["user_id"]]
        with TemporaryDirectory(dir=SOURCE) as tmp:
            config = RunConfig(
                **obj.run_kwargs(exp.dataset_dir),
                output_dir=tmp + "/env",
                simulator=dict(
                    model="offline",
                    base_url="http://127.0.0.1:1/v1",
                    trust_env=False,
                    api_key_env="EVO9_OFFLINE",
                    max_retries=0,
                ),
                max_turns=8,
            )
            env = await EvalEnv.init(config)
            try:
                await env.reset(obj.user_id)
                env.restore_sessions(base(i) / "environment", obj.learning_session_ids)
                assert await env.next_session(phase="learning") is None
            finally:
                await env.close(error="Offline check")
    print(
        "Verified", len(items), "environment archives and", len(items) * 5, "snapshots"
    )


async def run(exp, plan, items, secrets, fp):
    # Blocking AutoSkill bridges and async hostname lookups share the Python executor.
    from concurrent.futures import ThreadPoolExecutor

    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=CONCURRENCY * 2)
    )

    slots = asyncio.Semaphore(CONCURRENCY)
    cases = {(c.level, c.user_id): c for c in plan.cases}
    failures = []

    async def cell(i, p):
        case = i["case"]
        dest = OUT / i["method"] / i["alias"]
        tag = f"{i['method']}/{i['alias']}/{p}"
        async with slots:
            if (OUT / "STOP").exists():
                return False
            print(utc_timestamp(), "start", tag)
            try:
                ok = await run_cell(
                    exp,
                    plan,
                    cases[case["level"], case["user_id"]],
                    secrets,
                    fp,
                    i,
                    base(i),
                    dest,
                    p,
                )
            except Exception as exc:
                import traceback

                print(
                    "cell error",
                    tag,
                    type(exc).__name__,
                    [
                        (Path(f.filename).name, f.lineno)
                        for f in traceback.extract_tb(exc.__traceback__)
                    ],
                )
                ok = False
            print(utc_timestamp(), "completed" if ok else "paused", tag)
            if not ok:
                failures.append(tag)
            return ok

    async def lane(i, group):
        # A sealed post-learning copy is sufficient. Never wait for or reuse terminal feedback.
        for p in ROUNDS:
            task = group.create_task(cell(i, p))
            if p == ROUNDS[-1]:
                return
            handoff = OUT / i["method"] / i["alias"] / p / "handoff.json"
            while not handoff.exists():
                if task.done():
                    return
                await asyncio.sleep(2)

    ordered = sorted(items, key=lambda i: (i["alias"], METHODS.index(i["method"])))
    async with asyncio.TaskGroup() as group:
        for i in ordered:
            group.create_task(lane(i, group))
        await asyncio.sleep(0)
        for p in PROBES:
            for i in ordered:
                group.create_task(cell(i, p))
    return failures


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "run"])
    cli.add_argument("--allow-paid", action="store_true")
    args = cli.parse_args()
    if not __debug__ or (args.mode == "run" and not args.allow_paid):
        raise ValueError("Expected verified paid mode")
    exp, plan, items, secrets = plan9()
    description = json.loads(json.dumps(spec(plan, items)))
    parts = description["participants"]
    print(
        "9 people, 4 methods, 252 new measurements",
        sum(p["learning"] for p in parts) * 3,
        "learning",
        sum(p["terminal"] for p in parts) * 7,
        "terminal",
    )
    verified = OUT / "preflight.json"
    if args.mode == "check":
        asyncio.run(offline(exp, plan, items))
        write_json(verified, description)
        return
    if read(verified) != description:
        raise ValueError("Inputs differ from preflight")
    with checkpoint.exclusive_run(OUT):
        study = OUT / "study.json"
        if study.exists():
            assert read(study) == description
        else:
            write_json(study, description)
        fp = sha256(study.read_bytes()).hexdigest()
        failed = asyncio.run(run(exp, plan, items, secrets, fp))
        write_json(
            OUT / "finished.json",
            dict(time=utc_timestamp(), failed=failed, stopped=(OUT / "STOP").exists()),
        )
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
