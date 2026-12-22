"""Validate and schedule the two evolving-dynamics experiments."""

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from hashlib import sha256
from tempfile import TemporaryDirectory

import yaml
from execution import paths, run_grid
from states import DATA, HERE, POINTS, ROOT, digest, read

from dreamskill.config import _UniqueKeyLoader
from dreamskill_eval import Experiment, checkpoint
from dreamskill_eval.evidence import provenance
from eval import EvalEnv, RunConfig
from eval.recorder import write_json

ENGINES = ("deepseek", "qwen")
METHODS = ("dreamskill", "skillnet_dsh", "full_history")


def study_plan(engine, manifest, output, pilot=False, paid=False):
    protocol = yaml.load((HERE / "protocol.yaml").read_text(), Loader=_UniqueKeyLoader)
    models = {k: protocol[k] for k in ("simulator", "rubric_check")}
    models["method"] = protocol["engines"][engine]
    if engine == "qwen" and paid:
        models["method"]["base_url"] = os.environ["QWEN_H20_BASE_URL"]
    rows = [item for item in manifest["rows"] if item["engine"] == engine]
    if pilot:
        rows = [r for r in rows if r["alias"] in {"u01", "u11", "u21"}]
    people = {r["alias"]: r["case"] for r in rows}
    if Counter(x["level"] for x in people.values()) != {k: 1 if pilot else 10 for k in (1, 2, 3)}:
        raise ValueError("Expected equal coverage across three levels")
    if Counter((r["alias"], r["method"]) for r in rows) != Counter((a, m) for a in people for m in METHODS):
        raise ValueError("Missing or duplicate method assignment")
    experiment = Experiment(
        dataset=manifest["dataset"],
        dataset_dir=ROOT / "benchmark/data" / manifest["dataset"],
        cases=[dict(level=c["level"], user_id=c["user_id"]) for c in people.values()],
        methods=protocol["methods"],
        models=models,
        output_dir=output,
        max_turns=protocol["max_turns"],
    )
    if set(experiment.methods) != set(METHODS):
        raise ValueError("Study methods differ from protocol")
    secrets = []
    if paid:
        endpoints = {}
        for role, settings in experiment.models.roles().items():
            url, key = settings.resolve_endpoint()
            secrets.append(key)
            endpoints[role] = settings.model_copy(update={"base_url": url})
        experiment = experiment.model_copy(update={"models": experiment.models.model_copy(update=endpoints)})
    plan = experiment.check()
    if not plan.ok:
        raise ValueError("\n".join(plan.errors))
    checked = {(c["level"], c["user_id"]): c for c in plan.to_dict()["cases"]}
    for item in rows:
        c = item["case"]
        if c != checked[c["level"], c["user_id"]] or c != people[item["alias"]]:
            raise ValueError("Session order differs between archive and evaluation release")
    return experiment, plan, rows, tuple(secrets)


def verify_data(rows):
    for item in rows:
        base = DATA / item["engine"] / item["method"] / item["alias"]
        if read(base / "index.json") != item or digest(base / "environment") != item["environment_sha256"]:
            raise ValueError(f"Input archive changed: {base}")
        for i, p in enumerate(POINTS):
            meta = item["points"][p]
            if (
                meta["learned"] != len(item["case"]["learning_session_ids"]) * i // 10
                or digest(base / p) != meta["sha256"]
            ):
                raise ValueError(f"Checkpoint changed: {base / p}")


async def verify_environment(experiment, plan, rows):
    """Exercise the evaluator's restore boundary offline. No next turn is submitted."""
    cases = {(c.level, c.user_id): c for c in plan.cases}
    os.environ["DYNAMICS_OFFLINE_ONLY"] = "offline"
    for item in rows:
        c = item["case"]
        case = cases[c["level"], c["user_id"]]
        base = DATA / item["engine"] / item["method"] / item["alias"]
        with TemporaryDirectory(dir=DATA) as tmp:
            config = RunConfig(
                **case.run_kwargs(experiment.dataset_dir),
                output_dir=tmp + "/env",
                simulator=dict(
                    model="offline",
                    base_url="http://127.0.0.1:1/v1",
                    trust_env=False,
                    api_key_env="DYNAMICS_OFFLINE_ONLY",
                    max_retries=0,
                ),
                max_turns=experiment.max_turns,
            )
            env = await EvalEnv.init(config)
            try:
                await env.reset(case.user_id)
                env.restore_sessions(base / "environment", case.learning_session_ids)
                if await env.next_session(phase="learning") is not None:
                    raise ValueError("Incomplete learning archive")
            finally:
                await env.close(error="Offline restore check only")


def scope(arm, items):
    points = [point for sequence in paths(arm) for point in sequence]
    return dict(
        cells=len(items) * len(points),
        learning=sum(len(i["case"]["learning_session_ids"]) for i in items) * sum(p not in POINTS for p in points),
        terminal=sum(len(i["case"]["terminal_session_ids"]) for i in items) * len(points),
    )


def seal(root, plan, engine, items, data=DATA):
    spec = dict(
        engine=engine,
        plan=plan.to_dict(),
        versions=provenance(plan),
        manifest_sha256=sha256((data / "manifest.json").read_bytes()).hexdigest(),
        code={
            f: sha256((HERE / f).read_bytes()).hexdigest()
            for f in ("execution.py", "states.py", "study.py", "protocol.yaml")
        },
        participants=[
            dict(
                alias=i["alias"],
                level=i["case"]["level"],
                method=i["method"],
                terminal=len(i["case"]["terminal_session_ids"]),
                learning=len(i["case"]["learning_session_ids"]),
            )
            for i in items
        ],
    )
    path = root / "study.json"
    if path.exists():
        if read(path) != spec:
            raise ValueError("Study inputs or code changed. Use a new run ID.")
    else:
        write_json(path, spec)
    return sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--engine", choices=ENGINES)
    check.add_argument("--restore", action="store_true")
    run = commands.add_parser("run", allow_abbrev=False)
    report = commands.add_parser("report")
    for sub in (run, report):
        sub.add_argument("--engine", choices=ENGINES, required=True)
        sub.add_argument("--run-id", required=True)
    run.add_argument("--arm", choices=("a", "b", "both"), required=True)
    run.add_argument("--pilot", action="store_true")
    run.add_argument("--concurrency", type=int, default=32)
    run.add_argument("--allow-paid", action="store_true", required=True)
    args = cli.parse_args()
    if args.command != "check" and not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        cli.error("Use an alphanumeric run ID with optional hyphens or underscores")
    for engine in [args.engine] if args.engine else ENGINES:
        root = HERE / "runs" / engine / getattr(args, "run_id", "preflight")
        if args.command == "report":
            from metrics import summarize

            summarize(root)
            return
        exp, plan, items, secrets = study_plan(
            engine, read(DATA / "manifest.json"), root, getattr(args, "pilot", False), args.command == "run"
        )
        verify_data(items)
        if args.command == "check":
            if args.restore:
                asyncio.run(verify_environment(exp, plan, items))
            info = dict(
                engine=engine,
                manifest_sha256=sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
                protocol_sha256=sha256((HERE / "protocol.yaml").read_bytes()).hexdigest(),
                source_sha256=provenance(plan)["source_sha256"],
                methods=list(plan.methods),
                cases=len(plan.cases),
                seeds=len(POINTS) * len(items),
                checked_environment_archives=len(items) if args.restore else 0,
                scope={a: scope(a, items) for a in ("a", "b", "both")},
            )
            print(json.dumps(info), flush=True)
            write_json(DATA / (engine + ("-restore" if args.restore else "-check") + ".json"), info)
            continue
        if args.concurrency < 1:
            cli.error("Concurrency must be positive")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with checkpoint.exclusive_run(root):
            fingerprint = seal(root, plan, engine, items)
            print(engine, scope(args.arm, items), flush=True)
            try:
                failed = asyncio.run(
                    run_grid(exp, plan, secrets, fingerprint, items, DATA, root, args.arm, args.concurrency)
                )
            finally:
                from metrics import summarize

                summarize(root)
            if failed:
                raise SystemExit(f"{len(failed)} paused cells, see {root}/progress.csv")


if __name__ == "__main__":
    main()
