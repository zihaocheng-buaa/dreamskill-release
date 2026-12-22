"""Start each measurement at a clean SDK checkpoint with an isolated evaluation environment."""

import asyncio
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from states import EPOCHS, POINTS, digest, read, save_seed

from dreamskill_eval import checkpoint, runner
from dreamskill_eval.models import summarize_calls
from eval.recorder import utc_timestamp, write_json


def seed_for(inputs, output, item, point):
    if point in POINTS:
        return inputs / point, item["points"][point]
    if point == "e02":
        return inputs / "p100", item["points"]["p100"]
    previous = output / EPOCHS[EPOCHS.index(point) - 1]
    return previous / "outgoing", read(previous / "handoff.json")


def import_seed(root, seed, environment, item, version):
    """Tell the environment which sessions are complete, independently of what the method saw."""
    done = item["case"]["learning_session_ids"] if environment else []
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "import"
        staging.mkdir()
        (staging / "workspace").symlink_to((seed / "workspace").resolve(), target_is_directory=True)
        if environment:
            (staging / "environment").symlink_to(environment.resolve(), target_is_directory=True)
        offsets = {}
        for name in ("events", "versions", "decisions"):
            (staging / f"{name}.jsonl").touch(mode=0o600)
            offsets[name] = 0
        write_json(
            staging / "checkpoint.json",
            dict(
                person_ref=item["person_ref"],
                version=version,
                pending=False,
                state=read(seed / "state.json"),
                workspace="import/workspace",
                completed=done,
                initial_version=version,
                frozen_version=None,
                offsets=offsets,
            ),
        )
        staging.rename(root / "import")


def export_learning(root, row, case):
    """Seal the last successful learning checkpoint before the first terminal request."""
    if (root / "handoff.json").exists():
        return
    for attempt in [row, *reversed(row["attempts"])]:
        path = root / attempt["directory"] / "checkpoint.json"
        if not path.exists():
            continue
        ck = read(path)
        if ck["pending"] or ck["completed"] != list(case.learning_session_ids):
            raise ValueError("Expected exactly one complete learning epoch")
        with TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "outgoing"
            save_seed(out, row["method"], ck["state"], root / ck["workspace"])
            if (root / "outgoing").exists():
                if digest(root / "outgoing") != digest(out):
                    raise ValueError("Interrupted export differs from the learning checkpoint")
            else:
                out.rename(root / "outgoing")
        write_json(root / "handoff.json", dict(version=ck["version"], sha256=digest(root / "outgoing")))
        return
    raise ValueError("Missing final learning checkpoint")


def cell_manifest(root, plan, case, item, point, meta, fingerprint):
    method = item["method"]
    scoped = replace(plan, cases=(case,), methods={method: plan.methods[method]})
    row = dict(
        method=method,
        level=case.level,
        user_id=case.user_id,
        repeat=1,
        directory="attempt",
        status="queued",
        completed=[],
        unexecuted=[*case.learning_session_ids, *case.terminal_session_ids],
        errors=[],
        run_status=None,
        score_status=None,
        initial_version=None,
        frozen_version=None,
        costs=summarize_calls([]),
        workspace=None,
    )
    inputs = sha256((fingerprint + meta["sha256"] + point).encode()).hexdigest()
    return dict(
        format_version="dreamskill-experiment-v1",
        run_id=root.name,
        run_dir=str(root),
        status="running",
        started_at=utc_timestamp(),
        closed_at=None,
        plan=scoped.to_dict(),
        effective_models=plan.config["models"],
        concurrency=1,
        first=False,
        trajectories=[row],
        versions={"study_sha256": fingerprint},
        inspection=None,
        input_sha256=inputs,
        auto_recover=True,
        study=dict(
            alias=item["alias"],
            point=point,
            source_version=meta["version"],
            imported_environment_sessions=len(case.learning_session_ids) if point in POINTS else 0,
            prefix_sessions=meta.get("learned"),
        ),
    )


async def run_cell(experiment, plan, case, secrets, fingerprint, item, inputs, output, point):
    root = output / point
    root.mkdir(parents=True, exist_ok=True)
    seed, meta = seed_for(inputs, output, item, point)
    if digest(seed) != meta["sha256"]:
        raise ValueError(f"{point}: seed digest mismatch")
    manifest = cell_manifest(root, plan, case, item, point, meta, fingerprint)
    row = manifest["trajectories"][0]
    if (root / "run.json").exists():
        checkpoint.resume_rows(root, manifest)
    else:
        if not (root / "import").exists():
            env = inputs / "environment" if point in POINTS else None
            import_seed(root, seed, env, item, meta["version"])
        row["attempts"] = [dict(directory="import", status="imported", workspace="import/workspace")]

    def record(event):
        if (
            point in ("e02", "e03")
            and event["phase"] == "learning"
            and event["status"] == "running"
            and event["completed"] == len(case.learning_session_ids)
        ):
            export_learning(root, row, case)
        write_json(root / "progress.json", event)

    if row["status"] == "queued":
        jobs = [(item["method"], case, 1)]
        await runner._schedule(root, manifest, jobs, experiment, plan, secrets, record, None)
    if row["status"] != "completed":
        manifest["status"] = "failed"
        write_json(root / "run.json", manifest)
        return False
    if row["initial_version"] != meta["version"]:
        raise ValueError("Initial version differs from the requested checkpoint")
    if point in POINTS and row["frozen_version"] != meta["version"]:
        raise ValueError("A frozen probe changed its starting state")
    if point in ("e02", "e03") and row["frozen_version"] != read(root / "handoff.json")["version"]:
        raise ValueError("A terminal version differs from the exported learning state")
    return True


def paths(arm):
    """Separate independent A probes from the ordered chain, sharing p100 exactly once."""
    if arm == "a":
        return [(p,) for p in POINTS]
    if arm == "b":
        return [EPOCHS]
    return [EPOCHS, *((p,) for p in POINTS[:-1])]


async def run_grid(experiment, plan, secrets, fingerprint, items, data, root, arm, concurrency):
    panel_path = root / "panels.json"
    panels = set(read(panel_path)) if panel_path.exists() else set()
    panels.update(["A", "B"] if arm == "both" else [arm.upper()])
    write_json(panel_path, sorted(panels))
    cases = {(c.level, c.user_id): c for c in plan.cases}
    slots = asyncio.Semaphore(concurrency)
    failures = []

    async def chain(item, sequence):
        case = cases[item["case"]["level"], item["case"]["user_id"]]
        target = Path(item["method"]) / item["alias"]
        inputs = data / item["engine"] / target
        for point in sequence:
            async with slots:
                ok = await run_cell(
                    experiment, plan, case, secrets, fingerprint, item, inputs, root / target, point
                )
            print(target / point, "completed" if ok else "paused", flush=True)
            if not ok:
                failures.append(str(target / point))
                break

    async with asyncio.TaskGroup() as group:
        for item in items:
            for sequence in paths(arm):
                group.create_task(chain(item, sequence))
    return failures
