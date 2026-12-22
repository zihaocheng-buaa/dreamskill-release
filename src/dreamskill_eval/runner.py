"""Check once, then schedule independent method, person and repeat trajectories."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from copy import deepcopy
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import uuid4

from eval import EvalConfigError, EvalEnv, RunConfig
from eval.recorder import utc_timestamp, write_json

from . import checkpoint, recovery
from .discovery import CheckedMethod
from .evidence import Journal, ProtocolError, provenance
from .experiment import Experiment, Inspection, RunResult
from .models import ModelServices, summarize_calls
from .parallel import ParallelTests
from .selection import CheckedCase
from .trajectory import Trajectory


async def _execute(
    experiment: Experiment, method: CheckedMethod, case: CheckedCase, log: Journal, parallel=None,
) -> None:
    row = log.row
    row["status"] = "running"
    services = None
    try:
        log.directory.mkdir(parents=True)
        checkpoint.initialize_calls(log)
        for name in ("versions", "events", "decisions", "failures"):
            (log.directory / f"{name}.jsonl").touch(mode=0o600)
        log.notify()
        services = ModelServices(
            experiment.models.method, experiment.models.simulator,
            rubric_check=experiment.models.rubric_check,
            rubric_check_reasoning_effort=experiment.models.rubric_check_reasoning_effort,
            rubric_check_max_tokens=experiment.models.rubric_check_max_tokens,
            rubric_check_retry_max_tokens=experiment.models.rubric_check_retry_max_tokens,
            record=log.call, trace=log.trace,
            start=log.begin if log.auto_recover else None, auto_recover=log.auto_recover,
        )
        async with services:
            log.stage = "environment_init"
            config = RunConfig(
                **case.run_kwargs(experiment.dataset_dir), output_dir=log.directory / ("learning" if parallel else "environment"),
                simulator=services.simulator, rubric_check=services.rubric_check,
                max_turns=experiment.max_turns, system_name=row["method"],
            )
            if parallel:
                parallel.config = config
            env = await EvalEnv.init(config)
            try:
                await Trajectory(env, services, log).run(method, case, parallel)
            except BaseException as exc:
                log.fail(exc)
                raise
            finally:
                log.stage = "score"
                error = None
                if row["errors"]:
                    first = row["errors"][0]
                    error = f"{first['stage']}: {first['type']}"
                try:
                    report = await env.close(error=error)
                except asyncio.CancelledError as exc:
                    log.fail(exc)
                    report = await env.close(error=error)
                if parallel and not row["errors"]:
                    report = await parallel.assemble(log)
                row.update(run_status=report.run_status, score_status=report.score_status)
                if not row["errors"] and (report.run_status != "completed" or report.score_status != "completed"):
                    raise ProtocolError("incomplete environment run or scoring")
                log.stage = "close_models"
    except (Exception, asyncio.CancelledError) as exc:
        log.fail(exc)
    finally:
        if services is not None:
            row["costs"] = summarize_calls(checkpoint.calls(log) if row.get("attempts") else services.records)
        row["status"] = "failed" if row["errors"] else "completed"
        if log.cancelled:
            row["status"] = "cancelled"
        log.stage = "finish"
        try:
            log.notify()
        except (Exception, asyncio.CancelledError) as exc:
            log.fail(exc)
            row["status"] = "cancelled" if log.cancelled else "failed"
    if log.cancelled:
        raise asyncio.CancelledError()


async def run_experiment(
    experiment: Experiment, concurrency: int, first: bool, progress: Callable | None, after_first: Inspection | None,
    resume: str | Path | None = None, auto_recover: bool = False,
) -> RunResult:
    """Seal the scheduled scope, including work that never started after cancellation."""
    plan = experiment.check()
    if not plan.ok:
        raise ValueError("\n".join(plan.errors))

    endpoints = {}
    secrets = []
    for role, settings in experiment.models.roles().items():
        try:
            url, key = settings.resolve_endpoint()
        except (EvalConfigError, ValueError):
            raise ValueError(
                f"models.{role}: check base_url or OPENAI_BASE_URL and credential variable {settings.api_key_env}"
            ) from None
        secrets.append(key)
        endpoints[role] = settings.model_copy(update={"base_url": url})
    experiment = experiment.model_copy(update={"models": experiment.models.model_copy(update=endpoints)})
    root = Path(resume).expanduser().resolve() if resume is not None else experiment.output_dir / f"run-{uuid4().hex}"
    ordered = sorted(plan.methods, key=lambda name: name in plan.paired_tests)
    jobs = (
        (name, case, repeat) for name in ordered for case in plan.cases
        for repeat in range(1, experiment.repeats + 1)
    )
    scheduled = list(islice(jobs, 1) if first else jobs)
    rows: list[dict[str, Any]] = [
        {
            "method": name, "level": case.level, "user_id": case.user_id, "repeat": repeat,
            "directory": f"trajectories/{index:06d}", "status": "queued", "completed": [],
            "unexecuted": [*case.learning_session_ids, *case.terminal_session_ids], "errors": [],
            "run_status": None, "score_status": None, "initial_version": None, "frozen_version": None,
            "costs": summarize_calls([]), "workspace": None,
            **({"reused_learning": len(case.learning_session_ids)} if name in plan.paired_tests else {}),
        }
        for index, (name, case, repeat) in enumerate(scheduled, 1)
    ]
    inspection = {"status": "pending"} if after_first is not None else None
    manifest = {
        "format_version": "dreamskill-experiment-v1", "run_id": root.name, "run_dir": str(root),
        "status": "running", "started_at": utc_timestamp(), "closed_at": None,
        "plan": plan.to_dict(), "effective_models": experiment.models.model_dump(mode="json"),
        "concurrency": concurrency, "first": first, "trajectories": rows, "versions": provenance(plan),
        "inspection": inspection, "input_sha256": checkpoint.input_digest(experiment.dataset_dir, plan.cases),
    }
    if auto_recover:
        manifest["auto_recover"] = True
    if resume is None:
        root.mkdir(parents=True, mode=0o700)
    with checkpoint.exclusive_run(root):
        if resume is not None:
            checkpoint.resume_rows(root, manifest)
        return await _schedule(root, manifest, scheduled, experiment, plan, secrets, progress, after_first)


async def _schedule(root, manifest, scheduled, experiment, plan, secrets, progress, after_first):
    rows = manifest["trajectories"]
    inspection = manifest["inspection"]
    concurrency = manifest["concurrency"]
    write_json(root / "run.json", manifest)
    dependents = {}
    for (name, case, repeat), row in zip(scheduled, rows, strict=True):
        if name in plan.paired_tests and row["status"] == "queued":
            source = (plan.paired_tests[name], case, repeat)
            dependents.setdefault(source, []).append(((name, case, repeat), row))
    queue = iter(
        (job, row) for job, row in zip(scheduled, rows, strict=True)
        if job[0] not in plan.paired_tests and (row["status"] == "queued" or job in dependents)
    )
    total = sum(
        len(case.terminal_session_ids) + (0 if name in plan.paired_tests else len(case.learning_session_ids))
        for name, case, _ in scheduled
    )

    slots = asyncio.Semaphore(concurrency)
    paired_workers = []

    def launch_paired(job, row):
        if inspection is not None and inspection["status"] == "pending":
            return
        for target, test in dependents.pop(job, []):
            test["learning_source"] = {
                "method": row["method"], "directory": row["directory"], "version": row["frozen_version"],
                "workspace": row["workspace"], "frozen_prefix": True,
            }
            paired_workers.append(asyncio.create_task(execute(target, test)))

    def notify(event):
        done = sum(max(0, len(r["completed"]) - r.get("reused_learning", 0)) for r in rows)
        progress({**event, "total_sessions": total, "completed_sessions": done})

    async def execute(job, row) -> None:
        name, case, _ = job
        recover = manifest.get("auto_recover", False)
        fresh = deepcopy({k: v for k, v in row.items() if k not in ("attempts", "recovery")}) if recover else None
        while True:
            log = Journal(root, row, notify if progress is not None else None, tuple(secrets), auto_recover=recover)
            if experiment.parallel_tests:
                async with ParallelTests(slots, lambda source: launch_paired(job, source)) as batch:
                    await _execute(experiment, plan.methods[name], case, log, batch)
            else:
                await _execute(experiment, plan.methods[name], case, log)
            again = recover and recovery.retry_session(log)
            write_json(root / "run.json", manifest)
            if recover and row.get("recovery"):
                log.stage = "recovery_" + row["recovery"]["status"]
                log.notify()
            if not again:
                return
            await asyncio.sleep(recovery.RESTART_DELAYS[row["recovery"]["count"] - 1])
            previous = row.copy()
            row.clear()
            row.update(deepcopy(fresh), recovery=previous["recovery"].copy())
            row["recovery"]["status"] = "resuming"
            checkpoint.new_attempt(root, row, previous)
            write_json(root / "run.json", manifest)

    async def worker() -> None:
        for job, row in queue:
            if row["status"] == "queued":
                await execute(job, row)
            if experiment.parallel_tests:
                if row["status"] == "completed":
                    launch_paired(job, row)
                continue
            if row["status"] == "completed":
                for target, test in dependents.get(job, []):
                    test["learning_source"] = {
                        "method": row["method"], "directory": row["directory"], "version": row["frozen_version"],
                        "workspace": row["workspace"],
                    }
                    await execute(target, test)

    workers = []
    status = "failed"
    try:
        if after_first is not None:
            if rows[0]["status"] == "queued":
                await execute(scheduled[0], rows[0])
            if rows[0]["status"] != "completed":
                inspection["status"] = "first_failed"
            else:
                try:
                    approved = await after_first(root, deepcopy(rows[0]))
                except Exception as exc:
                    inspection.update(status="failed", error=type(exc).__name__)
                else:
                    inspection["status"] = "approved" if approved is True else "rejected"
                write_json(root / "run.json", manifest)
        if inspection is None or inspection["status"] == "approved":
            remaining = len(rows) - int(inspection is not None)
            workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, remaining))]
            if workers:
                await asyncio.gather(*workers)
            await asyncio.gather(*paired_workers)
            if all(row["status"] == "completed" for row in rows):
                status = "completed"
    except BaseException as exc:
        if isinstance(exc, asyncio.CancelledError):
            status = "cancelled"
            if inspection is not None and inspection["status"] == "pending":
                inspection["status"] = "cancelled"
        for task in (*workers, *paired_workers):
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, *paired_workers, return_exceptions=True)
        raise
    finally:
        for row in rows:
            if row["status"] == "queued":
                row["status"] = "cancelled" if status == "cancelled" else "unexecuted"
        manifest.update(status=status, closed_at=utc_timestamp())
        write_json(root / "run.json", manifest)
    return RunResult(root, status, tuple(rows), inspection)
