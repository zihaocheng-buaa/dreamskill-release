"""Route each session through its original simulator, with one learner per group and method."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import os
import re

from dreamskill_eval import checkpoint
from dreamskill_eval.evidence import Journal, provenance
from dreamskill_eval.models import ModelServices, summarize_calls
from eval import EvalEnv
from eval.dataset import read_json
from eval.recorder import utc_timestamp, write_json

from results import export, references, terminal_dir
from study import METHODS, OUT, inspect_study
from terminals import ParallelTrajectory, env_config


class MixedEnv:
    def __init__(self, group, envs):
        self.group = group
        self.envs = envs
        self.routes = group.routes()
        self.order = {
            "learning": group.learning_session_ids,
            "terminal": group.terminal_session_ids,
        }
        self.cursor = {"learning": 0, "terminal": 0}

    async def reset(self, user_id):
        if user_id != self.group.user_id:
            raise ValueError("Unexpected group")
        for case in self.group.cases:
            await self.envs[case.level].reset(case.user_id)

    def restore_sessions(self, source, completed):
        ordered = self.order["learning"] + self.order["terminal"]
        if tuple(completed) != ordered[: len(completed)]:
            raise ValueError("The checkpoint is not a prefix of this mixed trajectory")
        for level, env in self.envs.items():
            # The first test's environment owns this level's original learning archive.
            archive = terminal_dir(source.parent, level, 0) / "environment"
            env.restore_sessions(archive, [s for s in completed if self.routes[s] == level])
        self.cursor["learning"] = min(len(completed), len(self.order["learning"]))
        self.cursor["terminal"] = len(completed) - self.cursor["learning"]

    async def next_session(self, *, phase):
        if phase == "terminal" and self.cursor["learning"] != len(self.order["learning"]):
            raise ValueError("All learning sessions must precede terminal testing")
        i = self.cursor[phase]
        if i == len(self.order[phase]):
            for env in self.envs.values():
                if await env.next_session(phase=phase) is not None:
                    raise ValueError("Unexpected extra session")
            return None
        expected = self.order[phase][i]
        turn = await self.envs[self.routes[expected]].next_session(phase=phase)
        if turn is None or turn.session_id != expected:
            raise ValueError("Wrong source session")
        self.cursor[phase] += 1
        return turn

    async def step(self, turn, reply):
        return await self.envs[self.routes[turn.session_id]].step(turn, reply)

    async def call_tool(self, turn, call):
        return await self.envs[self.routes[turn.session_id]].call_tool(turn, call)


def job_row(method, group):
    return dict(
        method=method,
        user_id=group.user_id,
        level="mixed",
        repeat=1,
        directory=f"jobs/{method}/{group.user_id}",
        status="queued",
        completed=[],
        unexecuted=[*group.learning_session_ids, *group.terminal_session_ids],
        errors=[],
        initial_version=None,
        frozen_version=None,
        workspace=None,
    )


async def execute(exp, method, group, log):
    row = log.row
    row["status"] = "running"
    log.directory.mkdir(parents=True)
    checkpoint.initialize_calls(log)
    for name in ("versions", "events", "decisions", "failures"):
        (log.directory / f"{name}.jsonl").touch(mode=0o600)
    log.notify()
    models = exp.models
    services = ModelServices(
        models.method,
        models.simulator,
        rubric_check=models.rubric_check,
        rubric_check_reasoning_effort=models.rubric_check_reasoning_effort,
        rubric_check_max_tokens=models.rubric_check_max_tokens,
        rubric_check_retry_max_tokens=models.rubric_check_retry_max_tokens,
        record=log.call,
        trace=log.trace,
    )

    try:
        async with services, AsyncExitStack() as stack:
            envs = {}
            try:
                log.stage = "environment_init"
                for case in group.cases:
                    config = env_config(exp, services, log, case, 0)
                    envs[case.level] = await EvalEnv.init(config)
                    stack.push_async_callback(envs[case.level].close)
                await ParallelTrajectory(MixedEnv(group, envs), services, log, exp).run(method, group)
                log.stage = "score"
            except BaseException as exc:
                log.fail(exc)
                raise
    except Exception as exc:
        log.fail(exc)
    finally:
        row["costs"] = summarize_calls(checkpoint.calls(log))
        row["status"] = "cancelled" if log.cancelled else ("failed" if row["errors"] else "completed")
        log.stage = "finish"
        log.notify()


async def run(name):
    exp, check, groups, plan = inspect_study()
    if read_json(OUT / "prepared/plan.json") != plan:
        raise ValueError("Repeat the offline check for the current code and plan")
    references(groups)
    keys, endpoints = [], {}
    for role, settings in exp.models.roles().items():
        url, key = settings.resolve_endpoint()
        keys.append(key)
        endpoints[role] = settings.model_copy(update={"base_url": url})
    exp = exp.model_copy(update={"models": exp.models.model_copy(update=endpoints)})
    root = OUT / "runs" / name
    jobs = [(group, job_row(method, group)) for method in METHODS for group in groups]
    manifest = dict(
        status="running",
        pid=os.getpid(),
        started_at=utc_timestamp(),
        plan=plan,
        versions=provenance(check),
        effective_models=exp.models.model_dump(mode="json"),
        max_turns=exp.max_turns,
        methods=check.to_dict()["methods"],
        trajectories=[row for _, row in jobs],
    )
    root.mkdir(parents=True, mode=0o700)

    def progress(event):
        with (root / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(at=utc_timestamp(), **event), allow_nan=False) + "\n")
        write_json(root / "run.json", manifest)

    write_json(root / "run.json", manifest)
    outcomes = await asyncio.gather(
        *(
            execute(
                exp,
                check.methods[row["method"]],
                group,
                Journal(root, row, progress, tuple(keys)),
            )
            for group, row in jobs
        ),
        return_exceptions=True,
    )
    manifest["status"] = "incomplete"
    manifest["closed_at"] = utc_timestamp()
    write_json(root / "run.json", manifest)
    for error in outcomes:
        if isinstance(error, BaseException):
            raise error
    export(groups, root, manifest["trajectories"])
    if any(row["status"] != "completed" for _, row in jobs):
        raise RuntimeError(f"Incomplete trajectories. Inspect {root / 'run.json'} before any recovery.")
    manifest["status"] = "completed"
    write_json(root / "run.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--allow-paid", required=True, action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("Choose a new local run name")
    asyncio.run(run(args.run_name))
