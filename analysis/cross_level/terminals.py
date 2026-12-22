"""Run the official terminal loop with one environment per frozen test session."""

import asyncio
from copy import copy

from dreamskill_eval.trajectory import Trajectory
from eval import EvalEnv, RunConfig

from results import terminal_dir, terminal_score


def env_config(exp, services, log, case, index):
    fields = case.run_kwargs(exp.dataset_dir)
    fields["terminal_session_ids"] = {case.user_id: (case.terminal_session_ids[index],)}
    return RunConfig(
        **fields,
        output_dir=terminal_dir(log.directory, case.level, index) / "environment",
        simulator=services.simulator,
        rubric_check=services.rubric_check,
        max_turns=exp.max_turns,
        system_name=log.row["method"],
    )


class ParallelTrajectory(Trajectory):
    """Keep the learner's lifecycle, including settlement and a single freeze, on the parent."""

    def __init__(self, env, models, log, exp):
        super().__init__(env, models, log)
        self.exp = exp

    async def _phase(self, owner, planned):
        if self.log.phase == "learning":
            return await super()._phase(owner, planned)
        group = self.env.group
        if owner is not self.frozen or self.pending or planned != group.terminal_session_ids:
            raise RuntimeError("Terminal tasks require the confirmed frozen version")
        self._verify_state()
        log = self.log
        row = log.row
        log.stage = "parallel_terminal"
        log.session_id = None
        row["terminal"] = {
            sid: {"level": self.env.routes[sid], "status": "running", "version": row["frozen_version"]}
            for sid in planned
        }
        log.notify()
        results = await asyncio.gather(
            *(self._test(case, i) for case in group.cases for i in range(len(case.terminal_session_ids))),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self._verify_state()
        if row["unexecuted"]:
            raise RuntimeError("Missing terminal reports")

    async def _test(self, case, index):
        # The frozen owner opens a fresh session on every call. Keep the shared ContextVars
        # for model usage and decisions, but give the SDK separate cursors and checkpoints.
        sid = case.terminal_session_ids[index]
        parent = self.log
        row = parent.row
        status = row["terminal"][sid]
        worker = copy(self)
        log = worker.log = copy(parent)
        log.progress = None
        log.session_id = sid
        log.stage = "restore_learning"
        log.directory = terminal_dir(parent.directory, case.level, index)
        log.row = dict(row, directory=str(log.directory.relative_to(log.root)), completed=[], unexecuted=[sid])
        env = None
        try:
            base = self.env.envs[case.level]
            if index == 0:
                # The original level environment was configured with just its first test.
                env = base
            else:
                config = env_config(self.exp, self.models, parent, case, index)
                env = await EvalEnv.init(config)
            try:
                if index:
                    await env.reset(case.user_id)
                    env.restore_sessions(base.run_dir, case.learning_session_ids)
                worker.env = env
                for name in ("versions", "events", "decisions", "failures"):
                    (log.directory / f"{name}.jsonl").touch(mode=0o600)
                # Method scopes override this label when emitting their own wire traces.
                token = log.callback.set({**log.location(), "stage": "step"})
                try:
                    await Trajectory._phase(worker, self.frozen, (sid,))
                finally:
                    log.callback.reset(token)
            finally:
                await env.close()
            log.stage = "score"
            self._verify_state()
            score = terminal_score(parent.directory, row, case, index)
            status.update(status="completed", score=score)
        except BaseException as exc:
            status.update(status="failed", error=type(exc).__name__)
            log.fail(exc)
            raise
        finally:
            # Concurrent completions must not change the published order.
            row["completed"] = list(self.env.group.learning_session_ids) + [
                key for key, task in row["terminal"].items() if task["status"] == "completed"
            ]
            row["unexecuted"] = [key for key, task in row["terminal"].items() if task["status"] != "completed"]
            parent.notify()
