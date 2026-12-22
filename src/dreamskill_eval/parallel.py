"""Schedule isolated terminal sessions and assemble them in public plan order."""

from __future__ import annotations

import asyncio
from copy import copy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from eval import EvalEnv
from eval.dataset import read_json
from eval.recorder import safe_filename_component, write_json

from .checkpoint import _JOURNALS
from .evidence import ProtocolError


def _session_path(user, index, sid):
    return Path("trajectories") / user / "sessions" / f"{index:04d}_{safe_filename_component(sid)}.json"


class ParallelTests:
    """Keep the original learning checkpoint and one durable commit per finished Test."""

    def __init__(self, slots, on_freeze):
        self.slots = slots
        self.on_freeze = on_freeze
        self.learning = False
        self.ready = {}
        self.case = None

    async def __aenter__(self):
        await self.slots.acquire()
        self.learning = True
        return self

    def release(self):
        if self.learning:
            self.slots.release()
            self.learning = False

    async def __aexit__(self, *args):
        self.release()

    async def run(self, owner, case):
        log = owner.log
        self.case = case
        self.release()
        frozen = read_json(log.directory / "checkpoint.json")
        prefix = list(case.learning_session_ids)
        if frozen["pending"] or frozen["completed"][:len(prefix)] != prefix or frozen["version"] != owner.version:
            raise ProtocolError("invalid learning prefix")
        write_json(log.directory / "frozen.json", {**frozen, "completed": prefix})
        self.on_freeze(log.row)
        log.stage, log.session_id, log.turn = "test_ready", None, None
        log.notify()
        tasks = [
            asyncio.create_task(self._test(owner, index, sid))
            for index, sid in enumerate(case.terminal_session_ids) if sid not in log.row["completed"]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _test(self, owner, index, sid):
        log = owner.log
        key = Path("tests") / f"{index:04d}"
        identity = {"session": sid, "version": owner.version, "person": owner.resources.person_ref}
        for attempt in reversed(log.row.get("attempts", [])):
            source = log.root / attempt["directory"] / key
            if (source / "done.json").is_file():
                if read_json(source / "done.json") != identity:
                    raise ProtocolError("different frozen source for completed Test")
                self._confirm(log, sid, source)
                return
        async with self.slots:
            branch = copy(owner)
            child = branch.log = copy(log)
            child.directory = log.directory / key
            child.directory.mkdir(parents=True)
            child.session_id, child.turn, child.stage = sid, None, "next_session"
            child.latest = None
            child.row = {**log.row, "errors": []}
            child._failures = []
            for name in _JOURNALS:
                (child.directory / f"{name}.jsonl").touch()
            token = log.active.set(child)
            try:
                await self._play(branch, sid)
                write_json(child.directory / "done.json", identity)
            except BaseException as exc:
                if not log.row["errors"]:
                    log.stage, log.session_id, log.turn = child.stage, sid, child.turn
                    log.latest = child.latest
                log.fail(exc)
                raise
            finally:
                log.active.reset(token)
            self._confirm(log, sid, child.directory)

    def _confirm(self, log, sid, directory):
        self.ready[sid] = directory
        log.row["unexecuted"].remove(sid)
        log.row["completed"].append(sid)
        log.stage, log.session_id, log.turn = "session_completed", sid, None
        log.notify()

    async def _play(self, branch, sid):
        user = self.case.user_id
        directory = branch.log.directory
        config = self.config.model_copy(update={
            "output_dir": directory / "environment", "terminal_session_ids": {user: (sid,)},
        })
        env = branch.env = await EvalEnv.init(config)
        try:
            await env.reset(user)
            env.restore_sessions(self.config.output_dir, self.case.learning_session_ids)
            raw = await env.next_session(phase="terminal")
            if raw is None or raw.session_id != sid or raw.phase != "terminal":
                raise ProtocolError("wrong parallel Test session")
            await branch._session(raw, branch.frozen)
            if await env.next_session(phase="terminal") is not None:
                raise ProtocolError("unexpected extra Test session")
        finally:
            report = await env.close()
        if report.run_status != "completed" or report.score_status != "completed":
            raise ProtocolError("incomplete parallel Test")
        record = env.run_dir / _session_path(user, len(self.case.learning_session_ids), sid)
        (directory / "session.json").hardlink_to(record)
        shutil.rmtree(env.run_dir)

    async def assemble(self, log):
        """Restore byte-identical records through the standard environment and score them once together."""
        case = self.case
        done = set(log.row["completed"])
        ordered = [*case.learning_session_ids, *case.terminal_session_ids]
        if done != set(ordered):
            raise ProtocolError("parallel Test results incomplete")
        log.row["completed"] = ordered
        config = self.config.model_copy(update={"output_dir": log.directory / "environment"})
        env = await EvalEnv.init(config)
        try:
            await env.reset(case.user_id)
            with TemporaryDirectory(dir=log.directory) as stage:
                for index, sid in enumerate(ordered):
                    name = _session_path(case.user_id, index, sid)
                    source = self.ready[sid] / "session.json" if sid in self.ready else self.config.output_dir / name
                    dst = Path(stage) / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.hardlink_to(source)
                env.restore_sessions(Path(stage), ordered)
        finally:
            report = await env.close()
        data = read_json(log.directory / "checkpoint.json")
        for name in _JOURNALS:
            with (log.directory / f"{name}.jsonl").open("ab") as out:
                for sid in case.terminal_session_ids:
                    if sid in self.ready:
                        with (self.ready[sid] / f"{name}.jsonl").open("rb") as src:
                            shutil.copyfileobj(src, out)
                data["offsets"][name] = out.tell()
        write_json(log.directory / "checkpoint.json", {**data, "completed": ordered, "environment": "environment"})
        return report
