"""Drive one person in public session order, keeping raw turns inside the runner."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import inspect
from typing import Any
from weakref import WeakValueDictionary

from eval import AssistantReply, EvalEnv, SessionEnd, TurnInput

from .checkpoint import paired_checkpoint, previous_checkpoint, restore_journals, save_checkpoint
from .discovery import CheckedMethod
from .evidence import Journal, ProtocolError
from .method import Receipt, Resources
from .models import ModelServices
from .projection import Timeline
from .selection import CheckedCase


def _require_none(callback: str, result: Any) -> None:
    if result is not None:
        if inspect.iscoroutine(result):
            result.close()
        raise ProtocolError(f"{callback} must return None")


class Trajectory:
    """Own callback ordering, version checks and cleanup for one independent learner."""

    def __init__(self, env: EvalEnv, models: ModelServices, log: Journal) -> None:
        self.env = env
        self.models = models
        self.log = log
        self.saved = previous_checkpoint(log)
        self.paired = paired_checkpoint(log) if not self.saved else None
        origin = self.saved or self.paired
        self.resources = Resources(
            models.method, workspace_root=log.root / "workspaces", record=lambda data: log.active.get().decision(data),
            person_ref=origin[1]["person_ref"] if origin else None,
        )
        log.row["workspace"] = self.resources.workspace.relative_to(log.root).as_posix()
        self.learner = None
        self.frozen = None
        self.version = None
        self.pending = False
        self.session_type = None
        self.sessions = WeakValueDictionary()

    @contextmanager
    def _scope(self, stage: str, *, update: bool = False):
        self.log.stage = stage
        with self.models.scope(
            self.log.phase, session_id=self.log.session_id, turn=self.log.turn,
            purpose="update" if update else "answer",
        ) as costs:
            token = self.log.callback.set(self.log.location())
            try:
                yield costs
            finally:
                self.log.callback.reset(token)

    def _verify_state(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ProtocolError("expected a nonempty personal state version")
        if self.learner.version != self.version:
            raise ProtocolError("personal version differs from the last confirmed version")
        if self.frozen is not None and self.frozen.version != self.version:
            raise ProtocolError("frozen version differs from the last confirmed version")

    def _accept(self, receipt: Receipt) -> None:
        if not isinstance(receipt, Receipt):
            raise ProtocolError("expected a learning receipt")
        receipt = Receipt.model_validate(receipt.model_dump())
        self.log.version(before=self.version, receipt=receipt.model_dump(mode="json"))
        if receipt.decision == "unchanged" and receipt.version != self.version:
            raise ProtocolError("unchanged decision changed the version")
        if receipt.decision == "commit" and receipt.version == self.version:
            raise ProtocolError("commit did not change the version")
        self.version = receipt.version
        self.pending = receipt.decision == "pending"
        self._verify_state()

    async def _respond(self, raw: TurnInput, session: Any, timeline: Timeline) -> str:
        try:
            with timeline.bind(raw, self.env.call_tool) as turn:
                answer = await session.respond(turn)
        finally:
            await self.models.finish_response()
        if not isinstance(answer, str) or not answer.strip():
            raise ProtocolError("respond must return nonblank text")
        self._verify_state()
        return answer

    async def _turns(self, raw: TurnInput, session: Any, timeline: Timeline) -> None:
        log = self.log
        while True:
            log.turn = raw.turn
            self._verify_state()
            with self._scope("respond") as costs:
                try:
                    answer = await self._respond(raw, session, timeline)
                except Exception as exc:
                    log.fail(exc)
                    log.stage = "failed_reply"
                    failed = AssistantReply.failed(type(exc).__name__, usage=costs.usage)
                    with self.models.environment(raw.phase, session_id=raw.session_id, turn=raw.turn):
                        await self.env.step(raw, failed)
                    raise
            log.stage = "step"
            with self.models.environment(raw.phase, session_id=raw.session_id, turn=raw.turn):
                result = await self.env.step(raw, AssistantReply(content=answer, usage=costs.usage))
            if isinstance(result, SessionEnd) and result.stop_reason in ("simulator_error", "system_error"):
                raise ProtocolError(result.stop_reason)
            exchange = timeline.advance(result)
            with self._scope("learn_turn", update=True):
                _require_none("learn_turn", await session.learn_turn(exchange))
            self._verify_state()
            if isinstance(result, SessionEnd):
                return
            raw = result

    async def _session(self, raw: TurnInput, owner: Any) -> None:
        log = self.log
        log.turn = raw.turn
        timeline = Timeline(self.resources.person_ref, raw, record=log.event)
        log.turn = None
        self._verify_state()
        with self._scope("open_session"):
            session = await owner.open_session()
        if id(session) in self.sessions:
            raise ProtocolError("open_session reused a closed session")
        try:
            self._verify_state()
            if self.session_type is None:
                self.session_type = type(session)
            if type(session) is not self.session_type:
                raise ProtocolError("open_session must create a fresh session of the same type")
            self.sessions[id(session)] = session
            log.version(version=self.version, session_ref=timeline.session_ref)
            await self._turns(raw, session, timeline)
            log.turn = None
            if raw.phase == "learning":
                with self._scope("learn_session", update=True):
                    receipt = await self.learner.learn_session(session, timeline.experience())
                self._accept(receipt)
        except BaseException as exc:
            log.fail(exc)
            raise
        finally:
            with self._scope("close_session", update=True):
                _require_none("aclose", await session.aclose())
        self._verify_state()

    async def _phase(self, owner: Any, planned: tuple[str, ...]) -> None:
        log = self.log
        for expected in planned:
            if expected in log.row["completed"]:
                continue
            log.stage, log.session_id, log.turn = "next_session", expected, None
            self._verify_state()
            raw = await self.env.next_session(phase=log.phase)
            if raw is None or raw.session_id != expected or raw.phase != log.phase:
                raise ProtocolError("environment session differs from the checked plan")
            log.row["unexecuted"].pop(0)
            await self._session(raw, owner)
            log.row["completed"].append(raw.session_id)
            save_checkpoint(self)
            log.stage = "session_completed"
            log.notify()
        log.stage, log.session_id, log.turn = "next_session", None, None
        if await self.env.next_session(phase=log.phase) is not None:
            raise ProtocolError("environment supplied a session outside the checked plan")

    async def run(self, method: CheckedMethod, case: CheckedCase, parallel=None) -> None:
        """Run all learning, settle pending work, then open each terminal independently."""
        log = self.log
        try:
            log.stage = "reset"
            await self.env.reset(case.user_id)
            with self._scope("init", update=True):
                self.learner = await method.init(self.resources)
            self.version = self.learner.version
            self._verify_state()
            log.row["initial_version"] = log.public(self.version)
            if self.saved:
                directory, data = self.saved
                log.stage = "restore"
                self.env.restore_sessions(directory / data.get("environment", "environment"), data["completed"])
                self.learner.restore(data["state"], log.root / data["workspace"])
                self.version, self.pending = data["version"], data["pending"]
                self._verify_state()
                restore_journals(log, directory, data)
                for key in ("initial_version", "frozen_version", "completed"):
                    log.row[key] = data[key]
                del log.row["unexecuted"][:len(data["completed"])]
                log.notify()
            else:
                log.version(version=self.version, person_ref=self.resources.person_ref)
                if self.paired:
                    directory, data = self.paired
                    log.stage = "restore_learning"
                    self.env.restore_sessions(directory / data.get("environment", "environment"), case.learning_session_ids)
                    self.learner.restore(data["state"], log.root / data["workspace"], from_full=True)
                    self.version = data["version"]
                    self._verify_state()
                    log.row["completed"] = list(case.learning_session_ids)
                    del log.row["unexecuted"][:len(case.learning_session_ids)]
                    log.version(version=self.version, learning_source=log.row["learning_source"])
                    log.notify()
            await self._phase(self.learner, case.learning_session_ids)
            self._verify_state()
            if self.pending:
                with self._scope("settle", update=True):
                    receipt = await self.learner.settle()
                self._accept(receipt)
                if self.pending:
                    raise ProtocolError("pending work after settlement")
                save_checkpoint(self)
            with self._scope("freeze", update=True):
                self.frozen = await self.learner.freeze()
            if self.frozen is None:
                raise ProtocolError("freeze did not return a frozen state")
            self._verify_state()
            if log.row["frozen_version"] is None:
                log.row["frozen_version"] = log.public(self.version)
                log.version(version=self.version)
                save_checkpoint(self)
            elif self.saved and (parallel or not log.row["unexecuted"]):
                save_checkpoint(self)
            log.phase = "terminal"
            if parallel is None:
                await self._phase(self.frozen, case.terminal_session_ids)
            else:
                await parallel.run(self, case)
            self._verify_state()
        except BaseException as exc:
            log.fail(exc)
            raise
        finally:
            log.session_id, log.turn = None, None
            for name, target in (("frozen", self.frozen), ("learner", self.learner), ("resources", self.resources)):
                if name == "frozen" and target is self.learner:
                    continue
                try:
                    with self._scope(f"close_{name}", update=True):
                        if hasattr(target, "aclose"):
                            _require_none("aclose", await target.aclose())
                except (Exception, asyncio.CancelledError) as exc:
                    log.fail(exc)
