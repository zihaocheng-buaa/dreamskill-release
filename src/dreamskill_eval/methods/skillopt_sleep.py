"""Learn one person's skill and memory with a single offline SkillOpt-Sleep cycle."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import sys

from pydantic import Field

from ..discovery import MethodSettings
from ..events import Experience, Turn
from ..method import Receipt, Resources, Session
from ..response import respond
from ._worker_output import checked_output


class Settings(MethodSettings):
    """Maximum optimization tasks per cycle and proposed edits per document."""

    max_tasks: int = Field(default=40, gt=0)
    edit_budget: int = Field(default=4, gt=0)


class Method:
    """Offline declaration for the optional Microsoft SkillOpt distribution."""

    Settings = Settings
    version = "sleep-0.2.0+af8f9ef.2"
    requires = ("skillopt_sleep",)

    @staticmethod
    def preflight(settings: Settings) -> tuple[str, ...]:
        """Check the installed wheel without importing Sleep or invoking a provider."""
        try:
            if metadata.version("skillopt") == "0.2.0":
                return ()
        except metadata.PackageNotFoundError:
            pass
        return ("skillopt_sleep requires the skillopt 0.2.0 wheel from Microsoft SkillOpt af8f9ef",)

    @staticmethod
    async def init(settings: Settings, resources: Resources) -> SleepLearner:
        """Bind empty personal documents and a fresh queue of public experiences."""
        return SleepLearner(settings, resources)


@dataclass(frozen=True)
class Snapshot:
    """Only the two adopted documents enter subsequent answers."""

    resources: Resources
    skill: str = ""
    memory: str = ""

    @property
    def versions(self) -> dict[str, str]:
        return {
            "skill": sha256(self.skill.encode()).hexdigest(),
            "memory": sha256(self.memory.encode()).hexdigest(),
        }

    @property
    def version(self) -> str:
        return "sleep-" + sha256(json.dumps(self.versions, sort_keys=True).encode()).hexdigest()

    async def open_session(self) -> SleepSession:
        """Start a new conversation with a fixed view of the personal documents."""
        return SleepSession(self)


class SleepSession(Session):
    """Use the shared assistant and its turn-scoped tools for every answer."""

    def __init__(self, state: Snapshot) -> None:
        self.state = state

    async def respond(self, turn: Turn) -> str:
        state = self.state
        sections = []
        if state.skill:
            sections.append(f"# Skill\n{state.skill.strip()}")
        if state.memory:
            sections.append(f"# Memory\n{state.memory.strip()}")
        extra = []
        if sections:
            sections.append("Follow the learned skill and memory guidance above when relevant to the user's request.")
            extra.append({"role": "system", "content": "\n\n".join(sections)})
        state.resources.record(
            "sleep_use", session_ref=turn.session_ref, turn=turn.turn, version=state.version,
            documents=state.versions,
        )
        return await respond(turn, state.resources.model, extra_messages=extra)


class SleepLearner:
    """Queue completed sessions until the runner settles the whole learning trajectory."""

    def __init__(self, settings: Settings, resources: Resources) -> None:
        self.settings = settings
        self.state = Snapshot(resources)
        self.pending: list[dict] = []
        self.closed = False

    def checkpoint(self):
        return {"skill": self.state.skill, "memory": self.state.memory, "pending": self.pending}

    def restore(self, state, workspace):
        self.pending = state["pending"]
        self.state = Snapshot(self.state.resources, state["skill"], state["memory"])

    @property
    def version(self) -> str:
        return self.state.version

    async def open_session(self) -> SleepSession:
        return await self.state.open_session()

    async def learn_session(self, session: SleepSession, experience: Experience) -> Receipt:
        """Detach each public event once, including tool failures and closing feedback."""
        if self.closed:
            raise RuntimeError("Sleep learning is closed")
        resources = self.state.resources
        if session.state is not self.state or experience.person_ref != resources.person_ref:
            raise ValueError("experience belongs to another trajectory")
        events = [event.model_dump(mode="json", exclude={"ref"}) for event in experience.events]
        ref = resources.record(
            "sleep_pending", session_ref=experience.session_ref, events=[event.ref for event in experience.events],
        )
        self.pending.append({"source": experience.session_ref, "events": events})
        return Receipt(decision="pending", version=self.version, reason="Awaiting Sleep cycle", evidence=(ref,))

    async def settle(self) -> Receipt:
        """Publish both documents together only after a complete, valid comparison."""
        if self.closed or not self.pending:
            raise RuntimeError("no pending Sleep cycle")
        self.closed = True
        resources = self.state.resources
        try:
            result = await _cycle(resources, self.settings, self.pending)
        except (Exception, asyncio.CancelledError) as exc:
            resources.record("sleep_decision", accepted=False, reason=type(exc).__name__, version=self.version)
            raise
        after = self.state
        if result["accepted"]:
            after = Snapshot(resources, result["skill"], result["memory"])
        ref = resources.record(
            "sleep_decision", before=self.state.versions, after=after.versions, version=after.version, **result,
        )
        self.state = after
        self.pending.clear()
        return Receipt(
            decision="commit" if result["accepted"] else "unchanged", version=self.version,
            reason=result["reason"], evidence=(ref,),
        )

    async def freeze(self) -> Snapshot:
        """Require the runner's final receipt before exposing a frozen version."""
        if self.pending:
            raise RuntimeError("settle pending Sleep work before freeze")
        self.closed = True
        return self.state


async def _cycle(resources: Resources, settings: Settings, sessions: list[dict]) -> dict:
    """Run the synchronous SDK in isolation and own all asynchronous calls in the runner's scope."""
    workspace = resources.workspace.resolve()
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-P", str(Path(__file__).with_name("skillopt_sleep_worker.py").resolve()),
        cwd=workspace, env={"HOME": str(workspace), "NO_PROXY": "*", "no_proxy": "*"},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    try:
        batch = {"sessions": sessions, "model": resources.model.model, **settings.model_dump()}
        child.stdin.write(json.dumps(batch, allow_nan=False).encode() + b"\n")
        await child.stdin.drain()
        while header := await child.stdout.readline():
            kind, data = json.loads(await child.stdout.readexactly(int(header)))
            if kind == "result":
                if await child.wait() == 0:
                    return data
                break
            if kind == "request":
                await checked_output(
                    child, resources, data["role"], [{"role": "user", "content": data["prompt"]}], purpose="update",
                )
            else:
                resources.record(kind, **data)
        raise RuntimeError(f"Sleep worker exited without a confirmed result (status {await child.wait()})")
    finally:
        child.stdin.close()
        if child.returncode is None:
            child.kill()
            await child.wait()
