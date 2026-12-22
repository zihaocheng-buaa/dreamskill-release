"""Learn personal SkillNet packages from complete public trajectories and route without a graph."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from ..discovery import MethodSettings
from ..events import Experience, Turn
from ..method import Receipt, Resources, Session
from ..response import respond
from ._skillnet_dsh_host import REVISION, plugin_directory, run_job


class Method:
    """SkillNet-dsh with automatic adoption of the latest valid personal draft."""

    version = "1.0.0+skillnet-ai.0.1.5.adapter.2"
    requires = ("skillnet_ai",)

    class Settings(MethodSettings):
        source: Literal["trajectory"] = "trajectory"
        on_invalid_metadata: Literal["error", "skip"] = "skip"

    @staticmethod
    def preflight(settings: Method.Settings) -> tuple[str, ...]:
        """Check the pinned local Python dependencies without starting a model job."""
        try:
            plugin_directory()
        except ValueError as exc:
            return (str(exc),)
        return ()

    @staticmethod
    async def init(settings: Method.Settings, resources: Resources) -> _Learner:
        """Create an empty personal library for this trajectory."""
        plugin = plugin_directory()
        resources.record("skillnet_setup", source=settings.source, plugin=REVISION, sdk="0.1.5",
                         routing="model", adoption="latest_valid_per_name")
        return _Learner(_Snapshot(resources, plugin, "empty", {}), settings)


def _trajectory(events) -> str:
    return "\n".join(event.model_dump_json(exclude={"ref"}) for event in events)


@dataclass(frozen=True)
class _Snapshot:
    resources: Resources
    plugin: Path
    version: str
    skills: dict[str, dict]

    async def open_session(self) -> _Session:
        return _Session(self)


class _Learner:
    def __init__(self, snapshot: _Snapshot, settings: Method.Settings):
        self.snapshot = snapshot
        self.settings = settings

    def checkpoint(self):
        return {"version": self.version, "skills": self.snapshot.skills}

    def restore(self, state, workspace):
        resources = self.snapshot.resources
        for record in state["skills"].values():
            path = record["path"]
            shutil.copytree(workspace / path, resources.workspace / path)
        self.snapshot = _Snapshot(resources, self.snapshot.plugin, **state)

    @property
    def version(self) -> str:
        return self.snapshot.version

    async def open_session(self) -> _Session:
        return await self.snapshot.open_session()

    async def freeze(self) -> _Snapshot:
        return self.snapshot

    async def learn_session(self, session: _Session, experience: Experience) -> Receipt:
        resources = self.snapshot.resources
        if experience.person_ref != resources.person_ref or session.snapshot is not self.snapshot:
            raise ValueError("SkillNet experience belongs to a different personal snapshot")
        batch = uuid4().hex
        if experience.events:
            result = await run_job(self.snapshot.plugin, resources, {
                "trajectory": _trajectory(experience.events),
                "output": str(resources.workspace.resolve() / batch),
            })
        else:
            result = {"metadata": "no_input", "candidates": []}

        candidates = result["candidates"]
        accepted = [row for row in candidates if row["status"] == "generated" and row["validation"]["valid"]]
        status = result["metadata"]
        if status == "parsed":
            if len(accepted) == len(candidates):
                status = "complete"
            elif accepted:
                status = "partial"
            else:
                status = "no_valid_draft"
        extraction = resources.record(
            "skillnet_extraction", source=experience.session_ref, events=[e.ref for e in experience.events],
            status=status, **result,
        )
        if status == "invalid" and self.settings.on_invalid_metadata == "error":
            raise ValueError("Invalid SkillNet candidate metadata")
        if not accepted:
            return Receipt(decision="unchanged", version=self.version, reason=status, evidence=(extraction,))

        skills = self.snapshot.skills.copy()
        changes = []
        for row in accepted:
            name = row["name"]
            current = {"path": row["path"], "sha256": row["sha256"], "source": experience.session_ref}
            changes.append({"name": name, "previous": skills.get(name), "current": current})
            skills[name] = current
        adoption = resources.record(
            "skillnet_adoption", extraction=extraction, previous=self.version, version=batch,
            reason="latest_valid_per_name", changes=changes,
        )
        self.snapshot = _Snapshot(resources, self.snapshot.plugin, batch, skills)
        return Receipt(decision="commit", version=batch, reason=status, evidence=(extraction, adoption))


@dataclass
class _Session(Session):
    snapshot: _Snapshot

    async def respond(self, turn: Turn) -> str:
        resources, skills = self.snapshot.resources, self.snapshot.skills
        if turn.person_ref != resources.person_ref:
            raise ValueError("SkillNet turn belongs to a different person")
        selected, messages = [], []
        status = "empty_library"
        if skills:
            query = turn.events[0].content if len(turn.events) == 1 else _trajectory(turn.events)
            with TemporaryDirectory(dir=resources.workspace) as tmp:
                sources = {}
                for name, record in skills.items():
                    source = (resources.workspace / record["path"] / "SKILL.md").read_text(encoding="utf-8-sig")
                    if sha256(source.encode()).hexdigest() != record["sha256"]:
                        raise ValueError("SkillNet draft changed after adoption")
                    sources[name] = source
                    folder = Path(tmp) / name
                    folder.mkdir()
                    (folder / "SKILL.md").write_text(source, encoding="utf-8")
                result = await run_job(self.snapshot.plugin, resources, {
                    "retrievalMode": "model", "query": query, "sourcePath": str(Path(tmp).resolve()),
                    "_host_model": {"model": resources.model.model},
                })
            if result["source_versions"] != {name: row["sha256"] for name, row in skills.items()}:
                raise ValueError("SkillNet routed a different personal library")
            status = "skipped" if result["skipped"] else "routed"
            for selection in result["skills"]:
                name = selection["skill_id"]
                selected.append({"name": name, "reason": selection["reason"], **skills[name]})
                messages.append({"role": "system", "content": sources[name]})
        resources.record(
            "skillnet_route", version=self.snapshot.version, query_events=[event.ref for event in turn.events],
            status=status, selected=selected,
            source_versions={name: row["sha256"] for name, row in skills.items()},
        )
        return await respond(turn, resources.model, extra_messages=messages)
