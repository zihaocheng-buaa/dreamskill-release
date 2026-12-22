"""Non-graph Mem0 for one person's public learning sessions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import Field

from dreamskill_eval import Exchange, Experience, Message, MethodSettings, Receipt, Resources, Session, Turn, respond

if TYPE_CHECKING:
    from ._mem0_store import LocalEncoder


_WEIGHTS = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


class Settings(MethodSettings):
    """Answer retrieval depth and location of the offline MiniLM snapshot."""

    retrieve_k: int = Field(default=10, gt=0)
    model_dir_env: str = Field(default="DREAMSKILL_MINILM_DIR", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class Method:
    """Use the pinned OSS algorithm with the runner's generation and tool capabilities."""

    Settings = Settings
    version = "mem0ai-1.0.0-non-graph-4"
    requires = ("mem0", "qdrant_client", "sentence_transformers")

    @staticmethod
    def preflight(settings: Settings) -> tuple[str, ...]:
        """Check installed SDK metadata and local assets without initializing providers."""
        errors = []
        try:
            if metadata.version("mem0ai") != "1.0.0":
                errors.append("Mem0 requires mem0ai==1.0.0")
        except metadata.PackageNotFoundError:
            errors.append("missing mem0ai==1.0.0")
        root = os.environ.get(settings.model_dir_env)
        files = ("config.json", "modules.json", "tokenizer.json", "1_Pooling/config.json", "model.safetensors")
        if not root or not all((Path(root) / name).is_file() for name in files):
            errors.append(f"set {settings.model_dir_env} to the local all-MiniLM-L6-v2 directory")
        else:
            with (Path(root) / "model.safetensors").open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != _WEIGHTS:
                    errors.append("unexpected all-MiniLM-L6-v2 weights SHA-256")
        return tuple(errors)

    @classmethod
    async def init(cls, settings: Settings, resources: Resources) -> _Learner:
        """Load only the local SDK providers and create an empty personal state."""
        if errors := cls.preflight(settings):
            raise ValueError(", ".join(errors))
        with TemporaryDirectory(dir=resources.workspace) as directory:
            overrides = {"MEM0_DIR": directory, "MEM0_TELEMETRY": "false"}
            previous = {name: os.environ.get(name) for name in overrides}
            try:
                os.environ.update(overrides)
                from ._mem0_store import LocalEncoder
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

        encoder = LocalEncoder(Path(os.environ[settings.model_dir_env]).resolve(), resources)
        resources.record(
            "mem0_init", person_ref=resources.person_ref, sdk=metadata.version("mem0ai"),
            embedding_model="sentence-transformers/all-MiniLM-L6-v2", weights_sha256=_WEIGHTS,
            model=resources.model.model, retrieve_k=settings.retrieve_k,
        )
        return _Learner(_Snapshot(resources, encoder, settings.retrieve_k))


@dataclass(frozen=True)
class _Snapshot:
    resources: Resources
    encoder: LocalEncoder
    retrieve_k: int
    version: str = "empty"

    async def open_session(self) -> _Session:
        return _Session(self)


class _Session(Session):
    def __init__(self, snapshot: _Snapshot):
        from ._mem0_store import LocalMemory

        self.snapshot = snapshot
        self.evidence = []
        self.changed = False
        root = snapshot.resources.workspace
        self.temp = TemporaryDirectory(dir=root)
        self.path = Path(self.temp.name) / "state"
        try:
            if snapshot.version == "empty":
                self.path.mkdir()
            else:
                shutil.copytree(root / snapshot.version, self.path)
            self.store = LocalMemory(self.path, snapshot.encoder)
        except BaseException:
            self.temp.cleanup()
            raise

    async def respond(self, turn: Turn) -> str:
        state = self.snapshot
        resources = state.resources
        query = turn.events[-1]
        hits = self.store.recall(query.content, state.retrieve_k)
        resources.record(
            "mem0_retrieval", version=state.version, person_ref=resources.person_ref,
            session_ref=turn.session_ref, query_ref=query.ref, hits=hits,
        )
        context = []
        if hits:
            facts = json.dumps([hit["text"] for hit in hits], ensure_ascii=False)
            context.append({
                "role": "system",
                "content": "Personal memories from earlier exchanges. Use as context when relevant. "
                           "The user's current message takes precedence.\n" + facts,
            })
        return await respond(turn, resources.model, extra_messages=context)

    async def _learn(self, session_ref: str, prompt: Message, answer: Message | None = None) -> None:
        changed, evidence = await self.store.learn(session_ref, prompt, answer)
        self.evidence.extend(evidence)
        self.changed |= changed

    async def learn_turn(self, exchange: Exchange) -> None:
        """Make the completed pair searchable before responding to the next prompt."""
        await self._learn(exchange.session_ref, exchange.prompt, exchange.answer)

    async def aclose(self) -> None:
        try:
            self.store.close()
        finally:
            self.temp.cleanup()


class _Learner:
    def __init__(self, state: _Snapshot):
        self.state = state
        self.frozen = False

    def checkpoint(self):
        return {"version": self.version}

    def restore(self, state, workspace):
        version = state["version"]
        if version != "empty":
            shutil.copytree(workspace / version, self.state.resources.workspace / version)
        self.state = replace(self.state, **state)

    @property
    def version(self) -> str:
        return self.state.version

    async def open_session(self) -> _Session:
        return await self.state.open_session()

    async def learn_session(self, session: _Session, experience: Experience) -> Receipt:
        state = self.state
        if self.frozen or session.snapshot is not state or experience.person_ref != state.resources.person_ref:
            raise ValueError("Mem0 requires the current person's unfrozen learning session")
        last = experience.events[-1] if experience.events else None
        if isinstance(last, Message) and last.kind == "user":
            await session._learn(experience.session_ref, last)
        evidence = tuple(session.evidence)
        session.store.close()
        if not session.changed:
            return Receipt(decision="unchanged", version=state.version, reason="No changes", evidence=evidence)

        version = uuid4().hex
        session.path.rename(state.resources.workspace / version)
        ref = state.resources.record(
            "mem0_commit", before=state.version, version=version, session_ref=experience.session_ref,
            person_ref=experience.person_ref, evidence=list(evidence),
        )
        self.state = replace(state, version=version)
        return Receipt(
            decision="commit", version=version, reason="Saved personal facts",
            evidence=(ref,),
        )

    async def freeze(self) -> _Snapshot:
        self.frozen = True
        return self.state
