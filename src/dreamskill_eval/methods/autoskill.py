"""AutoSkill interactive feedback windows with one personal commit per learning session."""

from __future__ import annotations

import asyncio
from contextvars import Context, copy_context
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
from time import time_ns
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import Field

from ..discovery import MethodSettings
from ..events import Exchange, Experience, Turn
from ..method import Receipt, Resources, Session
from ..models import CompletionTruncated, InvalidOutput
from ..response import chat_messages, respond

if TYPE_CHECKING:
    from ._autoskill_sdk import Bank, Runtime

_REVISION = "94c47ca488d4ba4117d20272e66d49b9877e68cf"
_WEIGHTS = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


class Settings(MethodSettings):
    """Public retrieval weights and interactive window controls from the pinned SDK."""

    embedding_model: Literal["sentence-transformers/all-MiniLM-L6-v2"] = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: Literal["1110a243fdf4706b3f48f1d95db1a4f5529b4d41"] = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    ingest_window: int = Field(default=6, ge=2)
    extract_turn_limit: int = Field(default=1, ge=1)
    top_k: int = Field(default=1, ge=1)
    min_score: float = Field(default=0.4, ge=0, le=1)
    bm25_weight: float = Field(default=0.1, gt=0, lt=1)
    max_context_chars: int = Field(default=6000, gt=0)


def _checkpoint() -> Path:
    try:
        if version("autoskill") != "0.1.0":
            raise ValueError("AutoSkill requires autoskill 0.1.0 at " + _REVISION)
    except PackageNotFoundError as exc:
        raise ValueError("Install the AutoSkill wheel built at " + _REVISION) from exc
    root = os.environ.get("DREAMSKILL_MINILM_DIR")
    if not root or not Path(root).is_dir():
        raise ValueError("Set DREAMSKILL_MINILM_DIR to the local all-MiniLM-L6-v2 checkpoint")
    path = Path(root).resolve()
    for name in ("config.json", "modules.json", "tokenizer.json", "1_Pooling/config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise ValueError(f"Missing DREAMSKILL_MINILM_DIR/{name}")
    with (path / "model.safetensors").open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != _WEIGHTS:
            raise ValueError("Unexpected all-MiniLM-L6-v2 weights in DREAMSKILL_MINILM_DIR")
    return path


class Method:
    """Load the optional SDK and CPU encoder only for an active AutoSkill trajectory."""

    version = f"autoskill-0.1.0@{_REVISION}"
    Settings = Settings
    requires = ("autoskill", "sentence_transformers")

    @staticmethod
    def preflight(settings: Settings) -> tuple[str, ...]:
        """Check installed metadata and local weights without initializing a provider."""
        try:
            _checkpoint()
        except ValueError as exc:
            return (str(exc),)
        return ()

    @staticmethod
    async def init(settings: Settings, resources: Resources) -> _Learner:
        """Start with an empty, private hybrid index and no shared skill library."""
        from ._autoskill_sdk import Bank, Embeddings, InMemorySkillStore, Runtime

        encoder = Embeddings(_checkpoint(), resources)
        store = InMemorySkillStore(embeddings=encoder, bm25_weight=settings.bm25_weight)
        resources.record(
            "autoskill_init", sdk=Method.version, settings=settings.model_dump(mode="json"),
            embedding_sha256=_WEIGHTS, dimensions=384, device="cpu", scope="user",
            scheduling="fifo_after_retrieval", max_candidates_per_ingest=1,
        )
        return _Learner(_Snapshot(Runtime(settings, resources, encoder), Bank(store), "empty"))


@dataclass(frozen=True)
class _Snapshot:
    runtime: Runtime
    bank: Bank
    version: str

    async def open_session(self) -> _Session:
        """Read this exact version until a complete temporary update becomes available."""
        return _Session(self)


class _Learner:
    def __init__(self, snapshot: _Snapshot):
        self.snapshot = snapshot

    def checkpoint(self):
        return {"version": self.version, "bank": self.snapshot.bank.checkpoint()}

    def restore(self, state, workspace):
        bank = self.snapshot.bank.restore(state["bank"])
        self.snapshot = _Snapshot(self.snapshot.runtime, bank, state["version"])

    @property
    def version(self) -> str:
        return self.snapshot.version

    async def open_session(self) -> _Session:
        return await self.snapshot.open_session()

    async def learn_session(self, session: _Session, experience: Experience) -> Receipt:
        """Wait for all updates and publish a single snapshot, including usage counters."""
        if session.snapshot is not self.snapshot or session.finished:
            raise RuntimeError("Expected an uncommitted AutoSkill session from this version")
        await session.finish()
        changed = session.bank is not self.snapshot.bank
        receipt = Receipt(
            decision="commit" if changed else "unchanged", version=session.version,
            reason="Published AutoSkill index and usage" if changed else "No skills or counters changed",
            evidence=tuple(session.evidence),
        )
        self.snapshot = _Snapshot(session.runtime, session.bank, session.version)
        return receipt

    async def freeze(self) -> _Snapshot:
        return self.snapshot


@dataclass(frozen=True)
class _Feedback:
    context: Context
    exchange: Exchange
    events: tuple


class _Session(Session):
    """Queue updates under their originating feedback scopes and publish only finished copies."""

    def __init__(self, snapshot: _Snapshot):
        self.snapshot = snapshot
        self.runtime = snapshot.runtime
        self.resources = self.runtime.resources
        self.bank = snapshot.bank
        self.version = snapshot.version
        self.pending: _Feedback | None = None
        self.jobs: list[asyncio.Task] = []
        self.evidence = []
        self.finished = False
        self.delivered = False
        self.hits = []
        self.selected = []

    @property
    def tail(self):
        return self.jobs[-1] if self.jobs else None

    async def respond(self, turn: Turn) -> str:
        """Fix hits before scheduling extraction so a new skill cannot revise this turn."""
        self.delivered = False
        if self.tail and self.tail.done():
            self.tail.result()
        prompt = turn.events[-1]
        self.history = turn.events
        messages = chat_messages(turn.events)
        try:
            query = await self.runtime.rewrite(prompt.content, messages)
            bank, version_id = self.bank, self.version
            hits, ranked, reference = await self.runtime.retrieve(bank, query)
            retrieval = self.resources.record(
                "autoskill_retrieval", prompt=prompt.ref, query=query, hits=ranked, version=version_id,
                retrieved_ns=time_ns(),
            )
            self._schedule_window(retrieval, reference)
            actual, selected, requested, repaired, system = await self.runtime.select(
                bank, prompt.content, messages, query, hits,
            )
        except (InvalidOutput, CompletionTruncated) as exc:
            self.hits, self.selected = [], []
            skipped = self.resources.record(
                "autoskill_selection", prompt=prompt.ref, status="skipped", error=type(exc).__name__, reason=str(exc),
            )
            self._schedule_window(skipped, None)
            return await respond(turn, self.resources.model)
        self.hits = hits
        self.selected = [skill.id for skill in actual]
        self.resources.record(
            "autoskill_selection", retrieval=retrieval, model_ids=requested, repaired=repaired,
            selected_ids=selected, injected_ids=self.selected, system=system,
        )
        extra = [{"role": "system", "content": system}] if system else []
        return await respond(turn, self.resources.model, extra_messages=extra)

    async def learn_turn(self, exchange: Exchange) -> None:
        """Retain the answer, tools and feedback exactly once, even at a session boundary."""
        if self.tail and self.tail.done():
            self.tail.result()
        if self.hits:
            audit = self._audit(self.tail, exchange, self.hits, self.selected)
            self.jobs.append(asyncio.create_task(audit))
        if exchange.feedback and exchange.turn % self.runtime.settings.extract_turn_limit == 0:
            history = (*self.history, *exchange.tools, exchange.answer)
            events = (*history[-self.runtime.settings.ingest_window:], exchange.feedback)
            self.pending = _Feedback(copy_context(), exchange, events)
        self.delivered = True

    def _schedule_window(self, retrieval, reference):
        if self.pending is None:
            return
        pending, self.pending = self.pending, None
        job_id = uuid4().hex
        messages = chat_messages(pending.events)
        window = self.resources.record(
            "autoskill_window", job_id=job_id, turn=pending.exchange.turn,
            events=[e.ref for e in pending.events], messages=messages, retrieval=retrieval,
            extraction_reference=reference, scheduled_ns=time_ns(),
        )
        metadata = {
            "channel": "chat", "trigger": "auto", "job_id": job_id,
            "session_id": pending.exchange.session_ref, "extraction_reference": reference,
        }
        extract = self._extract(self.tail, window, messages, metadata)
        self.jobs.append(asyncio.create_task(extract, context=pending.context))

    async def _extract(self, previous, window, messages, metadata):
        if previous:
            await previous
        started = time_ns()
        try:
            bank, result = await self.runtime.extract(self.bank, messages, metadata)
        except (InvalidOutput, CompletionTruncated) as exc:
            bank = self.bank
            result = {"decision": "skipped", "error": type(exc).__name__, "reason": str(exc)}
        except BaseException as exc:
            self.resources.record(
                "autoskill_extraction", window=window, job_id=metadata["job_id"],
                started_ns=started, completed_ns=time_ns(), available_ns=None,
                decision="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                error=type(exc).__name__,
            )
            raise
        completed = time_ns()
        available = None
        if bank is not self.bank:
            self.bank, self.version = bank, metadata["job_id"]
            available = time_ns()
        self.evidence.append(self.resources.record(
            "autoskill_extraction", window=window, job_id=metadata["job_id"], started_ns=started,
            completed_ns=completed, available_ns=available, bank_version=self.version, **result,
        ))

    async def _audit(self, previous, exchange, hits, selected):
        if previous:
            await previous
        try:
            bank, result = await self.runtime.audit(
                self.bank, exchange.prompt.content, exchange.answer.content, hits, selected,
            )
        except (InvalidOutput, CompletionTruncated) as exc:
            self.evidence.append(self.resources.record(
                "autoskill_usage", answer=exchange.answer.ref, bank_version=self.version,
                decision="skipped", error=type(exc).__name__, reason=str(exc),
            ))
            return
        if result["updated"] or result["deleted_skill_ids"]:
            self.bank, self.version = bank, uuid4().hex
        self.evidence.append(self.resources.record(
            "autoskill_usage", answer=exchange.answer.ref, bank_version=self.version, **result,
        ))

    async def finish(self):
        """Process closing feedback without a fourth query, selection or assistant reply."""
        self.finished = True
        self._schedule_window(None, None)
        if self.tail:
            await self.tail

    async def aclose(self) -> None:
        """Settle normal terminal feedback and cancel workers after interrupted turns."""
        try:
            if not self.finished and self.delivered:
                await self.finish()
        finally:
            for job in reversed(self.jobs):
                if not job.done() and not job.cancelling():
                    job.cancel()
            await asyncio.gather(*self.jobs, return_exceptions=True)
            self.pending = None
            self.bank = self.snapshot.bank
