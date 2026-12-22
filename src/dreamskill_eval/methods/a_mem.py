"""Per-utterance A-MEM from WujiangXu/A-mem f9a173d, adapted to asynchronous PA sessions.

The author's MIT notice and original generation prompts are in _a_mem_prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from typing import Any, Literal

from pydantic import Field

from ..context import fit_notes
from ..discovery import MethodSettings
from ..events import Exchange, Experience, Message, ToolRequest, ToolResult, Turn
from ..method import Receipt, Resources, Session
from ..models import CompletionTruncated, InvalidOutput
from ..response import respond
from ._a_mem_index import Encoder, model_directory
from ._a_mem_prompts import ANALYSIS, EVOLUTION, QUERY, generate


class Method:
    """A-MEM with local MiniLM retrieval and the shared tool-using assistant."""

    version = "3+f9a173dec325d84fcc97e7828775c7b241c33466"
    requires = ("sentence_transformers", "numpy", "sklearn")

    class Settings(MethodSettings):
        """Set direct recall depth, link traversal, index refresh and the offline model location."""

        retrieve_k: int = Field(default=10, gt=0)
        expand_links: bool = True
        refresh_index: bool = False
        evo_threshold: int = Field(default=100, gt=0)
        on_invalid_evolution: Literal["error", "store_unevolved"] = "store_unevolved"
        model_dir_env: str = Field(default="DREAMSKILL_MINILM_DIR", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")

    @staticmethod
    def preflight(settings: Method.Settings) -> tuple[str, ...]:
        """Verify the pinned encoder files without loading the model."""
        try:
            model_directory(settings.model_dir_env)
        except ValueError as exc:
            return (str(exc),)
        return ()

    @staticmethod
    async def init(settings: Method.Settings, resources: Resources) -> _Learner:
        """Allocate a new empty personal library with one local encoder."""
        encoder = Encoder(settings.model_dir_env, resources)
        return _Learner(_Snapshot(settings, resources, encoder))


@dataclass(frozen=True)
class _Note:
    id: str
    role: str
    timestamp: str
    content: str
    context: str
    keywords: tuple[str, ...]
    tags: tuple[str, ...]
    links: tuple[int, ...] = ()

    def data(self) -> dict[str, Any]:
        return {
            "id": self.id, "role": self.role, "timestamp": self.timestamp, "content": self.content,
            "context": self.context, "keywords": list(self.keywords), "tags": list(self.tags), "links": list(self.links),
        }

    def document(self) -> str:
        return (
            f"content:{self.content} context:{self.context} keywords: {', '.join(self.keywords)}"
            f" tags: {', '.join(self.tags)}"
        )

    def render(self, index: int | None = None) -> str:
        prefix = "" if index is None else f"memory index:{index}\t "
        separator = "" if index is None else "\t "
        return prefix + separator.join([
            f"talk start time:{self.timestamp}", f"memory content: {self.content}", f"memory context: {self.context}",
            f"memory keywords: {list(self.keywords)}", f"memory tags: {list(self.tags)}",
        ]) + "\n"


@dataclass(frozen=True)
class _Entry:
    note: _Note
    document: str
    vector: Any


@dataclass(frozen=True)
class _Snapshot:
    settings: Method.Settings
    resources: Resources
    encoder: Encoder
    entries: tuple[_Entry, ...] = ()
    evolutions: int = 0
    version: str = "empty"

    async def open_session(self) -> _Session:
        return _Session(self)


def _content(event: Message | ToolRequest | ToolResult) -> str:
    if isinstance(event, ToolRequest):
        arguments = event.arguments
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        call = {"id": event.call_id, "type": "function", "function": {"name": event.name, "arguments": arguments}}
        return "assistant [tool_calls=" + json.dumps([call], ensure_ascii=False, separators=(",", ":")) + "]"
    if isinstance(event, ToolResult):
        status = " error" if event.is_error else ""
        return f"tool [name={event.name} id={event.call_id}{status}]: {event.content}"
    return f"{event.kind}: {event.content}"


class _Session(Session):
    def __init__(self, snapshot: _Snapshot):
        self.resources = snapshot.resources
        self.settings = snapshot.settings
        self.encoder = snapshot.encoder
        self.version = snapshot.version
        self.entries = list(snapshot.entries)
        self.evolutions = snapshot.evolutions

    def _search(self, query: str, k: int, operation: str, source: str) -> list[dict[str, Any]]:
        if not self.entries:
            return []
        vector = self.encoder.encode(query, operation, source)
        hits = self.encoder.rank(vector, [e.vector for e in self.entries], k)
        return [{"index": i, "id": self.entries[i].note.id, "cosine": score} for i, score in hits]

    async def respond(self, turn: Turn) -> str:
        question = turn.events[-1]
        fallback = {}
        try:
            query = await generate(self.resources, "a_mem_query", QUERY.format(question=question.content))
            keywords = query["keywords"]
        except (InvalidOutput, CompletionTruncated) as exc:
            keywords = exc.raw_text.strip() if isinstance(exc, InvalidOutput) and exc.raw_text else ""
            if not keywords:
                self.resources.record(
                    "a_mem_retrieval", version=self.version, source=question.ref, status="skipped",
                    error=type(exc).__name__, reason=str(exc), query=None, direct=[], linked=[], messages=[],
                )
                return await respond(turn, self.resources.model)
            fallback = {"status": "raw_text", "error": type(exc).__name__, "reason": str(exc)}
        k = self.settings.retrieve_k
        direct = self._search(keywords, k, "query", question.ref)
        linked = []
        entries = []
        for hit in direct:
            note = self.entries[hit["index"]].note
            entries.append((hit["index"], note.render()))
            if self.settings.expand_links:
                for index in note.links[:k + 1]:
                    neighbor = self.entries[index].note
                    linked.append({"from": note.id, "index": index, "id": neighbor.id})
                    entries.append((index, neighbor.render()))

        model = self.resources.model

        def recall(request):
            messages, stats = fit_notes(request, entries, [hit["index"] for hit in direct], model.budget)
            self.resources.record(
                "a_mem_retrieval", version=self.version, source=question.ref, query=keywords, **fallback,
                direct=direct, linked=linked, messages=messages, size=len(self.entries), evolutions=self.evolutions,
                **({"budget": stats} if stats else {}),
            )
            return messages

        if model.budget is None:
            return await respond(turn, model, extra_messages=recall(None))
        return await respond(turn, model, history=recall)

    async def learn_turn(self, exchange: Exchange) -> None:
        events = [*exchange.tools, exchange.answer]
        if exchange.turn == 1:
            events.insert(0, exchange.prompt)
        if exchange.feedback is not None:
            events.append(exchange.feedback)
        for event in events:
            timestamp = f"event {len(self.entries) + 1}"
            await self._add(event.ref, event.kind, _content(event), timestamp)

    def _index(self, note: _Note, operation: str) -> _Entry:
        if operation == "rebuild" and not self.settings.refresh_index:
            document = f"{note.content} , {note.context} {' '.join(note.keywords)} {' '.join(note.tags)}"
        else:
            document = note.document()
        return _Entry(note, document, self.encoder.encode(document, operation, note.id))

    async def _add(self, source: str, role: str, content: str, timestamp: str) -> None:
        try:
            analysis = await generate(self.resources, "a_mem_analysis", ANALYSIS + content)
        except (InvalidOutput, CompletionTruncated) as exc:
            self.resources.record(
                "a_mem_analysis_fallback", source=source, error=type(exc).__name__, reason=str(exc),
            )
            analysis = {"context": "General", "keywords": [], "tags": []}
        note = _Note(
            source, role, timestamp, content, analysis["context"], tuple(analysis["keywords"]), tuple(analysis["tags"]),
        )
        neighbors = self._search(content, 5, "neighbors", source)
        indices = [hit["index"] for hit in neighbors]
        prompt = EVOLUTION.format(
            context=note.context, content=note.content, keywords=list(note.keywords),
            nearest_neighbors_memories="".join(self.entries[i].note.render(i) for i in indices),
            neighbor_number=len(indices),
        )
        try:
            decision = await generate(self.resources, "a_mem_evolution", prompt)
        except (CompletionTruncated, InvalidOutput) as exc:
            if self.settings.on_invalid_evolution == "error":
                raise
            self.resources.record(
                "a_mem_evolution_failed", source=source, error=type(exc).__name__, reason=str(exc),
            )
            decision = None
        evolve = decision is not None and decision["should_evolve"]
        revisions = []
        rejected = []
        if evolve:
            for action in decision["actions"]:
                if action == "strengthen":
                    targets = [int(i) for i in decision["suggested_connections"]]
                    rejected.extend(i for i in targets if i not in indices)
                    note = replace(
                        note, links=note.links + tuple(i for i in targets if i in indices),
                        tags=tuple(decision["tags_to_update"]) or note.tags,
                    )
                elif action == "update_neighbor":
                    contexts = decision["new_context_neighborhood"]
                    for position, (index, tags) in enumerate(zip(indices, decision["new_tags_neighborhood"])):
                        old = self.entries[index]
                        context = contexts[position] if position < len(contexts) else ""
                        updated = replace(old.note, context=context or old.note.context, tags=tuple(tags) or old.note.tags)
                        new = self._index(updated, "refresh") if self.settings.refresh_index else replace(old, note=updated)
                        self.entries[index] = new
                        if updated != old.note:
                            revisions.append({
                                "index": index, "before": old.note.data(), "after": updated.data(),
                                "indexed_before": old.document,
                            })
            self.evolutions += 1
        self.entries.append(self._index(note, "add"))
        rebuild = evolve and self.evolutions % self.settings.evo_threshold == 0
        if rebuild:
            self.entries = [self._index(entry.note, "rebuild") for entry in self.entries]
        for revision in revisions:
            revision["indexed_after"] = self.entries[revision["index"]].document
        self.resources.record(
            "a_mem_note", source=source, index=len(self.entries) - 1, analysis=analysis,
            neighbors=neighbors, decision=decision, rejected_links=rejected, revisions=revisions,
            note=note.data(), indexed_document=self.entries[-1].document, evolutions=self.evolutions, rebuilt=rebuild,
        )

    async def aclose(self) -> None:
        self.entries.clear()


class _Learner:
    def __init__(self, snapshot: _Snapshot):
        self.snapshot = snapshot

    def checkpoint(self):
        entries = [
            (e.note.data(), e.document, e.vector.tolist() if hasattr(e.vector, "tolist") else e.vector)
            for e in self.snapshot.entries
        ]
        return {"version": self.version, "entries": entries, "evolutions": self.snapshot.evolutions}

    def restore(self, state, workspace):
        import numpy as np

        entries = []
        for note, document, vector in state["entries"]:
            for key in ("keywords", "tags", "links"):
                note[key] = tuple(note[key])
            entries.append(_Entry(_Note(**note), document, np.asarray(vector, dtype=np.float32)))
        self.snapshot = replace(self.snapshot, entries=tuple(entries), evolutions=state["evolutions"],
                                version=state["version"])

    @property
    def version(self) -> str:
        return self.snapshot.version

    async def open_session(self) -> _Session:
        return await self.snapshot.open_session()

    async def learn_session(self, session: _Session, experience: Experience) -> Receipt:
        previous = self.snapshot
        sources = [event.ref for event in experience.events]
        if session.resources is not previous.resources or session.version != previous.version:
            raise ValueError("A-MEM session does not belong to the current personal library")
        added = [e.note.id for e in session.entries[len(previous.entries):]]
        if added != sources:
            raise ValueError("A-MEM notes do not match the public timeline")
        if not added:
            return Receipt(decision="unchanged", version=previous.version, reason="No notes stored")
        digest = sha256(str(session.evolutions).encode())
        for entry in session.entries:
            data = entry.note.data()
            del data["id"]
            digest.update(json.dumps([data, entry.document], ensure_ascii=False).encode())
        version = digest.hexdigest()
        ref = previous.resources.record(
            "a_mem_commit", version=version, session_ref=experience.session_ref, events=sources,
            size=len(session.entries), evolutions=session.evolutions,
        )
        self.snapshot = replace(previous, entries=tuple(session.entries), evolutions=session.evolutions, version=version)
        return Receipt(decision="commit", version=version, reason="Stored public events and note revisions", evidence=(ref,))

    async def freeze(self) -> _Snapshot:
        return self.snapshot
