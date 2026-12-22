"""Pinned Mem0 1.0.0 prompt, vector and history operations used after local initialization."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import json_repair
from mem0 import Memory
from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.configs.prompts import get_update_memory_messages
from mem0.embeddings.huggingface import HuggingFaceEmbedding
from mem0.memory.storage import SQLiteManager
from mem0.memory.utils import get_fact_retrieval_messages, parse_messages
from mem0.vector_stores.qdrant import Qdrant
from pydantic import BaseModel, Field

from dreamskill_eval import Message, Resources
from dreamskill_eval.models import CompletionTruncated, InvalidOutput
from eval.types import NonEmptyText


class _Facts(BaseModel):
    facts: list[NonEmptyText]


class _Action(BaseModel):
    event: Literal["ADD", "UPDATE", "DELETE", "NONE"]
    id: NonEmptyText | int
    text: NonEmptyText


class _Changes(BaseModel):
    memory: list[_Action] = Field(min_length=1)


def _parse[T: BaseModel](response: str, role: str, result: type[T]) -> T:
    closing = {"{": "}", "[": "]"}
    pending = []
    quote = None
    escaped = False
    for char in response:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in ('"', "'"):
            quote = char
        elif char in closing:
            pending.append(closing[char])
        elif char in "]}" and (not pending or pending.pop() != char):
            raise ValueError(f"{role} returned mismatched JSON delimiters")
    if pending or quote:
        raise ValueError(f"{role} returned an incomplete JSON object")
    data = json_repair.loads(response)
    json.dumps(data, allow_nan=False)
    return result.model_validate(data, strict=True)


def _changes(response: str, keys: dict, comparison: str) -> _Changes:
    """Check the complete plan before allowing the first write to the session copy."""
    changes = _parse(response, "mem0_update", _Changes)
    modified = set()
    for position, action in enumerate(changes.memory):
        if action.event == "ADD":
            continue
        memory_id = keys.get(str(action.id))
        if memory_id is None or memory_id in modified:
            reason = "unknown" if memory_id is None else "already changed"
            raise ValueError(
                f"mem0_update memory[{position}] {action.event} references {reason} neighbor "
                f"id={action.id!r}, available IDs={list(keys)}, comparison={comparison}"
            )
        if action.event != "NONE":
            modified.add(memory_id)
    return changes


class LocalEncoder(HuggingFaceEmbedding):
    """Use the SDK's Hugging Face provider with a local, CPU-only checkpoint."""

    def __init__(self, directory: Path, resources: Resources):
        self.resources = resources
        super().__init__(BaseEmbedderConfig(
            model=str(directory), embedding_dims=384,
            model_kwargs={
                "device": "cpu", "local_files_only": True, "trust_remote_code": False,
                "model_kwargs": {"use_safetensors": True},
            },
        ))

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        """Record local vector operations separately from generation calls."""
        start = perf_counter()
        vector = super().embed(text, memory_action)
        self.resources.record(
            "mem0_embedding", operation=memory_action, dimension=len(vector),
            text_sha256=sha256(text.encode()).hexdigest(), latency_ms=(perf_counter() - start) * 1000,
        )
        return vector


class LocalMemory(Memory):
    """Bind the SDK's non-graph read and mutation methods to a single session copy."""

    def __init__(self, directory: Path, encoder: LocalEncoder):
        self.resources = encoder.resources
        self.embedding_model = encoder
        self.vector_store = Qdrant(
            collection_name="facts", embedding_model_dims=384, path=str(directory / "qdrant"), on_disk=True,
        )
        try:
            self.db = SQLiteManager(str(directory / "history.sqlite3"))
        except BaseException:
            self.vector_store.client.close()
            raise

    def close(self) -> None:
        """Flush both files before publishing or discarding the session directory."""
        self.db.close()
        self.vector_store.client.close()

    def recall(self, text: str, limit: int) -> list[dict]:
        """Return the same version and source that the PA will receive."""
        hits = self._search_vector_store(text, {"user_id": self.resources.person_ref}, limit)
        return [
            {"id": hit["id"], "text": hit["memory"], "score": hit["score"], **hit["metadata"]}
            for hit in hits
        ]

    def _read_fact(self, memory_id: str) -> dict | None:
        point = self.vector_store.get(memory_id)
        if point is None:
            return None
        data = point.payload
        return {
            "id": point.id, "text": data["data"], "revision": data["revision"],
            "user_ref": data["user_ref"], "session_ref": data["session_ref"],
        }

    async def _compare(self, facts: list[str], extraction: str, session_ref: str, user_ref: str) -> tuple[str, bool]:
        vectors = {}
        candidates = []
        neighbors = {}
        for text in facts:
            vectors[text] = self.embedding_model.embed(text, "add")
            hits = self.vector_store.search(
                query=text, vectors=vectors[text], limit=5, filters={"user_id": self.resources.person_ref},
            )
            matches = []
            for hit in hits:
                neighbors.setdefault(hit.id, hit.payload)
                matches.append({"id": hit.id, "revision": hit.payload["revision"], "score": hit.score})
            candidates.append({"text": text, "neighbors": matches})

        keys = {str(index): key for index, key in enumerate(neighbors)}
        old = [{"id": key, "text": neighbors[value]["data"]} for key, value in keys.items()]
        prompt = get_update_memory_messages(old, facts)
        comparison = self.resources.record(
            "mem0_neighbors", extraction=extraction, candidates=candidates, temporary_ids=keys,
        )
        try:
            changes = await self.resources.model.parsed(
                "mem0_update", [{"role": "user", "content": prompt}], lambda text: _changes(text, keys, comparison),
                purpose="update", response_format={"type": "json_object"},
            )
        except (InvalidOutput, CompletionTruncated) as exc:
            ref = self.resources.record(
                "mem0_update_skipped", comparison=comparison, user_ref=user_ref, extraction=extraction,
                error=type(exc).__name__, reason=str(exc),
            )
            return ref, False
        actions = []
        for action in changes.memory:
            event = action.event
            metadata = {
                "revision": uuid4().hex, "session_ref": session_ref, "user_ref": user_ref,
                "user_id": self.resources.person_ref, "role": "user",
            }
            if event == "ADD":
                before = None
                memory_id = self._create_memory(action.text, vectors, metadata)
            else:
                memory_id = keys[str(action.id)]
                before = self._read_fact(memory_id)
                if event == "UPDATE":
                    self._update_memory(memory_id, action.text, vectors, metadata)
                elif event == "DELETE":
                    self._delete_memory(memory_id)
            after = self._read_fact(memory_id)
            if event in ("ADD", "UPDATE") and (after is None or after["revision"] != metadata["revision"]):
                raise RuntimeError("Mem0 did not persist the requested fact revision")
            if event == "DELETE" and after is not None:
                raise RuntimeError("Mem0 did not delete the selected fact")
            actions.append({"event": event, "model_id": str(action.id), "text": action.text,
                            "before": before, "after": after})
        ref = self.resources.record("mem0_update", comparison=comparison, actions=actions)
        return ref, any(action.event != "NONE" for action in changes.memory)

    async def learn(self, session_ref: str, prompt: Message, answer: Message | None) -> tuple[bool, tuple[str, ...]]:
        """Submit one exchange or the final unpaired user message to the SDK prompts."""
        events = (prompt, answer) if answer is not None else (prompt,)
        messages = [{"role": event.kind, "content": event.content} for event in events]
        sources = [event.ref for event in events]
        system, user = get_fact_retrieval_messages(parse_messages(messages))
        try:
            result = await self.resources.model.parsed(
                "mem0_extract", [{"role": "system", "content": system}, {"role": "user", "content": user}],
                lambda text: _parse(text, "mem0_extract", _Facts),
                purpose="update", response_format={"type": "json_object"},
            )
        except (InvalidOutput, CompletionTruncated) as exc:
            ref = self.resources.record(
                "mem0_extract_skipped", position=prompt.turn, user_ref=prompt.ref,
                sources=sources, error=type(exc).__name__, reason=str(exc),
            )
            return False, (ref,)
        extraction = self.resources.record(
            "mem0_extract", person_ref=self.resources.person_ref, session_ref=session_ref,
            user_ref=prompt.ref, sources=sources, facts=result.facts,
        )
        if not result.facts:
            return False, (extraction,)
        ref, mutated = await self._compare(result.facts, extraction, session_ref, prompt.ref)
        return mutated, (extraction, ref)
