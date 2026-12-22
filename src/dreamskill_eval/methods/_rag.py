"""Shared turn-level BM25 index over completed public sessions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import re
from types import MappingProxyType

from pydantic import Field

from ..discovery import MethodSettings
from ..events import Experience, Message, ToolRequest, ToolResult
from ..method import Receipt, Resources, Session


class RagSettings(MethodSettings):
    """Limit the number of matching turns opened per query."""

    top_k: int = Field(default=5, gt=0)


_HEADER = (
    "## Retrieved Prior Turns (Read-Only Context)\n"
    "The turns below come from completed sessions with this same user. "
    "Do NOT answer or continue those earlier requests. Answer ONLY the current session's "
    "conversation that follows, applying relevant enduring user preferences, updates, or "
    "explicit forgetting instructions when appropriate."
)
_SCRIPT_SPAN = re.compile(
    r"[\u0e00-\u0e7f\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)


def _terms(text: str) -> Counter[str]:
    lowered = text.lower()
    counts = Counter(span[i:i + 2] for span in _SCRIPT_SPAN.findall(lowered) for i in range(len(span) - 1))
    counts.update(re.findall(r"\w{2,}", _SCRIPT_SPAN.sub(" ", lowered)))
    return counts


def _turn_text(turn: tuple[Message | ToolRequest | ToolResult, ...], *, for_prompt: bool) -> str:
    lines = []
    trace = []
    events = iter(turn)
    indices = Counter()
    for event in events:
        if isinstance(event, Message):
            lines.append(f"{event.kind}: {event.content}" if for_prompt else event.content)
            continue
        result = next(events, None)
        if not isinstance(event, ToolRequest) or not isinstance(result, ToolResult) or (
            event.turn, event.call_id, event.name
        ) != (result.turn, result.call_id, result.name):
            raise ValueError("unpaired business call in public experience")
        indices[event.turn] += 1
        arguments = event.arguments
        if isinstance(arguments, str):
            arguments = {"unparsed_arguments": arguments}
        pair = {
            "turn_index": event.turn, "call_index": indices[event.turn], "call_id": event.call_id,
            "name": event.name, "arguments": arguments, "output": result.content, "is_error": result.is_error,
        }
        if for_prompt:
            lines.append("Tool calls and outputs: " + json.dumps([pair], ensure_ascii=False, allow_nan=False))
        else:
            trace.append(pair)
    if trace:
        lines.append("Tool calls and outputs: " + json.dumps(trace, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return "\n".join(lines)


@dataclass(frozen=True)
class _Record:
    session_ref: str
    turn: int
    digest: str
    span: slice
    counts: Mapping[str, int]
    length: int

    @property
    def source(self) -> dict[str, str | int]:
        return {"session_ref": self.session_ref, "turn": self.turn}


def _turn_records(experience: Experience, digest: str) -> tuple[_Record, ...]:
    """Split after each delivered answer, keeping a closing acknowledgement with the last turn."""
    events = experience.events
    records = []
    start = 0
    for stop, event in enumerate(events, 1):
        if event.kind != "assistant":
            continue
        if stop == len(events) - 1 and events[-1].kind == "user":
            stop += 1
        span = slice(start, stop)
        counts = _terms(_turn_text(events[span], for_prompt=False))
        records.append(_Record(
            experience.session_ref, event.turn, digest, span, MappingProxyType(counts), counts.total(),
        ))
        start = stop
    if not records or start != len(events):
        raise ValueError("incomplete RAG experience")
    return tuple(records)


@dataclass(frozen=True)
class _Index:
    settings: RagSettings
    resources: Resources
    session_type: type[RagSession]
    records: tuple[_Record, ...] = ()
    version: str = "empty"

    async def open_session(self) -> RagSession:
        """Start a fresh response session on this exact version."""
        return self.session_type(self)

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Return positive BM25 scores, with ties in original turn order."""
        terms = _terms(query)
        n = len(self.records)
        total = sum(record.length for record in self.records)
        if not terms or not total:
            return []
        average = total / n
        weights = {}
        for term, count in terms.items():
            df = sum(term in record.counts for record in self.records)
            weights[term] = count * math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        scores = []
        k1, b = 1.5, 0.75
        for i, record in enumerate(self.records):
            norm = k1 * (1.0 - b + b * (record.length / average))
            score = 0.0
            for term, weight in weights.items():
                if tf := record.counts.get(term):
                    score += weight * ((tf * (k1 + 1.0)) / (tf + norm))
            if score > 0.0:
                scores.append((i, score))
        scores.sort(key=lambda item: -item[1])
        return scores[:self.settings.top_k]


class RagSession(Session):
    """Expose the same immutable search and evidence to both retrieval strategies."""

    def __init__(self, index: _Index) -> None:
        self._index = index
        self.settings = index.settings
        self.resources = index.resources

    def search(self, query: str, *, call_id: str | None = None) -> str:
        """Open the best matches chronologically and record the exact context to send."""
        index = self._index
        hits = index.rank(query)
        opened = []
        evidence = {
            "query": query, "call_id": call_id, "top_k": self.settings.top_k, "version": index.version,
            "ranked": [{**index.records[i].source, "score": score} for i, score in hits],
            "opened": opened,
        }
        blocks = []
        sessions = {}
        for i, _ in sorted(hits):
            record = index.records[i]
            try:
                if record.digest not in sessions:
                    raw = (self.resources.workspace / f"{record.digest}.json").read_bytes()
                    if sha256(raw).hexdigest() != record.digest:
                        raise ValueError("stored RAG session differs from its committed content")
                    sessions[record.digest] = Experience.model_validate_json(raw)
                events = sessions[record.digest].events
                text = _turn_text(events[record.span], for_prompt=True)
            except (OSError, ValueError) as exc:
                self.resources.record(
                    "rag_search", **evidence, status="read_error", failed_ref=record.session_ref,
                    failed_turn=record.turn, error=type(exc).__name__, injected_context=None,
                )
                raise
            opened.append(record.source)
            blocks.append(f"[Prior Session {record.session_ref}, Turn {record.turn}]\n{text}")
        context = "No matching prior turns." if call_id is not None else ""
        if blocks:
            context = "\n\n".join([_HEADER, *blocks])
        self.resources.record("rag_search", **evidence, status="hit" if hits else "empty", injected_context=context)
        return context


class RagLearner:
    """Own one trajectory's append-only session files and immutable ranking snapshots."""

    def __init__(self, settings: RagSettings, resources: Resources, session_type: type[RagSession]) -> None:
        self._index = _Index(settings, resources, session_type)
        self._frozen = False

    def checkpoint(self):
        return list(dict.fromkeys(record.digest for record in self._index.records))

    def restore(self, state, workspace):
        index = self._index
        records = []
        version = "empty"
        for digest in state:
            filename = f"{digest}.json"
            raw = (workspace / filename).read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("corrupt RAG session")
            experience = Experience.model_validate_json(raw)
            records.extend(_turn_records(experience, digest))
            (index.resources.workspace / filename).write_bytes(raw)
            version = sha256((version + digest).encode()).hexdigest()
        self._index = replace(index, records=tuple(records), version=version)

    @property
    def version(self) -> str:
        """Identify the ordered contents of all committed sessions."""
        return self._index.version

    async def open_session(self) -> RagSession:
        """Bind a new session to the most recent learning commit."""
        return await self._index.open_session()

    async def learn_session(self, session: RagSession, experience: Experience) -> Receipt:
        """Index a single completed public timeline, including any final acknowledgement."""
        index = self._index
        if self._frozen:
            raise RuntimeError("cannot commit a session after freeze")
        if session._index is not index or experience.person_ref != index.resources.person_ref:
            raise ValueError("session does not belong to this personal index")
        raw = experience.model_dump_json().encode()
        digest = sha256(raw).hexdigest()
        records = _turn_records(experience, digest)
        with (index.resources.workspace / f"{digest}.json").open("xb") as handle:
            handle.write(raw)
        version = sha256((index.version + digest).encode()).hexdigest()
        ref = index.resources.record(
            "rag_commit", session_ref=experience.session_ref, events=[event.ref for event in experience.events],
            turns=[record.turn for record in records], sha256=digest, version=version,
        )
        self._index = replace(index, records=index.records + records, version=version)
        return Receipt(decision="commit", version=version, reason="Indexed public turns", evidence=(ref,))

    async def freeze(self) -> _Index:
        """Stop all future commits and return the last confirmed index."""
        self._frozen = True
        return self._index
