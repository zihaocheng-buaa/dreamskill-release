"""Lexical BM25 session-retrieval baseline (MemoryRAGSystem) and full-history adapter."""

from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import uuid

from dreamskill import AppConfig, ToolExecutor

from ._tool_chat import format_tool_trace, redact_escaped_text, sanitize_tool_trace, validate_tool_trace
from .client import TokenUsage
from .data import Message, read_json, require, write_json
from .interactive_external import ExternalModelError, _CancelGuard, _OpenAIChatCaller, _UsageScope
from .interactive_systems import (
    LearnRecord,
    RespondFailure,
    TurnReply,
    UNIFIED_RESPONDER_BASE_PROMPT,
)
from .systems import Snapshot

__all__ = ["FullHistoryNoSkillSystem", "MemoryRAGSystem", "UNIFIED_RESPONDER_BASE_PROMPT", "rank_bm25", "tokenize_bm25"]

_READ_ONLY_PRIOR_BODY = (
    "The sessions below occurred earlier with this same user and are already completed. "
    "Do NOT answer or continue those earlier requests. Answer ONLY the current session's "
    "conversation that follows, applying relevant enduring user preferences, updates, or "
    "explicit forgetting instructions when appropriate."
)
RETRIEVED_SESSIONS_HEADER: str = f"## Retrieved Prior Sessions (Read-Only Context)\n{_READ_ONLY_PRIOR_BODY}"
COMPLETED_SESSIONS_HEADER: str = f"## Completed Prior Sessions (Read-Only Context)\n{_READ_ONLY_PRIOR_BODY}"

_SCRIPT_SPAN_RE = re.compile(
    r"[\u0e00-\u0e7f\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)
_WORD_RE = re.compile(r"\w+")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize into lowercase Unicode words (len >= 2) plus CJK/Kana/Hangul/Thai character bigrams."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _SCRIPT_SPAN_RE.finditer(lowered):
        span = match.group(0)
        if len(span) >= 2:
            tokens.extend(span[idx : idx + 2] for idx in range(len(span) - 1))
    for match in _WORD_RE.finditer(_SCRIPT_SPAN_RE.sub(" ", lowered)):
        word = match.group(0)
        if len(word) >= 2:
            tokens.append(word)
    return tokens


def rank_bm25(
    query: str,
    documents: Sequence[str],
    *,
    top_k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """Rank documents with Okapi BM25, returning up to top_k (doc_index, score) pairs with score > 0."""
    q_tokens = tokenize_bm25(query)
    if not q_tokens or not documents or top_k < 1:
        return []
    doc_tokens = [tokenize_bm25(doc) for doc in documents]
    n_docs = len(doc_tokens)
    total_len = sum(len(toks) for toks in doc_tokens)
    if total_len == 0:
        return []
    avgdl = total_len / n_docs
    q_counts = Counter(q_tokens)
    doc_tfs = [Counter(toks) for toks in doc_tokens]
    doc_freqs = {term: sum(1 for tf in doc_tfs if term in tf) for term in q_counts}

    scored: list[tuple[int, float]] = []
    for idx, tf_map in enumerate(doc_tfs):
        dl = len(doc_tokens[idx])
        if dl == 0:
            continue
        score = 0.0
        denom_norm = k1 * (1.0 - b + b * (dl / avgdl))
        for term, q_tf in q_counts.items():
            tf = tf_map.get(term, 0)
            if tf:
                idf = math.log(1.0 + (n_docs - doc_freqs[term] + 0.5) / (doc_freqs[term] + 0.5))
                score += q_tf * idf * ((tf * (k1 + 1.0)) / (tf + denom_norm))
        if score > 0.0:
            scored.append((idx, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def _read_store_sessions(store_path: Path, expected_persona_id: str) -> list[dict[str, Any]]:
    doc = read_json(store_path)
    require(
        isinstance(doc, dict) and doc.get("persona_id") == expected_persona_id and isinstance(doc.get("sessions"), list),
        f"malformed session store in {store_path}",
    )
    sessions = doc["sessions"]
    for entry in sessions:
        require(
            isinstance(entry, dict) and isinstance(entry.get("session_id"), str) and isinstance(entry.get("messages"), list),
            f"malformed session entry in {store_path}",
        )
        for msg in entry["messages"]:
            require(
                isinstance(msg, dict) and isinstance(msg.get("role"), str) and isinstance(msg.get("content"), str),
                f"malformed stored message in {store_path}",
            )
        if "tool_trace" in entry:
            require(isinstance(entry["tool_trace"], list), f"malformed stored tool trace in {store_path}")
            entry["tool_trace"] = validate_tool_trace(entry["tool_trace"])
    return sessions


def _session_text(entry: dict[str, Any], *, include_roles: bool = False) -> str:
    parts = [f"{m['role']}: {m['content']}" if include_roles else m["content"] for m in entry["messages"]]
    if entry.get("tool_trace"):
        parts.append(format_tool_trace(entry["tool_trace"]))
    return "\n".join(parts)


def _format_prior_sessions_prompt(header: str, sessions: Sequence[dict[str, Any]]) -> str:
    if not sessions:
        return UNIFIED_RESPONDER_BASE_PROMPT
    blocks = [
        f"[Prior Session {entry['session_id']}]\n" + _session_text(entry, include_roles=True)
        for entry in sessions
    ]
    return f"{UNIFIED_RESPONDER_BASE_PROMPT}\n\n{header}\n\n" + "\n\n".join(blocks)


class _SessionStoreSystem:
    """Shared zero-LLM session-store persistence, snapshot hashing, and OpenAI respond execution."""

    _store_filename: str = "memory_store.json"
    _version_prefix: str = "memory-rag"
    _empty_version: str = "memory-rag-empty"
    _snapshot_format: str = "memory_rag.bm25.v1"
    _run_prefix: str = "memory-rag-respond"
    _purpose: str = "memory_rag_respond"

    def __init__(self, config: AppConfig) -> None:
        self.text_config = config.resolve_role("responder")
        self._caller = _OpenAIChatCaller(self.text_config)
        self.persona_id: str | None = None
        self.directory: Path | None = None
        self.store_path: Path | None = None
        self._frozen = False
        self._frozen_snapshot: Snapshot | None = None
        self.last_respond_failure: RespondFailure | None = None

    def _config_payload(self, persona_id: str) -> dict[str, Any]:
        return {"persona_id": persona_id, "text": self.text_config.model_dump(mode="json")}

    def _snapshot_from_sessions(self, persona_id: str, sessions: list[dict[str, Any]]) -> Snapshot:
        assert self.store_path is not None
        if not sessions:
            version = self._empty_version
        else:
            canonical = json.dumps(sessions, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            version = f"{self._version_prefix}-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"
        return Snapshot(
            version=version,
            format=self._snapshot_format,
            data={
                "persona_id": persona_id,
                "store_path": str(self.store_path),
                "session_count": len(sessions),
                "session_ids": [s["session_id"] for s in sessions],
            },
        )

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self.persona_id = persona_id
        self.directory = directory
        self.store_path = directory / self._store_filename
        self._frozen = False
        self._frozen_snapshot = None
        self.last_respond_failure = None
        write_json(directory / "config.json", self._config_payload(persona_id))
        write_json(self.store_path, {"persona_id": persona_id, "sessions": []})
        return self._snapshot_from_sessions(persona_id, [])

    def snapshot(self) -> Snapshot:
        require(self.store_path is not None and self.persona_id is not None, f"{type(self).__name__}.start_trajectory must be called first")
        return self._snapshot_from_sessions(self.persona_id, _read_store_sessions(self.store_path, self.persona_id))

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        require(self.store_path is not None and self.persona_id is not None, f"{type(self).__name__}.start_trajectory must be called first")
        require(not self._frozen, f"{type(self).__name__} cannot learn after freeze")
        require(bool(messages), "learn_session requires non-empty messages")
        sessions = _read_store_sessions(self.store_path, self.persona_id)
        before = self._snapshot_from_sessions(self.persona_id, sessions)
        entry: dict[str, Any] = {
            "session_id": session_id,
            "messages": [
                {**m.model_dump(), "content": redact_escaped_text(m.content, self._caller._secrets)}
                for m in messages
            ],
        }
        if tool_trace:
            entry["tool_trace"] = sanitize_tool_trace(tool_trace, self._caller._secrets)
        sessions.append(entry)
        write_json(self.store_path, {"persona_id": self.persona_id, "sessions": sessions})
        return LearnRecord(
            session_id=session_id,
            before=before,
            after=self._snapshot_from_sessions(self.persona_id, sessions),
            status="completed",
            usage=TokenUsage(),
            native_run_dir=None,
            error=None,
        )

    async def freeze(self) -> Snapshot:
        require(self.store_path is not None, f"{type(self).__name__}.start_trajectory must be called first")
        snap = self.snapshot()
        if self._frozen:
            require(snap == self._frozen_snapshot, f"{type(self).__name__} state changed after freeze")
            return snap
        self._frozen = True
        self._frozen_snapshot = snap
        return snap

    def _select_prompt_and_meta(self, messages: list[Message], sessions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self.last_respond_failure = None
        try:
            require(
                self.directory is not None and self.store_path is not None and self.persona_id is not None,
                f"{type(self).__name__}.start_trajectory must be called first",
            )
            require(bool(messages) and messages[-1].role == "user", "respond requires messages ending with a user message")
            sessions = _read_store_sessions(self.store_path, self.persona_id)
            before = self._snapshot_from_sessions(self.persona_id, sessions)
            if self._frozen:
                require(before == self._frozen_snapshot, f"{type(self).__name__} state changed after freeze")
        except Exception:
            self.last_respond_failure = RespondFailure(session_id=session_id, usage=TokenUsage(), native_run_dir=None, state_intact=False)
            raise

        run_dir = (self.directory / "runs" / f"{self._run_prefix}-{uuid.uuid4().hex}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        scope = _UsageScope(run_dir / "calls.jsonl")
        cancel_guard = _CancelGuard()
        sys_prompt, extra_meta = self._select_prompt_and_meta(messages, sessions)
        oa_messages = [{"role": "system", "content": sys_prompt}] + [{"role": m.role, "content": m.content} for m in messages]

        error: str | None = None
        response_text: str | None = None
        try:
            response_text, _ = await self._caller.respond(
                oa_messages,
                scope=scope,
                purpose=self._purpose,
                temperature=self.text_config.temperature,
                cancel_guard=cancel_guard,
                tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
            )
        except asyncio.CancelledError:
            cancel_guard.cancel()
            raise
        except ExternalModelError as exc:
            error = str(exc)
        except Exception:
            intact = False
            try:
                intact = self.snapshot() == before and (not self._frozen or before == self._frozen_snapshot)
            except Exception:
                intact = False
            self.last_respond_failure = RespondFailure(
                session_id=session_id, usage=scope.usage, native_run_dir=str(run_dir), state_intact=intact,
            )
            raise

        try:
            after = self.snapshot()
            require(after == before, f"{type(self).__name__}.respond mutated persistent session store")
        except Exception:
            self.last_respond_failure = RespondFailure(session_id=session_id, usage=scope.usage, native_run_dir=str(run_dir), state_intact=False)
            raise

        usage = scope.usage
        status = "completed" if error is None else "failed"
        write_json(run_dir / "respond.json", {"session_id": session_id, **extra_meta, "status": status, "error": error, "usage": usage.model_dump()})
        return TurnReply(
            session_id=session_id,
            response=response_text if error is None else None,
            status=status,
            snapshot=after,
            usage=usage,
            native_run_dir=str(run_dir),
            error=error,
        )


class MemoryRAGSystem(_SessionStoreSystem):
    """Episodic session-retrieval baseline using pure-Python Okapi BM25 over completed learning sessions."""

    def __init__(self, config: AppConfig, *, top_k: int = 5) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer >= 1")
        super().__init__(config)
        self.top_k = top_k

    def _config_payload(self, persona_id: str) -> dict[str, Any]:
        return {"persona_id": persona_id, "top_k": self.top_k, "text": self.text_config.model_dump(mode="json")}

    def _select_prompt_and_meta(self, messages: list[Message], sessions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        user_parts = [m.content.strip() for m in messages if m.role == "user" and m.content.strip()]
        query = "\n".join(user_parts) if user_parts else "\n".join(m.content.strip() for m in messages if m.content.strip())
        docs = [_session_text(s) for s in sessions]
        ranked = rank_bm25(query, docs, top_k=self.top_k)
        retrieved = [{"session_id": sessions[idx]["session_id"], "score": float(score)} for idx, score in ranked]
        chronological = [sessions[idx] for idx in sorted(idx for idx, _ in ranked)]
        return (
            _format_prior_sessions_prompt(RETRIEVED_SESSIONS_HEADER, chronological),
            {"query": query, "retrieved_sessions": retrieved},
        )


class FullHistoryNoSkillSystem(_SessionStoreSystem):
    """InteractiveSystem adapter passing all completed learning sessions chronologically as read-only context."""

    _store_filename = "history_store.json"
    _version_prefix = "noskill-fh"
    _empty_version = "noskill-fh-empty"
    _snapshot_format = "noskill.full_history.v1"
    _run_prefix = "noskill-fh-respond"
    _purpose = "noskill_full_history_respond"

    def _select_prompt_and_meta(self, _messages: list[Message], sessions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        return _format_prior_sessions_prompt(COMPLETED_SESSIONS_HEADER, sessions), {"prior_session_count": len(sessions)}
