"""Use the main evaluation methods with public messages from the three pilots."""

import asyncio
import importlib
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from dreamskill_eval.events import Exchange, Experience, Message, Turn
from dreamskill_eval.method import Resources
from dreamskill_eval.models import ModelServices, ModelSettings

from pilot_core import MODEL, Trial, message, visible, write

METHODS = (
    "current_session",
    "naive_rag",
    "full_history",
    "mem0",
    "autoskill",
    "skillnet_dsh",
)


class Factory:
    """Each learner gets a private store. Reuse only MiniLM inference weights on CPU."""

    def __init__(self, name):
        if name not in METHODS:
            raise ValueError(name)
        self.name = name
        self.method = importlib.import_module("dreamskill_eval.methods." + name).Method
        self.settings = self.method.Settings(
            **({"max_history_tokens": 32768} if name == "full_history" else {})
        )
        if hasattr(self.method, "preflight") and (
            errors := self.method.preflight(self.settings)
        ):
            raise RuntimeError(errors)
        self.weights = None
        self.workers = asyncio.Semaphore(12 if name == "skillnet_dsh" else 100)

    async def create(self, resources):
        if self.weights is None:
            learner = await self.method.init(self.settings, resources)
            if self.name == "mem0":
                self.weights = learner.state.encoder.model
            elif self.name == "autoskill":
                self.weights = learner.snapshot.runtime.embeddings.model
            return learner
        # Both SDK constructors are synchronous and use the same pinned checkpoint.
        module = (
            "mem0.embeddings.huggingface"
            if self.name == "mem0"
            else "sentence_transformers"
        )
        with patch.object(
            importlib.import_module(module),
            "SentenceTransformer",
            return_value=self.weights,
        ):
            return await self.method.init(self.settings, resources)


async def unavailable(*args):
    raise RuntimeError("text only")


class Baseline(Trial):
    def __init__(self, folder: Path, base: str, factory: Factory):
        self.path, self.base, self.factory = folder, base, factory
        self.events = []
        self.learned = self.responses = 0
        cfg = ModelSettings(
            base_url=base + "/memory/v1",
            api_key_env="PILOT_KEY",
            model=MODEL,
            expected_response_model="deepseek-v4.1-flash-1017",
            thinking=False,
            temperature=1.0,
            max_completion_tokens=16384,
            max_retries=0,
            timeout_seconds=610,
            trust_env=False,
            stream=False,
        )
        self.services = ModelServices(
            cfg,
            cfg,
            record=lambda r: self.append("calls", r),
            trace=lambda r: self.append("trace", r),
        )
        self.resources = Resources(
            self.services.method,
            workspace_root=folder / "method",
            record=lambda r: self.append("evidence", r),
        )
        self.person = self.resources.person_ref
        self.session = self.frozen = None
        self.history = []
        self.turn = 0
        self.pending = None

    def append(self, label, record):
        with (self.path / (label + ".jsonl")).open("a") as fp:
            print(json.dumps(record, ensure_ascii=False), file=fp)

    async def __aenter__(self):
        try:
            self.learner = await self.factory.create(self.resources)
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *args):
        try:
            if self.session:
                await self.session.aclose()
        finally:
            await self.resources.aclose()
            await self.services.aclose()

    async def open(self, snapshot=None):
        if snapshot is not None:
            if self.learner.version != snapshot:
                raise RuntimeError("changed evaluation state")
            if self.frozen is None:
                if self.session:
                    raise RuntimeError("unsettled learning session")
                self.frozen = await self.learner.freeze()
        elif self.frozen:
            raise RuntimeError("cannot learn after freeze")
        if self.session is None:
            self.sid = uuid4().hex
            self.session = await (self.frozen or self.learner).open_session()
            self.turn = 0
            self.history = []
            self.pending = None

    async def flush(self, feedback):
        if self.pending is None:
            return
        prompt, answer = self.pending
        with self.services.scope(
            "learning", session_id=self.sid, turn=prompt.turn, purpose="update"
        ):
            await self.session.learn_turn(
                Exchange(
                    person_ref=self.person,
                    session_ref=self.sid,
                    turn=prompt.turn,
                    prompt=prompt,
                    answer=answer,
                    tools=(),
                    feedback=feedback,
                )
            )
        self.pending = None

    async def extend(self, messages, *, live=False):
        """Use the following user message as feedback once, including at session end."""
        public = visible(messages)
        if public[: len(self.history)] != [
            message(e.kind, e.content) for e in self.history
        ]:
            raise ValueError("changed public transcript")
        for m in public[len(self.history) :]:
            role = m["role"]
            self.turn += int(role == "user")
            item = Message(kind=role, content=m["content"], turn=self.turn)
            if role == "user":
                await self.flush(item)
            elif self.history and not self.frozen:
                prompt = self.history[-1]
                if prompt.kind != "user":
                    raise ValueError("expected alternating history")
                if self.factory.name == "autoskill" and not live:
                    # Recorded replies have no model-selected skills or retrieval.
                    self.session.history = tuple(self.history)
                    self.session.hits, self.session.selected = [], []
                    self.session._schedule_window(None, None)
                self.pending = (prompt, item)
            self.history.append(item)

    async def answer(self, history, request, snapshot=None):
        await self.open(snapshot)
        public = [*history, message("user", request)]
        await self.extend(public, live=True)
        self.progress("use", turn=self.turn)
        turn = Turn(
            self.person,
            self.sid,
            self.turn,
            10,
            tuple(self.history),
            (),
            lambda: 0,
            unavailable,
        )
        with self.services.scope(
            "terminal" if self.frozen else "learning",
            session_id=self.sid,
            turn=self.turn,
            purpose="answer",
        ):
            content = await self.session.respond(turn)
            await self.services.finish_response()
        reply = message("assistant", content)
        await self.extend([*public, reply], live=True)
        if self.frozen and self.learner.version != snapshot:
            raise RuntimeError("test modified learning state")
        self.responses += 1
        self.append("answers", dict(session=self.sid, turn=self.turn, content=content))
        self.progress("answered", turn=self.turn)
        return reply

    async def learn(self, index, messages):
        self.progress("learn", session=index)
        await self.open()
        await self.extend(messages)
        await self.flush(None)
        exp = Experience(
            person_ref=self.person, session_ref=self.sid, events=tuple(self.history)
        )
        async with self.factory.workers:
            with self.services.scope("learning", session_id=self.sid, purpose="update"):
                receipt = await self.learner.learn_session(self.session, exp)
        await self.session.aclose()
        self.session = None
        self.learned += 1
        write(self.path / "checkpoint.json", self.learner.checkpoint())
        self.progress(
            "learned",
            session=index,
            decision=receipt.decision,
            snapshot=self.learner.version,
        )
        return self.learner.version
