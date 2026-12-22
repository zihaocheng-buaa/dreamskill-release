"""Retrieve prior public turns once per user turn before the assistant acts."""

from ..events import Turn
from ..method import Resources
from ..response import respond
from ._rag import RagLearner, RagSession, RagSettings


class _NaiveSession(RagSession):
    async def respond(self, turn: Turn) -> str:
        """Reuse one retrieval across the entire response, including business calls."""
        query = "\n".join(
            event.content.strip() for event in turn.events if event.kind == "user" and event.content.strip()
        )
        context = self.search(query)
        extra = [{"role": "system", "content": context}] if context else []
        return await respond(turn, self.resources.model, extra_messages=extra)


class Method:
    """Use turn-level BM25 with the shared tool-capable assistant."""

    Settings = RagSettings
    version = "2"

    @staticmethod
    async def init(settings: RagSettings, resources: Resources) -> RagLearner:
        """Start with an empty personal index for this trajectory."""
        return RagLearner(settings, resources, _NaiveSession)
