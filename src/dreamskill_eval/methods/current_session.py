"""Use only the current session's public dialogue and business events."""

from ..events import Turn
from ..method import Responder
from ..response import respond


class Method(Responder):
    """Start every session with empty history and use the shared assistant."""

    async def respond(self, turn: Turn) -> str:
        """Record the visible inputs and return the response for this turn."""
        self.resources.record("current_session", events=[event.ref for event in turn.events])
        return await respond(turn, self.resources.model)
