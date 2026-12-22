"""Let the assistant search prior public turns between business actions."""

from pydantic import Field

from eval import ToolCall, ToolOutput, ToolSpec

from ..events import Turn
from ..method import Resources
from ..response import SearchTool, respond
from ._rag import RagLearner, RagSession, RagSettings


class Settings(RagSettings):
    """Limit history searches per response separately from matches per query."""

    max_searches: int = Field(default=5, gt=0)


_HISTORY = ToolSpec(
    name="history",
    description=(
        "Search individual turns in this user's completed conversations by keyword. "
        "You can refine the query using details from earlier searches or other tool results."
    ),
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


class _AgenticSession(RagSession):
    settings: Settings

    async def respond(self, turn: Turn) -> str:
        """Offer optional history searches until the assistant answers or uses its search allowance."""
        async def lookup(call: ToolCall) -> ToolOutput:
            context = self.search(call.arguments["query"], call_id=call.call_id)
            return ToolOutput(name=call.name, call_id=call.call_id, content=context)

        search = SearchTool(spec=_HISTORY, execute=lookup, limit=self.settings.max_searches)
        return await respond(turn, self.resources.model, search=search)


class Method:
    """Combine model-directed retrieval with the runner's turn-bound business tools."""

    Settings = Settings
    version = "2"

    @staticmethod
    async def init(settings: Settings, resources: Resources) -> RagLearner:
        """Start an independent personal BM25 index for this trajectory."""
        return RagLearner(settings, resources, _AgenticSession)
