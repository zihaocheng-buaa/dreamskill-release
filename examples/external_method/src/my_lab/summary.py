"""Keep the user's latest explicit summary note across learning sessions."""

from dataclasses import dataclass
from hashlib import sha256

from pydantic import Field

from dreamskill_eval import Exchange, Experience, Frozen, Learner, MethodSettings, Receipt, Resources, Session, Turn, respond


class SummarySettings(MethodSettings):
    """Set the whitespace-delimited word limit for a saved summary note."""

    max_words: int = Field(default=800, gt=0)


class SummarySession(Session):
    """Read a personal note and hold any feedback-driven changes in this session."""

    def __init__(self, settings: SummarySettings, resources: Resources, summary: str) -> None:
        self.settings = settings
        self.resources = resources
        self.summary = summary

    async def respond(self, turn: Turn) -> str:
        """Supply the active note as context for the shared assistant."""
        self.resources.record("summary_context", summary=self.summary)
        context = [{"role": "system", "content": f"Preferred summary note: {self.summary}"}] if self.summary else []
        return await respond(turn, self.resources.model, extra_messages=context)

    async def learn_turn(self, exchange: Exchange) -> None:
        """Apply a public correction tagged with the example's Summary note convention."""
        if exchange.feedback is None:
            return
        prefix = "Summary note: "
        text = exchange.feedback.content
        if text.startswith(prefix) and (words := text[len(prefix):].split()):
            self.summary = " ".join(words[:self.settings.max_words])
            self.resources.record("summary_feedback", feedback=exchange.feedback.ref, summary=self.summary)


@dataclass(frozen=True)
class _Snapshot:
    settings: SummarySettings
    resources: Resources
    summary: str = ""

    @property
    def version(self) -> str:
        return sha256(self.summary.encode()).hexdigest() if self.summary else "empty"

    async def open_session(self) -> SummarySession:
        return SummarySession(self.settings, self.resources, self.summary)


class _Learner:
    def __init__(self, settings: SummarySettings, resources: Resources) -> None:
        self.snapshot = _Snapshot(settings, resources)

    @property
    def version(self) -> str:
        return self.snapshot.version

    async def open_session(self) -> SummarySession:
        return await self.snapshot.open_session()

    async def learn_session(self, session: SummarySession, experience: Experience) -> Receipt:
        state = self.snapshot
        if session.summary == state.summary:
            return Receipt(decision="unchanged", version=state.version, reason="No new summary note")

        (state.resources.workspace / "summary.txt").write_text(session.summary + "\n", encoding="utf-8")
        self.snapshot = _Snapshot(state.settings, state.resources, session.summary)
        ref = state.resources.record("summary_commit", session=experience.session_ref, file="summary.txt")
        return Receipt(decision="commit", version=self.version, reason="Saved summary note", evidence=(ref,))

    async def freeze(self) -> Frozen:
        return self.snapshot


class SummaryMethod:
    """Load independently through the module:class declaration in an experiment."""

    Settings = SummarySettings
    version = "0.1.0"

    @staticmethod
    async def init(settings: SummarySettings, resources: Resources) -> Learner:
        """Start a fresh learner in the workspace for this person and run."""
        resources.record("summary_init", max_words=settings.max_words)
        return _Learner(settings, resources)
