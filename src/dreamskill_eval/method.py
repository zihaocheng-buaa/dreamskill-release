"""Method author API for one trajectory and its independent sessions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from eval.types import FrozenModel, JsonObject, NonEmptyText

from .discovery import MethodSettings
from .events import Exchange, Experience, Turn
from .models import MethodModel


class Receipt(FrozenModel):
    """Report the confirmed version and any learning work still awaiting settlement."""

    decision: Literal["commit", "unchanged", "pending"]
    version: NonEmptyText
    reason: NonEmptyText
    evidence: tuple[NonEmptyText, ...] = ()


class _Decision(FrozenModel):
    ref: str
    kind: NonEmptyText
    data: JsonObject


class Resources:
    """A method's scoped model, fresh workspace and write-only evidence channel."""

    __slots__ = ("model", "workspace", "person_ref", "_record")

    def __init__(
        self, model: MethodModel, *, workspace_root: Path, record: Callable[[dict[str, Any]], None],
        person_ref: str | None = None,
    ) -> None:
        self.model = model
        self.person_ref = person_ref or uuid4().hex
        self.workspace = workspace_root / (uuid4().hex if person_ref else self.person_ref)
        self.workspace.mkdir(parents=True)
        self._record = record

    def record(self, kind: str, **data: Any) -> str:
        """Append JSON evidence and return its reference for use in a receipt."""
        if self._record is None:
            raise RuntimeError("method evidence channel is closed")
        decision = _Decision(ref=uuid4().hex, kind=kind, data=data)
        self._record(decision.model_dump(mode="json"))
        return decision.ref

    async def aclose(self) -> None:
        """Close the evidence channel, retaining this method's workspace."""
        self._record = None


class Session(ABC):
    """Temporary state for one session. Release it on all exit paths."""

    @abstractmethod
    async def respond(self, turn: Turn) -> str:
        """Return a single visible response or raise if the turn cannot be answered."""

    async def learn_turn(self, exchange: Exchange) -> None:
        """Process actual feedback within the session, including the last step."""

    async def aclose(self) -> None:
        """Release local resources without committing persistent state."""


class Frozen(Protocol):
    """A stable snapshot which can open independent sessions."""

    @property
    def version(self) -> str:
        """Identify the confirmed personal state used for new sessions."""
        ...

    async def open_session(self) -> Session:
        """Create a fresh session with a read-only view of personal state."""
        ...


class Learner(Frozen, Protocol):
    """One person's state. Pending work also requires an async settle returning a Receipt."""

    async def learn_session(self, session: Session, experience: Experience) -> Receipt:
        """Decide what to keep after the final exchange of a learning session."""
        ...

    async def freeze(self) -> Frozen:
        """Return a repeatable snapshot of the last confirmed version."""
        ...


class Responder(Session):
    """Extend respond alone for a method without cross-session learning."""

    Settings = MethodSettings
    version = "1"

    def __init__(self, settings: MethodSettings, resources: Resources) -> None:
        self.settings = settings
        self.resources = resources

    @classmethod
    async def init(cls, settings: MethodSettings, resources: Resources) -> Learner:
        """Bind a new personal session factory with empty persistent state."""
        return _EmptyLearner(cls, settings, resources)


class _EmptySnapshot:
    version = "empty"

    def __init__(self, responder: type[Responder], settings: MethodSettings, resources: Resources) -> None:
        self._responder = responder
        self._settings = settings
        self._resources = resources

    async def open_session(self) -> Responder:
        return self._responder(self._settings.model_copy(deep=True), self._resources)


class _EmptyLearner(_EmptySnapshot):
    def checkpoint(self):
        return {}

    def restore(self, state, workspace):
        pass

    async def learn_session(self, session: Session, experience: Experience) -> Receipt:
        return Receipt(decision="unchanged", version=self.version, reason="No cross-session state")

    async def freeze(self) -> Frozen:
        return _EmptySnapshot(self._responder, self._settings, self._resources)
