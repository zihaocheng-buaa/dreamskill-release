"""Run DreamSkill's native learning and use pipelines on one public trajectory."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Literal

from pydantic import Field, model_validator

from dreamskill.contracts.types import Ablation

from ..discovery import MethodSettings
from ..events import Experience, Message, ToolRequest, Turn
from ..method import Receipt, Resources, Session

if TYPE_CHECKING:
    import dreamskill
    from dreamskill.runtime import CallSpec


class _Verification(MethodSettings):
    enabled: bool = True
    concurrency: int = Field(default=6, ge=1)
    repeats: int = Field(default=3, ge=1)
    max_candidate_rounds: int = Field(default=2, ge=1, le=2)


class Method:
    """Own one personal workspace and apply the configured learning and retrieval policies."""

    version = "2"
    requires = ("dreamskill", "pydantic_ai")

    class Settings(MethodSettings):
        """Native structured delivery, logical call deadline and verification schedule."""

        output_mode: Literal["native", "tool"] = "native"
        decision_mode: Literal["joint", "split", "workflow", "joint_history", "joint_history_compare"] = "joint"
        max_repair_attempts: int = Field(default=3, ge=0)
        timeout_seconds: float = Field(default=600, gt=0)
        verification: _Verification = Field(default_factory=_Verification)
        ablation: Ablation | None = Field(default=None, exclude_if=lambda arm: arm is None)

        @model_validator(mode="after")
        def check_study(self):
            if self.ablation and (self.decision_mode != "joint_history" or self.verification.enabled):
                raise ValueError("set joint_history and disable internal optimization for the study")
            return self

    @staticmethod
    async def init(settings: Method.Settings, resources: Resources) -> _Learner:
        """Initialize a private workspace without resolving another model endpoint."""
        import dreamskill

        config = dreamskill.AppConfig(
            workspace=resources.workspace,
            decision_mode=settings.decision_mode,
            defaults=dreamskill.RoleDefaults(
                model=resources.model.model, base_url="https://managed.invalid/v1",
                api_key_env="MANAGED_TRANSPORT", max_retries=0, stream=False,
                output_mode=settings.output_mode, timeout_seconds=settings.timeout_seconds,
                max_repair_attempts=settings.max_repair_attempts,
            ),
            verification=dreamskill.VerificationConfig(**settings.verification.model_dump()),
        )
        package = Path(dreamskill.__file__).parent
        digest = sha256()
        for path in sorted(package.rglob("*.py")):
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        library = dreamskill.init(config)
        resources.record(
            "dreamskill_init", version=library.snapshot.snapshot_id, model=resources.model.model,
            settings=settings.model_dump(mode="json"), source_sha256={"dreamskill": digest.hexdigest()},
            method_module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        return _Learner(_Snapshot(config, resources, library, settings.ablation))


@dataclass(frozen=True)
class _Snapshot:
    config: dreamskill.AppConfig
    resources: Resources
    library: dreamskill.LibraryState
    ablation: Ablation | None = None

    @property
    def version(self) -> str:
        """Return the immutable version checked at the last learning boundary."""
        return self.library.snapshot.snapshot_id

    def transport(self, role: dreamskill.RoleName, call: CallSpec):
        """Keep native SDK serialization and meter all roles through the trajectory."""
        purpose = "update" if call.kind == "learn" else "answer"
        return self.resources.model.transport(f"{call.stage}.{role}.{call.action}", purpose=purpose, native_repair=True)

    def verify(self) -> None:
        """Check both the formal pointer and the contents of its referenced versions."""
        import dreamskill

        if dreamskill.read_library(self.config) != self.library:
            raise RuntimeError("DreamSkill formal library differs from the confirmed snapshot")

    async def open_session(self) -> _Session:
        """Bind a fresh session to this confirmed snapshot."""
        self.verify()
        return _Session(self)


class _Session(Session):
    def __init__(self, snapshot: _Snapshot) -> None:
        self.snapshot = snapshot
        self.selections: dict[int, dict] = {}

    async def respond(self, turn: Turn) -> str:
        """Select and answer against the pinned library, executing live business attempts."""
        import dreamskill
        from dreamskill.presentation import fields
        from dreamskill.runtime.tool_loop import ToolAttemptExecutor

        async def execute(call_id, name, arguments):
            output = await turn._invoke(call_id, name, arguments)
            return dreamskill.UseToolOutput.model_validate(output.model_dump())

        snapshot = self.snapshot
        snapshot.verify()
        context = []
        for event in turn.events[:-1]:
            if isinstance(event, Message):
                context.append({"role": event.kind, "content": event.content})
            else:
                observation = event.model_dump(mode="json", exclude={"ref"})
                context.append({
                    "role": "assistant",
                    "content": fields({"source": "prior tool activity in this session", **observation}),
                })
        tools = {}
        if turn.tools:
            tools = dict(
                tools=[spec.to_openai_tool() for spec in turn.tools],
                tool_executor=ToolAttemptExecutor(execute), max_tool_calls=turn.remaining_tool_calls,
            )
        try:
            run = await dreamskill.use(
                snapshot.config, request=turn.events[-1].content, context=context,
                transport_factory=snapshot.transport, ablation=snapshot.ablation, **tools,
            )
        except dreamskill.UseRunError as exc:
            snapshot.resources.record("dreamskill_use", run_id=exc.details.run_id, status="failed")
            raise
        snapshot.resources.record(
            "dreamskill_use", run_id=run.run_id, version=run.snapshot_id, status=run.status,
            **({"ablation": snapshot.ablation.variant} if snapshot.ablation else {}),
            events=[e.ref for e in turn.events], selection=run.selection.status if run.selection else None,
            selection_error=run.selection.error.kind if run.selection and run.selection.error else None,
            selected={s.skill_id: s.version for s in run.selection.skills} if run.selection else {},
        )
        snapshot.verify()
        if run.snapshot_id != snapshot.version:
            raise RuntimeError("DreamSkill used an unexpected snapshot")
        if run.status != "completed" or run.response is None:
            raise RuntimeError(f"DreamSkill use failed ({run.status}, {run.run_id})")
        self.selections[turn.turn] = run.to_conversation().messages[-1].model_dump(
            mode="json", include={"candidate_skills", "selected_skills"},
        )
        return run.response


def _conversation(experience: Experience, selections: dict[int, dict], *, workflow: bool) -> dict:
    messages = []
    trace = []
    activity = []
    request = None
    for event in experience.events:
        if isinstance(event, Message):
            messages.append({"role": event.kind, "message_id": event.ref, "content": event.content})
            if event.kind == "assistant":
                messages[-1].update(selections.get(event.turn, {}))
                if workflow:
                    messages[-1]["tool_activity"] = activity
                    activity = []
        elif isinstance(event, ToolRequest):
            request = event
        elif workflow:
            activity.append({
                "call_ref": request.ref, "result_ref": event.ref, "call_id": event.call_id, "name": event.name,
                "arguments": request.arguments, "output": event.content, "is_error": event.is_error,
            })
        else:
            index = trace[-1]["call_index"] + 1 if trace and trace[-1]["turn_index"] == event.turn else 1
            arguments = request.arguments
            trace.append({
                "turn_index": event.turn, "call_index": index, "call_id": event.call_id, "name": event.name,
                "arguments": arguments if isinstance(arguments, dict) else {"unparsed_arguments": arguments},
                "output": event.content, "is_error": event.is_error,
            })
    conversation = {
        "source_name": "benchmark-interactive", "source_version": "1",
        "conversation_id": experience.session_ref, "messages": messages,
    }
    if trace:
        from dreamskill.presentation import fields

        conversation["task_results"] = [{"content": fields({"Tool activity": trace})}]
    return conversation


class _Learner:
    def __init__(self, snapshot: _Snapshot) -> None:
        self._snapshot = snapshot
        self._frozen = False
        self._pending = []
        self._settled = False

    @property
    def _arm(self):
        return self._snapshot.ablation.variant if self._snapshot.ablation else None

    def checkpoint(self):
        state = {"snapshot_id": self.version, "library_id": self._snapshot.library.snapshot.library_id}
        if self._arm:
            state["ablation"] = self._arm
            state["person_ref"] = self._snapshot.resources.person_ref
            state["frozen"] = self._frozen
        if self._arm == "one_shot":
            state.update(pending=list(self._pending), settled=self._settled)
        return state

    def restore(self, state, workspace, *, from_full=False):
        import dreamskill
        from eval.recorder import write_json

        if from_full:
            if self._arm != "bm25" or state.get("ablation") != "full" or state.get("frozen") is not True:
                raise ValueError("paired BM25 requires a frozen Full checkpoint")
        elif state.get("ablation") != self._arm:
            raise ValueError("cannot restore a checkpoint from another study arm")
        if self._arm and state.get("person_ref") != self._snapshot.resources.person_ref:
            raise ValueError("cannot restore a checkpoint from another person")
        if self._arm:
            self._frozen = state["frozen"]
        if self._arm == "one_shot":
            self._pending = list(state["pending"])
            self._settled = state["settled"]
        config = self._snapshot.config
        target = config.libraries_dir / state["library_id"]
        shutil.copytree(workspace / "libraries" / state["library_id"], target, dirs_exist_ok=True)
        if not from_full and (workspace / "runs").exists():
            shutil.copytree(workspace / "runs", config.runs_dir, dirs_exist_ok=True)
        write_json(target / "current.json", {k: state[k] for k in ("library_id", "snapshot_id")})
        self._snapshot = replace(self._snapshot, library=dreamskill.read_library(config))

    @property
    def version(self) -> str:
        """Identify the last confirmed formal state."""
        return self._snapshot.version

    async def open_session(self) -> _Session:
        """Open a learning session without modifying the library."""
        if self._arm == "bm25":
            raise RuntimeError("paired BM25 does not run learning sessions")
        return await self._snapshot.open_session()

    async def learn_session(self, session: _Session, experience: Experience) -> Receipt:
        """Submit one public conversation and verify settlement before accepting a new version."""
        before = self._snapshot
        if self._frozen or self._settled or session.snapshot is not before:
            raise RuntimeError("DreamSkill learning requires a session from the active library")
        before.verify()
        events = [event.ref for event in experience.events]
        conversation = _conversation(experience, session.selections, workflow=before.config.decision_mode == "workflow")
        if self._arm == "one_shot":
            if before.library.skills:
                raise RuntimeError("one-shot learning must start from an empty library")
            ref = before.resources.record("dreamskill_pending", events=events, position=len(self._pending) + 1)
            self._pending.append({"conversation": conversation, "events": events})
            return Receipt(
                decision="pending", version=self.version, evidence=(ref,),
                reason="Buffered the public session for one end-of-learning update.",
            )
        return await self._learn(conversation, events)

    async def settle(self) -> Receipt:
        """Submit one ordered batch before freeze. Preserve the buffer on failure."""
        if self._frozen or self._settled or self._arm != "one_shot" or not self._pending:
            raise RuntimeError("no pending one-shot batch")
        self._snapshot.verify()
        receipt = await self._learn(
            [item["conversation"] for item in self._pending],
            [event for item in self._pending for event in item["events"]],
        )
        self._settled = True
        self._pending.clear()
        return receipt

    async def _learn(self, conversations, events) -> Receipt:
        import dreamskill

        before = self._snapshot
        try:
            run = await dreamskill.learn(
                before.config, conversations=conversations, ablation=before.ablation,
                transport_factory=before.transport,
            )
        except (dreamskill.LearningRunError, dreamskill.LearningCancelledError) as exc:
            status = "cancelled" if isinstance(exc, dreamskill.LearningCancelledError) else "failed"
            failure = exc.details.error
            ref = before.resources.record(
                "dreamskill_learn", events=events, run_id=exc.run_id, status=status,
                published=exc.published, before=before.version, version=exc.final_snapshot_id,
                stage=exc.stage, error_kind=failure.kind if failure else None,
            )
            if (
                self._arm != "one_shot" and status == "failed" and exc.stage == "decision" and failure is not None
                and failure.kind in {"invalid_output", "repair_exhausted", "truncated"} and exc.details.archive_error is None
                and exc.published is False and exc.initial_snapshot_id == exc.final_snapshot_id == before.version
            ):
                before.verify()
                return Receipt(
                    decision="unchanged", version=before.version, evidence=(ref,),
                    reason=f"Rejected invalid decision ({failure.kind}), retained the confirmed library",
                )
            raise
        ref = before.resources.record(
            "dreamskill_learn", events=events, run_id=run.run_id, status=run.status,
            published=run.published, before=run.initial_snapshot_id, version=run.final_snapshot_id,
            items=[item.model_dump(mode="json", exclude={"rounds"}) for item in run.items],
        )
        library = dreamskill.read_library(before.config)
        current = library.snapshot
        if run.initial_snapshot_id != before.version or current.snapshot_id != run.final_snapshot_id:
            raise RuntimeError("DreamSkill publication does not match the formal snapshots")
        if run.published is True:
            if current.source_run_id != run.run_id or current.parent_snapshot_id != before.version:
                raise RuntimeError("DreamSkill publication has an unexpected source")
        elif run.published is not False or library != before.library:
            raise RuntimeError("DreamSkill publication could not be confirmed")
        failed = [item for item in run.items if item.status == "failed"]
        rejected_outputs = (
            run.status == "completed_with_errors" and run.error is None and bool(failed)
            and (run.residual_audit is None or run.residual_audit.status != "failed")
            and all(item.error and item.error.kind in {"invalid_output", "repair_exhausted", "truncated"} for item in failed)
        )
        if run.status != "completed" and (not rejected_outputs or self._arm == "one_shot"):
            raise RuntimeError(f"DreamSkill learning incomplete ({run.status}, {run.run_id})")
        self._snapshot = replace(before, library=library)
        reason = f"Adopted {run.adopted_count}, kept {run.kept_count}, skipped {run.skipped_count}"
        if failed:
            reason += f", rejected invalid outputs {len(failed)}"
        return Receipt(
            decision="commit" if run.published else "unchanged", version=self.version, evidence=(ref,),
            reason=reason,
        )

    async def freeze(self) -> _Snapshot:
        """Close learning after the last synchronous settlement and recheck the formal state."""
        if self._arm == "bm25" and not self._frozen:
            raise RuntimeError("paired BM25 requires a frozen Full checkpoint")
        if self._pending or (self._arm == "one_shot" and not self._settled):
            raise RuntimeError("one-shot learning must finish settlement before freeze")
        self._snapshot.verify()
        self._frozen = True
        return self._snapshot

    def paired_bm25(self, *, top_k: int, min_score: float) -> _Snapshot:
        """Fork only the retrieval policy. Use the same immutable library and fresh sessions."""
        if not self._frozen or self._arm != "full":
            raise RuntimeError("paired BM25 requires the frozen Full learner")
        self._snapshot.verify()
        settings = Ablation(variant="bm25", top_k=top_k, min_score=min_score)
        self._snapshot.resources.record(
            "dreamskill_paired_retrieval", version=self.version, ablation=settings.model_dump(mode="json"),
        )
        return replace(self._snapshot, ablation=settings)
