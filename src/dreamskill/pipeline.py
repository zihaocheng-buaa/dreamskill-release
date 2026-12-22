"""Run Decision and Generation under one exclusive library writer."""

import asyncio
from collections.abc import Sequence
from contextlib import ExitStack
import uuid

from dreamskill.config import JOINT_HISTORY_MODES, AppConfig, DataError, collect_secrets, resolve_credential
from dreamskill.contracts.conversation import build_learning_batch
from dreamskill.contracts.decision import DecisionOutput, WorkflowDecisionOutput
from dreamskill.contracts.errors import LearnErrorDetails, LearningCancelledError, LearningRunError
from dreamskill.contracts.evolution import EvolutionRound
from dreamskill.contracts.runs import EffectiveRunConfig, LearnRun
from dreamskill.contracts.types import Ablation, DecisionSet, RunFailure, WorkflowWithdrawal
from dreamskill.decision import ConversationInput, build_decision_payload, decide, decision_set, workflow_decision_set
from dreamskill.direct import DirectSet
from dreamskill.drafting import DraftInput, assign_target_skill_ids, build_candidate, prior_observations
from dreamskill.episodes import remember_episodes
from dreamskill.runtime import CallArchiveError, ModelCallError, ModelRuntime
from dreamskill.runtime.delivery import TransportFactory
from dreamskill.storage.library import DEFAULT_LIBRARY_ID, learning_writer, read_library, storage_id
from dreamskill.storage.runs import RunArchive, redact, timestamp
from dreamskill.timeline import public_sessions
from dreamskill.verification.settlement import draft_round, execution_units, verify_unit
from dreamskill.verification.withdrawal import audit_withdrawals


def _record_decision(record: LearnRun, result: DecisionSet) -> LearnRun:
    return record.model_copy(update=dict(
        decision_call_id=result.call_id,
        decision_recall_mode=result.recall_mode,
        decision_inspected_skill_ids=result.inspected_skill_ids,
        decision_retrieved_skills=result.retrieved_skills,
        recognized_requirements=result.recognized_requirements,
        decisions=result.decisions,
    ))


async def learn(
    config: AppConfig,
    *,
    conversations: ConversationInput | Sequence[ConversationInput],
    library_id: str = DEFAULT_LIBRARY_ID,
    batch_id: str | None = None,
    transport_factory: TransportFactory | None = None,
    ablation: Ablation | None = None,
) -> LearnRun:
    """Learn and publish at most once. An optional per-call transport supplies its own credentials."""
    if not isinstance(config, AppConfig):
        raise DataError("config must be a validated AppConfig")
    if ablation and (config.decision_mode != "joint_history" or config.verification.enabled):
        raise DataError("ablations require joint_history and disabled internal optimization")
    if ablation and ablation.variant == "bm25":
        raise DataError("BM25 must use a frozen Full library")
    library_id = storage_id(library_id)
    batch = build_learning_batch(conversations, batch_id=batch_id)
    joint_history = config.decision_mode in JOINT_HISTORY_MODES
    uses_episodes = joint_history or config.decision_mode == "workflow"
    learner = config.resolve_role("learner")
    secrets = ()
    if transport_factory is None:
        resolve_credential(learner)
        secrets = collect_secrets([learner], api_key_envs=config.configured_api_key_envs())
    run_id = f"learn-{uuid.uuid4().hex}"
    try:
        archive = RunArchive.create(config.runs_dir, run_id=run_id, secrets=secrets)
    except Exception as exc:
        message = redact(str(exc) or type(exc).__name__, secrets)
        raise LearningRunError(LearnErrorDetails(
            run_id=run_id, library_id=library_id, batch_id=batch.batch_id, published=False,
            error=RunFailure(kind="archive_error", message=message), archive_error=message,
        )) from exc

    record = LearnRun(
        run_id=run_id, run_dir=archive.run_dir, library_id=library_id, batch_id=batch.batch_id,
        status="running", published=False, started_at=timestamp(),
        effective_config=EffectiveRunConfig(
            roles={"learner": learner}, verification=config.verification, decision_mode=config.decision_mode,
            ablation=ablation,
        ),
    )
    runtime = ModelRuntime(config, archive=archive, transport_factory=transport_factory)
    publication_started = False
    writing_archive = True
    with ExitStack() as locked:
        try:
            archive.write_run(record)
            archive.write_input(batch)
            writing_archive = False

            writer = locked.enter_context(learning_writer(config.libraries_dir, library_id, auto_init_personal=True))
            initial = writer.initial
            initial_id = initial.snapshot.snapshot_id
            call_id = "write" if ablation and ablation.variant == "direct" else "decide"
            record = record.model_copy(update=dict(
                stage="decision", initial_snapshot_id=initial_id, final_snapshot_id=initial_id,
                decision_call_id=None if config.decision_mode == "split" else call_id,
            ))
            writing_archive = True
            archive.write_run(record)
            writing_archive = False

            async with runtime:
                result = await decide(
                    batch, initial, runtime, call_id=call_id, mode=config.decision_mode, ablation=ablation,
                )
                record = _record_decision(record, result)
                audit = await audit_withdrawals(batch, initial, result.decisions, runtime)
                record = record.model_copy(update={"residual_audit": audit.record})
                targets = assign_target_skill_ids(audit.decisions, initial)

                record = record.model_copy(update={"stage": "drafting"})
                initial_skills = {skill.skill_id: skill for skill in initial.skills}
                first_drafts = {}
                inputs = {}
                for decision in audit.decisions:
                    key = decision.decision_id
                    if decision.operation == "skip" or key in audit.retire:
                        continue
                    if decision.operation == "edit" and audit.record.error:
                        continue
                    target = targets[key]
                    inputs[key] = DraftInput(
                        representation=(
                            ablation.variant if ablation and ablation.variant in {"memory", "one_shot"} else "skill"
                        ),
                        observations=(
                            prior_observations(initial, target) if ablation and ablation.variant == "memory" else []
                        ),
                        decision=decision, training_batch=batch, target_skill_id=target,
                        prior_skill=initial_skills.get(target), history=initial.snapshot.history.get(target, []),
                        episodes={ref: text for ref, text in result.episodes.items() if ref in decision.context_refs},
                    )
                    linked_cleanup = any(source != key for source in audit.sources.get(key, []))
                    if isinstance(result, DirectSet) and key in result.drafts and not linked_cleanup:
                        first_drafts[key] = EvolutionRound(
                            round_number=1, draft_call_id=result.call_id,
                            candidate=build_candidate(inputs[key], result.drafts[key], result.call_id),
                        )
                    else:
                        first_drafts[key] = await draft_round(inputs[key], runtime)

                if config.verification.enabled:
                    record = record.model_copy(update={"stage": "verification"})
                working = initial
                settled_items = {}
                replayed_refs = set()
                if uses_episodes and initial.snapshot.episodes:
                    seen = {episode.source_id for episode in initial.snapshot.episodes}
                    repeats = {s.session_id for s in batch.sessions if s.source.source_id in seen}
                    if repeats:
                        replayed_refs = {
                            event["ref"] for session in public_sessions(batch, session_ids=repeats)
                            for event in session["events"] if "ref" in event
                        }
                for unit in execution_units(audit):
                    working, items = await verify_unit(
                        working, unit, audit, targets, inputs, first_drafts, runtime, config.verification, run_id,
                        replayed_refs=replayed_refs,
                    )
                    settled_items.update((item.decision_id, item) for item in items)
                    record = record.model_copy(update={
                        "items": [settled_items[did] for did in targets if did in settled_items],
                    })

            record = record.model_copy(update=dict(
                stage="publication", usage=runtime.usage,
                effective_config=record.effective_config.model_copy(update={"roles": runtime.effective_roles}),
            ))
            if uses_episodes or (initial.snapshot.episodes and audit.sources):
                failed_ids = {item.decision_id for item in record.items if item.status == "failed"}
                corrections = {
                    ref for item in audit.record.withdrawals if isinstance(item, WorkflowWithdrawal)
                    for ref in item.evidence_refs
                }
                if joint_history:
                    corrections.update(
                        ref for decision in result.decisions if decision.decision_id in audit.sources
                        for ref in decision.evidence_refs
                    )
                working = remember_episodes(
                    working, batch, result.decisions, targets, run_id=run_id,
                    withdrawn_skill_ids={targets[key] for key in audit.sources},
                    correction_refs=corrections, joint_history=joint_history,
                    secrets=runtime.secrets, completed=not failed_ids, failed_decision_ids=failed_ids,
                )
                record = record.model_copy(update={
                    "episodes_changed": working.snapshot.episodes != initial.snapshot.episodes,
                })
            if working != initial:
                writing_archive = True
                archive.write_run(record.model_copy(update=dict(published=None, final_snapshot_id=None)))
                writing_archive = False
                publication_started = True
                published = await writer.publish(working, run_id=run_id)
                record = record.model_copy(update=dict(published=True, final_snapshot_id=published.snapshot.snapshot_id))

            record = record.model_copy(update=dict(
                status="completed_with_errors" if record.failed_count else "completed", finished_at=timestamp(),
            ))
            writing_archive = True
            archive.write_run(record)
            writing_archive = False
            await asyncio.sleep(0)
            return record
        except (Exception, asyncio.CancelledError) as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            published, final_id = False, record.initial_snapshot_id
            archive_error = None
            failure = None
            message = redact(str(exc) or type(exc).__name__, runtime.secrets)
            if isinstance(exc, CallArchiveError):
                archive_error = exc.archive_message
                failure = exc.failure or RunFailure(
                    kind="archive_error", message=message, stage=record.stage, call_id=exc.call_id,
                )
                call = exc.call_record
                if call.action == "decide" and call.status == "succeeded":
                    if config.decision_mode == "workflow":
                        result = workflow_decision_set(
                            WorkflowDecisionOutput.model_validate(call.result), batch, initial,
                            call.call_id, attempts=call.attempts,
                        )
                    else:
                        payload, recall_mode, inspected_ids, retrieved = build_decision_payload(
                            batch, initial, mode=config.decision_mode,
                        )
                        result = decision_set(
                            DecisionOutput.model_validate(call.result), initial, call.call_id,
                            recall_mode, inspected_ids, retrieved, batch, episodes=payload.get("episodes"),
                        )
                    record = _record_decision(record, result)
            elif isinstance(exc, ModelCallError):
                failure = exc.failure
            elif writing_archive:
                archive_error = message

            if publication_started:
                published, final_id = None, None
                try:
                    current = read_library(config, library_id=library_id).snapshot
                except DataError as lookup_error:
                    exc.add_note(f"Could not verify publication: {redact(str(lookup_error), runtime.secrets)}")
                else:
                    if current.snapshot_id == record.initial_snapshot_id:
                        published, final_id = False, current.snapshot_id
                    elif current.source_run_id == run_id:
                        published, final_id = True, current.snapshot_id

            if failure is None:
                cancelled_call = next(
                    (call.error for call in runtime.call_records.values() if call.status == "cancelled"), None,
                ) if cancelled else None
                failure = cancelled_call or RunFailure(
                    kind="cancelled" if cancelled else "archive_error" if writing_archive else "run_error",
                    message=message, stage=record.stage,
                )

            record = record.model_copy(update=dict(
                status="cancelled" if cancelled else "failed", finished_at=timestamp(), error=failure,
                published=published, final_snapshot_id=final_id, usage=runtime.usage,
                decision_call_id="decide" if "decide" in runtime.call_records else record.decision_call_id,
                effective_config=record.effective_config.model_copy(update={
                    "roles": {"learner": learner, **runtime.effective_roles},
                }),
            ))
            try:
                archive.write_run(record)
            except Exception as save_exc:
                save_error = redact(str(save_exc) or type(save_exc).__name__, runtime.secrets)
                archive_error = f"{archive_error}; could not save run.json: {save_error}" if archive_error else save_error

            details = LearnErrorDetails(
                run_id=record.run_id, run_dir=record.run_dir, library_id=record.library_id,
                batch_id=record.batch_id, stage=record.stage, initial_snapshot_id=record.initial_snapshot_id,
                final_snapshot_id=record.final_snapshot_id, published=record.published, usage=record.usage,
                recognized_requirements=record.recognized_requirements, decisions=record.decisions, items=record.items,
                error=failure, archive_error=archive_error,
            )
            if cancelled:
                raise LearningCancelledError(details) from exc
            raise LearningRunError(details) from exc
