"""Stage 1: Whole-batch decision analysis over validated text conversations and active skills."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal
import uuid

from dreamskill.config import JOINT_HISTORY_MODES, DataError, DecisionMode
from dreamskill.contracts.conversation import LearningBatch, TextConversation
from dreamskill.contracts.decision import (
    AdditionsOnly,
    DecisionOutput,
    PreferenceOutput,
    RecognizedRequirement,
    WorkflowDecisionOutput,
    evidence_labels,
    evidence_session_ids,
    session_reference_ids,
    skills_by_name,
    user_references,
    validate_decisions,
)
from dreamskill.contracts.library import LibraryState, RankedSkill, SkillVersion
from dreamskill.contracts.runs import CallAttempt
from dreamskill.contracts.types import Ablation, DecisionRecord, DecisionSet
from dreamskill.direct import DirectOutput, DirectSet
from dreamskill.episodes import recall_episodes, turn_digest
from dreamskill.presentation import format_material
from dreamskill.prompts.ablation import CREATE_ONLY, DIRECT_GENERATION
from dreamskill.prompts.decision import (
    DECISION_PROMPT, JOINT_HISTORY_COMPARE, JOINT_HISTORY_NOTES, ORGANIZATION_PROMPT, PREFERENCE_PROMPT, WORKFLOW_PROMPT,
)
from dreamskill.retrieval import (
    DECISION_FULL_LIBRARY_LIMIT,
    DECISION_PRECALL_TOP_K,
    rank_skills_with_scores,
)
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from dreamskill.selection import selection_payload
from dreamskill.timeline import public_sessions
from dreamskill.workflow import group_workflows, missing_bodies, skill_bodies, validate_workflows

ConversationInput = TextConversation | Mapping[str, Any]
DecisionReview = tuple[dict[str, Any], Literal["full_library", "catalog_plus_bm25_top10"], list[str], list[RankedSkill]]


def decision_user_query(batch: LearningBatch) -> str:
    """Retrieve relevant skill bodies from the user's requests and feedback."""
    messages = [
        message.content
        for session in batch.sessions
        for message in session.messages
        if message.role == "user"
    ]
    messages.extend(item.content for item in batch.feedback or [])
    return "\n".join(messages)


def select_skills_for_review(
    query: str,
    skills: Sequence[SkillVersion],
    *,
    full_limit: int = DECISION_FULL_LIBRARY_LIMIT,
    top_k: int = DECISION_PRECALL_TOP_K,
) -> tuple[Literal["full_library", "catalog_plus_bm25_top10"], list[SkillVersion], list[RankedSkill]]:
    """Apply the 20/Top-10 review policy using the shared BM25 retrieval module.

    When len(skills) <= 20, inspect all skill bodies in source order.
    When len(skills) > 20, rank over (name + description + content) via shared BM25
    and return the Top-10 skills alongside their RankedSkill scores.
    """
    if len(skills) <= full_limit:
        return "full_library", list(skills), []

    top_skills, ranked = rank_skills_with_scores(query, skills, limit=top_k)
    return "catalog_plus_bm25_top10", top_skills, ranked


def session_payload(
    batch: LearningBatch, *, evidence_refs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Expose complete public sessions, keeping the same references when filtering by evidence."""
    references = session_reference_ids(batch)
    session_ids = (
        {session.session_id for session in batch.sessions}
        if evidence_refs is None else evidence_session_ids(references, evidence_refs)
    )
    included = [session for session in batch.sessions if session.session_id in session_ids]
    sessions = []
    for session in included:
        messages = []
        for message in session.messages:
            visible = message.model_dump(mode="json", include={"role", "content"})
            visible["message_id"] = references[session.session_id, message.role, message.message_id]
            if message.role == "assistant":
                visible["selected_skills"] = (
                    None if message.selected_skills is None else [skill.name for skill in message.selected_skills]
                )
            messages.append(visible)
        sessions.append({"session_id": session.session_id, "messages": messages})

    payload: dict[str, Any] = {"sessions": sessions}
    if batch.feedback is not None:
        feedback = [
            {
                "session_id": item.session_id,
                "feedback_id": references[item.session_id, "feedback", item.feedback_id],
                "content": item.content,
            }
            for item in batch.feedback if item.session_id in session_ids
        ]
        if feedback or evidence_refs is None or any(s.raw_record.get("feedback") is not None for s in included):
            payload["feedback"] = feedback
    if batch.task_results is not None:
        results = [
            item.model_dump(mode="json") for item in batch.task_results if item.session_id in session_ids
        ]
        if results or evidence_refs is None or any(s.raw_record.get("task_results") is not None for s in included):
            payload["task_results"] = results
    return payload


def _review_skills(batch: LearningBatch, library: LibraryState, query: str):
    skills_by_name(library)
    recall_mode, inspected_skills, retrieved_skills = select_skills_for_review(query, library.skills)
    if recall_mode == "catalog_plus_bm25_top10":
        selected = {
            skill.skill_id
            for session in batch.sessions
            for message in session.messages
            for skill in message.selected_skills or []
        }
        selected.difference_update(skill.skill_id for skill in inspected_skills)
        inspected_skills.extend(skill for skill in library.skills if skill.skill_id in selected)
    return recall_mode, inspected_skills, retrieved_skills


def build_decision_payload(
    batch: LearningBatch, library: LibraryState, *, mode: DecisionMode = "joint",
) -> DecisionReview:
    """Inspect current guidance and history for retrieved and explicitly selected skills."""
    recall_mode, inspected_skills, retrieved_skills = _review_skills(batch, library, decision_user_query(batch))
    payload = session_payload(batch)
    labels = {ref: label for label, ref in evidence_labels(batch).items()}
    for session in payload["sessions"]:
        for message in session["messages"]:
            if message["role"] == "user":
                message["message_id"] = labels[message["message_id"]]
    for item in payload.get("feedback", []):
        item["feedback_id"] = labels[item["feedback_id"]]
    if recall_mode == "catalog_plus_bm25_top10":
        payload["skill_catalog"] = [
            skill.model_dump(mode="json", include={"name", "description"})
            for skill in library.skills
        ]
    payload["skills"] = [
        {
            **skill.model_dump(mode="json", include={"name", "description", "content"}),
            "history": [
                entry.model_dump(mode="json", include={"reason", "evidence_refs"})
                for entry in library.snapshot.history.get(skill.skill_id, [])
            ],
        }
        for skill in inspected_skills
    ]
    user_evidence = {
        message["message_id"]: message["content"]
        for session in payload["sessions"]
        for message in session["messages"]
        if message["role"] == "user"
    }
    user_evidence.update((item["feedback_id"], item["content"]) for item in payload.get("feedback", []))
    payload["user_evidence"] = user_evidence
    if mode in JOINT_HISTORY_MODES and (episodes := recall_episodes(batch, library)):
        payload["episodes"] = episodes
    return payload, recall_mode, [skill.skill_id for skill in inspected_skills], retrieved_skills


def build_workflow_payload(batch: LearningBatch, library: LibraryState) -> DecisionReview:
    """Show current events once, alongside relevant public episodes and the effective skill versions."""
    episodes = recall_episodes(batch, library)
    query = "\n".join([decision_user_query(batch), *episodes.values()])
    mode, inspected, ranked = _review_skills(batch, library, query)
    catalog = selection_payload([], library.skills)["skill_catalog"]
    sessions = public_sessions(batch)
    labels = {ref: label for label, ref in evidence_labels(batch).items()}
    for session in sessions:
        for event in session["events"]:
            if event["role"] in {"user", "feedback"}:
                event["ref"] = labels[event["ref"]]
    payload = {
        "sessions": sessions,
        "episodes": episodes,
        "skill_catalog": [
            {"skill_id": skill.skill_id, "version": skill.version, **entry}
            for skill, entry in zip(library.skills, catalog, strict=True)
        ],
        "skills": skill_bodies(inspected, library),
    }
    return payload, mode, [skill.skill_id for skill in inspected], ranked


def workflow_decision_set(
    output: WorkflowDecisionOutput, batch: LearningBatch, library: LibraryState, call_id: str, *,
    review: DecisionReview | None = None, attempts: Sequence[CallAttempt] = (),
) -> DecisionSet:
    """Use the delivered review, or reconstruct it after the call archive failed."""
    payload, mode, inspected, retrieved = review or build_workflow_payload(batch, library)
    for attempt in attempts[:-1]:
        if attempt.parsed_output is not None:
            previous = WorkflowDecisionOutput.model_validate(attempt.parsed_output)
            inspected.extend(skill.skill_id for skill in missing_bodies(previous, library, inspected))
    labels = evidence_labels(batch)
    restored = output.model_copy(deep=True)
    for flow in restored.decisions:
        for step in flow.guidance:
            step.evidence_refs[:] = [labels[ref] for ref in step.evidence_refs]
    decisions, recognized = group_workflows(restored, batch, library)
    return DecisionSet(
        call_id=call_id, recall_mode=mode, inspected_skill_ids=inspected, retrieved_skills=retrieved,
        episodes=payload["episodes"], recognized_requirements=recognized, decisions=decisions,
    )


def build_decision_messages(
    payload: Mapping[str, Any], *, prompt: str = DECISION_PROMPT,
) -> tuple[ChatMessage, ChatMessage]:
    return (
        ChatMessage(role="system", content=prompt),
        ChatMessage(role="user", content=format_material(payload)),
    )


async def recognize_preferences(
    batch: LearningBatch, initial: LibraryState, payload: Mapping[str, Any],
    model: ModelRuntime, *, call_id: str, deadline: float | None,
) -> PreferenceOutput:
    """Isolate the user's choices before exposing the library for topic matching."""
    selected = {
        (skill.skill_id, skill.version, skill.name)
        for session in batch.sessions
        for message in session.messages
        for skill in message.selected_skills or []
    }
    active = {
        skill.name for skill in initial.skills
        if (skill.skill_id, skill.version, skill.name) in selected
    }
    context = {key: payload[key] for key in ("sessions", "feedback", "task_results") if key in payload}
    context["skills"] = [skill for skill in payload["skills"] if skill["name"] in active]
    context["user_evidence"] = payload["user_evidence"]

    def validate(output: PreferenceOutput) -> None:
        for item in output.preferences:
            if len(set(item.evidence_refs)) != len(item.evidence_refs):
                raise DataError("cite each user evidence ID only once per preference")
            for ref in item.evidence_refs:
                if ref not in context["user_evidence"]:
                    raise DataError(f"invalid preference reference {ref!r}. Use {list(context['user_evidence'])!r}")

    return await model.structured(
        "learner", build_decision_messages(context, prompt=PREFERENCE_PROMPT), PreferenceOutput,
        validate=validate, deadline=deadline,
        call=CallSpec(call_id=call_id, kind="learn", stage="decision", action="recognize_preferences"),
    )


async def decide(
    batch: LearningBatch,
    initial: LibraryState,
    model: ModelRuntime,
    *,
    call_id: str | None = None,
    mode: DecisionMode = "joint",
    ablation: Ablation | None = None,
    deadline: float | None = None,
) -> DecisionSet:
    """Decide for the whole batch, optionally recognizing preferences in a separate call."""
    variant = ablation.variant if ablation else None
    resolved_call_id = call_id or f"call-decide-{uuid.uuid4().hex[:12]}"

    if mode == "workflow":
        review = build_workflow_payload(batch, initial)
        payload, _, inspected, _ = review
        changes = await model.structured(
            "learner", build_decision_messages(payload, prompt=WORKFLOW_PROMPT), WorkflowDecisionOutput,
            validate=lambda output: validate_workflows(output, initial, payload, inspected),
            call=CallSpec(call_id=resolved_call_id, kind="learn", stage="decision", action="decide"),
            deadline=deadline,
        )
        return workflow_decision_set(changes, batch, initial, resolved_call_id, review=review)

    payload, recall_mode, inspected_skill_ids, retrieved_skills = build_decision_payload(
        batch, initial, mode=mode,
    )
    episodes = payload.get("episodes", {})
    if mode == "split":
        observations = await recognize_preferences(
            batch, initial, payload, model, call_id=f"preferences-{resolved_call_id}", deadline=deadline,
        )
        organization = observations.model_dump(mode="json")
        organization["skills"] = payload["skills"]
        if "skill_catalog" in payload:
            organization["skill_catalog"] = payload["skill_catalog"]
        messages = build_decision_messages(organization, prompt=ORGANIZATION_PROMPT)
        allowed_refs = {ref for item in observations.preferences for ref in item.evidence_refs}
    else:
        prompt = {"create_only": CREATE_ONLY, "direct": DIRECT_GENERATION}.get(variant, DECISION_PROMPT)
        if episodes:
            prompt += JOINT_HISTORY_NOTES
            if mode == "joint_history_compare":
                prompt += JOINT_HISTORY_COMPARE
        messages = build_decision_messages(payload, prompt=prompt)

    withdrawn_refs = set()
    if mode in JOINT_HISTORY_MODES:
        prior = {item.source_id: item for item in initial.snapshot.episodes if None in item.turns}
        if prior:
            grouped = defaultdict(list)
            for (sid, role, raw), ref in session_reference_ids(batch).items():
                if role in {"user", "feedback"}:
                    grouped[sid].append((role, raw, ref))
            for session in batch.sessions:
                episode = prior.get(session.source.source_id)
                if episode is None:
                    continue
                digests = episode.turn_digests or [None] * len(episode.turns)
                removed = {key for key, turn in zip(digests, episode.turns, strict=True) if turn is None}
                for index, (role, raw, ref) in enumerate(grouped[session.session_id]):
                    keys = {turn_digest(role, raw), turn_digest("", raw), turn_digest("", ref)}
                    if (not removed.isdisjoint(keys) or (
                        index < len(digests) and digests[index] is None and episode.turns[index] is None
                    )):
                        withdrawn_refs.add(ref)

    labels = evidence_labels(batch)

    def validate_output(output: DecisionOutput) -> None:
        for decision in output.decisions:
            for ref in decision.evidence_refs:
                if ref not in labels and ref not in episodes and not (
                    ref.startswith("withdraw:") and ref.removeprefix("withdraw:") in episodes
                ):
                    raise DataError(f"evidence must cite a user message or feedback item: {ref!r}. "
                                    f"Current IDs: {list(labels)!r}. Earlier interactions: {list(episodes)!r}")
                if labels.get(ref) in withdrawn_refs:
                    raise DataError(f"this source was withdrawn, omit its evidence: {ref}")
                if mode == "split" and ref not in allowed_refs:
                    raise DataError(f"decision must cite an ID in the supplied preferences: {ref}")
        validate_decisions(_restore_evidence(output, labels), batch, initial, episodes=episodes)

    if variant == "direct":
        updates = await model.structured(
            "learner", messages, DirectOutput,
            validate=lambda value: validate_output(value.as_decisions(initial)),
            call=CallSpec(call_id=resolved_call_id, kind="learn", stage="drafting", action="draft"),
            deadline=deadline,
        )
        result = decision_set(
            updates.as_decisions(initial), initial, resolved_call_id, recall_mode,
            inspected_skill_ids, retrieved_skills, batch, episodes=episodes,
        )
        return DirectSet(**result.model_dump(), drafts={
            decision.decision_id: update.draft
            for decision, update in zip(result.decisions, updates.updates, strict=True) if update.draft is not None
        })

    output = await model.structured(
        "learner",
        messages,
        AdditionsOnly if variant == "create_only" else DecisionOutput,
        validate=validate_output,
        call=CallSpec(
            call_id=resolved_call_id,
            kind="learn",
            stage="decision",
            action="decide",
        ),
        deadline=deadline,
    )

    return decision_set(
        output, initial, resolved_call_id, recall_mode, inspected_skill_ids, retrieved_skills, batch, episodes=episodes,
    )


def _restore_evidence(output: DecisionOutput, labels: dict[str, str]) -> DecisionOutput:
    restored = output.model_copy(deep=True)
    for item in restored.decisions:
        item.evidence_refs[:] = [labels.get(ref, ref) for ref in item.evidence_refs]
    return restored


def decision_set(
    output: DecisionOutput,
    initial: LibraryState,
    call_id: str,
    recall_mode: Literal["full_library", "catalog_plus_bm25_top10"],
    inspected_skill_ids: list[str],
    retrieved_skills: list[RankedSkill],
    batch: LearningBatch,
    *, episodes: dict[str, str] | None = None,
) -> DecisionSet:
    targets = skills_by_name(initial)
    output = _restore_evidence(output, evidence_labels(batch))
    references = user_references(batch)
    records = []
    recognized = []
    for index, decision in enumerate(output.decisions):
        target = targets[decision.name] if decision.name is not None and decision.operation != "create" else None
        evidence = [ref for ref in decision.evidence_refs if ref in references]
        context = [ref for ref in decision.evidence_refs if ref not in references]
        records.append(DecisionRecord(
            **decision.model_dump(mode="python", exclude={"evidence_refs"}),
            evidence_refs=evidence, episode_refs=context,
            decision_id=f"d{index}",
            target_skill_id=target.skill_id if target else None,
            target_skill_version=target.version if target else None,
        ))
        for requirement in decision.requirements:
            recognized.append(RecognizedRequirement(
                text=requirement,
                scope=decision.name,
                evidence_refs=[references[ref] for ref in evidence],
                context_refs=context,
            ))
    return DecisionSet(
        call_id=call_id,
        recall_mode=recall_mode,
        inspected_skill_ids=inspected_skill_ids,
        retrieved_skills=retrieved_skills,
        episodes=episodes or {},
        recognized_requirements=recognized,
        decisions=records,
    )
