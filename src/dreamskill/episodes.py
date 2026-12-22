"""Recall prior public feedback only from the current personal learning snapshot."""

from collections import defaultdict
from collections.abc import Sequence
from hashlib import sha256
import json

from dreamskill.contracts.conversation import LearningBatch
from dreamskill.contracts.decision import session_reference_ids
from dreamskill.contracts.library import EpisodeTurn, LearningEpisode, LibraryState
from dreamskill.contracts.types import DecisionRecord
from dreamskill.presentation import fields
from dreamskill.retrieval import bm25_text_scores, retrieval_terms
from dreamskill.storage.runs import redact
from dreamskill.timeline import public_sessions

HISTORY_CHAR_BUDGET = 6000
TURN_CHAR_BUDGET = 1500


def turn_digest(role: str, source_ref: str) -> str:
    """Identify a turn across batches without retaining its words or a readable ID after withdrawal."""
    return sha256(f"{role}\0{source_ref}".encode()).hexdigest()


def _turn_ref(session: int, turn: int, reserved: set[str]) -> str:
    ref = f"E{session}.{turn}"
    while ref in reserved or f"withdraw:{ref}" in reserved:
        ref = "_" + ref
    return ref


def recall_episodes(
    batch: LearningBatch, library: LibraryState, *, char_budget: int = HISTORY_CHAR_BUDGET,
) -> dict[str, str]:
    """Rank excerpts by the task, user feedback and workflow, then restore chronological order."""
    if not library.snapshot.episodes:
        return {}
    events = [event for session in public_sessions(batch) for event in session["events"]]
    reserved = {event["ref"] for event in events if "ref" in event}
    query = [event["content"] for event in events if event["role"] in {"user", "feedback"}]
    query.extend(skill["name"] for event in events for skill in event.get("selected_skills") or [])
    current = {session.source.source_id for session in batch.sessions}
    excerpts = {}
    documents = []
    linked = {}
    requests = {}
    terms_by_session = []
    workflow_terms = set()
    for i, session in enumerate(library.snapshot.episodes, 1):
        if session.source_id in current:
            continue
        refs = {
            turn.evidence_ref: _turn_ref(i, j, reserved)
            for j, turn in enumerate(session.turns, 1) if turn is not None
        }
        terms = set()
        uncited = []
        last_in_workflow = {}
        for turn in session.turns:
            if turn is None:
                for earlier in uncited:
                    linked[earlier].clear()
                uncited.clear()
                continue
            ref = refs[turn.evidence_ref]
            excerpts[ref] = turn.excerpt
            documents.append("\n".join([*turn.workflows, turn.excerpt]))
            workflow_terms.update(retrieval_terms("\n".join(turn.workflows)))
            terms.update(retrieval_terms(documents[-1]))
            requests[ref] = _turn_ref(i, 1, reserved)
            linked[ref] = {ref}
            linked[ref].update(refs[key] for key in turn.related_evidence if key in refs)
            if turn.workflows:
                for workflow in turn.workflows:
                    if workflow in last_in_workflow:
                        linked[last_in_workflow[workflow]].add(ref)
                    last_in_workflow[workflow] = ref
                for earlier in uncited:
                    linked[earlier].add(ref)
                uncited.clear()
            else:
                uncited.append(ref)
        if terms:
            terms_by_session.append(terms)

    if not excerpts:
        return {}
    query_terms = set(retrieval_terms("\n".join(query)))
    shared = set.intersection(*terms_by_session) - workflow_terms
    informative = query_terms.intersection(set.union(*terms_by_session)) - shared if len(terms_by_session) > 1 else set()
    scores = bm25_text_scores(" ".join(sorted(informative or query_terms)), documents)
    ranked = sorted(zip(scores, excerpts, strict=True), key=lambda pair: pair[0], reverse=True)
    selected = set()
    for score, ref in ranked:
        if score <= 0:
            break
        if not linked[ref]:
            continue
        request = linked.get(requests[ref], set())
        for bundle in (linked[ref] | request, linked[ref]):
            pending = bundle - selected
            include = set()
            while pending:
                key = pending.pop()
                include.add(key)
                pending.update(linked[key] - selected - include)
            cost = sum(len(json.dumps({key: excerpts[key]}, ensure_ascii=False, indent=2)) for key in include)
            if cost <= char_budget:
                selected.update(include)
                char_budget -= cost
                break
    return {key: text for key, text in excerpts.items() if key in selected}


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = (limit - 3) // 2
    return text[:half] + " … " + text[-half:]


def remember_episodes(
    working: LibraryState, batch: LearningBatch, decisions: Sequence[DecisionRecord],
    targets: dict[str, str | None], *, run_id: str, withdrawn_skill_ids: set[str],
    correction_refs: set[str], secrets: tuple[str, ...], completed: bool, joint_history: bool = False,
    failed_decision_ids: set[str] | None = None,
) -> LibraryState:
    """Update the working snapshot at settlement, before its single atomic publication."""
    sessions = public_sessions(batch)
    reserved = {event["ref"] for session in sessions for event in session["events"] if "ref" in event}
    snapshot = working.snapshot
    prior = {
        _turn_ref(i, j, reserved): turn
        for i, session in enumerate(snapshot.episodes, 1)
        for j, turn in enumerate(session.turns, 1) if turn is not None
    }
    withdrawn = set()
    corrections = set(correction_refs)
    labels = defaultdict(dict)
    related = defaultdict(set)
    links = defaultdict(set)
    for decision in decisions:
        target = targets[decision.decision_id]
        citations = [
            (flow.workflow, step.evidence_refs, step.context_refs)
            for flow in decision.workflows for step in flow.guidance
        ]
        if joint_history:
            citations.append((decision.name, decision.evidence_refs, decision.episode_refs))
        for topic, evidence, context in citations:
            invalid = {ref.removeprefix("withdraw:") for ref in context
                       if ref.startswith("withdraw:") and ref.removeprefix("withdraw:") in prior}
            if invalid:
                withdrawn.update(invalid)
                corrections.update(evidence)
            if (joint_history and not completed
                    and (not failed_decision_ids or decision.decision_id in failed_decision_ids)):
                continue
            for ref in evidence:
                if topic is not None:
                    labels[ref][redact(topic, secrets)] = None
                related[ref].update(evidence)
            if target in snapshot.skills:
                for ref in evidence + context:
                    links[ref].add(target)

    narrowed = {sid for ref in withdrawn for sid in prior[ref].skill_ids}
    affected = withdrawn_skill_ids - (narrowed & snapshot.skills.keys())
    removed = defaultdict(set)
    invalidated = set()
    episodes = []
    for i, session in enumerate(snapshot.episodes, 1):
        turns = []
        digests = session.turn_digests
        for j, turn in enumerate(session.turns, 1):
            ref = _turn_ref(i, j, reserved)
            if turn is not None and turns and turns[-1] is None:
                if turn.context_length:
                    turn = turn.model_copy(update={"excerpt": turn.excerpt[turn.context_length:], "context_length": 0})
                elif turn.context_length is None and not turn.workflows and not turn.skill_ids:
                    withdrawn.add(ref)
            if turn is not None and (ref in withdrawn or affected.intersection(turn.skill_ids)):
                if joint_history and not digests:
                    digests = [turn_digest("", t.evidence_ref) if t else None for t in session.turns]
                removed[session.run_id].add(turn.evidence_ref)
                invalidated.update((sid, run) for sid, runs in turn.cited_by.items() for run in runs)
                turn = None
            elif turn is not None and ref in links:
                cited_by = dict(turn.cited_by)
                for sid in links[ref]:
                    if any(item.run_id == run_id for item in snapshot.history.get(sid, [])):
                        cited_by[sid] = [*cited_by.get(sid, []), run_id]
                turn = turn.model_copy(update={
                    "skill_ids": sorted(set(turn.skill_ids) | links[ref]), "cited_by": cited_by,
                })
            turns.append(turn)
        episodes.append(session.model_copy(update={"turns": turns, "turn_digests": digests}))

    history = {}
    for sid, entries in snapshot.history.items():
        kept = [entry for entry in entries if (
            entry.run_id == run_id or (
                sid not in affected and (sid, entry.run_id) not in invalidated
                and not removed[entry.run_id].intersection(entry.evidence_refs)
            )
        )]
        if kept:
            history[sid] = kept

    existing = {item.source_id for item in episodes}
    if joint_history or (completed and labels):
        source_keys = {
            ref: turn_digest(role, raw) for (_, role, raw), ref in session_reference_ids(batch).items()
            if role in {"user", "feedback"}
        }
        for session, public in zip(batch.sessions, sessions, strict=True):
            source = session.source.source_id
            events = public["events"]
            if source in existing:
                continue
            refs = [event["ref"] for event in events if event["role"] in {"user", "feedback"}]
            if joint_history:
                if not refs or (not completed and related.keys().isdisjoint(refs)):
                    continue
                for previous, following in zip(refs, refs[1:]):
                    if not labels[following]:
                        related[previous].add(following)
            elif not any(event.get("ref") in labels for event in events):
                continue
            turns = []
            context = []
            for event in events:
                role = event["role"]
                if role == "selection" or (joint_history and role in {"tool_call", "tool_result"}):
                    continue
                if role not in {"user", "feedback"}:
                    if role == "assistant":
                        context.append(f"assistant: {event['content']}")
                    else:
                        action = {key: value for key, value in event.items() if key not in {"role", "ref"}}
                        context.append(f"{role}: " + fields(redact(action, secrets)))
                    continue
                ref = event["ref"]
                words = _excerpt(redact(f"{role}: {event['content']}", secrets), TURN_CHAR_BUDGET)
                activity = "" if ref in corrections else _excerpt(redact("\n".join(context), secrets), TURN_CHAR_BUDGET)
                prefix = f"{activity}\n" if activity else ""
                turns.append(EpisodeTurn(
                    evidence_ref=redact(ref, secrets), excerpt=prefix + words, context_length=len(prefix),
                    workflows=list(labels[ref]), skill_ids=sorted(links[ref]),
                    related_evidence=redact(sorted(related[ref] - {ref}), secrets),
                ))
                context.clear()
            episodes.append(LearningEpisode(
                run_id=run_id, source_id=source, turns=turns,
                turn_digests=[source_keys[ref] for ref in refs],
            ))

    updated = snapshot.model_copy(update={"history": history, "episodes": episodes})
    return working.model_copy(update={"snapshot": updated})
