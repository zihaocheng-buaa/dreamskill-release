"""Hand-authored module inputs. No case consumes a model's output from another stage."""

from pathlib import Path

import yaml

from dreamskill import build_learning_batch
from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.decision import DecisionOutput, validate_decisions
from dreamskill.contracts.library import (
    EpisodeTurn,
    LearningEpisode,
    LibrarySnapshot,
    LibraryState,
    SkillHistoryEntry,
    SkillVersion,
)
from dreamskill.decision import decision_set
from dreamskill.drafting import DraftInput

FIXTURES = Path(__file__).parent / "fixtures" / "module_goldens"


def read_cases(name):
    return yaml.safe_load((FIXTURES / name).read_text(encoding="utf-8"))


def skills(entries):
    return [
        SkillVersion(skill_id=f"s{i}", version="v1", name=s["name"], description=s["description"],
                     content=s["content"].rstrip())
        for i, s in enumerate(entries, start=1)
    ]


def decision_input(case):
    prior = case.get("before", [])
    versions = skills(prior)
    by_name = {s.name: s for s in versions}
    history = {
        by_name[s["name"]].skill_id: [SkillHistoryEntry(run_id="prior", reason=s["source"], evidence_refs=["p1"])]
        for s in prior if "source" in s
    }
    episodes = []
    if "earlier" in case:
        turn = EpisodeTurn(evidence_ref="p1", excerpt=case["earlier"], workflows=[versions[0].name], skill_ids=["s1"])
        episodes.append(LearningEpisode(run_id="prior", source_id="a" * 64, turns=[turn]))
    snapshot = LibrarySnapshot(
        library_id="personal", snapshot_id="initial", parent_snapshot_id=None, source_run_id=None,
        skills={s.skill_id: s.version for s in versions}, history=history, episodes=episodes,
    )
    turns = []
    for row in case["session"]:
        role = "user" if "user" in row else "assistant"
        index = 1 + sum(t["role"] == role for t in turns)
        turn = {"message_id": f"{role[0]}{index}", "role": role, "content": row[role]}
        if "loaded" in row:
            turn["selected_skills"] = [
                by_name[name].model_dump(include={"name", "skill_id", "version"}) for name in row["loaded"]
            ]
        turns.append(turn)
    batch = build_learning_batch({"conversation_id": "session", "messages": turns}, batch_id="golden")
    return batch, LibraryState(snapshot=snapshot, skills=versions)


def generation_input(case):
    batch, library = decision_input(case)
    episodes = {"E1.1": case["earlier"]} if "earlier" in case else {}
    approved = DecisionOutput(decisions=[case["decision"]])
    validate_decisions(approved, batch, library, episodes=episodes)
    record, = decision_set(
        approved, library, "approved", "full_library", list(library.snapshot.skills), [], batch, episodes=episodes,
    ).decisions
    prior = next((s for s in library.skills if s.skill_id == record.target_skill_id), None)
    target = record.target_skill_id or "new"
    return DraftInput(
        training_batch=batch, decision=record, target_skill_id=target, prior_skill=prior,
        history=library.snapshot.history.get(target, []),
        episodes={ref: episodes[ref] for ref in record.context_refs},
    )


def use_messages(case):
    return [
        InputMessage(role=role, content=value)
        for row in [*case.get("context", []), {"user": case["user"]}] for role, value in row.items()
    ]


def response_skills(case, catalog):
    selected = [s for s in catalog if s.name in case["select"]]
    assert len(selected) == len(case["select"])
    return selected
