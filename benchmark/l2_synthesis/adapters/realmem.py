"""Import same-person project histories from RealMemBench without benchmark questions."""

import argparse
from collections import Counter
from pathlib import Path

from benchmark.data import read_json, require
from benchmark.l1_synthesis.source import is_usable_utterance

from ..unified_source import SourceEpisode, SourceMessage, UnifiedSourceUser, save_unified_user


TEXT_PROJECTS = {
    "Academic_Writing", "Career_Development", "Code_Architecture_Design", "Knowledge_Learning",
    "Literary_Creation", "Project_Management", "Travel_Planning",
}


def _history(session):
    messages = []
    for turn in session["dialogue_turns"]:
        if turn["query_id"] is not None:
            break
        require(type(turn["is_query"]) is bool, "invalid RealMemBench query flag")
        if turn["is_query"]:
            break
        messages.append(SourceMessage(role=turn["speaker"].lower(), content=turn["content"]))
    return messages


def _projects(path):
    data = read_json(path)
    name = data["_metadata"]["person_name"]
    require(path.name == f"{name}_dialogues_256k.json", f"{path}: mismatched person name")
    episodes = []
    for session in data["dialogues"]:
        project, task = session["session_identifier"].split(":", 1)
        if project == "Enhanced":
            continue
        domain, _, index = project.rpartition("_")
        if domain not in TEXT_PROJECTS:
            continue
        require(index.isdecimal() and task, f"{path}: invalid project or session ID")
        messages = _history(session)
        if messages:
            episodes.append(SourceEpisode(ref=f"{domain}__{index}:{task}", domain_hint=project, messages=messages))
    return name, episodes


def build_users(directory: Path) -> list[UnifiedSourceUser]:
    files = sorted(directory.glob("*_dialogues_256k.json"))
    require(files, f"{directory}: no RealMemBench dialogue files")
    histories = [_projects(path) for path in files]
    travel_owners = Counter(project for _, episodes in histories
                            for project in {e.domain_hint for e in episodes if e.domain_hint.startswith("Travel_Planning_")})
    users = []
    for name, episodes in histories:
        counts = Counter(e.domain_hint for e in episodes)
        retained = [e for e in episodes if counts[e.domain_hint] >= 2 and travel_owners[e.domain_hint] <= 1]
        domains = sorted({e.ref.split("__")[0] for e in retained})
        require(len(domains) >= 2, f"{name}: insufficient recurring domains")
        voices = {}
        for episode in retained:
            first = next(m.content for m in episode.messages if m.role == "user")
            if is_usable_utterance(first):
                voices.setdefault(" ".join(first.split()).casefold(), first)
        users.append(UnifiedSourceUser(
            schema_version="unified-source-v1", user_id=f"rmb_{name}", primary_domain="multi_project",
            source_datasets=["RealMemBench"], episodes=retained, utterance_pool=list(voices.values()),
            profile={"context": "Recurring projects in " + ", ".join(d.replace("_", " ").lower() for d in domains)},
        ))
    return users


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for user in build_users(args.raw_dir):
        save_unified_user(user, args.output_dir / f"{user.user_id}.json")
        print(user.user_id, len(user.episodes), user.profile["context"])


if __name__ == "__main__":
    main()
