import random
from collections import Counter
from pathlib import Path

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.b1_domains import domain_prefixes
from benchmark.l1_synthesis.blueprint.common import user_id_for
from benchmark.l1_synthesis.source import is_usable_utterance

from ..unified_source import UnifiedSourceUser, load_unified_user


def blueprint_source(user: UnifiedSourceUser) -> dict:
    pid = user_id_for(user.user_id)
    sessions, materials, voices = {}, {}, []
    for episode in user.episodes:
        turns = [m.content for m in episode.messages if m.role == "user"]
        if not episode.is_noise:
            sessions[episode.ref] = [m.model_dump() for m in episode.messages]
            if episode.materials:
                materials[episode.ref] = list(episode.materials)
        if not episode.is_noise or is_usable_utterance(turns[0]):
            voices.append({"ref": None if episode.is_noise else episode.ref, "text": turns[0]})
    voices.extend({"ref": None, "text": text} for text in user.utterance_pool)
    raw = dict(pid=pid, profile={"summary": dict(user.profile)}, sessions=sessions, raw_session_count=len(sessions),
               materials_by_ref=materials, withdrawn_topics=[], utterance_pool=voices, voice_turn1_only_exclusion=True)
    prefixes = domain_prefixes(sessions)
    if len(prefixes) >= 2:
        raw["required_domain_prefixes"] = sorted(prefixes)
    return raw


def _rich_sample(users, count, exclude, seed):
    pool = sorted(users.keys() - set(exclude))
    require(0 < count <= len(pool), f"requested {count} users, only {len(pool)} eligible")
    random.Random(seed).shuffle(pool)
    domains, recurring, depth = {}, {}, {}
    for uid in pool:
        episodes = [e for e in users[uid].episodes if not e.is_noise]
        domains[uid] = domain_prefixes(e.ref for e in episodes) or {users[uid].primary_domain}
        kinds = Counter(e.domain_hint for e in episodes)
        recurring[uid] = {kind for kind, n in kinds.items() if n >= 2}
        followups = sum(sum(m.role == "user" for m in e.messages) > 1 for e in episodes)
        depth[uid] = (followups, len(episodes))
    selected, covered, seen = [], set(), set()

    def priority(uid):
        followups, sessions = depth[uid]
        return (len(recurring[uid]) >= 4, len(domains[uid] - covered), len(recurring[uid] - seen),
                len(domains[uid]), len(recurring[uid]), followups, sessions)

    while len(selected) < count:
        choice = max(pool, key=priority)
        selected.append(choice)
        covered.update(domains[choice])
        seen.update(recurring[choice])
        pool.remove(choice)
    return selected


def discover_unified_sources(directory: Path, *, sample_rich=None, exclude=(), seed=None) -> dict[str, dict]:
    users = {}
    for path in sorted(directory.glob("*.json")):
        user = load_unified_user(path)
        require(path.stem == user.user_id, f"{path}: filename must match user_id {user.user_id!r}")
        users[user.user_id] = user
    selected = users if sample_rich is None else _rich_sample(users, sample_rich, exclude, seed)
    return {uid: blueprint_source(users[uid]) for uid in selected}
