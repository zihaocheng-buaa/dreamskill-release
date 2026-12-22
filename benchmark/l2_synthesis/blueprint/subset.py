import re
from collections import deque
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from eval.dataset import load_selected_dataset

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.common import user_id_for

from .verify_evidence import independent_sources


def _smallest_closure(sid, dependencies, target):
    pending = deque([frozenset([sid])])
    seen = set(pending)
    while pending:
        chosen = pending.popleft()
        missing = next((group for key in dependencies if key in chosen
                        for group in dependencies[key] if chosen.isdisjoint(group)), None)
        if missing is None:
            return chosen
        if len(chosen) < target:
            for source in missing:
                expanded = chosen | {source}
                if expanded not in seen:
                    seen.add(expanded)
                    pending.append(expanded)


def _dependencies(bundle, evidence, target, *, alternatives):
    dependencies, terminal_closures = {}, {}
    for session in bundle.public.all_sessions():
        sid = session.session_id
        groups = []
        for item in bundle.rubrics[sid].rubric_items:
            if item.category != "personalization":
                continue
            refs = item.source_session_ids
            if evidence is None:
                groups.extend([ref] for ref in refs if ref != sid)
            elif session.phase == "learning":
                if refs and refs != [sid]:
                    groups.append(refs)
            else:
                audited = evidence.get(item.item_id.removeprefix("P_"))
                if not (isinstance(audited, list) and all(isinstance(ref, str) for ref in audited)
                        and len(set(audited)) == len(audited) >= 2 and set(audited) <= set(refs)):
                    break
                if alternatives:
                    groups.extend(([audited[0]], audited[1:]))
                else:
                    groups.extend([ref] for ref in audited)
        else:
            dependencies[sid] = groups
            if session.phase == "terminal":
                if need := _smallest_closure(sid, dependencies, target):
                    terminal_closures[sid] = need
    return dependencies, terminal_closures


def _plan(bundles, target, dataset_dir, *, project, minimal_evidence):
    plans = {0: []}
    for bundle in bundles:
        evidence = None
        if project:
            uid = bundle.user_id
            if minimal_evidence is not None:
                require(isinstance(minimal_evidence, dict), "minimal_evidence must map users to audited evidence")
                evidence = minimal_evidence.get(uid, {})
            else:
                pid = uid[1:] if re.fullmatch(r"p[0-9]+", uid) else uid
                path = dataset_dir.parent / "personas" / pid / "blueprint.json"
                if not path.is_file():
                    continue
                blueprint = read_json(path)
                require(user_id_for(blueprint["pid"]) == uid, f"{uid}: mismatched blueprint")
                evidence = independent_sources(blueprint)
            require(isinstance(evidence, dict), f"{uid}: expected audited evidence by dimension")
        dependencies, terminals = _dependencies(bundle, evidence, target, alternatives=project and minimal_evidence is None)
        if not terminals:
            continue
        smallest = min(map(len, terminals.values()))
        for total, plan in list(plans.items()):
            for size in range(smallest, min(len(dependencies), target - total) + 1):
                plans.setdefault(total + size, [*plan, (bundle, dependencies, terminals, size)])
        if target in plans:
            return plans[target]
    return None


def export_self_contained_l2_subset(dataset_dir: Path, out_dir: Path, *, target_sessions: int = 5,
                                    seed: int = 20261209, minimal_evidence=None):
    require(type(target_sessions) is int and target_sessions > 0, "target_sessions must be a positive integer")
    require(not out_dir.exists() or out_dir.is_dir() and not any(out_dir.iterdir()), "output directory must be new or empty")
    rng = Random(seed)
    bundles = load_selected_dataset(dataset_dir, level=2)
    rng.shuffle(bundles)
    for project in (False, True):
        plan = _plan(bundles, target_sessions, dataset_dir, project=project, minimal_evidence=minimal_evidence)
        if plan:
            break
    require(plan, f"no source-closed {target_sessions}-session slice fits a terminal's minimal anti-confounded evidence group")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        staging = Path(tmp) / "dataset"
        for bundle, dependencies, terminals, size in plan:
            chosen = set(rng.choice([need for need in terminals.values() if len(need) <= size]))
            while len(chosen) < size:
                choices = [sid for sid, groups in dependencies.items() if sid not in chosen
                           and all(not chosen.isdisjoint(group) for group in groups)]
                chosen.add(rng.choice(choices))
            public = bundle.public.model_dump(mode="json")
            public["level"] = 2
            for phase in ("learning_sessions", "terminal_sessions"):
                public[phase] = [s for s in public[phase] if s["session_id"] in chosen]
            uid = bundle.user_id
            write_json(staging / "public" / f"{uid}.json", public)
            for field, models in (("user_cards", bundle.user_cards), ("rubrics", bundle.rubrics)):
                entries = [models[sid].model_dump(mode="json") for sid in dependencies if sid in chosen]
                if project and field == "rubrics":
                    for entry in entries:
                        for item in entry["rubric_items"]:
                            item["source_session_ids"] = [ref for ref in item["source_session_ids"] if ref in chosen]
                write_json(staging / "private" / field / f"{uid}.json", {"user_id": uid, "level": 2, field: entries})
        load_selected_dataset(staging, level=2)
        staging.replace(out_dir)
    return out_dir
