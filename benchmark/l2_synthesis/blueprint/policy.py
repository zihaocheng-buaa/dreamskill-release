import re
from collections import defaultdict

from benchmark.data import require


def check_public_text(text, dimension_ids):
    private_ids = {name for did in dimension_ids for name in (did, f"P_{did}")}
    leaked = private_ids.intersection(re.findall(r"[A-Za-z0-9_]+", text))
    require(not leaked, f"public text contains private dimension IDs: {sorted(leaked)}")


def material_ancestors(sessions):
    ancestors = {}
    for step, row in enumerate(sessions, 1):
        uses = row.get("uses") if isinstance(row, dict) else None
        require(isinstance(uses, list) and all(type(u) is int and 1 <= u < step for u in uses)
                and len(set(uses)) == len(uses), f"step {step}: uses must list distinct strictly earlier steps")
        ancestors[step] = {step}.union(*(ancestors[u] for u in uses))
    return ancestors


def check_learning_support(sessions, count):
    ancestry = material_ancestors(sessions)
    intros, reuse, bundled, singles = {}, defaultdict(list), set(), set()
    peak = 0
    for step, row in enumerate(sessions, 1):
        active = set()
        for slot in row["dimensions"]:
            idx = slot["index"]
            if slot["state"] == "introduce":
                intros[idx] = step
            elif slot["state"] == "reuse":
                reuse[idx].append(step)
            else:
                continue
            active.add(idx)
        peak = max(peak, len(active))
        if len(active) >= 2:
            bundled.update(active)
        elif count >= 2:
            require(singles.isdisjoint(active), f"step {step}: repeated singleton active set {sorted(active)}")
            singles.update(active)
    for idx, intro in intros.items():
        require(any(ancestry[intro].isdisjoint(ancestry[r]) for r in reuse[idx]),
                f"preference {idx} needs a reuse with material ancestry disjoint from introduction step {intro}")
    if count >= 2:
        require(len(bundled) == count and peak >= (3 if count >= 4 else 2),
                "learning sessions must combine every preference and include a high-density bundle")


def bind_material_sources(learning):
    by_workflow = defaultdict(list)
    for row in learning:
        by_workflow[row["workflow_id"]].append(row)
    for rows in by_workflow.values():
        ancestors = material_ancestors(rows)
        for step, row in enumerate(rows, 1):
            row["uses"] = [rows[n - 1]["session_id"] for n in row["uses"]]
            row["material_ancestors"] = [rows[n - 1]["public_session_id"] for n in sorted(ancestors[step])]


def remap_retained_sources(old, updated, origins, targets):
    positions = {orig: step for step, orig in enumerate(origins, 1) if orig is not None}
    for orig, step in positions.items():
        source, row = old[orig - 1], updated[step - 1]
        require("materials" in row and isinstance(row.get("uses"), list) and all(type(n) is int for n in row["uses"]),
                f"step {step}: include materials and a list of step numbers in uses")
        if (f"learning/{orig}/uses" in targets
                or row["query"] != source["query"] or row["materials"] != source["materials"]):
            continue
        require(all(dep in positions and positions[dep] < step for dep in source["uses"]),
                f"step {step}: retained learning task uses a deleted or later step")
        mapped = [positions[dep] for dep in source["uses"]]
        require(row["uses"] in (source["uses"], mapped),
                f"step {step}: keep the same material sources after reordering. Expected uses {mapped}")
        row["uses"] = mapped
