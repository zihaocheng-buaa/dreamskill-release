"""Check live paired9 aggregate coverage and archive reuse without accessing conversations."""

import csv
from collections import defaultdict

from export import ROOT
from states import read


def data(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


rows = data("progress.csv")
curves = data("curve.csv")
pairs = data("paired.csv")
assert len(rows) == len({(r["method"], r["alias"], r["point"]) for r in rows}) == 324
assert len(curves) == 160 and len(pairs) == 56
assert {p["before"] for p in pairs} == {"p000", "p100"}
assert sum(int(r["planned"]) for r in rows if r["source"] == "new") == 1932
assert sum(int(r["planned_new_learning"]) for r in rows) == 3348
groups = defaultdict(list)
for row in curves:
    if row["complete_users"] != row["users"]:
        assert not row["fsr"] and not row["turns"]
    if row["point"] == "p100":
        groups[row["method"], row["level"]].append(
            {k: v for k, v in row.items() if k not in {"experiment", "x"}}
        )
    assert int(row["x"]) in (
        range(0, 101, 20) if row["experiment"] == "A" else range(1, 5)
    )
assert len(groups) == 16 and all(len(g) == 2 and g[0] == g[1] for g in groups.values())
anchors = {(r["m"], r["u"]): r for r in read(ROOT / "regrade.json")["rows"]}
for r in rows:
    if r["source"] != "new" and r["status"] == "completed":
        a = anchors[r["source"].split("/")[1], r["alias"]]
        assert int(r["turn1_personalization_passed_items"]) == a["ps"]
        assert int(r["penalized_turns"]) == a["turns"]
print(
    "Verified 324 rows, 160 curve points, 56 comparisons, archived endpoints and incomplete cohorts."
)
