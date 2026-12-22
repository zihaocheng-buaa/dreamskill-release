"""Compare changes on identical users, with level-stratified paired resampling."""

from collections import defaultdict
from random import Random
from statistics import quantiles

CONTRASTS = [
    ("A", "p000", "p100"),
    ("A", "p050", "p100"),
    ("B", "p100", "e02"),
    ("B", "p100", "e03"),
    ("B", "p100", "e04"),
]
RATES = {
    "fsr": ("turn1_personalization_passed_items", "turn1_personalization_applicable_items"),
    "turns": ("penalized_turns", "scored"),
}


def samples(levels, repeats):
    rng = Random(20261221)
    strata = defaultdict(list)
    for i, level in enumerate(levels):
        strata[level].append(i)
    yield range(len(levels))
    if all(len(group) > 1 for group in strata.values()):
        for _ in range(repeats):
            yield [i for group in strata.values() for i in rng.choices(group, k=len(group))]


def change(values, indices):
    x = y = a = b = 0
    for i in indices:
        old_num, old_den, new_num, new_den = values[i]
        x += old_num
        y += old_den
        a += new_num
        b += new_den
    if y and b:
        return a / b - x / y


def effects(progress, panels, repeats=10000):
    """A negative change in Turns is favorable. Never replace undefined ratios with zero."""
    people = {r["alias"]: r["level"] for r in progress}
    methods = sorted({r["method"] for r in progress})
    lookup = {(r["alias"], r["method"], r["point"]): r for r in progress if r["status"] == "completed"}
    for panel, before, after in CONTRASTS:
        if panel not in panels:
            continue
        cohort = sorted(a for a in people if all((a, m, p) in lookup for m in methods for p in (before, after)))
        for metric, (num, den) in RATES.items():
            values = {}
            for method in methods:
                values[method] = [
                    tuple(lookup[a, method, p][k] for p in (before, after) for k in (num, den)) for a in cohort
                ]
            directions = {m: [change(values[m], [i]) for i in range(len(cohort))] for m in methods}
            results = defaultdict(list)
            for indices in samples([people[a] for a in cohort], repeats if len(cohort) == len(people) else 0):
                deltas = {m: change(values[m], indices) for m in methods}
                for m, delta in deltas.items():
                    results[m, ""].append(delta)
                    if m != "dreamskill" and "dreamskill" in methods:
                        primary = deltas["dreamskill"]
                        results["dreamskill", m].append(primary - delta if None not in (primary, delta) else None)
            for (method, other), series in results.items():
                observed, *draws = series
                valid = [v for v in draws if v is not None]
                low = high = None
                if len(valid) == repeats and repeats >= 100:
                    q = quantiles(valid, n=40, method="inclusive")
                    low, high = q[0], q[-1]
                per_user = (
                    directions[method]
                    if not other
                    else [
                        x - y if None not in (x, y) else None
                        for x, y in zip(directions[method], directions[other], strict=True)
                    ]
                )
                defined = [d for d in per_user if d is not None]
                yield dict(
                    experiment=panel,
                    before=before,
                    after=after,
                    metric=metric,
                    method=method,
                    subtract=other,
                    planned_users=len(people),
                    paired_users=len(cohort),
                    change=observed,
                    lower95=low,
                    upper95=high,
                    valid_draws=len(valid),
                    positive=sum(x > 0 for x in defined),
                    negative=sum(x < 0 for x in defined),
                    tied=sum(x == 0 for x in defined),
                    undefined=len(cohort) - len(defined),
                )
