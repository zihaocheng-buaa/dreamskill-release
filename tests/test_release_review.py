"""Code-only checks of the external ledger reader and historical source restoration."""

import csv
from hashlib import sha256
from itertools import product
import json

import pytest
import yaml

from scripts import recompute_main as main, restore_source as source


def grid():
    for engine, method, level, person in product(main.MODELS, main.METHODS, main.LEVELS, range(10)):
        yield dict(engine=engine, m=method, l=level, u=str(person), st="completed", nl=2, nt=1,
                   ps=person % 2, pn=1 + person % 2, turns=1 + person % 9, scored=1, run="run-test",
                   report=f"run-test/{engine}/{method}/{level}/{person}/report.json", sha256="")


def ledger(tmp_path, rows):
    path = tmp_path / "ledger.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_pool_items_and_keep_incomplete_cases_out_of_denominators(tmp_path):
    rows = list(grid())
    rows[0].update(st="failed", report="", turns="", scored="")
    summary = list(main.summarize(main.read_ledger(ledger(tmp_path, rows))))
    assert len(summary) == 120
    first = summary[0]
    assert (first["people"], first["planned"], first["sessions"]) == (9, 10, 9)
    assert first["FSR_pct"] == "35.71" and first["Turns"] == "5.00"
    assert summary[3]["FSR_pct"] == "34.09"
    assert summary[3]["people"] == 29


def test_reject_duplicate_missing_and_impossible_rows(tmp_path):
    rows = list(grid())
    for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], turns=10)] + rows[1:]):
        with pytest.raises(ValueError):
            main.read_ledger(ledger(tmp_path, bad))


def test_report_requires_both_matching_bytes_and_matching_counts(tmp_path):
    row = next(grid())
    record = dict(run_status="completed", score_status="completed", level=1, user_ids=["0"],
                  completed_learning_sessions=2, terminal=dict(
                      planned=1, completed=1, scored=1, turn1_scored=1, avg_turns=1,
                      turn1_personalization_passed_items=0, turn1_personalization_applicable_items=1))
    path = tmp_path / row["report"]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    row["sha256"] = sha256(path.read_bytes()).hexdigest()
    main.check_report(tmp_path, row)
    with pytest.raises(ValueError, match="disagree"):
        main.check_report(tmp_path, dict(row, ps=1))
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        main.check_report(tmp_path, row)
    with pytest.raises(ValueError, match="root"):
        main.check_report(tmp_path, dict(row, report="../run-test/report.json"))


def test_paper_plans_partition_the_same_cohort():
    folder = source.ROOT / "experiments"
    reference = yaml.safe_load((folder / "l123-r3-ablations.yaml").read_bytes())
    cohort = {(c["level"], c["user_id"]) for c in reference["cases"]}
    assert len(cohort) == 30
    seen = set()
    for path in (folder / "main").glob("*.yaml"):
        plan = yaml.safe_load(path.read_bytes())
        engine = path.stem.split("-")[0]
        assert plan["models"]["simulator"]["thinking"] is False
        assert plan["models"]["rubric_check"]["reasoning_effort"] == "high"
        assert len(plan["cases"]) == len(cohort)
        for method, case in product(plan["methods"], plan["cases"]):
            key = (engine, method, (case["level"], case["user_id"]))
            assert key not in seen
            seen.add(key)
    assert seen == set(product(main.MODELS, main.METHODS, cohort))


def test_all_recorded_source_patches_and_run_ids(tmp_path):
    index = json.loads((source.INDEX / "index.json").read_bytes())
    source.verify(source.ROOT / "src", index["base"])
    runs = set()
    for ref, version in index["versions"].items():
        assert not runs.intersection(version["runs"])
        runs.update(version["runs"])
        output = tmp_path / ref
        source.restore(index["base"], ref, version, False, output)
        source.verify(output, version["portable"])


def test_review_scripts_restore_exact_bytes_in_fresh_directory(tmp_path):
    from scripts import restore_review as review

    target = tmp_path / "drivers"
    assert review.restore(target) == 28
    adapter = target / "rq5/inputs.py"
    assert sha256(adapter.read_bytes()).hexdigest() == (
        "06309fadbca09b4029648b3249e91f810da644933d7253ab9dd4559fae0d1ff5"
    )
    for batch, count in zip(review.BATCHES, (2, 8, 10), strict=True):
        folder = target / "rq2" / batch
        assert len(json.loads((folder / "design.json").read_bytes())["groups"]) == count
        for name in ("study.py", "mixed.py", "results.py", "terminals.py"):
            compile((folder / name).read_bytes(), name, "exec")
    with pytest.raises(FileExistsError):
        review.restore(target)
