"""Check that the offline CLI preserves paired denominators and archived failures."""

import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys

from reproduction.recompute import navigation
from scripts.recompute_main import METHODS


def package(root, name, csv_text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_text, encoding="utf-8")
    digest = sha256(path.read_bytes()).hexdigest()
    (root / "SHA256SUMS").write_text(f"{digest}  {name}\n", encoding="utf-8")
    return path


def command(root, section):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", "reproduction.recompute", str(root), "--only", section],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, encoding="utf-8-sig",
    )


def test_mixed_uses_pooled_counts_and_unrounded_reference(tmp_path):
    header = "method,group,level,user_id,hit,applicable,turn_sum,scored\n"

    def rows(scores):
        return header + "".join(
            f"{method},A,{i},u{i},{pair},3,1\n"
            for method in METHODS for i, pair in enumerate(scores, 1)
        )

    package(tmp_path / "02-data", "index/mixed/independent.csv", rows(["1,3", "2,2", "2,5"]))
    package(tmp_path / "03-traces", "index/rq2.csv", rows(["2,3", "1,2", "1,5"]))
    result = command(tmp_path, "rq2")
    assert result.returncode == 0, result.stderr
    table = list(csv.DictReader(io.StringIO(result.stdout)))
    assert len(table) == 40
    assert table[0]["relative_FSR"] == "100.00"
    assert table[3]["independent_FSR"] == "50.00"
    assert table[3]["mixed_FSR"] == "40.00"
    assert table[3]["relative_FSR"] == "-20.00"


def test_incomplete_checkpoint_is_excluded_and_modified_index_rejected(tmp_path):
    index = package(
        tmp_path / "03-traces", "index/rq5.csv",
        "method,alias,point,status,turn1_personalization_passed_items,"
        "turn1_personalization_applicable_items,penalized_turns,scored\n"
        "methodA,u1,p080,completed,1,2,3,1\n"
        "methodA,u2,p080,failed,,,,\n"
        "methodA,u3,p080,completed,2,6,4,2\n",
    )
    result = command(tmp_path, "rq5")
    assert result.returncode == 0, result.stderr
    row, = csv.DictReader(io.StringIO(result.stdout))
    assert (row["completed"], row["FSR"], row["Turns"]) == ("2", "37.50", "2.33")
    index.write_bytes(index.read_bytes().replace(b"failed", b"completed"))
    changed = command(tmp_path, "rq5")
    assert changed.returncode != 0 and "digest mismatch" in changed.stderr


def test_local_guide_links_only_installed_volumes(tmp_path):
    traces = tmp_path / "03-traces"
    (traces / "main").mkdir(parents=True)
    (traces / "main/deepseek.tar.zst").touch()
    text = "\n".join(navigation(traces, tmp_path / "output"))
    assert "(../03-traces/main/deepseek.tar.zst)" in text
    assert "(../03-traces/analysis/rq4.tar.zst)" not in text
    assert "(../03-traces/index/files/rq4.csv.gz)" in text
