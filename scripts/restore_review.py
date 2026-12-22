"""Rebuild the historical RQ2 drivers and RQ5 adapter in a fresh directory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
REVIEW = ANALYSIS / "review"
BATCHES = ("initial", "extra8-20261221-1800", "remaining5-20261221-2131")


def restore(target):
    index = json.loads((REVIEW / "files.json").read_bytes())
    initial, extra, last = BATCHES
    baseline = ANALYSIS / "cross_level"
    sources = {
        "rq2/" + initial: baseline,
        "rq2/" + extra: baseline,
        "rq2/" + last: target / "rq2" / extra,
        "rq2/recovery": None,
        "rq5": None,
    }
    target.mkdir(parents=True, exist_ok=False)
    for key, source in sources.items():
        dest = target / key
        dest.mkdir(parents=True)
        expected = {
            Path(p).name: value
            for p, value in index.items()
            if Path(p).parent == Path(key)
        }
        for name in expected:
            if source and (source / name).is_file():
                shutil.copyfile(source / name, dest / name)
        patch = REVIEW / (dest.name + ".patch")
        subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=nowarn", "-p1", "-"],
            input=patch.read_bytes(),
            cwd=dest,
            check=True,
        )
        actual = {p.name: sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()}
        if not expected or actual != expected:
            raise ValueError(f"Archived file mismatch for {key}")
    return len(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New directory for inspecting verified files"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "drivers"
        count = restore(target)
        if args.output:
            shutil.copytree(target, args.output)
        print(count, "historical files verified")


if __name__ == "__main__":
    main()
