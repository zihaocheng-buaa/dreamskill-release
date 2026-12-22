"""Reconstruct the three recorded Python packages without touching the checkout."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments/source_versions"


def digest(folder):
    result = sha256()
    for path in sorted(folder.rglob("*.py")):
        result.update(path.relative_to(folder).as_posix().encode() + b"\0")
        result.update(sha256(path.read_bytes()).digest())
    return result.hexdigest()


def verify(folder, packages):
    for package, expected in packages.items():
        if digest(folder / package) != expected:
            raise ValueError(f"Source mismatch in {package} at {folder}")


def original_paths(folder):
    """Reinsert site-specific literals only for an exact provenance check."""
    server = folder / "eval/tools/base.py"
    original = json.dumps(os.environ["ORIGINAL_SERVER_CODEBASE"])
    server.write_text(server.read_text().replace(
        'os.environ.get("DREAMSKILL_SERVER_CODEBASE", "/opt/codebase")', original
    ))
    tokenizer = folder / "dreamskill_eval/methods/_qwen_budget.py"
    if tokenizer.is_file():
        tokenizer.write_text(tokenizer.read_text().replace(
            'import os\nWEIGHTS=Path(os.environ["DREAMSKILL_QWEN4_TOKENIZER_DIR"])',
            f"WEIGHTS=Path({os.environ['ORIGINAL_QWEN4_WEIGHTS']!r})",
        ))


def restore(base, ref, entry, exact, destination):
    patch = (INDEX / f"{ref}.patch").read_bytes()
    if sha256(patch).hexdigest() != entry["patch_sha256"]:
        raise ValueError(f"Patch mismatch for {ref}")
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for package in base:
            for path in (ROOT / "src" / package).rglob("*.py"):
                target = folder / path.relative_to(ROOT / "src")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", "-p1", "-"],
                       cwd=folder, input=patch, check=True)
        verify(folder, entry["portable"])
        if exact:
            original_paths(folder)
            verify(folder, entry["packages"])
        if destination:
            shutil.copytree(folder, destination)
        print(f"{ref} verified ({'original' if exact else 'portable'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Recorded run ID, patch ID, or 'all' to verify every version")
    parser.add_argument("--output", type=Path, help="New directory for a single source tree")
    parser.add_argument("--original", action="store_true", help="Verify with historical site paths")
    args = parser.parse_args()
    data = json.loads((INDEX / "index.json").read_bytes())
    verify(ROOT / "src", data["base"])
    selected = {k: v for k, v in data["versions"].items()
                if args.version in ("all", k) or args.version in v["runs"]}
    if args.version != "all" and len(selected) != 1:
        parser.error("Specify a known run ID or patch ID")
    if args.output and (len(selected) != 1 or args.output.exists()):
        parser.error("--output requires one version and a destination that does not exist")
    for ref, entry in selected.items():
        restore(data["base"], ref, entry, args.original, args.output)


if __name__ == "__main__":
    main()
