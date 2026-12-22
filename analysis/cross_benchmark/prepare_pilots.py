import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

import httpx

REVISIONS = {
    "perma": ("MINE-USTC/PERMA", "d678640987170e8cfbe9260b311e0493b9cd2c31"),
}
DATA = "https://huggingface.co/datasets/ustclsc/PERMA/resolve/440e64e4fb8baec6f7ad10c1de135505f93e7cb1/"
PERMA = {
    "evaluation/user334/meta/overall/MD-task-3_2.json": "41c51a5b5290999fddeb58c061d1003e108ab2a64cc9c3bd57a5413728b5ef6e",
    "evaluation/user334/meta/overall/SD-Events-task-4_2.json": "47d9c322f3ae5262b549331a9b7191dd1c9954f0b069081cce1b250da3fc00d4",
    "evaluation/user334/meta/overall/SD-Media-task-2_2.json": "67f844392f7498ed1c85c53ee851357853bb9645341cbe88d3cf37474ae3ba4b",
    "profile/user334/profile.json": "3e7d7757faa0b7cfca600f5433f4550652c183f26bc545e242e44442b57a34c9",
    "tasks/user334/input_data_c.json": "83aa3ef89f93fa00e02642f0e9adee790ab67e601a39142b8f252946f9612d50",
    "tasks/user334/input_data_multi_c.json": "c5a7048136b423fac31620643a34fd5397aacd270abfb1f2aa708eeb40535ae9",
}


def fetch(root, name):
    target = root / "data" / name
    if target.exists():
        content = target.read_bytes()
    else:
        response = httpx.get(DATA + name, follow_redirects=True, timeout=180)
        response.raise_for_status()
        content = response.content
    if hashlib.sha256(content).hexdigest() != PERMA[name]:
        raise ValueError(f"PERMA data mismatch for {name}")
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as file:
            file.write(content)


def verify(root, name):
    repo, revision = REVISIONS[name]
    path = root / "src" / repo.split("/")[-1]
    if (
        subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        != revision
    ):
        raise ValueError("unexpected checkout " + name)
    if name == "perma":
        for item, checksum in PERMA.items():
            if hashlib.sha256((root / "data" / item).read_bytes()).hexdigest() != checksum:
                raise ValueError("PERMA input has changed")
    return revision


def prepare(root, name):
    repo, revision = REVISIONS[name]
    path = root / "src" / repo.split("/")[-1]
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "fetch",
                "--depth=1",
                "https://github.com/" + repo + ".git",
                revision,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
    if name == "perma":
        with ThreadPoolExecutor(len(PERMA)) as pool:
            list(pool.map(lambda k: fetch(root, k), PERMA))
    print(name, verify(root, name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("suite", choices=REVISIONS)
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.root, args.suite)
