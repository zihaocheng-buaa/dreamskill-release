"""Pin matched questions before the chronological, three-checkpoint PERMA run."""

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from prepare_pilots import DATA


def fetch(url):
    for attempt in range(4):
        try:
            response = httpx.get(url, follow_redirects=True, timeout=75)
            response.raise_for_status()
            return response
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(old, root):
    if any(root.glob("*/driver.json")) or any(root.glob("checks/*.plan.json")):
        raise RuntimeError("already planned")
    cache = root / "inputs"
    (root / "checks").mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True)
    prev = json.loads((old / "checks/perma.json").read_bytes())
    known = {
        k: v
        for v, k in (
            line.split()
            for line in (Path(__file__).parent / "cohort.sha256")
            .read_text()
            .splitlines()
        )
    }
    assert prev["sha"] == known
    hashes = {}
    jobs = []
    for item in prev["jobs"]:
        person, scope = item["person"], item["scope"]
        for k in (item["path"], item["profile"]):
            if k in hashes:
                continue
            p = cache / k
            p.parent.mkdir(exist_ok=True, parents=True)
            if not p.exists():
                p.write_bytes((old / "inputs" / k).read_bytes())
            assert hashlib.sha256(p.read_bytes()).hexdigest() == known[k]
            hashes[k] = known[k]
        entries = json.loads((cache / item["path"]).read_bytes())["overall"]
        loc = [i for i, v in enumerate(entries) if v["type"] == 2]
        if person == "user334":
            loc = loc[(2 if scope == "single" else 1) :]
        selected = random.Random(f"42:{person}:{scope}").sample(loc, 3)
        assert selected[0] == item["index"]
        for n, idx in enumerate(selected, 1):
            task = entries[idx]["task_id"]
            group = [i for i, v in enumerate(entries) if v["task_id"] == task]
            assert sorted(entries[i]["type"] for i in group) == [1, 2, 3]
            for i in group:
                event = entries[i]
                t = event["type"]
                jobs.append(
                    dict(
                        person=person,
                        scope=scope,
                        slot=n,
                        point=t,
                        index=i,
                        path=item["path"],
                        profile=item["profile"],
                        history=0 if t == 1 else len(event["context"]),
                        query=f"evaluation/{person}/meta/overall/{task}_{t}.json",
                    )
                )
    api = (
        "https://huggingface.co/api/datasets/ustclsc/PERMA/tree/"
        + DATA.split("/")[-2]
        + "/"
    )
    people = sorted({j["person"] for j in jobs})

    def listing(name):
        return fetch(api + f"evaluation/{name}/meta/overall").json()

    def copy(name):
        info = metadata[name]
        target = cache / name
        target.parent.mkdir(exist_ok=True, parents=True)
        source = old / "inputs" / name
        if target.is_file():
            data = target.read_bytes()
        elif name in known:
            data = source.read_bytes()
        else:
            data = fetch(DATA + name).content
        digest = hashlib.sha256(data).hexdigest()
        if "lfs" in info:
            assert digest == info["lfs"]["oid"]
        else:
            assert (
                hashlib.sha1(
                    b"blob " + str(len(data)).encode() + b"\0" + data
                ).hexdigest()
                == info["oid"]
            )
        question = json.loads(data)["question"]
        assert isinstance(question, str) and question.strip()
        if not target.exists():
            with target.open("xb") as f:
                f.write(data)
        return name, digest

    with ThreadPoolExecutor(16) as pool:
        metadata = {e["path"]: e for group in pool.map(listing, people) for e in group}
        names = sorted({j["query"] for j in jobs})
        print(
            "questions",
            len(names),
            "missing",
            len(set(names) - metadata.keys()),
            flush=True,
        )
        assert (
            len(names) == len(jobs) == 180
            and len(people) == 10
            and set(names) <= metadata.keys()
        )
        hashes.update(pool.map(copy, names))
    spec = dict(jobs=jobs, seed=42, hashes=hashes, upstream=DATA)
    (root / "checks/sample.json").write_text(json.dumps(spec, indent=2))
    print("verified inputs", len(hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    os.umask(0o077)
    assert __debug__
    prepare(opts.old, opts.root)
