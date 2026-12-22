import asyncio
import gzip
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from autoskill.management.stores import inmemory
from prepare import copy_environment, schedule
from states import digest, save_seed

from dreamskill_eval.methods import autoskill as au
from eval.dataset import loads_strict, read_json
from eval.recorder import write_json

data = Path(__file__).resolve().parents[1] / "data"
index = read_json(
    Path("workspace/results-viewer-handoff-20261220/trajectory-index.json")
)["rows"]
keys = {
    (x["engine"], x["case"]["level"], x["case"]["user_id"]): x["case"]
    for x in read_json(data / "manifest.json")["rows"]
}

from collections import defaultdict, deque

import autoskill.management.maintenance as maint
import torch

from dreamskill_eval.methods._autoskill_sdk import (
    Bank,
    Embeddings,
    InMemorySkillStore,
    Runtime,
)

torch.set_num_threads(1)


def read(p):
    with p.open() as f:
        for line in f:
            yield loads_strict(line)


class Past:
    async def parsed(self, role, messages, parser):
        x = self.table[self.key, role].popleft()
        if x["request"]["messages"] != messages:
            self.stats["diff", role] += 1
        z = x["response"]["choices"][0]["message"]["content"]
        return parser(z)


async def replay(r, path, enc, tall):
    folder = Path(r["trajectory"])
    final = read_json(Path(r["checkpoint"]))
    person = final["person_ref"]
    settings = au.Settings()
    model = Past()
    model.table = defaultdict(deque)
    model.stats = Counter()
    res = SimpleNamespace(
        workspace=path,
        person_ref=person,
        model=model,
        record=lambda *a, **kw: "archived",
    )
    rt = Runtime(settings, res, enc)
    bank = Bank(InMemorySkillStore(embeddings=enc, bm25_weight=settings.bm25_weight))
    v = "empty"
    srefs = {}
    versions = {}
    for x in read(folder / "versions.jsonl"):
        if x["stage"] == "open_session":
            srefs[x["session_id"]] = x["data"]["session_ref"]
        elif x["stage"] == "learn_session":
            versions[x["session_id"]] = x["data"]["receipt"]["version"]
    ds = defaultdict(list)
    for x in read(folder / "decisions.jsonl"):
        ds[x["session_id"]].append(dict(x["data"], logged=x["at"]))
    for x in read(folder / "model_io.jsonl"):
        if (
            x["role"].startswith("autoskill_")
            and x["phase"] == "learning"
            and x["status"] == "succeeded"
        ):
            model.table[(x["session_id"], x["turn"]), x["role"]].append(x)
    cuts = {i * len(versions) // 5 for i in range(1, 5)}
    windows = {}
    frozen_states = {}
    for idx, (sid, version) in enumerate(versions.items(), 1):
        for ev in ds[sid]:
            d = ev["data"]
            k = ev["kind"]
            if k == "autoskill_window":
                windows[d["job_id"]] = d
            elif k == "autoskill_extraction":
                w = windows[d["job_id"]]
                if d["decision"] == "skipped":
                    continue
                model.key = (sid, w["turn"])
                meta = dict(
                    channel="chat",
                    trigger="auto",
                    job_id=d["job_id"],
                    session_id=srefs[sid],
                    extraction_reference=w["extraction_reference"],
                )
                withid = maint.uuid
                try:
                    if d["decision"] == "add":
                        maint.uuid = SimpleNamespace(uuid4=lambda: d["id"])
                    bank, out = await rt.extract(bank, w["messages"], meta)
                finally:
                    maint.uuid = withid
                assert all(
                    out[key] == d[key]
                    for key in (
                        "decision",
                        "id",
                        "version",
                        "name",
                        "instructions",
                        "description",
                    )
                    if key in d
                ), ("extraction", idx, d["decision"], out["decision"])
                if d["decision"] in ("add", "merge"):
                    v = d["job_id"]
                assert v == d["bank_version"]
                model.stats["edits"] += 1
            elif k == "autoskill_usage" and d.get("decision") != "skipped":
                from unittest.mock import patch

                with patch.object(
                    inmemory,
                    "time",
                    SimpleNamespace(
                        time=lambda: datetime.fromisoformat(ev["logged"]).timestamp()
                    ),
                ):
                    out = bank.store.record_skill_usage_judgments(
                        user_id=person,
                        judgments=d["judgments"],
                        prune_min_retrieved=rt.config.usage_prune_min_retrieved,
                        prune_max_used=rt.config.usage_prune_max_used,
                    )
                assert out["stats"] == d["stats"]
                assert (
                    out["deleted_skill_ids"] == d["deleted_skill_ids"]
                    and out["updated"] == d["updated"]
                )
                v = d["bank_version"]
        assert v == version, ("version", idx)
        if idx in cuts:
            state = json.loads(json.dumps(dict(bank=bank.checkpoint(), version=v)))
            store = InMemorySkillStore(embeddings=enc, bm25_weight=settings.bm25_weight)
            learner = au._Learner(au._Snapshot(rt, Bank(store), "empty"))
            frozen_states[idx] = json.loads(json.dumps(state))
            learner.restore(state, path)
            frozen = await learner.freeze()
            assert frozen.version == v
            ss = await frozen.open_session()
            await ss.aclose()
            model.stats["frozen"] += 1
            nx = next(
                e["data"]
                for e in ds[list(versions)[idx]]
                if e["kind"] == "autoskill_retrieval"
            )
            assert nx["version"] == v
            _, h, _ = await rt.retrieve(frozen.bank, nx["query"])
            assert [(a["id"], a["version"]) for a in h] == [
                (a["id"], a["version"]) for a in nx["hits"]
            ], ("hit", idx)
            model.stats["hits"] += 1
    assert v == final["version"]
    f = final["state"]["bank"]
    b = json.loads(json.dumps(bank.checkpoint()))
    for key in ("last_id", "bm25"):
        if b[key] != f[key]:
            model.stats["mismatch", key] += 1
    assert sorted(b["records"]) == sorted(f["records"])
    for sid, x in b["records"].items():
        z = f["records"][sid]
        for k in (
            "name",
            "instructions",
            "description",
            "version",
            "triggers",
            "tags",
            "status",
            "examples",
        ):
            if x["skill"][k] != z["skill"][k]:
                model.stats["delta", k] += 1
        if x["vector"] != z["vector"]:
            model.stats["delta", "vector"] += 1
    assert all(isinstance(k, str) for k in model.stats)
    tall.update(model.stats)
    return frozen_states


SEED = 20261221
outdir = data / "paired9"


def store(item, dest):
    if (dest / "index.json").exists():
        assert read_json(dest / "index.json") == item
    else:
        write_json(dest / "index.json", item)


async def generate():
    if not __debug__:
        raise RuntimeError("Run without -O")
    inputs = read_json(data / "manifest.json")
    rng = random.Random(SEED)
    aliases = sorted(
        a
        for k in range(3)
        for a in rng.sample([f"u{i:02d}" for i in range(k * 10 + 1, k * 10 + 11)], 3)
    )
    print(aliases, flush=True)
    assert len(set(aliases)) == 9
    orig = [
        r for r in inputs["rows"] if r["engine"] == "deepseek" and r["alias"] in aliases
    ]
    assert len(orig) == 27
    rows = []
    bases = [r for r in orig if r["method"] == "dreamskill"]
    lookup = {(r["l"], r["u"], r["m"]): r for r in index if r["engine"] == "deepseek"}
    reuse = {}
    enc = Embeddings(au._checkpoint(), SimpleNamespace(record=lambda *a, **kw: ""))
    tally = Counter()
    for base in bases:
        case = base["case"]
        a = base["alias"]
        n = len(case["learning_session_ids"])
        term = len(case["terminal_session_ids"])
        key = case["level"], case["user_id"]
        for m in (
            "current_session",
            "dreamskill",
            "skillnet_dsh",
            "full_history",
            "autoskill",
        ):
            r = lookup[*key, m]
            assert r["st"] == "completed" and r["scored"] == term and r["nl"] == n
            assert schedule(Path(r["trajectory"]).parent.parent)[key] == case
            reuse[m + "/" + a] = r["trajectory"]
        r = lookup[*key, "autoskill"]
        src = Path(r["trajectory"])
        ck = read_json(Path(r["checkpoint"]))
        assert (
            not ck["pending"]
            and ck["completed"]
            == case["learning_session_ids"] + case["terminal_session_ids"]
        )
        assert ck["version"] == ck["frozen_version"] == ck["state"]["version"]
        assert next(read(src / "decisions.jsonl"))["data"]["data"][
            "settings"
        ] == au.Settings().model_dump(mode="json")
        dest = outdir / "deepseek" / "autoskill" / a
        if not dest.exists():
            with TemporaryDirectory(dir=outdir) as tmp:
                tmp = Path(tmp)
                stage = tmp / a
                copy_environment(src, stage / "environment", case)
                files = {
                    int(p.name[6:9]): p
                    for d in r["history_dirs"]
                    for p in Path(d).glob("learn-*.json.gz")
                }
                states = await replay(r, tmp, enc, tally) if not files else {}
                points = {}
                for j in range(1, 6):
                    i = n * j // 5
                    label = f"p{20 * j:03}"
                    if j == 5:
                        state = ck["state"]
                    elif i in files:
                        saved = loads_strict(
                            gzip.decompress(files[i].read_bytes()).decode()
                        )
                        assert (
                            not saved["pending"]
                            and saved["completed"] == ck["completed"][:i]
                        )
                        state = saved["state"]
                    else:
                        state = states[i]
                    save_seed(stage / label, "autoskill", state, src)
                    points[label] = dict(
                        learned=i,
                        version=state["version"],
                        sha256=digest(stage / label),
                    )
                item = dict(
                    engine="deepseek",
                    method="autoskill",
                    alias=a,
                    case=case,
                    source=str(src),
                    person_ref=ck["person_ref"],
                    points=points,
                    environment_sha256=digest(stage / "environment"),
                    replayed=not files,
                )
                store(item, stage)
                dest.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(dest)
        rows.append(read_json(dest / "index.json"))
        print(a, "AutoSkill ready", dict(tally), flush=True)
    for item in orig:
        assert reuse[item["method"] + "/" + item["alias"]] == item["source"]
        rows.append(item)
    assert len(rows) == 36
    payload = dict(
        dataset=inputs["dataset"], seed=SEED, aliases=aliases, rows=rows, reuse=reuse
    )
    if (outdir / "manifest.json").exists():
        assert payload == read_json(outdir / "manifest.json")
    else:
        write_json(outdir / "manifest.json", payload)
    print(
        "Prepared",
        len(rows),
        "states per point",
        sum(len(b["case"]["learning_session_ids"]) for b in bases),
        sum(len(b["case"]["terminal_session_ids"]) for b in bases),
    )


if __name__ == "__main__":
    outdir.mkdir(exist_ok=True)
    asyncio.run(generate())
