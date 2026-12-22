"""Run paired PERMA Clean Interactive tasks on isolated points of a public timeline."""

import argparse
import asyncio
import concurrent.futures
from contextlib import asynccontextmanager
import itertools
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import shutil
import sys
import threading
import time
import traceback

import dreamskill
import dreamskill_eval
import tiktoken
from perma.adapter import simulator_fields
from pilot import plan
from pilot_baselines import Baseline, Factory, METHODS
from pilot_core import HERE, Trial, digest, message, read, visible, write

ALL = ("dreamskill", *METHODS)
MAX_TESTS = 18


def sample(inputs, root):
    spec = read(root / "checks/sample.json")
    cache = root / "inputs"
    for name, expected in spec["hashes"].items():
        if digest(cache / name) != expected:
            raise ValueError("input digest mismatch")
    prompts = runpy.run_path(str(inputs / "src/PERMA/code/src/prompt.py"))
    series, jobs = {}, {}
    for path, rows in itertools.groupby(
        sorted(spec["jobs"], key=lambda j: j["path"]), key=lambda j: j["path"]
    ):
        entries = json.loads((cache / path).read_bytes())["overall"]
        for row in sorted(rows, key=lambda j: -j["point"]):
            person, scope, slot, point = (
                row[k] for k in ("person", "scope", "slot", "point")
            )
            event = entries[row["index"]]
            assert (
                event["type"] == point
                and Path(row["query"]).stem == f"{event['task_id']}_{point}"
            )
            key = f"{person}-{scope}-{slot}-t{point}"
            if point != 1:
                public = [visible(d) for d, _ in event["context"]]
                assert 0 < len(public) == row["history"]
                if person not in series:
                    assert point == 3
                    series[person] = public
                assert public == series[person][: len(public)]
                if point == 3:
                    assert len(public) == len(series[person])
            else:
                assert row["history"] == 0
            question = read(cache / row["query"])["question"]
            profile = read(cache / row["profile"])["demographics"]
            fields = simulator_fields(
                event if point != 1 else dict(event, affinity_links=[]), profile
            )
            feedback = prompts[
                "USER_AGENT_FEEDBACK_PROMPT_TASK1"
                if point == 1
                else "USER_AGENT_FEEDBACK_PROMPT_TASK2"
            ]
            verdict = prompts["EVAL_DIALOGUE_TASK_COMPLETION"]
            feedback.format(**fields, message_history="", task_question=question)
            verdict.format(conversation="", goal=fields["task_goal"], question=question)
            jobs[key] = dict(
                person=person,
                scope=scope,
                slot=slot,
                point=point,
                history=row["history"],
                question=question,
                fields=fields,
                feedback=feedback,
                verdict=verdict,
            )
        del entries
    assert len(series) == 10 and sum(map(len, series.values())) == 808
    assert len(jobs) == 180 and set(jobs) == {
        f"{p}-{s}-{i}-t{t}"
        for p, s, i, t in itertools.product(
            series, ("single", "multi"), range(1, 4), range(1, 4)
        )
    }
    for dialogs in series.values():
        for d in dialogs:
            if not d or any(
                m["role"] != ("assistant" if i % 2 else "user") for i, m in enumerate(d)
            ):
                raise ValueError("invalid public dialogue")
    return series, jobs


def manifest(inputs, root, method, data):
    series, jobs = data
    cfg = plan("perma", inputs, sorted(jobs))
    files = [
        root / "checks/sample.json",
        HERE / "pilot_baselines.py",
        root / "start.sh",
    ]
    files.extend(Path(dreamskill_eval.__file__).parent.rglob("*.py"))
    cfg["files"].update({str(p): digest(p) for p in files})
    if method != "dreamskill":
        del cfg["verification"], cfg["decision_mode"]
        cfg["settings"] = Factory(method).settings.model_dump(mode="json")
    cfg.update(
        method=method,
        test_parallel=MAX_TESTS,
        learning={p: len(h) for p, h in series.items()},
    )
    return cfg


async def external(trial, label, prompt, *, judge=False):
    # Only repeat completed but unusable responses. Never resend a transport failure.
    for attempt in range(4):
        name = label if not attempt else f"{label}-repair-{attempt}"
        try:
            text = await trial.external(name, [message("user", prompt)], judge=judge)
        except RuntimeError as exc:
            if str(exc) != "incomplete " + name or attempt == 3:
                raise
            continue
        if not judge or re.search(r"VERDICT: (True|False)", text, re.IGNORECASE):
            return text
    raise ValueError("missing verdict")


async def interact(trial, data, snapshot):
    fields = data["fields"]
    query = current = data["question"]
    public = []
    history = ""
    terminated = False
    for turn in range(1, 11):
        answer = await trial.answer(public, current, snapshot)
        public.extend([message("user", current), answer])
        history += f"You: {current}\nAssistant: {answer['content']}\n"
        prompt = data["feedback"].format(
            **fields, message_history=history, task_question=query
        )
        current = await external(trial, f"feedback-{turn}", prompt)
        if "TERMINATE" in current:
            terminated = True
            break
    conversation = "".join(
        f"User: {m['content']}\n" if m["role"] == "user" else f"You: {m['content']}\n"
        for m in public
    ).replace("You: ", "Assistant: ")
    prompt = data["verdict"].format(
        conversation=conversation, goal=fields["task_goal"], question=query
    )
    text = await external(trial, "verdict", prompt, judge=True)
    verdict = re.search(r"VERDICT: (True|False)", text, re.IGNORECASE)
    contents = re.findall(
        r"User:\s*(.*?)(?=\s*(?:Assistant:|User:|$))", conversation, re.DOTALL
    )
    tokens = len(tiktoken.get_encoding("cl100k_base").encode("".join(contents).strip()))
    return dict(
        completion=verdict[1].lower() == "true",
        turns=turn,
        terminated=terminated,
        user_tokens=tokens,
        turn1=turn == 1,
        turn2=turn <= 2,
    )


@asynccontextmanager
async def session(folder, base, factory, owner=None):
    if factory is None:
        yield Trial(folder, base)
    else:
        trial = Baseline(folder, base, factory)
        if owner is not None:
            # Retrieval filters must identify the same person in the fresh workspace.
            trial.resources.person_ref = trial.person = owner
        async with trial:
            yield trial


def error(exc, folder):
    sites = traceback.extract_tb(exc.__traceback__)
    stages = (
        read(folder / "progress.json") if (folder / "progress.json").is_file() else []
    )
    return dict(
        status="error",
        kind=type(exc).__name__,
        site=[f"{Path(s.filename).name}:{s.lineno}" for s in sites[-6:]],
        stage=stages[-1]["stage"] if stages else "setup",
    )


def capture(folder, trainer, index, version):
    """Save the exact state before the next learning call, never the mutable learner."""
    path = folder / "snapshots" / str(index)
    path.mkdir(parents=True)
    meta = dict(history=index, version=version)
    if isinstance(trainer, Baseline):
        meta.update(owner=trainer.person, workspace=str(trainer.resources.workspace))
        write(path / "checkpoint.json", trainer.learner.checkpoint())
    elif (src := folder / "dreamskill/libraries").exists():
        shutil.copytree(src, path / "libraries")
    write(path / "meta.json", meta)
    return path


async def evaluate(folder, base, factory, job, checkpoint, limit):
    async with limit:
        folder.mkdir()
        result = {k: job[k] for k in ("history", "person", "scope", "point", "slot")}
        try:
            assert bool(checkpoint) == bool(job["history"]) == (job["point"] != 1)
            meta = (
                read(checkpoint / "meta.json")
                if checkpoint
                else dict(history=0, version=None)
            )
            assert meta["history"] == job["history"]
            if checkpoint and (checkpoint / "libraries").exists():
                # Shared inodes belong only to the immutable copy. Use writes separate run logs.
                shutil.copytree(
                    checkpoint / "libraries",
                    folder / "dreamskill/libraries",
                    copy_function=os.link,
                )
            async with session(folder, base, factory, meta.get("owner")) as trial:
                version = meta["version"]
                if factory:
                    if checkpoint:
                        trial.learner.restore(
                            read(checkpoint / "checkpoint.json"),
                            Path(meta["workspace"]),
                        )
                        assert (
                            trial.person == meta["owner"] == trial.resources.person_ref
                        )
                    else:
                        version = trial.learner.version
                    assert version is not None and trial.learner.version == version
                else:
                    if checkpoint is None:
                        version = dreamskill.init(trial.config).snapshot.snapshot_id
                    assert (
                        dreamskill.read_library(trial.config).snapshot.snapshot_id
                        == version
                    )
                result.update(snapshot=version)
                metrics = await interact(trial, job, version)
                if factory:
                    assert trial.frozen.version == version and trial.learned == 0
                else:
                    assert all(
                        e["snapshot"] == version
                        for e in trial.events
                        if e["stage"] == "answered"
                    )
                    result.update(
                        loaded=trial.loaded, selection_errors=trial.selection_errors
                    )
                result.update(metrics, status="done")
        except Exception as exc:
            result.update(error(exc, folder))
        write(folder / "result.json", result)
        return result["status"] == "done"


async def execute(dest, inputs, base, method, suites):
    # Match compare.execute: blocking SDK workers need room for HTTP scheduling.
    if method == "autoskill":
        asyncio.get_running_loop().set_default_executor(
            concurrent.futures.ThreadPoolExecutor(240)
        )
    series, jobs = suites
    factory = None if method == "dreamskill" else Factory(method)
    limit = asyncio.Semaphore(MAX_TESTS)
    (dest / "tests").mkdir()
    (dest / "learning").mkdir()
    tests = []

    async def train(person, dialogs):
        folder = dest / "learning" / person
        folder.mkdir()
        waiting = {}
        for name, job in jobs.items():
            if job["person"] == person:
                waiting.setdefault(job["history"], []).append((name, job))

        def release(index, checkpoint):
            for name, job in waiting.pop(index, []):
                tests.append(
                    asyncio.create_task(
                        evaluate(
                            dest / "tests" / name, base, factory, job, checkpoint, limit
                        )
                    )
                )

        index = 0
        try:
            release(0, None)
            async with session(folder, base, factory) as trainer:
                for index, dialog in enumerate(dialogs, 1):
                    version = await trainer.learn(index, dialog)
                    if index in waiting:
                        release(index, capture(folder, trainer, index, version))
            assert not waiting
            status = dict(status="done", history=index)
        except Exception as exc:
            status = dict(
                **error(exc, folder),
                history_attempt=index,
                blocked=sum(map(len, waiting.values())),
            )
        write(folder / "result.json", status)
        return status["status"] == "done"

    learned = await asyncio.gather(*(train(p, h) for p, h in series.items()))
    tested = await asyncio.gather(*tests)
    write(
        dest / "summary.json",
        dict(learning_ok=sum(learned), evaluated=sum(tested), total=len(jobs)),
    )
    return all(learned) and len(tested) == len(jobs) and all(tested)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=ALL)
    parser.add_argument("--live-endpoints", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError("checks require assertions")
    inputs, root, method = args.inputs.resolve(), args.root.resolve(), args.method
    dest = root / method
    if dest.exists():
        raise RuntimeError("method directory exists, refusing to repeat")
    suites = sample(inputs, root)
    spec = manifest(inputs, root, method, suites)
    check = root / "checks" / (method + ".plan.json")
    if not args.live_endpoints:
        from perma.preflight import verify

        verify(method, suites[1], execute)
        write(check, spec)
        print("PASS", method, len(suites[1]), sum(map(len, suites[0].values())))
        return
    if read(check) != spec:
        raise ValueError("frozen setup changed")
    sys.path.insert(0, str(args.live_endpoints.resolve()))
    from relay import Gateway, ready
    from endpoints import DS, HOSTS

    keys = json.load(sys.stdin)
    nodes = [
        (host + "/v1", key, i)
        for i, (host, key) in enumerate(zip(HOSTS, keys[1:], strict=True))
    ]
    with concurrent.futures.ThreadPoolExecutor(len(nodes)) as pool:
        nodes = [n for n, ok in zip(nodes, pool.map(ready, nodes)) if ok]
    if not nodes:
        raise RuntimeError("no judge endpoint")
    dest.mkdir()
    write(dest / "plan.json", spec)
    os.environ["PILOT_KEY"] = token = secrets.token_urlsafe(32)
    server = Gateway(0, dest, token, (DS, keys[0], None), nodes)
    server.socket.listen(256)
    state = dict(
        status="running",
        start=time.time(),
        pid=os.getpid(),
        nodes=[n[2] for n in nodes],
    )
    write(dest / "driver.json", state)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ok = asyncio.run(
            execute(
                dest, inputs, f"http://127.0.0.1:{server.server_port}", method, suites
            )
        )
        state["status"] = "done" if ok else "partial"
    finally:
        server.shutdown()
        server.server_close()
        if state["status"] == "running":
            state["status"] = "interrupted"
        state["end"] = time.time()
        write(dest / "driver.json", state)


if __name__ == "__main__":
    main()
