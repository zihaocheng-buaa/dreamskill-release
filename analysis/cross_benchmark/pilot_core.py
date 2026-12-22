import asyncio
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import httpx
import dreamskill as ds
from dreamskill.json_input import read_json
from settings import MODEL, ALIAS, SCORE

HERE = Path(__file__).resolve().parent


def read(path):
    return read_json(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def message(role, content):
    if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
        raise ValueError("invalid public message")
    return dict(role=role, content=content)


def visible(messages):
    return [message(m["role"], m["content"]) for m in messages]


class Trial:
    def __init__(self, folder, base):
        self.path = folder
        self.base = base
        self.config = ds.AppConfig(
            workspace=folder / "dreamskill",
            decision_mode="joint_history",
            verification=ds.VerificationConfig(enabled=False),
            defaults=ds.RoleDefaults(
                api_key_env="PILOT_KEY",
                base_url=base + "/memory/v1",
                model=MODEL,
                temperature=1.0,
                output_mode="native",
                stream=False,
                timeout_seconds=610,
                max_retries=0,
                max_repair_attempts=3,
            ),
        )
        self.events = []
        self.loaded = 0
        self.responses = 0
        self.learned = 0
        self.selection_errors = 0

    def progress(self, stage, **info):
        self.events.append(dict(t=time.time(), stage=stage, **info))
        write(self.path / "progress.json", self.events)

    async def learn(self, index, messages):
        self.progress("learn", session=index)
        run = await ds.learn(
            self.config,
            conversations={
                "conversation_id": f"session-{index}",
                "messages": messages,
            },
        )
        self.progress(
            "learned",
            session=index,
            run=run.run_id,
            status=run.status,
            adopted=run.adopted_count,
            snapshot=run.final_snapshot_id,
        )
        if run.status != "completed":
            raise RuntimeError("learning " + run.status)
        self.learned += 1
        return run.final_snapshot_id

    async def answer(self, history, request, snapshot=None):
        self.progress("use", turn=len(history) // 2 + 1)
        run = await ds.use(self.config, request=request, context=visible(history))
        if run.status != "completed":
            raise RuntimeError("use " + run.status)
        if snapshot is not None and run.snapshot_id != snapshot:
            raise RuntimeError("snapshot changed during evaluation")
        self.responses += 1
        self.loaded += bool(run.selection.skills)
        self.selection_errors += run.selection.status == "failed"
        self.progress(
            "answered",
            run=run.run_id,
            loaded=len(run.selection.skills),
            selection=run.selection.status,
            snapshot=run.snapshot_id,
        )
        return run.to_conversation().messages[-1].model_dump(mode="json", exclude_none=True)

    async def external(self, label, messages, *, judge=False, json_mode=False, schema=None):
        self.progress("judge" if judge else "simulate", step=label)
        path, model = ("score", SCORE) if judge else ("sim/openrouter", ALIAS)
        async with httpx.AsyncClient(trust_env=False, timeout=610) as client:
            res = await client.post(
                f"{self.base}/{path}/v1/chat/completions",
                headers={"Authorization": "Bearer " + os.environ["PILOT_KEY"]},
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    **({"response_format": schema or {"type": "json_object"}} if json_mode else {}),
                },
            )
            res.raise_for_status()
            item = res.json()["choices"][0]
        text = item["message"]["content"]
        if item["finish_reason"] != "stop" or not text or not text.strip():
            raise RuntimeError("incomplete " + label)
        write(self.path / (label + ".json"), {"response": text})
        return text


async def execute(module, jobs, root, base, inputs):
    async def one(name, data):
        folder = root / name
        folder.mkdir()
        trial = Trial(folder, base)
        try:
            metrics = await module.run(trial, data, inputs)
            result = dict(status="done", **metrics)
        except Exception as exc:
            site = traceback.extract_tb(exc.__traceback__)[-1]
            result = dict(
                status="error",
                kind=type(exc).__name__,
                site=f"{Path(site.filename).name}:{site.lineno}",
                stage=trial.events[-1]["stage"] if trial.events else "setup",
            )
        result.update(
            learning=trial.learned,
            responses=trial.responses,
            loaded=trial.loaded,
            selection_errors=trial.selection_errors,
        )
        write(folder / "result.json", result)
        print(name, result, flush=True)
        return name, result

    return dict(await asyncio.gather(*(one(name, data) for name, data in jobs.items())))
