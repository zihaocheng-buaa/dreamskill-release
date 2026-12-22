"""Exercise the installed AutoSkill SDK through real HTTP, feedback, commits and frozen reads."""

import asyncio
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import pytest

from tests.dreamskill_eval.test_resume import resume_after_learning

from dreamskill_eval import Experiment
from dreamskill_eval.discovery import check_method
from dreamskill_eval.methods.autoskill import Method, Settings
from tests.eval import helpers as wire
from tests.dreamskill_eval.test_run import rows
from tests.eval.helpers import l1_user_card, ok_sim_and_judge_handler, write_l1_dataset
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server

_QUERY = "gallery visit availability reservation"
_LEARN = "Draft a gallery visit recommendation for our group. Check availability first."
_NEW = "Help plan a new gallery visit for the weekend."
_FEEDBACK = [
    "Correction one: for gallery visits, say that availability is unverified when the lookup fails.",
    "Correction two: for gallery visits, ask me to confirm the exact slot before any reservation.",
    "Thanks, that works for me.",
]
_ANSWERS = [
    "I suggest the East gallery at 14:00. I can reserve it.",
    "Gallery availability is unverified. I can reserve a slot if one opens.",
    "Gallery availability is unverified. After I verify a slot, I will ask you to confirm it before booking.",
]
_FIRST = "State availability is unverified when a lookup fails."
_SECOND = _FIRST + " Ask for confirmation of the exact slot before any reservation."
_TEMP = "Check the temporary gallery pass."
_SDK = pytest.mark.skipif(
    not all(find_spec(name) for name in Method.requires) or not os.getenv("DREAMSKILL_MINILM_DIR"),
    reason="Requires the optional AutoSkill wheel, sentence-transformers and DREAMSKILL_MINILM_DIR",
)


def test_declaration_is_offline_and_checks_window_and_embedding(monkeypatch):
    monkeypatch.delenv("DREAMSKILL_MINILM_DIR", raising=False)
    checked = check_method("autoskill", {})
    assert checked.settings == Settings()
    missing = [name for name in Method.requires if find_spec(name) is None]
    if missing:
        assert checked.errors == tuple(f"missing dependency {name}" for name in missing)
    else:
        assert any("DREAMSKILL_MINILM_DIR" in error for error in checked.errors)
    assert any("extract_turn_limit" in error for error in check_method("autoskill", {"extract_turn_limit": 0}).errors)


def _experiment(root, url, retries=0):
    sessions = [("a", "teach_or_evolve"), ("b", "reuse"), ("c", "reuse")]
    write_l1_dataset(
        root / "L1", user_id="p",
        learning_sessions=[{"session_id": "a", "phase": "learning", "initial_prompt": _LEARN}],
        terminal_sessions=[{"session_id": sid, "phase": "terminal", "initial_prompt": _NEW} for sid in "bc"],
        user_cards=[l1_user_card(sid) for sid, _ in sessions],
        rubrics=[{
            "session_id": sid, "session_kind": kind, "active_facts": [],
            "rubric_items": [
                {"item_id": "t", "category": "task", "requirement": "Plan the visit.",
                 "source_session_ids": [], "applies_when": None},
                {"item_id": "p", "category": "personalization", "requirement": "Ask before booking.",
                 "source_session_ids": ["a"], "applies_when": None},
            ],
        } for sid, kind in sessions],
    )
    config = root / "local.json"
    config.write_text(json.dumps({
        "dataset": "local", "dataset_dir": ".", "output_dir": "runs", "methods": {"autoskill": {}},
        "cases": [{"level": 1, "user_id": "p"}],
        "models": {
            role: {"model": model, "base_url": url, "api_key_env": "LOCAL_AUTOSKILL_TEST",
                   "max_retries": retries, "thinking": False}
            for role, model in (("method", "pa"), ("simulator", "test-model"))
        },
    }))
    return Experiment.load(config)


def _simulate(body):
    data = wire.material(body)
    if wire.schema_name(body) is None:
        goal = wire.reply_goal(data)
        return chat_completion(goal)
    turn = wire.turn_number(data)
    if turn == 3:
        return ok_sim_and_judge_handler(body)
    return chat_completion({
        "item_checks": [{"item_id": item["item_id"], "reason": "Revise", "status": "fail"}
                        for item in wire.rubric_items(data)],
        "selected_item_id": "t", "rubric_feedback": _FEEDBACK[turn - 1],
    })


def _skill(prompt):
    return {
        "name": "gallery-visit-reservation", "description": "Plan gallery visit availability and reservation for a group.",
        "prompt": prompt, "triggers": [_QUERY], "tags": ["gallery", "visit", "availability", "reservation"],
        "confidence": 0.99,
    }


class _Control:
    """Hold the first extraction or the second answer until the specified observable event."""

    def __init__(self, root, mode):
        self.root = root
        self.mode = mode
        self.started = Event()
        self.release = Event()
        self.payloads = []
        self.answers = []

    def __call__(self, request):
        body = request.body
        if body["model"] == "test-model":
            return JsonResponse(_simulate(body))
        system = body["messages"][0]["content"]
        user = body["messages"][-1]["content"]
        if "retrieval query rewriter" in system:
            reply = _QUERY
        elif "Skill Extractor" in system.splitlines()[0]:
            payload = json.loads(user)
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                self.started.set()
                if self.mode in ("cancel", "delayed"):
                    assert self.release.wait(10)
                if self.mode == "unavailable":
                    return JsonResponse({"error": {"message": "Unavailable"}}, status=503)
                if self.mode == "invalid":
                    return JsonResponse(chat_completion({"skills": "not an array"}, model="pa"))
            turn = len(payload["messages"]) // 2
            text = [_FIRST, _SECOND, None][turn - 1] if payload["messages"][0]["content"] == _LEARN else _TEMP
            reply = {"skills": [_skill(text)] if text else []}
        elif "Skill Set Manager" in system:
            reply = {"action": "add", "target_skill_id": None, "reason": "New routine"}
        elif "Skill Merger" in system:
            reply = _skill(_TEMP if _TEMP in user else _SECOND)
        elif "skill selector" in system:
            reply = {"use_skills": False, "selected_skill_ids": [], "reason": "Empty selection"}
        elif "skill-usage auditor" in system:
            data = json.loads(user.split(".DATA:\n")[1])
            reply = {"skills": [{"id": row["id"], "used": True, "relevant": True} for row in data["skills"]]}
        else:
            self.answers.append(body["messages"])
            if len(self.answers) == 2 and self.mode == "ready":
                journal, = self.root.glob("runs/*/trajectories/*/decisions.jsonl")
                deadline = monotonic() + 10
                while '"decision": "add"' not in journal.read_text() and monotonic() < deadline:
                    sleep(0.01)
            if len(self.answers) == 3 and self.mode == "delayed":
                self.release.set()
            reply = _ANSWERS[(len(self.answers) - 1) % 3]
        return JsonResponse(chat_completion(reply, model="pa"))


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("LOCAL_AUTOSKILL_TEST", uuid4().hex)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


@_SDK
@pytest.mark.parametrize("mode", ["select", "empty", "malformed", "missing", "tags"])
def test_sdk_array_replies(tmp_path, local, mode):
    control = _Control(tmp_path, mode)

    def handler(request):
        body = request.body
        if body["model"] == "test-model":
            return JsonResponse(ok_sim_and_judge_handler(body))
        system = body["messages"][0]["content"].splitlines()[0]
        if "skill selector" in system:
            data = json.loads(body["messages"][-1]["content"].split(".DATA:\n")[1])
            return JsonResponse(chat_completion([data["candidates"][0]["id"]], model="pa"))
        if "Skill Extractor" in system and mode != "select":
            replies = {
                "empty": [], "malformed": "[", "missing": {"skills": [{}]},
                "tags": [{"name": "Note", "prompt": "Use", "tags": 42}],
            }
            return JsonResponse(chat_completion(replies[mode], model="pa"))
        return control(request)

    with local_openai_server(handler) as (url, _):
        result = asyncio.run(_experiment(tmp_path, url, retries=3).run())
    row, = result.trajectories
    root = result.run_dir / row["directory"]
    decisions = [r["data"] for r in rows(root, "decisions")]
    job, = [d["data"] for d in decisions if d["kind"] == "autoskill_extraction"]
    if mode in ("malformed", "missing", "tags"):
        assert result.ok and job["decision"] == "skipped" and job["available_ns"] is None
        assert row["initial_version"] == row["frozen_version"]
        calls = [r for r in rows(root, "calls") if r["role"] == "autoskill_extract"]
        assert [r["attempt"] for r in calls] == [1, 2, 3, 4]
        return
    assert result.ok, row["errors"]
    if mode == "empty":
        assert job["decision"] == "empty" and row["initial_version"] == row["frozen_version"]
    else:
        selection = [d["data"] for d in decisions if d["kind"] == "autoskill_selection"][1]
        assert selection["model_ids"] == selection["injected_ids"] == [job["id"]]
        assert selection["system"] == control.answers[1][1]["content"]


@_SDK
@pytest.mark.parametrize("mode", ["ready", "delayed"])
def test_real_windows_selection_usage_and_terminal_isolation(tmp_path, local, mode):
    control = _Control(tmp_path, mode)
    with local_openai_server(control) as (url, requests):
        exp = _experiment(tmp_path, url)
        result = resume_after_learning(exp) if mode == "ready" else asyncio.run(exp.run())
    row, = result.trajectories
    assert result.ok, row["errors"]
    root = result.run_dir / row["directory"]
    calls = rows(root, "calls")
    versions = rows(root, "versions")
    decisions = rows(root, "decisions")
    method_inputs = [r.body for r in requests if r.body["model"] == "pa"]
    (tmp_path / "method-requests.json").write_text(json.dumps(method_inputs, indent=2))
    assert all(r.body["thinking"] == {"type": "disabled"} for r in requests)
    assert sorted(c["request"]["sha256"] for c in calls) == sorted(
        sha256(json.dumps(r.body, sort_keys=True, separators=(",", ":")).encode()).hexdigest() for r in requests
    )
    assert [v["stage"] for v in versions] == [
        "init", "open_session", "learn_session", "freeze", "open_session", "open_session",
    ]
    assert versions[2]["data"]["receipt"]["decision"] == "commit"
    assert row["initial_version"] != row["frozen_version"] == versions[2]["data"]["receipt"]["version"]

    def records(kind, sid="a"):
        return [d["data"]["data"] for d in decisions
                if d["session_id"] == sid and d["data"]["kind"] == "autoskill_" + kind]

    windows = records("window")
    jobs = records("extraction")
    retrievals = records("retrieval")
    assert [job["decision"] for job in jobs] == ["add", "merge", "empty"]
    assert [job.get("version") for job in jobs] == ["0.1.0", "0.1.1", None]
    assert jobs[1]["id"] == jobs[0]["id"]
    assert [len(x["messages"]) for x in control.payloads] == [3, 5, 7, 3, 5, 3, 5]
    for i, (window, job) in enumerate(zip(windows, jobs, strict=True)):
        assert window["job_id"] == job["job_id"]
        assert window["scheduled_ns"] <= job["started_ns"] <= job["completed_ns"]
        assert window["messages"] == control.payloads[i]["messages"]
        assert [m["content"] for m in window["messages"][-2:]] == [_ANSWERS[i], _FEEDBACK[i]]
        if i < 2:
            assert retrievals[i + 1]["retrieved_ns"] <= window["scheduled_ns"]
            assert job["completed_ns"] <= job["available_ns"] <= jobs[i + 1]["started_ns"]
    assert windows[2]["retrieval"] is None and jobs[2]["available_ns"] is None
    assert not retrievals[0]["hits"] and not retrievals[1]["hits"]
    assert len(control.answers) == 9
    assert all("AutoSkill Skills" not in str(answer) for answer in control.answers[:2])
    if mode == "ready":
        hit, = retrievals[2]["hits"]
        assert hit["version"] == "0.1.0" and 0.4 < hit["score"] < 1.0
        assert jobs[0]["available_ns"] <= retrievals[2]["retrieved_ns"]
        assert control.payloads[1]["retrieved_reference"]["score"] == hit["score"]
        assert _FIRST in str(control.answers[2]) and _SECOND not in str(control.answers[2])
    else:
        assert not retrievals[2]["hits"] and "AutoSkill Skills" not in str(control.answers[2])
        assert jobs[0]["available_ns"] > windows[1]["scheduled_ns"]
    assert control.answers[3] == control.answers[6]
    for sid, index in (("b", 3), ("c", 6)):
        selection = records("selection", sid)[0]
        assert selection["model_ids"] == [] and selection["injected_ids"] == [jobs[0]["id"]]
        assert records("retrieval", sid)[0]["version"] == row["frozen_version"]
        assert records("extraction", sid)[0]["version"] == "0.1.2"
        assert selection["system"] == control.answers[index][1]["content"]
        assert _SECOND in selection["system"] and _TEMP not in selection["system"]
        assert records("usage", sid)[0]["updated"] == 1
    assert [c["turn"] for c in calls if c["role"] == "autoskill_extract" and c["phase"] == "learning"] == [1, 2, 3]
    for bucket, count in {
        "learning_answer": 6 + (mode == "ready"), "learning_update": 5 + (mode == "ready"),
        "terminal": 32, "environment": 15,
    }.items():
        assert row["costs"][bucket]["calls"] == count
        assert row["costs"][bucket]["status"] == "complete"


@_SDK
def test_retry_only_invalid_extraction(tmp_path, local):
    control = _Control(tmp_path, "invalid")
    with local_openai_server(control) as (url, _):
        result = asyncio.run(_experiment(tmp_path, url, retries=3).run())
    assert result.ok
    assert control.payloads[0] == control.payloads[1] != control.payloads[2]
    row, = result.trajectories
    assert row["initial_version"] != row["frozen_version"]


@_SDK
@pytest.mark.parametrize("mode", ["unavailable", "cancel"])
def test_interrupted_jobs_never_publish(tmp_path, local, mode):
    control = _Control(tmp_path, mode)

    async def run(url):
        task = asyncio.create_task(_experiment(tmp_path, url).run())
        if mode == "cancel":
            assert await asyncio.to_thread(control.started.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        else:
            assert not (await task).ok

    with local_openai_server(control) as (url, requests):
        try:
            asyncio.run(run(url))
        finally:
            control.release.set()
    root, = tmp_path.glob("runs/*/trajectories/*")
    assert [r["stage"] for r in rows(root, "versions")] == ["init", "open_session"]
    updates = [r["data"]["data"] for r in rows(root, "decisions") if r["data"]["kind"] == "autoskill_extraction"]
    assert updates[0]["decision"] == ("cancelled" if mode == "cancel" else "failed")
    assert all(u["available_ns"] is None for u in updates)
    assert len(control.payloads) == 1
    assert not list(tmp_path.glob("runs/*/workspaces/*/*"))
