"""Exercise all six policies with synthetic documents and a loopback-only model."""

import asyncio
from collections import Counter
import json
from pathlib import Path

import pytest

from dreamskill.prompts.ablation import CONTEXT_APPLICATION, CONTEXT_SELECTION, MEMORY_GENERATION
from dreamskill_eval import Experiment, Report
from tests.eval.helpers import (
    LocalOpenAIServer, chat_completion, l1_user_card, ok_sim_and_judge_handler, write_l1_dataset,
)
from tests.integration.learning_cases import create, decisions, draft, skip
from tests.runtime.material import model_input


CONFIG = Path(__file__).resolve().parents[2] / "experiments/l123-r3-ablations.yaml"


def setup_study(root, url, *, pair_only=False, repeats=1, terminals=('test',)):
    sessions = ["first", "second", *terminals]
    write_l1_dataset(
        root / "L1", user_id="p",
        learning_sessions=[
            {"session_id": sid, "phase": "learning", "initial_prompt": f"Open my {sid} report with a takeaway."}
            for sid in sessions[:2]
        ],
        terminal_sessions=[
            {"session_id": sid, "phase": "terminal", "initial_prompt": f"Write an executive report for {sid}."}
            for sid in terminals
        ],
        user_cards=[l1_user_card(sid) for sid in sessions],
        rubrics=[{
            "session_id": sid, "session_kind": "reuse" if sid in terminals else "teach_or_evolve", "active_facts": [],
            "rubric_items": [
                {"item_id": "t", "category": "task", "requirement": "Write a report.",
                 "source_session_ids": [], "applies_when": None},
                {"item_id": "p", "category": "personalization", "requirement": "Lead with the takeaway.",
                 "source_session_ids": ["first"], "applies_when": None},
            ],
        } for sid in sessions],
    )
    methods = Experiment.load(CONFIG).methods
    methods["without_iteration"] = {**methods["full"], "ablation": {"variant": "one_shot"}}
    if pair_only:
        methods = {key: methods[key] for key in ("without_selection", "full")}
    methods["without_selection"]["ablation"]["min_score"] = 0
    path = root / "fixture.yaml"
    path.write_text(json.dumps({
        "dataset": "local", "dataset_dir": ".", "output_dir": "runs", "methods": methods,
        "cases": [{"level": 1, "user_id": "p"}], "repeats": repeats, "concurrency": 4,
        "models": {
            role: {"model": model, "base_url": url, "api_key_env": "STUDY_KEY",
                   "max_retries": 0, "thinking": False}
            for role, model in (("method", "pa"), ("simulator", "test-model"))
        },
    }))
    return Experiment.load(path)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("STUDY_KEY", "fixture-value")
    requests = []

    def model(body):
        if body["model"] != "pa":
            return ok_sim_and_judge_handler(body)
        schema = body.get("response_format", {}).get("json_schema", {}).get("name")
        requests.append((schema, body["messages"]))
        if schema in {"DecisionOutput", "AdditionsOnly", "DirectOutput"}:
            material = model_input(body)
            ref = next(iter(material["user_evidence"]))
            item = skip() if material["skills"] else create("Reports", ref)
            if schema == "DirectOutput":
                item.pop("requirements")
                item["draft"] = draft() if item["operation"] == "create" else None
                result = {"updates": [item]}
            else:
                result = decisions(item)
        elif schema == "CandidateDraft":
            result = draft()
        elif schema == "SelectionReview":
            result = {"skill_ids": ["reports"]}
        else:
            assert schema is None
            return chat_completion("A short executive takeaway.", model="pa")
        return chat_completion(json.dumps(result), model="pa")

    with LocalOpenAIServer(model) as server:
        yield server.base_url, requests


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("parallel", [False, True])
def test_all_six_paths_share_prompts_and_bill_only_new_sessions(tmp_path, provider, parallel):
    url, requests = provider
    study = setup_study(tmp_path, url)
    study = study.model_copy(update={"parallel_tests": parallel})
    plan = study.check().to_dict()
    assert plan["ok"], plan["errors"]
    assert plan["total"] == {"trajectories": 6, "learning": 10, "terminal": 6, "interactions": 16}
    assert plan["methods"]["without_selection"]["planned"]["reused_learning"] == 2
    progress = []
    run = asyncio.run(study.run(progress=progress.append))
    assert run.ok, [(r["method"], r["errors"]) for r in run.trajectories]
    assert progress[-1]["completed_sessions"] == progress[-1]["total_sessions"] == 16
    report = Report.open(run).to_dict()
    assert report["ok"]
    assert report["overall"]["learning"]["completed"] == 10
    assert report["overall"]["terminal"]["completed"] == 6
    assert report["methods"]["without_selection"]["overall"]["learning"]["planned"] == 0
    assert [event["completed"] for event in progress if event["method"] == "without_selection"][-1] == 1
    assert Counter(schema for schema, _ in requests) == {
        "DecisionOutput": 5, "DirectOutput": 2, "AdditionsOnly": 2, "CandidateDraft": 4,
        "SelectionReview": 9, None: 16,
    }
    decisions_seen = [m for name, m in requests if name == "DecisionOutput"]
    assert len({m[0]["content"] for m in decisions_seen if "second report" not in str(m)}) == 1
    assert sum("first report" in str(m) and "second report" in str(m) and "Session: S2" in str(m)
               for m in decisions_seen) == 1
    assert sum(m[0]["content"].startswith(MEMORY_GENERATION) for _, m in requests) == 1
    assert all(m[0]["content"].startswith(CONTEXT_SELECTION) and "# Personal records" in m[1]["content"]
               for name, m in requests if name == "SelectionReview")
    assert sum(any(part["content"] == CONTEXT_APPLICATION for part in m)
               for name, m in requests if name is None) == 10
    rows = {r["method"]: r for r in run.trajectories}
    source, paired = rows["full"], rows["without_selection"]
    assert paired["learning_source"]["directory"] == source["directory"]
    assert paired["workspace"] != source["workspace"]
    assert paired["frozen_version"] == source["frozen_version"]
    assert not list((run.run_dir / paired["workspace"] / "runs").glob("learn-*"))
    path = run.run_dir / paired["directory"]
    calls = [json.loads(line) for line in (path / "calls.jsonl").read_text().splitlines()]
    assert calls and all(c["phase"] == "terminal" and c["session_id"] == "test" for c in calls)
    assert len((path / "events.jsonl").read_text().splitlines()) < len(
        (run.run_dir / source["directory"] / "events.jsonl").read_text().splitlines()
    )


def test_pair_requires_exactly_one_matching_source(tmp_path, provider):
    url, requests = provider
    study = setup_study(tmp_path, url, pair_only=True)
    paired, full = study.methods.values()
    for methods in (
        {"paired": paired}, {"paired": paired, "source": full, "another": full},
        {"paired": paired, "source": dict(full, max_repair_attempts=1)},
    ):
        checked = study.model_copy(update={"methods": methods}).check()
        assert any("exactly one matching Full" in e for e in checked.errors)
    assert not requests


@pytest.mark.parametrize("parallel", [False, True])
def test_pair_obeys_inspection_and_resumes_each_repeat_independently(tmp_path, provider, parallel):
    url, requests = provider
    study = setup_study(tmp_path, url, pair_only=True, repeats=2)
    study = study.model_copy(update={"parallel_tests": parallel})

    async def inspect(root, row):
        assert row["method"] == "full"
        return True

    def interrupt(event):
        if event["method"] == "without_selection" and event["repeat"] == 1 and event["stage"] == "session_completed":
            raise RuntimeError("stop after the confirmed test response")

    first = asyncio.run(study.run(after_first=inspect, progress=interrupt))
    assert not first.ok
    assert [row["status"] for row in first.trajectories] == ["completed", "completed", "failed", "completed"]
    count = len(requests)
    resumed = asyncio.run(study.run(after_first=inspect, resume=first.run_dir))
    assert resumed.ok and Report.open(resumed).ok
    assert len(requests) == count
    sources = {step["repeat"]: step for step in resumed.trajectories if step["method"] == "full"}
    refs = set()
    for row in resumed.trajectories[2:]:
        source = sources[row["repeat"]]
        assert row["learning_source"]["directory"] == source["directory"]
        base = read(resumed.run_dir / source["directory"] / "checkpoint.json")
        paired = read(resumed.run_dir / row["directory"] / "checkpoint.json")
        assert paired["state"]["ablation"] == "bm25"
        assert paired["version"] == base["version"]
        assert paired["person_ref"] == base["person_ref"]
        refs.add(paired["person_ref"])
    assert len(refs) == 2


@pytest.mark.parametrize("parallel", [False, True])
def test_failed_full_never_launches_an_unpaired_test(tmp_path, provider, parallel):
    url, requests = provider
    study = setup_study(tmp_path, url, pair_only=True)
    study = study.model_copy(update={"parallel_tests": parallel})

    def interrupt(event):
        if event["method"] == "full" and event["stage"] == "session_completed":
            raise RuntimeError("stop the reference before freeze")

    first = asyncio.run(study.run(progress=interrupt))
    source, paired = first.trajectories
    assert source["status"] == "failed" and paired["status"] == "unexecuted"
    assert not (first.run_dir / paired["directory"]).exists()
    assert len(requests) == 3
    resumed = asyncio.run(study.run(resume=first.run_dir))
    assert resumed.ok
    assert sum(schema == "CandidateDraft" for schema, _ in requests) == 1
    source, paired = resumed.trajectories
    assert paired["learning_source"]["directory"] == source["directory"]
    assert paired["frozen_version"] == source["frozen_version"]


def test_independent_tests_overlap_from_freeze_and_restore_in_order(tmp_path, provider, monkeypatch):
    from eval import EvalEnv

    url, requests = provider
    ids = ("north", "east", "west")
    study = setup_study(tmp_path, url, pair_only=True, terminals=ids)
    study = study.model_copy(update={"parallel_tests": True, "concurrency": 6})
    entered = Counter()
    gate = asyncio.Event()
    original = EvalEnv.step
    failed = False

    async def step(env, turn, answer):
        nonlocal failed
        if turn.phase == "terminal":
            entered[turn.session_id] += 1
            if sum(entered.values()) == 6:
                gate.set()
            await asyncio.wait_for(gate.wait(), 6)
            if turn.session_id == ids[0] and not failed:
                failed = True
                raise RuntimeError("interrupt a single terminal while others complete")
        return await original(env, turn, answer)

    monkeypatch.setattr(EvalEnv, "step", step)
    first = asyncio.run(study.run())
    assert not first.ok and gate.is_set(), [row["errors"] for row in first.trajectories]
    assert sum(row["status"] == "completed" for row in first.trajectories) == 1
    count = len(requests)
    second = asyncio.run(study.run(resume=first.run_dir))
    assert second.ok, [row["errors"] for row in second.trajectories]
    assert entered == {"north": 3, "east": 2, "west": 2}
    assert len(requests) - count in (1, 2)
    result = Report.open(second).to_dict()
    assert result["ok"] and result["overall"]["terminal"]["completed"] == 6
    for row in second.trajectories:
        assert row["completed"] == ["first", "second", *ids]
        folder = second.run_dir / row["directory"]
        assert read(folder / "checkpoint.json")["completed"] == row["completed"]
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        assert [e["session_id"] for e in events if e["phase"] == "terminal" and e["data"]["kind"] == "user"] == list(ids)
        decisions = [json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()]
        assert [d["session_id"] for d in decisions if d["phase"] == "terminal"] == list(ids)
