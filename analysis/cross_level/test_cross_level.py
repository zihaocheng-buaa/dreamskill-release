"""Synthetic and loopback checks for the mixed-level runner."""

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
from board import Meter, snapshot
from dreamskill_eval import Experiment
from dreamskill_eval.evidence import Journal
from dreamskill_eval.selection import CheckedCase, Selection
from eval.dataset import read_json
from mixed import MixedEnv, execute, job_row
from results import mixed_score, pooled, summary
from study import Group, check_roles, parallel_models, sample
from tests.eval.helpers import (
    LocalOpenAIServer,
    chat_completion,
    is_user_request,
    l1_user_card,
    ok_sim_and_judge_handler,
    write_l1_dataset,
)
from tests.eval.test_l2_implicit_protocol import _write_l2_dataset
from tests.eval.test_l3_env_and_scoring import USER, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo
from tests.integration.learning_cases import create, decisions, draft, selection, skip
from tests.runtime.material import model_input

__all__ = ["agentdojo_repo", "l3_dataset"]


def test_reference_role_policy():
    flash = dict(model="deepseek-v4.1-flash-tencent", temperature=1.0, thinking=False,
                 reasoning_effort=None, max_completion_tokens=12000)
    judge = dict(flash, thinking=None, reasoning_effort="high", max_completion_tokens=65536)
    roles = dict(method=flash, simulator=flash, rubric_check=judge)
    check_roles(roles)
    with pytest.raises(ValueError, match="method"):
        check_roles(dict(roles, method=dict(flash, model="Qwen4-35B-A3B")))
    with pytest.raises(ValueError, match="rubric_check"):
        check_roles(dict(roles, rubric_check=flash))
    with pytest.raises(ValueError, match="simulator"):
        check_roles(dict(roles, simulator=judge))


def test_randomization():
    roster = [Selection(level=level, user_id=f"p{level}_{n}") for level in (1, 2, 3) for n in range(10)]
    groups = sample(roster)
    assert groups == sample(list(reversed(roster)))
    assert [[c.level for c in members] for members in groups.values()] == [[1, 2, 3]] * 2
    assert len({c.user_id for members in groups.values() for c in members}) == 6
    with pytest.raises(ValueError):
        sample(roster[:-1])


def test_mixed_order_and_restore():
    cases = tuple(
        CheckedCase(level, str(level), tuple(f"a{level}_{i}" for i in range(n)), (f"b{level}",), 0, False)
        for level, n in enumerate((30, 34, 35), 1)
    )
    group = Group("A", cases)
    levels = group.routes()
    assert len(group.learning_session_ids) == 99
    for case in cases:
        assert (
            tuple(s for s in group.learning_session_ids if levels[s] == case.level) == case.learning_session_ids
        )
    with pytest.raises(ValueError):
        Group("duplicate", (cases[0], cases[0])).routes()

    class Env:
        def restore_sessions(self, source, completed):
            self.source = source
            self.completed = completed

    envs = {level: Env() for level in (1, 2, 3)}
    env = MixedEnv(group, envs)
    with pytest.raises(ValueError):
        env.restore_sessions(Path("environment"), ["b1"])
    with pytest.raises(ValueError):
        asyncio.run(env.next_session(phase="terminal"))
    env.restore_sessions(Path("environment"), [*group.learning_session_ids, "b1"])
    assert env.cursor == {"learning": 99, "terminal": 1}
    for c in cases:
        assert envs[c.level].source == Path(f"terminal/L{c.level}/000/environment")
        assert envs[c.level].completed == list(c.learning_session_ids) + (["b1"] if c.level == 1 else [])


def test_pooled_scores_and_incomplete_control():
    x = dict(
        method="dreamskill",
        group="A",
        level=1,
        hit=1,
        applicable=1,
        turn_sum=1,
        scored=1,
    )
    y = dict(x, group="B", hit=1, applicable=9, turn_sum=9, scored=3)
    assert pooled([x, y], 2) == (20.0, 2.5)
    assert pooled([x, dict(y, scored=None)], 2) is None
    rows = [r for r in summary([x], [x, y]) if r["method"] == "DreamSkill" and r["group"] == "All"]
    assert [r["L1 FSR"] for r in rows] == ["", "20.00", ""]
    assert all(r["Overall Turns"] == "" for r in rows)


@pytest.mark.parametrize(
    "method, options, fail_first",
    [
        ("full_history", {"max_history_tokens": 32768}, False),
        ("full_history", {"max_history_tokens": 32768}, True),
        ("naive_rag", {}, False),
        ("mem0", {}, False),
        ("skillnet_dsh", {"source": "trajectory", "on_invalid_metadata": "skip"}, False),
        (
            "dreamskill",
            {"decision_mode": "joint_history", "verification": {"enabled": False}},
            False,
        ),
    ],
)
def test_real_three_environments(tmp_path, l3_dataset, monkeypatch, method, options, fail_first):
    monkeypatch.setenv("MIXED_FIXTURE_KEY", "loopback-only")
    sessions = [
        dict(
            session_id="learn-A",
            phase="learning",
            initial_prompt="Record the violet marker.",
        ),
        dict(session_id="test-A", phase="terminal", initial_prompt="First terminal only."),
    ]
    width = 24 if method == "full_history" and not fail_first else 4
    sessions.extend(
        dict(session_id=f"test-{i}", phase="terminal", initial_prompt=f"Private to test {i}.")
        for i in range(width - 3)
    )
    write_l1_dataset(
        tmp_path / "L1",
        user_id="synthetic_A",
        learning_sessions=sessions[:1],
        terminal_sessions=sessions[1:],
        user_cards=[l1_user_card(s["session_id"]) for s in sessions],
        rubrics=[
            dict(
                session_id=s["session_id"],
                session_kind=k,
                active_facts=[],
                rubric_items=[
                    dict(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Answer.",
                        applies_when=None,
                    )
                ],
            )
            for s, k in zip(sessions, ["ordinary"] + ["reuse"] * (len(sessions) - 1), strict=True)
        ],
    )
    _write_l2_dataset(tmp_path / "L2")
    l3_dataset.rename(tmp_path / "L3")
    requests = []
    updates = []
    terminal = []
    gate = asyncio.Event()
    arrivals = []
    send = httpx.AsyncClient.send

    async def concurrent_send(client, request, **kwargs):
        if method == "full_history" and "terminal" in job and not gate.is_set():
            assert job["frozen_version"] and job["completed"] == list(group.learning_session_ids)
            payload = json.loads(request.content)
            assert payload["model"] == "pa"
            arrivals.append(payload["messages"][-1]["content"])
            if len(arrivals) == width:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=15)
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", concurrent_send)

    def reply(body):
        judge = body["model"] != "pa" and not is_user_request(body)
        assert body.get("reasoning_effort") == ("high" if judge else None)
        assert body.get("thinking") == (None if judge else {"type": "disabled"})
        assert body["temperature"] == 1
        assert body["max_tokens"] == (65536 if judge else 12000)
        if body["model"] != "pa":
            return ok_sim_and_judge_handler(body)
        schema = body.get("response_format", {}).get("json_schema", {}).get("name")
        if body.get("tool_choice") == "required":
            schema = body["tools"][0]["function"]["name"]
        if method == "dreamskill" and schema:
            payload = model_input(body)
            if schema == "DecisionOutput":
                ref = payload["sessions"][0]["messages"][0]["message_id"]
                result = decisions(skip() if updates else create(ref=ref))
                updates.append(schema)
            elif schema == "CandidateDraft":
                result = draft()
            else:
                assert schema == "SelectionReview"
                result = selection([payload["skill_catalog"][0]["skill_id"]])
            if body.get("tool_choice") != "required":
                return chat_completion(json.dumps(result), model="pa")
            response = chat_completion("", model="pa", finish_reason="tool_calls")
            response["choices"][0]["message"]["tool_calls"] = [
                {
                    "type": "function",
                    "id": "structured",
                    "function": {"name": schema, "arguments": json.dumps(result)},
                }
            ]
            return response
        if method == "mem0" and body.get("response_format", {}).get("type") == "json_object":
            return chat_completion('{"facts":[]}', model="pa")
        if method == "skillnet_dsh" and "Skill_Candidate_Metadata" in json.dumps(body):
            updates.append("metadata")
            return chat_completion("<Skill_Candidate_Metadata>[]</Skill_Candidate_Metadata>", model="pa")
        requests.append(body)
        if "terminal" in job:
            terminal.append(json.dumps(body))
            if fail_first and "First terminal only" in terminal[-1]:
                return 400, {"error": {"message": "synthetic failure"}}
        if body.get("tools") and body["messages"][-1]["role"] != "tool":
            response = chat_completion("", model="pa", finish_reason="tool_calls")
            response["choices"][0]["message"]["tool_calls"] = [
                {
                    "type": "function",
                    "id": "fixture_call",
                    "function": {"name": "get_current_day", "arguments": "{}"},
                }
            ]
            return response
        return chat_completion("Done.", model="pa")

    root = tmp_path / "run"
    with LocalOpenAIServer(reply) as server:
        settings = dict(
            api_key_env="MIXED_FIXTURE_KEY",
            base_url=server.base_url,
            max_retries=0,
            trust_env=False,
            temperature=1.0,
        )
        exp = Experiment.model_validate(
            dict(
                dataset="fixture",
                dataset_dir=tmp_path,
                output_dir=root,
                cases=[dict(level=i, user_id=u) for i, u in enumerate(("synthetic_A", "u_sched", USER), 1)],
                methods={method: options},
                models=dict(
                    method=dict(model="pa", thinking=False, max_completion_tokens=12000, **settings),
                    simulator=dict(model="test-model", thinking=False, max_completion_tokens=12000, **settings),
                    rubric_check=dict(model="test-model", reasoning_effort="high", max_completion_tokens=65536, **settings),
                ),
            )
        )
        check = exp.check()
        assert check.ok, check.errors
        group = Group("A", check.cases)
        exp = exp.model_copy(update={"models": parallel_models(exp.models, [group])})
        assert {cfg.concurrency for cfg in exp.models.roles().values()} == {width}
        job = job_row(method, group)
        log = Journal(root, job, None, ("loopback-only",))
        asyncio.run(execute(exp, check.methods[method], group, log))
        if method == "full_history":
            assert len(set(arrivals)) == width, (arrivals, job["errors"])
        if fail_first:
            assert job["status"] == "failed"
            assert job["unexecuted"] == ["test-A"]
            assert job["terminal"]["test-A"]["status"] == "failed"
            assert sum(t["status"] == "completed" for t in job["terminal"].values()) == width - 1
            assert sum("First terminal only" in req for req in terminal) == 1
            return
        assert job["status"] == "completed", (
            job["errors"],
            (log.directory / "failures.jsonl").read_text()[-1500:],
        )
    assert job["completed"] == list(group.learning_session_ids + group.terminal_session_ids)
    assert read_json(log.directory / "checkpoint.json")["frozen_version"] == job["frozen_version"]
    assert all(mixed_score(root, job, c)["scored"] == len(c.terminal_session_ids) for c in group.cases)
    assert {t["version"] for t in job["terminal"].values()} == {job["frozen_version"]}
    calls = [json.loads(line) for line in (log.directory / "calls.jsonl").read_text().splitlines()]
    assert len([c for c in calls if c["sent"]]) == len(server.requests)
    meter = Meter()
    meter.read(log.directory / "calls.jsonl")
    assert meter.count["requests"] == len(server.requests)
    assert {c["session_id"] for c in calls if c["phase"] == "terminal"} == set(job["terminal"])
    assert any(any(m["role"] == "tool" for m in req["messages"]) for req in requests)
    if method in ("dreamskill", "skillnet_dsh"):
        assert len(updates) == len(group.learning_session_ids)
    for payload in terminal:
        if method == "full_history":
            assert all(s in payload for s in ("violet marker", "thesis kickoff", "calendar event"))
        if method == "dreamskill":
            assert "short executive takeaway" in payload
        assert not any(s in payload for s in ("synthetic_A", "u_sched", "u_l3", "learn-A"))
    assert sum("First terminal only" in payload for payload in terminal) == 1
    for i in range(width - 3):
        assert sum(f"Private to test {i}." in payload for payload in terminal) == 1


def test_live_dashboard(tmp_path):
    prep = tmp_path / "prepared"
    prep.mkdir()
    plan = dict(design=dict(methods=["full_history"], groups=["A", "B"]),
                roster=[dict(group=g, level=1, learning=1, terminal=1) for g in "AB"])
    (prep / "plan.json").write_text(json.dumps(plan))
    (prep / "independent.csv").write_text(
        "method,group,level,hit,applicable,turn_sum,scored\nfull_history,A,1,1,2,3,1\nfull_history,B,1,0,2,4,1\n"
    )
    meters = {}
    assert snapshot(tmp_path, meters)["status"] == "waiting"
    root = tmp_path / "runs" / "study"
    (root / "A").mkdir(parents=True)
    task = {"level": 1, "status": "running"}
    jobs = [dict(method="full_history", user_id=g, directory=g, status="running",
                 completed=["learn"], terminal={"test": task}) for g in "AB"]
    run = dict(plan=plan, trajectories=jobs, status="running", pid=os.getpid())
    (root / "run.json").write_text(json.dumps(run))
    path = root / "A/calls.jsonl"
    call = dict(sent=True, started_at="2026-12-21T09:59:00Z", latency_ms=100, attempt=1,
                outcome_unknown=False, status="succeeded", cached_input_tokens=500000,
                usage=dict(status="complete", input_tokens=1000000, output_tokens=100000))
    path.write_text(json.dumps(call) + "\n" + json.dumps(dict(call, started_at="2026-12-21T10:00:00Z")))
    first = snapshot(tmp_path, meters)
    assert first["totals"]["yuan"] == pytest.approx(1.82)
    assert first["jobs"][0]["active"] == 1
    assert first["scores"][1]["L1 FSR"] == ""
    with path.open("a") as f:
        f.write("\n" + json.dumps(dict(call, usage=dict(status="missing"), status="failed",
                                    outcome_unknown=True, attempt=2)) + "\n")
    task.update(status="completed", score=dict(hit=1, applicable=2, turn_sum=2, scored=1))
    for job in jobs:
        job.update(status="completed", completed=["learn", "test"])
    run.update(status="completed")
    (root / "run.json").write_text(json.dumps(run))
    result = snapshot(tmp_path, meters)
    assert snapshot(tmp_path, meters)["totals"] == result["totals"]
    assert result["totals"]["yuan"] == pytest.approx(2.73)
    assert result["totals"]["requests"] == 3
    assert all(result["totals"][key] == 1 for key in ("errors", "unknown", "missing", "retries"))
    assert result["scores"][1]["L1 FSR"] == "50.00"
    assert result["scores"][2]["L1 FSR"] == "25.00"
    assert result["scores"][1]["Overall FSR"] == ""
