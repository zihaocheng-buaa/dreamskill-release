"""Explicit terminal selections across loading, interaction, sealing and offline scoring."""

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from eval import AssistantReply, EvalConfigError, EvalEnv, ModelConfig, RunConfig, SessionEnd, TokenUsage, score_run
from eval.dataset import load_selected_dataset
from tests.eval.helpers import REAL_DATASET_DIR, LocalOpenAIServer, ok_sim_and_judge_handler


LEARN = "pm2:590:s01"
FIRST = "pm2:590:t01"
SECOND = "pm2:590:t02"
RUBRICS = Path("private/rubrics/590.json")


@pytest.fixture
def simulator(monkeypatch):
    monkeypatch.setenv("SELECTION_TEST_KEY", "loopback-only")
    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        yield ModelConfig(model="local", base_url=server.base_url, api_key_env="SELECTION_TEST_KEY"), server.requests


def test_projection_uses_public_order_and_keeps_each_users_own_material():
    selection = {"590": [SECOND, FIRST], "671": ["pm2:671:t02"]}
    other, user = load_selected_dataset(
        REAL_DATASET_DIR, user_ids=["671", "590"], terminal_session_ids=selection,
    )
    for bundle, expected in [(other, ["pm2:671:s01", "pm2:671:t02"]), (user, [LEARN, FIRST, SECOND])]:
        assert [s.session_id for s in bundle.public.all_sessions()] == expected
        assert set(bundle.user_cards) == set(bundle.rubrics) == set(expected)


def test_projection_validates_even_excluded_sessions_and_filters_tool_state(tmp_path):
    root = shutil.copytree(REAL_DATASET_DIR, tmp_path / "dataset")
    public = root / "public/590.json"
    data = json.loads(public.read_text())
    for session in data["terminal_sessions"]:
        session["tools"] = [{"name": "lookup", "description": "Find a file.", "parameters": {"type": "object"}}]
    public.write_text(json.dumps(data))
    path = root / "private/tool_envs/590.json"
    path.parent.mkdir()
    spec = {"backend": "agentdojo", "suite": "workspace", "initial_state": {}}
    entries = [{"session_id": sid, "env_spec": spec} for sid in (FIRST, SECOND)]
    args = dict(level=3, user_ids=["590"], terminal_session_ids={"590": [SECOND]}, verify_tool_backends=False)
    path.write_text(json.dumps({"user_id": "590", "tool_envs": entries}))
    rubrics = json.loads((root / RUBRICS).read_text())
    rubrics["rubrics"][0]["rubric_items"][1]["teaching_note"] = "Keep this style."
    (root / RUBRICS).write_text(json.dumps(rubrics))
    bundle, = load_selected_dataset(root, **args)
    assert list(bundle.tool_envs) == [SECOND]
    path.write_text(json.dumps({"user_id": "590", "tool_envs": entries[1:]}))
    with pytest.raises(EvalConfigError, match=FIRST):
        load_selected_dataset(root, **args)


def test_selection_errors_precede_run_and_model_calls(tmp_path, simulator):
    model, requests = simulator
    for bad in (
        {}, {"671": [FIRST]}, {"590": []}, {"590": FIRST}, {"590": [FIRST, FIRST]},
        {"590": [LEARN]}, {"590": ["unknown"]}, {"590": ["pm2:671:t02"]},
    ):
        with pytest.raises(EvalConfigError, match="terminal"):
            load_selected_dataset(REAL_DATASET_DIR, user_ids=["590"], terminal_session_ids=bad)
        with pytest.raises(ValueError, match="terminal"):
            config = RunConfig(
                dataset_dir=REAL_DATASET_DIR, output_dir=tmp_path / "bad",
                user_ids=["590"], terminal_session_ids=bad, simulator=model,
            )
            asyncio.run(EvalEnv.init(config))
    assert not (tmp_path / "bad").exists()
    assert requests == []


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_plan_execution_usage_and_rubric_only_rescore_agree(tmp_path, simulator, subset, early):
    model, requests = simulator
    run = tmp_path / "run"
    selected = {"590": [SECOND]} if subset else None
    expected = [SECOND] if subset else [FIRST, SECOND]
    config = RunConfig(
        dataset_dir=REAL_DATASET_DIR, output_dir=run, user_ids=["590"],
        terminal_session_ids=selected, simulator=model,
    )
    if selected:
        selected["590"].append(FIRST)
    reply = AssistantReply(content="Delivered.", usage=TokenUsage(calls=1, input_tokens=7, total_tokens=7))

    async def execute():
        env = await EvalEnv.init(config)
        await env.reset("590")
        turn = await env.next_session(phase="learning")
        assert turn.session_id == LEARN
        assert isinstance(await env.step(turn, reply), SessionEnd)
        assert await env.next_session(phase="learning") is None
        for sid in expected:
            turn = await env.next_session(phase="terminal")
            assert turn.session_id == sid
            if early:
                break
            assert isinstance(await env.step(turn, reply), SessionEnd)
        else:
            assert await env.next_session(phase="terminal") is None
        return await env.close()

    report = asyncio.run(execute())
    done = 0 if early else len(expected)
    manifest = json.loads((run / "run.json").read_text())
    assert manifest["format_version"] == "eval-run-v4"
    assert manifest["plan"]["590"]["terminal_session_ids"] == expected
    assert [s["session_id"] for s in manifest["incomplete_sessions"]] == (expected[:1] if early else [])
    assert report.run_status == ("partial" if early else "completed")
    assert report.learning.completed == report.learning.planned == 1
    terminal = report.terminal
    assert (terminal.planned, terminal.completed, terminal.unexecuted) == (len(expected), done, len(expected) - done)
    assert terminal.scored == terminal.passed == done
    assert report.usage.system_terminal_respond.total_tokens == 7 * done
    assert report.usage.simulator_terminal.total_tokens == 30 * done
    relocated = tmp_path / "relocated"
    path = relocated / RUBRICS
    path.parent.mkdir(parents=True)
    data = json.loads((REAL_DATASET_DIR / RUBRICS).read_text())
    data["rubrics"].reverse()
    path.write_text(json.dumps(data))
    rebuilt = asyncio.run(score_run(run, tmp_path / "rebuilt", dataset_dir=relocated))
    assert rebuilt.terminal == terminal
    assert rebuilt.usage == report.usage
    assert len(requests) == 1 + done
    if not subset:
        data["rubrics"].append(dict(data["rubrics"][0], session_id="extra"))
        path.write_text(json.dumps(data))
        with pytest.raises(EvalConfigError, match="1-to-1"):
            asyncio.run(score_run(run, tmp_path / "unexpected", dataset_dir=relocated))


@pytest.fixture
def partial_run(tmp_path, simulator):
    model, _ = simulator
    run = tmp_path / "sealed"
    config = RunConfig(
        dataset_dir=REAL_DATASET_DIR, output_dir=run, user_ids=["671", "590"],
        terminal_session_ids={"671": ["pm2:671:t01"], "590": [FIRST]}, simulator=model,
    )

    async def seal():
        env = await EvalEnv.init(config)
        await env.reset("671")
        turn = await env.next_session(phase="learning")
        assert isinstance(await env.step(turn, AssistantReply(content="Delivered.")), SessionEnd)
        await env.close()

    asyncio.run(seal())
    return run


def test_rescore_checks_even_unexecuted_criteria_before_judging(tmp_path, simulator, partial_run):
    model, requests = simulator
    judge = model.model_copy(update={"model": "local-judge"})
    relocated = tmp_path / "relocated"
    path = relocated / RUBRICS
    shutil.copytree(REAL_DATASET_DIR / RUBRICS.parent, path.parent)
    before = len(requests)
    report = asyncio.run(score_run(partial_run, tmp_path / "control", judge, dataset_dir=relocated))
    assert report.judge_calls == 1
    assert report.learning.passed == 1
    judge_request, = requests[before:]
    assert judge_request["model"] == judge.model
    payload = json.loads(judge_request["messages"][1]["content"])
    assert (payload["phase"], payload["session_id"]) == ("learning", "pm2:671:s01")
    assert report.users["590"].terminal.unexecuted == 1

    for change, reason in [
        ("missing", "1-to-1"), ("duplicate", "duplicate"), ("source", "unavailable"),
        ("kind", "session_kind"), ("level", "level"), ("version", "version"), ("item", "version"),
    ]:
        data = json.loads((REAL_DATASET_DIR / RUBRICS).read_text())
        chosen = next(r for r in data["rubrics"] if r["session_id"] == FIRST)
        if change == "missing":
            data["rubrics"].remove(chosen)
        elif change == "duplicate":
            data["rubrics"].append(chosen)
        elif change == "source":
            chosen["rubric_items"][1]["source_session_ids"] = [SECOND]
        elif change == "kind":
            chosen["session_kind"] = "teach_or_evolve"
        elif change == "level":
            data["level"] = 2
        elif change == "version":
            chosen["rubric_items"][0]["requirement"] = "A different criterion under the same ID."
        else:
            chosen["rubric_items"].pop()
        path.write_text(json.dumps(data))
        with pytest.raises(EvalConfigError, match=reason):
            asyncio.run(score_run(partial_run, tmp_path / change, judge, dataset_dir=relocated))
        assert not (tmp_path / change).exists()
        assert len(requests) == before + 1


def test_rescore_rejects_replaced_unexecuted_session_or_duplicated_user(tmp_path, partial_run):
    path = partial_run / "run.json"
    original = path.read_text()
    for reason in ("version", "duplicate"):
        data = json.loads(original)
        if reason == "version":
            plan = data["plan"]["590"]
            plan["terminal_session_ids"] = [SECOND]
            plan["sessions"][-1]["session_id"] = SECOND
        else:
            data["user_ids"].append("590")
            data["planned_learning_sessions"] += 1
            data["planned_terminal_sessions"] += 1
        path.write_text(json.dumps(data))
        with pytest.raises(EvalConfigError, match=reason):
            asyncio.run(score_run(partial_run, tmp_path / reason))
