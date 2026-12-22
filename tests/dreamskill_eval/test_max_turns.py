"""Exercise Q8 through the CLI, runner, loopback models and sealed scores."""

import asyncio
from collections import Counter
import json
from pathlib import Path

import pytest
import yaml

from dreamskill.cli import main
from dreamskill_eval import Report, Responder
from eval import score_run
from tests.eval.helpers import LocalOpenAIServer, chat_completion


class TurnProbe(Responder):
    async def respond(self, turn):
        self.resources.record("turn_limit", max_turns=turn.max_turns)
        request = turn.events[0].content
        answer = await self.resources.model.complete(
            "draft", [{"role": "user", "content": f"{request} Turn {turn.turn}."}],
        )
        assert isinstance(answer, str)
        return answer

    async def learn_turn(self, exchange):
        self.resources.record("feedback_processed", feedback=exchange.feedback is not None)


@pytest.fixture
def release(tmp_path):
    """Give L2 the required two learning sources and use the same cases in L1 and L3."""
    root = tmp_path / "dataset"
    learning = [
        {"session_id": sid, "phase": "learning", "initial_prompt": f"Draft practice note {sid}."}
        for sid in ("L01", "L02")
    ]
    terminal = {"session_id": "T01", "phase": "terminal", "initial_prompt": "Draft the final note."}
    task = {"item_id": "t1", "category": "task", "requirement": "Include a date.",
            "source_session_ids": [], "applies_when": None}
    personal = {"item_id": "p1", "category": "personalization", "requirement": "Use a brief greeting.",
                "source_session_ids": ["L01", "L02"], "applies_when": None}
    conditional = {**personal, "item_id": "p2", "requirement": "Keep the SMS copy short.",
                   "applies_when": "The user requests an SMS copy."}
    cards = [
        {"session_id": session["session_id"], "task_goal": "Draft the note.", "raw_user_utterances": [],
         "on_demand_facts": [], "withdrawn_facts": []}
        for session in [*learning, terminal]
    ]
    rubrics = [
        {"session_id": session["session_id"], "session_kind": "ordinary", "active_facts": [], "rubric_items": [task]}
        for session in learning
    ]
    rubrics.append({
        "session_id": "T01", "session_kind": "reuse", "active_facts": [],
        "rubric_items": [task, personal, conditional],
    })
    for level in (1, 2, 3):
        files = {
            "public": {"learning_sessions": learning, "terminal_sessions": [terminal]},
            "private/user_cards": {"user_cards": cards},
            "private/rubrics": {"rubrics": rubrics},
        }
        for directory, data in files.items():
            path = root / f"L{level}" / directory / "reader.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"level": level, "user_id": "reader", **data}))
    return root


@pytest.mark.parametrize("limit,override", [(8, []), (7, ["--max-turns", "7"]), (12, ["--max-turns", "12"])])
def test_runner_delivers_every_allowed_turn(tmp_path, release, monkeypatch, capsys, limit, override):
    monkeypatch.setenv("TURN_TEST_KEY", "loopback-test-key")

    def controlled_response(body):
        model = body["model"]
        payload = body["messages"][-1]["content"]
        if model == "loopback-pa":
            return chat_completion(payload, model=model)
        if "response_format" not in body:
            return chat_completion("Thanks for working on this.", model=model)
        final_note = "Draft the final note." in payload
        complete = not final_note and f"Turn {limit}." in payload
        checks = [{"item_id": "t1", "reason": "Date checked.", "status": "pass" if complete else "fail"}]
        if final_note:
            checks.extend([
                {"item_id": "p1", "status": "pass", "reason": "Greeting is brief."},
                {"item_id": "p2", "status": "not_applicable", "reason": "No SMS copy requested."},
            ])
        return chat_completion(json.dumps({
            "item_checks": checks, "selected_item_id": None if complete else "t1",
            "rubric_feedback": None if complete else "Please add the date.",
        }), model=model)

    path = tmp_path / "experiment.yaml"
    with LocalOpenAIServer(controlled_response) as server:
        definition = {
            "dataset": "turn-probe", "dataset_dir": str(release), "output_dir": "results",
            "methods": {"probe": {"entry": f"{__name__}:TurnProbe"}},
            "models": {
                role: {"model": model, "base_url": server.base_url, "api_key_env": "TURN_TEST_KEY",
                       "max_retries": 0, "thinking": False}
                for role, model in (("method", "loopback-pa"), ("simulator", "loopback-user"))
            },
        }
        if override:
            definition["max_turns"] = 5
        path.write_text(yaml.safe_dump(definition))
        status = main(["eval", "run", str(path), *override])
        captured = capsys.readouterr()
        assert status == 0, captured.out + captured.err

    root = Path(json.loads(captured.out)["run_dir"])
    manifest = json.loads((root / "run.json").read_text())
    assert manifest["plan"]["max_turns"] == limit
    assert {row["level"] for row in manifest["trajectories"]} == {1, 2, 3}
    for row in manifest["trajectories"]:
        trajectory = root / row["directory"]
        env = trajectory / "environment"
        saved = json.loads((env / "run.json").read_text())
        assert saved["format_version"] == "eval-run-v4" and saved["max_turns"] == limit
        records = {item["session_id"]: item for item in (
            json.loads(file.read_text()) for file in (env / "trajectories").glob("*/sessions/*.json")
        )}
        decisions = [json.loads(line) for line in (trajectory / "decisions.jsonl").read_text().splitlines()]
        stop_reasons = {"L01": "user_stopped", "L02": "user_stopped", "T01": "max_turns_reached"}
        assert records.keys() == stop_reasons.keys()
        for session, stop_reason in stop_reasons.items():
            record = records[session]
            assert record["max_turns"] == record["turns"] == limit
            assert record["stop_reason"] == stop_reason
            assert [reply["turn"] for reply in record["assistant_replies"]] == list(range(1, limit + 1))
            seen = [entry for entry in decisions if entry["session_id"] == session]
            assert [entry["data"]["data"]["max_turns"] for entry in seen
                    if entry["data"]["kind"] == "turn_limit"] == [limit] * limit
            assert [entry["data"]["data"]["feedback"] for entry in seen
                    if entry["data"]["kind"] == "feedback_processed"] == (
                        [True] * (limit - 1) + [session != "T01"]
                    )
        rebuilt = asyncio.run(score_run(env, tmp_path / f"rebuilt-L{row['level']}"))
        assert rebuilt.max_turns == limit and rebuilt.judge_calls == 0
        assert rebuilt.learning.passed == 2 and rebuilt.learning.avg_turns == limit
        assert rebuilt.terminal.avg_turns == limit + 1

    overall = Report.open(root).to_dict()["overall"]
    terminal = overall["terminal"]
    assert terminal["scored"] == 3 and terminal["max_turns_fail"] == 3
    assert terminal["turn1_personalization_passed_items"] == terminal["turn1_personalization_applicable_items"] == 3
    user_calls = 9 * (limit - 1)
    assert {bucket: usage["calls"] for bucket, usage in overall["costs"].items()} == {
        "learning_answer": 6 * limit, "learning_update": 0, "terminal": 3 * limit,
        "environment": 9 * limit + user_calls,
    }
    roles = Counter(
        "pa" if body["model"] == "loopback-pa" else "judge" if "response_format" in body else "user"
        for body in server.requests
    )
    assert roles == {"pa": 9 * limit, "judge": 9 * limit, "user": user_calls}
