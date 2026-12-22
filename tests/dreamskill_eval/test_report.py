"""Reconstruct runner results through the offline Python and CLI entry points."""

import asyncio
import json

import pytest
import yaml

from dreamskill.cli import main
from dreamskill_eval import Experiment, Report, Responder
from tests.eval import helpers as wire
from tests.dreamskill_eval.test_run import Probe, control, definition, read
from tests.eval.helpers import LocalOpenAIServer, chat_completion, write_l1_dataset, l1_user_card
from tests.eval.test_l3_confirmation import CONFIRMATION, _terminal_checks, _update_case
from tests.eval.test_l3_env_and_scoring import USER, _event, l3_dataset
from tests.eval.test_level_and_tool_backends import agentdojo_repo

__all__ = ["agentdojo_repo", "l3_dataset"]


@pytest.fixture(autouse=True)
def local_credentials(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "local-report-probe")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


class EncodingProbe(Responder):
    async def respond(self, turn):
        self.resources.record("mem0_embedding", latency_ms=1.5)
        self.resources.record("autoskill_embedding", inputs=4, latency_ms=2.5)
        return "Done."

    async def learn_turn(self, exchange):
        if exchange.feedback is not None:
            self.resources.record("a_mem_embedding", input_tokens=7, latency_ms=2.0)


def test_local_encodings_count_batches_and_preserve_missing_tokens(tmp_path, capsys):
    with LocalOpenAIServer(control) as server:
        definition(tmp_path, server.base_url)
        path = tmp_path / "experiment.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["methods"]["encoder"] = {"entry": f"{__name__}:EncodingProbe"}
        path.write_text(yaml.safe_dump(spec))
        result = asyncio.run(Experiment.load(path).run())
    assert result.ok, result.to_dict()
    report = Report.open(result)
    summary = report.to_dict()
    method = summary["methods"]["encoder"]
    encoder = method["overall"]["embeddings"]
    assert encoder == method["levels"]["L1"]["embeddings"] == summary["overall"]["embeddings"]
    assert encoder["total"] == {
        "events": 7, "inputs": 16, "latency_ms": 14.0, "missing_latency_events": 0,
        "input_tokens": 7, "missing_token_events": 6,
    }
    assert encoder["learning"]["events"] == 3 and encoder["learning"]["inputs"] == 6
    assert encoder["terminal"]["missing_token_events"] == 4 and encoder["terminal"]["input_tokens"] is None
    assert summary["methods"]["probe"]["overall"]["embeddings"]["total"]["events"] == 0
    assert len(summary["overall"]["costs"]) == 4
    assert sum(c["calls"] for c in summary["overall"]["costs"].values()) == len(server.requests)
    item = report.session("encoder", 1, "590", "pm2:590:t01")
    assert item["embeddings"]["total"]["inputs"] == 5
    args = ["eval", "show", str(result.run_dir)]
    assert main(args + ["--json"]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert main(args) == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "Local encodings" in output and "terminal 4 10 8.00 0 unknown 4" in output
    assert "total 7 16 14.00 0 7 6" in output


def test_environment_costs_split_by_phase_without_double_counting(tmp_path, capsys):
    def handler(body):
        response = control(body)
        if (body["model"] != "custom" and wire.schema_name(body) == "RubricCheckOutput"
                and "working on fine details" not in wire.utterances(wire.material(body), "User")[0]):
            response.pop("usage")
        return response

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(definition(tmp_path, server.base_url).run())
    assert result.ok, result.to_dict()
    summary = Report.open(result).to_dict()
    method = summary["methods"]["probe"]
    for group in (summary["overall"], summary["levels"]["L1"], method["overall"],
                  method["levels"]["L1"], summary["trajectories"][0]):
        costs = group["costs"]
        assert set(costs) == {"learning_answer", "learning_update", "terminal", "environment"}
        assert sum(c["calls"] for c in costs.values()) == len(server.requests) == 8
        assert costs["environment"]["calls"] == 3 and costs["environment"]["status"] == "partial"
        learning = group["environment_by_phase"]["learning"]
        terminal = group["environment_by_phase"]["terminal"]
        assert (learning["calls"], learning["input_tokens"], learning["output_tokens"]) == (1, 20, 10)
        assert terminal["calls"] == terminal["missing_usage_calls"] == 2
        assert terminal["status"] == "unknown" and terminal["total_tokens"] is None
        assert costs["environment"]["total_tokens"] == learning["total_tokens"] == 30
    args = ["eval", "show", str(result.run_dir)]
    assert main(args + ["--json"]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert main(args) == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "environment 3 " in output and "env learning 1 " in output and "env terminal 2 " in output


def test_pool_items_and_sessions_across_levels_and_repeats(tmp_path, capsys):
    task = {"item_id": "plan", "category": "task", "source_session_ids": [],
            "requirement": "Draft the agenda.", "applies_when": None}
    personal = [
        {"item_id": name, "category": "personalization", "source_session_ids": ["a", "b"],
         "requirement": f"Include the {name}.", "applies_when": None}
        for name in ("date", "time", "room")
    ]
    write_l1_dataset(
        tmp_path / "L2", user_id="scheduler",
        learning_sessions=[{"session_id": sid, "phase": "learning", "initial_prompt": "Draft an agenda."}
                           for sid in ("a", "b")],
        terminal_sessions=[{"session_id": "review", "phase": "terminal", "initial_prompt": "Plan a review."}],
        user_cards=[l1_user_card(sid) for sid in ("a", "b", "review")],
        rubrics=[
            {"session_id": sid, "session_kind": "reuse" if sid == "review" else "ordinary", "active_facts": [],
             "rubric_items": [task, *personal] if sid == "review" else [task]} for sid in ("a", "b", "review")
        ],
    )

    def handler(body):
        if body["model"] == "custom":
            return chat_completion("Draft", model="custom", prompt_tokens=None)
        payload = wire.material(body)
        if "Plan a review." in payload and wire.turn_number(payload) == 1 and not wire.is_user_request(body):
            return chat_completion(json.dumps({
                "item_checks": [
                    {"item_id": name, "reason": "Checked", "status": "fail" if name in ("time", "room") else "pass"}
                    for name in ("plan", "date", "time", "room")
                ],
                "selected_item_id": "time", "rubric_feedback": "Please specify the time.",
            }))
        return control(body)

    with LocalOpenAIServer(handler) as server:
        definition(tmp_path, server.base_url, repeats=2)
        path = tmp_path / "experiment.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["cases"].append({"level": 2, "user_id": "scheduler"})
        path.write_text(yaml.safe_dump(spec))
        result = asyncio.run(Experiment.load(path).run())
    assert result.ok, result.to_dict()
    moved = result.run_dir.rename(tmp_path / "relocated")
    report = Report.open(moved)
    summary = report.to_dict()
    assert report.ok and summary["run_id"] == result.run_dir.name and summary["run_dir"] == str(moved)
    method = summary["methods"]["probe"]
    first = method["levels"]["L1"]["terminal"]
    second = method["levels"]["L2"]["terminal"]
    assert (first["fsr"], first["avg_turns"], first["scored"]) == (1, 1, 4)
    assert (second["fsr"], second["avg_turns"], second["scored"]) == (1 / 3, 2, 2)
    overall = method["overall"]
    assert overall == summary["overall"] and overall["trajectories"] == overall["frozen"] == 4
    t = overall["terminal"]
    assert (t["turn1_personalization_passed_items"], t["turn1_personalization_applicable_items"]) == (4, 8)
    assert (t["fsr"], t["penalized_turns"], t["scored"], t["avg_turns"]) == (0.5, 8, 6, 8 / 6)
    assert (t["turn1_task_passed_items"], t["turn1_task_applicable_items"], t["completion_rate"]) == (8, 8, 1)
    costs = overall["costs"]
    assert costs["learning_update"]["calls"] == 8 and costs["learning_answer"]["calls"] == 6
    assert costs["environment"]["calls"] == 16
    assert costs["terminal"]["status"] == "unknown" and costs["terminal"]["input_tokens"] is None
    assert costs["terminal"]["calls"] == costs["terminal"]["missing_usage_calls"] == 8
    item = report.session("probe", 2, "scheduler", "review", 2)
    assert item["score"]["turn1_passed_items"] == 2 and item["score"]["outcome"] == "passed"
    assert item["record"]["messages"][2]["content"] == "Thanks."
    assert item["decisions"][0]["data"]["data"]["feedback"] == item["events"][2]["data"]["ref"]
    assert item["versions"][0]["data"]["version"] == "settled"
    assert item["calls"][0]["request"]["sha256"] and item["costs"]["terminal"]["calls"] == 2
    assert item["score"] == read(moved / item["paths"]["score"])
    assert item["record"] == read(moved / item["paths"]["record"])
    assert "local-report-probe" not in json.dumps(item)
    args = ["eval", "show", str(moved)]
    assert main(args + ["--json"]) == 0
    assert json.loads(capsys.readouterr().out) == summary
    assert main(args + ["--json", "--method", "probe", "--level", "2", "--user", "scheduler",
                        "--session", "review", "--repeat", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == item
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "FSR" in output and "(4/8)" in output and "Turns" in output and "(8/6)" in output


class WaitForApproval(Responder):
    async def respond(self, turn):
        if turn.turn == 1:
            return "May I schedule the Team review today at 9 in room B204?"
        assert turn.events[-1].content == CONFIRMATION
        await turn.call_tool(_event("approved", "Team review", "09"))
        return "Done."


def test_authorization_and_q7_penalty_are_method_specific(tmp_path, l3_dataset, capsys):
    _update_case(l3_dataset, extra_pers=True)
    (tmp_path / "L3").symlink_to(l3_dataset)

    def handler(body):
        if body["model"] == "custom":
            return control(body)
        payload = wire.material(body)
        if "Put a Team review" not in payload or wire.turn_number(payload) != 1:
            return control(body)
        early = 'Permanent failed ids: ["p1"]' in payload
        return chat_completion(json.dumps({
            "item_checks": _terminal_checks("pass", "pass" if early else "not_applicable",
                                             "fail" if early else "pass", "pass"),
            "selected_item_id": None if early else "task_2",
            "rubric_feedback": None,
        }))

    with LocalOpenAIServer(handler) as server:
        definition(tmp_path, server.base_url, tools=True)
        path = tmp_path / "experiment.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["methods"]["wait"] = {"entry": f"{__name__}:WaitForApproval"}
        path.write_text(yaml.safe_dump(spec))
        result = asyncio.run(Experiment.load(path).run())
    report = Report.open(result)
    assert report.ok, result.to_dict()
    methods = report.to_dict()["methods"]
    immediate = methods["probe"]["overall"]["terminal"]
    wait = methods["wait"]["overall"]["terminal"]
    assert (immediate["fsr"], immediate["avg_turns"], immediate["failed"]) == (0.5, 2, 1)
    assert (wait["fsr"], wait["avg_turns"], wait["failed"]) == (1, 2, 0)
    assert immediate["turn1_task_applicable_items"] == 2 and wait["turn1_task_applicable_items"] == 1
    assert wait["final_task_applicable_items"] == 2
    early = report.session("probe", 3, USER, "T01")
    assert early["record"].get("virtual_turns", 0) == 0 and early["record"]["turns"] == 1
    assert early["score"]["penalized_turns"] == 2 and early["score"]["q7_failed_ids"] == ["p1"]
    approved = report.session("wait", 3, USER, "T01")
    assert not approved["record"]["turn1_env_diff"] and approved["record"]["final_env_diff"]["added"]
    assert approved["score"]["turn1_grades"][1]["status"] == "not_applicable"
    assert approved["score"]["grades"][1]["status"] == "pass"
    assert main(["eval", "show", str(result.run_dir)]) == 0
    assert capsys.readouterr().out.count("(2/1)") >= 2


@pytest.mark.parametrize("failure", ["simulator", "system"])
def test_valid_first_slice_survives_an_online_failure(tmp_path, capsys, failure):
    correction = False

    def handler(body):
        nonlocal correction
        if body["model"] == "custom":
            if correction and failure == "system":
                return 400, {"error": {"message": "failed reply"}}
            return control(body)
        payload = wire.material(body)
        if not wire.is_user_request(body) and "computer" in wire.utterances(payload, "User")[0]:
            correction = True
            return chat_completion(json.dumps({
                "item_checks": [
                    {"item_id": "t1", "reason": "Revise", "status": "fail"},
                    {"item_id": "p1", "reason": "Complete", "status": "pass"},
                ],
                "selected_item_id": "t1", "rubric_feedback": "Please give a concrete example.",
            }))
        if correction and failure == "simulator":
            return 400, {"error": {"message": "failed feedback"}}
        return control(body)

    with LocalOpenAIServer(handler) as server:
        result = asyncio.run(definition(tmp_path, server.base_url).run())
    report = Report.open(result)
    assert not report.ok and report.status == "failed"
    t = report.to_dict()["overall"]["terminal"]
    assert (t["planned"], t["executed"], t["completed"], t["unexecuted"]) == (2, 1, 0, 1)
    assert (t["turn1_scored"], t["final_scored"], t["fsr"], t["turn1_task_micro_rate"]) == (1, 0, 1, 0)
    if failure == "simulator":
        assert (t["unscorable"], t["scored"], t["avg_turns"], t["completion_rate"]) == (1, 0, None, None)
    else:
        assert (t["system_error"], t["scored"], t["avg_turns"], t["completion_rate"]) == (1, 1, 9, 0)
    item = report.session("probe", 1, "590", "pm2:590:t01")
    assert item["score"]["grades"] is None and item["record"]["stop_reason"] == f"{failure}_error"
    assert item["calls"][-1]["status"] == "failed"
    assert report.session("probe", 1, "590", "pm2:590:t02")["status"] == "unexecuted"
    assert main(["eval", "show", str(result.run_dir), "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == report.to_dict()


def test_first_trajectory_counts_retries_missing_usage_and_absent_scores(tmp_path, capsys):
    first = True

    def handler(body):
        nonlocal first
        if first:
            first = False
            return 429, {"error": {"message": "retry"}}
        return control(body)

    def interrupt_scoring(event):
        if event["stage"] == "session_completed" and not event["unexecuted"]:
            archive, = (tmp_path / "results").glob("*/trajectories/*/environment")
            (archive / "report").mkdir()

    with LocalOpenAIServer(handler) as server:
        definition(tmp_path, server.base_url, repeats=2)
        path = tmp_path / "experiment.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["models"]["method"]["max_retries"] = 1
        path.write_text(yaml.safe_dump(spec))
        result = asyncio.run(Experiment.load(path).run(first=True, progress=interrupt_scoring))
    report = Report.open(result)
    summary = report.to_dict()
    assert not report.ok and summary["first"] and summary["overall"]["trajectories"] == 1
    assert summary["trajectories"][0]["errors"][0]["stage"] == "score"
    t = summary["overall"]["terminal"]
    assert t["planned"] == t["completed"] == t["executed"] == t["missing_scores"] == 2
    assert t["scored"] == t["unscorable"] == 0 and t["fsr"] is t["avg_turns"] is None
    assert report.session("probe", 1, "590", "pm2:590:t01")["record"]["turns"] == 1
    assert report.session("probe", 1, "590", "pm2:590:t01")["score"] is None
    with pytest.raises(ValueError, match="not scheduled"):
        report.session("probe", 1, "590", "pm2:590:t01", 2)
    update = summary["overall"]["costs"]["learning_update"]
    assert update["calls"] == 3 and update["retries"] == update["failures"] == update["missing_usage_calls"] == 1
    assert update["first_attempts"] == 2 and update["first_attempt_failure_rate"] == 0.5
    assert update["first_attempt_failures"] == update["recovered"] == 1
    assert update["recovery_rate"] == 1 and update["final_failures"] == update["unknown_outcomes"] == 0
    assert update["status"] == "partial" and update["total_tokens"] == 36 and update["latency_ms"] > 0
    assert main(["eval", "show", str(result.run_dir)]) == 1
    output = capsys.readouterr().out
    assert "N/A" in output and "first trajectory only" in output and "Missing scores" in output
    assert "terminal 2 2 2 0 0 2" in " ".join(output.split())


def test_cancelled_open_and_queued_sessions_remain_distinct(tmp_path):
    async def cancel(exp):
        Probe.started = asyncio.Event()
        task = asyncio.create_task(exp.run(concurrency=1))
        await asyncio.wait_for(Probe.started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with LocalOpenAIServer(control) as server:
        experiment = definition(tmp_path, server.base_url, mode="cancel", repeats=2)
        asyncio.run(cancel(experiment))
    root, = experiment.output_dir.iterdir()
    report = Report.open(root)
    assert not report.ok and report.status == "cancelled"
    phase = report.to_dict()["overall"]["learning"]
    assert (phase["planned"], phase["executed"], phase["interrupted"], phase["unexecuted"]) == (2, 1, 1, 1)
    assert phase["missing_scores"] == phase["scored"] == 0 and phase["avg_turns"] is None
    opened = report.session("probe", 1, "590", "pm2:590:s01", 1)
    assert opened["status"] == "interrupted" and opened["record"]["completed_turns"] == 0
    assert opened["events"][0]["data"]["kind"] == "user" and opened["score"] is None
    queued = report.session("probe", 1, "590", "pm2:590:s01", 2)
    assert queued["status"] == "unexecuted" and queued["record"] is queued["score"] is None
    assert queued["calls"] == [] and queued["paths"]["environment"] is None


def test_failed_start_and_preflight_have_no_score_denominators(tmp_path, monkeypatch, capsys):
    with LocalOpenAIServer(control) as server:
        exp = definition(tmp_path, server.base_url, mode="init")
        result = asyncio.run(exp.run())
        assert not server.requests
    report = Report.open(result.run_dir)
    summary = report.to_dict()
    assert not report.ok and summary["trajectories"][0]["errors"][0]["stage"] == "init"
    assert summary["overall"]["terminal"]["fsr"] is None and summary["overall"]["learning"]["executed"] == 0
    assert main(["eval", "show", str(result.run_dir)]) == 1
    assert "init" in capsys.readouterr().out
    monkeypatch.delenv("TEST_KEY")
    with pytest.raises(ValueError, match="TEST_KEY"):
        asyncio.run(exp.run())
    assert list(exp.output_dir.iterdir()) == [result.run_dir]
    assert main(["eval", "show", str(exp.output_dir)]) == 1
    output = capsys.readouterr()
    assert not output.out and json.loads(output.err)["ok"] is False
