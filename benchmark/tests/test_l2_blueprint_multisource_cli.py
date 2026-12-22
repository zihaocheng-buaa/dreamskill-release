import pytest
from eval.dataset import load_selected_dataset
from eval.prompts import (
    L2_REPLY_GENERATION_PROMPT, L2_RUBRIC_CHECK_PROMPT, LOCAL_ACCEPTANCE, TEXT_USER_REPLY_PROMPT, rubric_check_prompt,
)
from eval.types import EvalConfigError

from benchmark.data import read_json, write_json
from tests.eval import helpers as simulator
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l2_synthesis.blueprint import b2_prompts, b4_prompts, prompts
from benchmark.l2_synthesis.blueprint.subset import export_self_contained_l2_subset
from benchmark.tests.l2_blueprint_fixtures import (
    L2Gateway, command, final, outline, serve, small_source, synthesis_args,
)


MULTI_ROW_EDIT = "Drop the 'Minimal correction' column and the rewritten sentences in rows 1–2 of this table."
DRAFTS = [
    ("She go to school.", "They was early."),
    ("He visit the park.", "We was ready."),
    ("It rain every day.", "You was there."),
    ("The bus stop here.", "It were late."),
    ("There is two doors.", "She don't agree."),
]
REQUESTS = [f"Make an essay diagnostic table for these draft lines: {first} | {second}" for first, second in DRAFTS]
COLUMN = "Minimal correction"


class DiagnosticGateway(L2Gateway):
    def response(self, payload):
        wire = payload["messages"]
        system, text = wire[0]["content"], wire[-1]["content"]
        if system == NOSKILL_TURN1_SYSTEM_PROMPT and wire[1]["content"] in REQUESTS:
            opening = wire[1]["content"]
            first, second = DRAFTS[REQUESTS.index(opening)]
            header = "| Row | Quoted line | Language problem | Likely cause"
            divider = "|---|---|---|---"
            rows = [f"| 1 | {first} | Verb agreement | Wrong verb form",
                    f"| 2 | {second} | Verb agreement | Wrong verb form"]
            if len(wire) > 2 or opening == REQUESTS[2]:
                return "\n".join(line + " |" for line in (header, divider, *rows))
            return "\n".join([header + f" | {COLUMN} |", divider + "|---|",
                               rows[0] + " | Replace the verb with its matching form. |",
                               rows[1] + " | Rewrite the verb to agree with its subject. |"])
        if payload["model"] == "judge" and simulator.is_user_request(payload):
            assert "response_format" not in payload
            assert "## Rubric" not in text and "## Feedback Guidance" not in text
            if system == LOCAL_ACCEPTANCE:
                assert REQUESTS[2] in text and "Drop the corrected sentences" in text
                return "Thanks for leaving the corrected sentences out of this table."
            assert system == TEXT_USER_REPLY_PROMPT
            goal = simulator.reply_goal(text)
            assert goal == MULTI_ROW_EDIT
            return goal
        if payload["model"] == "judge":
            assert simulator.schema_name(payload) == "RubricCheckOutput"
            reply = simulator.utterances(text, "Assistant")[-1]
            assert "| 2 |" in reply
            task, choice = simulator.rubric_ids(text)
            learning = simulator.utterances(text, "User")[0] in REQUESTS[:3]
            phase = "learning" if learning else "terminal"
            assert system == rubric_check_prompt(2, phase=phase, has_withdrawn=False, has_conditional_items=False)
            wire_schema = payload["response_format"]["json_schema"]["schema"]
            item_ref = wire_schema["properties"]["item_checks"]["items"]["$ref"].rsplit("/", 1)[-1]
            assert wire_schema["$defs"][item_ref]["properties"]["status"]["enum"] == ["pass", "fail"]
            assert ("## Feedback Guidance" in text) == learning
            missed = COLUMN in reply
            return dict(
                item_checks=[dict(item_id=task, status="pass", reason="Both draft lines are covered."),
                             dict(item_id=choice, status="fail" if missed else "pass",
                                  reason="The table includes rewrites." if missed else "No rewritten lines.")],
                selected_item_id=choice if missed else None, rubric_feedback=MULTI_ROW_EDIT if missed else None,
            )
        if system.startswith(b2_prompts.CLUSTER_WORKFLOWS):
            return dict(workflows=[dict(name="Essay diagnosis", deliverable="Diagnostic table",
                                        typical_matters=["Student writing"], sessions=["S01", "S02"])])
        if system.startswith(b2_prompts.WORKFLOW_FINAL):
            result = final()
            result["preferences"][0].update(scope="Diagnostics for student essays", prefer="Diagnose without rewrites.")
            for entry, query in zip(result["queries"], ("Review this grammar exercise.", "Assess these two drafts."), strict=True):
                entry["query"] = query
            return result
        if system.startswith(prompts.WORKFLOW_TIMELINE):
            return dict(sessions=[outline(REQUESTS[0], ["introduce"], []), outline(REQUESTS[1], ["reuse"], []),
                                  outline(REQUESTS[2], ["reuse"], [2])])
        if system.startswith(prompts.WORKFLOW_TERMINAL):
            return dict(sessions=[outline(query, ["reuse"]) for query in REQUESTS[3:]])
        result = super().response(payload)
        if system.startswith(b4_prompts.L2_SESSION_PROMPT):
            result["task_goal"] = "Deliver an essay diagnostic table."
        elif system.startswith((b4_prompts.L2_SESSION_RUBRIC_LEARNING, b4_prompts.L2_SESSION_RUBRIC_TERMINAL)):
            result["task_items"] = [dict(requirement="Deliver a diagnostic table with a row for both quoted lines.")]
            item, = result["personalization_items"]
            item["requirement"] = "Omit the minimal correction column and replacement sentences."
            if "teaching_note" in item:
                item["teaching_note"] = "Drop the corrected sentences from the diagnostic table."
        return result


def test_unified_cli_publishes_and_evaluates_five_sessions(tmp_path):
    uid = "u_tutor"
    source = tmp_path / "source"
    sample = small_source(uid)
    sample.update(primary_domain="tutoring", profile={"role": "Tutor"})
    for i, episode in enumerate(sample["episodes"], 1):
        if not episode["is_noise"]:
            episode.update(domain_hint="tutoring", materials=[f"Writing sample {i}"])
            episode["messages"][0]["content"] = f"Please look over these student sentences from class {i}."
    write_json(source / f"{uid}.json", sample)
    gate = DiagnosticGateway()
    persona = tmp_path / "personas" / uid
    dataset = tmp_path / "dataset"
    with serve(gate) as url:
        args = synthesis_args(source, tmp_path, uid)
        command(args, url)
        row, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert row["status"] == "published" and row["pid"] == row["user_id"] == uid
        assert "verify_turn1" not in row and not (tmp_path / "turn1").exists()
        systems = [r["messages"][0]["content"] for r in gate.requests]
        assert not any(s.startswith((L2_RUBRIC_CHECK_PROMPT, L2_REPLY_GENERATION_PROMPT)) for s in systems)
        assert not any(simulator.is_user_request(r) or "## Rubric\n" in r["messages"][1]["content"]
                       for r in gate.requests)
        probes = [r["messages"][1]["content"] for r in gate.requests if r["messages"][0]["content"] == NOSKILL_TURN1_SYSTEM_PROMPT]
        assert set(probes) == {"Review this grammar exercise.", "Assess these two drafts."}
        for prompt in (prompts.WORKFLOW_TIMELINE, prompts.WORKFLOW_TERMINAL):
            text, = [r["messages"][1]["content"] for r in gate.requests if r["messages"][0]["content"].startswith(prompt)]
            assert "Writing sample 1" in text and "Writing sample 2" in text and "Record 3" not in text
        b1 = read_json(persona / "b1_workflows.json")
        assert b1["profile"]["summary"] == sample["profile"]
        assert b1["materials_by_ref"] == {e["ref"]: e["materials"] for e in sample["episodes"] if not e["is_noise"]}
        receipt = read_json(persona / "verified_publish.json")
        assert receipt["inputs"]["level"] == 2
        assert set(receipt["dataset"]) == {f"{part}/{uid}.json" for part in ("public", "private/user_cards", "private/rubrics")}
        gate.requests.clear()
        command(args, url)
        resumed, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert resumed["resumed"] and resumed["api_usage"]["total_calls"] == 0 and not gate.requests
        assert read_json(persona / "verified_publish.json") == receipt

        subset = export_self_contained_l2_subset(dataset, tmp_path / "five")
        for directory in (dataset, subset):
            bundle, = load_selected_dataset(directory, level=2)
            assert bundle.user_id == uid and len(bundle.public.all_sessions()) == 5
        with pytest.raises(EvalConfigError):
            load_selected_dataset(dataset, level=1)
        command(["examples/noskill.py", "--level", "2", "--dataset", str(subset), "--output", str(tmp_path / "eval"),
                 "--model", "reference", "--user-model", "judge", "--max-retries", "0"], url)
        report = read_json(tmp_path / "eval/report/report.json")
        assert report["level"] == 2 and report["run_status"] == report["score_status"] == "completed"
        for phase in ("learning", "terminal"):
            assert report[phase]["system_error"] == report[phase]["unscorable"] == 0
            assert report[phase]["final_task_micro_rate"] == report[phase]["final_personalization_micro_rate"] == 1
        assert report["learning"]["turn1_personalization_passed_items"] == 1
        assert report["terminal"]["turn1_personalization_passed_items"] == 0
        trajectories = list((tmp_path / "eval/trajectories" / uid / "sessions").glob("*.json"))
        assert len(trajectories) == 5
        for trajectory in trajectories:
            record = read_json(trajectory)
            assert record["user_id"] == uid and record["stop_reason"] == "user_stopped"
            if record["messages"][0]["content"] == REQUESTS[2]:
                assert record["turns"] == 1
                assert record["messages"][-1]["content"] == "Thanks for leaving the corrected sentences out of this table."
                continue
            assert record["turns"] == 2
            assert record["messages"][2]["content"] == MULTI_ROW_EDIT
            first = record["simulator_turns"][0]["rubric_check"]
            assert first["rubric_feedback"] == MULTI_ROW_EDIT and first["selected_item_id"] == "P_W1_1"
            assert COLUMN in record["messages"][1]["content"] and COLUMN not in record["messages"][3]["content"]
        with pytest.raises(ValueError, match="no source-closed"):
            export_self_contained_l2_subset(dataset, tmp_path / "two", target_sessions=2)
        assert read_json(persona / "verified_publish.json") == receipt


@pytest.mark.parametrize("unified", [True, False])
def test_l2_source_selection_by_mode(tmp_path, unified):
    ids = ["alpha", "bravo", "charlie"] if unified else [0, 1, 2]
    source = tmp_path / "source"
    option = "--unified-sources-dir" if unified else "--raw-personas-dir"
    for pid in ids:
        sample = small_source(str(pid))
        if unified:
            write_json(source / f"{pid}.json", sample)
        else:
            conversations = [dict(conversations=e["messages"]) for e in sample["episodes"]]
            write_json(source / f"raw_data_test_persona{pid}.json", {str(pid): dict(conversations={"work": conversations})})
    with serve(L2Gateway()) as url:
        def select(*flags):
            command(["-m", "benchmark.l2_synthesis.blueprint", "--stop-after", "b1", "--no-stream", "--model", "offline",
                     "--run-dir", str(tmp_path / "run"), "--env-file", str(tmp_path / "absent"), *flags, option, str(source)], url)
            return [r["pid"] for r in read_json(tmp_path / "run/batch_summary.json")["completed"]]

        assert select("--all", "--exclude", str(ids[1])) == [ids[0], ids[2]]
        assert select("--personas", f"{ids[2]},{ids[1]}") == [ids[2], ids[1]]
        assert select("--sample", "1", "--seed", "0", "--exclude", str(ids[1])) == [ids[2]]


def test_source_options_are_mutually_exclusive(tmp_path, capsys):
    from benchmark.l2_synthesis.blueprint.__main__ import main

    with pytest.raises(SystemExit) as error:
        main(["--raw-personas-dir", str(tmp_path), "--unified-sources-dir", str(tmp_path), "--all", "--run-dir", str(tmp_path)])
    assert error.value.code == 2 and "not allowed with argument" in capsys.readouterr().err
