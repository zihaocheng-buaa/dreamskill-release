from benchmark.data import read_json
from benchmark.tests.l2_synthesis_fixtures import cli, gateway, model_reply, project, reply
from eval.dataset import load_selected_dataset


def test_neutral_probe_cannot_accept_a_bundled_rule(project, gateway):
    args, run, _ = project

    def reject_bundle(step, payload):
        response = model_reply(step, payload)
        if step == "neutral_judge":
            response.update(single_axis=False, reason="The attendance-first rule also requires a separate legend.")
        return response

    gateway.reply = reject_bundle
    assert cli(*args, "--stop-after", "stage2").returncode == 1
    report, = read_json(run / "batch_report.json")["personas"]
    assert "Neutral probes rejected these rules" in report["error"]
    assert "requires a separate legend" in report["error"]
    assert not (run / "personas/persona_1/stage2/preference_plan.json").exists()


def test_unprompted_task_rubric_blocks_default_publication(project, gateway):
    args, run, output = project
    reason = "The rubric requests advice that the user did not ask for."

    def reject_extra(step, payload):
        response = model_reply(step, payload)
        if step == "judge" and "fall recap" in payload["initial_prompt"]:
            response["task_checks"][0].update(
                classification="ambiguous_rubric", reason=reason, satisfied_by_blind_reply=False,
            )
        return response

    gateway.reply = reject_extra
    assert cli(*args).returncode == 1
    failed, = read_json(run / "batch_report.json")["personas"]
    rejected, = failed["blind_probe_exhausted_sessions"]
    assert rejected["reasons"] == {"task_1": reason}
    assert not output.exists()


def test_cli_repairs_rejected_outline_before_publishing(project, gateway):
    args, run, output = project

    def reject_until_repaired(step, payload):
        if step == "repair":
            assert payload["session"]["session_id"] == "T01"
            assert payload["review"]["reasons"] == {"use_R01": "The original draft naturally leads with attendance."}
            return dict(task="Draft the fall recap.", required_materials=["The library reopened for 35 visitors."],
                        public_obligations=["Summarize the reopening."])
        response = model_reply(step, payload)
        if step == "judge" and "portal opened" in payload["initial_prompt"]:
            response["checks"][0].update(classification="other_competent_choice",
                                         reason="The original draft naturally leads with attendance.")
        return response

    gateway.reply = reject_until_repaired
    assert cli(*args, "--strict-blind-probe", "--max-validation-retries", 1).returncode == 0
    assert [step for step, _, _ in gateway.calls].count("repair") == 1
    bundle, = load_selected_dataset(output, level=2)
    assert "library reopened" in bundle.public.terminal_sessions[0].initial_prompt
    report, = read_json(run / "batch_report.json")["personas"]
    assert report["published"] and not report["blind_probe_exhausted_sessions"]
