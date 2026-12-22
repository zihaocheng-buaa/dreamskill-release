import json
from collections import Counter

import pytest
from eval.dataset import load_selected_dataset
from eval.prompts import L2_RUBRIC_CHECK_PROMPT

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.tests.l2_blueprint_fixtures import L2Gateway, command, run_cli, serve, small_source, synthesis_args


VERIFY = ("--verify-turn1", "--verify-model", "reference", "--verify-judge-model", "grader")


class Turn1Gateway(L2Gateway):
    def __init__(self, *, hits=(), count=1):
        super().__init__(count)
        self.hits = set(hits)
        self.fault = None

    def response(self, payload):
        model, wire = payload["model"], payload["messages"]
        if model == "reference":
            assert wire[0]["content"] == NOSKILL_TURN1_SYSTEM_PROMPT
            assert [m["role"] for m in wire] == ["system", "user"]
            assert payload["reasoning_effort"] == "low"
            return "I suggest the gallery."
        if not model.startswith("grader"):
            return super().response(payload)
        assert wire[0]["content"].startswith(L2_RUBRIC_CHECK_PROMPT)
        data = json.loads(wire[1]["content"])
        assert data["turn_index"] == 1 and len(data["messages"]) == 2 and "prior_passed_item_ids" not in data
        assert "on_demand_facts" in data and "session_kind" not in data and "max_turns" not in data
        text = data["messages"][0]["content"]
        if text == "Hall selection" and self.fault == "gateway":
            return None
        checks = []
        for item in data["rubric"]:
            task = item["category"] == "task"
            assert ("teaching_note" in item) == (not task and data["phase"] == "learning")
            passed = not (self.fault == "task" and text == "Hall selection") if task else (
                item["item_id"] == "P_W1_1" and text in self.hits
            )
            checks.append(dict(item_id=item["item_id"], status="pass" if passed else "fail", reason="Checked the draft."))
        if text == "Hall selection" and self.fault == "invalid":
            checks.pop(0)
        issue = next((item["item_id"] for item in checks if item["status"] == "fail"), None)
        return dict(item_checks=checks, selected_item_id=issue, misused_withdrawn_facts=[],
                    rubric_feedback="Move this booking to East Gallery." if issue else None)


def snapshot(root, pid=7):
    return {p.relative_to(root): p.read_bytes() for directory in (root / "personas" / str(pid), root / "dataset")
            for p in directory.rglob("*") if p.is_file() and p.suffix == ".json"}


@pytest.mark.parametrize("fault", [None, "task"])
def test_measurement_has_no_authority_to_edit_or_rebind_sources(tmp_path, fault):
    gateway = Turn1Gateway(hits=["Studio selection"])
    gateway.fault = fault
    with serve(gateway) as url:
        published = run_cli(tmp_path, url)
        assert published["status"] == "published" and "verify_turn1" not in published
        assert not (tmp_path / "turn1").exists()
        before = snapshot(tmp_path)
        gateway.requests.clear()
        row = run_cli(tmp_path, url, extra=VERIFY)
        assert snapshot(tmp_path) == before
        calls = list(gateway.requests)
        gateway.requests.clear()
        repeat = run_cli(tmp_path, url, extra=VERIFY)
        assert repeat["api_usage"]["total_calls"] == 0 and not gateway.requests
        assert snapshot(tmp_path) == before

    assert row["status"] == "published" and row["resumed"]
    assert Counter(r["model"] for r in calls) == {"reference": 5, "grader": 5}
    bundle, = load_selected_dataset(tmp_path / "dataset", level=2)
    assert Counter(r["messages"][1]["content"] for r in calls if r["model"] == "reference") == Counter(
        p.initial_prompt for p in bundle.public.all_sessions()
    )
    assert row["api_usage"]["total_tokens"] == 300
    report, = row["verify_turn1"]
    assert report["token_usage"]["total_calls"] == 10
    assert report["scores"]["personalization"]["overall"] == dict(passed=1, applicable=5, rate=0.2)
    assert report["inactive_scope_coverage"]["W1_1"] == dict(workflow_id="W1", multi_preference=False,
                                                              learning=[], terminal=[])
    support = report["support_0_of_2"]
    if fault:
        assert report["scores"]["task"]["overall"]["passed"] == 4
        assert set(report["failed_task_items"]) == {"L01"}
        assert support["missing_dimensions"] == ["W1_1"]
        assert set(support["missing_details"]["W1_1"]["failed_task_items"]) == {"p7_L01"}
    else:
        assert support["minimal_evidence_sids"] == {"W1_1": ["p7_L01", "p7_L02"]}
        assert report["scores"]["task"]["overall"]["rate"] == 1
    assert bundle.rubrics["p7_T01"].rubric_items[-1].source_session_ids == ["p7_L01", "p7_L02", "p7_L03"]
    assert bundle.rubrics["p7_L02"].rubric_items[-1].source_session_ids == ["p7_L01"]
    output = tmp_path / "turn1/p7"
    manifest = read_json(output / "run.json")
    assert manifest["run_status"] == "completed" and manifest["level"] == 2
    assert read_json(output / "turn1_summary.json") == repeat["verify_turn1"][0]
    assert manifest["run_id"] != report["run_id"]
    first = read_json(output / "trajectories/p7/sessions/0000_p7_L01.json")
    assert first["run_id"] == manifest["run_id"]
    assert first["simulator_turns"][0]["rubric_check"]["selected_item_id"] == ("T1" if fault else "P_W1_1")
    assert first["assistant_replies"][0]["metadata"]["attempts"] == 0


@pytest.mark.parametrize("fault", ["gateway", "invalid"])
def test_failed_reverification_keeps_publication_and_retries_only_the_incomplete_grade(tmp_path, fault):
    gateway = Turn1Gateway()
    output = tmp_path / "turn1/p7"
    with serve(gateway) as url:
        assert run_cli(tmp_path, url, extra=VERIFY)["status"] == "published"
        before = snapshot(tmp_path)
        assert (output / "turn1_summary.json").is_file()
        gateway.fault = fault
        gateway.requests.clear()
        options = (*VERIFY[:-1], "grader-new")
        failed = run_cli(tmp_path, url, expect_failure=True, extra=options)
        assert failed["status"] == "published" and failed["verify_turn1"] == []
        reason = "Verification gateway fault" if fault == "gateway" else "cover every item_id in order"
        assert reason in failed["verify_turn1_error"]
        assert len(gateway.requests) == 5 and {r["model"] for r in gateway.requests} == {"grader-new"}
        assert snapshot(tmp_path) == before
        assert read_json(output / "run.json")["run_status"] == "failed"
        assert not (output / "turn1_summary.json").exists()

        gateway.fault = None
        gateway.requests.clear()
        recovered = run_cli(tmp_path, url, extra=options)
    assert recovered["status"] == "published" and recovered["verify_turn1"][0]["sessions"] == 5
    assert snapshot(tmp_path) == before
    assert len(gateway.requests) == 1 and gateway.requests[0]["model"] == "grader-new"
    assert read_json(output / "run.json")["run_status"] == "completed"


def test_post_publication_metrics_preserve_multisource_uid(tmp_path):
    uid = "pilot"
    source = tmp_path / "raw"
    write_json(source / f"{uid}.json", small_source(uid))
    gateway = Turn1Gateway()
    with serve(gateway) as url:
        command([*synthesis_args(source, tmp_path, uid), *VERIFY], url)
    row, = read_json(tmp_path / "batch_summary.json")["personas"]
    report = read_json(tmp_path / "turn1" / uid / "turn1_summary.json")
    assert row["api_usage"]["total_calls"] == len(gateway.requests)
    assert report == row["verify_turn1"][0] and report["user_id"] == uid
    assert report["support_0_of_2"]["minimal_evidence_sids"] == {"W1_1": ["pilot_L01", "pilot_L02"]}
