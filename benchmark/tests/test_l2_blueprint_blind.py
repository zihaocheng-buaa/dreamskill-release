import pytest

from benchmark.data import read_json
from benchmark.l2_synthesis.blueprint import prompts
from benchmark.tests.l2_blueprint_fixtures import run_cli, serve
from benchmark.tests.test_l2_blueprint_verify import VERIFY, Turn1Gateway


@pytest.mark.parametrize("terminal_hits", [0, 1, 2])
def test_terminal_hit_rate_only_affects_report(tmp_path, terminal_hits):
    class FourSessionGateway(Turn1Gateway):
        def response(self, payload):
            result = super().response(payload)
            if payload["messages"][0]["content"].startswith(prompts.WORKFLOW_TIMELINE):
                result["sessions"].pop()
            return result

    gateway = FourSessionGateway(hits=("Library selection", "Garden selection")[:terminal_hits])
    with serve(gateway) as url:
        row = run_cli(tmp_path, url, extra=VERIFY)
    report, = row["verify_turn1"]
    blind = report["scores"]["personalization"]
    assert blind["overall"]["passed"] == terminal_hits and blind["overall"]["applicable"] == 4
    assert blind["terminal"]["rate"] == terminal_hits / 2
    assert row["status"] == "published" and len(read_json(tmp_path / "dataset/public/p7.json")["terminal_sessions"]) == 2
    assert sum(request["model"] == "reference" for request in gateway.requests) == 4
    assert report["support_0_of_2"]["minimal_evidence_sids"] == {"W1_1": ["p7_L01", "p7_L02"]}


def test_dimension_all_hit_despite_other_missed_terminal_items(tmp_path):
    gateway = Turn1Gateway(hits=["Library selection", "Garden selection"], count=2)
    with serve(gateway) as url:
        row = run_cli(tmp_path, url, extra=VERIFY)
    scores = row["verify_turn1"][0]["scores"]["personalization"]
    assert row["status"] == "published" and scores["terminal"]["rate"] == 0.5
    assert scores["per_dimension"]["W1_1"]["terminal"]["rate"] == 1
    assert scores["per_dimension"]["W1_1"]["hit_sessions"] == ["T01", "T02"]
    assert scores["per_dimension"]["W1_2"]["terminal"]["rate"] == 0


def test_introduction_hit_is_not_independent_learning_evidence(tmp_path):
    gateway = Turn1Gateway(hits=["Hall selection", "Library selection", "Garden selection"])
    with serve(gateway) as url:
        row = run_cli(tmp_path, url, extra=VERIFY)
    support = row["verify_turn1"][0]["support_0_of_2"]
    assert row["status"] == "published" and support["missing_dimensions"] == ["W1_1"]
    assert support["missing_details"]["W1_1"]["blind_hit_sessions"] == ["p7_L01"]
    assert support["task_passed_missed_sids"]["W1_1"] == ["p7_L02", "p7_L03"]
