from pathlib import Path

from benchmark.data import read_json, write_json
from benchmark.l2_synthesis.blueprint import b2_prompts
from benchmark.tests.l2_blueprint_fixtures import L2Gateway, command, serve, small_source, synthesis_args


class MixedEvidenceGateway(L2Gateway):
    def response(self, payload):
        system, text = (message["content"] for message in payload["messages"])
        if system.startswith(b2_prompts.CLUSTER_WORKFLOWS):
            return dict(workflows=[
                dict(name="Venue selection", deliverable="Recommendation", typical_matters=["Bookings"],
                     sessions=["S01", "S02"]),
                dict(name="Schedule lookup", deliverable="Time", typical_matters=["Meeting times"],
                     sessions=["S03", "S04"]),
            ])
        if system.startswith(b2_prompts.EXTRACT_SEEDS) and "- Name: Schedule lookup" in text:
            return dict(preferences=[])
        return super().response(payload)


def test_l2_no_evidence_skips_only_that_workflow_before_b2_and_resumes(tmp_path):
    uid = "u_venue"
    source = small_source(uid)
    for episode in source["episodes"]:
        episode["is_noise"] = False
    source["episodes"][0]["messages"][0]["content"] = "Pick a venue that can hold the rooms together."
    write_json(tmp_path / "raw" / f"{uid}.json", source)
    args = synthesis_args(tmp_path / "raw", tmp_path, uid)
    gateway = MixedEvidenceGateway()
    with serve(gateway) as url:
        command([*args, "--stop-after", "b3"], url)
        row, = read_json(tmp_path / "batch_summary.json")["personas"]
        directory = Path(row["checkpoint_dir"])
        assert row["workflows"] == 1 and row["dimensions"] == 1
        assert read_json(directory / "b1_workflows.json")["workflows"][1]["preferences"] == []
        assert [w["workflow_id"] for w in read_json(directory / "blueprint.json")["b2"]] == ["W1"]
        assert not list(directory.glob("b2_W2*.json"))
        assert sum(r["messages"][0]["content"].startswith(b2_prompts.WORKFLOW_FINAL)
                   for r in gateway.requests) == 1

        gateway.requests.clear()
        command([*args, "--stop-after", "b2", "--workflows", "W2"], url, expect_failure=True)
        row, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert row["status"] == "insufficient_source" and "W2" in row["error"]
        command([*args, "--stop-after", "b3_learning"], url)
        assert not gateway.requests

        command(args, url)
        row, = read_json(tmp_path / "batch_summary.json")["personas"]
        assert row["status"] == "published" and row["workflows"] == 1
        gateway.requests.clear()
        command(args, url)
        assert not gateway.requests
