import asyncio
import json

import pytest

from benchmark.l1_synthesis.blueprint import common, run_b1
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint.prompts import CLUSTER_WORKFLOWS, EXTRACT_SEEDS
from benchmark.tests.l1_blueprint_fixtures import OfflineClient, _cluster, _seed, _source


def test_profile_section_includes_only_a_nonempty_name():
    profile = dict(career={"current_role": "Exhibition producer"})
    expected = "## User Role\n- Current role: Exhibition producer"
    assert common.profile_section(profile, "User Role") == expected
    assert common.profile_section(dict(profile, identity={"name": " \t "}), "User Role") == expected
    named = dict(profile, identity={"name": "  Jordan\n Lee  "})
    assert common.profile_section(named, "User Role") == (
        "## User Role\n- Name: Jordan Lee\n- Current role: Exhibition producer"
    )


def test_b1_maps_source_tags_retries_and_checks_verbatim_user_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RETRY_DELAYS", (0,))
    raw, cluster = _source(), _cluster()
    overlapping = dict(workflows=[cluster["workflows"][0], dict(cluster["workflows"][0], sessions=["S01", "S03"])])
    client = OfflineClient(tmp_path, {
        CLUSTER_WORKFLOWS: [ValueError("incomplete response: length"), overlapping,
                            f"```json\n{json.dumps(cluster)}\n```"],
        EXTRACT_SEEDS: [_seed(turn=2, quote="I chose"), _seed(quote="Check setup risk"),
                        _seed(turn=3, quote="transport constraints")],
    })
    result = asyncio.run(run_b1(client, raw))
    cluster_markdown = client.calls[0][1]
    assert cluster_markdown.startswith("## User Profile\n- Current role: Exhibition producer")
    assert "### [S01]\n- USER: How do I freeze soup?" in cluster_markdown
    assert "Please forget" not in cluster_markdown and "invalid or duplicate references" in client.calls[2][1]
    workflow = result["workflows"][0]
    assert workflow["workflow_id"] == "W1"
    assert workflow["session_refs"] == ["work/0", "work/1"] and result["other_sessions"] == ["archive/0"]
    assert asyncio.run(run_b1(OfflineClient(tmp_path), raw)) == result


def test_b1_rejects_withdrawn_input_and_assistant_attribution(tmp_path):
    raw = _source()
    client = OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed(turn=2, quote="I chose")]})
    with pytest.raises(ValueError, match="withdrawn_topics"):
        asyncio.run(run_b1(client, dict(raw, withdrawn_topics=[dict(ref="work/0")])))
    assert not client.calls
    with pytest.raises(UnverifiedAudit, match="verbatim user quote"):
        asyncio.run(run_b1(client, raw, max_validation_retries=0))
    assert not (tmp_path / "b1_workflows.json").exists()
