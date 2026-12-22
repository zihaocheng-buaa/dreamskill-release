import asyncio
import json
from pathlib import Path

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis import stage2_probe
from benchmark.l1_synthesis.stage2_repair import RepeatedNaturalHits, require_distinct_from_defaults


class _ProbeStub:
    def __init__(self, judge_results):
        self.judge_results = list(judge_results)
        self.calls = []

    async def ask_text(self, label, system, user, *, temperature=None, cache=False):
        self.calls.append(("text", user))
        return "Standard delivery."

    async def ask(self, label, system, payload, *, cache=True):
        if system == stage2_probe.TRANSFER_TASK:
            self.calls.append(("new task", payload))
            return {"material": "Draft the reading-room report for the trustees."}
        self.calls.append(("judge", payload))
        return self.judge_results.pop(0)


def test_stage2_probe_rejects_unrealistic_habit(tmp_path: Path) -> None:
    plan = {
        "rules": [{
            "rule_id": "R01",
            "scope": "Planning bird watches",
            "statement": "Pick the time window with zero prior sightings.",
            "motivating_situation": "The user is planning a regular bird walk.",
            "reason": "The user wants to see birds.",
            "competent_alternative": "Pick the time window with repeated sightings.",
            "neutral_example": {
                "material": "Morning had 3 sightings, noon had 0 sightings. Pick one.",
                "preferred_delivery": "Go at noon.",
                "alternative_delivery": "Go in the morning.",
                "alternative_reason": "More likely to see birds.",
            },
        }],
    }
    stub = _ProbeStub([{
        "single_axis": True,
        "realistic_habit": False,
        "competent_alternative": True,
        "reason": "Choosing a zero-sighting window solely to invert common sense is contrived.",
    }])
    with pytest.raises(ValueError, match="contrived"):
        asyncio.run(stage2_probe.probe_preference_plan(tmp_path, stub, plan))
    rule = plan["rules"][0]
    blind_call, judge_call = stub.calls
    assert blind_call == ("text", rule["neutral_example"]["material"])
    role, payload = judge_call
    assert role == "judge"
    assert payload["motivating_situation"] == rule["motivating_situation"]
    assert payload["reason"] == rule["reason"]


@pytest.mark.parametrize("op", ["add", "replace", "temporary"])
def test_standing_rule_needs_a_distinct_blind_case_but_temporary_rule_is_local(tmp_path, op):
    rule = dict(
        rule_id="R01", op=op, scope="Writing partner reports", statement="Open with what the reader owns.",
        motivating_situation="Partners approve their own lines.", reason="Facilitate individual approvals.",
        competent_alternative="Lead with the shared budget.",
        neutral_example=dict(material="Draft the book-fair funding report for the sponsors."),
    )
    passed = dict(single_axis=True, realistic_habit=True, competent_alternative=True, reason="Budget first.")
    hit = dict(passed, competent_alternative=False, reason="The newcomer chose the personal option on the new matter.")
    stub = _ProbeStub([passed, passed, hit])
    probe = stage2_probe.probe_preference_plan(tmp_path, stub, {"rules": [rule]})
    if op == "temporary":
        asyncio.run(probe)
        assert all(role != "new task" for role, _ in stub.calls)
        return

    with pytest.raises(ValueError, match="new matter"):
        asyncio.run(probe)
    material = rule["neutral_example"]["material"]
    assert ("new task", {"work_context": rule["scope"], "earlier_request": material}) in stub.calls
    records = read_json(tmp_path / "neutral_probes.json")["R01"]
    assert [r["occasion"] for r in records] == ["original", "original", "transfer"]
    assert records[-1]["public_request"] != material
    assert stub.calls[-2] == ("text", records[-1]["public_request"])
    assert stub.calls[-1][1]["public_request"] == records[-1]["public_request"]


def test_probe_and_repair_plan_locks_passing_rules_and_repairs_only_rejected(tmp_path: Path) -> None:
    good_rule = {
        "rule_id": "R01", "op": "add", "target_rule_id": None, "domain_scope": "single_domain",
        "domains": ["D1"], "workflow_ids": ["D1_W1"], "fallback_rule_id": None, "trigger_condition": None,
        "scope": "Outreach", "statement": "Open with partner contribution.",
        "motivating_situation": "The partners review their own assignments first.",
        "reason": "The editor wants partners to find their own commitments immediately.",
        "competent_alternative": "Open with project overview.",
        "neutral_example": {
            "material": "Write an update.", "preferred_delivery": "Partner first.",
            "alternative_delivery": "Overview first.", "alternative_reason": "Standard order.",
        },
    }
    bad_rule = dict(good_rule, rule_id="R02", statement="Pick zero-sighting window.")
    fixed_rule = dict(bad_rule, statement="Lead with unanswered question.")

    class _RepairClient:
        stage = "2.1"
        repaired_batches: list[list[str]] = []

        async def ask(self, label, prompt, payload, *, cache=False):
            del label, prompt, cache
            self.repaired_batches.append([r["rule_id"] for r in payload["rules_to_repair"]])
            return {"rules": [fixed_rule]}

    class _Probe:
        probed: list[str] = []

        async def ask_text(self, label, system, user, *, temperature=None, cache=False):
            del label, system, user, temperature, cache
            return "Standard reply."

        async def ask(self, label, prompt, payload, *, cache=True):
            if prompt == stage2_probe.TRANSFER_TASK:
                return {"material": "Draft an invitation for next month's partner meeting."}
            self.probed.append(label)
            ok = payload["statement"] != "Pick zero-sighting window."
            return {
                "single_axis": True,
                "realistic_habit": ok,
                "competent_alternative": True,
                "reason": "Clean." if ok else "Contrived.",
            }

    stage1 = {
        "profile": {},
        "task_domains": [{"id": "D1", "name": "Work", "description": "Work", "core_workflows": [], "preferences": []}],
    }
    repair_client, probe_client = _RepairClient(), _Probe()
    result = asyncio.run(stage2_probe.probe_and_repair_plan(
        tmp_path, repair_client, probe_client, stage1, {"rules": [good_rule, bad_rule]},
        lambda p: p, max_repair_rounds=2,
    ))
    assert repair_client.repaired_batches == [["R02"]]
    assert result["rules"][0] == good_rule and result["rules"][1] == fixed_rule
    assert probe_client.probed.count("R01-transfer-t0-judge") == 1


def test_probe_and_repair_plan_coordinates_parent_and_child_same_axis(tmp_path: Path) -> None:
    root = {
        "rule_id": "R01", "op": "add", "target_rule_id": None, "domain_scope": "single_domain",
        "domains": ["D1"], "workflow_ids": ["D1_W1"], "fallback_rule_id": None, "trigger_condition": None,
        "scope": "Feedback emails", "statement": "Bad root",
        "motivating_situation": "The editor collects comments on successive drafts.",
        "reason": "The editor wants to resolve conflicting edits together.",
        "competent_alternative": "Email reply",
        "neutral_example": {
            "material": "Ask for feedback.", "preferred_delivery": "A",
            "alternative_delivery": "B", "alternative_reason": "Default.",
        },
    }
    child = dict(root, rule_id="R02", op="replace", target_rule_id="R01", statement="Bad child")
    other = dict(root, rule_id="R03", statement="Good independent axis")
    fixed_root = dict(root, statement="Ask for a brief call.")
    fixed_child = dict(child, statement="Ask for annotated margin comments.")

    class _RepairClient:
        stage = "2.1"
        calls: list[dict] = []

        async def ask(self, label, prompt, payload, *, cache=False):
            del label, prompt, cache
            self.calls.append(payload)
            return {"rules": [fixed_root, fixed_child]}

    class _Probe:
        seen_targets: dict[str, str | None] = {}

        async def ask_text(self, label, system, user, *, temperature=None, cache=False):
            del label, system, user, temperature, cache
            return "Standard reply."

        async def ask(self, label, prompt, payload, *, cache=True):
            if prompt == stage2_probe.TRANSFER_TASK:
                return {"material": "Ask a festival partner for feedback on the panel invitation."}
            rid = label.split("-", 1)[0]
            self.seen_targets[rid] = payload.get("target_rule", {}).get("rule_id")
            ok = not payload["statement"].startswith("Bad ")
            return {
                "single_axis": ok,
                "realistic_habit": True,
                "competent_alternative": True,
                "reason": "Clean." if ok else "Drifted.",
            }

    stage1 = {
        "profile": {},
        "task_domains": [{"id": "D1", "name": "Work", "description": "Work", "core_workflows": [], "preferences": []}],
    }
    repair_client, probe_client = _RepairClient(), _Probe()
    result = asyncio.run(stage2_probe.probe_and_repair_plan(
        tmp_path, repair_client, probe_client, stage1, {"rules": [root, child, other]},
        lambda p: p, max_repair_rounds=2,
    ))
    assert len(repair_client.calls) == 1
    assert [r["rule_id"] for r in repair_client.calls[0]["rules_to_repair"]] == ["R01", "R02"]
    assert probe_client.seen_targets["R02"] == "R01"
    assert result["rules"] == [fixed_root, fixed_child, other]


def test_require_distinct_from_defaults_uses_latest_attempt(tmp_path: Path) -> None:
    log = tmp_path / "blind_probe_results.jsonl"
    rows = [
        {"raw_session_id": "L01", "input_digest": "d1", "checks": [{"slot_id": "use_R01", "mode": "apply", "classification": "natural_preference_hit"}]},
        {"raw_session_id": "L01", "input_digest": "d1", "checks": [{"slot_id": "use_R01", "mode": "apply", "classification": "competent_alternative"}]},
        {"raw_session_id": "T01", "input_digest": "d2", "checks": [{"slot_id": "use_R01", "mode": "apply", "classification": "natural_preference_hit"}]},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    require_distinct_from_defaults(log, {"d1", "d2"}, {"R01"})
    rows.append({"raw_session_id": "L02", "input_digest": "d3", "checks": [{"slot_id": "use_R01", "mode": "apply", "classification": "natural_preference_hit"}]})
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(RepeatedNaturalHits) as exc:
        require_distinct_from_defaults(log, {"d1", "d2", "d3"}, {"R01"})
    assert exc.value.hits == {"R01": ["L02", "T01"]}
