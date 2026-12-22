import asyncio
from pathlib import Path
from typing import Any

import pytest

from benchmark.interactive_data import write_interactive_dataset
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.stage3_probe_checks import (
    _validate_l1_probe_judge, _validate_probe_judge, grade_probe_checks, has_ambiguous_rubric,
)
from benchmark.l1_synthesis.stage3_state import (
    build_teaching_note, build_trajectory, compile_session, prepare, summarize_trajectory,
)
from benchmark.tests.l1_synthesis_fixtures import _make_llm_response, _make_stage1_and_outline
from src.eval.dataset import load_selected_dataset


def test_prepare_compile_and_export_universal_implicit_turn1(tmp_path: Path) -> None:
    stage1, outline = _make_stage1_and_outline()
    prepared = prepare(stage1, outline, excluded_voice_refs={"cat/5"})
    by_sid = {item["session_id"]: item for item in prepared}

    for item in prepared:
        assert "withdrawn_facts" not in item
        assert item["active_facts"][0] == "User's name: Layla Al-Mansouri"
        assert "disclosed_this_session" not in item["payload"]["target_session"]
        for prompt_slot in item["payload"]["target_session"]["personalization_slots"]:
            assert "teaching_note" not in prompt_slot
            assert "competent_alternative" in prompt_slot

    assert by_sid["L01"]["active_facts"] == ["User's name: Layla Al-Mansouri"]
    assert by_sid["L01"]["personalization_slots"][0]["teaching_note"] == (
        "Ongoing habit for author newsletter closings: "
        "Sign off with a single-line postscript listing the next reading city."
    )

    l02_slots = {s["slot_id"]: s for s in by_sid["L02"]["personalization_slots"]}
    assert len(by_sid["L02"]["active_facts"]) == 2
    assert all("scheduling replies" not in f for f in by_sid["L02"]["active_facts"])
    assert l02_slots["use_R01"]["teaching_note"] is None
    assert l02_slots["use_R02"]["teaching_note"] == (
        "Ongoing habit whenever a message includes multiple candidate dates "
        "in scheduling replies: Rank the candidate dates in a numbered list with the earliest date first."
    )

    assert len(by_sid["L03"]["active_facts"]) == 2
    assert all("author newsletter closings" not in f for f in by_sid["L03"]["active_facts"])
    assert by_sid["L03"]["personalization_slots"][0]["teaching_note"] == (
        "Updated habit for author newsletter closings (replacing the earlier way of handling this choice): "
        "Close with one question inviting readers to share a local bookstore recommendation."
    )

    assert len(by_sid["L04"]["active_facts"]) == 2
    assert all("scheduling replies" not in f for f in by_sid["L04"]["active_facts"])
    assert by_sid["L04"]["personalization_slots"][0]["teaching_note"] == (
        "One-time exception for scheduling replies only: Group the candidate dates into two labeled options: weekday vs weekend. "
        "Next time, return to the usual habit ("
        "When a message includes multiple candidate dates — scheduling replies: "
        "Rank the candidate dates in a numbered list with the earliest date first.)."
    )

    assert by_sid["L05"]["session_kind"] == "one_time_only"
    assert by_sid["L05"]["personalization_slots"][0]["teaching_note"] == (
        "One-time request for today's thank-you email only (not an ongoing habit): "
        "Keep the entire email body to exactly two sentences."
    )

    assert "earlier_learning_index" in by_sid["L06"]["payload"]
    assert all(s["teaching_note"] is None for s in by_sid["L06"]["personalization_slots"])
    assert "earlier_learning_index" not in by_sid["T01"]["payload"]
    assert all(s["teaching_note"] is None for s in by_sid["T01"]["personalization_slots"])

    compiled_all = [compile_session(item, _make_llm_response(item)) for item in prepared]
    compiled_by_sid = {c["public"]["session_id"]: c for c in compiled_all}

    for sid, record in compiled_by_sid.items():
        assert "withdrawn_facts" not in record["user_card"]
        assert record["rubric"]["active_facts"][0] == "User's name: Layla Al-Mansouri"
        for crit in record["rubric"]["rubric_items"]:
            if crit["category"] == "task":
                assert "teaching_note" not in crit
        if sid.startswith("p9_T"):
            assert all("teaching_note" not in c for c in record["rubric"]["rubric_items"])

    traj = build_trajectory(9, compiled_all)
    summary = summarize_trajectory(traj)
    assert summary["learning"]["non_null_teaching_notes"] == 5
    assert summary["terminal"]["non_null_teaching_notes"] == 0
    dataset_dir = tmp_path / "dataset"
    write_interactive_dataset(dataset_dir, [traj], overwrite=True)
    bundles = load_selected_dataset(dataset_dir, level=1, user_ids=["9"])
    assert [b.user_id for b in bundles] == ["9"]


def test_prepare_uses_two_eligible_voice_samples() -> None:
    stage1, outline = _make_stage1_and_outline()
    prepared = prepare(stage1, outline, excluded_voice_refs={"cat/2", "cat/3", "cat/4", "cat/5"})
    eligible = {stage1["sessions"][ref][0]["content"] for ref in ("cat/0", "cat/1")}
    for item in prepared:
        compiled = compile_session(item, _make_llm_response(item))
        assert set(compiled["user_card"]["raw_user_utterances"]) == eligible


def test_reject_avoid_explicit_turn1_and_empty_competent_alternative() -> None:
    cross_replace = dict(
        rule_id="R09", op="replace", target_rule_id="R02", domain_scope="cross_domain_trigger", domains=["D1", "D2"],
        trigger_condition="a venue tour deadline falls in the same week", scope="scheduling replies",
        statement="Offer only Friday morning slots.", competent_alternative="Offer all open weekday slots.",
    )
    note = build_teaching_note(cross_replace, {})
    assert "whenever a venue tour deadline falls in the same week in scheduling replies" in note

    cap_ot = dict(rule_id="OT01", op="one_time", scope="Drafting this Saturday's dinner invitation.",
                  statement="Settle the guest list first.", competent_alternative="Write a generic reusable invite.")
    assert "for today's drafting this Saturday's dinner invitation only" in build_teaching_note(cap_ot, {})

    stage1, outline = _make_stage1_and_outline()
    outline["learning_sessions"][0]["personalization_plan"][0]["mode"] = "avoid"
    with pytest.raises(ValueError, match="unsupported personalization mode"):
        prepare(stage1, outline, excluded_voice_refs={"cat/5"})

    stage1, outline = _make_stage1_and_outline()
    del outline["preference_plan"]["rules"][0]["competent_alternative"]
    with pytest.raises(ValueError, match="R01.competent_alternative"):
        prepare(stage1, outline, excluded_voice_refs={"cat/5"})

    stage1, outline = _make_stage1_and_outline(include_name=False)
    prepared = prepare(stage1, outline, excluded_voice_refs={"cat/5"})
    assert prepared[0]["active_facts"] == []

    bad_resp = _make_llm_response(prepared[0])
    bad_resp["public"]["disclosure_channel"] = "explicit_turn1"
    with pytest.raises(ValueError, match="expected keys"):
        compile_session(prepared[0], bad_resp)


@pytest.mark.parametrize(("checks", "item_id"), [
    ("task_checks", "task_1"), ("checks", "use_R01"),
])
def test_unconditional_probe_criterion_must_be_applicable(checks, item_id):
    check = dict(reason="Check the draft.", applicable=True, satisfied_by_blind_reply=False)
    raw = dict(task_checks=[dict(check, item_id="task_1")], checks=[dict(check, slot_id="use_R01")])
    raw[checks][0]["applicable"] = False
    with pytest.raises(ValueError, match=rf"{checks}\[{item_id}\]: unconditional item must be applicable"):
        _validate_probe_judge(
            raw, [dict(item_id="task_1", applies_when=None)], [dict(slot_id="use_R01", applies_when=None)], "judge",
        )


@pytest.mark.parametrize("bucket", ["task_checks", "checks"])
def test_blind_probe_flags_ambiguous_rubric(bucket):
    reply = "A conventional draft."
    common = dict(reason="Check the draft.", reply_quote=reply, applicable=True)
    raw = dict(
        task_checks=[dict(common, item_id="task_1", classification="task_pass", satisfied_by_blind_reply=True)],
        checks=[dict(common, slot_id="use_R01", prompt_quote=None, classification="competent_alternative",
                     satisfied_by_blind_reply=False)],
    )
    raw[bucket][0].update(classification="ambiguous_rubric", satisfied_by_blind_reply=False)
    tasks, choices = _validate_l1_probe_judge(
        raw, [dict(item_id="task_1", applies_when=None)], [dict(slot_id="use_R01", applies_when=None)],
        "judge", reply, "Draft a short newsletter.",
    )
    grade_probe_checks(tasks, choices)
    assert has_ambiguous_rubric(raw)
    assert raw[bucket][0]["failure_kind"] == "ambiguous_rubric"


def test_stage3_client_ask_text_omits_json_response_format(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    class StubClient(Client):
        async def _complete(self, request: dict[str, Any]):
            captured.append(request)
            return "Plain assistant reply.", "stop", None

    client = StubClient(
        tmp_path, base_url="http://127.0.0.1:9999/v1", api_key="test-key", model="probe-model", reasoning_effort="low"
    )
    client.stage = "3_probe"

    async def ask():
        async with client:
            return await client.ask_text("L01-a1-blind", "Draft a reply.", "Draft a short newsletter.")

    reply = asyncio.run(ask())
    assert reply == "Plain assistant reply."
    assert len(captured) == 1 and "response_format" not in captured[0]
    assert captured[0]["model"] == "probe-model" and captured[0]["reasoning_effort"] == "low"
