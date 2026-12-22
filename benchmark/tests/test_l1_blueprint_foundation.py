import asyncio
from copy import deepcopy
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import __main__ as cli
from benchmark.l1_synthesis.blueprint import common
from benchmark.l1_synthesis.blueprint.audit_io import validate_decision
from benchmark.l1_synthesis.blueprint.b1_domains import run_b1
from benchmark.l1_synthesis.blueprint.b4_editor import edit_b4_session
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_grading import build_eval_rubric_items, regrade_changed_items
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit, compute_unified_field_diffs
from benchmark.l1_synthesis.blueprint.prompts import CLUSTER_WORKFLOWS, EXTRACT_SEEDS
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_fixtures import OfflineClient, _cluster, _seed, _source
from benchmark.tests.l1_blueprint_fixtures import synthesis_response
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server


@pytest.fixture(autouse=True)
def local_requests(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(common, "RETRY_DELAYS", (0,))


def test_cli_request_defaults_at_the_http_boundary(tmp_path, monkeypatch):
    def handle(request):
        prompt, text = [m["content"] for m in request.body["messages"]]
        return JsonResponse(chat_completion(synthesis_response(prompt, text)))

    raw = {"conversations": {"work": [
        {"conversations": [{"role": "user", "content": f"Draft a status note for {recipient}."}]}
        for recipient in ("the editor", "the partner")
    ]}}
    write_json(tmp_path / "raw_data_example_persona1.json", {"1": raw})
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    with local_openai_server(handle) as (url, requests):
        args = ["--env-file", str(tmp_path / "missing"), "--base-url", url, "--raw-personas-dir", str(tmp_path),
                "--personas", "1", "--run-dir", str(tmp_path), "--model", "author", "--verify-turn1",
                "--verify-model", "blind", "--verify-judge-model", "judge"]
        assert cli.main(args) == 0
    config = read_json(tmp_path / "batch_summary.json")["config"]
    assert config["no_stream"] and config["max_validation_retries"] == 3
    assert cli._parser().parse_args([*args, "--no-stream"]).no_stream
    assert not cli._parser().parse_args([*args, "--stream"]).no_stream
    assert {r.body["model"] for r in requests} == {"author", "blind", "judge"}
    for request in requests:
        data = request.body
        assert not data.get("stream", False) and "stream_options" not in data
        assert data["max_tokens"] == 65536
        assert data["reasoning_effort"] == (
            "low" if data["messages"][0]["content"].startswith(NOSKILL_TURN1_SYSTEM_PROMPT) else "high"
        )


def checked(url, tmp_path, retries):
    async def run():
        async with Client(tmp_path, api_key="test", base_url=url, stream=False, max_tokens=65536) as client:
            return await common.ask_checked(
                client, "test", "Review", "## Draft", lambda v: validate_decision(v, {"prompt"}), retries,
            )
    return asyncio.run(run())


PASS = dict(decision="pass", findings=[])


def test_direct_b1_allows_three_technical_retries(tmp_path):
    client = OfflineClient(tmp_path, {
        CLUSTER_WORKFLOWS: ["{", "{", "{", _cluster()], EXTRACT_SEEDS: [_seed()],
    })
    result = asyncio.run(run_b1(client, _source()))
    assert result["workflows"][0]["workflow_id"] == "W1"


@pytest.mark.parametrize("truncated", [
    '{"item_checks":[{"item_id":"T1","status":"pass","reason":"ok"}',
    '```json\n{"a":[{"b":1} ',
    '```json\n{"a":[{"b":1}\n```',
    '```json\n{"decision":"pass","findings":[]}',
    '{"a":[1}}',
    '{"a":"unfinished }',
])
def test_structural_truncation_retries_before_json_repair(tmp_path, truncated):
    async def run():
        async with Client(tmp_path, api_key="test", base_url=url, stream=False) as client:
            return await common.ask_checked(client, "nested", "Review", "## Draft", lambda value: value, 1)

    sequence = iter([truncated, PASS])
    with local_openai_server(lambda _: JsonResponse(chat_completion(next(sequence)))) as (url, calls):
        assert asyncio.run(run()) == PASS
    assert ["response_format" in call.body for call in calls] == [True, False]
    assert "incomplete JSON object" in calls[-1].body["messages"][1]["content"]
    with local_openai_server(lambda _: JsonResponse(chat_completion(truncated))) as (url, calls):
        with pytest.raises(UnverifiedAudit, match="incomplete JSON object"):
            asyncio.run(run())
    assert len(calls) == 2


@pytest.mark.parametrize("response", [
    '{"decision":"pass","findings":[],}',
    '```json\n{"decision":"pass","findings":[]}\n```',
    json.dumps(dict(decision="revise", findings=[dict(
        target="prompt", evidence='The literal "}]{" is escaped. Backslash: \\', change="Clarify the quote.",
    )])),
])
def test_complete_json_accepts_repair_and_ignores_quoted_delimiters(tmp_path, response):
    with local_openai_server(lambda _: JsonResponse(chat_completion(response))) as (url, calls):
        verdict = checked(url, tmp_path, 0)
    assert verdict["decision"] == ("revise" if "revise" in response else "pass")
    assert len(calls) == 1


@pytest.mark.parametrize("bad", ['{"decision":"pass","findings":[]', "not json", "", "[]"])
def test_json_failure_retries_in_plain_mode_with_feedback(tmp_path, bad):
    responses = iter([bad, dict(decision="pass"), PASS])
    with local_openai_server(lambda _: JsonResponse(chat_completion(next(responses)))) as (url, calls):
        assert checked(url, tmp_path, 2) == PASS
    assert ["response_format" in c.body for c in calls] == [True, False, False]
    for call in calls[1:]:
        user = call.body["messages"][1]["content"]
        assert "## Draft" in user and "Validation Feedback" in user
    assert "expected fields" in user


def test_incomplete_response_reuses_the_same_request(tmp_path):
    choices = iter(["length", "stop"])
    with local_openai_server(lambda _: JsonResponse(chat_completion(PASS, finish_reason=next(choices)))) as (url, calls):
        assert checked(url, tmp_path, 1) == PASS
    assert len(calls) == 2 and calls[0].body == calls[1].body
    metrics = [json.loads(line) for line in (tmp_path / "api_metrics.jsonl").read_text().splitlines()]
    assert [m["retry"] for m in metrics] == [False, True]


@pytest.mark.parametrize("last", [
    JsonResponse(chat_completion(PASS, finish_reason="length")),
    JsonResponse(chat_completion('{"decision":')),
    JsonResponse(chat_completion({"decision": "invalid"})),
    JsonResponse({"error": {"message": "unavailable"}}, status=503),
])
def test_mixed_failures_share_one_technical_budget(tmp_path, last):
    sequence = iter([
        JsonResponse({"error": {"message": "overloaded"}}, status=429),
        JsonResponse(chat_completion(PASS, finish_reason="length")),
        JsonResponse(chat_completion("bad JSON")),
        last,
    ])
    with local_openai_server(lambda _: next(sequence)) as (url, calls):
        with pytest.raises(UnverifiedAudit, match="test:") as exc:
            checked(url, tmp_path, 3)
    assert len(calls) == 4 and "response_format" not in calls[-1].body
    assert not isinstance(exc.value, QualityFailure) and exc.value.__cause__ is not None


@pytest.mark.parametrize("error", [UnverifiedAudit("unverified"), TimeoutError("timeout")])
def test_technical_errors_precede_quality_failures(error):
    async def fail(exc):
        raise exc
    with pytest.raises(type(error)):
        asyncio.run(common.gather_limited([QualityFailure("revise"), error], fail, 2, prefer_technical=True))


def session():
    spec = dict(session_id="T01", phase="terminal", session_kind="reuse", active_facts=["User's name: Lee"],
                active_slots=[dict(dimension_id="W1_1", state="reuse", scope="When comparing vendors",
                                   prefer="Recommend a single vendor.", superseded_prefer=None,
                                   source_session_ids=["L01"], teaching_note=None)])
    record = dict(
        session_id="T01",
        prompt=dict(initial_prompt="Compare these offers. A costs $12 and B costs $10.",
                    task_goal="I need a comparison.", on_demand_facts=[]),
        rubric=dict(task_items=[dict(requirement="Compares the offers."), dict(requirement="Uses both prices.")],
                    personalization_items=[dict(dimension_id="W1_1", requirement="Recommends A.")], teaching_notes=[]),
    )
    return spec, record


def test_grader_retries_unparseable_output_with_the_original_scoring_inputs(tmp_path):
    async def run():
        async with Client(tmp_path, api_key="test", base_url=url, stream=False) as client:
            messages = [dict(role="system", content="Review."), dict(role="user", content='{"rubric":[]}')]
            return await common.checked_messages(client, "grade", messages, lambda v: v, 1, grading=True)

    sequence = iter(["Unrelated plain text.", PASS])
    with local_openai_server(lambda _: JsonResponse(chat_completion(next(sequence)))) as (url, calls):
        assert asyncio.run(run()) == PASS
    assert calls[1].body["messages"] == calls[0].body["messages"]
    assert "response_format" not in calls[1].body


def test_editor_retries_broken_json_without_copying_it_into_the_next_answer(tmp_path):
    spec, record = session()
    opening = "Which offer should I take? A costs $12 and B costs $10."
    broken = '{"record":{"prompt":{"initial_prompt":"broken draft'
    patch = dict(session_id="T01", prompt=dict(initial_prompt=opening))
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [broken, dict(record=patch, summary="Neutral opening.")]})
    result = asyncio.run(edit_b4_session(client, spec, record, [dict(target="initial_prompt")], max_validation_retries=1))
    assert result["record"] == dict(record, prompt=dict(record["prompt"], initial_prompt=opening))
    assert broken not in client.calls[-1][1] and "incomplete JSON object" in client.calls[-1][1]
    assert "a/rubric" not in result["unified_diff"]
    path, = (tmp_path / "validation_errors").glob("*.json")
    failure = read_json(path)
    assert failure["response"] == broken and failure["error"] == "incomplete JSON object"
    assert failure["label"] == "b4-T01-edit" and failure["attempt"] == 1


@pytest.mark.parametrize("invalid", [
    {"prompt": None}, {"prompt": {"extra": "material"}}, {"rubric": {"teaching_notes": ["irrelevant"]}},
    {"prompt": {"task_goal": "New goal."}}, {"rubric": {"task_items": []}}, {"unknown": 1},
])
def test_short_edit_still_checks_full_record_and_permissions(tmp_path, invalid):
    spec, record = session()
    patch = dict(session_id="T01", prompt=dict(initial_prompt="Changed request.")) | invalid
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [dict(record=patch, summary="Reworded.")]})
    with pytest.raises(UnverifiedAudit):
        asyncio.run(edit_b4_session(client, spec, record, [dict(target="initial_prompt")], max_validation_retries=0))


def test_editor_binds_record_and_retains_competing_choices(tmp_path):
    spec, record = session()
    spec["active_slots"][0].update(reason="legacy rationale", extra_private="unrelated")
    fixed = dict(record, rubric=dict(record["rubric"], personalization_items=[
        dict(dimension_id="W1_1", requirement="Recommends exactly one vendor, either A or B."),
    ]))
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [
        dict(record=dict(fixed, session_id="T02"), summary="Changed identity"),
        dict(record=fixed, summary="Accept either option."),
    ]})
    findings = [dict(target="personalization_items", evidence="A is required.", change="Accept either vendor.")]
    edited = asyncio.run(edit_b4_session(client, spec, record, findings, max_validation_retries=1))
    system, text = client.calls[0]
    assert "# Instruction" in system and "# Important Notes" in system
    assert "opposite" in system and "on_demand_facts" in system and "Only then update the rubric" in system
    assert "session_id changed" in client.calls[1][1]
    assert "Recommend a single vendor." in text and "Accept either vendor." in text
    slots = json.loads(text.split("\n", 1)[1])["spec"]["active_slots"]
    assert slots == [{k: v for k, v in row.items() if k != "teaching_note"} for row in session()[0]["active_slots"]]
    assert edited["record"] == fixed and edited["record"]["prompt"] == record["prompt"]
    assert edited["unified_diff"] == compute_unified_field_diffs(record, fixed)
    assert "either A or B" in edited["unified_diff"] and "a/prompt" not in edited["unified_diff"]


@pytest.mark.parametrize("field,target", [
    ("initial_prompt", "personalization_items"), ("task_goal", "W1_1"), ("on_demand_facts", "P_W1_1"),
    ("task_items", "task_goal"), ("personalization_items", "initial_prompt"), ("teaching_notes", "T1"),
])
def test_editor_rejects_cross_field_edits_and_allows_objection(tmp_path, field, target):
    spec, record = session()
    spec["active_slots"][0].update(state="introduce", teaching_note="Choose one.")
    record["rubric"]["teaching_notes"] = ["Choose one."]
    proposed = deepcopy(record)
    if field in record["prompt"]:
        proposed["prompt"][field] = ["A is available."] if field == "on_demand_facts" else "Pick vendor A."
    elif field == "teaching_notes":
        proposed["rubric"][field][0] = "Choose A."
    else:
        proposed["rubric"][field][0]["requirement"] = "Recommends B."
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [
        dict(record=proposed, summary="Other field."), dict(unresolved="Requested edit conflicts with the rule."),
    ]})
    result = asyncio.run(edit_b4_session(client, spec, record, [dict(target=target)], max_validation_retries=1))
    assert result["unresolved"] and result["unified_diff"] == ""
    assert f"unauthorized edit to {'prompt' if field in record['prompt'] else 'rubric'}.{field}" in client.calls[1][1]


@pytest.mark.parametrize("target,field,sibling", [
    ("P_W1_1", "personalization_items", "P_W1_2"),
    ("W1_1", "personalization_items", "P_W1_2"),
    ("T1", "task_items", "T2"),
])
def test_item_target_preserves_siblings_on_retry(tmp_path, target, field, sibling):
    spec, record = session()
    spec["active_slots"].append(dict(spec["active_slots"][0], dimension_id="W1_2", prefer="Lead with the date."))
    record["rubric"]["personalization_items"].append(dict(dimension_id="W1_2", requirement="Starts with the date."))
    fixed = deepcopy(record)
    fixed["prompt"]["initial_prompt"] = "Compare offers: A costs $12 and B costs $10."
    fixed["rubric"][field][0]["requirement"] = "Compares terms." if target == "T1" else "Recommends one vendor."
    proposed = deepcopy(fixed)
    proposed["rubric"][field][1]["requirement"] = "Other change."
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [
        dict(record=proposed, summary="Edited both."), dict(record=fixed, summary="Edited one."),
    ]})
    findings = [dict(target=target), dict(target="initial_prompt")]
    result = asyncio.run(edit_b4_session(client, spec, record, findings, max_validation_retries=1))
    assert result["record"] == fixed
    assert f"unauthorized edit to {sibling}" in client.calls[1][1]


@pytest.mark.parametrize("malformed", ["", '{"record":', "{??}"])
def test_editor_retry_keeps_last_candidate_and_all_unauthorized_targets(tmp_path, malformed):
    spec, record = session()
    bad = deepcopy(record)
    bad["prompt"]["task_goal"] = "Changed goal."
    bad["rubric"]["task_items"][1]["requirement"] = "Changed prices."
    bad["rubric"]["personalization_items"][0]["requirement"] = "Changed vendor."
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [
        dict(record=bad, summary="Changed unrelated items."), malformed,
        dict(unresolved="Fixing the price also requires a T2 change."),
    ]})
    result = asyncio.run(edit_b4_session(client, spec, record, [dict(target="T1")], max_validation_retries=2))
    assert result["unresolved"]
    assert json.loads(client.calls[0][1].partition("\n")[2])["authorized_targets"] == ["T1"]
    for _, text in client.calls[1:]:
        feedback = text.partition("## Validation Feedback")[2]
        assert all(target in feedback for target in ("prompt.task_goal", "T2", "P_W1_1", "authorized_targets"))
        assert "Changed unrelated items." in text
    assert "complete valid JSON" in client.calls[-1][1]


def test_authorized_prompt_change_allows_related_rubric_updates(tmp_path):
    spec, record = session()
    record["prompt"]["on_demand_facts"] = ["Prices are in USD."]
    updated = deepcopy(record)
    updated["prompt"].update(initial_prompt="Compare A at €12 and B at €10.", on_demand_facts=["Prices are in EUR."])
    updated["rubric"]["task_items"] = [dict(requirement="Compares the offers using both euro prices.")]
    updated["rubric"]["personalization_items"][0]["requirement"] = "Recommends either A or B."
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [dict(record=updated, summary="Use the corrected prices.")]})
    findings = [dict(target=t) for t in ("initial_prompt", "on_demand_facts/1", "task_items", "W1_1")]
    assert asyncio.run(edit_b4_session(client, spec, record, findings))["record"] == updated


def test_editor_objection_has_no_mutation_or_fake_diff(tmp_path):
    spec, record = session()
    reason = "The proposed instruction names a preferred vendor, making the comparison one-sided."
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [dict(unresolved=reason)]})
    result = asyncio.run(edit_b4_session(client, spec, record, [dict(change="Specify vendor A.")]))
    assert result == dict(unresolved=reason, unified_diff="")
    assert record == session()[1]


def test_regrade_checks_only_targeted_or_changed_items(tmp_path):
    spec, record = session()
    items = build_eval_rubric_items(spec, record["rubric"])
    scores = {i["item_id"]: dict(item_id=i["item_id"], status="pass", reason="Previously passed.") for i in items}
    record["rubric"]["task_items"][0]["requirement"] = "Compares both offers for the same order."
    scores_to_return = [dict(item_id=iid, status="fail", reason="Missing detail.") for iid in ("T1", "P_W1_1")]

    async def run():
        async with Client(tmp_path, base_url=url, api_key="test", stream=False) as client:
            return await regrade_changed_items(client, "regrade", spec, record, "The same reply.",
                previous_items=items, previous_checks=scores, target_item_ids={"P_W1_1"})

    with local_openai_server(lambda _: JsonResponse(chat_completion(dict(item_checks=scores_to_return)))) as (url, calls):
        result = asyncio.run(run())
    request, = calls
    data = json.loads(request.body["messages"][1]["content"])
    assert [i["item_id"] for i in data["rubric"]] == ["T1", "P_W1_1"]
    assert result["T2"] == scores["T2"] and result["T1"]["status"] == result["P_W1_1"]["status"] == "fail"


@pytest.mark.parametrize("facts", [
    ["First.", "Third."], ["First.", "Third.", "Revised."], ["First.", "New.", "Second.", "Third."],
])
def test_indexed_fact_cannot_shift_or_remove_positions(tmp_path, facts):
    spec, record = session()
    record["prompt"]["on_demand_facts"] = ["First.", "Second.", "Third."]
    proposed = dict(record, prompt=dict(record["prompt"], on_demand_facts=facts))
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [dict(record=proposed, summary="Changed the facts.")]})
    with pytest.raises(UnverifiedAudit, match="unauthorized edit to prompt.on_demand_facts"):
        asyncio.run(edit_b4_session(client, spec, record, [dict(target="on_demand_facts/2")],
                                    max_validation_retries=0))


@pytest.mark.parametrize("revised", [
    ["Compares the offers."], ["Compares the offers.", "Replaces T2."],
    ["Inserted.", "Compares the offers.", "Uses both prices."],
])
def test_joint_task_correction_and_addition_requires_preserved_positions_and_append(tmp_path, revised):
    spec, record = session()
    tasks = [dict(requirement=text) for text in revised]
    proposed = dict(record, rubric=dict(record["rubric"], task_items=tasks))
    fixed = deepcopy(record)
    fixed["rubric"]["task_items"][1:] = [dict(requirement="Reports prices."), dict(requirement="Names vendors.")]
    client = OfflineClient(tmp_path, {EDIT_B4_SESSION: [
        dict(record=proposed, summary="Restructured."), dict(record=fixed, summary="Corrected and appended."),
    ]})
    findings = [dict(target="T2"), dict(target="add_task_item")]
    result = asyncio.run(edit_b4_session(client, spec, record, findings, max_validation_retries=1))
    assert result["record"] == fixed and "unauthorized edit" in client.calls[1][1]
