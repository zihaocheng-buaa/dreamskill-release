import asyncio
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.contracts import UnverifiedAudit
from benchmark.l1_synthesis.blueprint import b2_final, run_b1, run_b2_workflow
from benchmark.l1_synthesis.blueprint.common import profile_section, quote_normalized
from benchmark.l1_synthesis.blueprint.prompts import (
    AUDIT_B2_WORKFLOW, CLUSTER_WORKFLOWS, EDIT_B2_WORKFLOW, EXTRACT_SEEDS, WORKFLOW_FINAL,
)
from benchmark.l1_synthesis.source import excluded_voice_refs, is_usable_utterance, load
from benchmark.tests.l1_blueprint_fixtures import OfflineClient, _b1, _b2_audit, _cluster, _final, _seed, _source


def _entry(content="Please compare the new venues.", **metadata):
    return dict(conversations=[dict(role="user", content=content)], **metadata)


def test_exact_withdrawn_preference_excludes_siblings_and_voice_refs():
    raw = dict(conversations={
        "work": [
            _entry(who=" Ada ", preference=" SHORT LISTS ", topic_preference="list format"),
            _entry(who="ada", prev_pref="Short lists"),
            _entry(who="Grace", preference="short lists"),
            _entry(who="Ada", preference="short lists for internal use"),
            _entry(who="Ada", preference="Rank by risk", prev_pref="short lists"),
        ],
        "archive": [_entry(who="ADA", pref_type="ask_to_forget", prev_pref=" short lists ")],
    })
    data = load(1, raw)
    assert data["withdrawn_topics"] == [
        dict(ref="work/0", reason="withdrawn_preference_match", topic="list format"),
        dict(ref="work/1", reason="withdrawn_preference_match", topic="Short lists"),
        dict(ref="archive/0", reason="ask_to_forget", topic=" short lists "),
    ]
    assert excluded_voice_refs(raw) == {"work/0", "work/1", "archive/0"}
    assert set(data["sessions"]) == {f"work/{index}" for index in (2, 3, 4)}
    assert {entry["ref"] for entry in data["utterance_pool"]} == set(data["sessions"])


def test_withdrawal_matching_ignores_blank_speakers_and_multimodal_entries():
    raw = dict(conversations={
        "work": [
            None,
            _entry(who=" ", preference="Short lists"),
            _entry(who="Ada", preference="Rank by risk"),
            _entry(who="Ada", preference=" "),
        ],
        "archive": [
            _entry(who="", pref_type="ask_to_forget", prev_pref="Short lists"),
            _entry(who="Ada", pref_type="ask_to_forget", prev_pref=" "),
        ],
        "multimodal": [_entry(who="Ada", pref_type="ask_to_forget", prev_pref="Rank by risk")],
    })
    assert set(load(1, raw)["sessions"]) == {"work/1", "work/2", "work/3"}
    assert excluded_voice_refs(raw) == {"archive/0", "archive/1"}


def test_source_skips_corrupt_session_and_filters_only_unusable_openings():
    opening = _entry()
    corrupt = _entry()
    corrupt["conversations"].append(dict(role="assistant", content=["invalid"]))
    opening["conversations"].insert(0, dict(role="user", content=" \n "))
    opening["conversations"].append(dict(role="assistant", content=" \t "))
    data = load(1, dict(conversations={"work": [
        _entry("..."), corrupt, _entry("USER QUERY"), opening, _entry("  "), _entry("Help me"),
    ]}))
    assert data["raw_session_count"] == 4
    assert set(data["sessions"]) == {"work/0", "work/2", "work/3", "work/5"}
    assert data["sessions"]["work/3"] == _entry()["conversations"]
    assert data["utterance_pool"] == [dict(ref="work/3", text=_entry()["conversations"][0]["content"])]


@pytest.mark.parametrize("text", [
    "", "Query", "PROMPT", "  test  ", "USER QUERY", "...", "... ... ... ...",
    "Extraordinary maintenance", "go up now", "你好吗？？？",
])
def test_unusable_utterance_thresholds(text):
    assert not is_usable_utterance(text)


@pytest.mark.parametrize("text", ["为什么有的明星一夜之间风评就会突然变化？", "请帮我改邮件", "Use a checklist"])
def test_usable_utterance_accepts_cjk_and_short_english_openings(text):
    assert is_usable_utterance(text)


def test_profile_section_keeps_safe_fields_and_deduplicates_career_and_summary():
    data = load(1, dict(
        name="Ada",
        career={"specialty": "Acoustic design"},
        bio={"specialty": "Acoustic design", "focus": "Community venues", "therapy_notes": "Private notes"},
        backstory="Former stage technician",
        education="Sound engineering",
        city_of_residence="Halifax",
        demographics={"health_status": "Private health", "financial_status": "Private finances"},
        interests="Field recording",
        technology_use="Audio editing",
        psychological_triggers_and_sensitivities="Private triggers",
        therapy_and_recovery_goals="Private therapy",
        health="Private health",
        conversations={},
    ))
    assert profile_section(data["profile"], "User Role").splitlines()[1:] == [
        "- Name: Ada",
        "- Specialty: Acoustic design",
        "- Focus: Community venues",
        "- Backstory: Former stage technician",
        "- Education: Sound engineering",
        "- City of residence: Halifax",
        "- Interests: Field recording",
        "- Technology use: Audio editing",
    ]
    empty = load(253, dict(conversations={}, sensitive_information="private", health="Private health"))
    assert profile_section(empty["profile"], "User Role").splitlines()[1:] == [
        "- Role: Infer the user's recurring role, habits, and speaking style from the past conversations.",
    ]


def test_quote_normalized_maps_typography_and_whitespace():
    assert quote_normalized(" \r\n‘Keep’\t“both”\rnotes – here—now ") == "'Keep' \"both\" notes - here-now"


def test_b1_accepts_normalized_user_quote(tmp_path):
    raw = _source()
    raw["sessions"]["work/0"][0]["content"] = "I’d prefer\r\n“setup risk” — first, please."
    quote = "I'd prefer \"setup risk\" - first"
    client = OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed(quote=quote)]})
    result = asyncio.run(run_b1(client, raw, max_validation_retries=0))
    assert result["workflows"][0]["preferences"][0]["evidence"] == [dict(ref="work/0", turn=1, quote=quote)]


@pytest.mark.parametrize("quote", [".", "..."])
def test_b1_rejects_punctuation_only_user_quote(tmp_path, quote):
    raw = _source()
    raw["sessions"]["work/0"][0]["content"] = "I usually check setup risk first..."
    client = OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed(quote=quote)]})
    with pytest.raises(UnverifiedAudit, match="expected a verbatim user quote"):
        asyncio.run(run_b1(client, raw, max_validation_retries=0))


@pytest.mark.parametrize("old_digest", [None, "old-prompt-digest"])
def test_b1_regenerates_stale_checkpoint_after_source_hygiene(tmp_path, old_digest):
    raw = _source()
    path = tmp_path / "b1_workflows.json"
    responses = {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]}
    result = asyncio.run(run_b1(OfflineClient(tmp_path, responses), raw))
    prior = read_json(path)
    expected_digest = sha256(f"{CLUSTER_WORKFLOWS}\n---\n{EXTRACT_SEEDS}".encode()).hexdigest()[:16]
    assert prior.pop("prompt_digest") == expected_digest
    prior["other_sessions"].append("work/2")
    if old_digest is not None:
        prior["prompt_digest"] = old_digest
    write_json(path, prior)

    client = OfflineClient(tmp_path, responses)
    assert asyncio.run(run_b1(client, raw)) == result
    assert [prompt for prompt, _ in client.calls] == [CLUSTER_WORKFLOWS, EXTRACT_SEEDS]
    assert read_json(path)["prompt_digest"] == expected_digest


@pytest.mark.parametrize(("serialized", "error"), [
    ("{", "Expecting property name"),
    ('{"prompt_digest": 42}', "invalid prompt_digest"),
    ('{"prompt_digest": "old"}', "expected fields"),
])
def test_b1_rejects_corrupted_checkpoint(tmp_path, serialized, error):
    path = tmp_path / "b1_workflows.json"
    path.write_text(serialized, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        asyncio.run(run_b1(OfflineClient(tmp_path), _source()))
    assert path.read_text(encoding="utf-8") == serialized


def _run_b2(client, b1, **options):
    return asyncio.run(run_b2_workflow(client, b1, b1["workflows"][0], max_validation_retries=0, **options))


def _b2_client(path):
    return OfflineClient(path, {b2_final.WORKFLOW_FINAL: [_final()], b2_final.AUDIT_B2_WORKFLOW: [_b2_audit()]})


def test_b2_revises_schema_valid_previous_candidate_with_insufficient_queries(tmp_path):
    b1 = _b1()
    final = _run_b2(_b2_client(tmp_path), b1)
    previous = dict(final, queries=final["queries"][:1])
    client = OfflineClient(tmp_path, {EDIT_B2_WORKFLOW: [dict(record=_final(), summary="Added second scenario.")],
                                       AUDIT_B2_WORKFLOW: [_b2_audit()]})
    feedback = "Keep the venue examples and add another distinct scenario."

    assert _run_b2(client, b1, previous=previous, empirical_feedback=feedback) == final
    assert [prompt for prompt, _ in client.calls] == [EDIT_B2_WORKFLOW, AUDIT_B2_WORKFLOW]
    editor_input = client.calls[0][1]
    assert "Previous Candidate\n" in editor_input
    assert previous["queries"][0]["query"] in editor_input
    assert "under-tested" in editor_input and feedback in editor_input


@pytest.mark.parametrize(("patch", "error"), [
    (dict(workflow_id="W2"), "invalid checkpoint workflow_id"),
    (dict(dimensions=[None]), "at least two dimensions"),
    (
        dict(queries=[dict(query="Please compare the bids.", triggered_preferences=None)]),
        "invalid B2 query",
    ),
    (
        dict(queries=[dict(query="Please compare the bids.", triggered_preferences=[
            dict(dimension_id="W1_9", index=1, reason="Venue bids"),
        ])]),
        "B2 query reference: expected fields",
    ),
])
def test_b2_rejects_malformed_previous_before_editor_call(tmp_path, patch, error):
    previous = dict(b2_final._enrich(_final(), "W1"), **patch)
    client = OfflineClient(tmp_path)
    with pytest.raises(ValueError, match=error):
        _run_b2(client, _b1(), previous=previous)
    assert not client.calls


@pytest.mark.parametrize(("bundles", "error"), [
    ([[1, 2], [1, 2], [1], [1]], "repeated single-preference active set"),
    ([[1, 2], [1], [1]], "under-tested"),
    ([[1, 2], [1], [2]], None),
    ([[1, 2], [1, 2]], None),
])
def test_b2_query_coverage_disallows_repeating_only_the_same_singleton(bundles, error):
    candidate = dict(_final(), queries=[
        dict(query=f"Venue scenario {number}", triggered_preferences=[dict(index=i, reason="Venue bids") for i in bundle])
        for number, bundle in enumerate(bundles, 1)
    ])
    if error is None:
        assert b2_final._validate_final(candidate, "W1") == candidate
    else:
        with pytest.raises(ValueError, match=error):
            b2_final._validate_final(candidate, "W1")


@pytest.mark.parametrize("receipt_state", ["missing-file", "missing-digest", "old-digest"])
def test_b2_regenerates_pre_step_4_checkpoint(tmp_path, receipt_state):
    b1 = _b1()
    final = _run_b2(_b2_client(tmp_path), b1)
    candidate_path = tmp_path / "b2_W1.json"
    audit_path = tmp_path / "b2_W1_audit.json"
    stale = dict(final, queries=final["queries"][:1])
    write_json(candidate_path, stale)
    with pytest.raises(ValueError, match="under-tested"):
        _run_b2(OfflineClient(tmp_path), b1)

    if receipt_state == "missing-file":
        audit_path.unlink()
    else:
        receipt = read_json(audit_path)
        del receipt["audit_prompt_digest"]
        if receipt_state == "old-digest":
            receipt["audit_prompt_digest"] = "old-digest"
        write_json(audit_path, receipt)

    client = _b2_client(tmp_path)
    assert _run_b2(client, b1) == read_json(candidate_path) == final
    assert [prompt for prompt, _ in client.calls] == [WORKFLOW_FINAL, AUDIT_B2_WORKFLOW]
    assert read_json(audit_path)["audit_passed"] is True


def test_b2_retries_stale_checkpoint_after_unsuccessful_regeneration(tmp_path):
    b1 = _b1()
    final = _run_b2(_b2_client(tmp_path), b1)
    write_json(tmp_path / "b2_W1.json", dict(final, queries=final["queries"][:1]))
    audit_path = tmp_path / "b2_W1_audit.json"
    audit_path.unlink()
    failed = OfflineClient(tmp_path, {WORKFLOW_FINAL: [dict(_final(), queries=[])]})
    with pytest.raises(UnverifiedAudit, match="expected B2 queries"):
        _run_b2(failed, b1)
    assert read_json(audit_path)["audit_passed"] is False
    assert _run_b2(_b2_client(tmp_path), b1) == final


@pytest.mark.parametrize(("serialized", "error"), [
    ("{", "Expecting property name"),
    ("null", "expected fields"),
    (json.dumps(dict(workflow_id="W2", dimensions=[], queries=[])), "invalid checkpoint workflow_id"),
    (json.dumps(dict(workflow_id="W1", dimensions=[None], queries=[])), "at least two dimensions"),
])
def test_b2_rejects_malformed_checkpoint_even_without_an_audit(tmp_path, serialized, error):
    path = tmp_path / "b2_W1.json"
    path.write_text(serialized, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _run_b2(OfflineClient(tmp_path), _b1())
    assert path.read_text(encoding="utf-8") == serialized


class OfflineProbe:
    model = "probe-model"
    reasoning_effort = "low"

    def __init__(self):
        self.queries = []

    async def ask_text(self, label, system_prompt, query, *, cache):
        self.queries.append(query)
        return "A competent reply to the public task."


@pytest.mark.parametrize("replies", [[None, None], ["", "  "]])
def test_b2_reprobes_when_approved_replies_lack_text(tmp_path, replies):
    b1 = _b1()
    prober = OfflineProbe()
    final = _run_b2(_b2_client(tmp_path), b1, probe_client=prober)
    audit_path = tmp_path / "b2_W1_audit.json"
    receipt = read_json(audit_path)
    receipt["rounds"][-1]["probe_replies"] = replies
    write_json(audit_path, receipt)

    prober.queries.clear()
    client = OfflineClient(tmp_path, {AUDIT_B2_WORKFLOW: [_b2_audit()]})
    assert _run_b2(client, b1, probe_client=prober) == final
    assert prober.queries == [item["query"] for item in final["queries"]]
    assert [prompt for prompt, _ in client.calls] == [AUDIT_B2_WORKFLOW]


@pytest.mark.parametrize("changed", [
    "WORKFLOW_FINAL", "EDIT_B2_WORKFLOW", "AUDIT_B2_WORKFLOW", "model", "reasoning_effort", "markdown", "base_url",
])
def test_b2_invalidates_approval_when_effective_contract_changes(tmp_path, monkeypatch, changed):
    b1 = _b1()
    audit_path = tmp_path / "b2_W1_audit.json"
    prober = OfflineProbe()
    if changed == "base_url":
        prober.api = SimpleNamespace(base_url="https://first.example/v1")
    final = _run_b2(_b2_client(tmp_path), b1, probe_client=prober)
    original_digest = read_json(audit_path)["audit_prompt_digest"]
    prober.queries.clear()
    assert _run_b2(OfflineClient(tmp_path), b1, probe_client=prober) == final
    assert not prober.queries

    if changed in {"WORKFLOW_FINAL", "EDIT_B2_WORKFLOW", "AUDIT_B2_WORKFLOW"}:
        monkeypatch.setattr(b2_final, changed, getattr(b2_final, changed) + "\nUpdated requirement.")
    elif changed == "markdown":
        b1["workflows"][0]["typical_matters"].append("Outdoor festival staging")
    elif changed == "base_url":
        prober.api.base_url = "https://second.example/v1"
    else:
        monkeypatch.setattr(prober, changed, "different")
    client = _b2_client(tmp_path)
    assert _run_b2(client, b1, probe_client=prober) == final
    assert [prompt for prompt, _ in client.calls] == [b2_final.WORKFLOW_FINAL, b2_final.AUDIT_B2_WORKFLOW]
    assert prober.queries == [item["query"] for item in final["queries"]]
    assert read_json(audit_path)["audit_prompt_digest"] != original_digest


def test_b1_regenerates_stale_checkpoint_with_remapped_profile_but_rejects_current_mismatch(tmp_path):
    raw = _source()
    b1_path = tmp_path / "b1_workflows.json"
    saved = asyncio.run(run_b1(OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]}), raw))
    remapped = dict(saved["profile"], extra_attributes={"technology_use": "daily"})
    stale = {k: v for k, v in saved.items() if k != "prompt_digest"}
    stale["profile"] = remapped
    write_json(b1_path, stale)
    client = OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]})
    rebuilt = asyncio.run(run_b1(client, raw))
    assert rebuilt == saved
    assert [prompt for prompt, _ in client.calls] == [CLUSTER_WORKFLOWS, EXTRACT_SEEDS]

    mismatched_current = dict(read_json(b1_path), profile=remapped)
    write_json(b1_path, mismatched_current)
    with pytest.raises(ValueError, match="persona or profile differs from source"):
        asyncio.run(run_b1(OfflineClient(tmp_path), raw))

    six_workflows = [
        dict(saved["workflows"][0], workflow_id=f"W{i}", session_refs=[f"s{i}a", f"s{i}b"],
             preferences=[dict(saved["workflows"][0]["preferences"][0], id=f"W{i}_P1",
                               evidence=[dict(ref=f"s{i}a", turn=1, quote="Keep it brief.")])])
        for i in range(1, 7)
    ]
    write_json(b1_path, {k: v for k, v in dict(saved, workflows=six_workflows, other_sessions=[]).items()
                         if k != "prompt_digest"})
    rebuilt = asyncio.run(run_b1(OfflineClient(tmp_path, {CLUSTER_WORKFLOWS: [_cluster()], EXTRACT_SEEDS: [_seed()]}), raw))
    assert rebuilt == saved
    write_json(b1_path, dict(read_json(b1_path), workflows=six_workflows, other_sessions=[]))
    with pytest.raises(ValueError, match="workflows: expected 1 to 5 workflows"):
        asyncio.run(run_b1(OfflineClient(tmp_path), raw))
