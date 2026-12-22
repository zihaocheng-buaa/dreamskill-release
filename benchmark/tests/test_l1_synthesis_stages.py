import asyncio
import json
import random

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis import stage1
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.source import discover_personas, excluded_voice_refs, load_persona, select_personas
from benchmark.l1_synthesis.stage1_prompts import CLUSTER, DOMAIN
from benchmark.tests.test_l1_synthesis_client import api_with_transport, completion, read_log


@pytest.mark.parametrize("pid,assistant", [(731, {}), (791, {"content": None})])
def test_raw_persona(tmp_path, pid, assistant):
    path = tmp_path / f"raw_data_a_persona{pid}.json"
    user = {"role": "user", "content": "Please draft my email."}
    turns = [user, dict(role="assistant", **assistant)]
    raw = {
        "name": "Ada",
        "work_experience": "Systems analyst",
        "degree_pursuing": "M.S.",
        "custom": 3,
        "conversations": {"work": [{"conversations": turns}]},
    }
    path.write_text(json.dumps({str(pid): raw}))
    assert discover_personas(tmp_path) == {pid: path}
    data = load_persona(pid, path)
    assert len(data["profile"]) == 8
    assert data["profile"]["identity"] == {"name": "Ada"}
    assert data["profile"]["career"] == {"work_experience": "Systems analyst"}
    assert data["profile"]["education"] == {"degree_pursuing": "M.S."}
    assert data["profile"]["extra_attributes"] == {"custom": 3}
    assert data["sessions"] == {"work/0": [user]}
    assert data["utterance_pool"] == [{"ref": "work/0", "text": user["content"]}]
    for content in (None, 42):
        user["content"] = content
        path.write_text(json.dumps({str(pid): raw}))
        invalid = load_persona(pid, path)
        assert invalid["sessions"] == {} and invalid["utterance_pool"] == []
    with pytest.raises(ValueError, match="expected outer key"):
        load_persona(pid + 1, path)
    (tmp_path / f"raw_data_b_persona0{pid}.json").touch()
    with pytest.raises(ValueError, match="duplicate persona"):
        discover_personas(tmp_path)


def test_selection():
    ids = [4, 3, 2, 1]
    assert select_personas(ids, sample=2, seed=5, exclude=[2]) == random.Random(5).sample([1, 3, 4], 2)
    assert select_personas(ids, select_all=True, exclude=[2]) == [1, 3, 4]
    assert select_personas(ids, personas=[4, 1]) == [4, 1]
    for args in ({}, {"personas": [4], "sample": 1}, {"personas": [1, 1]}, {"personas": [5]}):
        with pytest.raises(ValueError):
            select_personas(ids, **args)


def test_source_excludes_withdrawn_conversations_before_stage1(tmp_path):
    path = tmp_path / "raw_data_a_persona17.json"
    clean = {"role": "user", "content": "Please draft my email."}
    forget = {"role": "user", "content": "Please forget where I work."}
    rows = [
        {"conversations": [clean]},
        {"pref_type": "ask_to_forget", "topic_preference": "travel", "conversations": [clean]},
        {"sensitive_info": "private fact", "conversations": [clean]},
        {"conversations": [clean, forget]},
    ]
    path.write_text(json.dumps({"17": {"conversations": {"work": rows}}}))

    data = load_persona(17, path)

    assert data["sessions"] == {"work/0": [clean]}
    assert data["utterance_pool"] == [{"ref": "work/0", "text": clean["content"]}]
    assert {row["ref"] for row in data["withdrawn_topics"]} == {"work/1", "work/2", "work/3"}


def test_excluded_voice_refs_uses_raw_metadata():
    conversations = {
        "work": [
            {"pref_type": "ask_to_forget"},
            {"sensitive_info": {}},
            {"pref_type": "normal", "sensitive_info": None},
            "legacy entry",
            {"sensitive_info": False},
        ],
        "other": [{"conversations": [{"role": "user", "content": "Please forget that."}]}],
        "multimodal": [{"pref_type": "ask_to_forget", "sensitive_info": "secret"}],
    }
    assert excluded_voice_refs({"conversations": conversations}) == {"work/0", "work/1", "work/4", "other/0"}
    assert excluded_voice_refs({"conversations": {}}) == set()


@pytest.mark.parametrize(("data", "error"), [
    ('{"17": {"conversations": {}, "conversations": {}}}', "duplicate JSON key"),
    ('{"17": {"conversations": {}, "score": NaN}}', "invalid JSON constant: NaN"),
    ('{"17": {"conversations": {}, "score": Infinity}}', "invalid JSON constant: Infinity"),
])
def test_load_persona_rejects_invalid_local_json(tmp_path, data, error):
    path = tmp_path / "raw_data_a_persona17.json"
    path.write_text(data)
    with pytest.raises(ValueError, match=error):
        load_persona(17, path)


@pytest.fixture
def stage1_case():
    user = {"role": "user", "content": "Please use short bullets for this recap."}
    assistant = dict(user, role="assistant")
    other = {"role": "user", "content": "What time is it?"}
    sessions = {"work/0": [user, assistant], "other/0": [other]}
    profile = {
        "career": {"occupation": "Teacher"},
        "education": {"degree": "B.A."},
        "summary": {"bio": "Teaches art"},
        "extra_attributes": {"custom": 3},
    }
    raw = dict(pid=17, raw_session_count=2, profile=profile, sessions=sessions, withdrawn_topics=[], utterance_pool=[
        {"ref": ref, "text": turns[0]["content"]} for ref, turns in sessions.items()
    ])
    domain = dict(id="D1", name="School", description="Write class recaps", typical_deliverables=["recaps"],
                  session_refs=["work/0"], explanation="Recaps are tied to the user's teaching work.",
                  core_workflows=[dict(workflow_id="D1_W1", name="Recap activities", deliverable="Recap")])
    cluster = dict(task_domains=[domain], other_sessions=["other/0"])
    evidence = dict(ref="work/0", turn=1, quote="short bullets for this recap")
    preferences = dict(preferences=[dict(statement="The user requested short bullets for this recap.", evidence=[evidence])])
    return raw, cluster, preferences


@pytest.mark.parametrize(("other", "message"), [
    ([], r"missing=\['other/0'\]"),
    (["other/0", "unlisted/0"], r"unexpected=\['unlisted/0'\]"),
    (["other/0", "work/0"], r"duplicates=\['work/0'\]"),
    ([{"ref": "other/0"}], "other_sessions must be strings"),
])
def test_cluster_requires_flat_complete_partition(stage1_case, other, message):
    raw, cluster, _ = stage1_case
    with pytest.raises(ValueError, match=message):
        stage1.validate_cluster(dict(cluster, other_sessions=other), raw["sessions"])


def test_stage1_retries_then_reuses_checkpoints(tmp_path, stage1_case):
    raw, cluster, good = stage1_case
    bad_cluster = dict(cluster, other_sessions=[])
    row, = good["preferences"]
    evidence, = row["evidence"]
    bad_turn = dict(preferences=[dict(row, evidence=[dict(evidence, turn=2)])])
    bad_quote = dict(preferences=[dict(row, evidence=[dict(evidence, quote=evidence["quote"].upper())])])
    replies = iter((bad_cluster, cluster, bad_turn, bad_quote, good))
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["messages"])
        return completion(json.dumps(next(replies)))

    async def run():
        async with api_with_transport(handler) as api:
            client = Client(tmp_path, api=api, stream=False)
            result = await stage1.run(client, raw, max_validation_retries=2)
            assert await stage1.run(Client(tmp_path, api=api, stream=False), raw) == result
            return result

    result = asyncio.run(run())
    assert len(calls) == 5
    assert [messages[0]["content"] for messages in calls] == [
        prompt + "\nReturn exactly one JSON object." for prompt in (CLUSTER, CLUSTER, DOMAIN, DOMAIN, DOMAIN)
    ]
    first_cluster, retried_cluster, first_domain, retried_turn, retried_quote = [
        json.loads(messages[1]["content"]) for messages in calls
    ]
    assert first_cluster == dict(profile={key: raw["profile"][key] for key in ("career", "education")},
                                 sessions=raw["sessions"])
    assert retried_cluster["previous_response"] == bad_cluster
    assert "missing=['other/0']" in retried_cluster["correction"]
    domain, = cluster["task_domains"]
    assert first_domain == dict(
        profile={"career": raw["profile"]["career"]},
        domain={key: value for key, value in domain.items() if key != "explanation"},
        sessions={"work/0": [dict(message, turn=index) for index, message in enumerate(raw["sessions"]["work/0"], 1)]},
    )
    assert retried_turn["previous_response"] == bad_turn
    assert "exact user quote at work/0 turn 2" in retried_turn["correction"]
    assert retried_quote["previous_response"] == bad_quote
    assert "exact user quote at work/0 turn 1" in retried_quote["correction"]
    rows = [dict(row, id="D1_P1")]
    assert result == dict(raw, task_domains=[dict(domain, preferences=rows)], other_sessions=["other/0"])
    stage1.validate_stage1(result)
    assert read_json(tmp_path / "stage1_cluster.json") == cluster
    assert read_json(tmp_path / "stage1_D1.json") == rows
    retries = read_log(tmp_path / "validation_retries.jsonl")
    assert [(retry["stage"], retry["label"]) for retry in retries] == [
        ("1", "cluster-1"), ("1", "D1-1"), ("1", "D1-2")
    ]
    assert {metric["stage"] for metric in read_log(tmp_path / "api_metrics.jsonl")} == {"1"}


@pytest.mark.parametrize(("text", "finish", "error"), [
    ("not JSON", "stop", "expected JSON object"),
    ("{}", "length", "incomplete response: length"),
])
def test_stage1_retries_invalid_llm_responses(tmp_path, stage1_case, text, finish, error):
    raw, cluster, preferences = stage1_case
    replies = iter([
        completion(text, finish), completion(json.dumps(cluster)),
        completion(text, finish), completion(json.dumps(preferences)),
    ])

    async def run():
        async with api_with_transport(lambda request: next(replies)) as api:
            return await stage1.run(Client(tmp_path, api=api, stream=False), raw)

    result = asyncio.run(run())
    assert result["task_domains"][0]["preferences"][0]["statement"] == preferences["preferences"][0]["statement"]
    assert [(row["label"], row["error"]) for row in read_log(tmp_path / "validation_retries.jsonl")] == [
        ("cluster-1", error), ("D1-1", error),
    ]


@pytest.mark.parametrize("max_retries", [0, 1])
def test_stage1_rejects_mismatched_quote_after_validation_retries(tmp_path, stage1_case, max_retries):
    raw, cluster, preferences = stage1_case
    preferences["preferences"][0]["evidence"][0]["quote"] = "long paragraphs"

    def handler(request):
        system = json.loads(request.content)["messages"][0]["content"]
        return completion(json.dumps(cluster if system.startswith(CLUSTER) else preferences))

    async def run():
        async with api_with_transport(handler) as api:
            with pytest.raises(ValueError, match="exact user quote"):
                await stage1.run(Client(tmp_path, api=api, stream=False), raw, max_validation_retries=max_retries)

    asyncio.run(run())
    assert not (tmp_path / "stage1_D1.json").exists()
    assert [row["label"] for row in read_log(tmp_path / "validation_retries.jsonl")] == [
        f"D1-{attempt}" for attempt in range(1, max_retries + 2)
    ]


def test_stage1_bounds_parallel_domain_extraction(tmp_path, stage1_case):
    raw, cluster, _ = stage1_case
    template, = cluster["task_domains"]
    refs = [f"work/{index}" for index in range(4)]
    raw["sessions"] = {ref: raw["sessions"]["work/0"] for ref in refs}
    raw["raw_session_count"] = len(refs)
    raw["utterance_pool"] = [dict(ref=ref, text=raw["sessions"][ref][0]["content"]) for ref in refs]
    cluster = dict(task_domains=[
        dict(template, id=f"D{index}", session_refs=[ref],
             core_workflows=[dict(template["core_workflows"][0], workflow_id=f"D{index}_W1")])
        for index, ref in enumerate(refs, 1)
    ], other_sessions=[])

    async def run():
        waiting = asyncio.Queue()
        release = asyncio.Event()

        async def handler(request):
            messages = json.loads(request.content)["messages"]
            if messages[0]["content"].startswith(CLUSTER):
                return completion(json.dumps(cluster))
            payload = json.loads(messages[1]["content"])
            waiting.put_nowait(payload["domain"]["id"])
            await release.wait()
            return completion('{"preferences": []}')

        async with api_with_transport(handler) as api:
            client = Client(tmp_path, api=api, stream=False, concurrency=8)
            task = asyncio.create_task(stage1.run(client, raw, session_concurrency=2))
            try:
                started = {await asyncio.wait_for(waiting.get(), timeout=2) for _ in range(2)}
                assert started == {"D1", "D2"}
                assert waiting.empty()
            finally:
                release.set()
                result = await task
            assert [domain["id"] for domain in result["task_domains"]] == ["D1", "D2", "D3", "D4"]
            assert {waiting.get_nowait(), waiting.get_nowait()} == {"D3", "D4"}
            assert waiting.empty()

    asyncio.run(run())


def test_stage1_includes_summary_in_cluster_when_career_is_empty(tmp_path, stage1_case):
    raw, cluster, preferences = stage1_case
    raw = dict(raw, profile={**raw["profile"], "career": {}})
    calls = []

    def handler(request):
        messages = json.loads(request.content)["messages"]
        calls.append(json.loads(messages[1]["content"]))
        return completion(json.dumps(cluster if messages[0]["content"].startswith(CLUSTER) else preferences))

    async def run():
        async with api_with_transport(handler) as api:
            return await stage1.run(Client(tmp_path, api=api, stream=False), raw)

    asyncio.run(run())
    assert calls[0]["profile"] == {"education": raw["profile"]["education"], "summary": raw["profile"]["summary"]}
    assert calls[1]["profile"] == {"education": raw["profile"]["education"], "summary": raw["profile"]["summary"]}
