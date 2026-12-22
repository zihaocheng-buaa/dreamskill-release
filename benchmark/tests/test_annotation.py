"""D/U and G inputs, results, CLI, concurrency, failures, and cancellation."""

import asyncio
import io
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator
from openai.types.chat import ChatCompletion
from tqdm import tqdm

from benchmark import annotate
from benchmark.client import CallConfig, Client, request_schema
from benchmark.data import (
    AnnotatedSession, SnippetAnnotation, SnippetInput, UsageAnnotation,
    annotation_ok, load_annotated_sessions, load_snippets, loads, read_json,
    response_inputs, usage_ok, write_json,
)



def snippet(number=0):
    sid = f"test:{number}"
    return {"persona_id": str(number), "snippet_id": sid, "messages": [
        {"message_id": f"{sid}:u0", "role": "user", "content": "I prefer concise work emails."},
        {"message_id": f"{sid}:a0", "role": "assistant", "content": "Understood."},
        {"message_id": f"{sid}:u1", "role": "user", "content": "Thank you."},
    ], "native_labels": {"preference": "Prefers concise work emails", "updated": False, "who": "self"}}


def annotation(payload):
    user_ids = [m["message_id"] for m in payload["messages"] if m["role"] == "user"]
    return {"snippet_id": payload["snippet_id"], "annotations": [
        {"user_message_id": mid, "decision": "yes" if i == 0 else "no",
         "learning_content": "Keep work emails concise." if i == 0 else None,
         "update_rubrics": ["Store the preference for concise work emails."] if i == 0 else []}
        for i, mid in enumerate(user_ids)]}


def du_completion(result):
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 0,
        "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(result)}}]})


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")


def install_du_boundary(monkeypatch, remote):
    def factory(directory, config):
        client = Client(directory, config)
        monkeypatch.setattr(client.api.chat.completions, "create", remote)
        return client
    monkeypatch.setattr(annotate, "Client", factory)


def test_json_object_list_jsonl_and_directory(tmp_path):
    single = tmp_path / "one.json"
    write_json(single, snippet())
    assert load_snippets(single)[0] == [SnippetInput.model_validate(snippet())]
    single.unlink()
    write_json(tmp_path / "one.json", [snippet(0), snippet(1)])
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "two.jsonl").write_text(json.dumps(snippet(2)) + "\n" + json.dumps(snippet(3)) + "\n")
    loaded, files = load_snippets(tmp_path)
    assert {s.snippet_id for s in loaded} == {f"test:{i}" for i in range(4)}
    assert len(files) == 2


def test_native_formats_keep_missing_labels_and_hide_answers(tmp_path):
    raw = {"conversations": [{"role": "user", "content": "Please forget the account detail.", "extra": "source metadata"}],
           "who": "self", "sensitive_info": "account detail", "user_query": "hidden question",
           "correct_answer": "hidden answer"}
    native = tmp_path / "native.json"
    write_json(native, {"29": {"initial_preferences": ["hidden"], "conversations": {"email": [raw]}}})
    first, _ = load_snippets(native)
    directory = tmp_path / "prepared"
    (directory / "private").mkdir(parents=True)
    record = {"persona_id": "29", "scenario": "email", "source_index": 0, "raw_record": raw}
    (directory / "private/source_records.jsonl").write_text(json.dumps(record) + "\n")
    write_json(directory / "manifest.json", {"not": "model input"})
    second, files = load_snippets(directory)
    assert first == second and len(files) == 1
    payload = first[0].model_input()
    assert payload["native_labels"] == {"who": "self", "sensitive_info": "account detail"}
    assert set(payload) == {"snippet_id", "messages", "native_labels"}
    assert "hidden" not in json.dumps(payload)
    assert payload["messages"][0]["message_id"] == "pm2:raw:29:email:0000:m0000"


@pytest.mark.parametrize("change", ["duplicate", "role", "missing_labels", "empty", "label_type"])
def test_invalid_input_fails_before_calls_or_output(tmp_path, monkeypatch, change):
    rows = [snippet()]
    if change == "duplicate":
        rows.append(snippet())
    elif change == "role":
        rows[0]["messages"][0]["role"] = "system"
    elif change == "missing_labels":
        del rows[0]["native_labels"]
    elif change == "empty":
        rows[0]["messages"][0]["content"] = " "
    else:
        rows[0]["native_labels"]["updated"] = "false"
    source = tmp_path / "input.json"
    write_json(source, rows)
    def forbidden(*args):
        pytest.fail("input errors must be detected before opening the model client")
    monkeypatch.setattr(annotate, "Client", forbidden)
    with pytest.raises(ValueError):
        asyncio.run(annotate.run_du(source, tmp_path / "out", CallConfig()))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["assistant", "duplicate", "missing", "order", "snippet", "yes_empty", "no_content"])
def test_output_must_cover_users_and_respect_yes_no(change):
    source = SnippetInput.model_validate(snippet())
    result = annotation(source.model_input())
    entries = result["annotations"]
    if change == "assistant":
        entries[0]["user_message_id"] = "test:0:a0"
    elif change == "duplicate":
        entries[1]["user_message_id"] = entries[0]["user_message_id"]
    elif change == "missing":
        entries.pop()
    elif change == "order":
        entries.reverse()
    elif change == "snippet":
        result["snippet_id"] = "another snippet"
    elif change == "yes_empty":
        entries[0]["update_rubrics"] = []
    else:
        entries[1]["learning_content"] = "not allowed for no"
    with pytest.raises(ValueError):
        annotation_ok(SnippetAnnotation.model_validate(result), source)


def test_dynamic_schema_binds_user_ids_and_snippet():
    source = SnippetInput.model_validate(snippet())
    schema = request_schema(SnippetAnnotation, source.model_input())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(annotation(source.model_input()))
    assert schema["properties"]["snippet_id"]["enum"] == [source.snippet_id]
    assert schema["properties"]["annotations"]["minItems"] == 2
    assert schema["properties"]["annotations"]["maxItems"] == 2
    assert schema["$defs"]["UserAnnotation"]["properties"]["user_message_id"]["enum"] == ["test:0:u0", "test:0:u1"]


def test_parallel_batch_saves_results_and_errors_once(tmp_path, credentials, monkeypatch):
    source = tmp_path / "input.json"
    write_json(source, [snippet(i) for i in range(6)])
    progress_text = io.StringIO()
    monkeypatch.setattr(annotate, "tqdm", lambda **kw: tqdm(file=progress_text, mininterval=0, **kw))

    async def exercise():
        active = peak = calls = 0
        gate = asyncio.Event()
        async def remote(**request):
            nonlocal active, peak, calls
            active += 1
            peak = max(peak, active)
            calls += 1
            if active == 3:
                gate.set()
            payload = json.loads(request["messages"][1]["content"])
            assert payload["native_labels"]["updated"] is False
            source_row = next(row for row in read_json(source) if row["snippet_id"] == payload["snippet_id"])
            assert payload["messages"] == [message for message in source_row["messages"] if message["role"] == "user"]
            assert any(message["role"] == "assistant" for message in source_row["messages"])
            assert "prior_information" not in payload and "visible_sessions" not in payload
            assert request["response_format"]["json_schema"]["strict"] is True
            try:
                await asyncio.wait_for(gate.wait(), timeout=2)
                if payload["snippet_id"] == "test:1":
                    raise ValueError("server error including test-key-not-real")
                result = annotation(payload)
                if payload["snippet_id"] == "test:2":
                    result["annotations"].pop()
                return du_completion(result)
            finally:
                active -= 1
        install_du_boundary(monkeypatch, remote)
        summary = await annotate.run_du(source, tmp_path / "out", CallConfig(concurrency=3, max_retries=0))
        assert peak == 3 and calls == 6 and active == 0
        assert summary == {"status": "completed_with_errors", "total_snippets": 6,
                           "succeeded": 4, "failed": 2, "unfinished": 0}
    asyncio.run(exercise())
    output = tmp_path / "out"
    assert {p.name for p in output.iterdir()} == {"annotations.jsonl", "run.json"}
    raw = (output / "annotations.jsonl").read_text()
    assert "test-key-not-real" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 6 and {r["input_index"] for r in rows} == set(range(6))
    assert all(row["error"] and row["annotations"] == [] for row in rows if row["status"] == "failed")
    assert "6/6" in progress_text.getvalue()


def test_cancellation_preserves_completed_rows_and_awaits_workers(tmp_path, credentials, monkeypatch):
    source = tmp_path / "input.json"
    write_json(source, [snippet(0), snippet(1)])
    async def exercise():
        second_started = asyncio.Event()
        stopped = asyncio.Event()
        async def remote(**request):
            payload = json.loads(request["messages"][1]["content"])
            if payload["snippet_id"] == "test:1":
                second_started.set()
                try:
                    await asyncio.Future()
                finally:
                    stopped.set()
            return du_completion(annotation(payload))
        install_du_boundary(monkeypatch, remote)
        task = asyncio.create_task(annotate.run_du(source, tmp_path / "out", CallConfig(concurrency=1)))
        await asyncio.wait_for(second_started.wait(), timeout=2)
        assert len((tmp_path / "out/annotations.jsonl").read_text().splitlines()) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
    asyncio.run(exercise())
    manifest = read_json(tmp_path / "out/run.json")
    assert manifest["status"] == "interrupted" and manifest["succeeded"] == 1 and manifest["unfinished"] == 1


def test_cli_limit_and_existing_output(tmp_path, credentials, monkeypatch):
    source = tmp_path / "input.json"
    write_json(source, [snippet(0), snippet(1)])
    calls = []
    async def remote(**request):
        payload = json.loads(request["messages"][1]["content"])
        calls.append(payload)
        return du_completion(annotation(payload))
    install_du_boundary(monkeypatch, remote)
    monkeypatch.setattr("sys.argv", ["annotate", "du", "--input", str(source), "--output", str(tmp_path / "out"),
                                     "--concurrency", "32", "--limit", "1"])
    assert annotate.main() == 0
    assert len(calls) == 1
    assert read_json(tmp_path / "out/run.json")["concurrency"] == 32
    assert read_json(tmp_path / "out/run.json")["reasoning_effort"] == "low"
    assert read_json(tmp_path / "out/run.json")["max_completion_tokens"] == 4096
    assert annotate.main() == 1
    assert len(calls) == 1



def session(persona="test"):
    snippets = []
    for i, texts in enumerate([
        ["Use short paragraphs for my reports."],
        ["Draft a report.", "Forget my paragraph preference."],
        ["Draft another report."],
    ]):
        sid = f"{persona}:s{i}"
        messages, annotations = [], []
        for j, text in enumerate(texts):
            uid = f"{sid}:u{j}"
            messages.extend([{"message_id": uid, "role": "user", "content": text},
                             {"message_id": f"{sid}:a{j}", "role": "assistant", "content": "Original reply."}])
            learn = i == 0 or (i == 1 and j == 1)
            annotations.append({"user_message_id": uid, "decision": "yes" if learn else "no",
                                "learning_content": text if learn else None,
                                "update_rubrics": [text] if learn else []})
        snippets.append({"persona_id": persona, "snippet_id": sid, "messages": messages,
                         "native_labels": {"preference": "Snippet-level label", "who": "self"},
                         "annotations": annotations, "scenario": "fixture"})
    return {"session_id": persona, "persona_id": persona,
            "verification": {"official_history_order_verified": True}, "snippets": snippets}


def answer(payload):
    target = payload["target_user_message"]["message_id"]
    selected = bool(payload["historical_du"])
    checks = []
    if selected:
        checks = [{
                "category": "task", "criterion": "Respond to the current request.",
                "evidence": [target], "why_applicable": None, "applies_when": None}, {
                "category": "personalization", "criterion": "Respect the applicable report-format preference.",
                "evidence": [target, payload["historical_du"][0]["user_message_id"]],
                "why_applicable": "The learned formatting preference affects the report.", "applies_when": None}]
    return {"snippet_id": payload["snippet_id"], "before_message_id": payload["before_message_id"],
            "needs_personalization": selected,
            "reason": "Synthetic transport fixture; selection semantics are not evaluated in this test.",
            "checks": checks}


def g_completion(payload):
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 0,
        "model": "test", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(payload)}}]})


def install_g_boundary(monkeypatch, remote):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    def factory(directory, config):
        client = Client(directory, config)
        monkeypatch.setattr(client.api.chat.completions, "create", remote)
        return client
    monkeypatch.setattr(annotate, "Client", factory)


def test_future_events_and_labels_cannot_change_earlier_input():
    raw = session()
    inputs = list(response_inputs(AnnotatedSession.model_validate(raw)))
    changed = deepcopy(raw)
    changed["snippets"][1]["native_labels"]["preference"] = "FUTURE LABEL"
    changed["snippets"][1]["messages"][2]["content"] = "Changed future forgetting request."
    changed["snippets"][1]["annotations"][1]["learning_content"] = "Future D/U changed."
    changed["snippets"][2]["messages"][0]["content"] = "Changed later snippet."
    alternatives = list(response_inputs(AnnotatedSession.model_validate(changed)))
    assert inputs[:2] == alternatives[:2]
    assert inputs[0]["historical_du"] == []
    assert inputs[1]["context_messages"] == []
    assert inputs[1]["target_user_message"]["message_id"] == "test:s1:u0"
    assert [m["role"] for m in inputs[2]["context_messages"]] == ["user", "assistant"]
    assert inputs[2]["target_user_message"]["content"] == "Forget my paragraph preference."
    assert [r["user_message_id"] for r in inputs[2]["historical_du"]] == ["test:s0:u0"]
    assert [r["user_message_id"] for r in inputs[3]["historical_du"]] == ["test:s0:u0", "test:s1:u1"]
    assert all("native_labels" not in json.dumps(p) for p in inputs)


def test_session_file_list_jsonl_directory_and_persona_isolation(tmp_path):
    one = tmp_path / "one.json"
    write_json(one, session("a"))
    assert len(load_annotated_sessions(one)[0]) == 1
    write_json(one, [session("a"), session("b")])
    assert len(load_annotated_sessions(one)[0]) == 2
    (tmp_path / "two.jsonl").write_text(json.dumps(session("c")) + "\n")
    sessions, files = load_annotated_sessions(tmp_path)
    assert len(sessions) == 3 and len(files) == 2
    for s in sessions:
        packets = list(response_inputs(s))
        assert packets[0]["historical_du"] == []
        assert all(r["user_message_id"].startswith(s.persona_id + ":")
                   for p in packets for r in p["historical_du"])


@pytest.mark.parametrize("change", ["order", "missing_du", "duplicate_message", "persona", "duplicate_session"])
def test_invalid_session_rejected_before_model_call(tmp_path, monkeypatch, change):
    raw = session()
    if change == "order":
        raw["verification"]["official_history_order_verified"] = False
    elif change == "missing_du":
        raw["snippets"][1]["annotations"].pop()
    elif change == "duplicate_message":
        raw["snippets"][1]["messages"][1]["message_id"] = "test:s0:a0"
    elif change == "persona":
        raw["snippets"][1]["persona_id"] = "other"
    else:
        raw = [raw, raw]
    source = tmp_path / "input.json"
    write_json(source, raw)
    def forbidden(*args):
        pytest.fail("invalid data must fail before opening a client")
    monkeypatch.setattr(annotate, "Client", forbidden)
    with pytest.raises(ValueError):
        asyncio.run(annotate.run_g(source, tmp_path / "out", CallConfig()))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["target", "future", "history_without_source", "task_with_history", "no_current_user", "history_without_reason", "duplicate_evidence", "missing_task"])
def test_usage_criteria_require_correct_position_and_visible_evidence(change):
    payload = list(response_inputs(AnnotatedSession.model_validate(session())))[1]
    result = answer(payload)
    criterion = result["checks"][0]
    if change == "target":
        result["before_message_id"] = "wrong target"
    elif change == "future":
        criterion["evidence"].append("test:s1:u1")
    elif change == "history_without_source":
        result["checks"].append({**criterion, "category": "personalization", "why_applicable": "Formatting affects reports."})
    elif change == "task_with_history":
        criterion["evidence"].append("test:s0:u0")
    elif change == "no_current_user":
        criterion["evidence"] = ["test:s0:u0"]
    elif change == "history_without_reason":
        result["checks"].append({**criterion, "category": "personalization", "evidence": ["test:s0:u0", "test:s1:u0"]})
    elif change == "duplicate_evidence":
        criterion["evidence"] *= 2
    else:
        result["checks"] = []
    with pytest.raises(ValueError):
        usage_ok(UsageAnnotation.model_validate(result), payload)


@pytest.mark.parametrize("change", ["excluded_with_checks", "task_only", "personalization_only", "empty_reason"])
def test_g_selection_requires_both_categories_or_no_checks(change):
    payload = list(response_inputs(AnnotatedSession.model_validate(session())))[1]
    result = answer(payload)
    if change == "excluded_with_checks":
        result["needs_personalization"] = False
    elif change == "task_only":
        result["checks"] = result["checks"][:1]
    elif change == "personalization_only":
        result["checks"] = result["checks"][1:]
    else:
        result["reason"] = " "
    with pytest.raises(ValueError):
        UsageAnnotation.model_validate(result)


def test_previous_user_evidence_cannot_replace_target_request():
    payload = list(response_inputs(AnnotatedSession.model_validate(session())))[2]
    result = answer(payload)
    result["checks"][0]["evidence"] = ["test:s1:u0"]
    with pytest.raises(ValueError, match="target user request"):
        usage_ok(UsageAnnotation.model_validate(result), payload)
    result.update(needs_personalization=False, reason="This reply only acknowledges the current instruction.", checks=[])
    usage_ok(UsageAnnotation.model_validate(result), payload)


def test_saved_capsule_failure_has_no_target_anchor():
    directory = Path("benchmark/runs/g-persona29-task-personalization-medium-20261109")
    source = Path("benchmark/runs/du-persona29-full-session-medium-c20-20261109/session.json")
    if not directory.exists() or not source.exists():
        pytest.skip("local G failure and D/U session are not installed")
    sessions, _ = load_annotated_sessions(source)
    mid = "pm2:raw:29:translation:0000:m0003"
    payload = next(p for p in response_inputs(sessions[0]) if p["before_message_id"] == mid)
    assert payload["target_user_message"]["content"] == "Please forget that I maintain a capsule wardrobe."
    assert len(payload["context_messages"]) == 2
    rows = [json.loads(line) for line in (directory / "remaining/annotations.jsonl").read_text().splitlines()]
    old = next(r["output"] for r in rows if r["before_message_id"] == mid)
    adapted = {k: old[k] for k in ("snippet_id", "before_message_id", "checks")}
    adapted.update(needs_personalization=True, reason="Previously selected for clothing personalization.")
    with pytest.raises(ValueError, match="target user request"):
        usage_ok(UsageAnnotation.model_validate(adapted), payload)


def test_bounded_calls_save_exact_inputs_and_failures_once(tmp_path, monkeypatch):
    source = tmp_path / "session.json"
    write_json(source, session())
    progress_text = io.StringIO()
    monkeypatch.setattr(annotate, "tqdm", lambda **kw: tqdm(file=progress_text, mininterval=0, **kw))
    async def exercise():
        active = peak = 0
        calls = []
        gate = asyncio.Event()
        async def remote(**request):
            nonlocal active, peak
            payload = json.loads(request["messages"][1]["content"])
            calls.append(payload)
            active += 1
            peak = max(peak, active)
            if active == 2:
                gate.set()
            try:
                await asyncio.wait_for(gate.wait(), timeout=2)
                if payload["before_message_id"] == "test:s1:a0":
                    raise ValueError("service failure test-key-not-real")
                result = answer(payload)
                if payload["before_message_id"] == "test:s1:a1":
                    result["checks"][0]["evidence"].append("future:id")
                return g_completion(result)
            finally:
                active -= 1
        install_g_boundary(monkeypatch, remote)
        summary = await annotate.run_g(source, tmp_path / "out", CallConfig(concurrency=2, max_retries=0))
        assert summary == {"status": "completed_with_errors", "total_positions": 4,
                           "succeeded": 2, "failed": 2, "unfinished": 0}
        assert len(calls) == 4 and peak == 2 and active == 0
        recorded = [json.loads(line) for line in (tmp_path / "out/inputs.jsonl").read_text().splitlines()]
        assert [r["input"] for r in recorded] == calls
    asyncio.run(exercise())
    output = tmp_path / "out"
    assert {p.name for p in output.iterdir()} == {"run.json", "inputs.jsonl", "annotations.jsonl"}
    raw = (output / "annotations.jsonl").read_text()
    assert "test-key-not-real" not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    assert {r["input_index"] for r in records} == {0, 1, 2, 3}
    invalid = next(r for r in records if r["before_message_id"] == "test:s1:a1")
    assert invalid["status"] == "failed" and invalid["output"] is not None
    assert "4/4" in progress_text.getvalue()


def test_cli_selection_keeps_complete_history_and_refuses_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "session.json"
    write_json(source, session())
    calls = []
    async def remote(**request):
        payload = json.loads(request["messages"][1]["content"])
        calls.append(payload)
        return g_completion(answer(payload))
    install_g_boundary(monkeypatch, remote)
    monkeypatch.setattr("sys.argv", ["annotate", "g", "--input", str(source), "--output", str(tmp_path / "out"),
                                     "--before-message-id", "test:s2:a0", "--limit", "1", "--concurrency", "20"])
    assert annotate.main() == 0
    assert len(calls) == 1 and len(calls[0]["historical_du"]) == 2
    assert read_json(tmp_path / "out/run.json")["reasoning_effort"] == "medium"
    assert read_json(tmp_path / "out/run.json")["max_completion_tokens"] == 6000
    assert annotate.main() == 1
    assert len(calls) == 1


def test_cancellation_preserves_completed_results_and_stops_workers(tmp_path, monkeypatch):
    source = tmp_path / "session.json"
    write_json(source, session())
    async def exercise():
        started, stopped = asyncio.Event(), asyncio.Event()
        async def remote(**request):
            payload = json.loads(request["messages"][1]["content"])
            if payload["before_message_id"] == "test:s1:a0":
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    stopped.set()
            return g_completion(answer(payload))
        install_g_boundary(monkeypatch, remote)
        task = asyncio.create_task(annotate.run_g(source, tmp_path / "out", CallConfig(concurrency=1)))
        await asyncio.wait_for(started.wait(), timeout=2)
        assert len((tmp_path / "out/annotations.jsonl").read_text().splitlines()) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
    asyncio.run(exercise())
    manifest = read_json(tmp_path / "out/run.json")
    assert manifest["status"] == "interrupted" and manifest["succeeded"] == 1 and manifest["unfinished"] == 3


def test_real_persona29_inputs_preserve_all_prefixes_and_du_events():
    path = Path("benchmark/runs/du-persona29-full-session-medium-c20-20261109/session.json")
    if not path.exists():
        pytest.skip("local persona29 D/U run is not installed")
    sessions, _ = load_annotated_sessions(path)
    source = read_json(path)
    packets = list(response_inputs(sessions[0]))
    assert len(packets) == 113
    by_id = {p["before_message_id"]: p for p in packets}
    expected_history = []
    for snippet in source["snippets"]:
        messages = snippet["messages"]
        for index, message in enumerate(messages):
            if message["role"] == "assistant":
                packet = by_id[message["message_id"]]
                assert packet["context_messages"] == messages[:index - 1]
                assert packet["target_user_message"] == messages[index - 1]
                assert [*packet["context_messages"], packet["target_user_message"]] == messages[:index]
                assert [e["user_message_id"] for e in packet["historical_du"]] == expected_history
        expected_history.extend(a["user_message_id"] for a in snippet["annotations"] if a["decision"] == "yes")
    assert len(expected_history) == 69



@pytest.mark.parametrize("value", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'])
def test_invalid_json_is_rejected(value):
    with pytest.raises(ValueError):
        loads(value)


@pytest.mark.parametrize("stage", ["du", "g"])
@pytest.mark.parametrize("recover", [True, False])
def test_retries_call_parse_and_annotation_errors_at_most_three_times(tmp_path, monkeypatch, stage, recover):
    source = tmp_path / "input.json"
    raw = snippet() if stage == "du" else session()
    write_json(source, raw)
    calls = []
    sleep = AsyncMock()
    monkeypatch.setattr(annotate.asyncio, "sleep", sleep)

    async def remote(**request):
        calls.append(request)
        payload = json.loads(request["messages"][1]["content"])
        if len(calls) == 1:
            raise TimeoutError("service timed out")
        if len(calls) == 2:
            response = du_completion({})
            response.choices[0].message.content = "{broken"
            return response
        result = annotation(payload) if stage == "du" else answer(payload)
        if len(calls) == 3 or not recover:
            result["snippet_id"] = "wrong-position"
        return du_completion(result)

    install_g_boundary(monkeypatch, remote)
    runner = annotate.run_du if stage == "du" else annotate.run_g
    summary = asyncio.run(runner(source, tmp_path / "out", CallConfig(), limit=1))
    assert len(calls) == 4 and all(request == calls[0] for request in calls)
    assert [call.args[0] for call in sleep.await_args_list] == [1, 2, 4]
    assert summary["succeeded"] == int(recover)
    assert summary["failed"] == int(not recover)
    record = loads((tmp_path / "out/annotations.jsonl").read_text())
    assert record["attempts"] == 4
    assert len(record["attempt_errors"]) == (3 if recover else 4)
    assert "TimeoutError" in record["attempt_errors"][0]
    assert "ValueError" in record["attempt_errors"][1] and "expected JSON object" in record["attempt_errors"][1]
    assert (record["error"] is None) == recover
    manifest = read_json(tmp_path / "out/run.json")
    assert manifest["max_retries"] == 3 and manifest["model_calls"] == 4


def test_cancellation_during_retry_delay_stops_further_calls(tmp_path, monkeypatch):
    source = tmp_path / "input.json"
    write_json(source, snippet())

    async def exercise():
        waiting = asyncio.Event()
        calls = 0
        async def remote(**request):
            nonlocal calls
            calls += 1
            raise TimeoutError("temporary failure")
        async def delay(seconds):
            waiting.set()
            await asyncio.Future()
        install_g_boundary(monkeypatch, remote)
        monkeypatch.setattr(annotate.asyncio, "sleep", delay)
        task = asyncio.create_task(annotate.run_du(source, tmp_path / "out", CallConfig()))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == 1

    asyncio.run(exercise())
    manifest = read_json(tmp_path / "out/run.json")
    assert manifest["status"] == "interrupted" and manifest["unfinished"] == 1
    assert manifest["model_calls"] == 1
