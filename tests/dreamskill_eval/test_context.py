"""Exercise recall packing, explicit tokenizer selection and the last pre-send check."""

import asyncio
from copy import deepcopy
import os

import pytest

from dreamskill_eval import HistoryRequest
from dreamskill_eval.context import ContextBudget, ContextOverflow, fit_notes
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.dreamskill_eval import test_a_mem as amem
from tests.eval.helpers import LocalOpenAIServer, chat_completion


class CharacterEncoder:
    def render_tokens(self, messages, tools, **kwargs):
        text = "".join(m["content"] or "" for m in messages)
        weight = text.count("talk start time:") * 6000 if "Conversation memories for reference:" in text else 0
        return range(len(text) + weight + len(tools))


def request():
    return HistoryRequest(
        [{"role": "system", "content": "Prompt."}, {"role": "user", "content": "Question."}],
        [], None, "fixture", 256,
    )


def test_optional_notes_only_change_under_pressure():
    items = [(5, "A" * 60), (2, "B" * 80), (5, "A" * 60), (3, "C" * 60)]
    history = request()
    original = deepcopy(history)
    full, _ = fit_notes(history, items, [5, 3], None)
    assert full[0]["content"].count("A") == 120
    large = ContextBudget(CharacterEncoder(), 800, 256, "high", None)
    assert fit_notes(history, items, [5, 3], large)[0] == full
    budget = ContextBudget(CharacterEncoder(), 515, 256, "high", None)
    reduced, info = fit_notes(history, items, [5, 3], budget)
    assert info["duplicates"] == 1 and info["dropped_unique"] == 0
    assert reduced[0]["content"].endswith("A" * 60 + "B" * 80 + "C" * 60)
    assert original == history
    history.messages.append({"role": "tool", "content": "x" * 60})
    after, info = fit_notes(history, items, [5, 3], budget)
    assert info["dropped_unique"] == 1 and info["kept_indices"] == [5, 3]
    assert after[0]["content"].endswith("A" * 60 + "C" * 60)
    assert history.messages[-1]["content"] == "x" * 60
    history.messages.append({"role": "tool", "content": "x" * 240})
    with pytest.raises(ContextOverflow):
        fit_notes(history, items, [5, 3], budget)


def test_preflight_rejects_unverified_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv("DREAMSKILL_QWEN4_TOKENIZER_DIR", str(tmp_path))
    settings = ModelSettings(model="Qwen4-35B-A3B", reasoning_effort="high", context_window=98304)
    with pytest.raises(ValueError, match="Qwen4"):
        ContextBudget.load(settings.model_copy(update={"model": "other"}))
    with pytest.raises(ValueError, match="max_completion_tokens"):
        ContextBudget.load(settings.model_copy(update={"max_completion_tokens": 98304}))
    with pytest.raises(ValueError, match="tiktoken"):
        ContextBudget.load(settings)


def test_input_overflow_is_unsent_and_has_no_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_CONTEXT_KEY", "local-test-only")
    monkeypatch.setattr("dreamskill_eval.context._encoder", lambda location: CharacterEncoder())
    monkeypatch.setenv("DREAMSKILL_QWEN4_TOKENIZER_DIR", str(tmp_path))

    async def run(url):
        config = ModelSettings(
            model="Qwen4-35B-A3B", base_url=url, api_key_env="LOCAL_CONTEXT_KEY", trust_env=False,
            reasoning_effort="high", context_window=320, max_completion_tokens=256,
        )
        async with ModelServices(config, config) as services:
            with services.scope("learning"):
                assert await services.method.complete("draft", request().messages) == "ok"
                with pytest.raises(ContextOverflow):
                    await services.method.complete("draft", [{"role": "user", "content": "a" * 65}])
            sent, rejected = services.records
            assert sent["sent"] and not rejected["sent"] and not rejected["outcome_unknown"]
            assert rejected["usage"]["calls"] == 0

    with LocalOpenAIServer(lambda b: chat_completion("ok", model=b["model"])) as server:
        asyncio.run(run(server.base_url))
        assert len(server.requests) == 1


def test_repair_uses_schema_feedback_without_repeating_the_bad_output(tmp_path, monkeypatch):
    amem._controlled(monkeypatch)
    monkeypatch.setenv("AMEM_TEST_ENDPOINT", "offline-test-only")
    amem._dataset(tmp_path / "L1", amem.USERS[0])
    queries = []

    def handler(body):
        schema = body.get("response_format", {}).get("json_schema", {}).get("schema", {})
        if list(schema.get("properties", {})) == ["keywords"]:
            queries.append(body["messages"][-1]["content"])
            if len(queries) == 1:
                return chat_completion('{"other":"discarded model text"}', model=body["model"])
        return amem._handler(body)

    with LocalOpenAIServer(handler) as server:
        exp = amem._experiment(tmp_path, server.base_url, True, amem.USERS[:1], retries=1)
        result = asyncio.run(exp.run(auto_recover=True))
    assert result.ok
    assert queries[1].startswith(queries[0]) and "required fields at $: keywords" in queries[1]
    assert "discarded model text" not in queries[1]


def test_actual_a_mem_uses_budget_and_records_exact_injected_text(tmp_path, monkeypatch):
    amem._controlled(monkeypatch)
    monkeypatch.setenv("AMEM_TEST_ENDPOINT", "offline-test-only")
    amem._dataset(tmp_path / "L1", amem.USERS[0])
    original = amem._generation

    def duplicates(body):
        text = original(body)
        return text.replace('"suggested_connections": [0]', '"suggested_connections": [0, 0]')

    monkeypatch.setattr(amem, "_generation", duplicates)
    monkeypatch.setattr("dreamskill_eval.context._encoder", lambda location: CharacterEncoder())
    monkeypatch.setenv("DREAMSKILL_QWEN4_TOKENIZER_DIR", str(tmp_path))
    with LocalOpenAIServer(amem._handler) as server:
        exp = amem._experiment(tmp_path, server.base_url, True, amem.USERS[:1])
        settings = exp.models.method.model_copy(update={
            "model": "Qwen4-35B-A3B", "thinking": None, "reasoning_effort": "high",
            "expected_response_model": "controlled-generation", "context_window": 30000,
        })
        exp = exp.model_copy(update={"models": exp.models.model_copy(update={"method": settings})})
        result = asyncio.run(exp.run(auto_recover=True))
    row, = result.trajectories
    assert result.ok, row
    directory = result.run_dir / row["directory"]
    reads = [d["data"]["data"] for d in amem._rows(directory, "decisions") if d["data"]["kind"] == "a_mem_retrieval"]
    answers = [c["request"] for c in amem._rows(directory, "model_io") if c["role"] == "answer"]
    assert len(reads) == len(answers) and reads[-1]["linked"]
    assert any(r["budget"].get("duplicates") == 1 and r["budget"]["dropped_unique"] == 0 for r in reads)
    for record, answer in zip(reads, answers, strict=True):
        assert answer["messages"][1:1 + len(record["messages"])] == record["messages"]
        assert record["budget"]["kept_tokens"] == len(CharacterEncoder().render_tokens(answer["messages"], []))
        assert answer["max_tokens"] == 12000


@pytest.mark.skipif(not os.getenv("DREAMSKILL_QWEN4_TOKENIZER_DIR"), reason="local Qwen4 assets required")
def test_real_qwen4_template_counts_tool_messages_and_preserves_direct_hits():
    budget = ContextBudget.load(ModelSettings(
        model="Qwen4-35B-A3B", reasoning_effort="high", context_window=98304, max_completion_tokens=32768,
    ))
    history = request()
    entries = [(i, text * 19000) for i, text in enumerate((" one", " two", " three", " four"))]
    _, stats = fit_notes(history, entries, [0, 3], budget)
    assert stats["kept_indices"] == [0, 3, 1]
    history.tools.append({"type": "function", "function": {
        "name": "inspect", "parameters": {"type": "object"}, "description": "Inspect the object",
    }})
    history.messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "inspect", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": " datum" * 20000},
    ])
    original = deepcopy(history)
    messages, stats = fit_notes(history, entries, [0, 3], budget)
    assert history == original
    assert stats["kept_indices"] == [0, 3]
    assert budget.check([history.messages[0], *messages, *history.messages[1:]], history.tools) == stats["kept_tokens"]
