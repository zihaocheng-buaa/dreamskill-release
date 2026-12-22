"""Integration and live loopback verification for catalog-based use()."""

from __future__ import annotations

import asyncio
import errno
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any

import pytest

from dreamskill import (
    AppConfig,
    DataError,
    LibrarySnapshot,
    LibraryState,
    Message,
    UseRunError,
    build_learning_batch,
    init,
    read_library,
    read_repair_stats,
    read_run,
    use,
)
from dreamskill.runtime import CallArchiveError
from dreamskill.storage.library import learning_writer
from dreamskill.storage.runs import read_call
from dreamskill_eval import system_prompt
from tests.runtime.local_openai import (
    JsonResponse,
    RecordedHTTPRequest,
    SseResponse,
    chat_completion,
    local_openai_server,
    sse_chunk,
    sse_usage_chunk,
)
from tests.runtime.material import model_input


def _seed_skill_files(tmp_path: Path, skills: dict[str, tuple[str, str, str]]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for skill_id, (name, description, body) in skills.items():
        path = tmp_path / "seeds" / f"{skill_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n", encoding="utf-8")
        paths[skill_id] = path
    return paths


def _config_for(
    tmp_path: Path,
    *,
    selector_url: str | None,
    responder_url: str,
    selector_key_env: str = "SELECTOR_KEY",
    responder_key_env: str = "RESPONDER_KEY",
    stream: bool = False,
    max_repair_attempts: int = 1,
) -> AppConfig:
    roles: dict[str, Any] = {
        "responder": {
            "base_url": responder_url,
            "api_key_env": responder_key_env,
            "model": "model-responder",
            "temperature": 0.2,
            "stream": stream,
            "timeout_seconds": 10,
            "max_retries": 0,
        }
    }
    if selector_url is not None:
        roles["skill_selector"] = {
            "base_url": selector_url,
            "api_key_env": selector_key_env,
            "model": "model-selector",
            "stream": stream,
            "output_mode": "native",
            "timeout_seconds": 10,
            "max_retries": 0,
            "max_repair_attempts": max_repair_attempts,
        }
    return AppConfig.model_validate({"workspace": tmp_path / "ws", "roles": roles})


def test_answer_uses_pinned_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Live #64 verification: real seeded library, pinned versions, role isolation, read-only & read_run."""
    sel_secret = "sk-selector-live-secret-9901"
    resp_secret = "sk-responder-live-secret-9902"
    monkeypatch.setenv("SELECTOR_KEY", sel_secret)
    monkeypatch.setenv("RESPONDER_KEY", resp_secret)

    def selector_handler(req: RecordedHTTPRequest) -> SseResponse:
        raw = json.dumps({"skill_ids": ["numbers", "weekly"]})
        return SseResponse(
            chunks=[
                sse_chunk(model=req.body["model"], role="assistant", content=raw[:20]),
                sse_chunk(model=req.body["model"], content=raw[20:]),
                sse_chunk(model=req.body["model"], finish_reason="stop"),
                sse_usage_chunk(model=req.body["model"], prompt_tokens=30, completion_tokens=15, total_tokens=45),
            ]
        )

    def responder_handler(req: RecordedHTTPRequest) -> SseResponse:
        payload = model_input(req.body)
        user_text = payload["messages"][-1]["content"]
        if "one single sentence" in user_text:
            answer = "Latency dropped from 120ms to 80ms."
        else:
            answer = "- Latency dropped from 120ms to 80ms."
        return SseResponse(
            chunks=[
                sse_chunk(model=req.body["model"], role="assistant", reasoning_content=f"thought {sel_secret}"),
                sse_chunk(model=req.body["model"], content=answer),
                sse_chunk(model=req.body["model"], finish_reason="stop"),
                sse_usage_chunk(model=req.body["model"], prompt_tokens=40, completion_tokens=20, total_tokens=60),
            ]
        )

    with (
        local_openai_server(selector_handler, base_path="/sel/v1") as (sel_url, sel_reqs),
        local_openai_server(responder_handler, base_path="/resp/v1") as (resp_url, resp_reqs),
    ):
        config = _config_for(tmp_path, selector_url=sel_url, responder_url=resp_url, stream=True)
        seed_files = _seed_skill_files(
            tmp_path,
            {
                "weekly": (
                    "Weekly Report", "Use for weekly status reports.",
                    "## Overview\n- V1_WEEKLY_BODY: Lead with conclusion.\n"
                    "### Detail\n```text\n## Example in a code block\n```\n"
                    "## Follow-up\n- List open questions.",
                ),
                "cooking": ("Cooking", "Use for recipes.", "V1_COOKING_BODY: Measure in grams."),
                "numbers": ("Exact Numbers", "Use when reporting quantitative metrics.", "V1_NUMBERS_BODY: Preserve exact figures."),
            },
        )
        initial = init(config, library_id="work", skill_files=seed_files)

        context = [{"role": "user", "content": "Context: Q2 latency."},
                   Message(role="assistant", content="Noted.", message_id="earlier-reply")]
        first = asyncio.run(
            use(
                config,
                request="Write a weekly report in one single sentence: latency 120ms -> 80ms.",
                context=context,
                library_id="work",
            )
        )
        context[0]["content"] = "MUTATED"

        assert first.status == "completed"
        assert first.input_messages[1].model_dump() == {"role": "assistant", "content": "Noted."}
        assert first.snapshot_id == initial.snapshot.snapshot_id
        assert [(s.skill_id, s.version) for s in first.selection.skills] == [("weekly", "v1"), ("numbers", "v1")]
        assert first.response == "Latency dropped from 120ms to 80ms."
        assert first.usage.calls == 2 and first.usage.total_tokens == 105 and first.usage.status == "complete"
        assert read_library(config, library_id="work") == initial

        assert sel_reqs[0].headers["authorization"] == f"Bearer {sel_secret}"
        assert resp_reqs[0].headers["authorization"] == f"Bearer {resp_secret}"
        sel_payload = model_input(sel_reqs[0].body)
        assert set(sel_payload) == {"task_input", "skill_catalog"}
        assert sel_payload["task_input"] == [m.model_dump() for m in first.input_messages]
        assert sel_payload["skill_catalog"] == [
            {"skill_id": "weekly", "name": "Weekly Report", "description": "Use for weekly status reports.",
             "headings": ["Overview", "Follow-up"]},
            {"skill_id": "cooking", "name": "Cooking", "description": "Use for recipes.", "headings": []},
            {"skill_id": "numbers", "name": "Exact Numbers", "description": "Use when reporting quantitative metrics.", "headings": []},
        ]
        assert read_call(first.run_dir / "calls" / "select.json").result == {
            "skill_ids": ["numbers", "weekly"]
        }

        sent = resp_reqs[0].body["messages"]
        assert sent[0] == {"role": "system", "content": system_prompt(has_tools=False)}
        assert sent[1]["role"] == "system"
        assert "Apply the relevant parts together" in sent[1]["content"]
        assert "Follow all its applicable instructions" in sent[1]["content"]
        resp_payload = model_input(resp_reqs[0].body)
        assert set(resp_payload) == {"messages", "skills"}
        assert resp_payload["messages"] == sel_payload["task_input"]
        assert resp_payload["skills"] == [
            s.model_dump(include={"name", "description", "content"}) for s in (initial.skills[0], initial.skills[2])
        ]

        revised_weekly = initial.skills[0].model_copy(update={
            "version": "v2", "content": "## Highlights\n- V2_WEEKLY_BODY: Bullet takeaway.",
        })
        working = LibraryState(
            snapshot=LibrarySnapshot(
                library_id="work",
                snapshot_id="working-v2",
                parent_snapshot_id=initial.snapshot.snapshot_id,
                source_run_id="learn-v2",
                skills={"weekly": "v2", "cooking": "v1", "numbers": "v1"},
            ),
            skills=[revised_weekly, initial.skills[1], initial.skills[2]],
        )
        with learning_writer(config.libraries_dir, "work") as writer:
            published = asyncio.run(writer.publish(working, run_id="learn-v2"))

        second = asyncio.run(use(config, request="Write this week's latency report.", library_id="work"))
        assert second.snapshot_id == published.snapshot.snapshot_id
        assert [(s.skill_id, s.version) for s in second.selection.skills] == [("weekly", "v2"), ("numbers", "v1")]
        assert model_input(sel_reqs[1].body)["skill_catalog"][0]["headings"] == ["Highlights"]
        response_messages = resp_reqs[1].body["messages"]
        assert response_messages[:2] == sent[:2]
        assert response_messages[2]["role"] == "system"
        assert "V2_WEEKLY_BODY" in response_messages[2]["content"]
        assert response_messages[-1] == {"role": "user", "content": "Write this week's latency report."}

        for archive_file in (first.run_dir / "input.json", first.run_dir / "run.json", *(first.run_dir / "calls").glob("*.json")):
            raw_text = archive_file.read_text(encoding="utf-8")
            assert sel_secret not in raw_text and resp_secret not in raw_text
        assert read_run(first.run_dir) == first
        assert read_run(second.run_dir) == second
        moved = tmp_path / "moved-use-run"
        shutil.copytree(first.run_dir, moved)
        shutil.rmtree(moved / "calls")
        assert read_run(moved) == first.model_copy(update={"run_dir": moved.resolve()})

        conv = first.to_conversation()
        batch = build_learning_batch(conv)
        assert batch.sessions[0].source.record_id == first.run_id
        assert [m.role for m in batch.sessions[0].messages] == ["user", "assistant", "user", "assistant"]
        assert batch.sessions[0].messages[-1].content == first.response
        assert batch.sessions[0].messages[1].selected_skills is None
        assert batch.sessions[0].messages[1].candidate_skills is None
        assert [s.name for s in batch.sessions[0].messages[-1].candidate_skills] == [
            "Weekly Report", "Cooking", "Exact Numbers",
        ]
        assert batch.sessions[0].messages[-1].candidate_skills[0].version == "v1"
        assert second.to_conversation().messages[-1].candidate_skills[0].version == "v2"
        assert [s.model_dump() for s in batch.sessions[0].messages[-1].selected_skills] == [
            {"skill_id": "weekly", "version": "v1", "name": "Weekly Report"},
            {"skill_id": "numbers", "version": "v1", "name": "Exact Numbers"},
        ]
        legacy = json.loads((moved / "run.json").read_text())
        del legacy["candidate_skills"], legacy["tool_activity"]
        (moved / "run.json").write_text(json.dumps(legacy))
        old_reply = read_run(moved).to_conversation().messages[-1]
        assert old_reply.selected_skills == conv.messages[-1].selected_skills
        assert old_reply.candidate_skills is None and old_reply.tool_activity is None


def test_use_empty_library_skips_selector_and_large_catalog_uses_bm25_top30(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("RESPONDER_KEY", "sk-resp-empty")

    def resp_handler(req: RecordedHTTPRequest) -> JsonResponse:
        payload = model_input(req.body)
        loaded = [s["name"] for s in payload["skills"]]
        return JsonResponse(body=chat_completion(f"Loaded={loaded}", model=req.body["model"]))

    def sel_handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion({"skill_ids": ["s30", "s02"]}, model=req.body["model"]))

    with (
        local_openai_server(sel_handler) as (sel_url, sel_reqs),
        local_openai_server(resp_handler) as (resp_url, resp_reqs),
    ):
        empty_cfg = _config_for(tmp_path / "empty", selector_url=None, responder_url=resp_url)
        empty_run = asyncio.run(use(empty_cfg, request="Compute 6 * 7."))
        assert empty_run.status == "completed"
        assert empty_run.selection is not None and empty_run.selection.status == "no_applicable"
        assert empty_run.selection.call_id is None
        assert empty_run.selection.retrieval is not None and empty_run.selection.retrieval.mode == "full_catalog"
        assert empty_run.response == "Loaded=[]"
        assert len(sel_reqs) == 0 and len(resp_reqs) == 1
        assert read_run(empty_run.run_dir) == empty_run
        assert empty_run.to_conversation().messages[-1].candidate_skills == []

        monkeypatch.setenv("SELECTOR_KEY", "sk-sel-31")
        large_cfg = _config_for(tmp_path / "large", selector_url=sel_url, responder_url=resp_url)
        skills_31 = {
            f"s{i:02d}": (f"Skill {i:02d}", "General.", "basalt" if i in {2, 30} else "ordinary")
            for i in range(31)
        }
        skills_31["s29"] = ("Skill 30", "Unrecalled skill with the same name.", "ordinary")
        init(large_cfg, library_id="big", skill_files=_seed_skill_files(tmp_path / "big_seeds", skills_31))
        large_run = asyncio.run(use(large_cfg, request="Tell me about basalt.", library_id="big"))
        assert large_run.status == "completed"
        assert large_run.selection is not None and large_run.selection.retrieval is not None
        assert large_run.selection.retrieval.mode == "bm25_top30"
        assert len(large_run.selection.retrieval.candidates) == 30
        assert [c.skill_id for c in large_run.selection.retrieval.candidates[:2]] == ["s02", "s30"]
        assert [s.skill_id for s in large_run.selection.skills] == ["s02", "s30"]
        assert large_run.response == "Loaded=['Skill 02', 'Skill 30']"
        catalog = model_input(sel_reqs[0].body)["skill_catalog"]
        reply = read_run(large_run.run_dir).to_conversation().messages[-1]
        assert [s.name for s in reply.candidate_skills] == [entry["name"] for entry in catalog]
        assert "s29" not in {s.skill_id for s in reply.candidate_skills}
        assert [s.skill_id for s in reply.selected_skills] == ["s02", "s30"]
        assert [s["name"] for s in catalog] == ["Skill 02", "Skill 30"] + [
            f"Skill {i:02d}" for i in range(29) if i != 2
        ]
        assert "basalt" not in json.dumps(catalog)


def test_use_selects_only_the_requested_id_despite_matching_padded_names(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTOR_KEY", "sk-selector")
    monkeypatch.setenv("RESPONDER_KEY", "sk-responder")
    replies = iter([{"skill_ids": ["Reports"]}, "Without skills.", {"skill_ids": ["weekly"]}, "Weekly report."])
    with local_openai_server(lambda _: JsonResponse(chat_completion(next(replies)))) as (url, requests):
        config = _config_for(tmp_path, selector_url=url, responder_url=url, max_repair_attempts=0)
        initial = init(config, skill_files=_seed_skill_files(tmp_path, {
            "weekly": ("' Reports '", "Weekly updates.", "Include metrics."),
            "monthly": ("' Reports '", "Monthly updates.", "Include totals."),
        }))
        invalid = asyncio.run(use(config, request="Write a weekly report."))
        assert invalid.status == "completed" and "unknown skill ID" in invalid.selection.error.message
        assert invalid.selection.skills == [] and invalid.response == "Without skills."
        assert model_input(requests[-1].body)["skills"] == []
        assert invalid.to_conversation().messages[-1].selected_skills is None
        result = asyncio.run(use(config, request="Write a weekly report."))
    assert result.status == "completed" and result.usage.calls == 2
    assert [(s.skill_id, s.name) for s in result.selection.skills] == [("weekly", " Reports ")]
    assert "Include metrics." in str(requests[-1].body) and "Include totals." not in str(requests[-1].body)
    assert read_library(config) == initial


def test_malformed_and_truncated_selection_share_one_budget_but_answer_gets_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTOR_KEY", "local-selector")
    monkeypatch.setenv("RESPONDER_KEY", "local-responder")
    outputs = iter([
        ("{}", "stop"), ("partial", "length"), ({"skill_ids": ["other"]}, "stop"), ("{}", "stop"),
        (" ", "stop"), (None, "stop"), ("partial", "length"), (" ", "stop"),
    ])

    def handler(request):
        content, finish = next(outputs)
        return JsonResponse(chat_completion(content, model=request.body["model"], finish_reason=finish))

    with local_openai_server(handler) as (url, requests):
        config = _config_for(tmp_path, selector_url=url, responder_url=url, max_repair_attempts=3)
        original = init(config, skill_files=_seed_skill_files(tmp_path, {
            "weekly": ("Reports", "Weekly updates.", "Include metrics."),
        }))
        run = asyncio.run(use(config, request="Write my weekly report."))
    assert [req.body["model"] for req in requests] == ["model-selector"] * 4 + ["model-responder"] * 4
    assert run.status == "execution_failed" and run.response is None and run.usage.calls == 8
    assert run.selection.status == "failed" and run.selection.skills == []
    assert run.selection.error.kind == "repair_exhausted"
    assert read_run(run.run_dir) == run and read_library(config) == original
    stats = read_repair_stats(run.run_dir)
    assert len(stats) == 2 and all(row["exhausted"] == sum(row.values()) == 1 for row in stats.values())


def test_use_validation_selection_repair_failure_and_execution_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SELECTOR_KEY", "sk-sel-fail")
    monkeypatch.setenv("RESPONDER_KEY", "sk-resp-fail")

    sel_mode = {"mode": "repair_then_ok", "calls": 0}
    resp_mode = {"mode": "ok"}

    def sel_handler(req: RecordedHTTPRequest) -> JsonResponse:
        sel_mode["calls"] += 1
        if sel_mode["mode"] == "repair_then_ok" and sel_mode["calls"] == 1:
            skill_ids = ["S0"]
        elif sel_mode["mode"] == "always_bad":
            skill_ids = ["s0", "unknown"]
        elif sel_mode["mode"] == "empty":
            skill_ids = []
        else:
            skill_ids = ["s0"]
        return JsonResponse(body=chat_completion({"skill_ids": skill_ids}, model=req.body["model"]))

    def resp_handler(req: RecordedHTTPRequest) -> JsonResponse:
        if resp_mode["mode"] == "null_content":
            return JsonResponse(body=chat_completion(None, model=req.body["model"]))
        return JsonResponse(body=chat_completion("Recovered answer.", model=req.body["model"]))

    with (
        local_openai_server(sel_handler) as (sel_url, sel_reqs),
        local_openai_server(resp_handler) as (resp_url, resp_reqs),
    ):
        cfg = _config_for(tmp_path, selector_url=sel_url, responder_url=resp_url, max_repair_attempts=1)

        for bad_req, bad_ctx in (
            ("   ", None),
            ("ok", [{"role": "system", "content": "nope"}]),
            ("ok", {}),
            ("ok", "not-a-list"),
        ):
            with pytest.raises(DataError):
                asyncio.run(use(cfg, request=bad_req, context=bad_ctx))  # type: ignore[arg-type]
        with pytest.raises(DataError):
            asyncio.run(use(cfg, request="ok", library_id="missing-named"))
        assert not (cfg.workspace / "libraries").exists()
        assert not (cfg.workspace / "runs").exists()

        init(cfg, library_id="personal", skill_files=_seed_skill_files(tmp_path, {"s0": ("S0", "Use for test.", "Body.")}))

        repaired = asyncio.run(use(cfg, request="Run test."))
        assert repaired.status == "completed" and repaired.response == "Recovered answer."
        assert repaired.usage.calls == 3
        sel_call = read_call(repaired.run_dir / "calls" / "select.json")
        assert len(sel_call.attempts) == 2 and "unknown skill ID" in sel_call.attempts[1].repair_feedback

        sel_mode.update(mode="empty", calls=0)
        empty = asyncio.run(use(cfg, request="Translate the report."))
        assert empty.status == "completed" and empty.selection.status == "no_applicable"
        assert empty.selection.call_id == "select" and empty.selection.skills == []
        assert empty.to_conversation().messages[-1].selected_skills == []
        assert model_input(resp_reqs[-1].body)["skills"] == []
        assert resp_reqs[-1].body["messages"] == [
            {"role": "system", "content": system_prompt(has_tools=False)},
            {"role": "user", "content": "Translate the report."},
        ]
        assert read_run(empty.run_dir) == empty

        sel_mode.update(mode="always_bad", calls=0)
        resp_before = len(resp_reqs)
        sel_failed = asyncio.run(use(cfg, request="Run test."))
        assert sel_failed.status == "completed"
        assert sel_failed.selection is not None and sel_failed.selection.status == "failed"
        assert sel_failed.response == "Recovered answer." and sel_failed.error is None
        assert "unknown skill ID" in sel_failed.selection.error.message
        assert sel_failed.selection.error.kind == "repair_exhausted"
        assert len(resp_reqs) == resp_before + 1 and model_input(resp_reqs[-1].body)["skills"] == []
        assert read_run(sel_failed.run_dir) == sel_failed
        assert sel_failed.to_conversation().messages[-1].selected_skills is None

        sel_mode.update(mode="ok", calls=0)
        resp_mode["mode"] = "null_content"
        exec_failed = asyncio.run(use(cfg, request="Run test."))
        assert exec_failed.status == "execution_failed"
        assert exec_failed.selection is not None and exec_failed.selection.status == "selected"
        assert exec_failed.response is None and exec_failed.error is not None
        assert read_run(exec_failed.run_dir) == exec_failed
        with pytest.raises(ValueError):
            exec_failed.to_conversation()


def test_use_archive_io_failure_raises_use_run_error_and_cancellation_preserves_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("RESPONDER_KEY", "sk-resp-io")
    entered = threading.Event()
    release = threading.Event()

    def handler(req: RecordedHTTPRequest) -> JsonResponse | SseResponse:
        text = req.body["messages"][-1]["content"]
        if "cancel-me" in text:
            entered.set()
            return SseResponse(
                chunks=[
                    sse_chunk(model=req.body["model"], role="assistant", content="partial "),
                    sse_chunk(model=req.body["model"], content="never-sent"),
                    sse_chunk(model=req.body["model"], finish_reason="stop"),
                ],
                wait_event=release,
            )
        return JsonResponse(body=chat_completion("Final text.", model=req.body["model"]))

    with local_openai_server(handler) as (url, _):
        cfg_io = _config_for(tmp_path / "io", selector_url=None, responder_url=url, stream=False)
        original_replace = os.replace

        def fail_completed_run(src: Any, dst: Any):
            if Path(dst).name == "run.json" and json.loads(Path(src).read_text(encoding="utf-8"))["status"] == "completed":
                raise OSError(errno.ENOSPC, "disk full on run.json")
            return original_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_completed_run)
        with pytest.raises(UseRunError) as exc_info:
            asyncio.run(use(cfg_io, request="Answer normally."))
        monkeypatch.setattr(os, "replace", original_replace)
        assert exc_info.value.run_dir is not None
        assert exc_info.value.details.response == "Final text."
        assert exc_info.value.usage.calls == 1
        assert "disk full on run.json" in (exc_info.value.archive_error or "")

        cfg_cancel = _config_for(tmp_path / "cancel", selector_url=None, responder_url=url, stream=True)

        async def run_and_cancel():
            task = asyncio.create_task(use(cfg_cancel, request="cancel-me"))
            while not entered.is_set():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run_and_cancel())
        run_dirs = list((cfg_cancel.workspace / "runs").iterdir())
        assert len(run_dirs) == 1
        saved = read_run(run_dirs[0])
        assert saved.status == "cancelled" and saved.response is None


def test_use_final_response_call_archive_error_preserves_known_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("RESPONDER_KEY", "sk-resp-archive")
    answer = "Final visible answer."
    error = OSError(errno.ENOSPC, "disk full on respond.json")
    original_replace = os.replace

    def fail_succeeded_call(src: Any, dst: Any):
        if Path(dst).name == "respond.json":
            record = json.loads(Path(src).read_text(encoding="utf-8"))
            if record["status"] == "succeeded":
                raise error
        return original_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_succeeded_call)

    def handler(req: RecordedHTTPRequest) -> JsonResponse:
        return JsonResponse(body=chat_completion(answer, model=req.body["model"]))

    with local_openai_server(handler) as (url, requests):
        cfg = _config_for(tmp_path, selector_url=None, responder_url=url, stream=False)
        with pytest.raises(UseRunError) as exc_info:
            asyncio.run(use(cfg, request="Answer normally."))

    assert len(requests) == 1
    exc = exc_info.value
    assert exc.details.response == answer
    assert exc.details.selection.status == "no_applicable"
    assert exc.details.usage.calls == 1
    assert isinstance(exc.__cause__, CallArchiveError)
    assert exc.__cause__.__cause__ is error
    saved = read_run(exc.details.run_dir)
    assert saved.status == "failed" and saved.response is None
    assert saved.error.call_id == "respond"
    assert saved.usage == exc.details.usage
