"""Run the installed DreamSkill commands against the production SDK and loopback HTTP."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

import pytest
import yaml

from dreamskill import load_config, read_library, read_run
from tests.integration.learning_cases import LearningService, create, edit, grade, review, selection, skip, task
from tests.integration.verification_cases import config_with_urls
from tests.runtime.material import model_input
from tests.runtime.local_openai import (
    JsonResponse, SseResponse, chat_completion, local_openai_server, sse_chunk, sse_usage_chunk,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "personalization"
CONVERSATION = EXAMPLES / "conversation.json"
REQUEST = EXAMPLES / "request.json"
SEED = EXAMPLES / "seeds" / "meeting-notes" / "SKILL.md"
CLI = Path(sys.executable).with_name("dreamskill")
ANSWER = "本周完成性能优化，延迟从120ms降至80ms。"


@pytest.fixture
def cli_env(monkeypatch):
    for name in ("PYTHONPATH", "PYTHONHOME", "VERIFY_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return os.environ.copy()


def _config_file(tmp_path, url, *, stream=False):
    config = config_with_urls(tmp_path, url, stream=stream)
    path = tmp_path / "config.yaml"
    values = config.model_dump(mode="json", exclude_unset=True, exclude={"verification"})
    values["workspace"] = "ws"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def _command(command, config, *args, library_id="work"):
    return [str(CLI), command, "--config", str(config), "--library-id", library_id, *map(str, args)]


def _run(tmp_path, env, command, *args):
    result = subprocess.run([str(command), *map(str, args)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    (tmp_path / f"{args[0]}.stdout").write_text(result.stdout, encoding="utf-8")
    (tmp_path / f"{args[0]}.stderr").write_text(result.stderr, encoding="utf-8")
    return result


def _stdout(result, exit_code=0):
    assert result.returncode == exit_code, result.stderr
    assert result.stderr == ""
    return json.loads(result.stdout)


def _stderr(result, text):
    assert result.returncode == 1
    assert result.stdout == ""
    error = json.loads(result.stderr)
    assert error["status"] == "failed" and text in error["error"]
    return error


@pytest.mark.parametrize("enabled", [True, False])
def test_learn_publish_use(tmp_path, cli_env, enabled):
    """Three console-script processes, followed by an independent offline read."""
    conversation = json.loads(CONVERSATION.read_text())
    request_text = json.loads(REQUEST.read_text())["request"]
    decision = create("weekly-report", ref="m2") | {
        "requirements": ["给主管的周报简短并保留关键数字。"],
        "reason": conversation["messages"][2]["content"],
    }
    service = LearningService(decision)
    candidate = {"description": "给主管整理周报。", "content": "## 周报要点\n- 简短表达，保留关键数字。"}
    trial = task("整理本周给主管的进展。工单处理时间从 6 小时缩短到 3 小时。") | {
        "task_checks": ["说明工单处理进展。"],
        "preference_checks": ["简短报告，保留关键数字。"],
    }
    samples = ["工单处理时间从 6 小时降到 3 小时。", "工单耗时由 6 小时缩至 3 小时。", "工单提速，6 小时降至 3 小时。"]
    replies = iter(samples)

    def handler(request):
        model = request.body["model"]
        payload = model_input(request.body)
        fmt = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if fmt == "CandidateDraft":
            return JsonResponse(chat_completion(candidate, model=model))
        if fmt == "ValidationTaskOutput":
            return JsonResponse(chat_completion(trial, model=model))
        if fmt == "JudgeOutput":
            output = grade()
            output["criterion_results"][0]["reason"] = "说明了工单耗时的变化。"
            output["criterion_results"][1]["reason"] = "一句话保留了 6 小时和 3 小时。"
            return JsonResponse(chat_completion(output, model=model))
        if model == "model-responder":
            is_use = payload["messages"][-1]["content"] == request_text
            answer = ANSWER if is_use else next(replies)
            return SseResponse(chunks=[
                sse_chunk(model=model, role="assistant", reasoning_content="internal reasoning"),
                sse_chunk(model=model, content=answer[:7]),
                sse_chunk(model=model, content=answer[7:]),
                sse_chunk(model=model, finish_reason="stop"),
                sse_usage_chunk(model=model, prompt_tokens=12, completion_tokens=8),
            ])
        return service(request)

    with local_openai_server(handler) as (url, requests):
        config_path = _config_file(tmp_path, url, stream=True)
        if not enabled:
            settings = yaml.safe_load(config_path.read_text())
            settings.update(decision_mode="joint_history", verification={"enabled": False})
            settings["roles"]["response_judge"]["api_key_env"] = "MISSING_JUDGE_KEY"
            config_path.write_text(yaml.safe_dump(settings))
        initial = _stdout(_run(tmp_path, cli_env, *_command("init", config_path)))
        assert initial == {"status": "completed", "library_id": "work",
                           "snapshot_id": initial["snapshot_id"], "skill_count": 0}
        assert requests == []

        live_env = cli_env | {"VERIFY_KEY": "cli-loopback-only"}
        learned = _stdout(_run(tmp_path, live_env, *_command("learn", config_path, "--input", CONVERSATION)))
        assert learned["library_id"] == "work" and learned["status"] == "completed"
        assert learned["published"] is True and learned["adopted_count"] == learned["decision_count"] == 1
        assert learned["failed_count"] == 0 and learned["error"] is None
        assert learned["initial_snapshot_id"] == initial["snapshot_id"]
        assert learned["final_snapshot_id"] != initial["snapshot_id"]
        if not enabled:
            assert [r.body["response_format"]["json_schema"]["name"] for r in requests] == [
                "DecisionOutput", "CandidateDraft",
            ]
            run = read_run(learned["run_dir"])
            item, = run.items
            first, = item.rounds
            assert run.episodes_changed and set(run.effective_config.roles) == {"learner"}
            assert first.passed is None and first.reason == item.reason and "disabled" in item.reason
            assert first.review is first.task is first.diagnosis is first.revision_feedback is None
            assert first.trials == [] and first.draft_call_id == first.candidate.call_id
            assert first.candidate.skill.version == item.final_version and first.candidate.change_summary

        answered = _stdout(_run(tmp_path, live_env, *_command("use", config_path, "--input", REQUEST)))
        assert answered["status"] == "completed" and answered["library_id"] == "work"
        assert answered["snapshot_id"] == learned["final_snapshot_id"]
        assert answered["selection_status"] == "selected"
        assert answered["response"] == ANSWER and answered["error"] is None

    assert all(entry.path == "/v1/chat/completions" for entry in requests)
    assert all(entry.headers["authorization"] == "Bearer cli-loopback-only" for entry in requests)
    payloads = [model_input(entry.body) for entry in requests]
    observed = payloads[0]["sessions"][0]["messages"]
    assert observed == [
        entry | {"message_id": f"m{i}"} | ({"selected_skills": None} if entry["role"] == "assistant" else {})
        for i, entry in enumerate(conversation["messages"])
    ]
    trial_selectors = [p for p in payloads[:-2] if "skill_catalog" in p]
    trial_responders = [p for p in payloads[:-2] if "messages" in p]
    trial_judges = [p for p in payloads[:-2] if "response" in p]
    assert len(trial_selectors) == len(trial_responders) == len(trial_judges) == (3 if enabled else 0)
    assert {p["response"] for p in trial_judges} == (set(samples) if enabled else set())
    assert all(p["task_input"] == [{"role": "user", "content": trial["request"]}] for p in trial_selectors)
    assert all(p["messages"] == trial_selectors[0]["task_input"] for p in trial_responders)
    assert payloads[-2]["task_input"] == [{"role": "user", "content": request_text}]
    assert payloads[-2]["skill_catalog"] == [
        {"skill_id": "weekly-report", "name": "weekly-report", "description": candidate["description"], "headings": ["周报要点"]},
    ]
    assert all(p["skill_catalog"] == payloads[-2]["skill_catalog"] for p in trial_selectors)
    assert payloads[-1] == {
        "messages": payloads[-2]["task_input"], "skills": [{"name": "weekly-report", **candidate}],
    }
    assert all(p["skills"] == payloads[-1]["skills"] for p in trial_responders)
    selected, = answered["selected_skills"]
    assert selected["skill_id"] == "weekly-report"
    (tmp_path / "http-requests.json").write_text(
        json.dumps([entry.body for entry in requests], ensure_ascii=False, indent=2), encoding="utf-8",
    )

    reader = tmp_path / "read_records.py"
    reader.write_text("""\
import json
import sys
from dreamskill import load_config, read_library, read_run

config, learn_dir, use_dir, old_id = sys.argv[1:]
config = load_config(config)
learned, answered = read_run(learn_dir), read_run(use_dir)
old = read_library(config, library_id="work", snapshot_id=old_id)
current = read_library(config, library_id="work")
print(json.dumps({
    "learn_status": learned.status,
    "use_status": answered.status,
    "usage": [learned.usage.calls, answered.usage.calls],
    "old_skills": old.snapshot.skills,
    "current_skills": current.snapshot.skills,
    "source_run_id": current.snapshot.source_run_id,
    "final_id": learned.final_snapshot_id,
    "used_id": answered.snapshot_id,
    "verification": learned.effective_config.verification.model_dump(mode="json"),
    "evidence": learned.decisions[0].evidence_refs,
    "history": current.snapshot.history["weekly-report"][0].model_dump(mode="json"),
    "used_version": answered.selection.skills[0].version,
    "answer": answered.response,
}))
""", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-I", str(reader), str(config_path), learned["run_dir"], answered["run_dir"],
         initial["snapshot_id"]], cwd=tmp_path, env=cli_env, capture_output=True, text=True, timeout=30,
    )
    (tmp_path / "read_records.stdout").write_text(completed.stdout, encoding="utf-8")
    saved = _stdout(completed)
    assert saved == {
        "learn_status": "completed", "use_status": "completed", "usage": [len(requests) - 2, 2],
        "old_skills": {}, "current_skills": {"weekly-report": selected["version"]},
        "source_run_id": learned["run_id"], "final_id": answered["snapshot_id"],
        "used_id": answered["snapshot_id"], "answer": ANSWER,
        "verification": {"enabled": enabled, "concurrency": 3, "repeats": 3, "max_candidate_rounds": 2},
        "evidence": ["m2"], "used_version": selected["version"],
        "history": {"run_id": learned["run_id"], "reason": decision["reason"], "evidence_refs": ["m2"]},
    }


def test_cli_help_and_retired_options(tmp_path, cli_env):
    top = _run(tmp_path, cli_env, CLI, "--help")
    assert top.returncode == 0 and top.stderr == "" and "{init,learn,use,eval}" in top.stdout
    check = _run(tmp_path, cli_env, CLI, "eval", "check", "--help")
    assert check.returncode == 0 and check.stderr == "" and "--dataset-dir" in check.stdout
    for command in ("init", "learn", "use"):
        help_result = _run(tmp_path, cli_env, CLI, command, "--help")
        assert help_result.returncode == 0 and help_result.stderr == ""
        assert all(flag in help_result.stdout for flag in ("--config", "--library-id"))
        assert "--manifest" not in help_result.stdout and "--session-id" not in help_result.stdout
    for command in ("init-library", "import-wildchat", "decide", "prepare-replay",
                    "prepare-test", "assess-replay", "optimize", "comparison"):
        result = subprocess.run([str(CLI), command], cwd=tmp_path, env=cli_env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 2 and result.stdout == "" and "invalid choice" in result.stderr


def test_init_seeds_and_input_errors(tmp_path, cli_env):
    config = tmp_path / "config.yaml"
    config.write_text("workspace: ws\n", encoding="utf-8")
    for options in [("--skill", "missing-separator"),
                    ("--skill", f"notes={SEED}", "--skill", f"notes={SEED}")]:
        _stderr(_run(tmp_path, cli_env, *_command("init", config, *options)), "unique ID=path")
    _stderr(_run(tmp_path, cli_env, *_command("init", config, "--skill", "notes=absent.md")), "absent.md")
    _stderr(_run(tmp_path, cli_env, *_command("init", config, library_id="../work")), "../work")
    library = load_config(config)
    assert not (library.libraries_dir / "work").exists()
    result = _stdout(_run(tmp_path, cli_env, *_command("init", config, "--skill", f"notes={SEED}")))
    assert result["skill_count"] == 1
    initial = read_library(library, library_id="work")
    assert initial.snapshot.skills == {"notes": "v1"}
    assert initial.snapshot.snapshot_id == result["snapshot_id"]
    _stderr(_run(tmp_path, cli_env, *_command("init", config)), "already exists")
    assert read_library(library, library_id="work") == initial

    bad_input = tmp_path / "bad.json"
    bad_input.write_text('{"request":"first","request":"second"}', encoding="utf-8")
    _stderr(_run(tmp_path, cli_env, *_command("use", config, "--input", bad_input)), "duplicate JSON key")
    bad_input.write_text('{"messages":[]', encoding="utf-8")
    _stderr(_run(tmp_path, cli_env, *_command("learn", config, "--input", bad_input)), str(bad_input))
    config.write_text("workspace: ws\nopenai: {}\n", encoding="utf-8")
    for command, args in [("init", ()), ("learn", ("--input", CONVERSATION)), ("use", ("--input", REQUEST))]:
        _stderr(_run(tmp_path, cli_env, *_command(command, config, *args)), "openai")
    assert not library.runs_dir.exists()


@pytest.mark.parametrize("case", ["kept", "partial", "batch_failure", "missing_library", "missing_key"])
def test_learn_exit_and_publication(tmp_path, cli_env, case):
    changes = [create("weekly-report", ref="u0")]
    if case == "partial":
        changes.append(create("meeting-notes", ref="m0") | {
            "requirements": ["Name each follow-up owner in meeting notes."],
            "reason": "The user requested follow-up owners in meeting notes.",
        })
    service = LearningService(*changes)
    if case == "partial":
        service.failed_tasks.add("meeting-notes")
    service.decision_fails = case == "batch_failure"

    def handler(request):
        kind = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if case == "kept" and kind == "SkillReview":
            output = review() | {"no_learning_reason": "The request describes a one-off report."}
            return JsonResponse(chat_completion(output, model=request.body["model"]))
        return service(request)

    with local_openai_server(handler) as (url, requests):
        config_path = _config_file(tmp_path, url)
        config = load_config(config_path)
        if case != "missing_library":
            initial = _stdout(_run(tmp_path, cli_env, *_command("init", config_path)))
        env = cli_env if case == "missing_key" else cli_env | {"VERIFY_KEY": "cli-loopback-only"}
        source = tmp_path / "batch.json"
        source.write_text(json.dumps([
            {"messages": [{"role": "user", "message_id": "u0", "content": (
                "A short takeaway for this report only." if case == "kept" else
                "Please use a short executive takeaway in my weekly reports."
            )}]},
            {"messages": [{"role": "user", "content": "Include the follow-up owners in meeting notes."}]},
        ]), encoding="utf-8")
        result = _run(tmp_path, env, *_command("learn", config_path, "--input", source, "--batch-id", "sample"))
        if case == "missing_key":
            _stderr(result, "VERIFY_KEY")
            assert requests == [] and not config.runs_dir.exists()
            return
        if case == "missing_library":
            error = _stderr(result, "work")
            assert error["published"] is False and error["initial_snapshot_id"] is None
            assert _stderr(_run(tmp_path, env, *_command("use", config_path, "--input", REQUEST)), "work")
            assert requests == [] and not config.libraries_dir.exists()
            return
        if case == "batch_failure":
            summary = _stderr(result, "Decision service unavailable")
        else:
            summary = _stdout(result, 1 if case == "partial" else 0)

    saved = read_run(summary["run_dir"])
    assert summary["batch_id"] == "sample"
    assert summary["initial_snapshot_id"] == initial["snapshot_id"]
    assert summary["final_snapshot_id"] == read_library(config, library_id="work").snapshot.snapshot_id
    assert saved.status == summary["status"]
    if case == "partial":
        assert summary["status"] == "completed_with_errors"
        assert summary["published"] is True and summary["adopted_count"] == summary["failed_count"] == 1
        assert [item.status for item in saved.items] == ["adopted", "failed"]
        current = read_library(config, library_id="work").snapshot
        assert set(current.skills) == set(current.history) == {"weekly-report"}
        assert current.history["weekly-report"][0].evidence_refs == ["u0"]
        assert saved.decisions[1].evidence_refs == ["m0"]
    else:
        assert summary["published"] is False and summary["final_snapshot_id"] == initial["snapshot_id"]
        if case == "kept":
            assert summary["status"] == "completed" and summary["kept_count"] == 1
        else:
            assert saved.status == "failed" and saved.error.stage == "decision"


@pytest.mark.parametrize("expected", ["completed", "selection_failed", "execution_failed"])
def test_use_no_match_and_failures(tmp_path, cli_env, expected):
    def handler(request):
        model = request.body["model"]
        if model == "model-selector":
            if expected == "selection_failed":
                return JsonResponse({"error": {"message": "selector unavailable"}}, status=503)
            skill_ids = []
            return JsonResponse(chat_completion(selection(skill_ids), model=model))
        if expected == "execution_failed":
            return JsonResponse({"error": {"message": "responder unavailable"}}, status=503)
        return JsonResponse(chat_completion(ANSWER, model=model))

    with local_openai_server(handler) as (url, requests):
        path = _config_file(tmp_path, url)
        initial = _stdout(_run(tmp_path, cli_env, *_command("init", path, "--skill", f"notes={SEED}")))
        request = tmp_path / "request.json"
        context = [{"role": "user", "content": "  Previous request  "},
                   {"role": "assistant", "content": "Previous answer"}]
        request.write_text(json.dumps({"request": "Weekly report", "context": context}), encoding="utf-8")
        env = cli_env | {"VERIFY_KEY": "cli-loopback-only"}
        summary = _stdout(_run(tmp_path, env, *_command("use", path, "--input", request)),
                          0 if expected == "completed" else 1)

    assert summary["snapshot_id"] == initial["snapshot_id"]
    assert summary["status"] == expected and summary["selected_skills"] == []
    saved = read_run(summary["run_dir"])
    assert saved.status == expected
    assert [entry.model_dump() for entry in saved.input_messages[:-1]] == context
    responders = [req for req in requests if req.body["model"] == "model-responder"]
    if expected == "selection_failed":
        assert summary["selection_status"] == "failed"
        assert responders == []
    else:
        assert summary["selection_status"] == "no_applicable"
        response_request, = responders
        assert model_input(response_request.body)["skills"] == []
    if expected == "completed":
        assert summary["response"] == ANSWER and summary["error"] is None
    else:
        assert summary["response"] is None and summary["error"] == saved.error.model_dump(mode="json")


def test_sigterm_cancels_learn_and_releases_writer(tmp_path, cli_env):
    receiving = threading.Event()
    continue_first = threading.Event()
    service = LearningService(skip())

    def handler(request):
        if not receiving.is_set():
            receiving.set()
            continue_first.wait(timeout=25)
        return service(request)

    env = cli_env | {"VERIFY_KEY": "cli-loopback-only"}
    with local_openai_server(handler) as (url, requests):
        config = _config_file(tmp_path, url)
        initial = _stdout(_run(tmp_path, cli_env, *_command("init", config)))
        input_path = tmp_path / "conversation.json"
        input_path.write_text('{"messages":[{"role":"user","message_id":"u0","content":"hello"}]}', encoding="utf-8")
        command = _command("learn", config, "--input", input_path)
        with subprocess.Popen(command, cwd=tmp_path, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                assert receiving.wait(timeout=20)
                busy = _stderr(_run(tmp_path, env, *command), "already has a learning writer")
                assert busy["published"] is False and len(requests) == 1
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
                assert process.returncode == 1 and stderr == "", stderr
            finally:
                continue_first.set()
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
        (tmp_path / "cancelled.stdout").write_text(stdout, encoding="utf-8")
        cancelled = json.loads(stdout)
        saved = read_run(cancelled["run_dir"])
        assert saved.status == cancelled["status"] == "cancelled"
        assert saved.stage == "decision" and saved.usage.calls == 1
        assert cancelled["published"] is False
        assert cancelled["final_snapshot_id"] == initial["snapshot_id"]
        next_run = _stdout(_run(tmp_path, env, *command))
        assert next_run["status"] == "completed" and next_run["skipped_count"] == 1
        assert next_run["initial_snapshot_id"] == initial["snapshot_id"]


@pytest.mark.parametrize("field,value", [
    ("model", "2026-02-30"), ("timeout_seconds", "1" + "0" * 309), ("temperature", "1" + "0" * 309),
])
def test_cli_invalid_yaml_values_return_json(tmp_path, cli_env, field, value):
    config = tmp_path / "bad.yaml"
    config.write_text(f"defaults:\n  {field}: {value}\n", encoding="utf-8")
    _stderr(_run(tmp_path, cli_env, *_command("init", config)), str(config))


def test_sigterm_during_input_read_has_no_run(tmp_path, cli_env):
    config = tmp_path / "config.yaml"
    config.write_text("workspace: ws\n", encoding="utf-8")
    fifo = tmp_path / "input.json"
    os.mkfifo(fifo)
    with subprocess.Popen(_command("learn", config, "--input", fifo), cwd=tmp_path, env=cli_env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            subprocess.run([sys.executable, "-c", (
                "import os, signal, sys\n"
                "with open(sys.argv[1], 'w'):\n"
                "    os.kill(int(sys.argv[2]), signal.SIGTERM)\n"
            ), str(fifo), str(process.pid)], check=True, timeout=15)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    result = json.loads(stdout)
    assert process.returncode == 1 and not stderr
    assert result["status"] == "cancelled" and result["published"] is False
    assert result["run_dir"] is None and result["run_id"] is None
    assert not (tmp_path / "ws").exists()


def test_cli_decision_count_includes_withdrawal_cleanup(tmp_path, cli_env):
    requirement = "Remove the meeting follow-up rules."
    service = LearningService(edit("Meeting notes", ref="u0") | {
        "requirements": [requirement], "reason": "The user withdrew meeting follow-up rules.",
    })
    other = tmp_path / "follow-ups.md"
    other.write_text(
        "---\nname: Follow-ups\ndescription: Use for meeting follow-ups.\n---\n"
        "## Actions\n- List the owner and due date of each follow-up.\n",
        encoding="utf-8",
    )

    def handler(request):
        if request.body["response_format"]["json_schema"]["name"] == "SingleEditAudit":
            output = {"withdrawals": [
                {"name": name, "requirement": requirement, "retire": True}
                for name in ("Meeting notes", "Follow-ups")
            ]}
            return JsonResponse(chat_completion(output, model=request.body["model"]))
        return service(request)

    source = tmp_path / "batch.json"
    source.write_text(json.dumps({"messages": [{"role": "user", "message_id": "u0",
                                               "content": "Please forget my meeting notes and follow-up rules."}]}))
    with local_openai_server(handler) as (url, requests):
        config = _config_file(tmp_path, url)
        _stdout(_run(tmp_path, cli_env, *_command("init", config, "--skill", f"retired={SEED}",
                                                  "--skill", f"remaining={other}")))
        env = cli_env | {"VERIFY_KEY": "cli-loopback-only"}
        result = _stdout(_run(tmp_path, env, *_command("learn", config, "--input", source)))
    saved = read_run(result["run_dir"])
    assert len(saved.decisions) == 1 and len(saved.items) == 2
    assert result["decision_count"] == result["adopted_count"] == 2
    assert read_library(load_config(config), library_id="work").skills == []
    assert [r.body["response_format"]["json_schema"]["name"] for r in requests] == [
        "DecisionOutput", "SingleEditAudit",
    ]
