"""Exercise the benchmark runners across real model calls and native archive failures."""

import asyncio
import errno
import json
import os
from pathlib import Path

import pytest

from benchmark import evaluate, interactive_evaluate, systems
from benchmark.client import CallConfig
from benchmark.data import read_json, write_json
from benchmark.interactive_data import write_interactive_dataset
from benchmark.interactive_systems import NoSkillSystem
from benchmark.systems import DreamSkill
from benchmark.tests.test_evaluation import source
from benchmark.tests.test_interactive_evaluation import make_sample_trajectory
from dreamskill import AppConfig, DataError, LearningCancelledError, LearningRunError, UseRunError, read_run
from dreamskill.storage.runs import read_call
from dreamskill.storage.library import learning_writer
from tests.integration.learning_cases import LearningService, create, decisions, skip
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.fixture
def fail_native_archive(monkeypatch):
    replace = os.replace

    def inject(system_dir, kind, *, corrupt=False, use_index=1, error=None, use_status="completed"):
        failed = []
        use_count = 0

        def replace_run(src, dst):
            nonlocal use_count
            target = Path(dst)
            if (target.name == "run.json" and target.parent.parent == system_dir / "runs"
                    and target.parent.name.startswith(f"{kind}-")):
                record = json.loads(Path(src).read_bytes())
                if kind == "use" and record["status"] == use_status:
                    use_count += 1
                if (kind == "use" and use_count == use_index and record["status"] == use_status) or (
                    kind == "learn" and record["status"] in {"completed", "failed"}
                ):
                    if corrupt and not failed:
                        (system_dir / "libraries/personal/current.json").write_text("unreadable pointer")
                    failed.append(target.parent)
                    raise error or OSError(errno.ENOSPC, "native run summary write failed")
            return replace(src, dst)

        monkeypatch.setattr(os, "replace", replace_run)
        return failed

    return inject


def _static_sources(tmp_path):
    first = json.loads(json.dumps(source()).replace("s0:u0", "u0"))
    second = source()
    second.update(session_id="persona-q", persona_id="q")
    for snippet in second["snippets"]:
        snippet["persona_id"] = "q"
    second["snippets"][0]["messages"][0]["content"] = "I prefer terse work emails."
    path = tmp_path / "annotated.json"
    write_json(path, [first, second])
    return path


def _set_endpoint(monkeypatch, url):
    monkeypatch.setenv("VERIFY_KEY", "native-loopback")
    monkeypatch.setenv("OPENAI_API_KEY", "benchmark-loopback")
    monkeypatch.setenv("OPENAI_BASE_URL", url)


def _static_grades(kind, payload):
    def grade(criterion, status="pass", why=None):
        return dict(criterion_id=criterion["criterion_id"], status=status, reason="Fixture judgment",
                    not_applicable_reason=why, superseded_by=[])

    if kind == "GGrades":
        assert payload["response"] == "DELIVERED RESPONSE"
        return {"grades": [grade(c) for c in payload["criteria"]]}
    indices = {i for i, req in enumerate(payload["recognized"]) if "u0" in req["evidence"]}
    assert indices in (set(), {0})
    return {
        "decisions": [dict(user_message_id=mid, predicted="yes" if mid == "u0" and indices else "no",
                           matched_indices=sorted(indices) if mid == "u0" else [],
                           content_status="pass" if mid == "u0" and indices else "not_applicable",
                           reason="Fixture judgment") for mid in payload["target_user_ids"]],
        "updates": [
            grade(c) if c["user_message_id"] == "u0" and indices else
            grade(c, "not_applicable", "not_recognized") for c in payload["update_criteria"]
        ],
        "uncovered_recognition_indices": [],
    }


@pytest.mark.parametrize("kind,corrupt", [("learn", False), ("learn", True), ("use", False), ("use", True)])
def test_static_runner_saves_failed_observation_and_scores_only_obtained_material(
    tmp_path, monkeypatch, fail_native_archive, kind, corrupt,
):
    path = _static_sources(tmp_path)
    out = tmp_path / "execution"
    first = out / "sessions/0000"
    failed_dirs = fail_native_archive(first / "system", kind, corrupt=corrupt)
    learner = LearningService(create("reports", ref="u0"))
    judge_inputs = []

    def handler(request):
        model = request.body["model"]
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if model == "offline-judge":
            payload = json.loads(request.body["messages"][-1]["content"])
            judge_inputs.append((schema, payload))
            return JsonResponse(body=chat_completion(_static_grades(schema, payload), model=model))
        payload = model_input(request.body)
        if schema == "DecisionOutput":
            session = payload["sessions"][0]
            if kind != "learn" or session["messages"][0]["message_id"] != "u0":
                return JsonResponse(body=chat_completion(decisions(skip()), model=model))
        if schema is None and not payload["skills"]:
            return JsonResponse(body=chat_completion("DELIVERED RESPONSE", model=model))
        return learner(request)

    with local_openai_server(handler) as (url, _):
        _set_endpoint(monkeypatch, url)
        config = config_with_urls(tmp_path, url, max_repair_attempts=0)
        execution = asyncio.run(evaluate.run(
            path, out, system_factory=lambda: DreamSkill(config, learn_unit="snippet"), system_name="dreamskill",
        ))
        assert execution["status"] == "completed_with_errors"
        assert execution["results"][1]["status"] == "completed"
        report = execution["results"][0]
        rows = [read_json(p) for p in sorted((first / "observations").glob("*.json"))]
        if kind == "learn":
            assert len(rows) == 1 and report["learning_checkpoints"] == 1 and report["replies"] == 0
            observation = rows[0]["learning"]
            assert report["unexecuted_learning_checkpoints"] == report["unexecuted_replies"] == 1
            assert observation["recognized"][0]["evidence"] == ["u0"]
            decision, = observation["native_decisions"]
            assert decision["operation"] == "create"
            assert decision["evidence_refs"] == ["u0"]
            assert observation["before"] == read_json(first / "initial.json")
            assert observation["publication"]["published"] is (None if corrupt else True)
            assert (observation["after"] is None) == corrupt
            if not corrupt:
                assert observation["after"]["version"] == observation["publication"]["final_snapshot_id"]
                assert observation["after"] != observation["before"]
            assert observation["usage"]["calls"] == 7
            assert observation["usage"]["total_tokens"] == 210
        else:
            observation = rows[1]["reply"]
            assert observation["response"] is None and report["replies"] == 1
            assert observation["usage"]["calls"] == 1
            assert observation["usage"]["total_tokens"] == 30
            assert (observation["after"] is None) == corrupt
            assert observation["native_snapshot_id"] == observation["snapshot"]["version"]
            assert read_call(failed_dirs[0] / "calls/respond.json").result == "DELIVERED RESPONSE"
            assert report["unexecuted_learning_checkpoints"] == int(corrupt)
            assert report["unexecuted_replies"] == 0
        assert bool(report.get("stop_reason")) == (kind == "learn" or corrupt)
        assert observation["status"] == "failed"
        assert "native run summary write failed" in observation["error"]
        assert observation["native_run_dir"] == str(failed_dirs[0])
        assert read_run(failed_dirs[0]).status == "running"

        for session_dir in sorted((out / "sessions").iterdir()):
            (session_dir / "system").rename(tmp_path / f"archived-{session_dir.name}")
        path.unlink()
        summary = asyncio.run(evaluate.score(out, tmp_path / "scores", CallConfig(model="offline-judge", max_retries=0)))

    assert summary["personas"]["q"]["G_task"]["score"] == 1.0
    assert summary["unexecuted"] == {
        "learning_checkpoints": report["unexecuted_learning_checkpoints"], "replies": report["unexecuted_replies"],
    }
    p = summary["personas"]["p"]
    if kind == "learn":
        assert p["D"]["tp"] == 1 and p["D"]["fn"] == 1
        assert p["U"]["score"] == (None if corrupt else 1.0)
        assert p["U"]["unscorable"] == (2 if corrupt else 0)
        assert p["G_task"]["positions"] == 0
        payload = next(payload for schema, payload in judge_inputs if schema == "DUGrades"
                       and payload["target_user_ids"][0] == "u0")
        assert (payload["after"] is None) == corrupt
        assert bool(payload["update_criteria"]) != corrupt
    else:
        assert p["G_task"]["positions"] == 1 and p["G_task"]["score"] == 0.0
        assert sum(schema == "GGrades" for schema, _ in judge_inputs) == 1


@pytest.mark.parametrize("corrupt,use_index,program_error", [
    (False, 1, False), (True, 1, False), (True, 2, False), (False, 1, True),
])
def test_interactive_noskill_saves_archive_failure_and_scores_other_sessions(
    tmp_path, monkeypatch, fail_native_archive, corrupt, use_index, program_error,
):
    dataset, out = tmp_path / "dataset", tmp_path / "execution"
    write_interactive_dataset(dataset, [make_sample_trajectory("331"), make_sample_trajectory("332")])
    first = out / "trajectories/0000"
    error = RuntimeError("native archive code violated an invariant") if program_error else None
    failed_dirs = fail_native_archive(first / "system", "use", corrupt=corrupt, use_index=use_index, error=error)

    def handler(request):
        model = request.body["model"]
        schema = request.body.get("response_format", {}).get("json_schema", {}).get("name")
        if schema is None:
            result = "DELIVERED RESPONSE"
        else:
            payload = json.loads(request.body["messages"][-1]["content"])
            assert [m["role"] for m in payload["messages"]] == ["user", "assistant"]
            if schema == "ReplyGenerationOutput":
                result = {"reply": "Thanks, done."}
            elif schema == "RubricCheckDecision":
                ids = [c["item_id"] for c in payload["rubric"]]
                result = {
                    "item_checks": [{"item_id": mid, "status": "pass", "reason": "Met"} for mid in ids],
                    "misused_withdrawn_facts": [], "selected_item_id": None, "rubric_feedback": None,
                }
            else:
                assert schema == "SessionJudgeOutput"
                ids = [c["item_id"] for c in payload["rubric"]]
                result = {"grades": [{"item_id": mid, "status": "pass", "reason": "Met"} for mid in ids]}
        return JsonResponse(body=chat_completion(result, model=model))

    with local_openai_server(handler) as (url, requests):
        _set_endpoint(monkeypatch, url)
        config = config_with_urls(tmp_path, url)
        execution = interactive_evaluate.run(
            dataset, out, system_factory=lambda: NoSkillSystem(config), system_name="noskill",
            user_agent_config=CallConfig(model="simulator", max_retries=0), max_turns=1,
        )
        if program_error:
            with pytest.raises(UseRunError) as caught:
                asyncio.run(execution)
            assert caught.value.__cause__ is error
            assert read_json(out / "run.json")["status"] == "failed"
            assert not (out / "trajectories/0001").exists()
            return

        manifest = asyncio.run(execution)
        assert manifest["status"] == "completed_with_errors"
        assert manifest["results"][1]["status"] == "completed"
        assert manifest["tokens"]["system"]["calls"] == sum(r.body["model"] == "model-responder" for r in requests)

        run = interactive_evaluate.load_run(out)
        trajectory = run.trajectories[0]
        failure = trajectory.sessions[use_index - 1]
        assert failure.stop_reason == "system_error"
        assert failure.turns == 0 and [m.role for m in failure.messages] == ["user"]
        assert not failure.user_agent_turns and failure.learn_record is None
        assert failure.respond_usage.calls == failure.turn_replies[0].usage.calls == 1
        assert failure.respond_usage.total_tokens == 30
        reply = failure.turn_replies[0]
        assert reply.response is None and reply.status == "failed"
        assert reply.native_run_dir == str(failed_dirs[0])
        assert "native run summary write failed" in reply.error
        assert (failure.snapshot_after is None) == corrupt
        assert bool(trajectory.stop_reason) == corrupt
        assert len(trajectory.sessions) == (use_index if corrupt else 3)
        assert (trajectory.frozen_snapshot_version is None) == (corrupt and use_index == 1)
        assert read_call(failed_dirs[0] / "calls/respond.json").result == "DELIVERED RESPONSE"

        rescore = asyncio.run(interactive_evaluate.score(
            out, tmp_path / "scores", CallConfig(model="offline-judge", max_retries=0),
        ))

    assert rescore["sessions_scored"] == len(trajectory.sessions) + 3
    assert rescore["sessions_unexecuted"] == 3 - len(trajectory.sessions)
    assert rescore["judge_calls"] == rescore["sessions_scored"] - 1


@pytest.mark.parametrize("kind,error_type,expected", [
    ("learn", RuntimeError, LearningRunError),
    ("learn", asyncio.CancelledError, LearningCancelledError),
    ("use", RuntimeError, UseRunError),
    ("use", asyncio.CancelledError, asyncio.CancelledError),
    ("use", None, DataError),
])
def test_static_runner_propagates_cancellation_invalid_input_and_program_errors(
    tmp_path, monkeypatch, fail_native_archive, kind, error_type, expected,
):
    path = _static_sources(tmp_path)
    out = tmp_path / "execution"
    error = error_type("native execution interrupted") if error_type is not None else None
    if error is not None:
        fail_native_archive(out / "sessions/0000/system", kind, error=error)

    learner = LearningService(create("reports", ref="u0") if kind == "learn" else skip())
    with local_openai_server(learner) as (url, requests):
        _set_endpoint(monkeypatch, url)
        config = config_with_urls(tmp_path, url, max_repair_attempts=0)
        if error is None:
            missing_key = "MISSING_BENCHMARK_RESPONDER_KEY"
            monkeypatch.delenv(missing_key, raising=False)
            options = config.model_dump(exclude_unset=True)
            options["roles"]["responder"]["api_key_env"] = missing_key
            config = AppConfig.model_validate(options)
        with pytest.raises(expected) as caught:
            asyncio.run(evaluate.run(
                path, out, system_factory=lambda: DreamSkill(config, learn_unit="snippet"), system_name="dreamskill",
            ))
        if error is None:
            assert type(caught.value) is DataError
            assert missing_key in str(caught.value)
            assert len(requests) == 1
        elif isinstance(error, asyncio.CancelledError):
            assert isinstance(caught.value, asyncio.CancelledError)
        else:
            assert caught.value.__cause__ is error
    assert read_json(out / "run.json")["status"] == "interrupted"
    assert not (out / "sessions/0001").exists()


@pytest.mark.parametrize("keep_history", [True, False])
def test_static_update_scoring_uses_the_published_snapshot(tmp_path, monkeypatch, fail_native_archive, keep_history):
    path = _static_sources(tmp_path)
    write_json(path, read_json(path)[:1])
    out = tmp_path / "run"
    fail_native_archive(out / "sessions/0000/system", "learn")
    original_learn = systems.learn

    async def publish_later_batch(config, **kwargs):
        try:
            return await original_learn(config, **kwargs)
        except LearningRunError as exc:
            assert exc.published is True
            with learning_writer(config.libraries_dir, "personal") as writer:
                state = writer.initial
                assert state.snapshot.snapshot_id == exc.final_snapshot_id and len(state.skills) == 1
                empty = state.model_copy(update={
                    "skills": [], "snapshot": state.snapshot.model_copy(update={"skills": {}, "history": {}}),
                })
                await writer.publish(empty, run_id="later-batch")
            if not keep_history:
                (config.libraries_dir / "personal" / "snapshots" / f"{exc.final_snapshot_id}.json").unlink()
            raise

    monkeypatch.setattr(systems, "learn", publish_later_batch)
    learner = LearningService(create("reports", ref="u0"))
    with local_openai_server(learner) as (url, _):
        _set_endpoint(monkeypatch, url)
        config = config_with_urls(tmp_path, url)
        result = asyncio.run(evaluate.run(
            path, out, system_factory=lambda: DreamSkill(config, learn_unit="snippet"), system_name="dreamskill",
        ))
    assert "differs" in result["results"][0]["stop_reason"]
    first = out / "sessions/0000"
    record = read_json(first / "observations/000000.json")["learning"]
    case = read_json(first / "cases/000000.json")["input"]
    assert case["recognized"] and case["after"] == record["after"]
    if keep_history:
        assert case["after"]["version"] == record["publication"]["final_snapshot_id"]
        assert len(case["after"]["data"]["skills"]) == 1
    else:
        assert case["after"] is None


@pytest.mark.parametrize("interactive", [False, True])
def test_sealed_reply_retains_model_and_archive_errors(tmp_path, monkeypatch, fail_native_archive, interactive):
    out = tmp_path / "execution"
    folder = out / ("trajectories" if interactive else "sessions") / "0000"
    failed = fail_native_archive(folder / "system", "use", use_status="execution_failed")

    def handler(request):
        if request.body["model"] == "model-responder":
            return JsonResponse(body={"error": {"message": "responder rejected request"}}, status=400)
        return JsonResponse(body=chat_completion(decisions(skip()), model=request.body["model"]))

    with local_openai_server(handler) as (url, _):
        _set_endpoint(monkeypatch, url)
        config = config_with_urls(tmp_path, url)
        if interactive:
            dataset = tmp_path / "dataset"
            write_interactive_dataset(dataset, [make_sample_trajectory("331")])
            asyncio.run(interactive_evaluate.run(
                dataset, out, system_factory=lambda: NoSkillSystem(config), system_name="noskill",
                user_agent_config=CallConfig(model="simulator", max_retries=0), max_turns=1,
            ))
            reply = read_json(folder / "sessions/0000.json")["turn_replies"][0]
        else:
            asyncio.run(evaluate.run(
                _static_sources(tmp_path), out, system_factory=lambda: DreamSkill(config, learn_unit="snippet"),
                system_name="dreamskill",
            ))
            reply = read_json(folder / "observations/000001.json")["reply"]
    assert reply["status"] == "failed" and reply["usage"]["calls"] == 1
    assert reply["native_run_dir"] == str(failed[0])
    assert "responder rejected request" in reply["error"]
    assert "native run summary write failed" in reply["error"]
