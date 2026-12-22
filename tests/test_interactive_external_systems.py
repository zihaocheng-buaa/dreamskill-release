"""Model-boundary contract tests for AutoSkill, SkillOpt, and unified five-method interactive evaluation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from external_repos import autoskill_repo  # noqa: F401

from benchmark import interactive_evaluate, interactive_external
from benchmark.client import CallConfig
from benchmark.data import Message
from benchmark.interactive_data import (
    RubricItem,
    SessionRubric,
    PrivateUserCard,
    PublicSession,
    PublicTrajectory,
    UserTrajectory,
    write_interactive_dataset,
)
from benchmark.interactive_evaluate import (
    RubricItemCheck,
    RubricCheckDecision,
    RubricItemGrade,
    SessionJudgeOutput,
    ReplyGenerationOutput,
    load_run,
    main,
    run,
    score,
)
from benchmark.interactive_external import (
    AutoSkillSystem,
    SkillOptSystem,
    _detect_feedback_signals,
    _resolve_repo_path,
)
from benchmark.interactive_systems import create_system, list_systems
from dreamskill import AppConfig, DataError
from tests.integration.learning_cases import LearningService, create, decisions, selection
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTERNAL_KEY", "external-test-key")
    return tmp_path


def configured(root, *, base_url="http://127.0.0.1:1/v1"):
    config = AppConfig.model_validate({
        "workspace": root / "global",
        "defaults": {"model": "model-responder", "base_url": base_url, "api_key_env": "EXTERNAL_KEY",
                     "timeout_seconds": 5, "max_retries": 0, "max_repair_attempts": 0},
        "roles": {
            "learner": {"model": "model-learner"},
            "skill_selector": {"model": "model-selector"},
            "response_judge": {"model": "model-judge"},
        },
        "verification": {"max_candidate_rounds": 1},
    })
    path = root / "config.yaml"
    path.write_text(config.model_dump_json(exclude_unset=True), encoding="utf-8")
    return {"root": root, "config": config, "config_path": path}


def _require_skillopt_repo() -> Path:
    try:
        return _resolve_repo_path(
            None,
            env_var="SKILLOPT_REPO",
            sibling_dirname="SkillOpt",
            fallback=interactive_external.DEFAULT_SKILLOPT_REPO,
            package_name="skillopt_sleep",
        )
    except DataError as exc:
        pytest.skip(f"SkillOpt repository not available: {exc}")


DEFAULT_RAW_UTTERANCES = [
    "Keep it short and clear.",
    "Get straight to the point.",
    "Just give me the key facts first.",
]


def _make_dataset(dataset_dir: Path) -> None:
    s01 = PublicSession(
        session_id="pm2:331:s01",
        phase="learning",
        initial_prompt="Write a weekly status report for my supervisor: API latency dropped from 900ms to 350ms.",
    )
    t01 = PublicSession(
        session_id="pm2:331:t01",
        phase="terminal",
        initial_prompt="Write a weekly status report for my supervisor: error rate dropped from 4% to 0.5%.",
    )
    traj = UserTrajectory(
        user_id="331",
        public=PublicTrajectory(user_id="331", learning_sessions=[s01], terminal_sessions=[t01]),
        user_cards={
            "pm2:331:s01": PrivateUserCard(
                session_id="pm2:331:s01",
                task_goal="Receive a weekly status report for my supervisor with latency numbers.",
                raw_user_utterances=list(DEFAULT_RAW_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            ),
            "pm2:331:t01": PrivateUserCard(
                session_id="pm2:331:t01",
                task_goal="Receive a weekly status report for my supervisor with error rate numbers.",
                raw_user_utterances=list(DEFAULT_RAW_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            ),
        },
        rubrics={
            "pm2:331:s01": SessionRubric(
                session_id="pm2:331:s01",
                session_kind="teach_or_evolve",
                active_facts=[],
                rubric_items=[
                    RubricItem(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Reports latency drop 900ms to 350ms.",
                        applies_when=None,
                    ),
                    RubricItem(
                        item_id="p1",
                        category="personalization",
                        requirement="Concise with key numbers up front.",
                        source_session_ids=["pm2:331:s01"],
                        applies_when=None,
                    ),
                ],
            ),
            "pm2:331:t01": SessionRubric(
                session_id="pm2:331:t01",
                session_kind="reuse",
                active_facts=[],
                rubric_items=[
                    RubricItem(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Reports error drop 4% to 0.5%.",
                        applies_when=None,
                    ),
                    RubricItem(
                        item_id="p1",
                        category="personalization",
                        requirement="Concise with key numbers up front.",
                        source_session_ids=["pm2:331:s01"],
                        applies_when=None,
                    ),
                ],
            ),
        },
    )
    write_interactive_dataset(dataset_dir, [traj])


def _make_two_learning_dataset(dataset_dir: Path) -> None:
    s01 = PublicSession(
        session_id="pm2:331:s01",
        phase="learning",
        initial_prompt="Write a weekly status report for my supervisor: API latency dropped from 900ms to 350ms.",
    )
    s02 = PublicSession(
        session_id="pm2:331:s02",
        phase="learning",
        initial_prompt="Write a quarterly release report for my supervisor: deployment time fell from 45m to 12m.",
    )
    t01 = PublicSession(
        session_id="pm2:331:t01",
        phase="terminal",
        initial_prompt="Write a weekly status report for my supervisor: error rate dropped from 4% to 0.5%.",
    )
    traj = UserTrajectory(
        user_id="331",
        public=PublicTrajectory(user_id="331", learning_sessions=[s01, s02], terminal_sessions=[t01]),
        user_cards={
            "pm2:331:s01": PrivateUserCard(
                session_id="pm2:331:s01",
                task_goal="Receive a weekly status report for my supervisor with latency numbers.",
                raw_user_utterances=list(DEFAULT_RAW_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            ),
            "pm2:331:s02": PrivateUserCard(
                session_id="pm2:331:s02",
                task_goal="Receive a quarterly release report for my supervisor with deployment numbers.",
                raw_user_utterances=list(DEFAULT_RAW_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            ),
            "pm2:331:t01": PrivateUserCard(
                session_id="pm2:331:t01",
                task_goal="Receive a weekly status report for my supervisor with error rate numbers.",
                raw_user_utterances=list(DEFAULT_RAW_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            ),
        },
        rubrics={
            "pm2:331:s01": SessionRubric(
                session_id="pm2:331:s01",
                session_kind="teach_or_evolve",
                active_facts=[],
                rubric_items=[
                    RubricItem(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Reports latency drop 900ms to 350ms.",
                        applies_when=None,
                    ),
                    RubricItem(
                        item_id="p1",
                        category="personalization",
                        requirement="Concise with key numbers up front.",
                        source_session_ids=["pm2:331:s01"],
                        applies_when=None,
                    ),
                ],
            ),
            "pm2:331:s02": SessionRubric(
                session_id="pm2:331:s02",
                session_kind="teach_or_evolve",
                active_facts=[],
                rubric_items=[
                    RubricItem(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Reports deployment time drop 45m to 12m.",
                        applies_when=None,
                    ),
                    RubricItem(
                        item_id="p1",
                        category="personalization",
                        requirement="Concise with key numbers up front.",
                        source_session_ids=["pm2:331:s01"],
                        applies_when=None,
                    ),
                ],
            ),
            "pm2:331:t01": SessionRubric(
                session_id="pm2:331:t01",
                session_kind="reuse",
                active_facts=[],
                rubric_items=[
                    RubricItem(
                        item_id="t1",
                        category="task",
                        source_session_ids=[],
                        requirement="Reports error drop 4% to 0.5%.",
                        applies_when=None,
                    ),
                    RubricItem(
                        item_id="p1",
                        category="personalization",
                        requirement="Concise with key numbers up front.",
                        source_session_ids=["pm2:331:s01"],
                        applies_when=None,
                    ),
                ],
            ),
        },
    )
    write_interactive_dataset(dataset_dir, [traj])


def _chat_response(
    content: str,
    *,
    prompt_tokens: int | None = 12,
    completion_tokens: int | None = 8,
    include_usage: bool = True,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl-ext-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }
    if include_usage and prompt_tokens is not None and completion_tokens is not None:
        body["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    return body


class _ClientBoundary:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    def make_class(self):
        parent = self

        class _StubClient:
            def __init__(self, directory, config):
                self.config = config
                self.calls_started = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def call_once(self, prompt, payload, output_model):
                from benchmark.client import TokenUsage, usage_from_openai_dict

                self.calls_started += 1
                parent.calls += 1
                res, usage = parent.handler(prompt, payload, output_model)
                token_usage = usage if isinstance(usage, TokenUsage) else usage_from_openai_dict(usage)
                return res, token_usage

        return _StubClient


def _install_sync_http(monkeypatch, handler):
    recorded: list[tuple[httpx.Request, dict[str, Any]]] = []

    class _AsyncAdapterTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            recorded.append((request, body))
            return await asyncio.to_thread(handler, request, body)

    monkeypatch.setattr(
        interactive_external,
        "DefaultAsyncHttpxClient",
        lambda **kwargs: httpx.AsyncClient(transport=_AsyncAdapterTransport(), **kwargs),
    )
    return recorded


def _autoskill_http_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
    assert request.url.path.endswith("/chat/completions"), f"unexpected non-chat request: {request.url}"
    messages = body.get("messages", [])
    sys_text = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    if "AutoSkill's Skill Extractor" in sys_text:
        extracted = {
            "skills": [
                {
                    "name": "supervisor-weekly-status-reports",
                    "description": "Write concise weekly status reports for a supervisor with key numbers up front.",
                    "prompt": (
                        "# Goal\nProduce a concise weekly status report for a supervisor.\n\n"
                        "# Constraints & Style\n"
                        "- Start with a 'Summary:' line highlighting key numbers up front.\n"
                        "- Keep the report concise without verbose narrative."
                    ),
                    "triggers": [
                        "Write a weekly status report for my supervisor",
                        "Summarize weekly status metrics for supervisor",
                    ],
                    "tags": ["supervisor", "weekly-status-report", "concise"],
                    "confidence": 0.92,
                }
            ]
        }
        return httpx.Response(200, json=_chat_response(json.dumps(extracted), prompt_tokens=40, completion_tokens=30))
    if (
        "AutoSkill" in sys_text
        and "## AutoSkill Skills" not in sys_text
        and ("same_capability" in sys_text or "merge" in sys_text.lower() or "action" in sys_text.lower())
    ):
        return httpx.Response(
            200,
            json=_chat_response(json.dumps({"action": "add", "reason": "distinct"}), prompt_tokens=20, completion_tokens=10),
        )
    last_user = messages[-1]["content"]
    if "## AutoSkill Skills" in sys_text and "supervisor-weekly-status-reports" in sys_text:
        return httpx.Response(
            200,
            json=_chat_response("Summary: Error rate dropped from 4% to 0.5% (-87.5%).", prompt_tokens=25, completion_tokens=15),
        )
    if "concise with key numbers up front" in last_user.lower():
        return httpx.Response(
            200,
            json=_chat_response("Summary: API latency dropped from 900ms to 350ms (-61%).", prompt_tokens=22, completion_tokens=14),
        )
    return httpx.Response(
        200,
        json=_chat_response(
            "Long verbose narrative about API latency going from 900ms down to 350ms over the week.",
            prompt_tokens=20,
            completion_tokens=18,
        ),
    )


def _skillopt_http_handler(
    request: httpx.Request,
    body: dict[str, Any],
    *,
    mine_two_tasks_on_single_session: bool = False,
) -> httpx.Response:
    assert request.url.path.endswith("/chat/completions"), f"unexpected non-chat request: {request.url}"
    messages = body.get("messages", [])
    first_role = messages[0]["role"] if messages else ""
    first_text = messages[0]["content"] if messages else ""

    if len(messages) == 1 and first_role == "user":
        prompt = first_text
        if "You are mining a user's past AI-assistant sessions" in prompt:
            if "quarterly release report" in prompt.lower():
                mined = [
                    {
                        "intent": "Write a quarterly release report for a supervisor with deployment metrics.",
                        "rubric": "Concise supervisor release report starting with Summary: and key numbers up front.",
                        "checks": [
                            {
                                "op": "contains",
                                "arg": "Summary:",
                                "description": "Start supervisor quarterly release reports with a concise Summary line and key numbers up front.",
                            }
                        ],
                        "satisfied": False,
                    }
                ]
            else:
                mined = [
                    {
                        "intent": "Write a weekly status report for a supervisor with metrics.",
                        "rubric": "Concise supervisor status report starting with Summary: and key numbers up front.",
                        "checks": [
                            {
                                "op": "contains",
                                "arg": "Summary:",
                                "description": "Start supervisor weekly status reports with a concise Summary line and key numbers up front.",
                            }
                        ],
                        "satisfied": False,
                    }
                ]
                if mine_two_tasks_on_single_session:
                    mined.append(
                        {
                            "intent": "Summarize incident latency metrics for a supervisor update.",
                            "rubric": "Concise supervisor latency summary starting with Summary: and key numbers up front.",
                            "checks": [
                                {
                                    "op": "contains",
                                    "arg": "Summary:",
                                    "description": "Start supervisor incident summaries with a concise Summary line and key numbers up front.",
                                }
                            ],
                            "satisfied": False,
                        }
                    )
            return httpx.Response(200, json=_chat_response(json.dumps(mined), prompt_tokens=30, completion_tokens=20))
        if "Score how well the response satisfies the rubric" in prompt:
            response_part = prompt.split("# Response", 1)[-1]
            if "Summary:" in response_part:
                return httpx.Response(
                    200,
                    json=_chat_response(json.dumps({"score": 0.95, "reason": "Concise with key numbers up front."}), prompt_tokens=15, completion_tokens=10),
                )
            return httpx.Response(
                200,
                json=_chat_response(json.dumps({"score": 0.1, "reason": "Too verbose and missing upfront summary."}), prompt_tokens=15, completion_tokens=10),
            )
        if "You are SkillOpt's optimizer." in prompt:
            edits = [
                {
                    "op": "add",
                    "content": "Always begin supervisor weekly status reports with 'Summary:' and key numbers up front.",
                    "rationale": "User corrected verbose report to be concise with key numbers up front.",
                }
            ]
            return httpx.Response(200, json=_chat_response(json.dumps(edits), prompt_tokens=35, completion_tokens=25))
        if "Complete the following task for the user." in prompt:
            if "Always begin supervisor weekly status reports with 'Summary:'" in prompt:
                return httpx.Response(
                    200,
                    json=_chat_response("Summary: Weekly metrics improved significantly.", prompt_tokens=20, completion_tokens=12),
                )
            return httpx.Response(
                200,
                json=_chat_response("Here is a long detailed narrative covering weekly activities.", prompt_tokens=20, completion_tokens=12),
            )

    sys_text = first_text if first_role == "system" else ""
    last_user = messages[-1]["content"]
    if "# Skill" in sys_text and "Always begin supervisor weekly status reports with 'Summary:'" in sys_text:
        return httpx.Response(
            200,
            json=_chat_response("Summary: Error rate dropped from 4% to 0.5% (-87.5%).", prompt_tokens=24, completion_tokens=16),
        )
    if "concise with key numbers up front" in last_user.lower():
        return httpx.Response(
            200,
            json=_chat_response("Summary: API latency dropped from 900ms to 350ms (-61%).", prompt_tokens=21, completion_tokens=13),
        )
    return httpx.Response(
        200,
        json=_chat_response(
            "Long verbose narrative about API latency going from 900ms down to 350ms over the week.",
            prompt_tokens=19,
            completion_tokens=17,
        ),
    )


def _make_ua_handler():
    def _ua_handler(prompt, payload, output_model):
        usage = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
        if output_model is RubricCheckDecision:
            last = payload["messages"][-1]["content"]
            if "Long verbose narrative" in last:
                return (
                    RubricCheckDecision(
                        item_checks=[
                            RubricItemCheck(item_id="t1", reason="checked", status="pass"),
                            RubricItemCheck(item_id="p1", reason="checked", status="fail"),
                        ],
                        misused_withdrawn_facts=[],
                        selected_item_id="p1",
                        rubric_feedback="The draft is too verbose and buries the key numbers.",
                    ),
                    usage,
                )
            return (
                RubricCheckDecision(
                    item_checks=[
                        RubricItemCheck(item_id=c["item_id"], reason="checked", status="pass")
                        for c in payload["rubric"]
                    ],
                    misused_withdrawn_facts=[],
                    selected_item_id=None,
                    rubric_feedback=None,
                ),
                usage,
            )
        assert output_model is ReplyGenerationOutput
        if payload["rubric_check"]["can_stop"]:
            return ReplyGenerationOutput(reply="Yes, concise with key numbers up front works great."), usage
        return ReplyGenerationOutput(reply="Please make supervisor weekly status reports concise with key numbers up front."), usage

    return _ua_handler


def _make_judge_handler():
    def _judge_handler(prompt, payload, output_model):
        assert output_model is SessionJudgeOutput
        return (
            SessionJudgeOutput(
                grades=[
                    RubricItemGrade(
                        item_id=c["item_id"],
                        status="pass",
                        reason="Passed.",
                    )
                    for c in payload["rubric"]
                ]
            ),
            {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
        )

    return _judge_handler


def test_autoskill_adapter_learn_freeze_terminal_isolation_and_error_usage(project, monkeypatch, autoskill_repo):
    p = configured(project)
    config = p["config"]
    dataset_dir = p["root"] / "interactive_dataset"
    _make_dataset(dataset_dir)

    api_key_env = config.resolve_role("responder").api_key_env
    with monkeypatch.context() as mp:
        mp.delenv(api_key_env, raising=False)
        with pytest.raises(DataError, match=api_key_env):
            AutoSkillSystem(config)
    with pytest.raises(DataError, match="autoskill"):
        AutoSkillSystem(config, repo_path=p["root"] / "nonexistent_autoskill")

    recorded = _install_sync_http(monkeypatch, _autoskill_http_handler)
    monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_ua_handler()).make_class())

    run_dir = p["root"] / "autoskill_run"
    manifest = asyncio.run(
        run(
            dataset_dir,
            run_dir,
            system_factory=lambda: AutoSkillSystem(config, repo_path=autoskill_repo),
            system_name="autoskill",
            user_agent_config=CallConfig(max_retries=0),
            max_turns=5,
        )
    )
    assert manifest["status"] == "completed"

    assert len(recorded) >= 4
    assert all(req.url.path.endswith("/chat/completions") for req, _ in recorded)

    loaded = load_run(run_dir)
    traj = loaded.trajectories[0]
    assert traj.initial_snapshot_version == "autoskill-v0"
    assert traj.frozen_snapshot_version != "autoskill-v0"
    s01_rec, t01_rec = traj.sessions
    assert s01_rec.turns == 2 and s01_rec.stop_reason == "user_stopped"
    assert t01_rec.turns == 1 and t01_rec.stop_reason == "user_stopped"
    assert s01_rec.learn_record is not None and s01_rec.learn_record.status == "completed"
    assert len(s01_rec.learn_record.after.data["skills"]) == 1
    assert s01_rec.learn_record.after.data["skills"][0]["name"] == "supervisor-weekly-status-reports"

    cfg_doc = json.loads((run_dir / traj.directory / "system" / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["min_score"] == pytest.approx(0.4)
    store_root = run_dir / traj.directory / "system" / "autoskill_store"
    assert (store_root / "Users" / "331").is_dir()
    assert list((store_root / "Users" / "331").rglob("SKILL.md"))

    terminal_req_body = recorded[-1][1]
    assert "## AutoSkill Skills" in terminal_req_body["messages"][0]["content"]
    assert "supervisor-weekly-status-reports" in terminal_req_body["messages"][0]["content"]
    assert t01_rec.snapshot_before == t01_rec.snapshot_after
    assert t01_rec.snapshot_after.version == traj.frozen_snapshot_version

    assert loaded.tokens.system_learning_respond.calls == 2
    assert loaded.tokens.system_learning_respond.total_tokens == (20 + 18) + (22 + 14)
    assert loaded.tokens.system_learning_learn.calls >= 1
    assert loaded.tokens.system_learning_learn.total_tokens >= 70
    assert loaded.tokens.system_terminal_respond.calls == 1
    assert loaded.tokens.system_terminal_respond.total_tokens == 25 + 15
    assert loaded.tokens.system.usage_status() == "complete"

    recorded.clear()
    other = AutoSkillSystem(config, repo_path=autoskill_repo)
    other_init = asyncio.run(other.start_trajectory("999", p["root"] / "persona_999"))
    assert other_init.version == "autoskill-v0"
    assert other_init.data["skills"] == []
    reply_999 = asyncio.run(
        other.respond("s_other", [Message(message_id="m0", role="user", content="Write a weekly status report.")])
    )
    assert reply_999.status == "completed"
    assert "## AutoSkill Skills" not in recorded[-1][1]["messages"][0]["content"]

    recorded.clear()
    learn_ref_sys = AutoSkillSystem(config, repo_path=autoskill_repo)
    asyncio.run(learn_ref_sys.start_trajectory("332", p["root"] / "persona_332"))
    rec1 = asyncio.run(
        learn_ref_sys.learn_session(
            "s1",
            [
                Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor."),
                Message(message_id="m1", role="assistant", content="Long verbose narrative."),
                Message(message_id="m2", role="user", content="Keep supervisor reports concise with key numbers up front."),
                Message(message_id="m3", role="assistant", content="Summary: API latency dropped 61%."),
            ],
        )
    )
    assert rec1.status == "completed"
    assert len(rec1.after.data["skills"]) == 1

    recorded.clear()
    oos_reply = asyncio.run(
        learn_ref_sys.respond(
            "s_oos",
            [Message(message_id="m0", role="user", content="Recommend a vegan Thai mango sticky rice recipe.")],
        )
    )
    assert oos_reply.status == "completed"
    assert "## AutoSkill Skills" not in recorded[-1][1]["messages"][0]["content"]

    recorded.clear()
    in_scope_reply = asyncio.run(
        learn_ref_sys.respond(
            "s_in",
            [Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor: CPU dropped 30%.")],
        )
    )
    assert in_scope_reply.status == "completed"
    assert "## AutoSkill Skills" in recorded[-1][1]["messages"][0]["content"]

    captured_metadata: list[dict[str, Any]] = []
    orig_ingest = learn_ref_sys._sdk.ingest

    def _spy_ingest(*args, **kwargs):
        captured_metadata.append(dict(kwargs.get("metadata") or {}))
        return orig_ingest(*args, **kwargs)

    learn_ref_sys._sdk.ingest = _spy_ingest
    rec2 = asyncio.run(
        learn_ref_sys.learn_session(
            "s2",
            [
                Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor."),
                Message(message_id="m1", role="assistant", content="Summary: uptime 99.9%."),
            ],
        )
    )
    assert rec2.status == "completed"
    assert len(captured_metadata) == 1
    top_ref = captured_metadata[0].get("extraction_reference")
    assert isinstance(top_ref, dict)
    assert top_ref["name"] == "supervisor-weekly-status-reports"
    assert top_ref["scope"] == "user"
    assert top_ref["score"] >= 0.4

    frozen = asyncio.run(other.freeze())
    assert frozen == other_init
    with pytest.raises(ValueError, match="freeze"):
        asyncio.run(other.learn_session("s_after", [Message(message_id="m0", role="user", content="hi")]))

    def _fail_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream failure"}})

    _install_sync_http(monkeypatch, _fail_handler)
    no_retry_cfg = config
    failing_sys = AutoSkillSystem(no_retry_cfg, repo_path=autoskill_repo)
    snap0 = asyncio.run(failing_sys.start_trajectory("500", p["root"] / "persona_500"))
    fail_rec = asyncio.run(
        failing_sys.learn_session("s_fail", [Message(message_id="m0", role="user", content="Always be brief.")])
    )
    assert fail_rec.status == "failed"
    assert fail_rec.error
    assert fail_rec.before == snap0 and fail_rec.after == snap0
    assert fail_rec.usage.calls == 1
    assert fail_rec.usage.missing_usage_calls == 1
    assert fail_rec.usage.usage_status() == "missing"

    def _truncated_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_response(
                "Partial truncated output...",
                prompt_tokens=17,
                completion_tokens=9,
                finish_reason="length",
            ),
        )

    _install_sync_http(monkeypatch, _truncated_handler)
    trunc_sys = AutoSkillSystem(no_retry_cfg, repo_path=autoskill_repo)
    trunc_snap = asyncio.run(trunc_sys.start_trajectory("501", p["root"] / "persona_501"))
    trunc_rep = asyncio.run(
        trunc_sys.respond("s_trunc", [Message(message_id="m0", role="user", content="Hello")])
    )
    assert trunc_rep.status == "failed"
    assert trunc_rep.response is None
    assert trunc_rep.error and "finish_reason='length'" in trunc_rep.error
    assert trunc_rep.snapshot == trunc_snap
    assert trunc_rep.usage.calls == 1
    assert trunc_rep.usage.input_tokens == 17
    assert trunc_rep.usage.output_tokens == 9
    assert trunc_rep.usage.total_tokens == 26
    assert trunc_rep.usage.missing_usage_calls == 0


def test_skillopt_adapter_learn_freeze_terminal_and_missing_usage_accounting(project, monkeypatch):
    skillopt_repo = _require_skillopt_repo()
    p = configured(project)
    config = p["config"]
    dataset_dir = p["root"] / "interactive_two_learning_dataset"
    _make_two_learning_dataset(dataset_dir)

    api_key_env = config.resolve_role("responder").api_key_env
    with monkeypatch.context() as mp:
        mp.delenv(api_key_env, raising=False)
        with pytest.raises(DataError, match=api_key_env):
            SkillOptSystem(config)
    with pytest.raises(DataError, match="skillopt_sleep"):
        SkillOptSystem(config, repo_path=p["root"] / "nonexistent_skillopt")

    recorded = _install_sync_http(monkeypatch, _skillopt_http_handler)
    monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_ua_handler()).make_class())

    run_dir = p["root"] / "skillopt_run"
    manifest = asyncio.run(
        run(
            dataset_dir,
            run_dir,
            system_factory=lambda: SkillOptSystem(config, repo_path=skillopt_repo),
            system_name="skillopt",
            user_agent_config=CallConfig(max_retries=0),
            max_turns=5,
        )
    )
    assert manifest["status"] == "completed"

    loaded = load_run(run_dir)
    traj = loaded.trajectories[0]
    assert traj.initial_snapshot_version == "skillopt-v0"
    assert traj.frozen_snapshot_version != "skillopt-v0"
    s01_rec, s02_rec, t01_rec = traj.sessions
    assert s01_rec.turns == 2 and s01_rec.stop_reason == "user_stopped"
    assert s02_rec.turns == 2 and s02_rec.stop_reason == "user_stopped"
    assert t01_rec.turns == 1 and t01_rec.stop_reason == "user_stopped"

    assert s01_rec.learn_record is not None and s01_rec.learn_record.status == "completed"
    assert s01_rec.learn_record.before != s01_rec.learn_record.after
    assert s01_rec.learn_record.after.data["skill"] == ""
    assert s01_rec.learn_record.after.data["archived_task_count"] == 1
    s01_learn_doc = json.loads((Path(s01_rec.learn_record.native_run_dir) / "learn.json").read_text(encoding="utf-8"))
    assert s01_learn_doc["holdout_leaked"] is True
    assert s01_learn_doc["accepted"] is False
    assert s01_learn_doc["gate_action"] == "reject_unverified"

    assert s02_rec.learn_record is not None and s02_rec.learn_record.status == "completed"
    assert s02_rec.learn_record.before != s02_rec.learn_record.after
    assert s02_rec.learn_record.after.data["archived_task_count"] == 2
    assert "Always begin supervisor weekly status reports with 'Summary:'" in s02_rec.learn_record.after.data["skill"]
    s02_learn_doc = json.loads((Path(s02_rec.learn_record.native_run_dir) / "learn.json").read_text(encoding="utf-8"))
    assert s02_learn_doc["holdout_leaked"] is False
    assert s02_learn_doc["accepted"] is True

    sys_dir = run_dir / traj.directory / "system"
    assert (sys_dir / "skill.md").is_file()
    assert (sys_dir / "memory.json").is_file()
    assert (sys_dir / "tasks.json").is_file()
    assert (sys_dir / "sleep_state.json").is_file()
    assert json.loads((sys_dir / "prompts.json").read_text(encoding="utf-8")) == {}
    sys_cfg = json.loads((sys_dir / "config.json").read_text(encoding="utf-8"))
    assert sys_cfg.get("prompts_defaults_sha256")
    assert "Always begin supervisor weekly status reports with 'Summary:'" in (sys_dir / "skill.md").read_text(encoding="utf-8")

    terminal_req_body = recorded[-1][1]
    assert "# Skill" in terminal_req_body["messages"][0]["content"]
    assert "Always begin supervisor weekly status reports with 'Summary:'" in terminal_req_body["messages"][0]["content"]
    assert t01_rec.snapshot_before == t01_rec.snapshot_after
    assert t01_rec.snapshot_after.version == traj.frozen_snapshot_version

    total_http_calls = len(recorded)
    assert total_http_calls == (
        loaded.tokens.system_learning_respond.calls
        + loaded.tokens.system_learning_learn.calls
        + loaded.tokens.system_terminal_respond.calls
    )
    assert loaded.tokens.system_learning_learn.calls >= 10
    assert loaded.tokens.system.total_tokens > 0
    assert loaded.tokens.system.usage_status() == "complete"

    def _no_usage_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json=_chat_response("Summary: OK.", include_usage=False))

    _install_sync_http(monkeypatch, _no_usage_handler)
    no_usage_sys = SkillOptSystem(config, repo_path=skillopt_repo)
    snap_nu = asyncio.run(no_usage_sys.start_trajectory("777", p["root"] / "persona_777"))
    rep_nu = asyncio.run(
        no_usage_sys.respond("s_nu", [Message(message_id="m0", role="user", content="Write a report.")])
    )
    assert rep_nu.status == "completed"
    assert rep_nu.usage.calls == 1
    assert rep_nu.usage.missing_usage_calls == 1
    assert rep_nu.usage.usage_status() == "missing"

    assert asyncio.run(no_usage_sys.freeze()) == snap_nu
    with pytest.raises(ValueError, match="freeze"):
        asyncio.run(no_usage_sys.learn_session("s_after", [Message(message_id="m0", role="user", content="hi")]))

    def _fail_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream failure"}})

    _install_sync_http(monkeypatch, _fail_handler)
    no_retry_cfg = config
    failing_opt = SkillOptSystem(no_retry_cfg, repo_path=skillopt_repo)
    snap_opt0 = asyncio.run(failing_opt.start_trajectory("888", p["root"] / "persona_888"))
    assert snap_opt0.version == "skillopt-v0"
    assert snap_opt0.data["skill"] == "" and snap_opt0.data["memory"] == ""
    assert snap_opt0.data["archived_task_count"] == 0
    fail_opt_rec = asyncio.run(
        failing_opt.learn_session("s_fail", [Message(message_id="m0", role="user", content="Always be brief.")])
    )
    assert fail_opt_rec.status == "failed"
    assert fail_opt_rec.error
    assert fail_opt_rec.before == snap_opt0 and fail_opt_rec.after == snap_opt0
    assert fail_opt_rec.usage.calls == 1
    assert fail_opt_rec.usage.missing_usage_calls == 1
    assert fail_opt_rec.usage.usage_status() == "missing"


def test_skillopt_prompt_isolation_feedback_signals_and_error_gates(project, monkeypatch):
    skillopt_repo = _require_skillopt_repo()
    p = configured(project)
    config = p["config"]
    no_retry_cfg = config

    confirm_signals = _detect_feedback_signals(
        ["Write a weekly status report.", "Yes, concise with key numbers up front is my preferred report style."],
        ["Summary: Latency dropped 61%."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "neg:follow_up_correction" not in confirm_signals

    followup_signals = _detect_feedback_signals(
        ["Write a weekly status report.", "Please include key numbers up front."],
        ["Long narrative.", "Summary: Latency dropped 61%."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "neg:follow_up_correction" in followup_signals

    pos_followup_signals = _detect_feedback_signals(
        ["Write a weekly status report.", "Thanks, can you also add a title?"],
        ["Summary: Latency dropped 61%.", "# Weekly Report\nSummary: Latency dropped 61%."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "pos:thanks" in pos_followup_signals
    assert "neg:follow_up_correction" not in pos_followup_signals

    unanswered_q_signals = _detect_feedback_signals(
        [
            "How can I create more mental separation in my apartment?",
            "I like modern industrial-style furniture. Could you suggest storage that fits it?",
        ],
        ["Try clearing the table each evening."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "pos:confirmed" not in unanswered_q_signals
    assert "neg:follow_up_correction" in unanswered_q_signals

    unanswered_but_signals = _detect_feedback_signals(
        [
            "How can I create more mental separation in my apartment?",
            "I like modern industrial-style furniture, but your answer doesn't work with my living room.",
        ],
        ["Try clearing the table each evening."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "pos:confirmed" not in unanswered_but_signals
    assert any(s.startswith("neg:") for s in unanswered_but_signals)

    positive_but_confirm = _detect_feedback_signals(
        [
            "How can I create more mental separation in my apartment?",
            "My living room is small, but I like how your suggestions fit my modern industrial-style furniture.",
        ],
        ["Try clearing the table each evening."],
        interactive_external._SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        interactive_external._SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "pos:confirmed" in positive_but_confirm
    assert not any(s.startswith("neg:") for s in positive_but_confirm)

    poisoned_prompts = p["root"] / "host_prompts.json"
    poisoned_prompts.write_text(
        json.dumps({"miner": "POISONED_HOST_MINER_TEMPLATE __PROMPTS__"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SKILLOPT_SLEEP_PROMPTS_PATH", str(poisoned_prompts))
    monkeypatch.setenv("SKILLOPT_SLEEP_NEG_FEEDBACK", "custom_host_neg_phrase")

    recorded = _install_sync_http(monkeypatch, _skillopt_http_handler)
    iso_sys = SkillOptSystem(no_retry_cfg, repo_path=skillopt_repo)
    asyncio.run(iso_sys.start_trajectory("iso1", p["root"] / "persona_iso1"))
    iso_rec = asyncio.run(
        iso_sys.learn_session(
            "s_iso",
            [
                Message(message_id="m0", role="user", content="Write a weekly report with custom_host_neg_phrase."),
                Message(message_id="m1", role="assistant", content="Summary: OK."),
                Message(message_id="m2", role="user", content="Yes, concise with key numbers up front is my preferred style."),
            ],
        )
    )
    assert iso_rec.status == "completed"
    miner_prompt = recorded[0][1]["messages"][0]["content"]
    assert "POISONED_HOST_MINER_TEMPLATE" not in miner_prompt
    assert "You are mining a user's past AI-assistant sessions" in miner_prompt
    assert "custom_host_neg_phrase" not in miner_prompt.split("feedback signals:", 1)[-1]
    assert "neg:follow_up_correction" not in miner_prompt

    def _bad_miner_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json=_chat_response("Sorry, I cannot extract tasks right now."))

    _install_sync_http(monkeypatch, _bad_miner_handler)
    bad_miner_sys = SkillOptSystem(no_retry_cfg, repo_path=skillopt_repo)
    bad_miner_snap = asyncio.run(bad_miner_sys.start_trajectory("badm", p["root"] / "persona_badm"))
    bad_miner_rec = asyncio.run(
        bad_miner_sys.learn_session(
            "s_badm",
            [
                Message(message_id="m0", role="user", content="Write a report."),
                Message(message_id="m1", role="assistant", content="Done."),
            ],
        )
    )
    assert bad_miner_rec.status == "failed"
    assert bad_miner_rec.error and "miner-parse-failed" in bad_miner_rec.error
    assert bad_miner_rec.before == bad_miner_snap and bad_miner_rec.after == bad_miner_snap

    def _missing_score_judge_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        messages = body.get("messages", [])
        prompt = messages[0]["content"] if messages else ""
        if "Score how well the response satisfies the rubric" in prompt:
            response_part = prompt.split("# Response", 1)[-1]
            if "Summary:" not in response_part:
                return httpx.Response(200, json=_chat_response(json.dumps({"reason": "missing score field"})))
            return httpx.Response(200, json=_chat_response(json.dumps({"score": 0.95, "reason": "ok"})))
        return _skillopt_http_handler(request, body, mine_two_tasks_on_single_session=True)

    _install_sync_http(monkeypatch, _missing_score_judge_handler)
    bad_judge_sys = SkillOptSystem(no_retry_cfg, repo_path=skillopt_repo)
    bad_judge_snap = asyncio.run(bad_judge_sys.start_trajectory("badj", p["root"] / "persona_badj"))
    bad_judge_rec = asyncio.run(
        bad_judge_sys.learn_session(
            "s_badj",
            [
                Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor."),
                Message(message_id="m1", role="assistant", content="Long verbose narrative."),
                Message(message_id="m2", role="user", content="Keep it concise with Summary: up front."),
                Message(message_id="m3", role="assistant", content="Summary: Done."),
            ],
        )
    )
    assert bad_judge_rec.status == "completed_with_errors"
    assert bad_judge_rec.error and "judge-missing-score" in bad_judge_rec.error
    assert bad_judge_rec.after == bad_judge_snap
    assert bad_judge_rec.after.data["skill"] == ""
    bad_judge_doc = json.loads((Path(bad_judge_rec.native_run_dir) / "learn.json").read_text(encoding="utf-8"))
    assert bad_judge_doc["accepted"] is False


def test_cancel_during_external_learn_prevents_late_disk_writes(project, monkeypatch, autoskill_repo):
    skillopt_repo = _require_skillopt_repo()
    p = configured(project)
    config = p["config"]
    no_retry_cfg = config

    in_flight = threading.Event()
    release_http = threading.Event()

    def _blocking_autoskill_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        in_flight.set()
        release_http.wait(timeout=5.0)
        return _autoskill_http_handler(request, body)

    _install_sync_http(monkeypatch, _blocking_autoskill_handler)
    as_sys = AutoSkillSystem(no_retry_cfg, repo_path=autoskill_repo)
    as_dir = p["root"] / "cancel_autoskill"
    as_snap0 = asyncio.run(as_sys.start_trajectory("c_as", as_dir))

    async def _cancel_autoskill():
        task = asyncio.create_task(
            as_sys.learn_session(
                "s_cancel",
                [
                    Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor."),
                    Message(message_id="m1", role="assistant", content="Long narrative."),
                    Message(message_id="m2", role="user", content="Keep it concise with Summary: up front."),
                    Message(message_id="m3", role="assistant", content="Summary: OK."),
                ],
            )
        )
        while not in_flight.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel_autoskill())
    release_http.set()
    time.sleep(0.15)
    assert as_sys.snapshot() == as_snap0
    assert list((as_dir / "autoskill_store" / "Users").rglob("SKILL.md")) == []

    so_in_flight = threading.Event()
    so_release = threading.Event()

    def _blocking_skillopt_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        so_in_flight.set()
        so_release.wait(timeout=5.0)
        return _skillopt_http_handler(request, body, mine_two_tasks_on_single_session=True)

    _install_sync_http(monkeypatch, _blocking_skillopt_handler)
    so_sys = SkillOptSystem(no_retry_cfg, repo_path=skillopt_repo)
    so_dir = p["root"] / "cancel_skillopt"
    so_snap0 = asyncio.run(so_sys.start_trajectory("c_so", so_dir))

    async def _cancel_skillopt():
        task = asyncio.create_task(
            so_sys.learn_session(
                "s_cancel",
                [
                    Message(message_id="m0", role="user", content="Write a weekly status report for my supervisor."),
                    Message(message_id="m1", role="assistant", content="Long narrative."),
                    Message(message_id="m2", role="user", content="Keep it concise with Summary: up front."),
                    Message(message_id="m3", role="assistant", content="Summary: OK."),
                ],
            )
        )
        while not so_in_flight.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel_skillopt())
    so_release.set()
    time.sleep(0.15)
    assert so_sys.snapshot() == so_snap0
    assert (so_dir / "skill.md").read_text(encoding="utf-8") == ""
    assert json.loads((so_dir / "tasks.json").read_text(encoding="utf-8")) == []


def test_seven_systems_unified_cli_run_score_and_load(project, monkeypatch, capsys, autoskill_repo):
    skillopt_repo = _require_skillopt_repo()
    assert list_systems() == [
        "autoskill",
        "dreamskill",
        "fixed_skill",
        "memory_rag",
        "noskill",
        "noskill_full_history",
        "skillopt",
    ]

    p = configured(project)
    config = p["config"]
    dataset_dir = p["root"] / "interactive_dataset"
    _make_dataset(dataset_dir)

    static_dir = p["root"] / "static_skills"
    static_skill = static_dir / "concise-reports" / "SKILL.md"
    static_skill.parent.mkdir(parents=True)
    static_skill.write_text(
        "---\nname: Concise Reports\ndescription: Write concise weekly status reports for a supervisor.\n---\n"
        "# Concise Reports\nAlways lead with a concise summary and key numbers.\n",
        encoding="utf-8",
    )

    for name, opts in [
        ("noskill", {}),
        ("noskill_full_history", {}),
        ("memory_rag", {"top_k": 2}),
        ("fixed_skill", {"fixed_skills": static_dir}),
        ("autoskill", {"autoskill_repo": autoskill_repo}),
        ("skillopt", {"skillopt_repo": skillopt_repo}),
        ("dreamskill", {}),
    ]:
        assert create_system(name, config, **opts) is not None

    def _run_and_score(name: str, extra_args: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        out_run = p["root"] / f"run_{name}"
        out_score = p["root"] / f"score_{name}"
        monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_ua_handler()).make_class())
        rc = main(
            [
                "run",
                "--dataset",
                str(dataset_dir),
                "--output",
                str(out_run),
                "--system",
                name,
                "--system-config",
                str(p["config_path"]),
                "--user-max-retries",
                "0",
                *extra_args,
            ]
        )
        assert rc == 0
        run_out = json.loads(capsys.readouterr().out)
        assert run_out["status"] == "completed"

        monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_judge_handler()).make_class())
        rc_score = main(
            [
                "score",
                "--run",
                str(out_run),
                "--output",
                str(out_score),
                "--max-retries",
                "0",
            ]
        )
        assert rc_score == 0
        score_out = json.loads(capsys.readouterr().out)
        assert score_out["status"] == "completed"
        assert score_out["overall"]["pass_at_1"] == pytest.approx(1.0)
        assert score_out["overall"]["pass_at_k"] == pytest.approx(1.0)

        assert main(["load", "--path", str(out_run)]) == 0
        capsys.readouterr()
        assert main(["load", "--path", str(out_score)]) == 0
        capsys.readouterr()
        return run_out, score_out

    def fixed_or_empty(request):
        if request.body["model"] == "model-selector":
            payload = model_input(request.body)
            skill_ids = [skill["skill_id"] for skill in payload["skill_catalog"]]
            return JsonResponse(body=chat_completion(selection(skill_ids)))
        return JsonResponse(body=chat_completion("Summary: Metrics improved."))

    with local_openai_server(fixed_or_empty) as (url, requests):
        configured(project, base_url=url)
        _, noskill_score = _run_and_score("noskill", [])
        _, fixed_score = _run_and_score("fixed_skill", ["--fixed-skills", str(static_dir)])
        for name, header in [
            ("noskill_full_history", "Completed Prior Sessions"),
            ("memory_rag", "Retrieved Prior Sessions"),
        ]:
            offset = len(requests)
            _, history_score = _run_and_score(name, [])
            assert history_score["tokens"]["system"]["learning_learn"]["calls"] == 0
            assert history_score["tokens"]["system"]["total"]["calls"] == 2
            learning, terminal = (r.body["messages"][0]["content"] for r in requests[offset:])
            assert "[Prior Session" not in learning
            assert header in terminal and "[Prior Session" in terminal
    assert noskill_score["tokens"]["system"]["total"]["calls"] == 2
    assert fixed_score["tokens"]["system"]["total"]["calls"] == 4
    assert [r.body["model"] for r in requests[:2]] == ["model-responder"] * 2

    _install_sync_http(monkeypatch, _autoskill_http_handler)
    _, autoskill_score = _run_and_score("autoskill", ["--autoskill-repo", str(autoskill_repo)])
    assert autoskill_score["tokens"]["system"]["learning_learn"]["calls"] >= 1
    assert autoskill_score["tokens"]["system"]["total"]["usage_status"] == "complete"
    assert load_run(p["root"] / "run_autoskill").trajectories[0].initial_snapshot_version != load_run(
        p["root"] / "run_autoskill"
    ).trajectories[0].frozen_snapshot_version

    _install_sync_http(
        monkeypatch,
        lambda req, body: _skillopt_http_handler(req, body, mine_two_tasks_on_single_session=True),
    )
    _, skillopt_score = _run_and_score("skillopt", ["--skillopt-repo", str(skillopt_repo)])
    assert skillopt_score["tokens"]["system"]["learning_learn"]["calls"] >= 5
    assert skillopt_score["tokens"]["system"]["total"]["usage_status"] == "complete"
    assert load_run(p["root"] / "run_skillopt").trajectories[0].initial_snapshot_version != load_run(
        p["root"] / "run_skillopt"
    ).trajectories[0].frozen_snapshot_version

    service = LearningService(create("weekly-status"))

    def dreamskill(request):
        body = request.body
        fmt = body.get("response_format")
        if fmt and fmt["json_schema"]["name"] == "DecisionOutput":
            payload = model_input(body)
            session = payload["sessions"][0]
            assert [m["role"] for m in session["messages"]] == ["user", "assistant", "user"]
            output = decisions(create("weekly-status", ref=session["messages"][-1]["message_id"]))
            return JsonResponse(body=chat_completion(output))
        return service(request)

    with local_openai_server(dreamskill) as (url, _):
        configured(project, base_url=url)
        _, ds_score = _run_and_score("dreamskill", [])
    assert ds_score["tokens"]["system"]["total"]["calls"] == 16
    assert ds_score["tokens"]["system"]["total"]["usage_status"] == "complete"

    trajectories = {name: load_run(project / f"run_{name}").trajectories[0] for name in list_systems()}
    for name, trajectory in trajectories.items():
        assert trajectory.frozen_snapshot_version == trajectory.sessions[-1].snapshot_after.version
        assert (trajectory.initial_snapshot_version != trajectory.frozen_snapshot_version) == (
            name in {"dreamskill", "autoskill", "skillopt", "memory_rag", "noskill_full_history"}
        )

    from dreamskill.storage.runs import RunArchive

    write_run = RunArchive.write_run

    def fail_final_learn_archive(archive, record):
        if record.kind == "learn" and record.status == "completed":
            raise OSError("test fault after snapshot publication")
        return write_run(archive, record)

    monkeypatch.setattr(RunArchive, "write_run", fail_final_learn_archive)
    stopped_dir = project / "run_stopped"
    monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_ua_handler()).make_class())
    with local_openai_server(dreamskill) as (url, _):
        config = configured(project, base_url=url)["config"]
        stopped = asyncio.run(run(
            dataset_dir, stopped_dir,
            system_factory=lambda: create_system("dreamskill", config),
            system_name="dreamskill", user_agent_config=CallConfig(max_retries=0),
        ))
    assert stopped["status"] == "completed_with_errors"
    partial = load_run(stopped_dir).trajectories[0]
    assert partial.frozen_snapshot_version is None
    assert [session.phase for session in partial.sessions] == ["learning"]
    failed_learn = partial.sessions[0].learn_record
    assert failed_learn.status == "failed" and failed_learn.publication.published is True
    assert failed_learn.usage.calls == 13
    monkeypatch.setattr(interactive_evaluate, "Client", _ClientBoundary(_make_judge_handler()).make_class())
    rescored = asyncio.run(score(stopped_dir, project / "score_stopped", CallConfig(max_retries=0)))
    assert rescored["sessions_scored"] == 1


def test_round2_parallel_workers_revision_timeout_and_cancel_audit(project, monkeypatch):
    skillopt_repo = _require_skillopt_repo()
    p = configured(project)
    config = p["config"]

    from benchmark.interactive_external import (
        _SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        _SKILLOPT_BASE_POSITIVE_FEEDBACK,
        _detect_feedback_signals,
    )

    signals = _detect_feedback_signals(
        ["Draft a weekly report.", "Great, you didn't bury the key figures."],
        ["Summary: Latency dropped to 350ms."],
        _SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        _SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert not any(s.startswith("neg:") for s in signals)
    assert any(s.startswith("pos:") for s in signals)

    unanswered_correction = _detect_feedback_signals(
        ["Draft a weekly report.", "Please revise this to use modern industrial decor references."],
        ["Here is a generic living room suggestion."],
        _SKILLOPT_BASE_NEGATIVE_FEEDBACK,
        _SKILLOPT_BASE_POSITIVE_FEEDBACK,
    )
    assert "pos:confirmed" not in unanswered_correction
    assert "neg:follow_up_correction" in unanswered_correction

    for bad_miner_payload in ('[null]', '[{"intent": "Write a weekly status report", "rubric": "Concise", "satisfied": "false"}]'):
        _install_sync_http(
            monkeypatch,
            lambda req, body, payload=bad_miner_payload: httpx.Response(200, json=chat_completion(payload)),
        )
        bad_sys = SkillOptSystem(config, repo_path=skillopt_repo)
        bad_dir = p["root"] / f"bad_miner_{abs(hash(bad_miner_payload))}"
        asyncio.run(bad_sys.start_trajectory("p_bad", bad_dir))
        rec = asyncio.run(
            bad_sys.learn_session(
                "s_bad",
                [
                    Message(message_id="m0", role="user", content="Write a weekly status report."),
                    Message(message_id="m1", role="assistant", content="Narrative."),
                ],
            )
        )
        assert rec.status == "failed"
        assert "miner-parse-failed" in (rec.error or "")

    host_prompts = p["root"] / "host_prompts.json"
    host_prompts.write_text(
        json.dumps(
            {
                "attempt": "HOST_LEAK_ATTEMPT __SKILL__ __MEMORY__ __INTENT__ __CONTEXT__",
                "judge": 'HOST_LEAK_JUDGE {"score": 1.0} __RUBRIC__ __RESPONSE__',
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SKILLOPT_SLEEP_PROMPTS_PATH", str(host_prompts))
    monkeypatch.setenv("SKILLOPT_SLEEP_WORKERS", "2")

    seen_prompts: list[str] = []
    seen_lock = threading.Lock()
    current_rubric = {"main": "Format weekly status report as bullet points."}

    def _parallel_revision_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        prompt_text = "\n".join(m.get("content", "") for m in body.get("messages", []))
        with seen_lock:
            seen_prompts.append(prompt_text)
        if "You are mining a user's past AI-assistant sessions" in prompt_text:
            tasks = [
                {
                    "intent": "Draft a weekly engineering status report for my supervisor",
                    "rubric": current_rubric["main"],
                    "checks": [{"op": "no_refusal", "description": "Deliver report"}],
                    "satisfied": False,
                },
                {
                    "intent": "Summarize incident postmortem action items for leadership",
                    "rubric": "Keep action items clear and concrete.",
                    "checks": [{"op": "no_refusal", "description": "Deliver summary"}],
                    "satisfied": True,
                },
            ]
            return httpx.Response(200, json=chat_completion(json.dumps(tasks)))
        if "You are SkillOpt's optimizer" in prompt_text:
            edits = [{"op": "add", "content": current_rubric["main"], "rationale": "Match latest preference"}]
            return httpx.Response(200, json=chat_completion(json.dumps(edits)))
        if "Score how well the response satisfies the rubric" in prompt_text:
            has_rule = current_rubric["main"] in prompt_text and "LEARNED:" in prompt_text
            return httpx.Response(200, json=chat_completion(json.dumps({"score": 1.0 if has_rule else 0.2, "reason": "ok"})))
        learned = "LEARNED:" if current_rubric["main"] in prompt_text else "GENERIC:"
        return httpx.Response(200, json=chat_completion(f"{learned} status output"))

    _install_sync_http(monkeypatch, _parallel_revision_handler)
    rev_sys = SkillOptSystem(config, repo_path=skillopt_repo)
    rev_dir = p["root"] / "rev_skillopt"
    asyncio.run(rev_sys.start_trajectory("p_rev", rev_dir))

    msgs1 = [
        Message(message_id="m0", role="user", content="Write a weekly status report."),
        Message(message_id="m1", role="assistant", content="Long text."),
        Message(message_id="m2", role="user", content="Use bullet points."),
        Message(message_id="m3", role="assistant", content="- Done"),
    ]
    r1 = asyncio.run(rev_sys.learn_session("s1", msgs1))
    assert r1.status == "completed"
    assert not any("HOST_LEAK_" in p_txt for p_txt in seen_prompts)

    current_rubric["main"] = "Format weekly status report as cohesive prose paragraphs without bullets."
    msgs2 = [
        Message(message_id="m0", role="user", content="Write a weekly status report."),
        Message(message_id="m1", role="assistant", content="- Bullet"),
        Message(message_id="m2", role="user", content="Switch to cohesive prose paragraphs instead of bullets."),
        Message(message_id="m3", role="assistant", content="Cohesive paragraph."),
    ]
    r2 = asyncio.run(rev_sys.learn_session("s2", msgs2))
    assert r2.status == "completed"
    archived = rev_sys.snapshot().data["archived_tasks"]
    main_task = [t for t in archived if "weekly engineering status report" in t["intent"]][0]
    assert main_task["reference"] == "Format weekly status report as cohesive prose paragraphs without bullets."
    assert set(main_task["source_sessions"]) == {"s1", "s2"}
    assert not any("HOST_LEAK_" in p_txt for p_txt in seen_prompts)

    short_cfg = type(config).model_validate(
        {
            **config.model_dump(exclude_unset=True),
            "defaults": {**config.defaults.model_dump(exclude_unset=True), "timeout_seconds": 0.25, "max_retries": 2},
        }
    )
    attempts_seen = 0

    def _retry_after_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        nonlocal attempts_seen
        attempts_seen += 1
        if attempts_seen == 1:
            return httpx.Response(503, headers={"Retry-After": "1.75"}, json={"error": {"message": "busy"}})
        return httpx.Response(200, json=chat_completion("Should never reach retry after deadline"))

    _install_sync_http(monkeypatch, _retry_after_handler)
    to_sys = SkillOptSystem(short_cfg, repo_path=skillopt_repo)
    to_dir = p["root"] / "timeout_skillopt"
    asyncio.run(to_sys.start_trajectory("p_to", to_dir))
    t0 = time.monotonic()
    reply = asyncio.run(
        to_sys.respond("s_timeout", [Message(message_id="u0", role="user", content="Hello")])
    )
    elapsed = time.monotonic() - t0
    assert reply.status == "failed"
    assert attempts_seen == 1
    assert elapsed < 1.0
    assert reply.usage.calls == 1
    assert reply.usage.missing_usage_calls == 1

    class _SlowChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            payload_bytes = json.dumps(chat_completion("Slow chunked reply")).encode("utf-8")
            mid = len(payload_bytes) // 2
            yield payload_bytes[:mid]
            await asyncio.sleep(0.45)
            yield payload_bytes[mid:]

    class _SlowChunkTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "application/json"}, stream=_SlowChunkStream())

    monkeypatch.setattr(
        interactive_external,
        "DefaultAsyncHttpxClient",
        lambda **kwargs: httpx.AsyncClient(transport=_SlowChunkTransport(), **kwargs),
    )
    chunk_sys = SkillOptSystem(short_cfg, repo_path=skillopt_repo)
    chunk_dir = p["root"] / "chunk_timeout_skillopt"
    asyncio.run(chunk_sys.start_trajectory("p_chunk", chunk_dir))
    t_chunk = time.monotonic()
    chunk_reply = asyncio.run(
        chunk_sys.respond("s_chunk", [Message(message_id="u0", role="user", content="Hello")])
    )
    chunk_elapsed = time.monotonic() - t_chunk
    assert chunk_reply.status == "failed"
    assert chunk_elapsed < 0.42
    assert chunk_reply.usage.calls == 1
    assert chunk_reply.usage.missing_usage_calls == 1

    req_sent = threading.Event()
    allow_resp = threading.Event()

    def _cancel_after_send_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        req_sent.set()
        allow_resp.wait(timeout=2.0)
        return httpx.Response(200, json=chat_completion("late reply"))

    _install_sync_http(monkeypatch, _cancel_after_send_handler)
    c_sys = SkillOptSystem(config, repo_path=skillopt_repo)
    c_dir = p["root"] / "cancel_usage_skillopt"
    asyncio.run(c_sys.start_trajectory("p_cu", c_dir))

    async def _run_and_cancel_respond():
        task = asyncio.create_task(
            c_sys.respond("s_cu", [Message(message_id="u0", role="user", content="Hello")])
        )
        while not req_sent.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        allow_resp.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel_respond())
    call_logs = list((c_dir / "runs").rglob("calls.jsonl"))
    assert len(call_logs) == 1
    logged = [json.loads(line) for line in call_logs[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 1
    assert logged[0]["status"] == "cancelled"
    assert logged[0]["usage"]["calls"] == 1

    learn_req_sent = threading.Event()
    learn_allow_resp = threading.Event()

    def _cancel_learn_handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        learn_req_sent.set()
        learn_allow_resp.wait(timeout=2.0)
        return httpx.Response(200, json=chat_completion("[]"))

    _install_sync_http(monkeypatch, _cancel_learn_handler)
    cl_sys = SkillOptSystem(config, repo_path=skillopt_repo)
    cl_dir = p["root"] / "cancel_learn_skillopt"
    asyncio.run(cl_sys.start_trajectory("p_cl", cl_dir))

    async def _run_and_cancel_learn():
        task = asyncio.create_task(
            cl_sys.learn_session(
                "s_cl",
                [
                    Message(message_id="u0", role="user", content="Write a note."),
                    Message(message_id="a0", role="assistant", content="Note."),
                ],
            )
        )
        while not learn_req_sent.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        learn_allow_resp.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel_learn())
    learn_logs = list((cl_dir / "runs").rglob("calls.jsonl"))
    assert len(learn_logs) == 1
    learn_logged = [json.loads(line) for line in learn_logs[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(learn_logged) == 1
    assert learn_logged[0]["status"] == "cancelled"


def test_external_openai_caller_supports_streaming_and_reasoning_effort(tmp_path, monkeypatch):
    from benchmark.interactive_external import _OpenAIChatCaller, _UsageScope
    from dreamskill import RoleConfig

    monkeypatch.setenv("EXT_STREAM_KEY", "ext-secret")
    cfg = RoleConfig(
        role="responder", model="deepseek-v4.1-flash-1017", api_key_env="EXT_STREAM_KEY",
        base_url="http://127.0.0.1:1/v1", timeout_seconds=10,
        max_retries=0, stream=True, reasoning_effort="low",
    )
    seen = []

    async def sse_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        chunks = [
            {"id": "ext-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
             "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "SKIP"}, "finish_reason": None}]},
            {"id": "ext-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
             "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}]},
            {"id": "ext-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
             "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]},
            {"id": "ext-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
             "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    monkeypatch.setattr(
        interactive_external,
        "DefaultAsyncHttpxClient",
        lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(sse_handler), **kwargs),
    )

    caller = _OpenAIChatCaller(cfg)
    scope = _UsageScope(tmp_path / "calls.jsonl")
    content, usage = asyncio.run(
        caller.achat([{"role": "user", "content": "hi"}], scope=scope, purpose="test_stream")
    )
    assert content == "Hello world"
    assert usage.total_tokens == 18 and usage.calls == 1 and usage.missing_usage_calls == 0
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert seen[0]["reasoning_effort"] == "low"

    blocked_log = tmp_path / "unwritable.jsonl"
    blocked_log.mkdir()
    blocked_scope = _UsageScope(blocked_log)
    with pytest.raises(IsADirectoryError):
        asyncio.run(caller.achat([{"role": "user", "content": "hi"}], scope=blocked_scope, purpose="test_stream"))
    assert blocked_scope.usage == usage
    assert len(seen) == 2
