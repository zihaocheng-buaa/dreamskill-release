"""Focused behavior tests for the streamlined L1 interactive runner (`run`), dual-slice scorer (`score`), and loader (`load`)."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from benchmark import interactive_evaluate
from benchmark.client import CallConfig, CallFailure
from benchmark.data import read_json, write_json
from benchmark.interactive_data import (
    RubricItem,
    SessionRubric,
    PrivateUserCard,
    PublicSession,
    PublicTrajectory,
    UserTrajectory,
    load_run_inputs,
    load_score_rubrics,
    write_interactive_dataset,
)
from benchmark.interactive_evaluate import (
    RubricItemCheck,
    RubricCheckDecision,
    RubricItemGrade,
    SessionJudgeOutput,
    ReplyGenerationOutput,
    load,
    load_run,
    load_score,
    main,
    run,
    score,
)
from benchmark.interactive_systems import TokenUsage
from benchmark.tests.interactive_fixtures import DEFAULT_UTTERANCES, StubSystem, make_sample_trajectory

def test_private_user_card_v2_contract_and_load_run_inputs_3tuple(tmp_path):
    trajectory = make_sample_trajectory()
    learning = trajectory.public.learning_sessions[0]
    card = trajectory.user_cards[learning.session_id].model_dump()
    for field, value in (
        ("active_expectations", ["legacy"]),
        ("style_confirmation_if_matched_turn1", "legacy"),
    ):
        with pytest.raises(ValidationError, match=field):
            PrivateUserCard.model_validate(dict(card, **{field: value}))

    assert PrivateUserCard.model_validate(dict(card, raw_user_utterances=DEFAULT_UTTERANCES[:2])).raw_user_utterances == DEFAULT_UTTERANCES[:2]
    with pytest.raises(ValidationError, match="raw_user_utterances"):
        PrivateUserCard.model_validate(dict(card, raw_user_utterances=[str(i) for i in range(6)]))
    with pytest.raises(ValidationError, match="duplicate"):
        PrivateUserCard.model_validate(dict(card, raw_user_utterances=[
            "Could you explain   compound interest?",
            "could you explain compound interest?",
            "Why do ceremonial drum patterns sound rhythmic?",
        ]))
    with pytest.raises(ValidationError, match="withdrawn fact"):
        PrivateUserCard.model_validate(dict(
            card,
            raw_user_utterances=["I used to love spicy Sichuan stir-fry last year.", *DEFAULT_UTTERANCES[:2]],
            withdrawn_facts=[{"fact": "spicy Sichuan stir-fry", "rule": "Correct only if assumed."}],
        ))

    dataset_dir = tmp_path / "ds_v2"
    write_interactive_dataset(dataset_dir, [trajectory])
    path = dataset_dir / "private/user_cards/331.json"
    saved = read_json(path)
    assert saved["user_cards"] == [c.model_dump(mode="json") for c in trajectory.user_cards.values()]
    saved["user_cards"][0]["withdrawn_facts"] = []
    write_json(path, saved)
    [(public, cards, rubrics)] = load_run_inputs(dataset_dir)
    assert cards == trajectory.user_cards
    assert isinstance(public, PublicTrajectory)
    assert set(cards) == set(rubrics) == {session.session_id for session in public.all_sessions()}
    assert len(cards[public.terminal_sessions[0].session_id].raw_user_utterances) == 3

    class RunTrajectory:
        user_id = trajectory.user_id
        sessions = trajectory.public.all_sessions()

    assert load_score_rubrics(dataset_dir, [RunTrajectory()]) == {public.user_id: rubrics}


@pytest.mark.parametrize("part", ["public", "private/user_cards", "private/rubrics"])
def test_benchmark_file_level_may_be_omitted_but_not_null(tmp_path, part):
    dataset = tmp_path / "dataset"
    trajectory = make_sample_trajectory()
    write_interactive_dataset(dataset, [trajectory])
    path = dataset / part / f"{trajectory.user_id}.json"
    data = json.loads(path.read_text())
    assert "level" not in data
    assert load_run_inputs(dataset)[0][0].level is None
    path.write_text(json.dumps({**data, "level": None}))
    with pytest.raises(ValueError, match="level must be an integer"):
        load_run_inputs(dataset)


@pytest.mark.parametrize("level,reason", [(3, "require EvalEnv"), (True, "invalid benchmark level"), (4, "invalid benchmark level")])
def test_benchmark_run_rejects_unsupported_level(tmp_path, level, reason):
    with pytest.raises(ValueError, match=reason):
        load_run_inputs(tmp_path, level=level)


class StubClientFactory:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, dict, type]] = []

    def make_class(self):
        parent = self

        class _Client:
            def __init__(self, directory, config):
                self.config = config
                self.calls_started = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def call_once(self, prompt, payload, output_model):
                self.calls_started += 1
                parent.calls.append((prompt, payload, output_model))
                return parent.handler(prompt, payload, output_model)

        return _Client


def test_single_focus_turn_loop_information_firewall_and_dual_slice_scoring(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "dataset"
    write_interactive_dataset(dataset_dir, [make_sample_trajectory("331")])
    assert len(load_run_inputs(dataset_dir)) == 1

    system = StubSystem()

    def sim_handler(prompt, payload, output_model):
        usage = TokenUsage(input_tokens=8, output_tokens=4, total_tokens=12, calls=1)
        if output_model is RubricCheckDecision:
            turn = payload["turn_index"]
            cids = [c["item_id"] for c in payload["rubric"]]
            if payload["phase"] == "learning":
                if turn == 1:
                    return RubricCheckDecision(
                        item_checks=[
                            RubricItemCheck(item_id="t1", reason="has numbers", status="pass"),
                            RubricItemCheck(item_id="p1", reason="too long", status="fail"),
                        ],
                        selected_item_id="p1",
                        rubric_feedback="The update buries the key numbers.",
                    ), usage
                return RubricCheckDecision(
                    item_checks=[RubricItemCheck(item_id=cid, reason="ok", status="pass") for cid in cids],
                ), usage

            if len(cids) == 3:
                if turn == 1:
                    return RubricCheckDecision(
                        item_checks=[
                            RubricItemCheck(item_id="t1", reason="ok", status="pass"),
                            RubricItemCheck(item_id="p1", reason="no knee pacing", status="fail"),
                            RubricItemCheck(item_id="p2", reason="no asthma note", status="fail"),
                        ],
                        selected_item_id="p1",
                        rubric_feedback="Needs gradual knee recovery pacing.",
                    ), usage
                if turn == 2:
                    return RubricCheckDecision(
                        item_checks=[
                            RubricItemCheck(item_id="t1", reason="ok", status="pass"),
                            RubricItemCheck(item_id="p1", reason="fixed", status="pass"),
                            RubricItemCheck(item_id="p2", reason="still missing asthma", status="fail"),
                        ],
                        selected_item_id="p2",
                        rubric_feedback="Needs mild asthma breathing guidance.",
                    ), usage
                return RubricCheckDecision(
                    item_checks=[RubricItemCheck(item_id=cid, reason="ok", status="pass") for cid in cids],
                ), usage

            return RubricCheckDecision(
                item_checks=[RubricItemCheck(item_id=cid, reason="ok", status="pass") for cid in cids],
            ), usage

        assert "withdrawn_facts" not in payload["user_card"]
        assert "rubric" not in payload
        if payload["rubric_check"]["can_stop"]:
            return ReplyGenerationOutput(reply="Thanks, that concise summary works well."), usage
        return ReplyGenerationOutput(reply=f"Please adjust: {payload['rubric_check']['rubric_feedback']}"), usage

    sim_factory = StubClientFactory(sim_handler)
    monkeypatch.setattr(interactive_evaluate, "Client", sim_factory.make_class())

    run_dir = tmp_path / "run_out"
    manifest = asyncio.run(
        run(
            dataset_dir,
            run_dir,
            system_factory=lambda: system,
            system_name="dreamskill",
            user_agent_config=CallConfig(max_retries=0),
            max_turns=4,
        )
    )
    assert manifest["status"] == "completed"

    loaded_run = load_run(run_dir)
    s01_rec, t01_rec, t02_rec = loaded_run.trajectories[0].sessions

    assert s01_rec.turns == 2 and s01_rec.stop_reason == "user_stopped"
    assert [m.role for m in s01_rec.messages] == ["user", "assistant", "user", "assistant", "user"]
    assert s01_rec.learn_record is not None and s01_rec.snapshot_after.version == "v1"

    assert t01_rec.turns == 3 and t01_rec.stop_reason == "user_stopped"
    assert [m.role for m in t01_rec.messages] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert t01_rec.user_agent_turns[-1].reply_skipped is True
    assert t01_rec.learn_record is None and t01_rec.snapshot_after.version == "v1"

    assert t02_rec.turns == 1 and len(t02_rec.messages) == 2

    judge_scopes: list[tuple[str, str, int]] = []

    def judge_handler(prompt, payload, output_model):
        sid = payload["session_id"]
        scope = payload["evaluation_scope"]
        judge_scopes.append((sid, scope, len(payload["transcript"])))
        if scope == "turn1_scoring":
            assert len(payload["transcript"]) == 2
        cids = [c["item_id"] for c in payload["rubric"]]
        if sid.endswith(":t01") and scope == "turn1_scoring":
            grades = [
                RubricItemGrade(item_id="t1", reason="ok", status="pass"),
                RubricItemGrade(item_id="p1", reason="missed knee", status="fail"),
                RubricItemGrade(item_id="p2", reason="missed asthma", status="fail"),
            ]
        else:
            grades = [RubricItemGrade(item_id=cid, reason="ok", status="pass") for cid in cids]
        return SessionJudgeOutput(grades=grades), TokenUsage(input_tokens=15, output_tokens=5, total_tokens=20, calls=1)

    judge_factory = StubClientFactory(judge_handler)
    monkeypatch.setattr(interactive_evaluate, "Client", judge_factory.make_class())

    score_dir = tmp_path / "score_out"
    summary = asyncio.run(score(run_dir, score_dir, CallConfig(max_retries=0)))
    assert summary["status"] == "completed"
    assert summary["judge_calls"] == 5
    assert ("pm2:331:t02", "full_session_scoring", 2) not in judge_scopes
    assert summary["overall"]["pass_at_1"] == pytest.approx(0.5)
    assert summary["overall"]["pass_at_k"] == pytest.approx(1.0)
    assert summary["overall"]["avg_turns"] == pytest.approx(2.0)
    assert {kind: view["total"] for kind, view in summary["by_session_kind"].items()} == {"reuse": 2}
    assert summary["by_bundle_tier"]["relaxed_2"]["total"] == 1
    assert summary["by_bundle_tier"]["single_1"]["total"] == 1

    assert load(run_dir)["system"] == "dreamskill"
    assert load_score(score_dir)["summary"]["judge_calls"] == 5
    assert manifest["format_version"] == "interactive-run-v3"
    assert load_score(score_dir)["run"]["format_version"] == "interactive-score-v3"

    rubric_file = dataset_dir / "private/rubrics/331.json"
    rubric_data = json.loads(rubric_file.read_text())
    rubric_data["rubrics"][0]["session_kind"] = "one_time_only"
    rubric_file.write_text(json.dumps(rubric_data))
    judge_factory.calls.clear()
    changed_report = tmp_path / "changed-kind-score"
    with pytest.raises(ValueError, match="session_kind"):
        asyncio.run(score(run_dir, changed_report, CallConfig(max_retries=0)))
    assert not judge_factory.calls
    assert not changed_report.exists()


def test_cli_level_three_directs_users_to_eval_env(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        interactive_evaluate.main([
            "run", "--dataset", str(tmp_path), "--level", "3",
            "--output", str(tmp_path / "out"), "--system-config", str(tmp_path / "cfg.json"),
        ])
    assert exc.value.code == 2
    assert "EvalEnv" in capsys.readouterr().err


def test_l2_benchmark_forwards_passes_and_preserves_score_level(tmp_path, monkeypatch):
    sample = make_sample_trajectory()
    sample.level = 2
    reuse, second_learning = sample.public.terminal_sessions
    second_learning.phase = "learning"
    sample.public.learning_sessions.append(second_learning)
    sample.public.terminal_sessions = [reuse]
    for criterion in sample.rubrics[reuse.session_id].rubric_items:
        if criterion.category == "personalization":
            criterion.source_session_ids.append(second_learning.session_id)
    dataset = tmp_path / "dataset"
    write_interactive_dataset(dataset, [sample])

    def respond(prompt, payload, output_model):
        usage = TokenUsage(calls=1, missing_usage_calls=1)
        if output_model is SessionJudgeOutput:
            grades = [RubricItemGrade(item_id=c["item_id"], reason="satisfied", status="pass") for c in payload["rubric"]]
            return SessionJudgeOutput(grades=grades), usage
        if output_model is ReplyGenerationOutput:
            return ReplyGenerationOutput(reply="Please send the revision."), usage
        first = payload["turn_index"] == 1
        checks = [
            RubricItemCheck(item_id=c["item_id"], reason="checked",
                            status="fail" if first and c["item_id"] == "p1" else "pass")
            for c in payload["rubric"]
        ]
        return RubricCheckDecision(item_checks=checks, selected_item_id="p1" if first else None,
                                   rubric_feedback="Confirm the slot." if first else None), usage

    client = StubClientFactory(respond)
    monkeypatch.setattr(interactive_evaluate, "Client", client.make_class())
    manifest = asyncio.run(run(dataset, tmp_path / "run", system_factory=StubSystem, system_name="stub",
                               user_agent_config=CallConfig(max_retries=0), level=2))
    assert manifest["status"] == "completed"
    checks = [payload for _, payload, schema in client.calls if schema is RubricCheckDecision]
    assert [payload.get("prior_passed_item_ids") for payload in checks] == [
        None, ["t1"], None, ["t1"], None, ["t1", "p2"],
    ]
    score_dir = tmp_path / "score"
    summary = asyncio.run(score(tmp_path / "run", score_dir, CallConfig(max_retries=0)))
    report = load_score(score_dir)
    assert summary["status"] == "completed"
    assert summary["level"] == report["run"]["level"] == report["summary"]["level"] == 2


@pytest.mark.parametrize("manifest,summary", [
    ({}, {"level": 1}), ({"level": 1}, {}), ({"level": True}, {"level": 1}),
    ({"level": 1}, {"level": True}), ({"level": 3}, {"level": 3}), ({"level": 1}, {"level": 2}),
])
def test_load_score_rejects_invalid_or_inconsistent_levels(tmp_path, manifest, summary):
    write_json(tmp_path / "run.json", {
        "kind": "interactive_score", "format_version": "interactive-score-v3", "status": "completed", **manifest,
    })
    write_json(tmp_path / "summary.json", summary)
    with pytest.raises(ValueError, match="level"):
        load_score(tmp_path)


def test_learning_turn_one_preserves_teaching_confirmation(tmp_path, monkeypatch):
    sample = make_sample_trajectory()
    sid = sample.public.learning_sessions[0].session_id
    data = sample.model_dump()
    note = "Standing preference for all progress updates."
    feedback = "Confirm leading with key numbers in future updates."
    data["rubrics"][sid]["rubric_items"][1]["teaching_note"] = note
    dataset = tmp_path / "dataset"
    write_interactive_dataset(dataset, [UserTrajectory.model_validate(data)])

    def simulator(prompt, payload, output_model):
        if output_model is RubricCheckDecision:
            if payload["phase"] == "learning":
                assert payload["turn_index"] == 1
                assert payload["rubric"][1]["teaching_note"] == note
            else:
                assert all("teaching_note" not in item for item in payload["rubric"])
            return RubricCheckDecision(
                item_checks=[
                    RubricItemCheck(item_id=item["item_id"], reason="satisfied", status="pass")
                    for item in payload["rubric"]
                ],
                rubric_feedback=feedback,
            ), TokenUsage()
        assert payload["rubric_check"]["can_stop"] is True
        assert payload["rubric_check"]["rubric_feedback"] == feedback
        return ReplyGenerationOutput(reply="Please lead with those numbers in future updates too."), TokenUsage()

    monkeypatch.setattr(interactive_evaluate, "Client", StubClientFactory(simulator).make_class())
    output = tmp_path / "run"
    asyncio.run(run(dataset, output, system_factory=StubSystem, system_name="stub", user_agent_config=CallConfig()))
    learning = load_run(output).trajectories[0].sessions[0]
    assert learning.turns == 1 and learning.stop_reason == "user_stopped"
    assert learning.messages[-1].content == "Please lead with those numbers in future updates too."


def test_guided_retry_and_system_error_handling(tmp_path, monkeypatch):
    async def fast_sleep(_):
        return None

    monkeypatch.setattr(interactive_evaluate.asyncio, "sleep", fast_sleep)

    s01 = PublicSession(session_id="pm2:1:t01", phase="terminal", initial_prompt="Hello")
    traj = UserTrajectory(
        user_id="1",
        public=PublicTrajectory(user_id="1", learning_sessions=[], terminal_sessions=[s01]),
        user_cards={
            "pm2:1:t01": PrivateUserCard(
                session_id="pm2:1:t01",
                task_goal="Say hello.",
                raw_user_utterances=list(DEFAULT_UTTERANCES),
                on_demand_facts=[],
                withdrawn_facts=[],
            )
        },
        rubrics={
            "pm2:1:t01": SessionRubric(
                session_id="pm2:1:t01",
                session_kind="reuse",
                active_facts=[],
                rubric_items=[
                    RubricItem(item_id="t1", category="task", source_session_ids=[], requirement="Greets user.", applies_when=None),
                    RubricItem(item_id="t2", category="task", source_session_ids=[], requirement="Stays brief.", applies_when=None),
                ],
            )
        },
    )
    dataset_dir = tmp_path / "ds"
    write_interactive_dataset(dataset_dir, [traj])

    attempts = {"n": 0}

    def retrying_sim(prompt, payload, output_model):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise CallFailure("JSONDecodeError: truncated stream")
        if attempts["n"] == 2:
            return RubricCheckDecision(
                item_checks=[
                    RubricItemCheck(item_id="t1", reason="checked", status="pass"),
                    RubricItemCheck(item_id="t2", reason="checked", status="fail"),
                ],
                selected_item_id="t1",
                rubric_feedback="Too long.",
            ), TokenUsage(calls=1, total_tokens=10)
        assert "selected_item_id" in payload.get("previous_attempt_error", "")
        return RubricCheckDecision(
            item_checks=[
                RubricItemCheck(item_id="t1", reason="checked", status="pass"),
                RubricItemCheck(item_id="t2", reason="checked", status="pass"),
            ]
        ), TokenUsage(calls=1, total_tokens=10)

    monkeypatch.setattr(interactive_evaluate, "Client", StubClientFactory(retrying_sim).make_class())
    run_ok = tmp_path / "run_ok"
    res = asyncio.run(
        run(
            dataset_dir,
            run_ok,
            system_factory=StubSystem,
            system_name="noskill",
            user_agent_config=CallConfig(max_retries=3),
            max_turns=3,
        )
    )
    assert res["status"] == "completed"
    assert load_run(run_ok).trajectories[0].sessions[0].user_agent_turns[0].attempts == 3

    run_err = tmp_path / "run_err"
    res_err = asyncio.run(
        run(
            dataset_dir,
            run_err,
            system_factory=lambda: StubSystem(reply_fn=lambda sid, msgs: None),
            system_name="noskill",
            user_agent_config=CallConfig(max_retries=0),
            max_turns=3,
        )
    )
    assert res_err["status"] == "completed_with_errors"
    monkeypatch.setattr(
        interactive_evaluate,
        "Client",
        StubClientFactory(lambda *a: (_ for _ in ()).throw(AssertionError("Judge must not be called on turns=0"))).make_class(),
    )
    score_err = asyncio.run(score(run_err, tmp_path / "score_err", CallConfig(max_retries=0)))
    assert score_err["judge_calls"] == 0
    assert score_err["overall"]["system_error"] == 1
    assert score_err["overall"]["pass_at_1"] == pytest.approx(0.0)
    assert score_err["overall"]["pass_at_k"] == pytest.approx(0.0)
    assert main(["load", "--path", str(tmp_path / "score_err")]) == 0
    assert load_score(tmp_path / "score_err")["scores"][0]["pass_at_1"] is False


def test_wire_schema_and_legacy_manifest_rejection(tmp_path, monkeypatch):
    import json
    from unittest.mock import AsyncMock

    from openai.types.chat import ChatCompletion

    from benchmark.client import TrackedCallFailure, UsageTrackingClient

    monkeypatch.setenv("OPENAI_API_KEY", "test-only-benchmark-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")

    def make_completion(obj: dict) -> ChatCompletion:
        return ChatCompletion.model_validate({
            "id": "call-1",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(obj)},
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    async def _check_wire():
        async with UsageTrackingClient(tmp_path, CallConfig(max_retries=0, stream=False)) as client:
            remote = AsyncMock(side_effect=[
                make_completion({
                    "subgoal_states": [{"item_id": "t1", "reason": "ok", "state": "met"}],
                    "triggered_taboos": [],
                    "wta_winner_id": None,
                    "focus_friction": None,
                }),
                make_completion({
                    "item_checks": [{"item_id": "t1", "reason": "ok", "status": "pass"}],
                    "misused_withdrawn_facts": ["Fact A", "Fact B"],
                    "selected_item_id": None,
                    "rubric_feedback": "Drop both.",
                }),
                make_completion({
                    "grades": [{"criterion_id": "t1", "reason": "ok", "status": "pass"}],
                }),
            ])
            monkeypatch.setattr(client.api.chat.completions, "create", remote)

            with pytest.raises(TrackedCallFailure):
                await client.call_once("prompt", {"turn_index": 1}, RubricCheckDecision)
            check_schema = remote.call_args.kwargs["response_format"]["json_schema"]["schema"]
            assert check_schema["properties"]["misused_withdrawn_facts"]["maxItems"] == 1

            with pytest.raises(TrackedCallFailure, match="too_long"):
                await client.call_once("prompt", {"turn_index": 1}, RubricCheckDecision)

            with pytest.raises(TrackedCallFailure):
                await client.call_once("prompt", {"evaluation_scope": "turn1_scoring"}, SessionJudgeOutput)

    asyncio.run(_check_wire())

    legacy_run = tmp_path / "legacy_run"
    write_json(legacy_run / "run.json", {"kind": "interactive_run", "status": "completed", "trajectories": []})
    with pytest.raises(ValueError, match="format_version"):
        load_run(legacy_run)

    for fmt in ("interactive-run-v1", "interactive-run-v2"):
        write_json(legacy_run / "run.json", {"kind": "interactive_run", "format_version": fmt})
        with pytest.raises(ValueError, match=f"legacy {fmt}"):
            load_run(legacy_run)
    for fields, reason in (({}, "missing level"), ({"level": True}, "invalid benchmark level"),
                           ({"level": None}, "invalid benchmark level"), ({"level": 3}, "require EvalEnv")):
        write_json(legacy_run / "run.json", {"kind": "interactive_run", "format_version": "interactive-run-v3", **fields})
        with pytest.raises(ValueError, match=reason):
            load_run(legacy_run)

    legacy_score = tmp_path / "legacy_score"
    for fields in ({}, {"format_version": "interactive-score-v1"}, {"format_version": "interactive-score-v2"}):
        write_json(legacy_score / "run.json", {"kind": "interactive_score", "status": "completed", **fields})
        with pytest.raises(ValueError, match="expected interactive-score-v3"):
            load_score(legacy_score)
