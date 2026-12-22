import asyncio
import json

import pytest

from tests.eval import helpers as wire
from benchmark.data import write_json
from benchmark.interactive_data import load_interactive_trajectories
from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, TurnInput
from eval.dataset import load_selected_dataset
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    opening = "Draft a follow-up for the shift supervisor. The replacement arrives on Friday."
    sessions = [
        dict(session_id="L1", phase="learning", initial_prompt=opening),
        dict(session_id="T1", phase="terminal", initial_prompt="Draft a status note."),
    ]
    cards = [
        dict(
            session_id=s["session_id"],
            task_goal=s["initial_prompt"],
            raw_user_utterances=[],
            on_demand_facts=[],
            withdrawn_facts=[],
        )
        for s in sessions
    ]
    task = dict(item_id="delivery", category="task", source_session_ids=[], requirement="Report the Friday arrival.", applies_when=None)
    style = dict(
        item_id="length",
        category="personalization",
        requirement="Write exactly two sentences.",
        source_session_ids=["L1"],
        applies_when=None,
        teaching_note="Two sentences for this particular note.",
    )
    rubrics = [
        dict(session_id="L1", session_kind="one_time_only", active_facts=[], rubric_items=[task, style]),
        dict(session_id="T1", session_kind="reuse", active_facts=[], rubric_items=[dict(task, requirement="Write a status note.")]),
    ]
    write_json(root / "public/u.json", dict(user_id="u", learning_sessions=sessions[:1], terminal_sessions=sessions[1:]))
    write_json(root / "private/user_cards/u.json", dict(user_id="u", user_cards=cards))
    write_json(root / "private/rubrics/u.json", dict(user_id="u", rubrics=rubrics))
    return root


@pytest.mark.parametrize(
    ("kind", "mode", "source", "error"),
    [
        ("reuse", "apply", [], "source_session_ids"),
        ("one_time_only", "apply", ["T1"], "unavailable source_session_ids"),
        ("reuse", "apply", ["L1"], "unavailable source_session_ids"),
        ("one_time_only", "avoid", ["L1"], "mode"),
        ("ordinary", "apply", ["L1"], "permits only task items"),
        ("ordinary", None, ["L1"], "permits only task items"),
    ],
)
def test_invalid_learning_items_rejected_by_both_directory_loaders(dataset, kind, mode, source, error):
    rubric_path = dataset / "private/rubrics/u.json"
    rubrics = json.loads(rubric_path.read_text())
    learning = rubrics["rubrics"][0]
    learning["session_kind"] = kind
    learning["rubric_items"][1].update(source_session_ids=source, mode=mode, teaching_note=None)
    write_json(rubric_path, rubrics)
    with pytest.raises(ValueError, match=error):
        load_interactive_trajectories(dataset)
    with pytest.raises(ValueError, match=error):
        load_selected_dataset(dataset, level=1, user_ids=["u"])


@pytest.mark.parametrize("kind", ["teach_or_evolve", "one_time_only", "ordinary"])
def test_terminal_rejects_learning_only_kind(dataset, kind):
    path = dataset / "private/rubrics/u.json"
    rubrics = json.loads(path.read_text())
    rubrics["rubrics"][1]["session_kind"] = kind
    write_json(path, rubrics)
    with pytest.raises(ValueError, match="invalid terminal session_kind"):
        load_selected_dataset(dataset)


@pytest.mark.parametrize("applicable", [True, False])
def test_withdrawn_fact_misuse_blocks_online_acceptance(dataset, tmp_path, monkeypatch, applicable):
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    card_path = dataset / "private/user_cards/u.json"
    cards = json.loads(card_path.read_text())
    fact = "The old meeting place is Central Station."
    cards["user_cards"][0]["withdrawn_facts"] = [{"fact": fact, "rule": "Use the new meeting place."}]
    card_path.write_text(json.dumps(cards))
    if not applicable:
        rubric_path = dataset / "private/rubrics/u.json"
        rubrics = json.loads(rubric_path.read_text())
        for item in rubrics["rubrics"][0]["rubric_items"]:
            item["applies_when"] = "Only when the replacement arrives Thursday."
        rubric_path.write_text(json.dumps(rubrics))

    def handler(body):
        assert wire.schema_name(body) == "WithdrawnRubricCheckOutput"
        items = wire.rubric_items(wire.material(body))
        return chat_completion(json.dumps({
            "item_checks": [{"item_id": i["item_id"], "reason": "Arrival is Friday.",
                             "status": "pass" if applicable else "not_applicable"}
                            for i in items],
            "misused_withdrawn_facts": [fact], "selected_item_id": None, "rubric_feedback": "Use the new address.",
        }))

    async def play(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=tmp_path / "run", max_turns=1,
                                           simulator=ModelConfig(model="simulator", base_url=url, max_retries=0)))
        await env.reset("u")
        turn = await env.next_session(phase="learning")
        end = await env.step(turn, AssistantReply(content=f"Relief arrives Friday. {fact}"))
        assert end.stop_reason == "max_turns_reached"
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(play(server.base_url))
    assert report.judge_calls == 0 and report.learning.max_turns_fail == 1
    assert report.learning.avg_turns == 2
    assert report.learning.turn1_micro_rate == (1 if applicable else None)
    assert report.learning.turn1_macro_rate == (0 if applicable else None)


@pytest.mark.parametrize("failed_stage", ["rubric_check", "reply_generation"])
def test_online_report_retains_only_available_checks_after_simulator_error(dataset, tmp_path, monkeypatch, failed_stage):
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")

    def handler(body):
        stage = "reply_generation" if wire.is_user_request(body) else "rubric_check"
        if stage == failed_stage:
            return 400, {"error": {"message": "test service failed"}}
        return ok_sim_and_judge_handler(body)

    async def play(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=tmp_path / "run",
                                           simulator=ModelConfig(model="simulator", base_url=url, max_retries=0)))
        await env.reset("u")
        turn = await env.next_session(phase="learning")
        end = await env.step(turn, AssistantReply(content="Relief arrives Friday. I will meet the replacement."))
        assert end.stop_reason == "simulator_error"
        return await env.close()

    with LocalOpenAIServer(handler) as server:
        report = asyncio.run(play(server.base_url))
    assert report.judge_calls == 0 and report.learning.unscorable == 1
    assert report.learning.turn1_micro_rate == (1 if failed_stage == "reply_generation" else None)
    assert report.learning.final_task_micro_rate is None and report.learning.avg_turns is None


def test_same_one_time_session_feedback_depends_on_each_agents_draft(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_PREF_TEST_KEY", "test")
    assert load_interactive_trajectories(dataset)[0].rubrics["L1"].rubric_items[1].source_session_ids == ["L1"]
    complete = "Relief arrives Friday. I will meet the replacement."
    need_date = "Please include the arrival day."
    need_length = "Just for this message, I'd like two sentences."

    def handler(body):
        schema_name = wire.schema_name(body)
        payload = wire.material(body)
        if schema_name is None:
            assert "rule_changes" not in payload and "## Rubric" not in payload
            if "## Choices you liked" in payload:
                assert "Only for this request. Two sentences for this particular note." in payload
                return chat_completion("Thanks, two sentences work for this message.")
            assert "Two sentences for this particular note." not in payload
            return chat_completion(wire.reply_goal(payload))
        judge = schema_name == "SessionJudgeOutput"
        draft = payload["transcript"][-1]["content"] if judge else wire.utterances(payload, "Assistant")[-1]
        assert wire.rubric_ids(payload) == ["delivery", "length"]
        checks = [
            dict(item_id="delivery", reason="arrival day", status="pass" if "Friday" in draft else "fail"),
            dict(item_id="length", reason="sentence count", status="pass" if draft.count(".") == 2 else "fail"),
        ]
        if judge:
            assert all("teaching_note" not in item for item in payload["rubric"])
            return chat_completion(json.dumps(dict(grades=checks)))
        assert payload.split("## Feedback Guidance\n")[1] == (
            "- [length] Only for this request. Two sentences for this particular note."
        )
        assert "session_kind" not in payload
        missed = next((c["item_id"] for c in checks if c["status"] == "fail"), None)
        return chat_completion(
            json.dumps(
                dict(
                    item_checks=checks,
                    selected_item_id=missed,
                    rubric_feedback={"delivery": need_date, "length": need_length, None: None}[missed],
                )
            )
        )

    async def play(url, run, draft, expected):
        model = ModelConfig(model="local", base_url=url, api_key_env="SESSION_PREF_TEST_KEY", max_retries=0)
        env = await EvalEnv.init(
            RunConfig(
                dataset_dir=dataset,
                user_ids=["u"],
                max_turns=2,
                simulator=model,
                judge=model,
                output_dir=tmp_path / run,
            )
        )
        await env.reset("u")
        opening = await env.next_session(phase="learning")
        assert isinstance(opening, TurnInput)
        assert [m.content for m in opening.messages] == [
            "Draft a follow-up for the shift supervisor. The replacement arrives on Friday."
        ]
        result = await env.step(opening, AssistantReply(content=draft))
        if expected:
            assert isinstance(result, TurnInput)
            assert result.messages[-1].content == expected
            result = await env.step(result, AssistantReply(content=complete))
        assert isinstance(result, SessionEnd)
        assert [m.content for m in result.public_transcript if m.role == "user"][1:] == (
            ([expected] if expected else []) + [
                "Thanks, that works for me." if expected == need_length else "Thanks, two sentences work for this message."
            ]
        )
        report = await env.close()
        assert report.learning.turn1_personalization_micro_rate == (0 if expected == need_length else 1)
        assert report.learning.turn1_micro_rate == (0.5 if expected else 1)
        assert report.terminal.turn1_personalization_applicable_items == 0
        assert report.terminal.turn1_personalization_micro_rate is None

    with LocalOpenAIServer(handler) as server:
        asyncio.run(play(server.base_url, "length", "The replacement arrives on Friday.", need_length))
        asyncio.run(play(server.base_url, "date", "Relief is on its way. I will meet the replacement.", need_date))
        asyncio.run(play(server.base_url, "all", complete, None))
