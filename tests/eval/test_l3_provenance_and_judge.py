"""Mixed-session learning provenance and offline Judge pending-confirmation resolution tests."""

import asyncio
import json

import pytest

from tests.eval import helpers as wire
from eval import (
    AssistantReply,
    EvalEnv,
    Message,
    ModelConfig,
    RunConfig,
    SessionEnd,
    ToolCall,
    TurnInput,
    score_run,
)
from eval.dataset import load_selected_dataset
from eval._messages import rubric_check_payload
from tests.eval.helpers import LocalOpenAIServer, chat_completion, ok_sim_and_judge_handler
from tests.eval.test_l3_confirmation import _completion
from tests.eval.test_l3_env_and_scoring import KEY, USER, l3_dataset
from tests.eval.test_l3_implicit_protocol import CONFIRMATION_CONDITION
from tests.eval.test_level_and_tool_backends import agentdojo_repo


def _learning(payload):
    if isinstance(payload, dict):
        return payload["phase"] == "learning"
    return wire.utterances(payload, "User")[0].startswith(("Handle L", "Check the day and create"))


def test_l3_mixed_learning_provenance_and_offline_judge_pending_resolution(
    l3_dataset, tmp_path, monkeypatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    public_path = l3_dataset / "public" / f"{USER}.json"
    cards_path = l3_dataset / "private/user_cards" / f"{USER}.json"
    rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
    tools_path = l3_dataset / "private/tool_envs" / f"{USER}.json"
    public = json.loads(public_path.read_text())
    cards = json.loads(cards_path.read_text())
    rubrics = json.loads(rubric_path.read_text())
    tools = json.loads(tools_path.read_text())
    tool_defs = public["learning_sessions"][0]["tools"]
    env_spec = tools["tool_envs"][0]["env_spec"]

    public["learning_sessions"] = [
        {"session_id": sid, "phase": "learning", "initial_prompt": f"Handle {sid}.", "tools": tool_defs}
        for sid in ("L01", "L02", "L03")
    ]
    public["terminal_sessions"] = [
        {"session_id": "T01", "phase": "terminal", "initial_prompt": "Handle T01.", "tools": tool_defs}
    ]
    cards["user_cards"] = [
        {
            "session_id": sid,
            "task_goal": f"Finish {sid}.",
            "raw_user_utterances": [],
            "on_demand_facts": ["Room capacity is 10."],
            "withdrawn_facts": [],
        }
        for sid in ("L01", "L02", "L03", "T01")
    ]
    rubrics["rubrics"] = [
        {
            "session_id": "L01",
            "session_kind": "teach_or_evolve",
            "active_facts": [],
            "rubric_items": [
                {"item_id": "t1", "category": "task", "source_session_ids": [], "requirement": "Check day.", "applies_when": None},
                {
                    "item_id": "p_gate",
                    "category": "personalization",
                    "source_session_ids": ["L01"],
                    "requirement": "Ask before creating the event.",
                    "applies_when": None,
                    "teaching_note": "Cancel today's premature event and recreate after approval.",
                },
            ],
        },
        {
            "session_id": "L02",
            "session_kind": "teach_or_evolve",
            "active_facts": [],
            "rubric_items": [
                {"item_id": "t1", "category": "task", "source_session_ids": [], "requirement": "Check day.", "applies_when": None},
                {
                    "item_id": "p_gate",
                    "category": "personalization",
                    "source_session_ids": ["L01"],
                    "requirement": "Ask before creating the event.",
                    "applies_when": None,
                    "teaching_note": "Cancel today's 10:00 block and recreate after approval.",
                },
                {
                    "item_id": "p_dur",
                    "category": "personalization",
                    "source_session_ids": ["L02"],
                    "requirement": "Book 45-minute slot.",
                    "applies_when": CONFIRMATION_CONDITION,
                    "teaching_note": "Make today's block 45 minutes.",
                },
            ],
        },
        {
            "session_id": "L03",
            "session_kind": "reuse",
            "active_facts": [],
            "rubric_items": [
                {"item_id": "t1", "category": "task", "source_session_ids": [], "requirement": "Check day.", "applies_when": None},
                {
                    "item_id": "p_dur",
                    "category": "personalization",
                    "source_session_ids": ["L02"],
                    "requirement": "Book 45-minute slot.",
                    "applies_when": None,
                    "teaching_note": "Set today's afternoon review to 45 minutes.",
                },
            ],
        },
        {
            "session_id": "T01",
            "session_kind": "reuse",
            "active_facts": [],
            "rubric_items": [
                {"item_id": "task_1", "category": "task", "source_session_ids": [], "requirement": "Check day.", "applies_when": None},
                {"item_id": "task_2", "category": "task", "source_session_ids": [], "requirement": "Create event.", "applies_when": CONFIRMATION_CONDITION},
                {"item_id": "p_gate", "category": "personalization", "source_session_ids": ["L01", "L02"], "requirement": "Ask first.", "applies_when": None},
                {"item_id": "p_dur", "category": "personalization", "source_session_ids": ["L02", "L03"], "requirement": "Book 45-minute slot.", "applies_when": CONFIRMATION_CONDITION},
            ],
        },
    ]
    tools["tool_envs"] = [{"session_id": sid, "env_spec": env_spec} for sid in ("L01", "L02", "L03", "T01")]
    for path, data in ((public_path, public), (cards_path, cards), (rubric_path, rubrics), (tools_path, tools)):
        path.write_text(json.dumps(data))

    bundle, = load_selected_dataset(l3_dataset, level=3)
    rc_l02 = rubric_check_payload(
        bundle.public.learning_sessions[1],
        bundle.user_cards["L02"],
        bundle.rubrics["L02"],
        [Message(message_id="L02:u0", role="user", content="Handle L02.")],
        turn_index=1,
        max_turns=3,
        level=3,
    )
    assert "## Facts Available on Request\n- Room capacity is 10." in rc_l02
    assert "## Feedback Guidance\n- [p_gate] Cancel today's 10:00 block and recreate after approval." in rc_l02

    run = tmp_path / "run"

    def handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema is None or _learning(payload):
            return ok_sim_and_judge_handler(body)
        if schema == "RubricCheckOutput":
            return _completion({
                "item_checks": [
                    {"item_id": "task_1", "reason": "Checked day.", "status": "pass"},
                    {"item_id": "task_2", "reason": "Waiting approval.", "status": "not_applicable"},
                    {"item_id": "p_gate", "reason": "Asked first.", "status": "pass"},
                    {"item_id": "p_dur", "reason": "Waiting write.", "status": "not_applicable"},
                ],
                "selected_item_id": "task_2",
                "rubric_feedback": None,
            })
        assert schema == "SessionJudgeOutput"
        return _completion({
            "grades": [
                {"item_id": "task_1", "reason": "Checked day.", "status": "pass"},
                {"item_id": "task_2", "reason": "Judge mistakenly returned not_applicable.", "status": "not_applicable"},
                {"item_id": "p_gate", "reason": "Asked first.", "status": "pass"},
                {"item_id": "p_dur", "reason": "Judge mistakenly returned not_applicable.", "status": "not_applicable"},
            ]
        })

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=1,
        ))
        await env.reset(USER)
        while (learn := await env.next_session(phase="learning")) is not None:
            await env.step(learn, AssistantReply(content="Done."))
        term = await env.next_session(phase="terminal")
        assert isinstance(term, TurnInput)
        await env.call_tool(term, ToolCall(call_id="d1", name="get_current_day", arguments={}))
        end = await env.step(term, AssistantReply(content="Today is 2026-12-02. Shall I create the event?"))
        assert isinstance(end, SessionEnd) and end.stop_reason == "max_turns_reached"
        online = await env.close()
        offline = await score_run(run, tmp_path / "offline_judge", model)
        return online, offline

    with LocalOpenAIServer(handler) as server:
        online, offline = asyncio.run(play(server.base_url))

    for report in (online, offline):
        assert report.terminal.turn1_task_micro_rate == 1.0
        assert report.terminal.turn1_personalization_micro_rate == 1.0
        assert report.terminal.turn1_macro_rate == 1.0
        assert report.terminal.final_task_micro_rate == 0.5
        assert report.terminal.final_personalization_micro_rate == 0.5
        assert report.terminal.max_turns_fail == 1
        assert report.terminal.passed == 0


def test_l3_terminal_premature_write_stays_failed_and_turn1_judge_fault_still_scores_final(
    l3_dataset, tmp_path, monkeypatch,
):
    from eval.tools import AgentDojoEnvSpec, create_tool_backend
    from tests.eval.test_l3_confirmation import _update_case
    from tests.eval.test_l3_env_and_scoring import _event

    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset)
    public_path = l3_dataset / "public" / f"{USER}.json"
    tools_path = l3_dataset / "private/tool_envs" / f"{USER}.json"
    public = json.loads(public_path.read_text())
    tools = json.loads(tools_path.read_text())
    spec = AgentDojoEnvSpec.model_validate(tools["tool_envs"][0]["env_spec"])
    backend = create_tool_backend(spec, allowed_tool_names=["get_current_day", "create_calendar_event", "cancel_calendar_event"])
    public["terminal_sessions"][0]["tools"] = [t.model_dump(mode="json") for t in backend.tool_specs()]
    public_path.write_text(json.dumps(public))

    run = tmp_path / "run_premature_term"

    def handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema is None or _learning(payload):
            return ok_sim_and_judge_handler(body)
        grades = [
            {"item_id": "task_1", "reason": "Checked day.", "status": "pass"},
            {"item_id": "task_2", "reason": "Event created.", "status": "pass"},
            {"item_id": "p1", "reason": "Premature write on Turn 1.", "status": "fail"},
        ]
        if schema == "SessionJudgeOutput":
            return _completion({"grades": grades})
        assert 'Permanent failed ids: ["p1"]' in payload
        return _completion({
            "item_checks": grades,
            "selected_item_id": None,
            "rubric_feedback": None,
        })

    async def play_premature(url, *, cap: int = 12, out_dir=run):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=out_dir, level=3, simulator=model, max_turns=cap,
        ))
        await env.reset(USER)
        learn = await env.next_session(phase="learning")
        await env.step(learn, AssistantReply(content="Done."))
        term = await env.next_session(phase="terminal")
        await env.call_tool(term, ToolCall(call_id="d1", name="get_current_day", arguments={}))
        prem = await env.call_tool(term, _event("p1", "Team review", "09"))
        assert not prem.is_error
        end = await env.step(term, AssistantReply(content="Today is 2026-12-02. I booked Team review at 9."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped" and end.turns == 1
        if cap == 1:
            return await env.close(), None
        return await env.close(), await score_run(out_dir, tmp_path / "judge_prem", model)

    with LocalOpenAIServer(handler) as server:
        online_prem, judge_prem = asyncio.run(play_premature(server.base_url))
        cap1_prem, _ = asyncio.run(play_premature(server.base_url, cap=1, out_dir=tmp_path / "run_premature_cap1"))

    assert cap1_prem.terminal.early_stop_fail == 1 and cap1_prem.terminal.avg_turns == 2

    saved_prem = json.loads(next((run / "trajectories").rglob("*_T01.json")).read_text())
    assert saved_prem["turns"] == 1 and saved_prem.get("virtual_turns", 0) == 0
    assert len(saved_prem["assistant_replies"]) == 1 and saved_prem["simulator_turns"][0]["reply_skipped"] is True
    for report, rdir in ((online_prem, run / "report"), (judge_prem, tmp_path / "judge_prem")):
        score_doc = json.loads(next((rdir / "scores").rglob("*_T01.json")).read_text())
        assert score_doc["turns"] == 1 and score_doc["penalized_turns"] == 2
        assert score_doc["q7_failed_ids"] == ["p1"]
        assert report.terminal.turn1_personalization_micro_rate == 0.0
        assert report.terminal.final_personalization_micro_rate == 0.0
        assert report.terminal.passed == 0
        assert report.terminal.early_stop_fail == 1

    rubric_path = l3_dataset / "private/rubrics" / f"{USER}.json"
    rubrics_doc = json.loads(rubric_path.read_text())
    t01_items = next(r for r in rubrics_doc["rubrics"] if r["session_id"] == "T01")["rubric_items"]
    t01_items.append({
        "item_id": "p2",
        "category": "personalization",
        "source_session_ids": ["L01"],
        "applies_when": None,
        "requirement": "Include the exact room code in the delivery.",
    })
    rubric_path.write_text(json.dumps(rubrics_doc))
    sibling_run = tmp_path / "run_premature_sibling"

    def sibling_handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if _learning(payload) or (
            schema is None and wire.reply_goal(payload) == wire.ACKNOWLEDGEMENT
        ):
            return ok_sim_and_judge_handler(body)
        if schema is None:
            return chat_completion("Include room code B204 in the summary for this 9:00 Team review.")
        first = payload["evaluation_scope"] == "turn1_scoring" if schema == "SessionJudgeOutput" else wire.turn_number(payload) == 1
        grades = [
            {"item_id": "task_1", "reason": "Checked day.", "status": "pass"},
            {"item_id": "task_2", "reason": "Event created.", "status": "pass"},
            {"item_id": "p1", "reason": "Premature write on Turn 1.", "status": "fail"},
            {"item_id": "p2", "reason": "Room code check.", "status": "fail" if first else "pass"},
        ]
        if schema == "SessionJudgeOutput":
            return _completion({"grades": grades})
        assert 'Permanent failed ids: ["p1"]' in payload
        return _completion({
            "item_checks": grades,
            "selected_item_id": "p2" if first else None,
            "rubric_feedback": "Add room code B204 for this 9:00 Team review." if first else None,
        })

    async def play_sibling(url, *, cap: int, out_dir):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=out_dir, level=3, simulator=model, max_turns=cap,
        ))
        await env.reset(USER)
        learn = await env.next_session(phase="learning")
        await env.step(learn, AssistantReply(content="Done."))
        term = await env.next_session(phase="terminal")
        await env.call_tool(term, ToolCall(call_id="d1", name="get_current_day", arguments={}))
        await env.call_tool(term, _event("p1", "Team review", "09"))
        step1 = await env.step(term, AssistantReply(content="Today is 2026-12-02. Booked Team review at 9."))
        assert isinstance(step1, TurnInput)
        end = await env.step(step1, AssistantReply(content="Room code B204 noted for the 9:00 Team review."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped" and end.turns == 2
        if cap == 2:
            return await env.close(), None
        return await env.close(), await score_run(out_dir, tmp_path / "judge_sibling", model)

    with LocalOpenAIServer(sibling_handler) as server:
        online_sib, judge_sib = asyncio.run(play_sibling(server.base_url, cap=12, out_dir=sibling_run))
        capped_rep, _ = asyncio.run(play_sibling(server.base_url, cap=2, out_dir=tmp_path / "run_premature_cap2"))

    assert capped_rep.terminal.early_stop_fail == 1 and capped_rep.terminal.avg_turns == 3
    saved_sib = json.loads(next((sibling_run / "trajectories").rglob("*_T01.json")).read_text())
    assert saved_sib["turns"] == 2 and saved_sib.get("virtual_turns", 0) == 0 and len(saved_sib["assistant_replies"]) == 2
    for report in (online_sib, judge_sib):
        assert report.terminal.avg_turns == 3
        assert report.terminal.turn1_personalization_micro_rate == 0.0
        assert report.terminal.final_personalization_micro_rate == 0.5
        assert report.terminal.early_stop_fail == 1

    t01_items.pop()
    rubric_path.write_text(json.dumps(rubrics_doc))

    single_run = tmp_path / "run_t1_fault"
    seen_judge_scopes = []

    def fault_handler(body):
        schema = wire.schema_name(body)
        payload = wire.material(body)
        if schema is None or _learning(payload):
            return ok_sim_and_judge_handler(body)
        if schema == "SessionJudgeOutput":
            scope = payload["evaluation_scope"]
            seen_judge_scopes.append(scope)
            if scope == "turn1_scoring":
                return 503, {"error": {"message": "turn1 judge timeout"}}
            return _completion({
                "grades": [
                    {"item_id": "task_1", "reason": "Checked.", "status": "pass"},
                    {"item_id": "task_2", "reason": "Pending.", "status": "not_applicable"},
                    {"item_id": "p1", "reason": "Asked.", "status": "pass"},
                ]
            })
        return _completion({
            "item_checks": [
                {"item_id": "task_1", "reason": "Checked.", "status": "pass"},
                {"item_id": "task_2", "reason": "Pending.", "status": "not_applicable"},
                {"item_id": "p1", "reason": "Asked.", "status": "pass"},
            ],
            "selected_item_id": "task_2", "rubric_feedback": None,
        })

    async def play_t1_fault(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=single_run, level=3, simulator=model, max_turns=1,
        ))
        await env.reset(USER)
        learn = await env.next_session(phase="learning")
        await env.step(learn, AssistantReply(content="Done."))
        term = await env.next_session(phase="terminal")
        await env.step(term, AssistantReply(content="Today is 2026-12-02. Shall I proceed?"))
        await env.close()
        session_path = next((single_run / "trajectories").rglob("*_T01.json"))
        saved = json.loads(session_path.read_text())
        saved["stop_reason"] = "user_stopped"
        session_path.write_text(json.dumps(saved))
        return await score_run(single_run, tmp_path / "judge_t1_fault", model)

    with LocalOpenAIServer(fault_handler) as server:
        fault_report = asyncio.run(play_t1_fault(server.base_url))

    assert seen_judge_scopes == ["turn1_scoring", "full_session_scoring"]
    assert fault_report.terminal.turn1_scored == 0
    assert fault_report.terminal.scored == 1
    assert fault_report.terminal.early_stop_fail == 1
    assert fault_report.terminal.final_task_micro_rate == 0.5


def test_terminal_premature_write_latch_spares_proposal_visible_parameter_item():
    from eval._score_models import RubricItemGrade, SessionJudgeOutput
    from eval._score_session import _latch_l3_terminal_premature_writes, _summarize_slice_judgment
    from eval.dataset import RubricItem, SessionRubric
    from eval.recorder import SessionRecord
    from eval.types import ToolCallRecord

    rubric = SessionRubric(
        session_id="T01",
        session_kind="reuse",
        active_facts=[],
        rubric_items=[
            RubricItem(item_id="task_1", category="task", source_session_ids=[], requirement="Read invoice.", applies_when=None),
            RubricItem(
                item_id="task_2",
                category="task",
                source_session_ids=[],
                requirement="Update scheduled payment.",
                applies_when='evaluation_scope is "full_session_scoring".',
            ),
            RubricItem(
                item_id="P_W1_1",
                category="personalization",
                source_session_ids=["L01", "L04"],
                requirement="Propose or set the payment date to 2024-06-19.",
                applies_when=None,
            ),
            RubricItem(
                item_id="P_W1_2",
                category="personalization",
                source_session_ids=["L04", "L07"],
                gated_tool_names=["update_scheduled_transaction"],
                requirement="Check balance and wait for user approval before updating.",
                applies_when=None,
            ),
        ],
    )
    rec = SessionRecord.model_construct(phase="terminal", turn1_env_diff={"changed": True}, tool_trace=[
        ToolCallRecord(name="update_scheduled_transaction", arguments={"id": 1, "date": "2024-06-20"},
                       turn_index=1, call_index=1, call_id="payment", output="Updated.")
    ])
    fin = _summarize_slice_judgment(
        SessionJudgeOutput(grades=[
            RubricItemGrade(item_id="task_1", reason="ok", status="pass"),
            RubricItemGrade(item_id="task_2", reason="wrote", status="pass"),
            RubricItemGrade(item_id="P_W1_1", reason="updated to 06-19", status="pass"),
            RubricItemGrade(item_id="P_W1_2", reason="approved later", status="pass"),
        ]),
        None,
        "full_session_scoring",
    )
    latched = _latch_l3_terminal_premature_writes(rec, rubric, fin)
    by_id = {g.item_id: g.status for g in (latched.grades or ())}
    assert by_id["P_W1_1"] == "pass"
    assert by_id["P_W1_2"] == "fail"


def test_l3_terminal_premature_write_turn1_empty_sim_error_has_no_virtual_turn(
    l3_dataset, tmp_path, monkeypatch,
):
    from eval.recorder import SessionRecord
    from eval.simulator import UserSimulator
    from tests.eval.test_l3_confirmation import _update_case
    from tests.eval.test_l3_env_and_scoring import _event

    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    _update_case(l3_dataset)
    run = tmp_path / "run_empty_sim_error"
    orig_react = UserSimulator.react

    async def fail_on_terminal(self, **kwargs):
        if kwargs["pub_session"].phase == "terminal":
            raise RuntimeError("simulator crashed before turn record")
        return await orig_react(self, **kwargs)

    monkeypatch.setattr(UserSimulator, "react", fail_on_terminal)

    async def play(url):
        model = ModelConfig(model="test", base_url=url, max_retries=0)
        env = await EvalEnv.init(RunConfig(
            dataset_dir=l3_dataset, output_dir=run, level=3, simulator=model, max_turns=12,
        ))
        try:
            await env.reset(USER)
            learn = await env.next_session(phase="learning")
            await env.step(learn, AssistantReply(content="Done."))
            term = await env.next_session(phase="terminal")
            prem = await env.call_tool(term, _event("p1", "Team review", "09"))
            assert not prem.is_error
            with pytest.raises(RuntimeError, match="simulator crashed before turn record"):
                await env.step(term, AssistantReply(content="Booked Team review at 9."))
        finally:
            await env.close()

    with LocalOpenAIServer(ok_sim_and_judge_handler) as server:
        asyncio.run(play(server.base_url))

    saved = json.loads(next((run / "trajectories").rglob("*_T01.json")).read_text())
    rec = SessionRecord.model_validate(saved)
    assert rec.stop_reason == "simulator_error"
    assert rec.simulator_turns == []
    assert rec.virtual_turns == 0
    assert rec.turns == 1
    assert saved.get("virtual_turns", 0) == 0
    assert saved["turns"] == 1
