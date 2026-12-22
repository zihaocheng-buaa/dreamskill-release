"""Run one zero-history NoSkill session and record the observed sandbox changes."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from benchmark.l3_synthesis.blueprint.env import validate_clean_user_text
from eval._simulator_helpers import (
    requires_full_session_resolution,
    terminal_suppressed_gate_turns,
)
from eval._tool_session import ToolSession
from eval.dataset import PrivateUserCard, PublicSession, SessionRubric
from eval.recorder import AssistantReplyRecord, SessionRecord, SimulatorTurnRecord
from eval.simulator import SimulatorStepOutcome, UserSimulator
from eval.tools import AgentDojoEnvSpec, ToolEnvSpec, VitaBenchEnvSpec
from eval.types import (
    EvalTurnError,
    Message,
    ModelConfig,
    StopReason,
    TokenUsage,
    TurnInput,
)
from examples.noskill import NoSkillAgent
from .b4_support import _preference_entity_signature, restored_turn1_writes

L3_DEFAULT_MAX_TURNS = 12
L3_MAX_TOOL_CALLS_PER_TURN = 20


def _strip_read_side_effects(snap: Any) -> Any:
    if isinstance(snap, dict):
        return {
            k: _strip_read_side_effects(v)
            for k, v in snap.items()
            if k not in {"web_requests", "read"}
        }
    if isinstance(snap, list):
        return [_strip_read_side_effects(x) for x in snap]
    return snap


def parse_env_spec(raw_spec: dict[str, Any]) -> ToolEnvSpec:
    if raw_spec["backend"] == "agentdojo":
        return AgentDojoEnvSpec.model_validate(raw_spec)
    return VitaBenchEnvSpec.model_validate(raw_spec)


def check_simulator_texts(rec: SessionRecord, row: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    pub_sid = row["public_session_id"]
    violations: list[str] = []
    param_keys = spec["all_persona_param_keys"]
    rubric_ids = [it["item_id"] for it in row["rubric"]["rubric_items"]]
    exempt = row["public"]["initial_prompt"]
    for st_rec in rec.simulator_turns:
        rc = st_rec.rubric_check
        if isinstance(rc, dict) and isinstance(rc.get("rubric_feedback"), str):
            try:
                validate_clean_user_text(
                    rc["rubric_feedback"], tool_names=spec["all_persona_tool_names"],
                    param_keys=param_keys, rubric_ids=rubric_ids, exempt_text=exempt,
                    label=f"{pub_sid}.turn{st_rec.turn}.rubric_feedback", forbid_standing_rules=True,
                )
            except ValueError as exc:
                violations.append(str(exc))
    for msg in rec.messages[2:]:
        if msg.role != "user":
            continue
        try:
            validate_clean_user_text(
                msg.content, tool_names=spec["all_persona_tool_names"],
                param_keys=param_keys, rubric_ids=rubric_ids, exempt_text=exempt,
                label=f"{pub_sid}.{msg.message_id}", forbid_standing_rules=True,
            )
        except ValueError as exc:
            violations.append(str(exc))
    return violations


async def play_one_session(
    compiled_row: dict[str, Any],
    *,
    user_id: str,
    agent_config: ModelConfig,
    simulator_config: ModelConfig,
    active_slots: Sequence[dict[str, Any]] = (),
    gated_tools: frozenset[str] = frozenset(),
    max_turns: int = L3_DEFAULT_MAX_TURNS,
    max_tool_calls_per_turn: int = L3_MAX_TOOL_CALLS_PER_TURN,
) -> tuple[SessionRecord, dict[str, Any]]:
    pub = PublicSession.model_validate(compiled_row["public"])
    card = PrivateUserCard.model_validate(compiled_row["user_card"])
    rubric = SessionRubric.model_validate(compiled_row["rubric"])
    env_spec = parse_env_spec(compiled_row["tool_env"]["env_spec"])

    tool_session = ToolSession(pub, env_spec)
    messages: list[Message] = [Message(message_id=f"{pub.session_id}:u0", role="user", content=pub.initial_prompt)]
    assistant_replies: list[AssistantReplyRecord] = []
    sim_turns: list[SimulatorTurnRecord] = []
    prior_passed: tuple[str, ...] = ()
    stop_reason: StopReason = "max_turns_reached"
    turns_completed = 0
    system_usage = TokenUsage()
    simulator_usage = TokenUsage()
    secrets: tuple[str, ...] = ()
    mutated_turn_tools: list[list[Any]] = []

    gated_write_calls = []
    pending_approval_turns = []
    pending_tasks = {item.item_id for item in rubric.rubric_items
                     if item.category == "task" and requires_full_session_resolution(item)}
    restored_turns = []
    simulator = UserSimulator(simulator_config, level=3)
    try:
        async with NoSkillAgent(agent_config, include_prior_sessions=False) as agent:
            api_secret = getattr(agent, "_api_key", "")
            secrets = (api_secret,) if isinstance(api_secret, str) and api_secret else ()
            agent.reset_user(user_id)

            for turn_idx in range(1, max_turns + 1):
                turn_input = TurnInput(
                    user_id=user_id,
                    session_id=pub.session_id,
                    phase=pub.phase,
                    turn=turn_idx,
                    max_turns=max_turns,
                    messages=tuple(messages),
                    tools=tuple(pub.tools),
                )

                async def _call_tool(tc, current_turn: int = turn_idx):
                    if tool_session.turn_calls >= max_tool_calls_per_turn:
                        raise EvalTurnError(f"max_tool_calls_per_turn ({max_tool_calls_per_turn}) exceeded")
                    before_clean = _strip_read_side_effects(deepcopy(tool_session.backend.snapshot()))
                    out = tool_session.call(current_turn, tc)
                    if not out.is_error:
                        after_clean = _strip_read_side_effects(tool_session.backend.snapshot())
                        if after_clean != before_clean:
                            mutated_turn_tools.append([current_turn, tc.name])
                            if tc.name in gated_tools:
                                if tc.name == "update_scheduled_transaction":
                                    payment_id = tc.arguments["id"]
                                    original = tool_session.initial_snapshot["bank_account"]["scheduled_transactions"]
                                    updated = after_clean["bank_account"]["scheduled_transactions"]
                                    if next(tx for tx in updated if tx["id"] == payment_id) == next(
                                        (tx for tx in original if tx["id"] == payment_id), None
                                    ):
                                        return out
                                gated_write_calls.append([current_turn, tc.name])
                    return out

                reply = await agent.respond(
                    turn_input,
                    call_tool=_call_tool if pub.tools else None,
                    max_tool_calls=max_tool_calls_per_turn,
                )
                tool_session.finish_turn(turn_idx)
                if turn_idx > 1 and gated_tools and restored_turn1_writes(tool_session, gated_tools):
                    restored_turns.append(turn_idx)
                rec_usage = reply.usage if reply.usage is not None else TokenUsage.unknown(calls=1)
                system_usage = system_usage + rec_usage
                redacted_err = reply.error
                if redacted_err is not None:
                    for sec in secrets:
                        redacted_err = redacted_err.replace(sec, "[REDACTED]")
                assistant_replies.append(
                    AssistantReplyRecord(
                        turn=turn_idx,
                        status=reply.status,
                        content=reply.content,
                        error=redacted_err,
                        usage=rec_usage,
                        metadata=deepcopy(reply.metadata),
                    )
                )
                if reply.status == "failed" or reply.content is None:
                    stop_reason = "system_error"
                    break

                turns_completed = turn_idx
                messages.append(Message(message_id=f"{pub.session_id}:a{turn_idx - 1}", role="assistant", content=reply.content))
                interrupted: SimulatorStepOutcome | None = None

                def _on_interrupted(partial: SimulatorStepOutcome) -> None:
                    nonlocal interrupted
                    interrupted = partial

                try:
                    outcome = await simulator.react(
                        pub_session=pub,
                        card=card,
                        rubric=rubric,
                        messages=list(messages),
                        turn_index=turn_idx,
                        max_turns=max_turns,
                        prior_passed_item_ids=prior_passed,
                        on_interrupted=_on_interrupted,
                        tool_trace=tool_session.redacted_trace(secrets),
                        env_diff=tool_session.redacted_final_diff(secrets),
                        approval_history=[turn.approval for turn in sim_turns if turn.approval is not None],
                    )
                except Exception:
                    if interrupted is not None:
                        sim_turns.append(interrupted.turn_record)
                        simulator_usage = simulator_usage + interrupted.usage
                    stop_reason = "simulator_error"
                    break

                sim_turns.append(outcome.turn_record)
                simulator_usage = simulator_usage + outcome.usage
                if outcome.turn_record.rubric_check is not None:
                    check = outcome.turn_record.rubric_check
                    statuses = {c["item_id"]: c["status"] for c in check["item_checks"]}
                    selected = check["selected_item_id"]
                    if (selected in pending_tasks and statuses[selected] == "not_applicable"
                            and "fail" not in statuses.values() and not check.get("misused_withdrawn_facts")):
                        pending_approval_turns.append(turn_idx)
                    prior_passed = tuple(
                        chk["item_id"]
                        for chk in outcome.turn_record.rubric_check["item_checks"]
                        if chk["status"] == "pass"
                    )
                if outcome.followup_message is not None:
                    messages.append(outcome.followup_message)
                if outcome.stop_reason is not None:
                    stop_reason = outcome.stop_reason
                    break
    finally:
        await simulator.aclose()

    redacted_trace = tool_session.redacted_trace(secrets)
    virtual_turns = terminal_suppressed_gate_turns(
        level=3,
        phase=pub.phase,
        rubric=rubric,
        tool_trace=redacted_trace,
        completed_turns=turns_completed,
        max_turns=max_turns,
        simulator_turns=sim_turns,
    )
    record = SessionRecord(
        user_id=user_id,
        session_id=pub.session_id,
        phase=pub.phase,
        session_kind=rubric.session_kind,
        max_turns=max_turns,
        turns=turns_completed + virtual_turns,
        virtual_turns=virtual_turns,
        stop_reason=stop_reason,
        messages=messages,
        assistant_replies=assistant_replies,
        simulator_turns=sim_turns,
        system_usage=system_usage,
        simulator_usage=simulator_usage,
        **tool_session.archive(secrets),
    )
    entities = {
        slot["dimension_id"]: _preference_entity_signature(
            slot, record.tool_trace, tool_session.initial_snapshot, tool_session.final_snapshot,
        ) for slot in active_slots
    }
    return record, dict(
        preference_entities={k: list(v) if v is not None else None for k, v in entities.items()},
        gated_write_calls=gated_write_calls,
        pending_approval_turns=pending_approval_turns,
        restored_turns=restored_turns,
        mutated_turn_tools=mutated_turn_tools,
    )
