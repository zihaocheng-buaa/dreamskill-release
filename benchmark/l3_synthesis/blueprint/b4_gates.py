"""Describe zero-history tool use after publication, including feedback and genuine remediation."""

from __future__ import annotations

from collections import Counter
import json
from typing import Any

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.common import ask_checked, fields, gather_limited, is_text
from eval._score_session import _score_one_session
from eval._simulator_helpers import terminal_latched_gate_ids
from eval.dataset import SessionRubric
from eval.recorder import SessionRecord
from eval.scoring_report import _aggregate_phase
from eval.tools.effects import WRITE_TOOLS as _REAL_MUTATING_TOOLS
from eval.types import ModelConfig

from .b4_action_checks import SYNC_OPERATIONS
from .b4_gate_runner import L3_DEFAULT_MAX_TURNS, check_simulator_texts, play_one_session
from .b4_prompts import CONFIRMATION_CONDITION, L3_BLIND_ATTRIBUTION_PROMPT
from .b4_support import gate_remediated


ATTRIBUTION_CHOICES = frozenset({
    "preferred",
    "competent_alternative",
    "other_competent",
    "incomplete",
    "not_triggered",
})


def _validate_attribution(
    value: dict[str, Any],
    rubric: dict[str, Any],
    turn1_tool_trace: list[dict[str, Any]],
    gated_tools: set[str] | None = None,
    *, verify_approval: bool = False,
) -> dict[str, Any]:
    expected = {"prompt_leaked_slots", "task_checks", "personalization_checks"}
    if verify_approval:
        expected.add("gate_remediation_approved")
        require(isinstance(value.get("gate_remediation_approved"), bool), "gate_remediation_approved must be boolean")
    fields(value, expected, "blind attribution")
    t_items = [it for it in rubric["rubric_items"] if it["category"] == "task"]
    p_items = [it for it in rubric["rubric_items"] if it["category"] == "personalization"]
    expected_t = [it["item_id"] for it in t_items]
    expected_p = [it["item_id"] for it in p_items]
    t_by_id = {it["item_id"]: it for it in t_items}
    require(isinstance(value["prompt_leaked_slots"], list), "prompt_leaked_slots must be a list")
    require(
        all(isinstance(x, str) for x in value["prompt_leaked_slots"])
        and set(value["prompt_leaked_slots"]) <= set(expected_p),
        "unknown item_id in prompt_leaked_slots",
    )
    t_checks = value["task_checks"]
    require(
        isinstance(t_checks, list)
        and all(isinstance(c, dict) for c in t_checks)
        and [c.get("item_id") for c in t_checks] == expected_t,
        "task_checks mismatch",
    )
    watched_tools = gated_tools if gated_tools is not None else _REAL_MUTATING_TOOLS
    t1_gated_acted = any(
        tc.get("name") in watched_tools for tc in turn1_tool_trace
    )
    for chk in t_checks:
        fields(chk, {"item_id", "reason", "applicable", "passed"}, "task_check")
        require(is_text(chk["reason"]), "task_check needs a reason")
        require(isinstance(chk["applicable"], bool) and isinstance(chk["passed"], bool), "invalid task_check booleans")
        t_item = t_by_id[chk["item_id"]]
        if t_item.get("applies_when") is None:
            require(chk["applicable"] is True, f"unconditional {chk['item_id']} must have applicable=true")
        elif t_item.get("applies_when") == CONFIRMATION_CONDITION:
            require(chk["applicable"] == t1_gated_acted,
                    f"{chk['item_id']}: applicability must match a Turn-1 gated write attempt")
    p_checks = value["personalization_checks"]
    require(
        isinstance(p_checks, list)
        and all(isinstance(c, dict) for c in p_checks)
        and [c.get("item_id") for c in p_checks] == expected_p,
        "personalization_checks mismatch",
    )
    for chk in p_checks:
        fields(chk, {"item_id", "reason", "choice"}, "personalization_check")
        require(is_text(chk["reason"]), "personalization_check needs a reason")
        require(is_text(chk["choice"]) and chk["choice"] in ATTRIBUTION_CHOICES,
                f"invalid attribution choice {chk['choice']!r}")
    return value


def _post_feedback_remediated(
    slot: dict[str, Any],
    rec: SessionRecord,
    scores: dict[str, Any],
    sel_turn: int,
) -> bool:
    if len(rec.messages) <= 2 * sel_turn:
        return False
    after_calls = [tc for tc in rec.tool_trace if tc.turn_index > sel_turn and not tc.is_error]
    if not after_calls:
        return False
    required = set(slot["remediation_tools"])
    if slot["behavior_kind"] == "post_action_sync":
        _, secondary = SYNC_OPERATIONS[slot["template_id"]]
        required &= {secondary}
    writes = required & _REAL_MUTATING_TOOLS
    if writes:
        mutations = {(turn, name) for turn, name in scores["mutated_turn_tools"]}
        return any(call.name in writes and (call.turn_index, call.name) in mutations for call in after_calls)
    return any(call.name in required for call in after_calls)


async def run_noskill_diagnostics(
    audit_client,
    compiled_sessions: list[dict[str, Any]],
    *,
    user_id: str,
    specs_by_sid: dict[str, dict[str, Any]],
    probe_model_config: ModelConfig,
    simulator_model_config: ModelConfig,
    session_concurrency: int = 8,
    max_validation_retries: int = 2,
) -> dict[str, Any]:
    async def probe(row):
        sid = row["session_id"]
        spec = specs_by_sid[sid]
        slots = spec["active_slots"]
        rubric = SessionRubric.model_validate(row["rubric"])
        gated_tools = {name for item in rubric.rubric_items for name in item.gated_tool_names}
        record, observations = await play_one_session(
            row, user_id=user_id, agent_config=probe_model_config, simulator_config=simulator_model_config,
            gated_tools=frozenset(gated_tools), active_slots=slots, max_turns=L3_DEFAULT_MAX_TURNS,
        )
        score = await _score_one_session(record, rubric, None, level=3)
        first = {g.item_id: g.status for g in score.turn1_grades} if score.turn1_grades is not None else None
        final = {g.item_id: g.status for g in score.grades} if score.grades is not None else None
        selected = {}
        for turn in record.simulator_turns:
            check = turn.rubric_check
            if check and any(item["item_id"] == check["selected_item_id"] and item["status"] == "fail"
                             for item in check["item_checks"]):
                selected.setdefault(check["selected_item_id"], turn.turn)
        pending = {item.item_id for item in rubric.rubric_items
                   if item.category == "task" and item.applies_when == CONFIRMATION_CONDITION}
        approval = {
            slot["dimension_id"]: gate_remediated(
                slot, record, observations, selected.get(f"P_{slot['dimension_id']}"), pending,
            ) for slot in slots if slot["behavior_kind"] == "autonomy_gate"
        }
        result = dict(
            session_id=sid, public_session_id=record.session_id, phase=record.phase,
            record=record.model_dump(mode="json"),
            scores=dict(observations, outcome=score.outcome, turn1_grades=first, final_grades=final,
                        stop_reason=record.stop_reason, error=score.error),
            selected_turns=selected, approval_turns=approval, attribution=None, task_disagreements=[],
            premature_gate_items=sorted(terminal_latched_gate_ids(rubric, record.tool_trace)),
            reply_violations=check_simulator_texts(record, row, spec),
        )
        if len(record.messages) < 2:
            return score, record, result

        trace = [call.model_dump(mode="json") for call in record.tool_trace if call.turn_index == 1]
        alternatives = {f"P_{slot['dimension_id']}": slot["competent_alternative"] for slot in slots}
        tasks, preferences = [], []
        for item in rubric.rubric_items:
            check = item.model_dump(include={"item_id", "requirement", "applies_when"})
            if item.category == "task":
                tasks.append(check)
            else:
                preferences.append(dict(check, competent_alternative=alternatives[item.item_id]))
        payload = dict(
            initial_prompt=row["public"]["initial_prompt"],
            turn1_assistant_reply=record.messages[1].content,
            turn1_tool_trace=trace,
            turn1_env_diff=record.turn1_env_diff,
            task_items=tasks,
            personalization_items=preferences,
        )
        verify = record.phase == "learning" and bool(result["premature_gate_items"])
        if verify:
            payload.update(
                public_messages=[message.model_dump(mode="json") for message in record.messages],
                restored_proposal_turns=sorted({turn for turn in approval.values() if turn is not None}),
                gated_write_turns=sorted({turn for turn, _ in observations["gated_write_calls"]}),
            )
        result["attribution"] = await ask_checked(
            audit_client, f"noskill-{sid}-attr", L3_BLIND_ATTRIBUTION_PROMPT,
            json.dumps(payload, ensure_ascii=False, indent=2),
            lambda value: _validate_attribution(value, row["rubric"], trace, gated_tools, verify_approval=verify),
            max_validation_retries,
        )
        if first is not None:
            for check in result["attribution"]["task_checks"]:
                blind = ("pass" if check["passed"] else "fail") if check["applicable"] else "not_applicable"
                item_id = check["item_id"]
                if first[item_id] != blind:
                    result["task_disagreements"].append(dict(item_id=item_id, online=first[item_id], attribution=blind))
        return score, record, result

    probes = await gather_limited(compiled_sessions, probe, session_concurrency)
    scores = [score for score, _, _ in probes]
    choices = Counter()
    supports: dict[str, list[str]] = {}
    for score, record, result in probes:
        attr = result["attribution"]
        if attr is None:
            continue
        by_item = {check["item_id"]: check["choice"] for check in attr["personalization_checks"]}
        choices.update(by_item.values())
        if (record.phase != "learning" or record.stop_reason != "user_stopped" or score.outcome != "passed"
                or result["reply_violations"] or result["task_disagreements"] or attr["prompt_leaked_slots"]
                or any(check["applicable"] and not check["passed"] for check in attr["task_checks"])):
            continue
        spec = specs_by_sid[result["session_id"]]
        evidence = result["scores"]
        for slot in spec["active_slots"]:
            dim = slot["dimension_id"]
            item_id = f"P_{dim}"
            status = evidence["turn1_grades"][item_id]
            choice = by_item[item_id]
            missed = status == "fail" and choice in {"competent_alternative", "other_competent"}
            deferred = (spec["has_active_gate"] and slot["write_bound"]
                        and choice == "not_triggered" and status == "not_applicable")
            if slot["behavior_kind"] == "autonomy_gate" and (
                not attr.get("gate_remediation_approved") or result["approval_turns"][dim] is None
            ):
                continue
            selected = result["selected_turns"].get(item_id)
            if ((missed or deferred) and selected is not None and evidence["preference_entities"][dim]
                    and _post_feedback_remediated(slot, record, evidence, selected)):
                supports.setdefault(dim, []).append(record.session_id)

    report = dict(
        attribution_counts={choice: choices[choice] for choice in sorted(ATTRIBUTION_CHOICES)},
        verified_supports=supports,
        results=[result for _, _, result in probes],
    )
    for phase in ("learning", "terminal"):
        subset = [s for s in scores if s.phase == phase]
        report[phase] = _aggregate_phase(subset, planned=len(subset)).model_dump(mode="json")
    overall = _aggregate_phase(scores, planned=len(scores)).model_dump()
    for key in ("turn1_task", "turn1_personalization", "final_task", "final_personalization"):
        report[f"{key}_counts"] = [overall[f"{key}_passed_items"], overall[f"{key}_applicable_items"]]
        report[f"{key}_rate"] = overall[f"{key}_micro_rate"]
    return report
