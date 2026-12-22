"""Session context resolution and chronological event timeline construction for eval archives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from eval.dataset import PrivateUserCard, PublicSession, SessionRubric
from eval.recorder import IncompleteSessionRecord, SessionRecord, SimulatorTurnRecord
from eval.scoring import SessionScoreRecord
from eval.simulator import RubricCheckDecision
from eval.types import Message, ToolCallRecord

from .models import SessionTimeline, TimelineEvent, ViewerError
from .run_loader import LoadedRun


@dataclass(frozen=True)
class SessionContext:
    """Resolved eval archive, score record, dataset bindings, and method hooks for one session."""

    user_id: str
    session_id: str
    phase: str
    session_kind: str | None
    status: str
    max_turns: int
    stop_reason: str | None
    messages: list[Message]
    assistant_replies: list[Any]
    simulator_turns: list[SimulatorTurnRecord]
    tool_trace: list[ToolCallRecord]
    turn1_env_diff: dict[str, Any] | None
    final_env_diff: dict[str, Any] | None
    score: SessionScoreRecord | None
    pub_session: PublicSession | None
    user_card: PrivateUserCard | None
    rubric: SessionRubric | None
    tool_env: dict[str, Any] | None
    learning_record: dict[str, Any] | None
    is_last_learning_and_frozen: bool


def parse_rubric_decision(raw: Any) -> tuple[RubricCheckDecision | None, str | None]:
    """Validate persisted rubric_check strictly against RubricCheckDecision."""
    if raw is None:
        return None, "missing rubric_check payload"
    try:
        return RubricCheckDecision.model_validate(raw), None
    except ValidationError as exc:
        return None, f"invalid rubric_check payload: {exc.errors()[0]['msg']}"


def resolve_session_context(loaded: LoadedRun, user_id: str, session_id: str) -> SessionContext:
    plan_entry = loaded.manifest.plan.get(user_id)
    if plan_entry is None:
        raise ViewerError("user_not_found", f"User {user_id!r} not found in run plan.", status_code=404)
    planned = next((s for s in plan_entry.sessions if s.session_id == session_id), None)
    if planned is None:
        raise ViewerError("session_not_found", f"Session {session_id!r} not in user {user_id!r} plan.", status_code=404)

    key = (user_id, session_id)
    rec: SessionRecord | None = loaded.sessions.get(key)
    inc: IncompleteSessionRecord | None = loaded.incomplete_sessions.get(key)
    score = loaded.scores.get(key)

    pub_session: PublicSession | None = None
    user_card: PrivateUserCard | None = None
    rubric: SessionRubric | None = None
    tool_env: dict[str, Any] | None = None
    if loaded.dataset is not None and user_id in loaded.dataset.bundles:
        bundle = loaded.dataset.bundles[user_id]
        pub_session = next((s for s in bundle.public.all_sessions() if s.session_id == session_id), None)
        user_card = bundle.user_cards.get(session_id)
        rubric = bundle.rubrics.get(session_id)
        raw_env = bundle.tool_envs.get(session_id)
        tool_env = raw_env.model_dump(mode="json") if raw_env is not None else None

    traj = loaded.method_trajectories.get(user_id) or {}
    learn_records = traj.get("learning_records") or []
    learning_record = next((r for r in learn_records if isinstance(r, dict) and r.get("session_id") == session_id), None)
    is_last_learning = bool(plan_entry.learning_session_ids and plan_entry.learning_session_ids[-1] == session_id)
    is_frozen = bool(traj.get("frozen")) and is_last_learning

    if rec is not None:
        return SessionContext(
            user_id=user_id,
            session_id=session_id,
            phase=rec.phase,
            session_kind=rec.session_kind,
            status="completed",
            max_turns=rec.max_turns,
            stop_reason=rec.stop_reason,
            messages=list(rec.messages),
            assistant_replies=list(rec.assistant_replies),
            simulator_turns=list(rec.simulator_turns),
            tool_trace=sorted(rec.tool_trace, key=lambda t: (t.turn_index, t.call_index)),
            turn1_env_diff=rec.turn1_env_diff,
            final_env_diff=rec.final_env_diff,
            score=score,
            pub_session=pub_session,
            user_card=user_card,
            rubric=rubric,
            tool_env=tool_env,
            learning_record=learning_record,
            is_last_learning_and_frozen=is_frozen,
        )
    if inc is not None:
        return SessionContext(
            user_id=user_id,
            session_id=session_id,
            phase=inc.phase,
            session_kind=inc.session_kind or planned.session_kind,
            status="incomplete",
            max_turns=loaded.manifest.max_turns,
            stop_reason=inc.status,
            messages=list(inc.messages),
            assistant_replies=list(inc.assistant_replies),
            simulator_turns=list(inc.simulator_turns),
            tool_trace=sorted(inc.tool_trace, key=lambda t: (t.turn_index, t.call_index)),
            turn1_env_diff=inc.turn1_env_diff,
            final_env_diff=inc.final_env_diff,
            score=score,
            pub_session=pub_session,
            user_card=user_card,
            rubric=rubric,
            tool_env=tool_env,
            learning_record=learning_record,
            is_last_learning_and_frozen=False,
        )
    opening = (
        [Message(message_id=f"{session_id}:u0", role="user", content=pub_session.initial_prompt)]
        if pub_session is not None
        else []
    )
    return SessionContext(
        user_id=user_id,
        session_id=session_id,
        phase=planned.phase,
        session_kind=planned.session_kind,
        status="unexecuted",
        max_turns=loaded.manifest.max_turns,
        stop_reason=None,
        messages=opening,
        assistant_replies=[],
        simulator_turns=[],
        tool_trace=[],
        turn1_env_diff=None,
        final_env_diff=None,
        score=score,
        pub_session=pub_session,
        user_card=user_card,
        rubric=rubric,
        tool_env=tool_env,
        learning_record=None,
        is_last_learning_and_frozen=False,
    )


def _summarize_check(st: SimulatorTurnRecord) -> tuple[str, str]:
    decision, err = parse_rubric_decision(st.rubric_check)
    if decision is None:
        return "warn", f"Turn {st.turn} 模拟器检查无效或缺失（{err}）"
    failed = sum(1 for item in decision.item_checks if item.status == "fail")
    if decision.can_stop:
        return "pass", f"Turn {st.turn} 全部适用项通过（{len(decision.item_checks)} 项）"
    if failed == 0 and decision.misused_withdrawn_facts:
        return "fail", f"Turn {st.turn} 误用已撤回事实"
    return "fail", f"Turn {st.turn} · {failed}/{len(decision.item_checks)} 项未通过"


def _learn_event_status_and_summary(record: dict[str, Any]) -> tuple[str, str]:
    rec_status = record.get("status")
    usable = record.get("usable")
    published = record.get("published")
    if rec_status in {"failed", "cancelled"} or usable is False:
        err = record.get("error") or "学习失败"
        return "fail", f"学习失败（{err}）"
    if rec_status == "completed_with_errors":
        return "warn", "学习部分失败，保留已验证状态"
    if published is True:
        return "pass", "已发布新版个人技能快照"
    return "neutral", "学习完成，技能库未变更"


def build_events(ctx: SessionContext) -> list[TimelineEvent]:
    events: list[TimelineEvent] = []

    def add(
        kind: str,
        turn: int,
        title: str,
        summary: str,
        actor: str,
        status: str = "neutral",
        call_id: str | None = None,
        ref_id: str | None = None,
    ) -> None:
        events.append(
            TimelineEvent(
                index=len(events),
                kind=kind,
                turn=turn,
                title=title,
                summary=summary,
                actor=actor,
                status=status,
                call_id=call_id,
                ref_id=ref_id,
            )
        )

    open_summary = ctx.messages[0].content[:90] if ctx.messages else "该场次尚未执行"
    add("session_open", 0, "开启会话 · 公开首问", open_summary, "user")

    tools_by_turn: dict[int, list[ToolCallRecord]] = {}
    for tc in ctx.tool_trace:
        tools_by_turn.setdefault(tc.turn_index, []).append(tc)
    replies_by_turn = {r.turn: r for r in ctx.assistant_replies}
    sim_by_turn = {s.turn: s for s in ctx.simulator_turns}

    max_turn = max([0, *tools_by_turn.keys(), *replies_by_turn.keys(), *sim_by_turn.keys()])
    for turn in range(1, max_turn + 1):
        for tc in tools_by_turn.get(turn, ()):
            add(
                "tool_call",
                turn,
                f"Turn {turn} · 调用工具 {tc.name}",
                "返回错误" if tc.is_error else "调用成功",
                "pa",
                status="fail" if tc.is_error else "pass",
                call_id=tc.call_id,
                ref_id=f"{tc.turn_index}:{tc.call_index}",
            )
        reply = replies_by_turn.get(turn)
        if reply is not None:
            is_ok = reply.status == "completed"
            add(
                "assistant_reply",
                turn,
                f"Turn {turn} · PA 回复",
                (reply.content or "")[:90] if is_ok else (reply.error or "PA 调用失败"),
                "pa",
                status="neutral" if is_ok else "fail",
            )
        sim = sim_by_turn.get(turn)
        if sim is not None:
            chk_status, chk_summary = _summarize_check(sim)
            add("rubric_check", turn, f"Turn {turn} · Rubric Check", chk_summary, "evaluator", status=chk_status)
            msg_idx = 2 * turn
            has_followup = msg_idx < len(ctx.messages) and ctx.messages[msg_idx].role == "user"
            if has_followup:
                add(
                    "user_reply",
                    turn,
                    f"Turn {turn} · 环境批准" if sim.approval is not None else f"Turn {turn} · 模拟用户回复",
                    ctx.messages[msg_idx].content[:90],
                    "user",
                )

    if ctx.status in {"completed", "incomplete"}:
        end_status = "pass" if (ctx.score and ctx.score.outcome == "passed") else (
            "warn" if ctx.status == "incomplete" else "neutral"
        )
        add(
            "session_end",
            max_turn,
            "会话结束与结算",
            f"stop_reason={ctx.stop_reason or 'unknown'}",
            "system",
            status=end_status,
        )

    if ctx.phase == "learning" and ctx.learning_record is not None:
        learn_status, learn_summary = _learn_event_status_and_summary(ctx.learning_record)
        add("post_session_learn", max_turn, "学习结算与状态更新", learn_summary, "pa", status=learn_status)
    if ctx.is_last_learning_and_frozen:
        add("freeze", max_turn, "冻结个人状态", "进入终测阶段前固定快照", "pa", status="neutral")
    return events


def build_session_timeline(
    loaded: LoadedRun,
    user_id: str,
    session_id: str,
    *,
    run_id: str,
) -> SessionTimeline:
    ctx = resolve_session_context(loaded, user_id, session_id)
    return SessionTimeline(
        run_id=run_id,
        user_id=user_id,
        session_id=session_id,
        phase=ctx.phase,
        session_kind=ctx.session_kind,
        level=loaded.manifest.level,
        status=ctx.status,
        stop_reason=ctx.stop_reason,
        outcome=ctx.score.outcome if ctx.score is not None else None,
        dataset_bound=loaded.dataset is not None,
        dataset_source_path=str(loaded.dataset.path) if loaded.dataset is not None else None,
        dataset_warning=loaded.dataset_warning,
        events=build_events(ctx),
    )
