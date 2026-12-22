"""Strictly role-isolated three-pane projection at any timeline event cursor."""

from __future__ import annotations

from typing import Any

from eval.recorder import RUN_FORMAT_V4, SimulatorTurnRecord
from eval.simulator import _reply_generation_payload, _rubric_check_payload

from .models import (
    ConversationMessageView,
    ConversationRubricCapsule,
    ConversationToolCapsule,
    EssentialRubricItem,
    PAWorkspaceView,
    PrivateMaterialsShell,
    ReplyGenerationPanelView,
    RubricCheckPanelView,
    RubricItemCheckView,
    ScoringPanelView,
    ScoringSliceView,
    SessionCursorState,
    TimelineEvent,
    ToolSpecView,
    UserWorkspaceView,
    ViewerError,
    WithdrawnFactView,
)
from .paths import PathGuard
from .run_loader import (
    LoadedRun,
    read_dreamskill_snapshot,
    read_method_learning_update,
    read_method_turn_artifact,
    resolve_user_state_dir,
)
from .timeline import (
    SessionContext,
    build_events,
    build_session_timeline,
    parse_rubric_decision,
    resolve_session_context,
)

__all__ = ["build_session_timeline", "project_session_state"]


def _visible_message_count(ctx: SessionContext, events: list[TimelineEvent], cursor: int) -> int:
    if not ctx.messages:
        return 0
    count = 1
    for ev in events[: cursor + 1]:
        if ev.kind == "assistant_reply":
            target = 2 * ev.turn
            if target <= len(ctx.messages):
                count = max(count, target)
        elif ev.kind == "user_reply":
            target = 2 * ev.turn + 1
            if target <= len(ctx.messages):
                count = max(count, target)
    return min(count, len(ctx.messages))


def _build_rubric_capsule(ev: TimelineEvent, sim: SimulatorTurnRecord, is_current: bool) -> ConversationRubricCapsule:
    decision, err = parse_rubric_decision(sim.rubric_check)
    if decision is None:
        return ConversationRubricCapsule(
            event_index=ev.index,
            turn=ev.turn,
            status="error",
            error=sim.error or err or "simulator check failed",
            is_current=is_current,
        )
    passed = sum(1 for c in decision.item_checks if c.status == "pass")
    failed = sum(1 for c in decision.item_checks if c.status == "fail")
    na = sum(1 for c in decision.item_checks if c.status == "not_applicable")
    return ConversationRubricCapsule(
        event_index=ev.index,
        turn=ev.turn,
        status="pass" if decision.can_stop else "fail",
        passed_count=passed,
        failed_count=failed,
        na_count=na,
        total_count=len(decision.item_checks),
        selected_item_id=decision.selected_item_id,
        rubric_feedback=decision.rubric_feedback,
        misused_withdrawn_facts=list(decision.misused_withdrawn_facts),
        is_current=is_current,
    )


def _prior_passed_ids(ctx: SessionContext, turn: int) -> list[str]:
    prev = next((s for s in ctx.simulator_turns if s.turn == turn - 1), None)
    if prev is None:
        return []
    decision, _ = parse_rubric_decision(prev.rubric_check)
    if decision is None:
        return []
    return [c.item_id for c in decision.item_checks if c.status == "pass"]


def _build_scoring_panel(loaded: LoadedRun, ctx: SessionContext, reached_end: bool) -> ScoringPanelView:
    judge_cfg = loaded.report.judge_config if loaded.report is not None else loaded.manifest.judge_config
    judge_mode = "independent_judge" if judge_cfg is not None else ("online_checks" if ctx.score else "unscored")
    if not reached_end:
        return ScoringPanelView(
            available=False,
            judge_mode=judge_mode,
            note="当前时间游标尚未到达会话结束，最终评分已随游标隐藏。",
        )
    if ctx.score is None:
        return ScoringPanelView(
            available=False,
            judge_mode="unscored",
            note="本运行尚未生成 report/scores 记录或该场次未参与计分。",
        )
    sc = ctx.score
    items_by_id = {item.item_id: item for item in sc.rubric_items}

    def _to_grades(raw_grades) -> list[RubricItemCheckView]:
        if not raw_grades:
            return []
        return [
            RubricItemCheckView(
                item_id=g.item_id,
                category=items_by_id[g.item_id].category if g.item_id in items_by_id else None,
                requirement=items_by_id[g.item_id].requirement if g.item_id in items_by_id else None,
                mode=items_by_id[g.item_id].mode if g.item_id in items_by_id else None,
                applies_when=items_by_id[g.item_id].applies_when if g.item_id in items_by_id else None,
                status=g.status,
                reason=g.reason,
            )
            for g in raw_grades
        ]

    turn1 = ScoringSliceView(
        slice_name="turn1",
        status=sc.turn1_score_status,
        passed_items=sc.turn1_passed_items,
        applicable_items=sc.turn1_applicable_items,
        all_passed=sc.turn1_all_passed,
        grades=_to_grades(sc.turn1_grades),
        unscorable_reason=sc.turn1_unscorable_reason,
        error=sc.turn1_error,
    )
    full_grades = _to_grades(sc.grades)
    fin_app = sum(1 for g in full_grades if g.status in {"pass", "fail"})
    fin_pass = sum(1 for g in full_grades if g.status == "pass")
    if sc.final_score_status == "scored" and fin_app > 0:
        full_passed: int | None = fin_pass
        full_applicable: int | None = fin_app
        if sc.outcome == "passed":
            full_all_passed: bool | None = True
        elif sc.outcome in {"early_stop_fail", "max_turns_fail"}:
            full_all_passed = False
        else:
            full_all_passed = fin_pass == fin_app
    else:
        full_passed = None
        full_applicable = None
        full_all_passed = None

    full = ScoringSliceView(
        slice_name="full_session",
        status=sc.final_score_status,
        passed_items=full_passed,
        applicable_items=full_applicable,
        all_passed=full_all_passed,
        grades=full_grades,
        unscorable_reason=sc.final_unscorable_reason,
        error=sc.final_error,
    )
    note = (
        f"独立 Judge 评分（model={judge_cfg.model}）"
        if judge_cfg is not None
        else "默认报告：复用在线首轮与末轮 Rubric Check 记录"
    )
    return ScoringPanelView(
        available=True,
        judge_mode=judge_mode,
        outcome=sc.outcome,
        penalized_turns=sc.penalized_turns,
        q7_failed_ids=sc.q7_failed_ids,
        turn1=turn1,
        full_session=full,
        note=note,
    )


def _build_pa_workspace(
    loaded: LoadedRun,
    ctx: SessionContext,
    events: list[TimelineEvent],
    cursor: int,
    delivered_messages: list[ConversationMessageView],
    visible_tools: list[ConversationToolCapsule],
    guard: PathGuard,
) -> PAWorkspaceView:
    level = loaded.manifest.level
    method_name = loaded.manifest.system_name or (loaded.method_summary or {}).get("system_name")
    available_tools = (
        [ToolSpecView(name=t.name, description=t.description, parameters=dict(t.parameters)) for t in ctx.pub_session.tools]
        if ctx.pub_session is not None
        else []
    )
    traj = loaded.method_trajectories.get(ctx.user_id) or {}
    session_list_key = "learning_sessions" if ctx.phase == "learning" else "terminal_sessions"
    sess_meta = next(
        (s for s in (traj.get(session_list_key) or []) if isinstance(s, dict) and s.get("session_id") == ctx.session_id),
        None,
    )

    latest_reply_turn = max((ev.turn for ev in events[: cursor + 1] if ev.kind == "assistant_reply"), default=0)
    snap_ver: str | None = None
    native_dir: str | None = None
    if latest_reply_turn >= 1:
        reply_rec = next((r for r in ctx.assistant_replies if r.turn == latest_reply_turn), None)
        if reply_rec and isinstance(reply_rec.metadata, dict):
            snap_ver = reply_rec.metadata.get("snapshot_version")
            native_dir = reply_rec.metadata.get("native_run_dir")
        if not snap_ver and sess_meta:
            snaps = sess_meta.get("snapshot_versions") or []
            if snaps:
                snap_ver = snaps[min(latest_reply_turn - 1, len(snaps) - 1)]
        if not native_dir and sess_meta:
            dirs = sess_meta.get("native_run_dirs") or []
            if dirs:
                native_dir = dirs[min(latest_reply_turn - 1, len(dirs) - 1)]
    if not snap_ver:
        if ctx.phase == "terminal":
            snap_ver = traj.get("frozen_snapshot_version")
        else:
            snap_ver = (ctx.learning_record or {}).get("before_snapshot_version")
            if not snap_ver and sess_meta and (sess_meta.get("snapshot_versions") or []):
                snap_ver = sess_meta["snapshot_versions"][0]
            if not snap_ver:
                snap_ver = traj.get("initial_snapshot_version")

    reached_learn = any(ev.kind == "post_session_learn" for ev in events[: cursor + 1])
    reached_freeze = any(ev.kind == "freeze" for ev in events[: cursor + 1])
    learning_update = read_method_learning_update(loaded, ctx.user_id, ctx.session_id, guard) if reached_learn else None
    active_snap = learning_update["after_snapshot_id"] if (learning_update and learning_update.get("after_snapshot_id")) else snap_ver

    method_state = read_method_turn_artifact(loaded, ctx.user_id, native_dir, active_snap, guard)
    if method_name == "noskill_full_history":
        plan = loaded.manifest.plan[ctx.user_id]
        prior_ids = [sid for sid in plan.learning_session_ids if sid != ctx.session_id and (ctx.user_id, sid) in loaded.sessions]
        if ctx.phase == "learning" and ctx.session_id in plan.learning_session_ids:
            pos = plan.learning_session_ids.index(ctx.session_id)
            prior_ids = [sid for sid in plan.learning_session_ids[:pos] if (ctx.user_id, sid) in loaded.sessions]
        method_state["prior_session_count"] = len(prior_ids)
        method_state["prior_session_ids"] = prior_ids

    frozen_state = None
    if reached_freeze or (ctx.phase == "terminal" and traj.get("frozen")):
        state_dir = resolve_user_state_dir(loaded, ctx.user_id, guard)
        f_ver = traj.get("frozen_snapshot_version")
        frozen_state = {
            "frozen": True,
            "frozen_snapshot_id": f_ver,
            "snapshot": read_dreamskill_snapshot(state_dir, f_ver, guard),
        }

    return PAWorkspaceView(
        visibility_note=f"Level {level} · 仅展示截至当前游标的公开对话、公开工具定义与方法自身状态",
        delivered_messages=delivered_messages,
        available_tools=available_tools,
        tool_calls=visible_tools,
        method_name=method_name,
        method_state=method_state,
        learning_update=learning_update,
        frozen_state=frozen_state,
    )


def _build_simulator_panels(
    loaded: LoadedRun,
    ctx: SessionContext,
    latest_check_ev: TimelineEvent | None,
    visible_events: list[TimelineEvent],
    reached_end: bool,
) -> tuple[RubricCheckPanelView, ReplyGenerationPanelView]:
    level = loaded.manifest.level
    recorded_protocol = loaded.manifest.format_version == RUN_FORMAT_V4
    protocol_note = (
        "公开对话、可用的语气样例和本轮允许表达的意见"
        if recorded_protocol
        else "L2 严格收窄输入：仅含 raw_user_utterances、prior_user_replies 与精简 rubric_check"
        if level == 2
        else f"L{level} 回复生成输入：含 user_card、公开对话与精简 rubric_check"
    )
    if latest_check_ev is None:
        return (
            RubricCheckPanelView(source_label="尚未执行 Rubric Check", status="pending"),
            ReplyGenerationPanelView(
                source_label="等待首轮 PA 回复后生成用户反馈",
                level=level,
                protocol_note=protocol_note,
            ),
        )

    sim = next(s for s in ctx.simulator_turns if s.turn == latest_check_ev.turn)
    turn_num = sim.turn
    rubric_items_map = {item.item_id: item for item in ctx.rubric.rubric_items} if ctx.rubric else {}

    decision, rc_err = parse_rubric_decision(sim.rubric_check)
    item_views: list[RubricItemCheckView] = []
    selected_id: str | None = None
    feedback: str | None = None
    misused: list[str] = []
    can_stop: bool | None = None
    if decision is not None:
        selected_id = decision.selected_item_id
        feedback = decision.rubric_feedback
        misused = list(decision.misused_withdrawn_facts)
        can_stop = decision.can_stop
        for chk in decision.item_checks:
            meta = rubric_items_map.get(chk.item_id)
            item_views.append(
                RubricItemCheckView(
                    item_id=chk.item_id,
                    category=meta.category if meta else None,
                    requirement=meta.requirement if meta else None,
                    mode=meta.mode if meta else None,
                    applies_when=meta.applies_when if meta else None,
                    status=chk.status,
                    reason=chk.reason,
                    is_selected=(chk.item_id == selected_id),
                )
            )

    env_diff: dict[str, Any] | None = None
    env_diff_note: str | None = None
    if level == 3:
        if reached_end and ctx.final_env_diff is not None:
            env_diff = ctx.final_env_diff
            env_diff_note = "已保存的最终环境状态差异（final_env_diff）"
        elif turn_num == 1 and ctx.turn1_env_diff is not None:
            env_diff = ctx.turn1_env_diff
            env_diff_note = "已保存的 Turn 1 环境状态差异（turn1_env_diff）"
        else:
            env_diff_note = (
                f"Turn {turn_num} 尚未到达会话结束：归档仅单独保存首轮与最终 env_diff，当前轮仅展示截至本轮的 tool_trace。"
            )

    msgs_for_check = ctx.messages[: min(2 * turn_num, len(ctx.messages))]
    reconstructed_rc = None
    if not recorded_protocol and ctx.pub_session is not None and ctx.user_card is not None and ctx.rubric is not None:
        tools_upto = [tc for tc in ctx.tool_trace if tc.turn_index <= turn_num]
        reconstructed_rc = _rubric_check_payload(
            ctx.pub_session,
            ctx.user_card,
            ctx.rubric,
            msgs_for_check,
            turn_index=turn_num,
            max_turns=ctx.max_turns,
            prior_passed_item_ids=_prior_passed_ids(ctx, turn_num),
            level=level,
            tool_trace=tools_upto,
            env_diff=env_diff,
        )

    rc_panel = RubricCheckPanelView(
        source_label=(
            "实存 Judge 输入与判定"
            if recorded_protocol else "实存输出（simulator_turns[].rubric_check）+ 按当时协议还原输入"
        ),
        turn=turn_num,
        status="succeeded" if decision is not None else "failed",
        reconstructed_input=reconstructed_rc,
        recorded_input={"system": sim.judge_prompt, "user": sim.judge_payload} if sim.judge_payload is not None else None,
        judge_output=sim.judge_output,
        item_checks=item_views,
        selected_item_id=selected_id,
        rubric_feedback=feedback,
        misused_withdrawn_facts=misused,
        can_stop=can_stop,
        env_diff_note=env_diff_note,
        env_diff=env_diff,
        raw_error=None if decision is not None else (sim.error or rc_err),
    )

    user_reply_visible = any(ev.kind == "user_reply" and ev.turn == turn_num for ev in visible_events)
    rg_failed = decision is not None and sim.status != "succeeded" and not sim.reply_skipped
    recorded_rg = None
    if sim.reply_skipped:
        rg_source = "本轮由环境发送批准" if sim.approval is not None and user_reply_visible else "本轮未调用回复生成模型"
        reconstructed_rg = None
        recorded_reply = sim.reply_generation.get("reply") if sim.reply_generation and user_reply_visible else None
        rg_raw_error = None
    elif recorded_protocol and (rg_failed or user_reply_visible):
        rg_source = "回复生成失败 · 实存输入" if rg_failed else "回复生成的实存输入与回复"
        recorded_rg = {"system": sim.reply_prompt, "user": sim.reply_payload} if sim.reply_payload is not None else None
        reconstructed_rg = None
        recorded_reply = sim.reply_generation.get("reply") if sim.reply_generation is not None else None
        rg_raw_error = sim.error if rg_failed else None
    elif rg_failed:
        rg_source = "回复生成失败 · 按当前协议还原输入"
        reconstructed_rg = (
            _reply_generation_payload(
                ctx.user_card,
                decision,
                msgs_for_check,
                turn_index=turn_num,
                max_turns=ctx.max_turns,
                level=level,
            )
            if ctx.user_card is not None
            else None
        )
        recorded_reply = None
        rg_raw_error = sim.error
    elif user_reply_visible:
        rg_source = "实存输出（simulator_turns[].reply_generation）+ 按当前协议还原输入"
        reconstructed_rg = (
            _reply_generation_payload(
                ctx.user_card,
                decision,
                msgs_for_check,
                turn_index=turn_num,
                max_turns=ctx.max_turns,
                level=level,
            )
            if (ctx.user_card is not None and decision is not None)
            else None
        )
        recorded_reply = sim.reply_generation.get("reply") if isinstance(sim.reply_generation, dict) else None
        rg_raw_error = None
    else:
        rg_source = "当前游标位于 Rubric Check，推进至用户回复事件后展示生成输入与回复"
        reconstructed_rg = None
        recorded_reply = None
        rg_raw_error = None

    rg_panel = ReplyGenerationPanelView(
        source_label=rg_source,
        turn=turn_num,
        level=level,
        protocol_note=protocol_note,
        reconstructed_input=reconstructed_rg,
        recorded_input=recorded_rg,
        recorded_reply=recorded_reply,
        reply_skipped=sim.reply_skipped,
        raw_error=rg_raw_error,
    )
    return rc_panel, rg_panel


def project_session_state(
    loaded: LoadedRun,
    user_id: str,
    session_id: str,
    *,
    cursor: int,
    run_id: str,
    guard: PathGuard,
) -> SessionCursorState:
    """Project one session at event cursor k with strict PA vs User/Evaluator isolation."""
    ctx = resolve_session_context(loaded, user_id, session_id)
    events = build_events(ctx)
    if cursor < 0 or cursor >= len(events):
        raise ViewerError("invalid_cursor", f"Cursor {cursor} out of range [0, {len(events) - 1}].", status_code=400)

    visible_events = events[: cursor + 1]
    current_event = events[cursor]
    visible_msg_n = _visible_message_count(ctx, events, cursor)
    conv_messages = [
        ConversationMessageView(
            message_id=m.message_id,
            role=m.role,
            content=m.content,
            turn=0 if idx == 0 else ((idx + 1) // 2),
            is_current=(
                (idx == 0 and current_event.kind == "session_open")
                or (idx == visible_msg_n - 1 and current_event.kind in {"assistant_reply", "user_reply"})
            ),
        )
        for idx, m in enumerate(ctx.messages[:visible_msg_n])
    ]

    tc_by_ref = {f"{tc.turn_index}:{tc.call_index}": tc for tc in ctx.tool_trace}
    visible_tools = [
        ConversationToolCapsule(
            event_index=ev.index,
            turn=tc_by_ref[ev.ref_id].turn_index,
            call_index=tc_by_ref[ev.ref_id].call_index,
            call_id=tc_by_ref[ev.ref_id].call_id,
            name=tc_by_ref[ev.ref_id].name,
            arguments=dict(tc_by_ref[ev.ref_id].arguments),
            output=tc_by_ref[ev.ref_id].output,
            is_error=tc_by_ref[ev.ref_id].is_error,
            is_current=(ev.index == cursor),
        )
        for ev in visible_events
        if ev.kind == "tool_call" and ev.ref_id in tc_by_ref
    ]

    sim_by_turn = {s.turn: s for s in ctx.simulator_turns}
    visible_checks: list[ConversationRubricCapsule] = []
    latest_check_ev: TimelineEvent | None = None
    for ev in visible_events:
        if ev.kind == "rubric_check" and ev.turn in sim_by_turn:
            visible_checks.append(_build_rubric_capsule(ev, sim_by_turn[ev.turn], ev.index == cursor))
            latest_check_ev = ev

    pa_workspace = _build_pa_workspace(loaded, ctx, events, cursor, conv_messages, visible_tools, guard)
    reached_end = any(ev.kind == "session_end" for ev in visible_events)
    rc_panel, rg_panel = _build_simulator_panels(loaded, ctx, latest_check_ev, visible_events, reached_end)
    scoring_panel = _build_scoring_panel(loaded, ctx, reached_end)
    private_shell = PrivateMaterialsShell(
        dataset_bound=loaded.dataset is not None,
        source_label=str(loaded.dataset.path) if loaded.dataset is not None else (loaded.dataset_warning or "未绑定数据集"),
        task_goal=ctx.user_card.task_goal if ctx.user_card else None,
        raw_user_utterances=list(ctx.user_card.raw_user_utterances) if ctx.user_card else [],
        on_demand_facts=list(ctx.user_card.on_demand_facts) if ctx.user_card else [],
        withdrawn_facts=(
            [WithdrawnFactView(fact=w.fact, rule=w.rule) for w in ctx.user_card.withdrawn_facts]
            if ctx.user_card
            else []
        ),
        active_facts=list(ctx.rubric.active_facts) if ctx.rubric else [],
        rubric_items=(
            [
                EssentialRubricItem(
                    item_id=item.item_id,
                    category=item.category,
                    requirement=item.requirement,
                    mode=item.mode,
                    applies_when=item.applies_when,
                )
                for item in ctx.rubric.rubric_items
            ]
            if ctx.rubric
            else []
        ),
        tool_env=ctx.tool_env,
    )
    return SessionCursorState(
        run_id=run_id,
        user_id=user_id,
        session_id=session_id,
        phase=ctx.phase,
        session_kind=ctx.session_kind,
        level=loaded.manifest.level,
        status=ctx.status,
        stop_reason=ctx.stop_reason,
        cursor=cursor,
        total_events=len(events),
        current_event=current_event,
        pa_workspace=pa_workspace,
        conversation_messages=conv_messages,
        conversation_tools=visible_tools,
        conversation_rubric_checks=visible_checks,
        user_workspace=UserWorkspaceView(
            rubric_check=rc_panel,
            reply_generation=rg_panel,
            scoring=scoring_panel,
            private_materials=private_shell,
        ),
    )
