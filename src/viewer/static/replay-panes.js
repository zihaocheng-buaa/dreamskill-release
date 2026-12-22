import {
  escapeHtml,
  renderBadge,
  renderJsonPre,
  renderMarkdown,
  renderShell,
  verdictVariant,
} from "./renderers.js";

export { renderPaWorkspace } from "./replay-pa-pane.js";

export function judgeModeLabel(mode) {
  if (mode === "online_checks") return "复用在线检查";
  if (mode === "independent_judge") return "独立 Judge";
  return "未评分";
}

export function judgeModeVariant(mode) {
  if (mode === "online_checks") return "pa";
  if (mode === "independent_judge") return "user";
  return "na";
}

function formatToolOutput(output) {
  const text = String(output ?? "");
  const trimmed = text.trim();
  if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
    try {
      return renderJsonPre(JSON.parse(trimmed));
    } catch {
      return `<pre class="json-pre">${escapeHtml(text)}</pre>`;
    }
  }
  return `<pre class="json-pre">${escapeHtml(text)}</pre>`;
}

export function renderConversationStream(state, timeline, mobilePane) {
  const hiddenCls = mobilePane !== "chat" ? " mobile-hidden" : "";
  const msgs = state.conversation_messages || [];
  const tools = state.conversation_tools || [];
  const checks = state.conversation_rubric_checks || [];
  const items = [];

  const opening = msgs.find((m) => m.turn === 0 && m.role === "user");
  if (opening) {
    items.push(`
      <article class="chat-bubble role-user${opening.is_current ? " is-current" : ""}">
        <div class="chat-bubble-meta"><strong>User · 首问 (Turn 0)</strong><span class="mono">${escapeHtml(opening.message_id)}</span></div>
        <div class="prose-body">${renderMarkdown(opening.content)}</div>
      </article>
    `);
  }

  const maxTurn = Math.max(0, ...msgs.map((m) => m.turn), ...tools.map((t) => t.turn), ...checks.map((c) => c.turn));
  for (let turn = 1; turn <= maxTurn; turn += 1) {
    const turnTools = tools.filter((t) => t.turn === turn).sort((a, b) => a.call_index - b.call_index);
    for (const tc of turnTools) {
      items.push(`
        <details class="capsule-details${tc.is_current ? " is-current" : ""}">
          <summary>
            <span class="capsule-summary-left"><span class="mono">Tool · Turn ${turn} · ${escapeHtml(tc.name)}</span></span>
            <span class="capsule-summary-right">${renderBadge(tc.is_error ? "ERROR" : "OK", tc.is_error ? "fail" : "pass")}</span>
          </summary>
          <div class="capsule-body">
            <div class="card-label">Arguments</div>${renderJsonPre(tc.arguments)}
            <div class="card-label">Output</div>${formatToolOutput(tc.output)}
          </div>
        </details>
      `);
    }

    for (const msg of msgs.filter((m) => m.turn === turn && m.role === "assistant")) {
      items.push(`
        <article class="chat-bubble role-pa${msg.is_current ? " is-current" : ""}">
          <div class="chat-bubble-meta"><strong>Personal Agent · Turn ${turn}</strong><span class="mono">${escapeHtml(msg.message_id)}</span></div>
          <div class="prose-body">${renderMarkdown(msg.content)}</div>
        </article>
      `);
    }

    for (const chk of checks.filter((c) => c.turn === turn)) {
      const badgeLabel =
        chk.status === "pass"
          ? `通过 ${chk.passed_count}/${chk.total_count}`
          : chk.status === "fail"
            ? `${chk.failed_count} 项未通过`
            : "检查出错";
      const badgeTone = chk.status === "pass" ? "pass" : chk.status === "fail" ? "fail" : "warn";
      const focusSummary = chk.selected_item_id
        ? `聚焦 ${chk.selected_item_id}`
        : chk.error
          ? chk.error
          : chk.status === "pass"
            ? "全部适用项通过"
            : `${chk.passed_count}/${chk.total_count} 通过`;
      items.push(`
        <details class="capsule-details${chk.is_current ? " is-current" : ""}">
          <summary>
            <span class="capsule-summary-left">
              <span>Rubric Check · Turn ${turn}</span>
              ${renderBadge(badgeLabel, badgeTone)}
              <span class="capsule-summary-note">${escapeHtml(focusSummary)}</span>
            </span>
            <span class="capsule-summary-right">
              <button type="button" class="btn-secondary btn-sm" data-inspect-rubric-event="${chk.event_index}" data-inspect-rubric-turn="${turn}">在右侧查看</button>
            </span>
          </summary>
          <div class="capsule-body">
            <div class="pill-row">
              ${renderBadge(`通过 ${chk.passed_count}`, "pass")}
              ${renderBadge(`未通过 ${chk.failed_count}`, chk.failed_count ? "fail" : "na")}
              ${renderBadge(`不适用 ${chk.na_count}`, "na")}
            </div>
            ${chk.rubric_feedback ? `<div class="rubric-cond"><strong>反馈焦点：</strong>${escapeHtml(chk.rubric_feedback)}</div>` : ""}
            ${chk.misused_withdrawn_facts.length ? `<div class="withdrawn-row"><strong>误用撤回事实：</strong>${escapeHtml(chk.misused_withdrawn_facts.join("；"))}</div>` : ""}
            ${chk.error ? `<div class="inline-error">${escapeHtml(chk.error)}</div>` : ""}
          </div>
        </details>
      `);
    }

    for (const msg of msgs.filter((m) => m.turn === turn && m.role === "user")) {
      items.push(`
        <article class="chat-bubble role-user${msg.is_current ? " is-current" : ""}">
          <div class="chat-bubble-meta"><strong>User Simulator · Turn ${turn}</strong><span class="mono">${escapeHtml(msg.message_id)}</span></div>
          <div class="prose-body">${renderMarkdown(msg.content)}</div>
        </article>
      `);
    }
  }

  const seen = (timeline?.events || []).slice(0, state.cursor + 1);
  if (seen.some((ev) => ev.kind === "session_end")) {
    items.push(`<div class="timeline-divider">会话结束与结算 · stop_reason=${escapeHtml(state.stop_reason || "unknown")}</div>`);
  }
  if (seen.some((ev) => ev.kind === "post_session_learn")) {
    items.push('<div class="timeline-divider">学习结算与状态更新 · Personal Agent 已完成本场学习</div>');
  }
  if (seen.some((ev) => ev.kind === "freeze")) {
    items.push('<div class="timeline-divider">冻结个人状态 · 进入终测阶段前固定快照</div>');
  }

  const bodyHtml = items.length
    ? `<div class="chat-stream">${items.join("")}</div>`
    : '<div class="empty-state"><h3>本场次尚无公开对话记录</h3><p>该场次尚未执行，或未绑定数据集以展示公开首问。</p></div>';

  return `
    <section class="pane-col is-chat${hiddenCls}" data-pane="chat" aria-label="公开对话流">
      <div class="pane-col-head">
        <h2 class="pane-col-title">公开对话流</h2>
        <div class="pill-row">
          ${renderBadge(`Turn ${state.current_event?.turn ?? 0}`)}
          ${renderBadge(`${msgs.length} 条消息`)}
          ${state.status !== "completed" ? renderBadge(state.status, verdictVariant(state.status)) : ""}
        </div>
      </div>
      <div class="pane-col-body">${bodyHtml}</div>
    </section>
  `;
}

function renderItemChecks(checks) {
  if (!checks.length) return '<div class="muted">暂无逐项检查明细。</div>';
  return `<div class="rubric-list">${checks
    .map((chk) => {
      const catBadge = chk.category === "personalization" ? renderBadge("个性化", "user") : chk.category ? renderBadge("任务") : "";
      const modeBadge = chk.mode === "avoid" ? renderBadge("avoid", "warn") : chk.mode === "apply" ? renderBadge("apply", "pa") : "";
      return `
        <div class="rubric-card${chk.is_selected ? " is-focus" : ""}">
          <div class="rubric-card-top">
            ${renderBadge(chk.status, verdictVariant(chk.status))}${catBadge}${modeBadge}
            ${chk.is_selected ? renderBadge("当前焦点", "user") : ""}
            <span class="mono muted">${escapeHtml(chk.item_id)}</span>
          </div>
          ${chk.requirement ? `<div class="rubric-req">${escapeHtml(chk.requirement)}</div>` : ""}
          ${chk.applies_when ? `<div class="rubric-cond"><strong>适用条件：</strong>${escapeHtml(chk.applies_when)}</div>` : ""}
          <div class="rubric-cond"><strong>判定依据：</strong>${escapeHtml(chk.reason)}</div>
        </div>
      `;
    })
    .join("")}</div>`;
}

function renderRubricCheckTab(rc) {
  const canStopBadge =
    rc.can_stop === true ? renderBadge("can_stop: true", "pass") : rc.can_stop === false ? renderBadge("can_stop: false", "warn") : "";
  const blocks = [
    `<div class="provenance-bar">${escapeHtml(rc.source_label)}</div>`,
    `<div class="pill-row">${rc.turn !== null && rc.turn !== undefined ? renderBadge(`Turn ${rc.turn}`) : ""}${canStopBadge}</div>`,
  ];
  if (rc.status === "pending") {
    blocks.push('<div class="workspace-card"><div class="muted">当前游标尚未执行 Rubric Check，推进至 PA 回复之后可查看逐项检查。</div></div>');
    return blocks.join("");
  }
  if (rc.raw_error) {
    blocks.push(`<div class="workspace-card is-fail"><strong>检查执行失败</strong><div>${escapeHtml(rc.raw_error)}</div></div>`);
  }
  if (rc.selected_item_id || rc.rubric_feedback) {
    blocks.push(`
      <div class="workspace-card is-user">
        <div class="workspace-card-head"><span class="card-label">本轮引导焦点</span>${rc.selected_item_id ? renderBadge(rc.selected_item_id, "user") : ""}</div>
        ${rc.rubric_feedback ? `<div>${escapeHtml(rc.rubric_feedback)}</div>` : ""}
      </div>
    `);
  }
  if (rc.misused_withdrawn_facts.length) {
    blocks.push(`
      <div class="workspace-card is-fail">
        <strong>检测到误用撤回事实（misused_withdrawn_facts）</strong>
        <ul class="clean-list">${rc.misused_withdrawn_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>
      </div>
    `);
  }
  blocks.push(renderItemChecks(rc.item_checks));
  if (rc.env_diff) {
    blocks.push(renderShell("L3 环境状态差异（env_diff）", rc.env_diff_note || "实存差异", renderJsonPre(rc.env_diff), { badgeVariant: "user" }));
  } else if (rc.env_diff_note) {
    blocks.push(`<div class="workspace-card is-warn"><span class="card-label">L3 环境差异范围</span><div>${escapeHtml(rc.env_diff_note)}</div></div>`);
  }
  if (rc.recorded_input) {
    blocks.push(renderShell("Judge 请求", "实存输入", renderJsonPre(rc.recorded_input), { badgeVariant: "user" }));
  } else if (rc.reconstructed_input) {
    blocks.push(renderShell("协议还原输入（Rubric Check）", "协议还原输入", renderJsonPre(rc.reconstructed_input), { badgeVariant: "user" }));
  } else {
    blocks.push('<div class="muted">无 Rubric Check 输入记录。</div>');
  }
  if (rc.judge_output) {
    blocks.push(renderShell("Judge 返回", "实存输出", renderJsonPre(rc.judge_output), { badgeVariant: "user" }));
  }
  return blocks.join("");
}

function renderReplyGenerationTab(rg) {
  const blocks = [
    `<div class="provenance-bar">${escapeHtml(rg.source_label)}</div>`,
    `<div class="pill-row">${renderBadge(`Level ${rg.level}`, "pa")}${rg.turn !== null && rg.turn !== undefined ? renderBadge(`Turn ${rg.turn}`) : ""}</div>`,
    `<div class="workspace-card is-user"><span class="card-label">回复生成输入边界</span><div>${escapeHtml(rg.protocol_note)}</div></div>`,
  ];
  if (rg.raw_error) {
    blocks.push(`<div class="workspace-card is-fail"><strong>回复生成异常</strong><div>${escapeHtml(rg.raw_error)}</div></div>`);
  }
  if (rg.reply_skipped) {
    blocks.push('<div class="workspace-card is-warn"><strong>本轮未调用回复生成模型</strong></div>');
  }
  if (rg.recorded_reply) {
    blocks.push(`
      <div class="workspace-card is-pass">
        <div class="workspace-card-head"><span class="card-label">实存模拟用户回复（recorded_reply）</span>${renderBadge("实存输出", "pass")}</div>
        <div class="prose-body">${renderMarkdown(rg.recorded_reply)}</div>
      </div>
    `);
  } else if (!rg.reply_skipped) {
    blocks.push('<div class="workspace-card"><div class="muted">当前游标尚未产生模拟用户回复。</div></div>');
  }
  if (rg.recorded_input) {
    blocks.push(renderShell("回复生成请求", "实存输入", renderJsonPre(rg.recorded_input), { badgeVariant: "user" }));
  } else if (rg.reconstructed_input) {
    const keys = Object.keys(rg.reconstructed_input);
    const rcBrief = rg.reconstructed_input.rubric_check;
    const priorReplies = Array.isArray(rg.reconstructed_input.prior_user_replies) ? rg.reconstructed_input.prior_user_replies : null;
    const utterances = Array.isArray(rg.reconstructed_input.raw_user_utterances) ? rg.reconstructed_input.raw_user_utterances : null;
    blocks.push(`
      <div class="workspace-card">
        <div class="workspace-card-head"><span class="card-label">协议还原输入字段预览</span>${renderBadge(`${keys.length} 个字段`, rg.level === 2 ? "user" : "")}</div>
        <div class="pill-row">${keys.map((k) => renderBadge(k, rg.level === 2 ? "user" : "")).join("")}</div>
        ${utterances ? `<div class="rubric-cond">raw_user_utterances：${utterances.length} 条说话样例</div>` : ""}
        ${priorReplies ? `<div class="rubric-cond">prior_user_replies：${priorReplies.length} 条历史用户回复</div>` : ""}
        ${rcBrief && typeof rcBrief === "object" && rcBrief.rubric_feedback ? `<div class="rubric-cond"><strong>精简反馈：</strong>${escapeHtml(rcBrief.rubric_feedback)}</div>` : ""}
      </div>
    `);
    blocks.push(renderShell("完整协议还原输入 JSON（回复生成）", "协议还原输入", renderJsonPre(rg.reconstructed_input), { badgeVariant: "user" }));
  }
  return blocks.join("");
}

function renderScoringSliceCard(title, slice) {
  if (!slice) return "";
  const ratio =
    slice.passed_items !== null && slice.applicable_items !== null
      ? renderBadge(`${slice.passed_items}/${slice.applicable_items} 通过`, slice.all_passed ? "pass" : "fail")
      : "";
  return `
    <div class="workspace-card ${slice.all_passed ? "is-pass" : slice.status === "scored" ? "is-fail" : "is-warn"}">
      <div class="workspace-card-head">
        <strong>${escapeHtml(title)}</strong>
        <div class="pill-row">${renderBadge(slice.status, verdictVariant(slice.status === "scored" ? (slice.all_passed ? "pass" : "fail") : slice.status))}${ratio}</div>
      </div>
      ${slice.unscorable_reason ? `<div class="rubric-cond">不可评原因：${escapeHtml(slice.unscorable_reason)}</div>` : ""}
      ${slice.error ? `<div class="inline-error">${escapeHtml(slice.error)}</div>` : ""}
      ${renderItemChecks(slice.grades || [])}
    </div>
  `;
}

function renderScoringTab(sc) {
  const blocks = [
    `<div class="pill-row">${renderBadge(judgeModeLabel(sc.judge_mode), judgeModeVariant(sc.judge_mode))}${sc.outcome ? renderBadge(`outcome: ${sc.outcome}`, verdictVariant(sc.outcome)) : ""}${sc.penalized_turns !== null && sc.penalized_turns !== undefined ? renderBadge(`penalized_turns: ${sc.penalized_turns}`) : ""}</div>`,
  ];
  if (sc.q7_failed_ids?.length) {
    blocks.push(`<div class="rubric-cond">业务已完成，事前确认未通过：${escapeHtml(sc.q7_failed_ids.join(", "))}。按实际作答轮数加一计分。</div>`);
  }
  if (sc.note) blocks.push(`<div class="workspace-card"><div class="muted">${escapeHtml(sc.note)}</div></div>`);
  if (sc.available) {
    blocks.push(renderScoringSliceCard("首轮切片 · Turn 1", sc.turn1));
    blocks.push(renderScoringSliceCard("全会话切片 · Full Session", sc.full_session));
  }
  return blocks.join("");
}

function renderPrivateMaterialsShell(pm) {
  if (!pm.dataset_bound) {
    return renderShell(
      "本场私有材料",
      "未绑定数据集",
      `<div class="muted">${escapeHtml(pm.source_label)}</div><div><button type="button" class="btn-secondary btn-sm" data-rebind-dataset="1">手动绑定数据集…</button></div>`,
      { badgeVariant: "warn" }
    );
  }
  const sections = [`<div class="mono muted">${escapeHtml(pm.source_label)}</div>`];
  if (pm.task_goal) sections.push(`<div class="goal-block"><div class="goal-label">任务目标（task_goal）</div><div>${escapeHtml(pm.task_goal)}</div></div>`);
  if (pm.on_demand_facts.length) {
    sections.push(`<div><div class="card-label">on_demand_facts (${pm.on_demand_facts.length})</div><ul class="clean-list">${pm.on_demand_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul></div>`);
  }
  if (pm.withdrawn_facts.length) {
    sections.push(`<div><div class="card-label">withdrawn_facts (${pm.withdrawn_facts.length})</div>${pm.withdrawn_facts.map((w) => `<div class="withdrawn-row"><strong>已撤回：</strong>${escapeHtml(w.fact)}<br><strong>规则：</strong>${escapeHtml(w.rule)}</div>`).join("")}</div>`);
  }
  if (pm.active_facts.length) {
    sections.push(`<div><div class="card-label">active_facts (${pm.active_facts.length})</div><ul class="clean-list">${pm.active_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul></div>`);
  }
  if (pm.raw_user_utterances.length) {
    sections.push(`<div><div class="card-label">raw_user_utterances (${pm.raw_user_utterances.length})</div><ul class="clean-list">${pm.raw_user_utterances.map((u) => `<li>${escapeHtml(u)}</li>`).join("")}</ul></div>`);
  }
  if (pm.tool_env) {
    sections.push(renderShell("L3 私有工具环境（tool_env）", pm.tool_env.backend || "tool_env", renderJsonPre(pm.tool_env), { badgeVariant: "user" }));
  }
  return renderShell("本场私有材料", "已绑定", sections.join(""), { badgeVariant: "pass" });
}

export function renderUserWorkspace(state, activeRightTab, mobilePane) {
  const uw = state.user_workspace;
  const isActive = state.current_event?.actor === "user" || state.current_event?.actor === "evaluator";
  const hiddenCls = mobilePane !== "user" ? " mobile-hidden" : "";
  const tabs = [
    { id: "rubric_check", label: "Rubric Check" },
    { id: "reply_generation", label: "回复生成" },
    { id: "scoring", label: "评分" },
  ];
  const tabBody =
    activeRightTab === "reply_generation"
      ? renderReplyGenerationTab(uw.reply_generation)
      : activeRightTab === "scoring"
        ? renderScoringTab(uw.scoring)
        : renderRubricCheckTab(uw.rubric_check);

  return `
    <section class="pane-col is-user${isActive ? " is-active-actor" : ""}${hiddenCls}" data-pane="user" aria-label="User Simulator 与评测工作区">
      <div class="pane-col-head">
        <h2 class="pane-col-title">User Simulator & 评测</h2>
        ${renderBadge("评测 / 模拟器视野", "user")}
      </div>
      <div class="subtabs" role="tablist" aria-label="评测与模拟器视图切换">
        ${tabs.map((t) => `<button type="button" class="subtab-btn${activeRightTab === t.id ? " is-active" : ""}" role="tab" aria-selected="${activeRightTab === t.id}" data-right-tab="${t.id}">${t.label}</button>`).join("")}
      </div>
      <div class="pane-col-body">
        ${tabBody}
        ${renderPrivateMaterialsShell(uw.private_materials)}
      </div>
    </section>
  `;
}
