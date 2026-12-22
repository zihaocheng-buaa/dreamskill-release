import {
  escapeHtml,
  renderBadge,
  renderJsonPre,
  renderMarkdown,
  renderShell,
  verdictVariant,
} from "./renderers.js";

function formatEntityLabel(item) {
  if (typeof item === "string" || typeof item === "number") return String(item);
  if (item && typeof item === "object") {
    return String(item.name || item.skill_id || item.session_id || item.id || item.title || JSON.stringify(item));
  }
  return String(item ?? "");
}

function renderSkillCards(skills) {
  if (!skills.length) {
    return '<div class="muted">当前快照包含 0 个技能。</div>';
  }
  return skills
    .map((skill) => {
      const name = skill.name || skill.skill_id || "未命名技能";
      const ver = skill.version ? renderBadge(skill.version, "pa") : "";
      const idTag = skill.skill_id && skill.skill_id !== name ? `<span class="mono muted">${escapeHtml(skill.skill_id)}</span>` : "";
      const desc = skill.description ? `<div class="rubric-cond">${escapeHtml(skill.description)}</div>` : "";
      return `
        <details class="capsule-details">
          <summary><span class="capsule-summary-left"><strong>${escapeHtml(name)}</strong>${ver}${idTag}</span></summary>
          <div class="capsule-body">${desc}<div class="prose-body">${renderMarkdown(skill.content || "")}</div></div>
        </details>
      `;
    })
    .join("");
}

function renderLearningUpdateCard(lu, methodName = "") {
  const pubBadge =
    lu.published === true
      ? renderBadge("已发布", "pass")
      : lu.published === false
        ? renderBadge("未发布", "warn")
        : renderBadge("发布状态未知", "warn");
  const statusBadge = lu.status ? renderBadge(lu.status, verdictVariant(lu.status)) : "";
  const added = Array.isArray(lu.added_skills) ? lu.added_skills : [];
  const updated = Array.isArray(lu.updated_skills) ? lu.updated_skills : [];
  const removed = Array.isArray(lu.removed_skills) ? lu.removed_skills : [];
  const diffPills = [
    ...added.map((id) => renderBadge(`+ ${formatEntityLabel(id)}`, "pass")),
    ...updated.map((id) => renderBadge(`~ ${formatEntityLabel(id)}`, "warn")),
    ...removed.map((id) => renderBadge(`- ${formatEntityLabel(id)}`, "fail")),
  ].join("");

  const snapLine =
    lu.before_snapshot_id || lu.after_snapshot_id
      ? `<div class="mono muted">${escapeHtml(lu.before_snapshot_id || "none")} -> ${escapeHtml(lu.after_snapshot_id || "none")}</div>`
      : "";

  const extraBadges = [];
  if (lu.accepted !== undefined && lu.accepted !== null) {
    extraBadges.push(renderBadge(`accepted: ${String(lu.accepted)}`, lu.accepted ? "pass" : "warn"));
  }
  if (lu.gate_action) {
    extraBadges.push(renderBadge(`gate: ${lu.gate_action}`, "pa"));
  }

  const extraShells = [];
  if (Array.isArray(lu.decisions) && lu.decisions.length) {
    const decHtml = lu.decisions
      .map((d) => {
        const title = d.skill_topic || d.topic || "";
        const reqs = Array.isArray(d.requirements) ? d.requirements : [];
        const reqHtml = reqs.length
          ? `<ul class="clean-list">${reqs
              .map((r) => `<li><strong>${escapeHtml(r.scope || r.kind || "规则")}：</strong>${escapeHtml(r.text || "")}</li>`)
              .join("")}</ul>`
          : "";
        const reasonText = d.reason || d.rationale || "";
        return `
          <div class="rubric-card">
            <div class="rubric-card-top">
              ${renderBadge(d.operation || "decision", "pa")}
              ${title ? `<strong>${escapeHtml(title)}</strong>` : ""}
              ${d.target_skill_id ? `<span class="mono muted">${escapeHtml(d.target_skill_id)}</span>` : ""}
            </div>
            ${reqHtml}
            ${reasonText ? `<div class="rubric-cond">理由：${escapeHtml(reasonText)}</div>` : ""}
          </div>
        `;
      })
      .join("");
    extraShells.push(renderShell("学习决策（decisions）", `${lu.decisions.length} 条`, decHtml, { badgeVariant: "pa" }));
  }
  if (Array.isArray(lu.items) && lu.items.length) {
    const itemHtml = lu.items
      .map(
        (it) => `
          <div class="rubric-card">
            <div class="rubric-card-top">
              ${renderBadge(it.status || "item", verdictVariant(it.status === "adopted" ? "pass" : it.status))}
              ${it.operation ? renderBadge(it.operation) : ""}
              ${it.target_skill_id ? `<span class="mono">${escapeHtml(it.target_skill_id)}</span>` : ""}
              ${it.initial_version || it.final_version ? `<span class="mono muted">${escapeHtml(it.initial_version || "new")} -> ${escapeHtml(it.final_version || "-")}</span>` : ""}
            </div>
            ${it.reason ? `<div class="rubric-cond">${escapeHtml(it.reason)}</div>` : ""}
            ${it.error ? `<div class="inline-error">${escapeHtml(typeof it.error === "string" ? it.error : JSON.stringify(it.error))}</div>` : ""}
          </div>
        `
      )
      .join("");
    extraShells.push(renderShell("采纳与验证项（items）", `${lu.items.length} 项`, itemHtml, { badgeVariant: "pass" }));
  }
  if (Array.isArray(lu.mined_tasks)) {
    const minedHtml = lu.mined_tasks.length
      ? `<ul class="clean-list">${lu.mined_tasks.map((t) => `<li>${escapeHtml(formatEntityLabel(t))}</li>`).join("")}</ul>`
      : '<div class="muted">已记录，共 0 项。</div>';
    extraShells.push(renderShell("挖掘任务（mined_tasks）", `${lu.mined_tasks.length} 项`, minedHtml));
  }
  if (Array.isArray(lu.applied_edits)) {
    const body = lu.applied_edits.length ? renderJsonPre(lu.applied_edits) : '<div class="muted">已记录，共 0 条。</div>';
    extraShells.push(renderShell("已应用编辑（applied_edits）", `${lu.applied_edits.length} 条`, body, { badgeVariant: "pass" }));
  }
  if (Array.isArray(lu.rejected_edits)) {
    const body = lu.rejected_edits.length ? renderJsonPre(lu.rejected_edits) : '<div class="muted">已记录，共 0 条。</div>';
    extraShells.push(renderShell("拒绝编辑（rejected_edits）", `${lu.rejected_edits.length} 条`, body, { badgeVariant: "warn" }));
  }
  if (Array.isArray(lu.unmatched_edits)) {
    const body = lu.unmatched_edits.length ? renderJsonPre(lu.unmatched_edits) : '<div class="muted">已记录，共 0 条。</div>';
    extraShells.push(renderShell("未匹配编辑（unmatched_edits）", `${lu.unmatched_edits.length} 条`, body, { badgeVariant: "fail" }));
  }
  if (lu.extraction_reference) {
    const refText = typeof lu.extraction_reference === "string" ? escapeHtml(lu.extraction_reference) : renderJsonPre(lu.extraction_reference);
    extraShells.push(renderShell("提取参考（extraction_reference）", "参考", refText));
  }

  const missingFields = [];
  const lowerMethod = String(methodName || "").toLowerCase();
  if (!lu.learn_run_id && lu.artifact_status !== "corrupted") {
    if (lowerMethod.includes("skillopt")) {
      for (const k of ["applied_edits", "rejected_edits", "unmatched_edits"]) {
        if (!(k in lu)) missingFields.push(k);
      }
    } else if (lowerMethod.includes("autoskill")) {
      for (const k of ["updated_skills", "extraction_reference", "mined_tasks"]) {
        if (!(k in lu)) missingFields.push(k);
      }
    }
  }
  const missingHtml = missingFields.length
    ? `<div class="muted">未记录字段：${missingFields.map((k) => renderBadge(`${k}: 未记录`, "na")).join(" ")}</div>`
    : "";

  const diffStatusHtml = diffPills
    ? `<div class="pill-row">${diffPills}</div>`
    : lu.diff_unavailable || lu.artifact_status === "corrupted"
      ? '<div class="muted">快照或产物损坏，无法计算前后技能差异。</div>'
      : '<div class="muted">本场未产生技能列表增删改。</div>';

  const cardTone = lu.error || lu.artifact_status === "corrupted" ? "is-fail" : lu.published === true ? "is-pass" : "is-warn";
  return `
    <div class="workspace-card ${cardTone}">
      <div class="workspace-card-head">
        <span class="card-label">学习后更新 · post_session_learn</span>
        <div class="pill-row">${pubBadge}${statusBadge}${extraBadges.join("")}</div>
      </div>
      ${lu.learn_run_id ? `<div class="mono muted">run: ${escapeHtml(lu.learn_run_id)}</div>` : ""}
      ${snapLine}
      ${diffStatusHtml}
      ${missingHtml}
      ${lu.error ? `<div class="inline-error">${escapeHtml(typeof lu.error === "string" ? lu.error : JSON.stringify(lu.error))}</div>` : ""}
      ${lu.artifact_error ? `<div class="inline-error">产物读取错误（${escapeHtml(lu.artifact_status || "error")}）：${escapeHtml(lu.artifact_error)}</div>` : ""}
      ${lu.artifact_status && !lu.artifact_error ? `<div class="muted">产物状态：${escapeHtml(lu.artifact_status)}</div>` : ""}
      ${extraShells.join("")}
    </div>
  `;
}

export function renderPaWorkspace(state, mobilePane) {
  const pa = state.pa_workspace;
  const ms = pa.method_state || {};
  const isActive = state.current_event?.actor === "pa";
  const hiddenCls = mobilePane !== "pa" ? " mobile-hidden" : "";
  const cards = [];
  let hasMethodCard = false;

  if (ms.snapshot_id || Array.isArray(ms.skills)) {
    hasMethodCard = true;
    const hasSkillsList = Array.isArray(ms.skills);
    const skills = hasSkillsList ? ms.skills : [];
    const countBadge = hasSkillsList
      ? renderBadge(`${typeof ms.skill_count === "number" ? ms.skill_count : skills.length} 个技能`, "pa")
      : ms.artifact_status === "corrupted"
        ? renderBadge("快照损坏", "fail")
        : renderBadge("未加载技能清单", "na");
    const skillsBody = hasSkillsList
      ? renderSkillCards(skills)
      : ms.artifact_status === "corrupted"
        ? '<div class="muted">技能快照损坏，无法列出技能条目。</div>'
        : '<div class="muted">仅记录快照版本标识，未附带可读取的本地技能正文清单。</div>';
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">当前技能快照</span>
          ${countBadge}
        </div>
        ${ms.snapshot_id ? `<div class="mono">${escapeHtml(ms.snapshot_id)}</div>` : ""}
        ${ms.parent_snapshot_id ? `<div class="mono muted">parent: ${escapeHtml(ms.parent_snapshot_id)}</div>` : ""}
        ${skillsBody}
      </div>
    `);
  }

  if (ms.selection || ms.use_run_id || ms.use_status) {
    hasMethodCard = true;
    const sel = ms.selection || {};
    const selectedSkills = Array.isArray(sel.skills) ? sel.skills : [];
    const retrieval = sel.retrieval && typeof sel.retrieval === "object" ? sel.retrieval : null;
    const retrieved = Array.isArray(retrieval?.candidates) ? retrieval.candidates : [];
    const errObj = sel.error || ms.error;
    const retShell = retrieved.length
      ? renderShell(
          "检索候选技能（retrieval.candidates）",
          `${retrieved.length} 个`,
          `<ul class="clean-list">${retrieved
            .map((r) => {
              const rank = r && typeof r === "object" && r.rank !== undefined ? `#${r.rank} ` : "";
              const score = r && typeof r === "object" && r.score !== undefined ? ` (${Number(r.score).toFixed(2)})` : "";
              return `<li><span class="mono">${escapeHtml(`${rank}${formatEntityLabel(r)}`)}</span>${escapeHtml(score)}</li>`;
            })
            .join("")}</ul>`
        )
      : "";
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">本轮技能选择</span>
          <div class="pill-row">
            ${sel.status ? renderBadge(sel.status, verdictVariant(sel.status === "selected" ? "pass" : sel.status)) : ""}
            ${retrieval?.mode ? renderBadge(retrieval.mode) : ""}
            ${ms.use_status && !sel.status ? renderBadge(ms.use_status, verdictVariant(ms.use_status)) : ""}
          </div>
        </div>
        ${ms.use_run_id ? `<div class="mono muted">use_run: ${escapeHtml(ms.use_run_id)}</div>` : ""}
        <div class="pill-row">
          ${selectedSkills.length ? selectedSkills.map((sk) => renderBadge(`${formatEntityLabel(sk)}${sk.version ? ` (${sk.version})` : ""}`, "pa")).join("") : '<span class="muted">本轮未选用技能</span>'}
        </div>
        ${sel.reason ? `<div class="rubric-cond">${escapeHtml(sel.reason)}</div>` : ""}
        ${errObj ? `<div class="inline-error">${escapeHtml(typeof errObj === "string" ? errObj : errObj.message || JSON.stringify(errObj))}</div>` : ""}
        ${retShell}
      </div>
    `);
  }

  if (ms.query !== undefined || Array.isArray(ms.retrieved_sessions)) {
    hasMethodCard = true;
    const sessions = Array.isArray(ms.retrieved_sessions) ? ms.retrieved_sessions : [];
    const chips = sessions.length
      ? sessions
          .map((item) => {
            const sid = typeof item === "string" ? item : item && typeof item === "object" ? item.session_id || "" : "";
            const label = formatEntityLabel(item);
            const score = item && typeof item === "object" && item.score !== undefined ? ` · BM25 ${Number(item.score).toFixed(2)}` : "";
            if (sid) {
              return `<button type="button" class="source-link-btn" data-jump-run-session="${escapeHtml(sid)}">${escapeHtml(`${label}${score}`)}</button>`;
            }
            return renderBadge(`${label}${score}`, "pa");
          })
          .join("")
      : '<span class="muted">本轮无命中历史会话</span>';
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">MemoryRAG 检索</span>
          ${renderBadge(`${sessions.length} 条命中`, "pa")}
        </div>
        ${ms.query !== undefined ? `<div class="rubric-card"><div class="card-label">Query</div><div class="mono">${escapeHtml(ms.query)}</div></div>` : ""}
        <div class="pill-row">${chips}</div>
      </div>
    `);
  }

  if (ms.retrieved_hits !== undefined || ms.selected_skills !== undefined || ms.selection_note || (!ms.use_run_id && (ms.status || ms.error))) {
    hasMethodCard = true;
    const hits = Array.isArray(ms.retrieved_hits) ? ms.retrieved_hits : [];
    const selected = Array.isArray(ms.selected_skills) ? ms.selected_skills : [];
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">方法检索与选择记录</span>
          ${ms.status ? renderBadge(ms.status, verdictVariant(ms.status)) : ""}
        </div>
        ${selected.length ? `<div class="pill-row">${selected.map((s) => renderBadge(formatEntityLabel(s), "pa")).join("")}</div>` : ""}
        ${hits.length ? `<div class="pill-row">${hits.map((h) => {
          const score = h && typeof h === "object" && h.score !== undefined ? ` · ${Number(h.score).toFixed(2)}` : "";
          return renderBadge(`${formatEntityLabel(h)}${score}`, "pa");
        }).join("")}</div>` : ""}
        ${ms.selection_note ? `<div class="muted">${escapeHtml(ms.selection_note)}</div>` : ""}
        ${ms.error ? `<div class="inline-error">${escapeHtml(typeof ms.error === "string" ? ms.error : JSON.stringify(ms.error))}</div>` : ""}
      </div>
    `);
  }

  if (ms.prior_session_count !== undefined || Array.isArray(ms.prior_session_ids)) {
    hasMethodCard = true;
    const priorIds = Array.isArray(ms.prior_session_ids) ? ms.prior_session_ids : [];
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">历史会话上下文（noskill_full_history）</span>
          ${renderBadge(`${ms.prior_session_count ?? priorIds.length} 场前置`, "pa")}
        </div>
        <div class="pill-row">
          ${priorIds.length ? priorIds.map((id) => renderBadge(id, "pa")).join("") : '<span class="muted">首场学习，无前置历史会话</span>'}
        </div>
      </div>
    `);
  }

  if (pa.learning_update) {
    hasMethodCard = true;
    cards.push(renderLearningUpdateCard(pa.learning_update, pa.method_name || ms.method || ""));
  }

  if (pa.frozen_state) {
    const fSnap = pa.frozen_state.snapshot;
    const fCount = fSnap && typeof fSnap.skill_count === "number" ? `${fSnap.skill_count} 个技能` : "";
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">个人状态冻结</span>
          ${renderBadge("Frozen", "pa")}
        </div>
        ${pa.frozen_state.frozen_snapshot_id ? `<div class="mono">${escapeHtml(pa.frozen_state.frozen_snapshot_id)}</div>` : ""}
        <div class="muted">${fCount ? `已固定终测快照（${escapeHtml(fCount)}），终测阶段只读不学习。` : "已进入冻结状态，终测阶段不再更新个人记忆。"}</div>
      </div>
    `);
  }

  if (ms.artifact_status === "corrupted") {
    hasMethodCard = true;
    cards.push(`
      <div class="workspace-card is-fail">
        <div class="workspace-card-head">
          <span class="card-label">方法产物损坏</span>
          ${renderBadge("corrupted", "fail")}
        </div>
        <div class="inline-error">${escapeHtml(ms.artifact_error || "方法产物解析或校验失败。")}</div>
      </div>
    `);
  }

  if (!hasMethodCard) {
    const note =
      ms.artifact_status === "blocked_or_missing"
        ? `方法产物目录缺失或位于受控根目录之外（${ms.artifact_error || "blocked_or_missing"}）。`
        : ms.artifact_status === "unrecorded"
          ? "当前轮次未记录方法侧内部产物。"
          : "当前运行未附带 method/ 内部产物，PA 仅可见本场公开对话与公开工具定义。";
    cards.push(`
      <div class="workspace-card is-pa">
        <div class="workspace-card-head">
          <span class="card-label">方法侧状态</span>
          ${renderBadge(pa.method_name || ms.method || "unspecified")}
        </div>
        <div class="muted">${escapeHtml(note)}</div>
      </div>
    `);
  }

  if (pa.available_tools.length) {
    const toolsHtml = pa.available_tools
      .map(
        (t) => `<div class="rubric-card"><div class="mono"><strong>${escapeHtml(t.name)}</strong></div><div class="rubric-cond">${escapeHtml(t.description)}</div>${renderJsonPre(t.parameters)}</div>`
      )
      .join("");
    cards.push(renderShell("L3 公开工具定义（available_tools）", `${pa.available_tools.length} 个`, toolsHtml, { badgeVariant: "pa" }));
  }

  const deliveredBody = [];
  if (pa.delivered_messages.length) {
    deliveredBody.push(
      pa.delivered_messages
        .map(
          (m) => `
            <div class="rubric-card">
              <div class="rubric-card-top">
                ${renderBadge(m.role === "assistant" ? "PA" : "User", m.role === "assistant" ? "pa" : "user")}
                <span class="mono muted">Turn ${m.turn} · ${escapeHtml(m.message_id)}</span>
              </div>
              <div class="prose-body">${renderMarkdown(m.content)}</div>
            </div>
          `
        )
        .join("")
    );
  } else {
    deliveredBody.push('<div class="muted">当前游标暂无已接收公开消息。</div>');
  }
  if (pa.tool_calls.length) {
    deliveredBody.push(
      pa.tool_calls
        .map(
          (tc) => `
            <div class="rubric-card">
              <div class="rubric-card-top">
                ${renderBadge(`Tool · Turn ${tc.turn}`, "pa")}
                <span class="mono">${escapeHtml(tc.name)}</span>
                ${renderBadge(tc.is_error ? "ERROR" : "OK", tc.is_error ? "fail" : "pass")}
              </div>
              ${renderJsonPre(tc.arguments)}
              <pre class="json-pre">${escapeHtml(tc.output)}</pre>
            </div>
          `
        )
        .join("")
    );
  }
  const ctxSummary =
    state.level === 3 || pa.tool_calls.length
      ? `${pa.delivered_messages.length} 消息 · ${pa.tool_calls.length} 工具`
      : `${pa.delivered_messages.length} 条消息`;
  cards.push(renderShell("PA 已接收公开上下文（截至当前游标）", ctxSummary, deliveredBody.join(""), { badgeVariant: "pa" }));

  return `
    <section class="pane-col is-pa${isActive ? " is-active-actor" : ""}${hiddenCls}" data-pane="pa" aria-label="Personal Agent 工作区">
      <div class="pane-col-head">
        <h2 class="pane-col-title">Personal Agent 工作区</h2>
        <div class="pill-row">${renderBadge("PA 视野", "pa")}${pa.method_name ? renderBadge(pa.method_name) : ""}</div>
      </div>
      <div class="pane-subnote">${escapeHtml(pa.visibility_note)}</div>
      <div class="pane-col-body">${cards.join("")}</div>
    </section>
  `;
}
