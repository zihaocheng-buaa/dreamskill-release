import {
  copyText,
  escapeHtml,
  renderBadge,
  renderJsonPre,
  renderMarkdown,
  renderShell,
  sessionKindLabel,
  sessionKindVariant,
} from "./renderers.js";

export function createDatasetView(container, callbacks) {
  const state = {
    summary: null,
    userId: null,
    userView: null,
    sessionId: null,
    sessionView: null,
    phaseFilter: "all",
    searchText: "",
    returnSessionId: null,
  };

  function allOrderedSessions() {
    if (!state.userView) return [];
    return [...state.userView.learning_sessions, ...state.userView.terminal_sessions];
  }

  function filteredSessions(list) {
    const q = state.searchText.trim().toLowerCase();
    return list.filter((item) => {
      if (!q) return true;
      return (
        item.session_id.toLowerCase().includes(q) ||
        item.session_kind.toLowerCase().includes(q) ||
        item.prompt_preview.toLowerCase().includes(q)
      );
    });
  }

  function renderSessionRow(item, indexLabel) {
    const selected = item.session_id === state.sessionId ? " is-selected" : "";
    const toolTag = item.tool_count > 0 ? renderBadge(`${item.tool_count} 工具`, "pa") : "";
    const persTag = item.personalization_count > 0 ? renderBadge(`个性化 ${item.personalization_count}`, "user") : "";
    const prefix = indexLabel ? `<span class="mono tabular">${indexLabel}</span> ` : "";
    return `
      <button type="button" class="session-item${selected}" data-session-id="${escapeHtml(item.session_id)}">
        <div class="session-item-top">
          <span class="session-item-id">${prefix}${escapeHtml(item.session_id)}</span>
          ${renderBadge(sessionKindLabel(item.session_kind), sessionKindVariant(item.session_kind))}
        </div>
        <div class="session-item-preview">${escapeHtml(item.prompt_preview)}</div>
        <div class="session-item-meta">
          ${renderBadge(`验收 ${item.rubric_count}`)}
          ${persTag}
          ${toolTag}
        </div>
      </button>
    `;
  }

  function renderRail() {
    const s = state.summary;
    const uv = state.userView;
    const userOptions = s.users
      .map((u) => {
        const sel = u.user_id === state.userId ? " selected" : "";
        return `<option value="${escapeHtml(u.user_id)}"${sel}>${escapeHtml(u.user_id)}（${u.learning_count} 学习 / ${u.terminal_count} 终测）</option>`;
      })
      .join("");

    const learnList = uv ? filteredSessions(uv.learning_sessions) : [];
    const termList = uv ? filteredSessions(uv.terminal_sessions) : [];
    const showLearn = state.phaseFilter === "all" || state.phaseFilter === "learning";
    const showTerm = state.phaseFilter === "all" || state.phaseFilter === "terminal";

    const learnHtml = showLearn
      ? `
        <div class="phase-group">
          <div class="phase-heading"><span>Learning Sessions（有序）</span><span class="tabular">${learnList.length}</span></div>
          ${learnList.length ? learnList.map((item, idx) => renderSessionRow(item, String(idx + 1).padStart(2, "0"))).join("") : '<div class="mono">无匹配学习场次</div>'}
        </div>
      `
      : "";

    const termHtml = showTerm
      ? `
        <div class="phase-group">
          <div class="phase-heading"><span>Terminal Sessions（独立）</span><span class="tabular">${termList.length}</span></div>
          ${termList.length ? termList.map((item) => renderSessionRow(item, "")).join("") : '<div class="mono">无匹配终测场次</div>'}
        </div>
      `
      : "";

    return `
      <aside class="rail" aria-label="用户与会话列表">
        <div class="rail-meta">
          <div class="rail-stats">
            ${renderBadge(`Level ${s.resolved_level}`, "pa")}
            ${renderBadge(`${s.user_count} 用户`)}
            ${renderBadge(`${s.learning_session_count} 学习`)}
            ${renderBadge(`${s.terminal_session_count} 终测`)}
          </div>
          <div class="rail-path" title="${escapeHtml(s.path)}">${escapeHtml(s.path)}</div>
        </div>
        <div class="rail-controls">
          <label class="sr-only" for="ds-user-select">选择 User</label>
          <select id="ds-user-select" class="select-ctrl">${userOptions}</select>
          <input id="ds-search-input" class="text-input" type="search" placeholder="筛选 session_id 或首问关键词…" value="${escapeHtml(state.searchText)}">
          <div class="filter-chips" role="group" aria-label="阶段筛选">
            <button type="button" class="chip-btn${state.phaseFilter === "all" ? " is-active" : ""}" data-phase="all">全部</button>
            <button type="button" class="chip-btn${state.phaseFilter === "learning" ? " is-active" : ""}" data-phase="learning">Learning</button>
            <button type="button" class="chip-btn${state.phaseFilter === "terminal" ? " is-active" : ""}" data-phase="terminal">Terminal</button>
          </div>
        </div>
        ${learnHtml}
        ${termHtml}
      </aside>
    `;
  }

  function renderRubricItems(items) {
    return items
      .map((item) => {
        const catBadge =
          item.category === "personalization"
            ? renderBadge("个性化", "user")
            : renderBadge("任务", "");
        const modeBadge =
          item.mode === "avoid"
            ? renderBadge("克制 avoid", "warn")
            : item.mode === "apply"
              ? renderBadge("应用 apply", "pa")
              : "";
        const condHtml = item.applies_when
          ? `<div class="rubric-cond"><strong>适用条件：</strong>${escapeHtml(item.applies_when)}</div>`
          : "";
        const sourcesHtml = item.source_sessions.length
          ? `
            <div class="source-links">
              <span class="rubric-cond">来源学习场：</span>
              ${item.source_sessions
                .map(
                  (src) =>
                    `<button type="button" class="source-link-btn" data-jump-session="${escapeHtml(src.session_id)}" title="${escapeHtml(src.prompt_preview)}">${escapeHtml(src.session_id)}</button>`
                )
                .join("")}
            </div>
          `
          : "";
        return `
          <div class="rubric-card" data-item-id="${escapeHtml(item.item_id)}">
            <div class="rubric-card-top">
              ${catBadge}
              ${modeBadge}
            </div>
            <div class="rubric-req">${escapeHtml(item.requirement)}</div>
            ${condHtml}
            ${sourcesHtml}
          </div>
        `;
      })
      .join("");
  }

  function renderSecondaryShells(shells, essentialItems = []) {
    const blocks = [];

    if (essentialItems.length) {
      blocks.push(
        renderShell(
          "验收条目编号索引（item_id）",
          `${essentialItems.length} 项`,
          `<ul class="clean-list">${essentialItems
            .map((it) => `<li><span class="mono">${escapeHtml(it.item_id)}</span> · ${escapeHtml(it.requirement)}</li>`)
            .join("")}</ul>`
        )
      );
    }

    if (shells.active_facts.length) {
      blocks.push(
        renderShell(
          "有效背景事实（active_facts · 评测侧）",
          `${shells.active_facts.length} 条`,
          `<ul class="clean-list">${shells.active_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>`
        )
      );
    }
    if (shells.on_demand_facts.length) {
      blocks.push(
        renderShell(
          "被问及时可提供的事实（on_demand_facts · 模拟用户）",
          `${shells.on_demand_facts.length} 条`,
          `<ul class="clean-list">${shells.on_demand_facts.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>`
        )
      );
    }
    if (shells.withdrawn_facts.length) {
      blocks.push(
        renderShell(
          "撤回事实与处理规则（withdrawn_facts · 仅误用时触发）",
          `${shells.withdrawn_facts.length} 条`,
          shells.withdrawn_facts
            .map(
              (w) =>
                `<div class="withdrawn-row"><div><strong>已撤回：</strong>${escapeHtml(w.fact)}</div><div><strong>规则：</strong>${escapeHtml(w.rule)}</div></div>`
            )
            .join(""),
          { badgeVariant: "fail" }
        )
      );
    }
    if (shells.teaching_notes.length) {
      blocks.push(
        renderShell(
          "学习阶段提示（teaching_note · 仅 Rubric Check）",
          `${shells.teaching_notes.length} 条`,
          shells.teaching_notes
            .map(
              (n) =>
                `<div class="rubric-card"><div class="mono">${escapeHtml(n.item_id)}</div><div>${escapeHtml(n.teaching_note)}</div></div>`
            )
            .join("")
        )
      );
    }
    if (shells.raw_user_utterances.length) {
      blocks.push(
        renderShell(
          "用户说话风格样例（raw_user_utterances）",
          `${shells.raw_user_utterances.length} 条`,
          `<ul class="clean-list">${shells.raw_user_utterances.map((u) => `<li>${escapeHtml(u)}</li>`).join("")}</ul>`
        )
      );
    }
    if (shells.tool_specs.length) {
      blocks.push(
        renderShell(
          "L3 公开工具定义与参数 Schema（PA 可见）",
          `${shells.tool_specs.length} 个工具`,
          shells.tool_specs
            .map(
              (t) =>
                `<div class="rubric-card"><div class="mono"><strong>${escapeHtml(t.name)}</strong></div><div>${escapeHtml(t.description)}</div>${renderJsonPre(t.parameters)}</div>`
            )
            .join(""),
          { badgeVariant: "pa" }
        )
      );
    }
    if (shells.tool_env) {
      blocks.push(
        renderShell(
          `L3 私有工具沙箱初始环境（${shells.tool_env.backend} · 仅观察者可见）`,
          shells.tool_env.backend,
          renderJsonPre(shells.tool_env),
          { badgeVariant: "user" }
        )
      );
    }
    if (!blocks.length) {
      return "";
    }
    return `
      <div class="shells-stack">
        <div class="section-kicker" style="padding: 2px 2px 0;">可展开次要信息与本场私有材料</div>
        ${blocks.join("")}
      </div>
    `;
  }

  function renderMainCanvas() {
    const sv = state.sessionView;
    if (!sv) {
      return `
        <div class="empty-state">
          <h3>选择一场 Session 查看详情</h3>
          <p>左侧列出当前 User 的有序 Learning sessions 与独立 Terminal sessions。</p>
        </div>
      `;
    }
    const ess = sv.essential;
    const breadcrumb =
      state.returnSessionId && state.returnSessionId !== ess.session_id
        ? `
          <div class="breadcrumb-bar">
            <span>已从 <code>${escapeHtml(state.returnSessionId)}</code> 跳转查看来源学习场次</span>
            <button type="button" class="btn-secondary btn-sm" id="btn-return-origin">返回 ${escapeHtml(state.returnSessionId)}</button>
          </div>
        `
        : "";

    const replayButtons = sv.matching_runs.length
      ? sv.matching_runs
          .slice(0, 3)
          .map(
            (r) =>
              `<button type="button" class="btn-primary btn-sm" data-open-run="${escapeHtml(r.path)}">查看回放 · ${escapeHtml(r.system_name || r.label)}</button>`
          )
          .join("")
      : "";

    const toolsSummary = ess.tool_names.length
      ? `
        <div>
          <div class="section-kicker">本场可用工具（${escapeHtml(ess.tool_backend || "L3")} · ${ess.tool_names.length} 个）</div>
          <div class="tool-pills">${ess.tool_names.map((name) => renderBadge(name, "pa")).join("")}</div>
        </div>
      `
      : "";

    return `
      <div class="canvas-col">
        ${breadcrumb}
        <section class="sheet-card">
          <div class="sheet-header">
            <div class="sheet-title-group">
              <div class="session-item-meta">
                ${renderBadge(ess.phase === "learning" ? "Learning" : "Terminal", ess.phase === "learning" ? "user" : "pa")}
                ${renderBadge(sessionKindLabel(ess.session_kind), sessionKindVariant(ess.session_kind))}
                ${renderBadge(`Level ${sv.resolved_level}`)}
                ${ess.tool_backend ? renderBadge(`Backend: ${ess.tool_backend}`, "pa") : ""}
              </div>
              <h1 class="sheet-title mono">${escapeHtml(ess.session_id)}</h1>
            </div>
            <div class="sheet-actions">
              <button type="button" class="btn-secondary btn-sm" id="btn-copy-sid">复制 ID</button>
              ${replayButtons}
            </div>
          </div>
        </section>

        <div class="essential-grid">
          <section class="sheet-card is-pa">
            <div class="section-head">
              <span class="section-kicker">公开首问（initial_prompt）</span>
              ${renderBadge("PA 可见", "pa")}
            </div>
            <div class="prose-body">${renderMarkdown(ess.initial_prompt)}</div>
            ${toolsSummary}
          </section>

          <section class="sheet-card is-observer">
            <div class="section-head">
              <span class="section-kicker">本场目标与验收要求（Rubric）</span>
              ${renderBadge("仅观察者 / 评测侧可见", "user")}
            </div>
            <div class="goal-block">
              <div class="goal-label">任务目标（task_goal）</div>
              <div>${escapeHtml(ess.task_goal)}</div>
            </div>
            <div class="rubric-list">${renderRubricItems(ess.rubric_items)}</div>
          </section>
        </div>

        ${renderSecondaryShells(sv.secondary_shells, ess.rubric_items)}
      </div>
    `;
  }

  function render({ preserveRailScroll = false } = {}) {
    if (!state.summary) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>尚未加载数据集</h3>
          <p>请从顶部下拉列表选择预设数据集，或点击「切换路径…」浏览服务器目录。</p>
        </div>
      `;
      return;
    }
    const prevRailScroll = preserveRailScroll ? container.querySelector(".rail")?.scrollTop || 0 : 0;
    container.innerHTML = `
      <div class="dataset-layout">
        ${renderRail()}
        <div id="ds-canvas-slot">${renderMainCanvas()}</div>
      </div>
    `;
    if (preserveRailScroll) {
      const nextRail = container.querySelector(".rail");
      if (nextRail) nextRail.scrollTop = prevRailScroll;
    }
    bindRailEvents();
    bindCanvasEvents();
  }

  function updateSessionOnly() {
    const slot = container.querySelector("#ds-canvas-slot");
    const rail = container.querySelector(".rail");
    if (!slot || !rail) {
      render({ preserveRailScroll: true });
      return;
    }
    rail.querySelectorAll("[data-session-id]").forEach((btn) => {
      btn.classList.toggle("is-selected", btn.dataset.sessionId === state.sessionId);
    });
    slot.innerHTML = renderMainCanvas();
    bindCanvasEvents();
  }

  function bindRailEvents() {
    const userSel = container.querySelector("#ds-user-select");
    if (userSel) {
      userSel.addEventListener("change", () => {
        state.returnSessionId = null;
        callbacks.onSelectUser(userSel.value);
      });
    }
    const searchInput = container.querySelector("#ds-search-input");
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        state.searchText = searchInput.value;
        const pos = searchInput.selectionStart;
        render({ preserveRailScroll: true });
        const nextInput = container.querySelector("#ds-search-input");
        if (nextInput) {
          nextInput.focus();
          if (pos !== null) nextInput.setSelectionRange(pos, pos);
        }
      });
    }
    container.querySelectorAll("[data-phase]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.phaseFilter = btn.dataset.phase;
        render({ preserveRailScroll: false });
      });
    });
    container.querySelectorAll("[data-session-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.returnSessionId = null;
        callbacks.onSelectSession(btn.dataset.sessionId);
      });
    });
  }

  function bindCanvasEvents() {
    const slot = container.querySelector("#ds-canvas-slot") || container;
    slot.querySelectorAll("[data-jump-session]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.returnSessionId = state.sessionId;
        callbacks.onSelectSession(btn.dataset.jumpSession);
      });
    });
    const returnBtn = slot.querySelector("#btn-return-origin");
    if (returnBtn) {
      returnBtn.addEventListener("click", () => {
        const target = state.returnSessionId;
        state.returnSessionId = null;
        if (target) callbacks.onSelectSession(target);
      });
    }
    const copyBtn = slot.querySelector("#btn-copy-sid");
    if (copyBtn && state.sessionView) {
      copyBtn.addEventListener("click", () => {
        copyText(`${state.userId}/${state.sessionView.essential.session_id}`, copyBtn);
      });
    }
    slot.querySelectorAll("[data-open-run]").forEach((btn) => {
      btn.addEventListener("click", () => {
        callbacks.onJumpToReplay(btn.dataset.openRun, state.userId, state.sessionId);
      });
    });
  }

  return {
    setDataset(summary) {
      state.summary = summary;
      state.userId = null;
      state.userView = null;
      state.sessionId = null;
      state.sessionView = null;
      state.returnSessionId = null;
      render({ preserveRailScroll: false });
    },
    setUser(userId, userView) {
      state.userId = userId;
      state.userView = userView;
      render({ preserveRailScroll: false });
    },
    setSession(sessionId, sessionView) {
      state.sessionId = sessionId;
      state.sessionView = sessionView;
      updateSessionOnly();
    },
    stepSession(delta) {
      const list = allOrderedSessions();
      if (!list.length) return;
      const idx = list.findIndex((s) => s.session_id === state.sessionId);
      const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(list.length - 1, idx + delta));
      if (list[nextIdx] && list[nextIdx].session_id !== state.sessionId) {
        state.returnSessionId = null;
        callbacks.onSelectSession(list[nextIdx].session_id);
      }
    },
    getSelection() {
      return { userId: state.userId, sessionId: state.sessionId };
    },
  };
}
