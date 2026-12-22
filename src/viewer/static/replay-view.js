import { escapeHtml, renderBadge, verdictVariant } from "./renderers.js";
import {
  judgeModeLabel,
  judgeModeVariant,
  renderConversationStream,
  renderPaWorkspace,
  renderUserWorkspace,
} from "./replay-panes.js";

function sessionStatusGlyph(status) {
  if (status === "completed") return "✓";
  if (status === "incomplete") return "◐";
  return "○";
}

function actorLabel(actor) {
  if (actor === "pa") return "PA";
  if (actor === "user") return "User";
  if (actor === "evaluator") return "评测";
  return "系统";
}

function actorVariant(actor) {
  if (actor === "pa") return "pa";
  if (actor === "user" || actor === "evaluator") return "user";
  return "";
}

function computeTurnAnchors(events) {
  if (!events.length) return [];
  const anchors = new Set([0, events.length - 1]);
  const lastDialogByTurn = new Map();
  for (const ev of events) {
    if (
      ev.turn >= 1 &&
      (ev.kind === "tool_call" ||
        ev.kind === "assistant_reply" ||
        ev.kind === "rubric_check" ||
        ev.kind === "user_reply")
    ) {
      lastDialogByTurn.set(ev.turn, ev.index);
    }
  }
  for (const idx of lastDialogByTurn.values()) {
    anchors.add(idx);
  }
  return Array.from(anchors).sort((a, b) => a - b);
}

export function createReplayView(container, callbacks) {
  const state = {
    run: null,
    timeline: null,
    cursorState: null,
    userId: null,
    sessionId: null,
    cursor: 0,
    rightTab: "rubric_check",
    mobilePane: "chat",
    eventListOpen: false,
    inlineError: "",
  };

  let viewEpoch = 0;

  function currentUserEntry() {
    if (!state.run?.users?.length) return null;
    return state.run.users.find((u) => u.user_id === state.userId) || state.run.users[0];
  }

  function invokeCallback(fn, ...args) {
    state.inlineError = "";
    const callEpoch = viewEpoch;
    try {
      const res = fn(...args);
      if (res && typeof res.catch === "function") {
        res.catch((err) => {
          if (callEpoch !== viewEpoch || err?.stale) return;
          state.inlineError = err?.message || "请求失败";
          render();
        });
      }
    } catch (err) {
      if (callEpoch !== viewEpoch || err?.stale) return;
      state.inlineError = err?.message || "操作失败";
      render();
    }
  }

  function renderSessionOptions(userEntry) {
    if (!userEntry || !userEntry.sessions.length) {
      return '<option value="">无计划场次</option>';
    }
    const events = state.timeline?.events || [];
    const reachedEnd = events.slice(0, state.cursor + 1).some((ev) => ev.kind === "session_end");
    const learning = userEntry.sessions.filter((s) => s.phase === "learning");
    const terminal = userEntry.sessions.filter((s) => s.phase === "terminal");
    const fmtOpt = (s) => {
      const sel = s.session_id === state.sessionId ? " selected" : "";
      const parts = [
        `${sessionStatusGlyph(s.status)} ${s.session_id}`,
        `${s.turns}轮`,
      ];
      if (s.outcome && (s.session_id !== state.sessionId || reachedEnd)) parts.push(s.outcome);
      if (s.tool_call_count > 0) parts.push(`${s.tool_call_count}工具`);
      if (s.has_learning_update) parts.push("学习更新");
      return `<option value="${escapeHtml(s.session_id)}"${sel}>${escapeHtml(parts.join(" · "))}</option>`;
    };
    const groups = [];
    if (learning.length) {
      groups.push(`<optgroup label="Learning (${learning.length})">${learning.map(fmtOpt).join("")}</optgroup>`);
    }
    if (terminal.length) {
      groups.push(`<optgroup label="Terminal (${terminal.length})">${terminal.map(fmtOpt).join("")}</optgroup>`);
    }
    return groups.join("");
  }

  function renderHeader() {
    const run = state.run;
    const userEntry = currentUserEntry();
    const events = state.timeline?.events || [];
    const total = events.length;
    const curEv = state.cursorState?.current_event || events[state.cursor] || null;
    const canJumpDataset = Boolean(run.dataset_bound && run.dataset_source_path && state.userId && state.sessionId);

    const userOptions = run.users
      .map((u) => {
        const sel = u.user_id === userEntry?.user_id ? " selected" : "";
        const txt = `${u.user_id}（学习 ${u.completed_learning}/${u.planned_learning} · 终测 ${u.completed_terminal}/${u.planned_terminal}）`;
        return `<option value="${escapeHtml(u.user_id)}"${sel}>${escapeHtml(txt)}</option>`;
      })
      .join("");

    const datasetWarn =
      run.dataset_bound === false || run.dataset_warning
        ? `
          <div class="warn-strip" role="status">
            <span>${escapeHtml(run.dataset_warning || "当前运行未关联数据集，私有材料与协议输入还原不可用。")}</span>
            <button type="button" class="btn-secondary btn-sm" data-rebind-dataset="1">手动绑定数据集…</button>
          </div>
        `
        : "";

    const runningNotice =
      run.run_status === "running"
        ? `
          <div class="warn-strip" role="status">
            <span>当前运行状态为 <strong>running</strong>（尚未封存），已按计划列出全部用户与场次，不伪造未落盘轨迹。</span>
          </div>
        `
        : "";

    const runErrorNotice = run.error
      ? `<div class="inline-error">运行错误：${escapeHtml(run.error)}</div>`
      : "";

    const inlineErr = state.inlineError
      ? `<div class="inline-error">${escapeHtml(state.inlineError)}</div>`
      : "";

    const stepText = total
      ? `步骤 ${state.cursor + 1} / ${total} · ${curEv ? curEv.title : ""}`
      : "暂无时间线事件";

    const eventRows = events
      .map((ev) => {
        const isCur = ev.index === state.cursor;
        const isFuture = ev.index > state.cursor;
        const summaryText = isFuture ? "尚未到达（点击跳至此步）" : ev.summary;
        const statusBadge = !isFuture && ev.status !== "neutral" ? renderBadge(ev.status, verdictVariant(ev.status)) : "";
        return `
          <button type="button" class="event-row-btn${isCur ? " is-current" : ""}" data-jump-cursor="${ev.index}">
            <span class="event-row-main">
              <span class="mono tabular">#${ev.index + 1}</span>
              ${renderBadge(actorLabel(ev.actor), actorVariant(ev.actor))}
              <span>${escapeHtml(ev.title)}</span>
              <span class="event-row-summary">${escapeHtml(summaryText)}</span>
            </span>
            ${statusBadge}
          </button>
        `;
      })
      .join("");

    const eventListShell = total
      ? `
        <details id="replay-event-list-shell" class="shell-box"${state.eventListOpen ? " open" : ""}>
          <summary>
            <span class="shell-summary-left">事件时间线清单</span>
            ${renderBadge(`${total} 步`, "pa")}
          </summary>
          <div class="shell-body">
            <div class="event-list-inline">${eventRows}</div>
          </div>
        </details>
      `
      : "";

    return `
      <header class="replay-header">
        <div class="replay-controls-row">
          <div class="pill-row">
            ${renderBadge(`Level ${run.level}`, "pa")}
            ${renderBadge(run.system_name || "unspecified")}
            ${renderBadge(run.run_status, verdictVariant(run.run_status))}
            ${renderBadge(judgeModeLabel(run.judge_mode), judgeModeVariant(run.judge_mode))}
            ${userEntry?.state_uncertain ? renderBadge("state_uncertain", "warn") : ""}
          </div>
          <div class="replay-selects">
            <label class="sr-only" for="replay-user-select">选择 User</label>
            <select id="replay-user-select" class="select-ctrl">${userOptions || '<option value="">无用户</option>'}</select>
            <label class="sr-only" for="replay-session-select">选择 Session</label>
            <select id="replay-session-select" class="select-ctrl">${renderSessionOptions(userEntry)}</select>
            ${
              canJumpDataset
                ? '<button type="button" id="btn-jump-dataset" class="btn-secondary btn-sm">在数据集查看本场</button>'
                : ""
            }
          </div>
        </div>
        ${datasetWarn}
        ${runningNotice}
        ${runErrorNotice}
        ${inlineErr}
        <div class="scrubber-row" aria-label="时间线游标控制">
          <div class="scrubber-controls">
            <button type="button" class="btn-secondary btn-sm" data-nav="start"${state.cursor <= 0 || !total ? " disabled" : ""}>« 开头</button>
            <button type="button" class="btn-secondary btn-sm" data-nav="prev"${state.cursor <= 0 || !total ? " disabled" : ""}>‹ 上一步</button>
            <button type="button" class="btn-primary btn-sm" data-nav="next"${state.cursor >= total - 1 || !total ? " disabled" : ""}>下一步 ›</button>
            <button type="button" class="btn-secondary btn-sm" data-nav="next-turn"${state.cursor >= total - 1 || !total ? " disabled" : ""}>下一轮 »</button>
            <button type="button" class="btn-secondary btn-sm" data-nav="end"${state.cursor >= total - 1 || !total ? " disabled" : ""}>末尾 »|</button>
          </div>
          <input
            type="range"
            id="replay-scrubber"
            class="scrubber-range"
            min="0"
            max="${Math.max(0, total - 1)}"
            value="${Math.min(state.cursor, Math.max(0, total - 1))}"
            aria-label="拖动切换事件游标"
            ${total <= 1 ? "disabled" : ""}
          >
          <span id="replay-step-badge" class="badge tabular ${curEv && curEv.status !== "neutral" ? `badge-${verdictVariant(curEv.status)}` : "badge-pa"}">${escapeHtml(stepText)}</span>
        </div>
        ${eventListShell}
      </header>
    `;
  }

  function renderMobilePaneTabs() {
    const tabs = [
      { id: "chat", label: "公开对话" },
      { id: "pa", label: "左 · PA 工作区" },
      { id: "user", label: "右 · User & 评测" },
    ];
    return `
      <div class="mobile-pane-tabs" role="tablist" aria-label="窄屏切换工作区栏">
        ${tabs
          .map(
            (t) =>
              `<button type="button" class="chip-btn${state.mobilePane === t.id ? " is-active" : ""}" role="tab" aria-selected="${state.mobilePane === t.id}" data-mobile-pane="${t.id}">${t.label}</button>`
          )
          .join("")}
      </div>
    `;
  }

  function render() {
    if (!state.run) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>尚未加载评测运行</h3>
          <p>请从顶部下拉列表选择评测运行目录，或点击「切换运行…」浏览服务器路径。</p>
        </div>
      `;
      return;
    }

    const bodyHtml = state.cursorState
      ? `
        ${renderMobilePaneTabs()}
        <div class="replay-grid">
          ${renderPaWorkspace(state.cursorState, state.mobilePane)}
          ${renderConversationStream(state.cursorState, state.timeline, state.mobilePane)}
          ${renderUserWorkspace(state.cursorState, state.rightTab, state.mobilePane)}
        </div>
      `
      : '<div class="empty-state"><h3>正在加载场次时间线…</h3><p>选择用户与场次后将同步展开三栏回放视图。</p></div>';

    container.innerHTML = `${renderHeader()}${bodyHtml}`;
    bindEvents();
  }

  function stepEvent(delta) {
    const total = state.timeline?.events?.length || 0;
    if (!total) return;
    const next = Math.max(0, Math.min(total - 1, state.cursor + delta));
    if (next !== state.cursor) {
      invokeCallback(callbacks.onSelectCursor, next);
    }
  }

  function stepTurn(delta) {
    const events = state.timeline?.events || [];
    if (!events.length) return;
    const anchors = computeTurnAnchors(events);
    let target = state.cursor;
    if (delta > 0) {
      const next = anchors.find((idx) => idx > state.cursor);
      target = next !== undefined ? next : events.length - 1;
    } else if (delta < 0) {
      const prevList = anchors.filter((idx) => idx < state.cursor);
      target = prevList.length ? prevList[prevList.length - 1] : 0;
    }
    if (target !== state.cursor) {
      invokeCallback(callbacks.onSelectCursor, target);
    }
  }

  function jumpEdge(edge) {
    const total = state.timeline?.events?.length || 0;
    if (!total) return;
    const target = edge === "start" ? 0 : total - 1;
    if (target !== state.cursor) {
      invokeCallback(callbacks.onSelectCursor, target);
    }
  }

  function stepSession(delta) {
    const userEntry = currentUserEntry();
    const list = userEntry?.sessions || [];
    if (!list.length) return;
    const idx = list.findIndex((s) => s.session_id === state.sessionId);
    const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(list.length - 1, idx + delta));
    if (list[nextIdx] && list[nextIdx].session_id !== state.sessionId) {
      invokeCallback(callbacks.onSelectSession, list[nextIdx].session_id);
    }
  }

  function bindEvents() {
    const userSel = container.querySelector("#replay-user-select");
    if (userSel) {
      userSel.addEventListener("change", () => {
        if (userSel.value) invokeCallback(callbacks.onSelectUser, userSel.value);
      });
    }
    const sessSel = container.querySelector("#replay-session-select");
    if (sessSel) {
      sessSel.addEventListener("change", () => {
        if (sessSel.value) invokeCallback(callbacks.onSelectSession, sessSel.value);
      });
    }
    const jumpDsBtn = container.querySelector("#btn-jump-dataset");
    if (jumpDsBtn && state.run?.dataset_source_path) {
      jumpDsBtn.addEventListener("click", () => {
        invokeCallback(callbacks.onJumpToDataset, state.run.dataset_source_path, state.userId, state.sessionId);
      });
    }
    container.querySelectorAll("[data-rebind-dataset]").forEach((btn) => {
      btn.addEventListener("click", () => invokeCallback(callbacks.onRebindDataset));
    });
    container.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.dataset.nav;
        if (action === "start") jumpEdge("start");
        else if (action === "prev") stepEvent(-1);
        else if (action === "next") stepEvent(1);
        else if (action === "next-turn") stepTurn(1);
        else if (action === "end") jumpEdge("end");
      });
    });

    const scrubber = container.querySelector("#replay-scrubber");
    const stepBadge = container.querySelector("#replay-step-badge");
    if (scrubber) {
      scrubber.addEventListener("input", () => {
        const idx = Number(scrubber.value);
        const events = state.timeline?.events || [];
        const preview = events[idx];
        if (stepBadge && preview) {
          stepBadge.textContent = `步骤 ${idx + 1} / ${events.length} · ${preview.title}`;
        }
      });
      scrubber.addEventListener("change", () => {
        const idx = Number(scrubber.value);
        if (!Number.isNaN(idx) && idx !== state.cursor) {
          invokeCallback(callbacks.onSelectCursor, idx);
        }
      });
    }

    const listShell = container.querySelector("#replay-event-list-shell");
    if (listShell) {
      listShell.addEventListener("toggle", () => {
        state.eventListOpen = listShell.open;
      });
    }

    container.querySelectorAll("[data-jump-cursor]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.jumpCursor);
        if (!Number.isNaN(idx) && idx !== state.cursor) {
          invokeCallback(callbacks.onSelectCursor, idx);
        }
      });
    });

    container.querySelectorAll("[data-right-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rightTab = btn.dataset.rightTab;
        render();
      });
    });

    container.querySelectorAll("[data-mobile-pane]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mobilePane = btn.dataset.mobilePane;
        render();
      });
    });

    container.querySelectorAll("[data-jump-run-session]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetSid = btn.dataset.jumpRunSession;
        const userEntry = currentUserEntry();
        if (targetSid && userEntry?.sessions?.some((s) => s.session_id === targetSid)) {
          invokeCallback(callbacks.onSelectSession, targetSid);
        }
      });
    });

    container.querySelectorAll("[data-inspect-rubric-event]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        state.rightTab = "rubric_check";
        state.mobilePane = "user";
        const targetTurn = Number(btn.dataset.inspectRubricTurn);
        const targetEvent = Number(btn.dataset.inspectRubricEvent);
        const shownTurn = state.cursorState?.user_workspace?.rubric_check?.turn;
        if (!Number.isNaN(targetEvent) && targetTurn !== shownTurn) {
          invokeCallback(callbacks.onSelectCursor, targetEvent);
        } else {
          render();
        }
      });
    });
  }

  render();

  return {
    setRun(run) {
      viewEpoch += 1;
      state.run = run;
      state.timeline = null;
      state.cursorState = null;
      state.userId = run?.users?.[0]?.user_id || null;
      state.sessionId = run?.users?.[0]?.sessions?.[0]?.session_id || null;
      state.cursor = 0;
      state.inlineError = "";
      render();
    },
    setSelectedUser(userId, preferredSessionId = null) {
      viewEpoch += 1;
      state.userId = userId;
      const entry = state.run?.users?.find((u) => u.user_id === userId) || null;
      state.sessionId =
        preferredSessionId && entry?.sessions?.some((s) => s.session_id === preferredSessionId)
          ? preferredSessionId
          : entry?.sessions?.[0]?.session_id || null;
      state.timeline = null;
      state.cursorState = null;
      state.cursor = 0;
      state.inlineError = "";
      render();
    },
    setTimeline(timeline) {
      if (state.run && timeline && timeline.run_id !== state.run.run_id) return;
      viewEpoch += 1;
      state.timeline = timeline;
      state.userId = timeline?.user_id || state.userId;
      state.sessionId = timeline?.session_id || state.sessionId;
      state.cursor = 0;
      state.cursorState = null;
      state.inlineError = "";
      render();
    },
    setCursorState(cursorState) {
      if (state.run && cursorState && cursorState.run_id !== state.run.run_id) return;
      if (
        state.timeline &&
        cursorState &&
        (cursorState.user_id !== state.timeline.user_id || cursorState.session_id !== state.timeline.session_id)
      ) {
        return;
      }
      state.cursorState = cursorState;
      state.userId = cursorState?.user_id || state.userId;
      state.sessionId = cursorState?.session_id || state.sessionId;
      state.cursor = cursorState?.cursor ?? 0;
      state.inlineError = "";
      render();
    },
    stepEvent,
    stepTurn,
    jumpEdge,
    stepSession,
  };
}
