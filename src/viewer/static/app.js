import { createDatasetView } from "./dataset-view.js";
import { createPathDialogController } from "./path-dialog.js";
import { createReplayView } from "./replay-view.js";
import { escapeHtml } from "./renderers.js";

const api = {
  async request(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({ code: "invalid_response", message: "服务返回了无效响应" }));
    if (!resp.ok) {
      const err = new Error(data.message || `HTTP ${resp.status}`);
      err.status = resp.status;
      err.code = data.code || "http_error";
      err.details = data.details || {};
      throw err;
    }
    return data;
  },
  presets(refresh = false) {
    return api.request(`/api/presets${refresh ? "?refresh=1" : ""}`);
  },
  listDir(path) {
    const qs = path ? `?path=${encodeURIComponent(path)}` : "";
    return api.request(`/api/fs/list${qs}`);
  },
  openDataset(path, level = null) {
    const body = level === null ? { path } : { path, level };
    return api.request("/api/datasets/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },
  getDatasetUser(sourceId, userId) {
    return api.request(`/api/datasets/${encodeURIComponent(sourceId)}/users/${encodeURIComponent(userId)}`);
  },
  getDatasetSession(sourceId, userId, sessionId) {
    return api.request(
      `/api/datasets/${encodeURIComponent(sourceId)}/users/${encodeURIComponent(userId)}/sessions/${encodeURIComponent(sessionId)}`
    );
  },
  openRun(path, datasetPath = null) {
    const body = datasetPath ? { path, dataset_path: datasetPath } : { path };
    return api.request("/api/runs/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },
  getTimeline(runId, userId, sessionId) {
    return api.request(
      `/api/runs/${encodeURIComponent(runId)}/users/${encodeURIComponent(userId)}/sessions/${encodeURIComponent(sessionId)}/timeline`
    );
  },
  getCursorState(runId, userId, sessionId, cursor) {
    return api.request(
      `/api/runs/${encodeURIComponent(runId)}/users/${encodeURIComponent(userId)}/sessions/${encodeURIComponent(sessionId)}/state?cursor=${cursor}`
    );
  },
};

const appState = {
  mode: "dataset",
  presets: null,
  dataset: null,
  datasetUserId: null,
  datasetSessionId: null,
  run: null,
  runUserId: null,
  runSessionId: null,
  timeline: null,
  cursor: 0,
  lastKeyG: 0,
};

const reqSeq = {
  dataset: 0,
  datasetUser: 0,
  datasetSession: 0,
  run: 0,
  runUser: 0,
  runSession: 0,
  cursor: 0,
};

const elTabDataset = document.getElementById("tab-dataset");
const elTabReplay = document.getElementById("tab-replay");
const elDatasetPicker = document.getElementById("dataset-picker-group");
const elRunPicker = document.getElementById("run-picker-group");
const elDatasetSelect = document.getElementById("dataset-preset-select");
const elRunSelect = document.getElementById("run-preset-select");
const elBanner = document.getElementById("global-banner");
const elViewDataset = document.getElementById("view-dataset");
const elViewReplay = document.getElementById("view-replay");
const elShortcutsDialog = document.getElementById("shortcuts-dialog");
const elThemeBtn = document.getElementById("btn-theme");

function showBanner(message, kind = "warn") {
  if (!message) {
    elBanner.className = "banner is-hidden";
    elBanner.textContent = "";
    return;
  }
  elBanner.className = `banner is-${kind}`;
  elBanner.textContent = message;
}

function setMode(mode) {
  appState.mode = mode;
  const isDs = mode === "dataset";
  elTabDataset.classList.toggle("is-active", isDs);
  elTabDataset.setAttribute("aria-selected", String(isDs));
  elTabReplay.classList.toggle("is-active", !isDs);
  elTabReplay.setAttribute("aria-selected", String(!isDs));
  elDatasetPicker.classList.toggle("is-hidden", !isDs);
  elRunPicker.classList.toggle("is-hidden", isDs);
  elViewDataset.classList.toggle("is-hidden", !isDs);
  elViewReplay.classList.toggle("is-hidden", isDs);
}

const pathDialog = createPathDialogController({
  api,
  getState: () => appState,
  onLoadDataset: (path, opts) => loadDataset(path, opts),
  onLoadRun: (path, opts) => loadRun(path, opts),
});

const datasetView = createDatasetView(elViewDataset, {
  onSelectUser: (userId) => selectDatasetUser(userId),
  onSelectSession: (sessionId) => selectDatasetSession(sessionId),
  onJumpToReplay: (runPath, userId, sessionId) => jumpToReplay(runPath, userId, sessionId),
});

const replayView = createReplayView(elViewReplay, {
  onSelectUser: (userId) => selectRunUser(userId),
  onSelectSession: (sessionId) => selectRunSession(sessionId),
  onSelectCursor: (cursor) => loadCursorState(cursor),
  onJumpToDataset: (datasetPath, userId, sessionId) => jumpToDataset(datasetPath, userId, sessionId),
  onRebindDataset: () => pathDialog.open("rebind_dataset"),
});

function populatePresetSelects(presets) {
  elDatasetSelect.innerHTML = presets.datasets
    .map((d) => {
      const lvl = d.level ? `L${d.level} · ` : "";
      const def = d.is_default ? "（默认）" : "";
      return `<option value="${escapeHtml(d.path)}">${escapeHtml(`${lvl}${d.label}${def}`)}</option>`;
    })
    .join("");
  if (!presets.datasets.length) {
    elDatasetSelect.innerHTML = '<option value="">未发现预设数据集</option>';
  }

  elRunSelect.innerHTML = presets.runs
    .map((r) => {
      const sys = r.system_name || "unspecified";
      const tag = r.run_status === "running" ? " [running]" : "";
      return `<option value="${escapeHtml(r.path)}">${escapeHtml(`L${r.level ?? "?"} · ${sys} · ${r.label}${tag}`)}</option>`;
    })
    .join("");
  if (!presets.runs.length) {
    elRunSelect.innerHTML = '<option value="">未发现评测运行目录</option>';
  }
}

function ensureOptionSelected(selectEl, pathValue, label) {
  let exists = false;
  for (const opt of selectEl.options) {
    if (opt.value === pathValue) {
      exists = true;
      break;
    }
  }
  if (!exists && pathValue) {
    const opt = document.createElement("option");
    opt.value = pathValue;
    opt.textContent = label || pathValue;
    selectEl.prepend(opt);
  }
  selectEl.value = pathValue;
}

async function loadDataset(
  path,
  { level = null, targetUserId = null, targetSessionId = null, requireTarget = false } = {}
) {
  showBanner("");
  const dsToken = ++reqSeq.dataset;
  reqSeq.datasetUser += 1;
  reqSeq.datasetSession += 1;
  let summary;
  try {
    summary = await api.openDataset(path, level);
  } catch (err) {
    if (dsToken !== reqSeq.dataset) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (dsToken !== reqSeq.dataset) return false;
  appState.dataset = summary;
  ensureOptionSelected(elDatasetSelect, summary.path, `L${summary.resolved_level} · ${summary.path}`);
  datasetView.setDataset(summary);
  const hasTargetUser = Boolean(targetUserId && summary.users.some((u) => u.user_id === targetUserId));
  if (requireTarget && targetUserId && !hasTargetUser) {
    showBanner(`该数据集中不存在用户 ${targetUserId}，未自动切换至其他用户。`, "warn");
    return true;
  }
  const nextUser = hasTargetUser ? targetUserId : summary.users[0]?.user_id || null;
  if (nextUser) {
    await selectDatasetUser(nextUser, targetSessionId, { requirePreferred: requireTarget });
  }
  return true;
}

async function selectDatasetUser(userId, preferredSessionId = null, { requirePreferred = false } = {}) {
  if (!appState.dataset) return false;
  const dsToken = reqSeq.dataset;
  const userToken = ++reqSeq.datasetUser;
  reqSeq.datasetSession += 1;
  let userView;
  try {
    userView = await api.getDatasetUser(appState.dataset.source_id, userId);
  } catch (err) {
    if (dsToken !== reqSeq.dataset || userToken !== reqSeq.datasetUser) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (dsToken !== reqSeq.dataset || userToken !== reqSeq.datasetUser) return false;
  appState.datasetUserId = userId;
  datasetView.setUser(userId, userView);
  const all = [...userView.learning_sessions, ...userView.terminal_sessions];
  const hasPreferred = Boolean(preferredSessionId && all.some((s) => s.session_id === preferredSessionId));
  if (requirePreferred && preferredSessionId && !hasPreferred) {
    appState.datasetSessionId = null;
    datasetView.setSession(null, null);
    showBanner(`该数据集中不存在场次 ${preferredSessionId}，已停留在用户 ${userId} 列表。`, "warn");
    return true;
  }
  const nextSession = hasPreferred ? preferredSessionId : all[0]?.session_id || null;
  if (nextSession) {
    await selectDatasetSession(nextSession);
  } else {
    appState.datasetSessionId = null;
    datasetView.setSession(null, null);
  }
  return true;
}

async function selectDatasetSession(sessionId) {
  if (!appState.dataset || !appState.datasetUserId) return false;
  const dsToken = reqSeq.dataset;
  const userToken = reqSeq.datasetUser;
  const sessToken = ++reqSeq.datasetSession;
  let sessionView;
  try {
    sessionView = await api.getDatasetSession(appState.dataset.source_id, appState.datasetUserId, sessionId);
  } catch (err) {
    if (dsToken !== reqSeq.dataset || userToken !== reqSeq.datasetUser || sessToken !== reqSeq.datasetSession) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (dsToken !== reqSeq.dataset || userToken !== reqSeq.datasetUser || sessToken !== reqSeq.datasetSession) return false;
  appState.datasetSessionId = sessionId;
  datasetView.setSession(sessionId, sessionView);
  return true;
}

async function loadRun(
  path,
  { datasetPath = null, targetUserId = null, targetSessionId = null, requireTargetSession = false } = {}
) {
  showBanner("");
  const runToken = ++reqSeq.run;
  reqSeq.runUser += 1;
  reqSeq.runSession += 1;
  reqSeq.cursor += 1;
  let summary;
  try {
    summary = await api.openRun(path, datasetPath);
  } catch (err) {
    if (runToken !== reqSeq.run) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (runToken !== reqSeq.run) return false;
  appState.run = summary;
  ensureOptionSelected(elRunSelect, summary.path, `L${summary.level} · ${summary.system_name || "run"} · ${summary.path}`);
  replayView.setRun(summary);
  const hasTargetUser = Boolean(targetUserId && summary.users.some((u) => u.user_id === targetUserId));
  if (requireTargetSession && targetUserId && !hasTargetUser) {
    showBanner(`该运行中不包含用户 ${targetUserId}，未自动切换至其他用户。`, "warn");
    return true;
  }
  const nextUser = hasTargetUser ? targetUserId : summary.users[0]?.user_id || null;
  if (nextUser) {
    await selectRunUser(nextUser, targetSessionId, { requirePreferred: requireTargetSession });
  }
  return true;
}

async function selectRunUser(userId, preferredSessionId = null, { requirePreferred = false } = {}) {
  if (!appState.run) return false;
  const runToken = reqSeq.run;
  const userToken = ++reqSeq.runUser;
  reqSeq.runSession += 1;
  reqSeq.cursor += 1;
  appState.runUserId = userId;
  appState.runSessionId = null;
  appState.timeline = null;
  replayView.setSelectedUser(userId, preferredSessionId);
  const userEntry = appState.run.users.find((u) => u.user_id === userId);
  if (!userEntry) return false;
  const hasPreferred = Boolean(preferredSessionId && userEntry.sessions.some((s) => s.session_id === preferredSessionId));
  if (requirePreferred && preferredSessionId && !hasPreferred) {
    showBanner(`该运行中不包含场次 ${preferredSessionId}，已停留在当前用户列表。`, "warn");
    return true;
  }
  const completedFirst =
    userEntry.sessions.find((s) => s.status === "completed")?.session_id ||
    userEntry.sessions[0]?.session_id ||
    null;
  const nextSession = hasPreferred ? preferredSessionId : completedFirst;
  if (nextSession && runToken === reqSeq.run && userToken === reqSeq.runUser) {
    await selectRunSession(nextSession);
  }
  return true;
}

async function selectRunSession(sessionId) {
  if (!appState.run || !appState.runUserId) return false;
  const runToken = reqSeq.run;
  const userToken = reqSeq.runUser;
  const sessToken = ++reqSeq.runSession;
  reqSeq.cursor += 1;
  let timeline;
  try {
    timeline = await api.getTimeline(appState.run.run_id, appState.runUserId, sessionId);
  } catch (err) {
    if (runToken !== reqSeq.run || userToken !== reqSeq.runUser || sessToken !== reqSeq.runSession) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (runToken !== reqSeq.run || userToken !== reqSeq.runUser || sessToken !== reqSeq.runSession) return false;
  appState.runSessionId = sessionId;
  appState.timeline = timeline;
  replayView.setTimeline(timeline);
  await loadCursorState(0);
  return true;
}

async function loadCursorState(cursor) {
  if (!appState.run || !appState.runUserId || !appState.runSessionId || !appState.timeline) return false;
  const total = appState.timeline.events.length;
  if (!total) return false;
  const clamped = Math.max(0, Math.min(total - 1, cursor));
  const runToken = reqSeq.run;
  const sessToken = reqSeq.runSession;
  const curToken = ++reqSeq.cursor;
  let statePayload;
  try {
    statePayload = await api.getCursorState(appState.run.run_id, appState.runUserId, appState.runSessionId, clamped);
  } catch (err) {
    if (runToken !== reqSeq.run || sessToken !== reqSeq.runSession || curToken !== reqSeq.cursor) {
      err.stale = true;
      return false;
    }
    throw err;
  }
  if (runToken !== reqSeq.run || sessToken !== reqSeq.runSession || curToken !== reqSeq.cursor) return false;
  appState.cursor = clamped;
  replayView.setCursorState(statePayload);
  return true;
}

async function jumpToReplay(runPath, userId, sessionId) {
  setMode("replay");
  try {
    await loadRun(runPath, {
      targetUserId: userId,
      targetSessionId: sessionId,
      requireTargetSession: Boolean(sessionId || userId),
    });
  } catch (err) {
    if (!err?.stale) showBanner(err.message, "error");
  }
}

async function jumpToDataset(datasetPath, userId, sessionId) {
  setMode("dataset");
  try {
    await loadDataset(datasetPath, {
      targetUserId: userId,
      targetSessionId: sessionId,
      requireTarget: Boolean(userId || sessionId),
    });
  } catch (err) {
    if (!err?.stale) showBanner(err.message, "error");
  }
}

function initTheme() {
  const saved = localStorage.getItem("dreamskill_viewer_theme");
  if (saved === "dark" || saved === "light") {
    document.documentElement.dataset.theme = saved;
  }
  const syncLabel = () => {
    const isDark =
      document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && window.matchMedia("(prefers-color-scheme: dark)").matches);
    elThemeBtn.textContent = isDark ? "浅色" : "深色";
  };
  syncLabel();
  elThemeBtn.addEventListener("click", () => {
    const isDark =
      document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && window.matchMedia("(prefers-color-scheme: dark)").matches);
    const next = isDark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("dreamskill_viewer_theme", next);
    syncLabel();
  });
}

function bindGlobalControls() {
  pathDialog.bind();
  elTabDataset.addEventListener("click", () => setMode("dataset"));
  elTabReplay.addEventListener("click", async () => {
    setMode("replay");
    if (!appState.run && appState.presets?.runs?.length) {
      try {
        await loadRun(appState.presets.runs[0].path);
      } catch (err) {
        showBanner(err.message, "warn");
      }
    }
  });

  elDatasetSelect.addEventListener("change", async () => {
    const pickedPath = elDatasetSelect.value;
    if (!pickedPath) return;
    try {
      await loadDataset(pickedPath);
    } catch (err) {
      if (err?.stale) return;
      if (err.code === "ambiguous_level") {
        pathDialog.open("dataset", { ambiguousPath: pickedPath });
      } else {
        showBanner(err.message, "error");
      }
    }
  });

  elRunSelect.addEventListener("change", async () => {
    const pickedPath = elRunSelect.value;
    if (!pickedPath) return;
    try {
      await loadRun(pickedPath);
    } catch (err) {
      if (!err?.stale) showBanner(err.message, "error");
    }
  });

  document.getElementById("btn-browse-dataset").addEventListener("click", () => pathDialog.open("dataset"));
  document.getElementById("btn-browse-run").addEventListener("click", () => pathDialog.open("run"));
  document.getElementById("btn-shortcuts").addEventListener("click", () => elShortcutsDialog.showModal());
  document.getElementById("btn-close-shortcuts").addEventListener("click", () => elShortcutsDialog.close());

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || pathDialog.isOpen() || elShortcutsDialog.open) {
      return;
    }
    const now = Date.now();
    if (ev.key === "g") {
      appState.lastKeyG = now;
      return;
    }
    if (now - appState.lastKeyG < 700) {
      if (ev.key === "d") {
        setMode("dataset");
        return;
      }
      if (ev.key === "r") {
        elTabReplay.click();
        return;
      }
    }
    if (ev.key === "[") {
      ev.preventDefault();
      if (appState.mode === "dataset") datasetView.stepSession(-1);
      else replayView.stepSession(-1);
    } else if (ev.key === "]") {
      ev.preventDefault();
      if (appState.mode === "dataset") datasetView.stepSession(1);
      else replayView.stepSession(1);
    } else if (appState.mode === "replay") {
      if (ev.key === "ArrowLeft" && ev.shiftKey) {
        ev.preventDefault();
        replayView.stepTurn(-1);
      } else if (ev.key === "ArrowRight" && ev.shiftKey) {
        ev.preventDefault();
        replayView.stepTurn(1);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        replayView.stepEvent(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        replayView.stepEvent(1);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        replayView.jumpEdge("start");
      } else if (ev.key === "End") {
        ev.preventDefault();
        replayView.jumpEdge("end");
      }
    }
  });
}

async function bootstrap() {
  initTheme();
  bindGlobalControls();
  try {
    const presets = await api.presets();
    appState.presets = presets;
    populatePresetSelects(presets);
    if (presets.default_dataset_path) {
      await loadDataset(presets.default_dataset_path);
    }
  } catch (err) {
    showBanner(`初始化失败：${err.message}`, "error");
  }
}

bootstrap();
