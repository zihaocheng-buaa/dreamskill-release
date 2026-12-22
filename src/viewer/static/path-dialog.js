import { escapeHtml, renderBadge } from "./renderers.js";

export function createPathDialogController({ api, getState, onLoadDataset, onLoadRun }) {
  const elPathDialog = document.getElementById("path-dialog");
  const elPathTitle = document.getElementById("path-dialog-title");
  const elPathSub = document.getElementById("path-dialog-sub");
  const elCustomInput = document.getElementById("custom-path-input");
  const elDialogErr = document.getElementById("dialog-error");
  const elDisambig = document.getElementById("level-disambig");
  const elFsCurrent = document.getElementById("fs-current-path");
  const elFsEntries = document.getElementById("fs-entries");
  const elFsRoots = document.getElementById("fs-roots");
  const elFsUp = document.getElementById("btn-fs-up");

  let dialogTarget = "dataset";
  let pendingAmbiguousPath = null;
  let currentFsParent = null;
  let dialogSession = 0;
  let listSeq = 0;
  let submitSeq = 0;

  function setDialogError(msg) {
    if (!msg) {
      elDialogErr.classList.add("is-hidden");
      elDialogErr.textContent = "";
      return;
    }
    elDialogErr.classList.remove("is-hidden");
    elDialogErr.textContent = msg;
  }

  async function refreshFsList(path = null) {
    const session = dialogSession;
    const token = ++listSeq;
    setDialogError("");
    try {
      const listing = await api.listDir(path);
      if (session !== dialogSession || token !== listSeq) return;
      currentFsParent = listing.parent_path;
      elFsUp.disabled = !listing.parent_path;
      elFsCurrent.textContent = listing.path;
      elFsRoots.innerHTML = listing.allowed_roots
        .map((root) => {
          const name = root.split("/").filter(Boolean).pop() || root;
          return `<button type="button" class="btn-secondary btn-sm" data-fs-root="${escapeHtml(root)}">${escapeHtml(name)}</button>`;
        })
        .join("");
      elFsRoots.querySelectorAll("[data-fs-root]").forEach((btn) => {
        btn.addEventListener("click", () => refreshFsList(btn.dataset.fsRoot));
      });

      if (!listing.entries.length) {
        elFsEntries.innerHTML = '<div class="fs-row"><span>当前目录下没有可浏览的子目录</span></div>';
        return;
      }

      elFsEntries.innerHTML = listing.entries
        .map((entry) => {
          const isRun = entry.kind === "eval-run-v3" || entry.kind === "eval-run-v4";
          const isRunning = entry.kind === "running-eval-run-v3" || entry.kind === "running-eval-run-v4";
          const isPickable =
            (dialogTarget !== "run" && entry.kind === "dataset") ||
            (dialogTarget === "run" && (isRun || isRunning));
          const badgeVariant =
            entry.kind === "dataset"
              ? "pa"
              : isRun
                ? "pass"
                : isRunning
                  ? "warn"
                  : entry.kind === "unsupported-run"
                    ? "fail"
                    : "";
          const pickBtn = isPickable
            ? `<button type="button" class="btn-primary btn-sm" data-fs-pick="${escapeHtml(entry.path)}">打开</button>`
            : "";
          return `
            <div class="fs-row" role="listitem">
              <div class="fs-row-left">
                <button type="button" class="fs-name-btn" data-fs-enter="${escapeHtml(entry.path)}">${escapeHtml(entry.name)}/</button>
                ${entry.kind !== "folder" ? renderBadge(entry.kind, badgeVariant) : ""}
                ${entry.detail ? `<span class="mono" style="color:var(--ink-tertiary)">${escapeHtml(entry.detail)}</span>` : ""}
              </div>
              ${pickBtn}
            </div>
          `;
        })
        .join("");

      elFsEntries.querySelectorAll("[data-fs-enter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          elCustomInput.value = btn.dataset.fsEnter;
          refreshFsList(btn.dataset.fsEnter);
        });
      });
      elFsEntries.querySelectorAll("[data-fs-pick]").forEach((btn) => {
        btn.addEventListener("click", () => submitDialogPath(btn.dataset.fsPick));
      });
    } catch (err) {
      if (session !== dialogSession || token !== listSeq) return;
      setDialogError(err.message);
    }
  }

  function open(target, { ambiguousPath = null } = {}) {
    dialogSession += 1;
    listSeq += 1;
    submitSeq += 1;
    const appState = getState();
    dialogTarget = target;
    pendingAmbiguousPath = ambiguousPath;
    elDisambig.classList.toggle("is-hidden", !ambiguousPath);
    setDialogError("");
    if (target === "run") {
      elPathTitle.textContent = "选择评测运行目录";
      elPathSub.textContent = "选择受控根目录中包含 run.json 的评测目录（v3 或 v4）";
      elCustomInput.value = appState.run?.path || "";
    } else if (target === "rebind_dataset") {
      elPathTitle.textContent = "为当前运行绑定数据集目录";
      elPathSub.textContent = "原始数据集路径已搬迁或缺失时，可手动指定匹配的 L1/L2/L3 数据集目录";
      elCustomInput.value = appState.run?.dataset_dir || "";
    } else {
      elPathTitle.textContent = "选择静态数据集目录";
      elPathSub.textContent = "选择包含 public/ 与 private/ 的 L1/L2/L3 目录，支持通过 SSH 端口转发浏览服务器路径";
      elCustomInput.value = ambiguousPath || appState.dataset?.path || "";
    }
    elPathDialog.showModal();
    refreshFsList(appState.presets?.allowed_roots?.[0] || null);
  }

  async function submitDialogPath(path, level = null) {
    const session = dialogSession;
    const token = ++submitSeq;
    const appState = getState();
    setDialogError("");
    elDisambig.classList.add("is-hidden");
    try {
      let applied = false;
      if (dialogTarget === "run") {
        applied = await onLoadRun(path);
      } else if (dialogTarget === "rebind_dataset" && appState.run) {
        applied = await onLoadRun(appState.run.path, {
          datasetPath: path,
          targetUserId: appState.runUserId,
          targetSessionId: appState.runSessionId,
        });
      } else {
        applied = await onLoadDataset(path, { level });
      }
      if (session !== dialogSession || token !== submitSeq || applied === false) return;
      dialogSession += 1;
      elPathDialog.close();
    } catch (err) {
      if (session !== dialogSession || token !== submitSeq || err?.stale) return;
      if (err.code === "ambiguous_level") {
        pendingAmbiguousPath = path;
        elDisambig.classList.remove("is-hidden");
        return;
      }
      setDialogError(err.message);
    }
  }

  function bind() {
    document.getElementById("btn-close-dialog").addEventListener("click", () => {
      dialogSession += 1;
      elPathDialog.close();
    });
    elPathDialog.addEventListener("close", () => {
      dialogSession += 1;
    });
    document.getElementById("btn-load-custom-path").addEventListener("click", () => {
      if (elCustomInput.value.trim()) submitDialogPath(elCustomInput.value.trim());
    });
    elCustomInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        if (elCustomInput.value.trim()) submitDialogPath(elCustomInput.value.trim());
      }
    });
    elFsUp.addEventListener("click", () => {
      if (currentFsParent) refreshFsList(currentFsParent);
    });
    elDisambig.querySelectorAll("[data-pick-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (pendingAmbiguousPath) {
          submitDialogPath(pendingAmbiguousPath, Number(btn.dataset.pickLevel));
        }
      });
    });
  }

  return {
    open,
    bind,
    isOpen: () => elPathDialog.open,
  };
}
