export function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderInlineMarkdown(escaped) {
  let out = escaped.replace(/!\[([^\]]*)\]\([^)]+\)/g, (_, alt) => {
    const label = alt ? `图片已禁用: ${alt}` : "图片已禁用";
    return `<span class="badge badge-na">${label}</span>`;
  });
  out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  return out;
}

function renderMarkdownTable(lines) {
  const rows = lines.map((line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => renderInlineMarkdown(escapeHtml(cell.trim())))
  );
  if (rows.length < 2) {
    return `<p>${rows.map((r) => r.join(" | ")).join("<br>")}</p>`;
  }
  const head = rows[0].map((c) => `<th>${c}</th>`).join("");
  const bodyRows = rows
    .slice(2)
    .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
    .join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${bodyRows}</tbody></table>`;
}

function isBlockStart(lines, idx) {
  const line = lines[idx];
  const trimmed = line.trim();
  if (!trimmed) return true;
  if (trimmed.startsWith("```") || trimmed.startsWith(">")) return true;
  if (/^#{1,4}(?:\s+|$)/.test(line)) return true;
  if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) return true;
  if (
    trimmed.startsWith("|") &&
    idx + 1 < lines.length &&
    /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[idx + 1])
  ) {
    return true;
  }
  return false;
}

export function renderMarkdown(raw) {
  const text = String(raw ?? "").replace(/\r\n/g, "\n");
  if (!text.trim()) {
    return '<p class="muted">（空内容）</p>';
  }
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }

    if (line.trim().startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    const heading = line.match(/^(#{1,4})(?:\s+(.*))?$/);
    if (heading) {
      const headingText = (heading[2] || "").trim();
      if (headingText) {
        const level = Math.min(heading[1].length + 2, 6);
        blocks.push(`<h${level}>${renderInlineMarkdown(escapeHtml(headingText))}</h${level}>`);
      }
      i += 1;
      continue;
    }

    if (
      line.trim().startsWith("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const tableLines = [line, lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i]);
        i += 1;
      }
      blocks.push(renderMarkdownTable(tableLines));
      continue;
    }

    if (line.trim().startsWith(">")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      blocks.push(`<blockquote>${quoteLines.map((l) => renderInlineMarkdown(escapeHtml(l))).join("<br>")}</blockquote>`);
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(escapeHtml(lines[i].replace(/^\s*[-*+]\s+/, "")))}</li>`);
        i += 1;
      }
      blocks.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineMarkdown(escapeHtml(lines[i].replace(/^\s*\d+\.\s+/, "")))}</li>`);
        i += 1;
      }
      blocks.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    do {
      paraLines.push(renderInlineMarkdown(escapeHtml(lines[i])));
      i += 1;
    } while (i < lines.length && !isBlockStart(lines, i));
    blocks.push(`<p>${paraLines.join("<br>")}</p>`);
  }

  return blocks.join("");
}

export function renderBadge(text, variant = "") {
  const cls = variant ? `badge badge-${variant}` : "badge";
  return `<span class="${cls}">${escapeHtml(text)}</span>`;
}

export function renderJsonPre(value) {
  return `<pre class="json-pre">${escapeHtml(JSON.stringify(value, null, 2))}</pre>`;
}

export function renderShell(title, badgeText, innerHtml, { open = false, badgeVariant = "" } = {}) {
  const openAttr = open ? " open" : "";
  const badge = badgeText ? renderBadge(badgeText, badgeVariant) : "";
  return `
    <details class="shell-box"${openAttr}>
      <summary>
        <span class="shell-summary-left">${escapeHtml(title)}</span>
        ${badge}
      </summary>
      <div class="shell-body">${innerHtml}</div>
    </details>
  `;
}

export function sessionKindLabel(kind) {
  const map = {
    teach_or_evolve: "教学 / 演进",
    one_time_only: "一次性要求",
    reuse: "跨场复用",
    ordinary: "常规任务",
  };
  return map[kind] || kind || "未分类";
}

export function sessionKindVariant(kind) {
  if (kind === "teach_or_evolve") return "user";
  if (kind === "reuse") return "pa";
  if (kind === "one_time_only") return "warn";
  return "";
}

export function verdictVariant(status) {
  if (status === "pass" || status === "passed" || status === "completed") return "pass";
  if (status === "fail" || status === "early_stop_fail" || status === "max_turns_fail" || status === "system_error" || status === "failed") return "fail";
  if (status === "unscorable" || status === "partial" || status === "warn" || status === "incomplete") return "warn";
  return "na";
}

export async function copyText(text, btn) {
  const prev = btn ? btn.textContent : "";
  let copied = false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      copied = true;
    }
  } catch {
    copied = false;
  }
  if (!copied) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;opacity:0;top:0;left:0;";
    document.body.appendChild(ta);
    ta.select();
    try {
      copied = document.execCommand("copy");
    } catch {
      copied = false;
    }
    ta.remove();
  }
  if (btn && copied) {
    btn.textContent = "已复制";
    setTimeout(() => {
      btn.textContent = prev;
    }, 1500);
  }
}
