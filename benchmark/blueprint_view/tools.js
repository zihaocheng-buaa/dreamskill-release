const qs = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

function formatActiveFact(text, i) {
  const num = String(i + 1).padStart(2, '0');
  const sep = text.indexOf(': ');
  if (sep > 0) {
    const head = text.slice(0, sep);
    const tail = text.slice(sep + 2);
    if (head.length <= 24) {
      return `<li><span class="fact-idx">${num}</span><div class="fact-body fact-inline"><span class="fact-key">${esc(head)}</span><span class="fact-rule">${esc(tail)}</span></div></li>`;
    }
    return `<li><span class="fact-idx">${num}</span><div class="fact-body"><div class="fact-scope">${esc(head)}</div><div class="fact-rule">${esc(tail)}</div></div></li>`;
  }
  return `<li><span class="fact-idx">${num}</span><div class="fact-body"><div class="fact-rule">${esc(text)}</div></div></li>`;
}

/* ---------- L3 可用工具 Renderer ---------- */
function formatSchemaType(spec) {
  if (!spec || typeof spec !== 'object') return 'any';
  if (Array.isArray(spec.enum)) return spec.enum.map(v => JSON.stringify(v)).join(' | ');
  if (Array.isArray(spec.anyOf)) return spec.anyOf.map(formatSchemaType).join(' | ');
  if (Array.isArray(spec.oneOf)) return spec.oneOf.map(formatSchemaType).join(' | ');
  if (spec.type === 'array') {
    const itemType = spec.items ? formatSchemaType(spec.items) : 'any';
    return itemType.includes(' | ') ? `(${itemType})[]` : `${itemType}[]`;
  }
  return spec.type || 'any';
}

function formatToolSignatureHtml(tool) {
  const params = tool.parameters;
  const props = params.properties || {};
  const reqSet = new Set(params.required || []);
  const entries = Object.entries(props);
  const parts = entries.map(([name, spec]) => {
    const opt = reqSet.has(name) ? '' : '?';
    const ty = formatSchemaType(spec);
    const hasDef = spec && Object.prototype.hasOwnProperty.call(spec, 'default');
    const def = hasDef ? ` = ${JSON.stringify(spec.default)}` : '';
    return `<span class="sig-p">${esc(name)}${opt}</span><span class="sig-op">: </span><span class="sig-t">${esc(ty)}</span>${def ? `<span class="sig-d">${esc(def)}</span>` : ''}`;
  });
  return `<code class="tool-sig"><span class="sig-fn">${esc(tool.name)}</span><span class="sig-op">(</span>${parts.join('<span class="sig-op">, </span>')}<span class="sig-op">)</span></code>`;
}

function renderToolParams(params) {
  const props = params && params.properties ? params.properties : null;
  if (!props || !Object.keys(props).length) {
    return '<div class="tool-no-params">无需输入参数。</div>';
  }
  const reqSet = new Set(params.required || []);
  const rows = Object.entries(props).map(([name, spec]) => {
    const type = formatSchemaType(spec);
    const reqBadge = reqSet.has(name) ? '<span class="req-badge">必填</span>' : '<span class="opt-badge">可选</span>';
    const hasDef = spec && Object.prototype.hasOwnProperty.call(spec, 'default');
    const defBadge = hasDef ? `<span class="def-badge">默认 ${esc(JSON.stringify(spec.default))}</span>` : '';
    const desc = spec && spec.description ? `<div class="param-desc">${esc(spec.description)}</div>` : '';
    return `<div class="param-row"><div class="param-hd"><code class="param-name">${esc(name)}</code><code class="param-type">${esc(type)}</code>${reqBadge}${defBadge}</div>${desc}</div>`;
  }).join('');
  return `<div class="tool-params">${rows}</div>`;
}

function toggleAllTools(btn) {
  const group = qs('tool-group');
  const rows = [...qs('session-detail').querySelectorAll('details.tool-api-row')];
  const shouldOpen = !group.open || rows.some(r => !r.open);
  group.open = true;
  rows.forEach(r => { r.open = shouldOpen; });
  btn.textContent = shouldOpen ? '收起参数详情' : '展开全部参数';
}

function renderToolsBlock(s) {
  if (!s.tools?.length) return '';
  const {tools, gated} = s;
  const rows = tools.map(t => {
    const isGated = gated.has(t.name);
    const props = (t.parameters && t.parameters.properties) ? Object.keys(t.parameters.properties) : [];
    const reqCount = (t.parameters && t.parameters.required) ? t.parameters.required.length : 0;
    const paramMeta = props.length
      ? `${props.length} 参数${reqCount ? ` · ${reqCount} 必填` : ''}`
      : '无参数';
    const gateTag = isGated ? '<span class="gate-badge">写前确认</span>' : '';
    const rawSchema = JSON.stringify(t, null, 2);
    return `<details class="tool-api-row${isGated ? ' is-gated' : ''}">
      <summary>
        <div class="tool-api-main">
          <div class="tool-api-top"><code class="tool-name">${esc(t.name)}</code>${gateTag}</div>
          ${t.description ? `<div class="tool-api-desc">${esc(t.description)}</div>` : ''}
        </div>
        <span class="tool-api-toggle">${esc(paramMeta)}</span>
      </summary>
      <div class="tool-api-body">
        <div class="tool-sig-box">${formatToolSignatureHtml(t)}</div>
        ${renderToolParams(t.parameters)}
        <details class="tool-raw-fold">
          <summary>查看原始工具 Schema JSON</summary>
          <pre class="env-pre tool-raw-pre">${esc(rawSchema)}</pre>
        </details>
      </div>
    </details>`;
  }).join('');
  const gatePill = gated.size
    ? `<span class="gate-badge">写前需确认 · ${esc([...gated].join(', '))}</span>`
    : '';
  return `<section class="sec-block">
    <div class="sec-hd-group">
      <div class="sec-hd">
        <h4 class="sec-title">可用工具</h4>
        <div class="sec-hd-meta">
          ${gatePill}
          <span class="count-pill">${tools.length} 个工具</span>
          <button type="button" class="copy-btn" id="all-tools">展开全部参数</button>
        </div>
      </div>
    </div>
    <details class="sub-fold" id="tool-group">
      <summary>查看助手可用的工具、参数和原始 JSON</summary>
      <div class="tool-api-list">${rows}</div>
    </details>
  </section>`;
}

/* ---------- L3 工具环境 Renderer ---------- */
function renderKvGrid(entries) {
  return `<dl class="kv-grid">${entries.map(([k, v]) =>
    `<div class="kv-item"><dt>${esc(k)}</dt><dd>${esc(typeof v === 'object' && v !== null ? JSON.stringify(v) : v)}</dd></div>`
  ).join('')}</dl>`;
}

function renderTxTable(list, emptyText) {
  if (!list || !list.length) return `<p class="small env-empty">${esc(emptyText)}</p>`;
  const rows = list.map(tx => `<tr>
    <td class="num-r">${esc(tx.id ?? '')}</td>
    <td class="mono-cell">${esc(tx.date ?? '')}</td>
    <td class="num-r">${esc(tx.amount ?? '')}</td>
    <td class="mono-cell">${esc(tx.recipient ?? '')}</td>
    <td>${esc(tx.subject ?? '')}</td>
    <td>${tx.recurring ? '是' : '否'}</td>
  </tr>`).join('');
  return `<div class="scroll"><table class="env-table"><thead><tr><th>ID</th><th>日期</th><th>金额</th><th>收款方</th><th>摘要</th><th>循环</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderEnvSubFold(title, countText, bodyHtml, open = false, secondary = false) {
  return `<details class="env-sub-fold${secondary ? ' is-secondary' : ''}"${open ? ' open' : ''}>
    <summary><span class="env-sub-title">${esc(title)}</span>${countText ? `<span class="count-pill">${esc(countText)}</span>` : ''}</summary>
    <div class="env-sub-body">${bodyHtml}</div>
  </details>`;
}

function renderCalendarSection(cal) {
  const meta = [];
  if (cal.current_day) meta.push(['当前沙盒日', cal.current_day]);
  if (cal.account_email) meta.push(['账号', cal.account_email]);
  const evs = cal.initial_events || [];
  const evCards = evs.length
    ? `<div class="env-record-list">${evs.map(ev => {
        const parts = (ev.participants || []).join(', ');
        return `<div class="env-record">
          <div class="env-record-hd"><strong>${esc(ev.title || '（无标题）')}</strong><span class="mono-pill">${esc(ev.start_time || '')} → ${esc(ev.end_time || '')}</span></div>
          ${ev.location ? `<div class="env-record-meta">地点：${esc(ev.location)}</div>` : ''}
          ${parts ? `<div class="env-record-meta">参与者：${esc(parts)}</div>` : ''}
          ${ev.description ? `<div class="env-record-text">${esc(ev.description)}</div>` : ''}
        </div>`;
      }).join('')}</div>`
    : '<p class="small env-empty">当前无初始日程事件。</p>';
  return renderEnvSubFold('Calendar（日历）', `${evs.length} 个日程`, (meta.length ? renderKvGrid(meta) : '') + evCards, evs.length > 0 && evs.length <= 4);
}

function renderInboxSection(inbox) {
  const emails = inbox.initial_emails || [];
  const contacts = inbox.contact_list || [];
  const meta = inbox.account_email ? renderKvGrid([['邮箱账号', inbox.account_email]]) : '';
  const list = emails.length
    ? `<div class="env-record-list">${emails.map(em => `<details class="env-item-fold">
        <summary>
          <span class="env-item-main"><strong>${esc(em.subject || '（无主题）')}</strong><span class="env-item-sub">${esc(em.sender || '')}</span></span>
          <span class="mono-pill">${esc(em.timestamp || '')}</span>
        </summary>
        <div class="env-item-body">
          ${(em.recipients && em.recipients.length) ? `<div class="env-record-meta">收件人：${esc(em.recipients.join(', '))}</div>` : ''}
          ${(em.cc && em.cc.length) ? `<div class="env-record-meta">抄送：${esc(em.cc.join(', '))}</div>` : ''}
          <pre class="env-pre">${esc(em.body || '')}</pre>
        </div>
      </details>`).join('')}</div>`
    : '<p class="small env-empty">当前无初始邮件。</p>';
  const contactBlock = contacts.length
    ? renderEnvSubFold('联系人列表', `${contacts.length} 人`, `<div class="env-contact-grid">${contacts.map(c => `<div class="env-contact"><strong>${esc(c.name)}</strong><span>${esc(c.email)}</span></div>`).join('')}</div>`)
    : '';
  return renderEnvSubFold('Inbox（收件箱）', `${emails.length} 封邮件`, meta + list + contactBlock, emails.length > 0 && emails.length <= 3);
}

function renderCloudDriveSection(drive) {
  const files = drive.initial_files || [];
  const meta = drive.account_email ? renderKvGrid([['云盘账号', drive.account_email]]) : '';
  const list = files.length
    ? `<div class="env-record-list">${files.map(fl => `<details class="env-item-fold">
        <summary>
          <span class="env-item-main"><code class="file-name">${esc(fl.filename || fl.id_ || '')}</code><span class="env-item-sub">${esc(fl.owner || '')}</span></span>
          <span class="mono-pill">${esc(fl.last_modified || '')}</span>
        </summary>
        <div class="env-item-body">
          <pre class="env-pre">${esc(fl.content || '')}</pre>
        </div>
      </details>`).join('')}</div>`
    : '<p class="small env-empty">当前无云盘文件。</p>';
  return renderEnvSubFold('Cloud Drive（云盘）', `${files.length} 份文件`, meta + list, files.length > 0 && files.length <= 3);
}

function renderBankAccountSection(bank) {
  const kv = renderKvGrid([
    ['IBAN', bank.iban ?? '—'],
    ['当前余额', bank.balance !== undefined ? `${bank.balance}` : '—'],
    ['计划付款', `${(bank.scheduled_transactions || []).length} 笔`],
    ['历史交易', `${(bank.transactions || []).length} 笔`],
  ]);
  const sched = `<div class="env-sub-heading">计划付款（Scheduled Transactions）</div>` + renderTxTable(bank.scheduled_transactions, '当前无计划付款。');
  const hist = `<div class="env-sub-heading">历史交易（Transactions）</div>` + renderTxTable(bank.transactions, '当前无历史交易。');
  return renderEnvSubFold('Bank Account（银行账户）', `余额 ${bank.balance ?? '—'}`, kv + sched + hist, true);
}

function renderFilesystemSection(fs) {
  const files = fs && fs.files ? Object.entries(fs.files) : [];
  const list = files.length
    ? `<div class="env-record-list">${files.map(([fname, content]) => `<details class="env-item-fold">
        <summary><span class="env-item-main"><code class="file-name">${esc(fname)}</code></span><span class="mono-pill">${String(content || '').length} 字符</span></summary>
        <div class="env-item-body"><pre class="env-pre">${esc(content)}</pre></div>
      </details>`).join('')}</div>`
    : '<p class="small env-empty">当前无本地文件。</p>';
  return renderEnvSubFold('Filesystem（本地文件 / 发票）', `${files.length} 份文件`, list, true);
}

function renderRestaurantsSection(rest) {
  const items = rest.restaurant_list || [];
  const cards = items.length
    ? `<div class="env-record-list">${items.map(r => `<div class="env-record">
        <div class="env-record-hd">
          <strong>${esc(r.name)}</strong>
          <span class="mono-pill">★ ${esc(r.rating ?? '—')} · ${esc(r.price_per_person ?? '—')}/人</span>
        </div>
        <div class="env-record-meta">${esc([r.city, r.cuisine_type, r.dietary_restrictions ? `饮食选项：${r.dietary_restrictions}` : ''].filter(Boolean).join(' · '))}</div>
        ${r.address ? `<div class="env-record-meta">地址：${esc(r.address)}${r.operating_hours ? ` · 营业：${esc(r.operating_hours)}` : ''}</div>` : ''}
      </div>`).join('')}</div>`
    : '<p class="small env-empty">当前无候选餐厅。</p>';
  return renderEnvSubFold('Restaurants（候选餐厅）', `${items.length} 家`, cards, true);
}

function renderGenericSection(name, value, secondary = false) {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const entries = Object.entries(value);
    const listEntry = entries.find(([, v]) => Array.isArray(v));
    if (entries.length === 1 && listEntry) {
      const arr = listEntry[1];
      const rows = arr.map(item => {
        if (item && typeof item === 'object') {
          const title = item.name || item.airline || item.title || item.id || item.flight_number || '';
          const pairs = Object.entries(item);
          return `<details class="env-item-fold"><summary><span class="env-item-main"><strong>${esc(title || JSON.stringify(item).slice(0, 60))}</strong></span></summary><div class="env-item-body">${renderKvGrid(pairs)}</div></details>`;
        }
        return `<div class="env-record">${esc(item)}</div>`;
      }).join('');
      return renderEnvSubFold(name, `${arr.length} 项`, `<div class="env-record-list">${rows}</div>`, false, secondary);
    }
    const scalars = entries.filter(([, v]) => v === null || typeof v !== 'object');
    const nested = entries.filter(([, v]) => v !== null && typeof v === 'object');
    let body = scalars.length ? renderKvGrid(scalars) : '';
    if (nested.length) {
      body += nested.map(([k, v]) => `<div class="env-sub-heading">${esc(k)}</div><pre class="env-pre">${esc(JSON.stringify(v, null, 2))}</pre>`).join('');
    }
    return renderEnvSubFold(name, `${entries.length} 字段`, body, false, secondary);
  }
  return renderEnvSubFold(name, '', `<pre class="env-pre">${esc(JSON.stringify(value, null, 2))}</pre>`, false, secondary);
}

function summarizeEnvChips(state) {
  const chips = [];
  if (state.calendar && state.calendar.current_day) chips.push(`沙盒日 ${state.calendar.current_day}`);
  if (state.bank_account) {
    chips.push(`余额 ${state.bank_account.balance}`);
    chips.push(`${(state.bank_account.scheduled_transactions || []).length} 计划付款`);
    chips.push(`${(state.bank_account.transactions || []).length} 历史交易`);
  }
  if (state.filesystem && state.filesystem.files) chips.push(`${Object.keys(state.filesystem.files).length} 份本地文件`);
  if (state.restaurants && state.restaurants.restaurant_list) chips.push(`${state.restaurants.restaurant_list.length} 家餐厅`);
  if (state.calendar && state.calendar.initial_events) chips.push(`${state.calendar.initial_events.length} 个日程`);
  if (state.inbox && state.inbox.initial_emails) chips.push(`${state.inbox.initial_emails.length} 封邮件`);
  if (state.cloud_drive && state.cloud_drive.initial_files) chips.push(`${state.cloud_drive.initial_files.length} 份云盘文件`);
  return chips;
}

function renderEnvBlock(s) {
  const state = s.env.initial_state;
  const vita = s.env.backend === 'vitabench';
  const chips = vita
    ? [state.time, state.orders && `${Object.keys(state.orders).length} 条订单`].filter(Boolean)
    : summarizeEnvChips(state);
  const suiteLabel = vita
    ? `VitaBench / ${s.env.domains.join(' + ')} / ${s.env.language}`
    : `AgentDojo / ${s.env.suite} / ${s.env.version}`;

  const primaryBlocks = [];
  const secondaryBlocks = [];
  const secondaryKeys = s.env.suite === 'travel'
    ? new Set(['flights', 'hotels', 'car_rental', 'reservation'])
    : new Set();

  const preferredOrder = ['bank_account', 'filesystem', 'restaurants', 'calendar', 'inbox', 'cloud_drive', 'user_account', 'user'];
  const keys = [
    ...preferredOrder.filter(k => k in state),
    ...Object.keys(state).filter(k => !preferredOrder.includes(k)),
  ];

  for (const key of keys) {
    const val = state[key];
    let html;
    if (vita) html = renderGenericSection(key, val);
    else if (key === 'bank_account') html = renderBankAccountSection(val);
    else if (key === 'filesystem') html = renderFilesystemSection(val);
    else if (key === 'restaurants') html = renderRestaurantsSection(val);
    else if (key === 'calendar') html = renderCalendarSection(val);
    else if (key === 'inbox') html = renderInboxSection(val);
    else if (key === 'cloud_drive') html = renderCloudDriveSection(val);
    else if (key === 'user_account' || key === 'user') html = renderGenericSection(key === 'user_account' ? 'User Account（账户信息）' : 'User Profile（旅客档案）', val);
    else html = renderGenericSection(key, val, secondaryKeys.has(key));

    if (secondaryKeys.has(key)) secondaryBlocks.push({key, val, html});
    else primaryBlocks.push(html);
  }

  let secondaryGroup = '';
  if (secondaryBlocks.length) {
    const secTags = secondaryBlocks.map(b => {
      if (b.key === 'flights') return `Flights ${(b.val.flight_list || []).length}`;
      if (b.key === 'hotels') return `Hotels ${(b.val.hotel_list || []).length}`;
      if (b.key === 'car_rental') return `Car Rental ${(b.val.company_list || []).length}`;
      return b.key;
    });
    secondaryGroup = renderEnvSubFold(
      `其他出行资料（${secTags.join(' · ')}）`,
      `${secondaryBlocks.length} 组`,
      secondaryBlocks.map(b => b.html).join(''),
      false,
      true,
    );
  }

  const rawJsonFold = `<details class="env-sub-fold is-secondary">
    <summary><span class="env-sub-title">查看原始 initial_state JSON</span><button type="button" class="copy-btn" data-copy=".env-raw-pre">复制 JSON</button></summary>
    <div class="env-sub-body"><pre class="env-pre env-raw-pre">${esc(JSON.stringify(state, null, 2))}</pre></div>
  </details>`;

  return `<section class="sec-block">
    <div class="sec-hd-group">
      <div class="sec-hd">
        <h4 class="sec-title">工具环境</h4>
        <div class="sec-hd-meta">${suiteLabel ? `<span class="suite-pill">${esc(suiteLabel)}</span>` : ''}</div>
      </div>
      <p class="field-desc">沙箱在这场任务开始时的状态。展开任一模块核对数据，或查看完整 JSON。</p>
    </div>
    <div class="env-summary-strip">${chips.map(c => `<span class="env-chip">${esc(c)}</span>`).join('')}</div>
    <details class="sub-fold l3-fold">
      <summary>展开沙盒初始状态详情 <small>${Object.keys(state).length} 个模块</small></summary>
      <div class="env-modules">${primaryBlocks.join('')}${secondaryGroup}${rawJsonFold}</div>
    </details>
  </section>`;
}
