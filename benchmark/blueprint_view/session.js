function sessionLinks(rows, workflow, currentSid, key) {
  return rows.map(row => {
    const old = key && !row.versions.includes(key);
    const label = esc(row.tag) + (old ? ' · 旧版' : '');
    if (row.session_id === currentSid) return `<span class="mono-pill">${label} · 本场</span>`;
    return `<button class="source${old ? ' pause' : ''}" data-source="${esc(row.session_id)}"
      data-owner="${esc(workflow)}" title="${esc(row.session_id)}">${label}</button>`;
  }).join('');
}

function examExamples(person, session) {
  const {per_choice, opportunities, citations} = session.evidence;
  const links = ids => sessionLinks(person.sessions.filter(row => ids.includes(row.session_id)));
  const type = session.new_combination ? '学习时没有一场同时涵盖本题的全部做法。' : '至少有一场学习同时涵盖本题的全部做法。';
  return `<div class="examples">
    <strong>终测依据 · 最少学习场数</strong>
    <p class="field-desc">${type}每项做法按 ${per_choice} 场同版本的学习机会计算。以下各列出一组最短示例。</p>
    <div class="refs"><span>全部机会 · ${opportunities.length} 场</span>${links(opportunities)}</div>
    <div class="refs"><span>仅限引用 · ${citations.length} 场</span>${links(citations)}</div>
  </div>`;
}

function preferenceText(pref) {
  const scope = pref.scope ? `<p><strong>适用情境</strong>${esc(pref.scope)}</p>` : '';
  const reason = pref.basis_and_contrast ? `<p><strong>理由与对照</strong>${esc(pref.basis_and_contrast)}</p>` : '';
  return `${scope}<p><strong>常规做法</strong>${esc(pref.default)}</p>${reason}`;
}

function condition(item) {
  return item.applies_when
    ? `<div class="when-box"><span class="when-label">生效条件</span><span class="when-text">${esc(item.applies_when)}</span></div>`
    : '';
}

function personalItem(person, session, item) {
  const key = session.items[item.item_id];
  const pref = person.preferences[key];
  const sources = item.source_session_ids.map(id => person.byId.get(id));
  const lessons = person.sessions.filter(s => s.phase === 'learning' && s.versions.includes(key));
  const gated = item.gated_tool_names?.length;
  const label = person.level === 1 ? '显式教学或更新' : '潜在纠偏点 · 助手未满足时触发';
  const [title, color] = choiceState(session, key, pref);
  return `<article class="pref-rubric-card ${colorOf(pref.workflow)}${gated ? ' is-gated-card' : ''}">
    <div class="pref-rubric-hd">
      <code>${esc(item.item_id)}</code>
      <button class="pref-link" data-pref="${esc(key)}" title="查看所属工作流里的习惯定义">${esc(pref.workflow)} · ${esc(key)}</button>
      <span class="state-badge ${color}">${title}${pref.active ? '' : ' · 旧版'}</span>
      ${gated ? `<span class="gate-badge">写前确认 · ${esc(item.gated_tool_names.join(', '))}</span>` : ''}
    </div>
    <div class="rubric-req">${esc(item.requirement)}</div>
    ${condition(item)}
    ${item.teaching_note ? `<div class="teaching-box">
      <div class="teaching-label">${label}</div><div class="teaching-text">${esc(item.teaching_note)}</div>
    </div>` : ''}
    <details class="choice-context">
      <summary>本场采用的习惯与常规做法</summary>
      <div class="scope-text">
        <p><strong>本场版本</strong>${esc(pref.choice)}</p>
        ${preferenceText(pref)}
        ${pref.replaces ? `<p><strong>替换前</strong>${esc(person.preferences[pref.replaces].choice)}</p>` : ''}
        ${pref.replaced_by ? `<p><strong>后续更新</strong>${esc(person.preferences[pref.replaced_by].choice)}</p>` : ''}
      </div>
    </details>
    <div class="refs"><span>评分引用来源</span>
      ${sessionLinks(sources, pref.workflow, session.session_id, key) || '无引用'}</div>
    <div class="refs"><span>同版本全部学习场</span>${sessionLinks(lessons, pref.workflow, session.session_id)}</div>
  </article>`;
}

function factsBlock(session) {
  const {active_facts, raw_user_utterances, on_demand_facts, withdrawn_facts} = session;
  const withdrawn = withdrawn_facts?.map(row => `<li>${esc(row.fact)}<br><strong>处理规则</strong> ${esc(row.rule)}</li>`);
  const fields = [
    ['用户原话示例', raw_user_utterances.map(text => `<li>${esc(text)}</li>`)],
    ['按需提供的信息', on_demand_facts.map(text => `<li>${esc(text)}</li>`)],
    ['已撤回或替换的信息', withdrawn],
    ['本场有效信息', active_facts.map(formatActiveFact)],
  ];
  return fields.filter(([, rows]) => rows?.length).map(([heading, rows]) =>
    `<details class="facts-fold"><summary>${heading} <small>${rows.length} 条</small></summary>
    <ol class="${heading === '本场有效信息' ? 'facts-list' : 'list'}">${rows.join('')}</ol></details>`
  ).join('');
}

function referencePaths(paths) {
  const groups = [
    ['首选路径', paths.preferred_tool_calls],
    ['备选路径', paths.alternative_tool_calls],
    ['提前操作后的修正路径', paths.remediation_tool_calls],
  ];
  const sections = groups.filter(([, calls]) => calls?.length).map(([title, calls]) => {
    const rows = calls.map(c => `<li><span class="mono-pill">第 ${c.turn} 轮</span> <code>${esc(c.name)}</code>
      <pre class="env-pre">${esc(JSON.stringify(c.arguments, null, 2))}</pre></li>`).join('');
    return renderEnvSubFold(title, `${calls.length} 次调用`, `<ol class="calls">${rows}</ol>`);
  });
  return `<section class="sec-block"><h4 class="sec-title">工具调用参考路径</h4>
    <p class="field-desc">这些是出题时设计的沙箱操作示例。实际评测以助手的调用记录和环境变化为准。</p>
    ${sections.join('')}</section>`;
}

function sessionDetail(person, session, origin) {
  const tasks = session.rubric_items.filter(item => item.category === 'task');
  const choices = session.rubric_items.filter(item => item.category === 'personalization');
  const exam = session.phase === 'terminal';
  const kind = exam ? (session.new_combination ? '新组合' : '已有组合') :
    (session.session_kind === 'teach_or_evolve' ? '教学或更新' : '复用');
  const pos = person.sessions.indexOf(session);
  const flowLinks = session.workflows.map(id =>
    `<button class="wf-id ${colorOf(id)}" data-workflow="${esc(id)}" aria-pressed="${id === flow}"
      title="${esc(person.workflows[id].name)}">${esc(id)}</button>`).join('');
  const taskRows = tasks.map(item => `<li><code>${esc(item.item_id)}</code>
    <div class="rubric-item-body"><div class="rubric-req">${esc(item.requirement)}</div>${condition(item)}</div></li>`).join('');
  return `<div class="card session-card ${colorOf(flow)}">
    <header class="card-hd session-card-hd is-tinted">
      <div class="session-hd-top"><span class="card-kicker">04 · ${exam ? '终测' : '学习'} / ${esc(session.session_id)}</span>
        <div class="session-hd-right">
          ${origin ? `<button id="return-source">← 返回 ${esc(origin.session.tag)}</button>` : ''}
          <button data-step="-1" ${pos === 0 ? 'disabled' : ''}>上一场</button>
          <button data-step="1" ${pos === person.sessions.length - 1 ? 'disabled' : ''}>下一场</button>
        </div>
      </div>
      <div class="session-hd"><h3>${esc(session.tag)} ${flowLinks}<span class="kind-pill">${kind}</span></h3>
        <span class="small">${esc(person.label)} · ${esc(person.user_id)}</span>
      </div>
    </header>
    <div class="card-body session-detail">
      <section class="sec-block">
        <div class="sec-hd"><h4 class="sec-title">用户首问</h4>
          <div class="sec-hd-meta"><span class="count-pill">助手可见</span>
            <button class="copy-btn" data-copy=".prompt-surface">复制</button></div>
        </div>
        <div class="prompt-surface">${esc(session.initial_prompt)}</div>
      </section>
      ${renderToolsBlock(session)}
      <section class="sec-block">
        <div class="sec-hd"><h4 class="sec-title">用户卡与背景</h4><span class="count-pill">私有</span></div>
        <div class="goal-strip"><strong class="sec-kicker">任务目标</strong><div class="goal-text">${esc(session.task_goal)}</div></div>
        ${factsBlock(session)}
      </section>
      <section id="scoring" class="sec-block">
        <div class="sec-hd"><h4 class="sec-title">任务评分</h4><span class="count-pill">${tasks.length} 项</span></div>
        <ol class="rubric-list">${taskRows}</ol>
      </section>
      <section class="sec-block">
        <div class="sec-hd"><h4 class="sec-title">个性化评分</h4><span class="count-pill">${choices.length} 项</span></div>
        ${exam ? examExamples(person, session) : ''}
        <p class="field-desc">每项按本场采用的版本判断。点击场号查看依据。全部学习场包含同一版本在完整学习序列中的出现记录。</p>
        ${choices.map(item => personalItem(person, session, item)).join('')}
      </section>
      ${session.env ? renderEnvBlock(session) + referencePaths(session.paths) : ''}
      <div class="session-hd"><button class="back-btn" data-section="sessions">全部场次</button>
        <button class="back-btn" data-section="session-detail">本场首问</button></div>
    </div>
  </div>`;
}
