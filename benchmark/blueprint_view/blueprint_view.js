const roster = JSON.parse(qs('roster').textContent);
const levels = {
  1: ['明确说明', '用户直接说明个人做法。遇到更新时，终测以替换后的版本为准。'],
  2: ['局部反馈', '用户针对当前任务提出修改。多次学习提供了归纳同一做法的机会。'],
  3: ['工具操作', '结合工具参数、操作顺序和沙箱状态查看个人做法。有些写操作需要用户先确认。'],
};
const palette = [0, 1, 2, 3, 5, 6];
const number = n => n.toLocaleString('zh-CN');
const backendName = {agentdojo: 'AgentDojo', vitabench: 'VitaBench'};
let person, flow, current, origin;
let level = 0;
let overview = false;

function colorOf(id) {
  return 'c' + palette[Object.keys(person.workflows).indexOf(id) % palette.length];
}

function loadPerson(index) {
  const data = JSON.parse(qs('person-' + index).textContent);
  person = {...roster[index], ...data, index, byId: new Map()};
  person.sessions.forEach((s, i) => {
    const code = s.session_id.split('_').at(-1);
    s.tag = s.phase === 'learning' ? `#${i + 1} ${code}` : code;
    s.versions = Object.values(s.items);
    s.gated = new Set(s.rubric_items.flatMap(item => item.gated_tool_names || []));
    person.byId.set(s.session_id, s);
  });
  current = person.sessions[0];
  flow = current.workflows[0];
  origin = null;
}

function identity() {
  const [name, note] = levels[person.level];
  const details = [];
  if (person.context) details.push(typeof person.context === 'string' ? `<p>${esc(person.context)}</p>`
    : renderKvGrid(Object.entries(person.context)));
  if (Object.keys(person.profile).length) details.push(renderKvGrid(Object.entries(person.profile)));
  const workflows = Object.entries(person.workflows).map(([id, w]) => {
    const rows = person.sessions.filter(s => s.workflows.includes(id));
    const exams = rows.filter(s => s.phase === 'terminal').length;
    return `<button class="wf-choice ${colorOf(id)}" aria-pressed="${id === flow}" data-workflow="${esc(id)}">
      <span class="wf-id">${esc(id)}</span>
      <span class="wf-choice-body"><span class="wf-choice-name">${esc(w.name)}</span>
      <small>学习 ${rows.length - exams} · 终测 ${exams}</small></span></button>`;
  });
  return `<div class="card-title-row">
    <h2><span class="lv-badge lv-${person.level}">L${person.level}</span> ${esc(person.label)}
      ${person.label === person.user_id ? '' : `<code>${esc(person.user_id)}</code>`}</h2>
    <span class="small">${person.backend ? backendName[person.backend] + ' · ' : ''}${Object.keys(person.workflows).length} 个工作流 · ${person.active} 项现行习惯 · ${person.cross} 场跨工作流终测</span>
  </div>
  <p class="level-caption"><strong>${name}</strong>　${note}</p>
  ${details.length ? `<details class="inline-fold bio"><summary>人物背景</summary>${details.join('')}</details>` : ''}
  <div class="wf-choices">${workflows.join('')}</div>`;
}

function grid() {
  const phases = [['learning', '学习'], ['terminal', '终测']];
  const groups = phases.map(([phase, title]) => {
    const rows = person.sessions.filter(s => s.phase === phase);
    const tiles = rows.map(s => {
      const owners = s.workflows.join('+');
      const hint = `${s.session_id} · ${owners}${s.gated.size ? ' · 写前确认' : ''}\n${s.initial_prompt}`;
      return `<li><button class="session-tile ${colorOf(s.workflows[0])}" data-sid="${esc(s.session_id)}"
        aria-pressed="${s === current}" title="${esc(hint)}">
        ${s.gated.size ? '<span class="tile-gate-dot" aria-label="写前确认"></span>' : ''}
        <b>${esc(s.tag)}</b><span class="wf-id">${esc(owners)}</span>
      </button></li>`;
    });
    return `<section class="session-phase"><h4>${title}<span class="phase-count">${rows.length} 场</span>
      <span class="small">${phase === 'learning' ? '按实际学习顺序排列，# 表示序号，E 表示补充场。' : '学习结束后冻结助手状态，每场独立评测。'}</span></h4>
      <ol class="session-grid">${tiles.join('')}</ol></section>`;
  });
  return `<header class="card-hd"><div class="card-title-row"><h3>01　全部场次</h3>
    <span class="small">跨工作流的场次只统计一次。${person.sessions.some(s => s.gated.size) ? '橙点表示写前确认。' : ''}</span>
    </div></header><div class="card-body">${groups.join('')}</div>`;
}

function definitions(w, prefs) {
  const rows = prefs.map(([key, pref]) => {
    const old = pref.replaces && person.preferences[pref.replaces];
    const update = old ? `<div class="old-version"><p><strong>旧版 · ${esc(pref.replaces)}</strong>${esc(old.choice)}</p>
      ${preferenceText(old)}</div>` : '';
    return `<details class="pref-row" id="pref-${esc(key)}">
      <summary><span class="pref-id">${esc(key)}</span><span class="pref-text">${esc(pref.choice)}</span>
      <span class="scope-toggle">${old ? '对照与更新' : '查看对照'}</span></summary>
      <div class="scope-text">${preferenceText(pref)}${update}</div>
    </details>`;
  });
  return `<div class="card pref-panel ${colorOf(flow)}">
    <header class="card-hd is-tinted">
      <span class="card-kicker">02 · 现行习惯与常规做法</span>
      <div class="wf-heading"><span class="wf-id">${esc(flow)}</span><h3>${esc(w.name)}</h3></div>
    </header>
    <div class="card-body">
      ${w.deliverable ? `<div class="deliverable"><span class="deliv-label">交付物</span><span class="deliv-text">${esc(w.deliverable)}</span></div>` : ''}
      ${w.typical_matters.length ? `<details class="inline-fold"><summary>典型任务</summary>
        <ul class="list">${w.typical_matters.map(m => `<li>${esc(m)}</li>`).join('')}</ul></details>` : ''}
      ${rows.join('')}
    </div>
  </div>`;
}

function choiceState(s, key, pref) {
  if (s.phase === 'terminal') return ['考查', 'used'];
  if (!s.first.includes(key)) return ['复用', 'used'];
  return pref.replaces ? ['替换', 'pause'] : ['新增', 'mark'];
}

function matrix(prefs) {
  const columns = person.sessions.filter(s => s.workflows.includes(flow));
  const lessons = columns.filter(s => s.phase === 'learning').length;
  const split = i => i === lessons ? 'phase-split' : '';
  const head = columns.map((s, i) => `<th class="${split(i)}"><button data-sid="${esc(s.session_id)}" aria-pressed="${s === current}">
    ${esc(s.tag)}<small>${esc(s.workflows.join('+'))}</small></button></th>`);
  const rows = prefs.map(([key, pref]) => {
    let version;
    const cells = columns.map((s, i) => {
      const found = s.versions.find(v => v === key || v === pref.replaces);
      if (found) version = person.preferences[found];
      const [name, state] = found ? choiceState(s, found, version) : version ? ['延续', 'idle'] : ['—', 'off'];
      const hint = `${s.tag} · ${name} · ${version?.choice || '尚未教学'}`;
      return `<td class="${split(i)}"><button class="${state}${s === current ? ' sel' : ''}" data-sid="${esc(s.session_id)}"
        title="${esc(hint)}" aria-label="${esc(hint)}">${name}</button></td>`;
    });
    return `<tr><th scope="row"><button class="pref-ref" data-pref="${esc(key)}">${esc(key)}</button></th>${cells.join('')}</tr>`;
  });
  return `<div class="card ${colorOf(flow)}"><header class="card-hd is-tinted">
    <h3>03　${esc(flow)} 的习惯矩阵</h3></header>
    <div class="card-body"><div class="scroll"><table class="matrix" style="min-width:${110 + 79 * columns.length}px">
      <thead><tr><th></th><th class="phase" colspan="${lessons}">学习 · ${lessons}</th>
        <th class="phase phase-split" colspan="${columns.length - lessons}">终测 · ${columns.length - lessons}</th></tr>
        <tr><th>习惯</th>${head.join('')}</tr></thead>
      <tbody>${rows.join('')}</tbody></table></div>
      <p class="field-desc matrix-desc">横线表示尚未教学，延续表示习惯仍有效、本场未考查。点击行名看定义，点击场号或单元格看详情。跨工作流的场次在各自的矩阵中都能打开。</p>
    </div></div>`;
}

function directory(indices) {
  const rows = indices.map(i => {
    const p = roster[i];
    return `<tr><td><span class="lv-badge lv-${p.level}">L${p.level}</span></td>
      <td><button data-index="${i}">${esc(p.label)}<small>${esc(p.user_id)}</small></button></td>
      <td>${backendName[p.backend] || '—'}</td>
      ${['workflows','active','learning','terminal','cross','new_set','approval'].map(key =>
        `<td class="num-r">${p[key]}</td>`).join('')}</tr>`;
  });
  return `<div class="card"><header class="card-hd"><h3>人物总览 · ${rows.length} 人</h3>
    <p class="field-desc">每人一行，点姓名打开蓝图。跨工作流、新组合、写前确认均为终测场数，同一场只统计一次。</p></header>
    <div class="scroll"><table class="data-table"><thead><tr><th>等级</th><th>人物与编号</th><th>工具环境</th>
    <th>工作流</th><th>现行习惯</th><th>学习</th><th>终测</th><th>跨工作流</th><th>新组合</th><th>写前确认</th>
    </tr></thead><tbody>${rows.join('')}</tbody></table></div></div>`;
}

function drawSession() {
  const prefs = Object.entries(person.preferences).filter(([, p]) => p.active && p.workflow === flow);
  qs('defs').innerHTML = definitions(person.workflows[flow], prefs);
  qs('timeline').innerHTML = matrix(prefs);
  qs('session-detail').innerHTML = sessionDetail(person, current, origin);
  qs('current-session').textContent = `详情 · ${current.tag}`;
  document.querySelectorAll('.wf-choice').forEach(b => b.setAttribute('aria-pressed', b.dataset.workflow === flow));
  document.querySelectorAll('.session-tile').forEach(b => b.setAttribute('aria-pressed', b.dataset.sid === current.session_id));
  const scroller = qs('timeline').querySelector('.scroll');
  const cell = scroller.querySelector('[aria-pressed=true]');
  scroller.scrollLeft = cell.getBoundingClientRect().left - scroller.getBoundingClientRect().left - scroller.clientWidth / 2;
  const hash = ['L' + person.level, person.user_id, current.session_id, flow].map(encodeURIComponent).join('/');
  history.replaceState(null, '', '#' + hash);
}

function drawPerson() {
  qs('case').hidden = false;
  qs('directory').hidden = true;
  qs('overview').setAttribute('aria-pressed', false);
  qs('overview').textContent = '人物总览';
  qs('people').value = person.index;
  qs('subject').textContent = `L${person.level} / ${person.user_id}`;
  qs('identity').innerHTML = identity();
  qs('sessions').innerHTML = grid();
  drawSession();
}

function filterPeople() {
  const query = qs('search').value.trim().toLowerCase();
  const indices = roster.map((p, i) => i).filter(i => {
    const p = roster[i];
    return (!level || level === p.level) &&
      [p.label, p.user_id, backendName[p.backend], p.search].join(' ').toLowerCase().includes(query);
  });
  qs('levels').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', Number(b.dataset.level) === level));
  qs('people').replaceChildren(...indices.map(i => {
    const p = roster[i];
    return new Option(`L${p.level} · ${p.label}  /  ${p.user_id}`, i);
  }));
  qs('people').disabled = qs('overview').disabled = indices.length === 0;
  qs('empty').hidden = indices.length > 0;
  qs('directory').hidden = !overview || !indices.length;
  qs('case').hidden = overview || !indices.length;
  if (!indices.length) return;
  if (!indices.includes(person.index)) loadPerson(indices[0]);
  qs('people').value = person.index;
  if (!overview) return drawPerson();
  qs('overview').setAttribute('aria-pressed', true);
  qs('overview').textContent = '返回蓝图';
  qs('directory').innerHTML = directory(indices);
}

function showSection(id) {
  const section = qs(id);
  if (id === 'session-detail') section.focus({preventScroll: true});
  section.scrollIntoView({block: 'start'});
}

function chooseSession(next, owner, back) {
  current = next;
  flow = owner || (current.workflows.includes(flow) ? flow : current.workflows[0]);
  origin = back;
  drawSession();
  showSection('session-detail');
}

function choosePerson(index) {
  overview = false;
  loadPerson(index);
  drawPerson();
  showSection('top');
}

qs('search').addEventListener('input', filterPeople);
qs('people').addEventListener('change', e => choosePerson(Number(e.target.value)));
qs('overview').addEventListener('click', () => { overview = !overview; filterPeople(); });
qs('reset').addEventListener('click', () => { level = 0; qs('search').value = ''; filterPeople(); });

document.addEventListener('click', async e => {
  const button = e.target.closest('button');
  if (!button || button.disabled) return;
  const d = button.dataset;
  if (d.level) {
    level = Number(d.level);
    filterPeople();
  } else if (d.index) {
    choosePerson(Number(d.index));
  } else if (d.section) {
    showSection(d.section);
  } else if (d.workflow) {
    flow = d.workflow;
    if (!current.workflows.includes(flow)) {
      current = person.sessions.find(s => s.workflows.includes(flow));
      origin = null;
    }
    drawSession();
    showSection('defs');
  } else if (d.pref) {
    const key = person.preferences[d.pref].replaced_by || d.pref;
    const owner = person.preferences[key].workflow;
    if (owner !== flow) {
      flow = owner;
      drawSession();
    }
    const row = qs('pref-' + key);
    row.open = true;
    row.querySelector('summary').focus({preventScroll: true});
    row.scrollIntoView({block: 'center'});
  } else if (d.sid) {
    chooseSession(person.byId.get(d.sid));
  } else if (d.step) {
    chooseSession(person.sessions[person.sessions.indexOf(current) + Number(d.step)]);
  } else if (d.source) {
    chooseSession(person.byId.get(d.source), d.owner, origin || {session: current, flow});
  } else if (button.id === 'return-source') {
    chooseSession(origin.session, origin.flow);
  } else if (button.id === 'all-tools') {
    toggleAllTools(button);
  } else if (d.copy) {
    e.preventDefault();
    const content = qs('session-detail').querySelector(d.copy);
    const idle = button.textContent;
    try {
      await navigator.clipboard.writeText(content.textContent);
      button.textContent = '已复制';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(content);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      button.textContent = '已选中，请手动复制';
    }
    setTimeout(() => { button.textContent = idle; }, 1800);
  }
});

const total = key => number(roster.reduce((sum, p) => sum + p[key], 0));
qs('totals').textContent = `${roster.length} 人　${total('workflows')} 个工作流　${total('learning')} 场学习　${total('terminal')} 场终测`;
qs('levels').innerHTML = [0, 1, 2, 3].filter(value => !value || roster.some(p => p.level === value))
  .map(value => `<button data-level="${value}">${value ? 'L' + value : '全部'}</button>`).join('');
const [lv, uid, sid, wid] = location.hash.slice(1).split('/');
const initial = roster.findIndex(p => 'L' + p.level === lv && encodeURIComponent(p.user_id) === uid);
loadPerson(initial < 0 ? 0 : initial);
const target = person.sessions.find(s => encodeURIComponent(s.session_id) === sid);
if (target) {
  current = target;
  flow = current.workflows.find(id => encodeURIComponent(id) === wid) || current.workflows[0];
}
filterPeople();
if (target) showSection('session-detail');
