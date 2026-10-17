/* ==========================================================================
   空间生物学知识超图平台 — 前端逻辑
   原生 JS + fetch，零构建依赖
   ========================================================================== */
'use strict';

/* ------------------------------ 基础工具 ------------------------------ */

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const state = {
  kg: '',
  kgStats: null,
  llm: { base_url: '', api_key: '', model: '' },
  webResults: [],
  lastComparisonMd: '',
  lastReasonFile: '',
  sources: [],
};

function toast(msg, kind = '') {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast show ' + kind;
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.className = 'toast ' + kind; }, 3600);
}

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  const text = await res.text();
  let data;
  try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}
const post = (p, b) => api(p, { method: 'POST', body: JSON.stringify(b) });

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (v, d = 3) => (v === null || v === undefined || isNaN(v)) ? '—' : Number(v).toFixed(d);
const pct = (v) => (v === null || v === undefined || isNaN(v)) ? '—' : (Number(v) * 100).toFixed(1) + '%';
const lines = (v) => String(v || '').split('\n').map((s) => s.trim()).filter(Boolean);

/* 对比评测的方法标签（与 scripts/evaluate_comparison.py 的 METHOD_LABELS 保持一致） */
const METHOD_LABELS = {
  none: '无检索（闭卷）',
  web: '联网检索', rag: '向量检索',
  binary: '纯二元关系', hyper: '完整超图',
};

// 老图谱的证据句里可能残留 @[TYPE]$name$ / @TYPE$name$ 标注，展示时只保留实体名。
// 之后再过一遍 pretty()：证据句和描述里同样夹着 LaTeX（`$\mathrm { F e } _ { 3 }
// \mathrm { O } _ { 4 }$`、`$1 / 6 g$`），不清掉就会把 $ 和反斜杠直接摆给用户。
// 顺序要紧：先剥标注（它自带 $ 定界符），再交给 pretty 处理其余行内公式。
const MARKER = /@(?:\[[A-Z_]+\]|[A-Z_]+)\$([^$]+)\$/g;
const cleanEv = (s) => esc(pretty(String(s ?? '').replace(MARKER, '$1')));

/* ---------------------- 来源（哪个文档的哪一块） ---------------------- */
/*
   KG 里每条知识单元的来源是 source_files: [{file, chunk_ids}]，
   (文件, 分块) 是配对的 —— 展示时也要保持配对，不能把两个列表分开显示。
*/
const shortFile = (p) => String(p || '').split(/[\\/]/).pop() || '(未知文档)';
const clipTitle = (s, n) => (s.length > n ? s.slice(0, n) + '…' : s);

const srcChips = (sources, max = 3) => {
  const arr = Array.isArray(sources) ? sources.filter((s) => s && (s.file || (s.chunk_ids || []).length)) : [];
  if (!arr.length) return '<span class="muted">无来源信息</span>';
  const out = arr.slice(0, max).map((s) => {
    const ids = Array.isArray(s.chunk_ids) ? s.chunk_ids : [];
    const file = shortFile(s.file);
    const title = String(s.title || '').trim();
    // 有文章标题就把它当主标签 —— 用户想知道的是"出自哪篇文章"。文件名与分块号
    // 仍在 tooltip 里，展开「查看原始分块」后还能看到完整文件名。
    const label = title ? clipTitle(title, 42) : file;
    const tail = !title && ids.length ? ' #' + ids.slice(0, 6).join(',#') : '';
    const extra = !title && ids.length > 6 ? ` +${ids.length - 6}` : '';
    const tip = [title, s.file || '(未配对文件)',
                 ids.length ? '分块 ' + ids.join(', ') : ''].filter(Boolean).join(' · ');
    return `<span class="src-chip" title="${esc(tip)}">${esc(label + tail + extra)}</span>`;
  });
  if (arr.length > max) out.push(`<span class="src-chip muted">+${arr.length - max} 文档</span>`);
  return out.join(' ');
};

/* 「查看原始分块」按钮 + 折叠容器。参数放 data 属性里，避免拼接引号出错。 */
const chunkBtn = (params, label = '查看原始分块') =>
  `<div class="chunk-wrap">
     <button class="btn-mini" data-chunk="${esc(JSON.stringify(params))}"
             onclick="toggleChunks(this)">${esc(label)}</button>
     <div class="chunk-box"></div>
   </div>`;

window.toggleChunks = async function (btn) {
  const wrap = btn.closest('.chunk-wrap');
  const box = wrap.querySelector('.chunk-box');
  if (box.dataset.open === '1') {
    box.dataset.open = '0';
    box.innerHTML = '';
    btn.textContent = '查看原始分块';
    return;
  }
  let params = {};
  try { params = JSON.parse(btn.dataset.chunk || '{}'); } catch { /* 参数损坏则按空处理 */ }
  btn.disabled = true;
  btn.textContent = '读取中…';
  try {
    const qs = new URLSearchParams({ kg: state.kg, ...params });
    const d = await api('/api/kg/chunks?' + qs.toString());
    box.dataset.open = '1';
    box.innerHTML = renderChunks(d);
    btn.textContent = '收起原始分块';
  } catch (e) {
    box.dataset.open = '1';
    box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`;
    btn.textContent = '查看原始分块';
  } finally {
    btn.disabled = false;
  }
};

function renderChunks(d) {
  const srcs = d.source_files || [];
  // 展开视图有位置，直接列"完整标题 + 文件名"；小 chip 放不下完整标题。
  const docs = srcs.filter((s) => s && s.file)
    .map((s) => `<div class="src-doc">${s.title ? esc(s.title) + ' ' : ''}<span class="mono">${esc(shortFile(s.file))}</span></div>`)
    .join('');
  const head = docs ? `<div class="src-docs">${docs}</div>`
                    : `<div class="src-row">${srcChips(srcs)}</div>`;
  if (!d.found) {
    const notes = (d.notes || []).map((n) => `<li>${esc(n)}</li>`).join('');
    return head + `<p class="muted">未能取到原文分块${
      d.resolved_file ? `（候选缓存：${esc(d.resolved_file)}）` : ''}</p>` +
      (notes ? `<ul class="chunk-notes">${notes}</ul>` : '');
  }
  const body = d.chunks.map((c) => `
    <div class="chunk">
      <div class="chunk-head">
        ${c.title ? `<span class="chunk-title">${esc(c.title)}</span>` : ''}<span class="mono">${esc(shortFile(c.source_file))} #${c.chunk_index}</span>
        <span class="muted">${esc(c.origin)} · ${c.char_count} 字符</span>
      </div>
      <pre class="chunk-text">${esc(c.text)}</pre>
    </div>`).join('');
  const warn = (d.notes || []).length
    ? `<ul class="chunk-notes">${d.notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>` : '';
  return head + `<div class="muted">命中 ${d.chunks.length} 块${
    d.missing && d.missing.length ? `，缺失索引 ${d.missing.join(', ')}` : ''}</div>` + warn + body;
}


/* 「指标分布」页的图谱多选：勾几份就画几组对比。复用的是 /api/health 已经返回的
   图谱列表，不必新加接口。 */
function checkedKgs(sel) {
  return $$(sel + ' input[type=checkbox]:checked').map((el) => el.dataset.kg).filter(Boolean);
}

function fillKgPicker(sel, kgs, current) {
  const box = $(sel);
  if (!box) return;
  if (!kgs.length) { box.innerHTML = '<span class="muted">没有可选图谱</span>'; return; }
  // 保留用户已经勾过的；首次填充默认只勾当前加载的那份
  const checked = new Set(checkedKgs(sel));
  if (!checked.size && current) checked.add(current);
  box.innerHTML = kgs.map((k) => `
    <label class="check"><input type="checkbox" data-kg="${esc(k.name)}"
      ${checked.has(k.name) ? 'checked' : ''} /> ${esc(k.name)}
      <span class="muted">(${k.size_mb} MB)</span></label>`).join('');
}

const VERDICT_CLASS = {
  supported: 'tag-green', correct: 'tag-green',
  unsupported: 'tag-red', incorrect: 'tag-red',
  partial: 'tag-warn',
};
const verdictTag = (v, label) =>
  `<span class="tag ${VERDICT_CLASS[v] || 'tag'}">${esc(label || v || '—')}</span>`;
const VERDICT_ZH = {
  supported: '外部有支持证据', unsupported: '外部未见支持证据',
  correct: '正确', partial: '部分正确', incorrect: '错误',
};

/* ------------------------------ 视图切换 ------------------------------ */

const VIEW_TITLES = {
  overview: '总览', browse: '知识图谱', reason: '单问题推理',
  'batch-reason': '批量推理', validate: '外部断言核验',
  baseline: '联网检索基线', comparison: '四方法对比',
  'baseline-compare': '基线对比',
  'stats-quality': '指标分布', 'stats-conflict': '冲突与重复', 'stats-verify': '抽样验证',
  jobs: '任务', files: '输出产物', config: '参数配置',
};

//: 实体列表的排序键 -> 中文（后端返回的是内部键名，直接显示会露出 degree 这类英文）
const SORT_LABELS = {
  degree: '连接度', relevance: '相关性', confidence: '置信度', name: '名称',
};

function showView(name) {
  $$('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  $$('.view').forEach((v) => v.classList.toggle('active', v.id === 'view-' + name));
  $('#view-title').textContent = VIEW_TITLES[name] || name;
  if (name === 'jobs') refreshJobs();
  if (name === 'files') refreshFiles('');
  if (name === 'config') refreshConfig();
  if (name === 'validate') { if (!state.sources.length) refreshConfig(); else renderSources(); }
  if (name === 'browse') { if (!$('#ent-list').dataset.loaded) searchEntities(); drawGraph(); }
}

$$('.nav-item').forEach((b) => b.addEventListener('click', () => showView(b.dataset.view)));

/* ------------------------------ 健康检查 / KG ------------------------------ */

async function refreshHealth(refresh = false, preferredKg = '') {
  try {
    const h = await api('/api/health?refresh=' + refresh);
    $('#health-dot').className = 'dot dot-ok';
    const bits = [h.llm_available ? (h.model || 'LLM 就绪') : 'LLM 未就绪'];
    if (h.tavily_available) bits.push('联网✓');
    if (h.bioportal_available) bits.push('本体✓');
    $('#health-text').textContent = bits.join(' · ');

    const sel = $('#kg-select');
    // preferredKg：启动时从 localStorage 带回来的上次选择。
    // 这里必须**在建 option 之前**就知道它，否则会先按默认图谱加载一次、
    // 再被表单恢复改成另一个，白跑一遍加载。
    const current = sel.value || preferredKg;
    if (h.kgs?.length) {
      sel.innerHTML = h.kgs.map((k) =>
        `<option value="${esc(k.name)}">${esc(k.name)} (${k.size_mb} MB)</option>`).join('');
      if (current && h.kgs.some((k) => k.name === current)) sel.value = current;
      else { state.kg = h.kgs[0].name; sel.value = state.kg; }
      if (!state.kgStats) await loadKG(state.kg);
    }

    // 基线对比页的 KG 下拉复用同一份图谱列表
    const bc = $('#bc-ours');
    if (bc && h.kgs?.length) {
      const cur = bc.value;
      bc.innerHTML = h.kgs.map((k) =>
        `<option value="${esc(k.name)}">${esc(k.name)} (${k.size_mb} MB)</option>`).join('');
      if (cur && h.kgs.some((k) => k.name === cur)) bc.value = cur;
    }

    // 「指标分布」页的图谱多选：勾几份就画几组对比（默认只勾当前加载的那份）
    fillKgPicker('#sq-kg-list', h.kgs || [], state.kg);
  } catch (e) {
    $('#health-dot').className = 'dot dot-err';
    $('#health-text').textContent = '后端未连接';
  }
}

async function loadKG(name) {
  try {
    toast('正在加载 ' + name + ' …');
    const d = await post(`/api/kg/load?name=${encodeURIComponent(name)}`);
    state.kg = d.name;
    state.kgStats = d;
    toast(`已加载 ${d.name}：实体 ${d.n_entities}，关系 ${d.n_binary_relations}，超边 ${d.n_hyperedges}`, 'ok');
    renderOverview(d);
    await refreshTypes();
    $('#ent-list').dataset.loaded = '';
  } catch (e) {
    toast('加载失败: ' + e.message, 'err');
  }
}

$('#kg-load').addEventListener('click', () => loadKG($('#kg-select').value));
$('#kg-select').addEventListener('change', (e) => { state.kg = e.target.value; });
/* --------- LLM 接入点设置（Base URL / API Key / Model） ---------
   以前是一个渠道下拉（local / siliconflow / icompify），渠道名既暴露实现又逼着
   代码里维护一份渠道清单。现在直接填 OpenAI 兼容接口的三项，留空就用服务器 .env。 */

const LLM_STORE = 'spacekg.llm';

function loadLLMSettings() {
  try {
    const raw = localStorage.getItem(LLM_STORE);
    if (raw) state.llm = Object.assign({ base_url: '', api_key: '', model: '' }, JSON.parse(raw));
  } catch { state.llm = { base_url: '', api_key: '', model: '' }; }
}

function llmPayload() {
  return {
    llm_base_url: (state.llm.base_url || '').trim() || null,
    llm_api_key: (state.llm.api_key || '').trim() || null,
    llm_model: (state.llm.model || '').trim() || null,
  };
}

function renderLLMStatus() {
  const any = state.llm.base_url || state.llm.api_key || state.llm.model;
  $('#llm-status').textContent = any ? '已设置（只影响浏览器发出的请求）' : '使用服务器 config/.env';
}

function syncLLMInputs() {
  $('#llm-base-url').value = state.llm.base_url || '';
  $('#llm-api-key').value = state.llm.api_key || '';
  $('#llm-model').value = state.llm.model || '';
  renderLLMStatus();
}

$('#llm-toggle').addEventListener('click', () => {
  const panel = $('#llm-panel');
  panel.hidden = !panel.hidden;
});

$('#llm-save').addEventListener('click', () => {
  state.llm = {
    base_url: $('#llm-base-url').value.trim(),
    api_key: $('#llm-api-key').value.trim(),
    model: $('#llm-model').value.trim(),
  };
  try { localStorage.setItem(LLM_STORE, JSON.stringify(state.llm)); } catch { /* 隐私模式下忽略 */ }
  renderLLMStatus();
  toast('LLM 设置已保存');
});

$('#llm-reset').addEventListener('click', () => {
  state.llm = { base_url: '', api_key: '', model: '' };
  try { localStorage.removeItem(LLM_STORE); } catch { /* 同上 */ }
  syncLLMInputs();
  fillLLMDefaults(true);
  toast('已恢复服务器默认接入点');
});

/** 服务器 .env 里的接入点，只在本地没设置时用来预填输入框。 */
async function fillLLMDefaults(force = false) {
  try {
    const h = await api('/api/health');
    const llm = h.llm || {};
    if (force || !state.llm.base_url) {
      if (!state.llm.base_url) $('#llm-base-url').placeholder = llm.base_url || 'http://localhost:11434/v1';
      if (!state.llm.model) $('#llm-model').placeholder = llm.model || '';
    }
    if (h.llm_available === false) toast('LLM 接入点未配置', 'err');
  } catch { /* 健康检查失败不阻断界面 */ }
}

/* ------------------------------ 总览 ------------------------------ */

const CAPS = [
  ['✦', '单问题推理', '意图识别 → 超图邻域检索 → 机制证据检索 → 回答生成 → 图谱执行 → 轨迹审计 → 根因分析 → 迭代', 'reason'],
  ['⇉', '批量推理', '一次提交多个问题，可同时跑「含超边 / 不含超边」两种配置', 'batch-reason'],
  ['⇄', '外部断言核验', 'BioPortal / Open Targets / DGIdb / STRING / Europe PMC / 外部超图', 'validate'],
  ['⧉', '联网检索基线', 'ReAct 智能体调用联网检索、文献检索、外部图谱', 'baseline'],
  ['⚖', '四方法对比', '联网检索 / 向量检索 / 纯二元关系 / 完整超图 同尺度评分，生成论文表 6', 'comparison'],
  ['◔', '指标分布', '置信度 / 清晰度 / 相关性 的小提琴图与分位数，可下载 SVG/PDF/PNG', 'stats-quality'],
  ['⚠', '冲突与重复', '运行期拦截率、去重合并情况、事后残留冲突率与残留重复率', 'stats-conflict'],
  ['✓', '抽样验证', 'LLM 抽样复核抽取准确性（论文表 5），复用同一套核验器', 'stats-verify'],
  ['⬡', '知识图谱浏览', '实体检索、详情（出边/入边/超边）、子图可视化', 'browse'],
  ['▤', '任务与产物', '后台任务进度、输出文件浏览、下载与在线预览', 'files'],
];

function renderOverview(d) {
  const s = d.stats || {};
  const cards = [
    ['实体总数', d.n_entities, '', true],
    ['二元关系', d.n_binary_relations, '', true],
    ['超边（n≥3）', d.n_hyperedges, `平均 ${num(s.avg_hyperedge_size, 2)} 个实体`, true],
    ['已映射本体 ID', s.n_mapped_entities || 0,
      d.n_entities ? pct((s.n_mapped_entities || 0) / d.n_entities) + ' 映射率' : ''],
    ['实体平均置信度', num(s.entity_quality?.confidence, 3), ''],
    ['超边平均置信度', num(s.hyperedge_quality?.confidence, 3), ''],
  ];
  $('#stat-cards').innerHTML = cards.map(([k, v, sub, accent]) =>
    `<div class="card${accent ? ' accent' : ''}"><div class="k">${esc(k)}</div>
     <div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`).join('');

  $('#cap-grid').innerHTML = CAPS.map(([ic, t, d2, view]) =>
    `<div class="cap"><div class="cap-ic">${ic}</div><h3>${esc(t)}</h3>
      <p>${esc(d2)}</p>
      <button class="btn btn-sm" data-goto="${view}">进入</button></div>`).join('');
  $$('#cap-grid [data-goto]').forEach((b) =>
    b.addEventListener('click', () => showView(b.dataset.goto)));

  const types = s.entity_types || {};
  const entries = Object.entries(types);
  const max = Math.max(1, ...entries.map(([, v]) => v));
  $('#type-chart').innerHTML = entries.map(([k, v]) =>
    `<div class="bar-row"><span>${esc(k)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(v / max * 100).toFixed(1)}%"></div></div>
      <span class="bar-val">${v}</span></div>`).join('') || '<p class="muted">无数据</p>';

  const bar = (name, val) => `<div class="bar-row"><span>${esc(name)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${((val || 0) * 100).toFixed(1)}%"></div></div>
      <span class="bar-val">${num(val, 2)}</span></div>`;
  $('#quality-block').innerHTML = `
    <div class="subhead">平均置信度</div>
    <div class="bars">
      ${bar('实体', s.entity_quality?.confidence)}
      ${bar('二元关系', s.binary_quality?.confidence)}
      ${bar('超边', s.hyperedge_quality?.confidence)}
    </div>
    <div class="subhead">平均清晰度</div>
    <div class="bars">
      ${bar('实体', s.entity_quality?.clarity)}
      ${bar('二元关系', s.binary_quality?.clarity)}
      ${bar('超边', s.hyperedge_quality?.clarity)}
    </div>
    <div class="subhead">平均相关性</div>
    <div class="bars">
      ${bar('实体', s.entity_quality?.relevance)}
      ${bar('二元关系', s.binary_quality?.relevance)}
      ${bar('超边', s.hyperedge_quality?.relevance)}
    </div>`;
}

/* ------------------------------ 知识图谱 ------------------------------ */

async function refreshTypes() {
  try {
    const t = await api(`/api/kg/types?kg=${encodeURIComponent(state.kg)}`);
    $('#ent-type').innerHTML = '<option value="">全部类型</option>' +
      Object.entries(t.entity_types || {}).map(([k, v]) =>
        `<option value="${esc(k)}">${esc(k)} (${v})</option>`).join('');
  } catch (e) { /* 静默 */ }
}

async function searchEntities() {
  const p = new URLSearchParams({
    kg: state.kg,
    q: $('#ent-q').value.trim(),
    type: $('#ent-type').value,
    sort: $('#ent-sort').value,
    limit: $('#ent-limit').value,
  });
  try {
    const d = await api('/api/kg/entities?' + p.toString());
    $('#ent-list').dataset.loaded = '1';
    if (!d.items.length) {
      $('#ent-list').innerHTML = '<p class="muted">没有匹配的实体</p>';
      return;
    }
    $('#ent-list').innerHTML =
      `<p class="muted">共 ${d.total} 条，显示前 ${d.items.length} 条（排序：${esc(SORT_LABELS[d.sort] || d.sort)}）</p>` +
      d.items.map((e) => `
        <div class="item clickable" onclick="loadEntity(${jsArg(e.name)})">
          <div class="item-head">
            <span class="item-title">${esc(pretty(e.name))}</span>
            <span class="tag">${esc(e.type)}</span>
          </div>
          <div class="item-sub">连接度 ${e.degree} · 本体 ${esc(e.normalized_id || 'N/A')}
            · 置信度 ${num(e.quality?.confidence, 2)}</div>
        </div>`).join('');
  } catch (e) {
    toast('检索失败: ' + e.message, 'err');
  }
}

window.loadEntity = async function (name) {
  try {
    const d = await api(`/api/kg/entity?kg=${encodeURIComponent(state.kg)}&name=${encodeURIComponent(name)}`);
    if (!d.found) {
      // 后端只在**精确命中**时返回实体；这里必须明说"没找到"，
      // 而不是退而显示一个相似实体 —— 那会变成"点 A 显示 B"。
      const sg = (d.suggestions || []).filter(Boolean);
      $('#ent-detail-name').textContent = pretty(name);
      $('#ent-detail').innerHTML =
        `<p class="muted">当前图谱 <b>${esc(state.kg)}</b> 里没有名为 `
        + `<b>${esc(pretty(name))}</b> 的实体（名称需完全一致，仅大小写和首尾空格忽略）。</p>`
        + (sg.length
          ? `<div class="subhead">你是不是想找（只是名称相似，未做核实）</div>`
            + sg.map((s) => `
              <div class="item clickable" onclick="loadEntity(${jsArg(s)})">
                <div class="item-head"><span class="item-title">${esc(pretty(s))}</span></div>
              </div>`).join('')
          : '<p class="muted">也没有相近的名字。</p>');
      toast('未找到该实体', 'err');
      return;
    }
    const e = d.entity;
    $('#ent-detail-name').textContent = pretty(e.name);
    const rel = (r) => `<div class="evidence">${esc(pretty(r.head))} <b>--[${esc(pretty(r.relation))}]--&gt;</b> ${esc(pretty(r.tail))}
      <div class="src">置信度 ${num(r.confidence, 2)}</div>
      ${r.evidence_sentence ? `<div class="quote">${cleanEv(r.evidence_sentence)}</div>` : ''}
      <div class="src-row">${srcChips(r.source_files)}</div>
      ${chunkBtn({ kind: 'binary', head: r.head, relation: r.relation, tail: r.tail })}</div>`;
    $('#ent-detail').innerHTML = `
      <div class="kv">
        <dt>类型</dt><dd><span class="tag">${esc(e.type)}</span></dd>
        <dt>本体 ID</dt><dd class="mono">${esc(e.normalized_id || 'N/A')}</dd>
        <dt>连接度</dt><dd>${e.degree}</dd>
        <dt>质量分</dt><dd>置信度 ${num(e.quality?.confidence, 2)} · 清晰度 ${num(e.quality?.clarity, 2)} · 相关性 ${num(e.quality?.relevance, 2)}</dd>
        <dt>描述</dt><dd>${cleanEv(e.description || '—')}</dd>
        <dt>证据句</dt><dd>${e.evidence_sentence ? `<span class="quote">${cleanEv(e.evidence_sentence)}</span>` : '—'}</dd>
        <dt>来源</dt><dd><div class="src-row">${srcChips(e.source_files, 6)}</div></dd>
      </div>
      <div class="subhead">原始分块</div>
      ${chunkBtn({ kind: 'entity', name: e.name }, '查看该实体的原始分块')}
      <div class="subhead">出边 (${d.out_relations.length})</div>
      ${d.out_relations.slice(0, 12).map(rel).join('') || '<p class="muted">无</p>'}
      <div class="subhead">入边 (${d.in_relations.length})</div>
      ${d.in_relations.slice(0, 12).map(rel).join('') || '<p class="muted">无</p>'}
      <div class="subhead">关联超边 (${d.hyperedges.length})</div>
      ${d.hyperedges.slice(0, 8).map((h) => `<div class="evidence">(${esc(h.entities.map(pretty).join(', '))})
        <div class="src">${cleanEv((h.description || '').slice(0, 220))}</div>
        ${h.evidence_sentence ? `<div class="quote">${cleanEv(h.evidence_sentence)}</div>` : ''}
        <div class="src-row">${srcChips(h.source_files)}</div>
        ${chunkBtn({ kind: 'hyperedge', entities: h.entities.join('|'), description: h.description })}</div>`).join('') || '<p class="muted">无</p>'}
    `;
    $('#graph-focus').value = e.name;
  } catch (err) {
    toast('加载详情失败: ' + err.message, 'err');
  }
};

$('#ent-search').addEventListener('click', searchEntities);
$('#ent-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') searchEntities(); });
['ent-type', 'ent-sort', 'ent-limit'].forEach((id) =>
  $('#' + id).addEventListener('change', searchEntities));

/* ------------------------------ 子图 ------------------------------ */
/*
   功能：力导向布局 + 按类别筛选 + 滚轮缩放 + 拖拽平移 + 悬停高亮
        + 拖拽节点（松手弹性回弹）+ 超边元节点 + 有向箭头。
   坐标系统：world（布局坐标）→ screen（画布像素）。
   屏幕坐标 = world × k + t，其中 k 为缩放系数，t 为平移量。

   两类节点：
     · 实体   kind='entity'    —— 圆，颜色按实体类型
     · 超边   kind='hyperedge' —— 菱形元节点，用**无向**边连到它的每个成员实体
   只有二元关系有方向（带箭头）；"若干实体共同参与同一过程"没有方向可言。
*/

const TYPE_COLOR = {
  DISEASE: '#C97B72', PHENOTYPE: '#D9A05B', ANATOMY: '#C99A6B', CELL: '#6BA3A8',
  ORGANISM: '#8FB07A', GENE: '#7B9BD1', PROTEIN: '#A48BC4', CHEMICAL_OR_DRUG: '#6BA05C',
  BIOLOGICAL_PROCESS: '#7FA9C4', METHOD: '#9AA39B', ENVIRONMENTAL_FACTOR: '#C7B65E',
  ORGANIZATION: '#A79A8E', Unknown: '#A8AEA6',
  // 超边用中性的石板灰 + 菱形：它表达的是"结构"而不是某类生物学实体，
  // 用彩色会和实体类型混淆。
  __hyper__: '#7C8B93',
};

/** 超边的伪类别名：图例与筛选把它当成一个"类别"来开关。 */
const HYPER_TYPE = '__hyper__';
const TYPE_LABEL = { [HYPER_TYPE]: '超边' };
const typeLabel = (t) => TYPE_LABEL[t] || t;

/* 缩放上下限。原来 0.15–8 倍没有意义：缩到 0.15 标签全糊、放大 8 倍只剩一个圆点。
   收进"还能看清内容"的区间。 */
const K_MIN = 0.35, K_MAX = 3.5;
// 判定"点击"还是"拖动"的位移阈值（像素）：超过则不打开实体详情
const DRAG_CLICK_THRESHOLD = 4;

/** 布局用的物理参数。
 *
 *  **只在初始布局里跑**，交互时不跑 —— 见文件末尾"为什么拖动不启动物理"的说明。
 */
const PHYS = {
  repulsion: 2600,      // 节点间斥力
  spring: 0.045,        // 边弹簧系数
  idealLength: 68,      // 边理想长度
  gravity: 0.022,       // 向心引力
  damping: 0.82,        // 阻尼（配合退火收敛）
  maxVelocity: 22,
  cell: 90,
};

const graph = {
  nodes: [],          // {id,kind,type,degree,x,y,r,members?}
  links: [],          // {source,target,relation,confidence,kind,directed}
  byId: new Map(),
  adj: new Map(),     // id -> Set(邻居 id)，用于悬停高亮
  hidden: new Set(),  // 被隐藏的类别
  types: [],          // 出现过的类别（含计数）
  view: { k: 1, x: 0, y: 0 },
  labels: true,
  edges: true,
  hovered: null,
  // 元素索引（渲染后填充），供悬停高亮/拖动直接改属性
  els: null,
  dragNode: null,     // 正在被拖动的节点 id
};

/* --------- 力导向布局（确定性 + 网格加速） --------- */

/** mulberry32：确定性伪随机，保证同一数据每次布局一致。 */
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * 碰撞分离：把互相重叠的节点推开（标签可读性的关键）。
 *
 * 只在初始布局里用。**不能**放进交互时的实时模拟：分离是硬约束（推到这个距离
 * 就停手），而斥力是软力（在那个距离仍有推力），两者对"该隔多远"的判断不一致，
 * 会互相顶着不收敛 —— 残余速度不归零，整张图看着一直在抖。
 */
function separate(nodes, iterations, gap) {
  const n = nodes.length;
  for (let it = 0; it < iterations; it++) {
    let moved = false;
    for (let i = 0; i < n; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < n; j++) {
        const b = nodes[j];
        const minD = a.r + b.r + gap;
        let dx = b.x - a.x, dy = b.y - a.y;
        let d = Math.hypot(dx, dy);
        if (d >= minD) continue;
        if (d < 1e-6) {
          // 完全重合：给一个确定但各不相同的方向，避免全都朝同一侧弹开
          dx = (i % 7) - 3 + 0.3; dy = (j % 5) - 2 + 0.3;
          d = Math.hypot(dx, dy) || 1;
        }
        const push = (minD - d) * 0.5;
        const ux = dx / d, uy = dy / d;
        a.x -= ux * push; a.y -= uy * push;
        b.x += ux * push; b.y += uy * push;
        moved = true;
      }
    }
    if (!moved) break;
  }
}

/**
 * 力导向物理：斥力（网格加速）+ 边弹簧 + 向心引力 + 积分。
 * 只在 `forceLayout` 的迭代里被反复调用。
 */
function makePhysics(nodes, links, width, height, opts = {}) {
  const P = { ...PHYS, ...opts };
  const n = nodes.length;
  const cx = width / 2, cy = height / 2;
  const idxOf = new Map(nodes.map((nd, i) => [nd.id, i]));
  const E = links
    .map((l) => [idxOf.get(l.source), idxOf.get(l.target)])
    .filter(([a, b]) => a !== undefined && b !== undefined && a !== b);
  const rng = makeRng(0x5EED);
  const key = (gx, gy) => gx * 100003 + gy;

  function step(damp) {
    if (!n) return;
    // --- 网格分桶 ---
    const grid = new Map();
    for (let i = 0; i < n; i++) {
      const nd = nodes[i];
      const k = key(Math.floor(nd.x / P.cell), Math.floor(nd.y / P.cell));
      let bucket = grid.get(k);
      if (!bucket) { bucket = []; grid.set(k, bucket); }
      bucket.push(i);
    }
    // --- 斥力（仅同格与相邻格） ---
    for (let i = 0; i < n; i++) {
      const a = nodes[i];
      const gx = Math.floor(a.x / P.cell), gy = Math.floor(a.y / P.cell);
      for (let ox = -1; ox <= 1; ox++) {
        for (let oy = -1; oy <= 1; oy++) {
          const bucket = grid.get(key(gx + ox, gy + oy));
          if (!bucket) continue;
          for (const j of bucket) {
            if (j <= i) continue;
            const b = nodes[j];
            let dx = a.x - b.x, dy = a.y - b.y;
            let d2 = dx * dx + dy * dy;
            if (d2 < 1e-6) {
              dx = (rng() - 0.5) * 0.6; dy = (rng() - 0.5) * 0.6;
              d2 = dx * dx + dy * dy + 1e-6;
            }
            if (d2 > P.cell * P.cell * 6) continue;
            const d = Math.sqrt(d2);
            const f = P.repulsion / d2;
            const ux = dx / d, uy = dy / d;
            a.vx += ux * f; a.vy += uy * f;
            b.vx -= ux * f; b.vy -= uy * f;
          }
        }
      }
    }
    // --- 弹簧（边） ---
    for (const [i, j] of E) {
      const a = nodes[i], b = nodes[j];
      const dx = b.x - a.x, dy = b.y - a.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1e-6;
      const f = (d - P.idealLength) * P.spring;
      const ux = dx / d, uy = dy / d;
      a.vx += ux * f; a.vy += uy * f;
      b.vx -= ux * f; b.vy -= uy * f;
    }
    // --- 向心引力 + 积分 ---
    for (const nd of nodes) {
      nd.vx += (cx - nd.x) * P.gravity;
      nd.vy += (cy - nd.y) * P.gravity;
      nd.vx *= damp; nd.vy *= damp;
      const sp = Math.hypot(nd.vx, nd.vy);
      if (sp > P.maxVelocity) {
        nd.vx = nd.vx / sp * P.maxVelocity; nd.vy = nd.vy / sp * P.maxVelocity;
      }
      nd.x += nd.vx; nd.y += nd.vy;
    }
  }

  return { step, P };
}

/**
 * 初始布局：用物理跑若干次退火迭代，再做碰撞分离与最后的力平衡收敛。
 * 纯几何计算，无随机性依赖外部库；迭代次数与参数均为显式常量。
 * 300 节点约 400 次迭代，耗时 ~100ms 量级，可在主线程直接跑。
 */
function forceLayout(nodes, links, width, height, opts = {}) {
  const ITER = opts.iterations ?? (nodes.length > 150 ? 260 : 340);
  const n = nodes.length;
  if (!n) return;
  const cx = width / 2, cy = height / 2;

  // 初始位置：黄金角螺旋，比随机分布更均匀，收敛更快
  const GA = Math.PI * (3 - Math.sqrt(5));
  const rng = makeRng(0x5EED);
  const spread = Math.min(width, height) * 0.34;
  nodes.forEach((nd, i) => {
    const a = i * GA + rng() * 0.35;
    const r = spread * Math.sqrt((i + 0.5) / n);
    nd.x = cx + r * Math.cos(a);
    nd.y = cy + r * Math.sin(a);
    nd.vx = 0; nd.vy = 0;
    nd.r = nd.radius || 6;
  });

  const phys = makePhysics(nodes, links, width, height, opts);

  for (let it = 0; it < ITER; it++) {
    const cool = 1 - it / ITER;                 // 温度退火
    phys.step(PHYS.damping * cool + 0.12);      // 越到后面阻尼越大 → 收敛不抖
  }

  // --- 碰撞分离：消除节点重叠（标签可读性的关键） ---
  separate(nodes, 90, 7);
  // --- 分离之后要**重新回到力平衡** ---
  // 分离是把节点硬推开的（纯位移，不看弹簧），推完整个系统就偏离了力平衡 ——
  // 边被拉长、斥力和引力都不满足。这里用重阻尼再收敛一遍，让最终状态同时满足
  // "无重叠"和"力平衡"；然后再清一次收敛可能压出来的少量重叠。
  for (let it = 0; it < 60; it++) {
    phys.step(0.25);
  }
  separate(nodes, 20, 7);

  // --- 把节点云**居中**（注意：不缩放）---
  //
  // 缩放会改变节点间距 —— 弹簧被拉长/压短，力平衡当场被破坏。铺满画布是
  // **视图**的职责，交给 fitGraph 的缩放系数去完成，节点坐标保持物理上自洽。
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const nd of nodes) {
    minX = Math.min(minX, nd.x); maxX = Math.max(maxX, nd.x);
    minY = Math.min(minY, nd.y); maxY = Math.max(maxY, nd.y);
  }
  const dx0 = cx - (minX + maxX) / 2, dy0 = cy - (minY + maxY) / 2;
  for (const nd of nodes) {
    nd.x += dx0; nd.y += dy0;
    nd.r = Math.max(3.2, Math.min(16, nd.radius || 6));
    nd.vx = 0; nd.vy = 0;
  }
}

/* --------- 视图变换 --------- */

function applyView() {
  const g = document.getElementById('graph-viewport');
  if (g) g.setAttribute('transform', `translate(${graph.view.x},${graph.view.y}) scale(${graph.view.k})`);
  updateHud();
}

function zoomAt(px, py, factor) {
  const { k, x, y } = graph.view;
  const nk = Math.max(K_MIN, Math.min(K_MAX, k * factor));
  if (nk === k) return;
  // 保持鼠标位置下的世界坐标不动：
  //   world = (screen − t) / k  在缩放前后应当相等
  const wx = (px - x) / k, wy = (py - y) / k;
  graph.view.k = nk;
  graph.view.x = px - wx * nk;
  graph.view.y = py - wy * nk;
  applyView();
}

function fitGraph() {
  const svg = $('#graph-svg');
  const W = svg.clientWidth || 900, H = svg.clientHeight || 480;
  const vis = visibleNodes();
  if (!vis.length) { graph.view = { k: 1, x: 0, y: 0 }; applyView(); return; }
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const nd of vis) {
    minX = Math.min(minX, nd.x - nd.r); maxX = Math.max(maxX, nd.x + nd.r);
    minY = Math.min(minY, nd.y - nd.r); maxY = Math.max(maxY, nd.y + nd.r);
  }
  const pad = 26;
  const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
  const k = Math.max(K_MIN, Math.min(K_MAX,
    Math.min((W - pad * 2) / bw, (H - pad * 2) / bh)));
  graph.view.k = k;
  graph.view.x = (W - bw * k) / 2 - minX * k;
  graph.view.y = (H - bh * k) / 2 - minY * k;
  applyView();
}

function updateHud() {
  const el = $('#graph-hud');
  if (!el) return;
  const vis = visibleNodes();
  const ents = vis.filter((n) => n.kind !== 'hyperedge').length;
  const hypers = vis.length - ents;
  el.textContent = `${ents} 实体 · ${hypers} 超边 · ${graph.links.length} 连线 · ${graph.view.k.toFixed(2)}×`;
}

/** 缩放触到上下限时在 HUD 上闪一下，告诉用户"不是滚轮坏了"。 */
let _hudFlashTimer = 0;
function hudFlash(msg) {
  const el = $('#graph-hud');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('flash');
  clearTimeout(_hudFlashTimer);
  _hudFlashTimer = setTimeout(() => {
    el.classList.remove('flash');
    updateHud();
  }, 900);
}

/* --------- 筛选 --------- */

const visibleNodes = () => graph.nodes.filter((n) => !graph.hidden.has(n.type || 'Unknown'));

function buildLegend() {
  const counts = new Map();
  for (const n of graph.nodes) {
    const t = n.type || 'Unknown';
    counts.set(t, (counts.get(t) || 0) + 1);
  }
  // 超边排在最前：它是结构性的，不是某一类实体，放最后容易被当成普通类型
  graph.types = [...counts.entries()].sort((a, b) => {
    if (a[0] === HYPER_TYPE) return -1;
    if (b[0] === HYPER_TYPE) return 1;
    return b[1] - a[1];
  });
  $('#graph-legend').innerHTML = graph.types.map(([t, c]) => {
    const off = graph.hidden.has(t);
    const isHyper = t === HYPER_TYPE;
    return `<span class="legend-chip${off ? ' off' : ''}${isHyper ? ' hyper' : ''}"
              data-type="${esc(t)}"
              title="点击${off ? '显示' : '隐藏'}${isHyper ? '超边元节点' : '该类实体'}">
        <span class="swatch${isHyper ? ' diamond' : ''}"
          style="background:${TYPE_COLOR[t] || TYPE_COLOR.Unknown}"></span>
        ${esc(typeLabel(t))} <span class="count">${c}</span>
      </span>`;
  }).join('') + `<span class="legend-chip" data-type="__all__" title="显示全部类别">
      <span class="swatch" style="background:linear-gradient(90deg,#C97B72,#6BA05C)"></span>全部显示
    </span>`;

  $$('#graph-legend .legend-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const t = chip.dataset.type;
      if (t === '__all__') graph.hidden.clear();
      else if (graph.hidden.has(t)) graph.hidden.delete(t);
      else graph.hidden.add(t);
      buildLegend();
      renderGraph();
    });
  });
}

/* --------- 渲染 --------- */

/** 箭头标记：两种颜色各一个，高亮时直接换 marker-end。
 *  不用 currentColor —— 定义在 <defs> 里的 marker 不会继承引用元素上的颜色，
 *  所以只能各备一个，切换属性。 */
function arrowDefs() {
  const one = (id, color) => `<marker id="${id}" viewBox="0 0 10 10"
      refX="10" refY="5" markerWidth="9" markerHeight="9"
      markerUnits="userSpaceOnUse" orient="auto">
      <path d="M1,1 L10,5 L1,9 z" fill="${color}"/></marker>`;
  return one('g-arrow', '#B6BFB2') + one('g-arrow-lit', '#5FA06B');
}
const ARROW_OFF = 'url(#g-arrow)';
const ARROW_ON = 'url(#g-arrow-lit)';

/** 节点大小：实体按度数，超边按成员数（元节点本来就更"重"）。 */
function nodeRadius(n, maxDeg, maxMembers) {
  if (n.kind === 'hyperedge') {
    return 7.5 + 5.5 * Math.sqrt((n.degree || 2) / Math.max(2, maxMembers || 2));
  }
  return 3.6 + 9.5 * Math.sqrt((n.degree || 1) / Math.max(1, maxDeg));
}

/**
 * 一条边的两个端点：从节点**边界**出发，而不是从圆心。
 * 不收回边界的话箭头会被目标节点的圆盖住 —— 看起来就像没有箭头。
 * 两端各夹到边长的 45%，避免两节点几乎重合时把线拉成反向。
 */
function edgeEnds(a, b, gap) {
  const dx = b.x - a.x, dy = b.y - a.y;
  const d = Math.hypot(dx, dy) || 1e-6;
  const ux = dx / d, uy = dy / d;
  const da = Math.min((a.r || 6) + gap, d * 0.45);
  const db = Math.min((b.r || 6) + gap, d * 0.45);
  return {
    x1: a.x + ux * da, y1: a.y + uy * da,
    x2: b.x - ux * db, y2: b.y - uy * db,
  };
}

/** 只更新坐标，**不重建 DOM**。
 *  拖拽/回弹时每帧都要调用；重建 DOM 会把鼠标底下的元素换掉，
 *  导致高亮闪烁、点击丢失（这个坑之前踩过）。 */
function updatePositions() {
  const els = graph.els;
  if (!els) return;
  els.nodes.forEach((g, id) => {
    const n = graph.byId.get(id);
    if (n) g.setAttribute('transform', `translate(${n.x.toFixed(1)},${n.y.toFixed(1)})`);
  });
  els.links.forEach((entry) => {
    const { el, src, dst } = entry;
    if (!src || !dst) return;
    const e = edgeEnds(src, dst, 2);
    el.setAttribute('x1', e.x1.toFixed(1));
    el.setAttribute('y1', e.y1.toFixed(1));
    el.setAttribute('x2', e.x2.toFixed(1));
    el.setAttribute('y2', e.y2.toFixed(1));
  });
}

function renderGraph() {
  const svg = $('#graph-svg');
  const W = svg.clientWidth || 900, H = svg.clientHeight || 480;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const vis = visibleNodes();
  const visSet = new Set(vis.map((n) => n.id));
  if (!vis.length) {
    svg.innerHTML = `<g id="graph-viewport"></g>
      <text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8A948E">
        所有类别都被隐藏了 —— 双击画布或点「全部显示」恢复</text>`;
    graph.els = { nodes: new Map(), links: new Map() };
    updateHud();
    return;
  }

  const maxDeg = Math.max(1, ...vis.filter((n) => n.kind !== 'hyperedge')
    .map((n) => n.degree || 0));
  const maxMembers = Math.max(2, ...vis.filter((n) => n.kind === 'hyperedge')
    .map((n) => n.degree || 0));
  // 半径写回节点：边裁剪要用**渲染用的**半径，不是布局时那个
  vis.forEach((n) => { n.r = nodeRadius(n, maxDeg, maxMembers); });

  const links = graph.links.filter((l) => visSet.has(l.source) && visSet.has(l.target));

  const edgeHtml = graph.edges ? links.map((l, i) => {
    const directed = l.directed !== false;
    // 这里**不能**把 source/target 拼进 data-*：实体名里什么字符都可能有，
    // 而且 HTML 属性不接受 NUL —— 之前用 \u0000 当分隔符，被解析器换成
    // U+FFFD，split 永远只得到一段，悬停时所有边一起变暗。改用下标索引。
    return `<line class="graph-link${l.kind === 'member' ? ' member' : ''}"
      data-idx="${i}" data-directed="${directed ? '1' : '0'}"
      ${directed ? `marker-end="${ARROW_OFF}"` : ''}
      ><title>${esc(pretty(l.source))} ${directed ? '——[' : '—('}${esc(pretty(l.relation))}${directed ? ']——▶' : ')—'} ${esc(pretty(l.target))}${l.confidence != null ? ` (${Number(l.confidence).toFixed(2)})` : ''}</title></line>`;
  }).join('') : '';

  const nodeHtml = vis.map((n, i) => {
    const r = n.r;
    const isHyper = n.kind === 'hyperedge';
    const c = TYPE_COLOR[n.type] || TYPE_COLOR.Unknown;
    const label = graph.labels && (graph.view.k > 0.55 || (n.degree || 0) > maxDeg * 0.35);
    // 逐节点错开相位（-0.6s × 0..6），否则整张图一起胀缩，像在抽搐
    const style = `animation-delay:${(-(i % 7) * 0.6).toFixed(2)}s`;
    const shape = isHyper
      ? `<path d="M0,${(-r).toFixed(1)} L${r.toFixed(1)},0 L0,${r.toFixed(1)} L${(-r).toFixed(1)},0 Z"
            fill="${c}" style="${style}"/>`
      : `<circle r="${r.toFixed(1)}" fill="${c}" style="${style}"/>`;
    return `<g class="graph-node${isHyper ? ' hyper' : ''}${n.center ? ' center' : ''}"
        transform="translate(${n.x.toFixed(1)},${n.y.toFixed(1)})" data-id="${esc(n.id)}"
        data-kind="${isHyper ? 'hyperedge' : 'entity'}">
      ${shape}<title>${isHyper
        ? `超边 · ${(n.members || []).length} 个成员：${esc((n.members || []).slice(0, 8).map(pretty).join('、'))}${(n.members || []).length > 8 ? '…' : ''}`
        : `${esc(pretty(n.id))} (${esc(n.type)}) · 连接度 ${n.degree || 0}`}</title>
      ${label ? `<text x="${(r + 3).toFixed(1)}" y="3">${esc(prettyShort(
        isHyper ? (n.label || '超边') : n.id, isHyper ? 20 : 28))}</text>` : ''}
    </g>`;
  }).join('');

  svg.innerHTML = `<defs>${arrowDefs()}</defs>
    <g id="graph-viewport">${edgeHtml ? `<g id="graph-edges">${edgeHtml}</g>` : ''}
    <g id="graph-nodes">${nodeHtml}</g></g>`;

  // 建立元素索引，供悬停高亮/动画直接改属性（不再重建 DOM）。
  // 边用**数组**索引而不是 data-* 里拼 id：实体名含任意字符，
  // 而 HTML 属性不接受 NUL（曾被解析成 U+FFFD 导致高亮全坏）。
  graph.els = { nodes: new Map(), links: [] };
  $$('#graph-nodes .graph-node').forEach((g) => graph.els.nodes.set(g.dataset.id, g));
  $$('#graph-edges .graph-link').forEach((el) => {
    const l = links[+el.dataset.idx];
    if (l) graph.els.links.push({ el, src: graph.byId.get(l.source), dst: graph.byId.get(l.target) });
  });

  updatePositions();
  bindNodeEvents();
  applyView();
  applyHighlight();   // 重建后恢复当前高亮状态
}

/**
 * 应用悬停高亮：只切换 class / opacity / marker，**绝不重建 DOM**。
 *
 * 这一点很关键：早先版本在 mouseenter 里调用 renderGraph() 重建整个 SVG，
 * 结果把正要被点击的节点从文档里移除了 —— 浏览器不会把 click 派发给
 * 已脱离文档的元素，于是"点节点没反应"。
 */
function applyHighlight() {
  const els = graph.els;
  if (!els) return;
  const hovered = graph.hovered;

  if (!hovered) {
    els.nodes.forEach((g) => g.classList.remove('dimmed'));
    els.links.forEach(({ el }) => {
      el.classList.remove('lit');
      el.setAttribute('opacity', '1');
      if (el.dataset.directed === '1') el.setAttribute('marker-end', ARROW_OFF);
    });
    return;
  }

  const lit = new Set([hovered]);
  const nb = graph.adj.get(hovered);
  if (nb) nb.forEach((x) => lit.add(x));

  els.nodes.forEach((g, id) => g.classList.toggle('dimmed', !lit.has(id)));
  els.links.forEach(({ el, src, dst }) => {
    const isLit = !!((src && src.id === hovered) || (dst && dst.id === hovered));
    el.classList.toggle('lit', isLit);
    el.setAttribute('opacity', isLit ? '1' : '0.06');
    if (el.dataset.directed === '1') {
      el.setAttribute('marker-end', isLit ? ARROW_ON : ARROW_OFF);
    }
  });
}

function bindNodeEvents() {
  $$('#graph-nodes .graph-node').forEach((g) => {
    const id = g.dataset.id;

    // 点击由画布上的事件委托统一处理（见 bindCanvasEvents），
    // 这里只负责悬停高亮——高亮只改样式，绝不重建 DOM。
    //
    // 早先版本在 mouseenter 里调用 renderGraph() 重建整个 SVG：
    // 鼠标底下的元素会被换成新元素，导致高亮状态闪烁、
    // 且要点击的元素在按下与抬起之间被替换掉。
    g.addEventListener('mouseenter', () => {
      if (graph.hovered === id) return;
      graph.hovered = id;
      applyHighlight();
    });
    g.addEventListener('mouseleave', () => {
      if (graph.hovered !== id) return;
      graph.hovered = null;
      applyHighlight();
    });
  });
}

/* --------- 拖动节点 --------- */

/*
   拖动节点不启动物理模拟：拖到哪就停在哪，松手什么也不发生。图的形状完全由
   forceLayout 一次性算好后定住，可复现、不耗 CPU、不会自己动。

   不要改成"按下就起实时力模拟"：分离是硬约束（推到 r_a+r_b+7 就停手），斥力是软力，
   两者对"该隔多远"的判断不一致，会互相顶着不收敛，残余速度不归零，看起来就是一直抖；
   阻尼调大反而更糟（v ← (v+a)·damp + F，终端速度 (a·damp+F)/(1−damp)）。
*/

function showHyperedge(n) {
  const members = n.members || [];
  $('#ent-detail-name').textContent = `超边 · ${members.length} 个成员`;
  $('#ent-detail').innerHTML = `
    <p class="muted">${esc(n.description || n.label || '（该超边无描述）')}</p>
    <div class="subhead">成员实体 (${members.length})</div>
    ${members.map((m) => `<div class="item clickable" onclick="loadEntity(${jsArg(m)})">
        <div class="item-head"><span class="item-title">${esc(pretty(m))}</span></div>
      </div>`).join('') || '<p class="muted">无</p>'}
    <div class="subhead">原始分块</div>
    ${chunkBtn({ kind: 'hyperedge', entities: members.join('|'),
                 description: n.description || '' }, '查看该超边的原始分块')}`;
}

/* --------- 交互：滚轮缩放 / 拖拽平移 / 拖拽节点 --------- */

function bindCanvasEvents() {
  const box = $('#graph-box');
  const svg = $('#graph-svg');
  if (!box || box.dataset.bound === '1') return;
  box.dataset.bound = '1';

  /**
   * 把鼠标事件坐标换算到 SVG 的 viewBox 坐标系。
   * viewBox 边长固定在 (clientWidth, clientHeight)，但元素实际像素尺寸可能因
   * 布局/缩放略有差异；若直接用 clientX - rect.left，缩放会锚到错误的点。
   */
  function toSvgPoint(clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    const sx = rect.width ? vb.width / rect.width : 1;
    const sy = rect.height ? vb.height / rect.height : 1;
    return { x: (clientX - rect.left) * sx, y: (clientY - rect.top) * sy };
  }

  /** 屏幕坐标 → 世界坐标（布局坐标），拖拽节点时用。 */
  function toWorld(clientX, clientY) {
    const p = toSvgPoint(clientX, clientY);
    return { x: (p.x - graph.view.x) / graph.view.k,
             y: (p.y - graph.view.y) / graph.view.k };
  }

  // 滚轮缩放（以鼠标位置为锚点，缩放范围被 K_MIN/K_MAX 夹住）
  box.addEventListener('wheel', (e) => {
    if (!graph.nodes.length) return;
    e.preventDefault();
    const p = toSvgPoint(e.clientX, e.clientY);
    const factor = Math.pow(1.0016, -e.deltaY);
    const before = graph.view.k;
    zoomAt(p.x, p.y, factor);
    // 到了边界给一次轻提示，否则用户会以为滚轮坏了
    if (graph.view.k === before && (factor > 1 ? before >= K_MAX : before <= K_MIN)) {
      hudFlash(factor > 1 ? `已到最大缩放 ${K_MAX}×` : `已到最小缩放 ${K_MIN}×`);
    }
  }, { passive: false });

  let dragging = false, lastX = 0, lastY = 0;
  const isNode = (t) => !!(t && t.closest && t.closest('.graph-node'));

  box.addEventListener('pointerdown', (e) => {
    graph.dragDist = 0;   // 每次按下重置位移累计
    if (e.button !== 0 || !graph.nodes.length) return;
    const g = isNode(e.target) ? e.target.closest('.graph-node') : null;
    if (g && g.dataset.kind !== undefined) {
      // 在节点上按下 → 拖这个节点（而不是平移画布）。
      // 这里**不起任何物理**：点一下不该让图动（见上方"为什么拖动不启动物理"）。
      const id = g.dataset.id;
      if (graph.byId.has(id)) {
        graph.dragNode = id;
        graph.hovered = id;
        applyHighlight();
        box.classList.add('dragging');
      }
      return;
    }
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    box.classList.add('dragging');
  });

  const onMove = (e) => {
    if (graph.dragNode) {
      const n = graph.byId.get(graph.dragNode);
      if (!n) return;
      graph.dragDist += Math.abs(e.clientX - lastX) + Math.abs(e.clientY - lastY);
      lastX = e.clientX; lastY = e.clientY;
      const w = toWorld(e.clientX, e.clientY);
      n.x = w.x; n.y = w.y;
      updatePositions();
      return;
    }
    if (!dragging) return;
    graph.dragDist += Math.abs(e.clientX - lastX) + Math.abs(e.clientY - lastY);
    graph.view.x += e.clientX - lastX;
    graph.view.y += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    applyView();
  };
  box.addEventListener('pointermove', onMove);
  // 指针可能移出画布：挂在 window 上兜住
  window.addEventListener('pointermove', (e) => {
    if (graph.dragNode || dragging) onMove(e);
  });

  const endDrag = () => {
    if (graph.dragNode) {
      // 松手：拖到哪就停在哪，什么也不发生。
      const id = graph.dragNode;
      graph.dragNode = null;
      // 拖拽期间为了看得清邻居把 hovered 钉在这个节点上，**必须清掉**：
      // 否则除它和它的邻居之外，整张图会一直停在暗淡状态（指针就停在
      // 节点上，mouseleave 不会触发，自然也不会恢复）。
      if (graph.hovered === id) {
        graph.hovered = null;
        applyHighlight();
      }
    }
    if (!dragging) return;
    dragging = false;
    box.classList.remove('dragging');
  };
  box.addEventListener('pointerup', () => { box.classList.remove('dragging'); endDrag(); });
  box.addEventListener('pointercancel', endDrag);
  // 用 window 兜底，避免指针移出画布后拖拽状态卡住
  window.addEventListener('pointerup', endDrag);
  window.addEventListener('pointercancel', endDrag);

  /**
   * 事件委托：在容器上统一处理节点点击。
   *
   * 好处是不依赖"每个节点元素上的监听器还在不在"——无论 DOM 是否被重建、
   * 元素是否被替换，只要点击落在节点上就一定能命中。这比逐元素绑定更稳
   * （逐元素绑定会随 DOM 重建一起失效）。
   *
   * 位移累计 dragDist 用于区分"点击"与"拖动"：拖动超过阈值不打开详情。
   */
  box.addEventListener('click', (e) => {
    const g = e.target && e.target.closest ? e.target.closest('.graph-node') : null;
    if (!g) return;
    const id = g.dataset.id;
    if (!id) return;
    const moved = graph.dragDist || 0;
    graph.dragDist = 0;
    if (moved > DRAG_CLICK_THRESHOLD) return;
    const n = graph.byId.get(id);
    if (n && n.kind === 'hyperedge') { showHyperedge(n); return; }
    loadEntity(id);
  });

  // 双击空白：恢复全部类别并适应窗口；双击节点：查看详情
  box.addEventListener('dblclick', (e) => {
    if (e.target.closest('.graph-node')) return;
    graph.hidden.clear();
    buildLegend();
    fitGraph();
    toast('已显示全部类别');
  });

  // 防止拖拽时选中文字
  box.addEventListener('dragstart', (e) => e.preventDefault());
}

/* --------- 主流程 --------- */

async function drawGraph() {
  const focus = $('#graph-focus').value.trim();
  const limit = Number($('#graph-limit').value) || 120;
  graph.labels = $('#graph-show-labels').checked;
  graph.edges = $('#graph-show-edges').checked;
  try {
    const d = await api(`/api/kg/graph?kg=${encodeURIComponent(state.kg)}`
      + `&limit=${limit}&focus=${encodeURIComponent(focus)}`);
    const svg = $('#graph-svg');
    const W = svg.clientWidth || 900, H = svg.clientHeight || 480;

    graph.dragNode = null;

    if (!d.nodes.length) {
      graph.nodes = []; graph.links = []; graph.byId.clear(); graph.adj.clear();
      graph.els = null;
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8A948E">
        无数据 —— 请检查知识图谱是否已加载</text>`;
      $('#graph-legend').innerHTML = '';
      updateHud();
      return;
    }

    graph.nodes = d.nodes.map((n) => ({ ...n }));
    graph.byId = new Map(graph.nodes.map((n) => [n.id, n]));
    // 只保留两端都在节点集合内的边
    graph.links = (d.links || []).filter(
      (l) => graph.byId.has(l.source) && graph.byId.has(l.target));
    // 邻接表（含超边的成员边：超边与成员互为邻居，高亮时能一起亮）
    graph.adj = new Map(graph.nodes.map((n) => [n.id, new Set()]));
    for (const l of graph.links) {
      graph.adj.get(l.source)?.add(l.target);
      graph.adj.get(l.target)?.add(l.source);
    }
    graph.hovered = null;
    // 保留用户已关闭的类别（若该类仍存在）
    const present = new Set(graph.nodes.map((n) => n.type || 'Unknown'));
    [...graph.hidden].forEach((t) => { if (!present.has(t)) graph.hidden.delete(t); });

    // 半径先按度数算好，供布局的碰撞分离使用
    const ents = graph.nodes.filter((n) => n.kind !== 'hyperedge');
    const hypers = graph.nodes.filter((n) => n.kind === 'hyperedge');
    const maxDeg = Math.max(1, ...ents.map((n) => n.degree || 0));
    const maxMembers = Math.max(2, ...hypers.map((n) => n.degree || 0));
    graph.nodes.forEach((n) => { n.radius = nodeRadius(n, maxDeg, maxMembers); });

    // 布局可能耗时几十到几百毫秒，先给个提示再计算
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8A948E">
      正在计算布局（${ents.length} 实体 / ${hypers.length} 超边 / ${graph.links.length} 连线）…</text>`;
    await new Promise((r) => requestAnimationFrame(r));
    forceLayout(graph.nodes, graph.links, W, H);

    buildLegend();
    bindCanvasEvents();
    renderGraph();
    fitGraph();
  } catch (e) {
    toast('子图加载失败: ' + e.message, 'err');
  }
}

$('#graph-load').addEventListener('click', drawGraph);
$('#graph-limit').addEventListener('change', drawGraph);
$('#graph-focus').addEventListener('keydown', (e) => { if (e.key === 'Enter') drawGraph(); });
$('#graph-show-labels').addEventListener('change', () => {
  graph.labels = $('#graph-show-labels').checked; renderGraph();
});
$('#graph-show-edges').addEventListener('change', () => {
  graph.edges = $('#graph-show-edges').checked; renderGraph();
});
$('#graph-fit').addEventListener('click', fitGraph);
$('#graph-reset').addEventListener('click', () => {
  graph.view = { k: 1, x: 0, y: 0 };
  applyView();
  toast('缩放已重置');
});

/* ------------------------------ 任务轮询 ------------------------------ */

//: 已点过一次"中止任务"、等待二次确认的任务（首次点击只是把按钮变成确认态）
const _cancelArmed = new Map();

/**
 * 中止任务。第一次点击只改按钮文字，再点一次才真的发请求 —— 一次推理能跑十几分钟，
 * 误点一下直接杀掉太亏；但也不想弹 confirm 对话框（阻断式，且移动端体验差）。
 */
async function cancelJob(jobId, btn) {
  const armed = _cancelArmed.get(jobId);
  if (!armed) {
    if (btn) { btn.textContent = '确认中止？'; btn.classList.add('armed'); }
    _cancelArmed.set(jobId, setTimeout(() => {
      _cancelArmed.delete(jobId);
      if (btn && btn.isConnected) { btn.textContent = '中止任务'; btn.classList.remove('armed'); }
    }, 5000));
    return;
  }
  clearTimeout(armed);
  _cancelArmed.delete(jobId);
  if (btn) { btn.disabled = true; btn.textContent = '正在中止…'; }
  try {
    await post(`/api/jobs/${encodeURIComponent(jobId)}/cancel`);
    toast('已发送中止请求，正在收尾…');
  } catch (e) {
    if (btn && btn.isConnected) { btn.disabled = false; btn.textContent = '中止任务'; }
    toast('中止失败: ' + e.message, 'err');
  }
}

function watchJob(jobId, { renderIn, onDone, onError, onCancelled }) {
  const box = renderIn ? $(renderIn) : null;
  if (box) {
    box.innerHTML = `
      <div class="progress"><div id="pg-${jobId}"></div></div>
      <p class="muted" id="pgm-${jobId}">任务已提交…</p>
      <div class="row" id="pgb-${jobId}" style="margin-top:6px">
        <button class="btn-mini btn-danger"
          onclick="cancelJob(${jsArg(jobId)}, this)">中止任务</button>
      </div>
      <div class="job-logs" id="pgl-${jobId}"></div>`;
  }
  // 任务一旦进终态就把中止按钮撤掉，免得对着一个跑完的任务点中止
  const dropCancel = () => {
    const b = document.getElementById(`pgb-${jobId}`);
    if (b) b.remove();
  };
  const tick = async () => {
    let job;
    try { job = await api(`/api/jobs/${jobId}`); }
    catch (e) { dropCancel(); onError && onError(e.message); return; }

    const bar = document.getElementById(`pg-${jobId}`);
    const msg = document.getElementById(`pgm-${jobId}`);
    const logs = document.getElementById(`pgl-${jobId}`);
    if (bar) bar.style.width = (job.progress * 100).toFixed(1) + '%';
    if (msg) msg.textContent = `${job.message || job.status} · ${(job.progress * 100).toFixed(0)}%（${job.elapsed}s）`;
    if (logs && job.logs?.length) {
      logs.innerHTML = job.logs.slice(-60).map((l) => `<div>${esc(l.msg)}</div>`).join('');
      logs.scrollTop = logs.scrollHeight;
    }

    if (job.status === 'succeeded') {
      dropCancel(); onDone && onDone(job);
    } else if (job.status === 'cancelled') {
      dropCancel();
      // 主动中止不算失败，别弹成红色错误
      if (onCancelled) onCancelled(job);
      else if (onError) onError('任务已中止');
    } else if (job.status === 'failed') {
      dropCancel(); onError && onError(job.error || job.status);
    } else {
      setTimeout(tick, 1200);
    }
  };
  tick();
}

/* ------------------------------ 任务记忆 / 恢复 ------------------------------ */
/*
   问题：提交完任务一刷新，进度条、结果、连表单里填的参数全没了，只能重跑。

   其实后端一直留着 job 和它的 result（`/api/jobs/{job_id}` 返回完整结果），
   丢的只是**前端内存里的 job id**。所以按视图把 job_id 记进 localStorage，
   启动时重新接上同一条 watchJob 流程。

   提交和恢复共用 JOBS 这张表：两条路径各写一遍的话，改了一处必然漏另一处。
*/

const JOB_STORE = 'kg.jobs.v1';

//: 视图 → 结果面板 / 进度容器 / 渲染函数 / 提示文案 / 提交按钮
const JOBS = {
  reason: { panel: '#r-result-panel', progress: '#r-progress', run: '#r-run',
            render: (r) => renderReason(r), done: '推理完成', fail: '推理失败' },
  'batch-reason': { panel: '#br-result-panel', progress: '#br-progress', run: '#br-run',
                    render: (r) => renderBatchReason(r), done: '批量推理完成', fail: '失败' },
  web: { panel: '#w-result-panel', progress: '#w-progress', run: '#w-run',
         render: (r) => renderWeb(r), done: '检索完成', fail: '失败' },
  comparison: { panel: '#c-result-panel', progress: '#c-progress', run: '#c-run',
                render: (r) => renderComparison(r), done: '评测完成', fail: '评测失败' },
  'stats-quality': { panel: '#sq-result-panel', progress: '#sq-progress', run: '#sq-run',
                     render: (r) => renderQualityStats(r), done: '统计完成', fail: '统计失败' },
  'stats-conflict': { panel: '#sc-result-panel', progress: '#sc-progress', run: '#sc-run',
                      render: (r) => renderConflictStats(r), done: '检测完成', fail: '检测失败' },
  'stats-verify': { panel: '#sv-result-panel', progress: '#sv-progress', run: '#sv-run',
                    render: (r) => renderVerifyStats(r), done: '抽样验证完成', fail: '抽样验证失败' },
  'baseline-compare': { panel: '#bc-result-panel', progress: '#bc-progress', run: '#bc-run',
                        render: (r) => renderBaselineCompare(r), done: '对比表已生成', fail: '生成失败' },
};

const jobStore = {
  all() {
    try { return JSON.parse(localStorage.getItem(JOB_STORE) || '{}') || {}; }
    catch { return {}; }   // 隐私模式 / 存了坏数据，一律当作没有
  },
  save(o) {
    try { localStorage.setItem(JOB_STORE, JSON.stringify(o)); } catch { /* 无痕模式 */ }
  },
  remember(view, jobId) {
    const o = this.all();
    o[view] = { job_id: jobId, at: Date.now() };
    this.save(o);
  },
  forget(view) {
    const o = this.all();
    delete o[view];
    this.save(o);
  },
};

/** 任务在跑时把该页的提交按钮禁用；结束（成功/失败/中止）后恢复。 */
function setRunButton(view, running) {
  const sel = JOBS[view] && JOBS[view].run;
  const btn = sel ? $(sel) : null;
  if (btn) btn.disabled = !!running;
}

/** 提交成功后统一入口：记住 job、亮出结果面板、盯进度。 */
function runJob(view, job, btn) {
  const spec = JOBS[view];
  if (!spec) { toast('未知视图: ' + view, 'err'); return; }
  jobStore.remember(view, job.job_id);
  if (spec.panel && $(spec.panel)) $(spec.panel).style.display = '';
  watchJob(job.job_id, {
    renderIn: spec.progress,
    onDone: (j) => { spec.render(j.result); if (btn) btn.disabled = false; toast(spec.done, 'ok'); },
    onError: (m) => { if (btn) btn.disabled = false; toast(spec.fail + ': ' + m, 'err'); },
    onCancelled: () => { if (btn) btn.disabled = false; toast('任务已中止', 'ok'); },
  });
}

/**
 * 页面加载时把上次的任务接回来。
 *
 * 三种情况都要处理好：
 *   · 还在跑 → 继续轮询（进度条接着走）
 *   · 已完成 → 直接把结果渲染回面板
 *   · 后端 404（服务重启过 / 被"清空已结束"清掉了）→ 悄悄忘掉，别弹错
 */
async function resumeJobs() {
  const all = jobStore.all();
  const views = Object.keys(all);
  if (!views.length) return;
  let resumed = 0, running = 0;
  for (const view of views) {
    const spec = JOBS[view];
    const rec = all[view];
    if (!spec || !rec || !rec.job_id) { jobStore.forget(view); continue; }
    let job;
    try {
      job = await api(`/api/jobs/${rec.job_id}`);
    } catch {
      jobStore.forget(view);          // 记录已失效（服务重启 / 被清空）
      continue;
    }
    if (spec.panel && $(spec.panel)) $(spec.panel).style.display = '';
    const isRunning = job.status === 'running' || job.status === 'queued';
    if (isRunning) running += 1;
    // 刷新前提交的那个任务如果还在跑，按钮必须还是禁用状态，
    // 否则刷新一下就又能点，同一个问题会被重复提交。
    setRunButton(view, isRunning);
    resumed += 1;
    // 复用同一条轮询：已结束的任务第一跳就会走 onDone
    watchJob(rec.job_id, {
      renderIn: spec.progress,
      onDone: (j) => { setRunButton(view, false); spec.render(j.result); },
      onError: () => setRunButton(view, false),
      onCancelled: () => { setRunButton(view, false); jobStore.forget(view); },
    });
  }
  if (resumed) {
    toast(running
      ? `已接回 ${resumed} 个任务（${running} 个还在跑）`
      : `已恢复 ${resumed} 个任务的结果`, 'ok');
  }
}

/* ------------------------------ 表单记忆 ------------------------------ */
/*
   一并解决"提交界面也会重置"：把所有带 id 的输入控件按 id 存进 localStorage，
   刷新后原样填回。按控件逐个写在每个视图里太容易漏，这里统一处理。
*/

const FORM_STORE = 'kg.form.v1';

function formAll() {
  try { return JSON.parse(localStorage.getItem(FORM_STORE) || '{}') || {}; }
  catch { return {}; }
}

let _formSaveTimer = 0;
function saveFormSoon() {
  clearTimeout(_formSaveTimer);
  // 敲字时不必每个键都写盘
  _formSaveTimer = setTimeout(() => {
    const o = {};
    $$('input[id], select[id], textarea[id]').forEach((el) => {
      const t = (el.type || '').toLowerCase();
      if (t === 'file' || t === 'password' || t === 'button' || t === 'submit') return;
      // LLM 接入点由自己的存储管（#llm-*），不进任务表单记忆，免得两处打架
      if (el.id.startsWith('llm-')) return;
      o[el.id] = (t === 'checkbox' || t === 'radio') ? el.checked : el.value;
    });
    try { localStorage.setItem(FORM_STORE, JSON.stringify(o)); } catch { /* 无痕模式 */ }
  }, 250);
}

function restoreForm() {
  const o = formAll();
  $$('input[id], select[id], textarea[id]').forEach((el) => {
    if (!(el.id in o)) return;
    const t = (el.type || '').toLowerCase();
    if (t === 'file' || t === 'password' || t === 'button' || t === 'submit') return;
    if (el.id.startsWith('llm-')) return;
    if (t === 'checkbox' || t === 'radio') el.checked = !!o[el.id];
    else if (el.tagName === 'SELECT' && ![...el.options].some((op) => op.value === o[el.id])) return;
    else el.value = o[el.id];
  });
}

document.addEventListener('input', saveFormSoon);
document.addEventListener('change', saveFormSoon);

/* ---------------------- 表单防呆：从属开关联动 ---------------------- */
/*
   主开关没打开时，从属参数灰掉 —— 否则填了也不生效，容易让人以为生效了。
   规则集中写在这里，新增从属参数只改 DEPENDENT_FIELDS。
*/
const DEPENDENT_FIELDS = [
  // [从属控件, 任一主开关（满足其一即可用）]
  ['r-surprise-n', ['r-surprise']],
  ['br-surprise-n', ['br-surprise']],
  ['b-maxval',     ['b-validate']],
  ['b-llmcount',   ['b-llm']],
  ['c-surprise-n', ['c-surprise']],
];

function syncFormState() {
  for (const [target, sources] of DEPENDENT_FIELDS) {
    const el = $('#' + target);
    if (!el) continue;
    const on = sources.some((s) => { const c = $('#' + s); return !!(c && c.checked); });
    el.disabled = !on;
    const box = el.closest('.field') || el.closest('.check');
    if (box) box.classList.toggle('is-off', !on);
  }

}

document.addEventListener('change', syncFormState);

const clearBox = (sel) => { const b = $(sel); if (b) b.innerHTML = ''; };

/* ------------------------------ 单问题推理 ------------------------------ */

$('#r-example').addEventListener('click', () => {
  $('#r-query').value = 'Does microgravity cause bone loss?';
});

$('#r-run').addEventListener('click', async () => {
  const query = $('#r-query').value.trim();
  if (!query) { toast('请输入科学问题', 'err'); return; }
  const btn = $('#r-run'); btn.disabled = true;
  clearBox('#r-result');
  try {
    const job = await post('/api/reason', {
      query, kg: state.kg,
      max_iterations: Number($('#r-iters').value) || 3,
      assertion_threshold: Number($('#r-thresh').value) || 0.6,
      mechanism_retrieval_external: $('#r-mech-ext').checked,
      surprise: $('#r-surprise').checked,
      surprise_samples: Number($('#r-surprise-n').value) || 30,
      ...llmPayload(),
    });
    runJob('reason', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

/* ---------------------- 机制链条的展示（假说质量的核心） ---------------------- */
/*
*/

function renderReason(r) {
  if (!r) { $('#r-result').innerHTML = '<p class="muted">无结果</p>'; return; }
  const res = r.result || {};
  const hyp = res.hypothesis || {};
  const ex = res.execution_result || {};
  const src = r.source_counts || {};

  let html = `
    <div class="cards cards-sm">
      <div class="card accent"><div class="k">断言支持率</div><div class="v">${pct(r.assertion_support_rate)}</div>
        <div class="s">${r.n_supported ?? 0}/${r.n_assertions ?? 0} 条有据（属于答案 ${r.n_assertions ?? 0}/${r.n_assertions_all || r.n_assertions || 0} 条，与问题无关的不计入）${
          r.assertion_support_rate_all != null ? `<br>严格口径（不剔除任何断言）：${pct(r.assertion_support_rate_all)}（${r.n_supported_all ?? 0}/${r.n_assertions_all ?? 0}）` : ''}</div></div>
      <div class="card"><div class="k">依据来源</div><div class="v">${src.internal ?? 0} / ${src.external ?? 0}</div>
        <div class="s">内部图谱 / 外部检索（统计属于答案的 ${r.n_assertions ?? 0} 条；无依据 ${src.none ?? 0} 条）</div></div>
      <div class="card"><div class="k">图谱锚点覆盖度</div><div class="v">${pct(r.anchor_coverage_rate)}</div>
        <div class="s">能在自有图谱直接匹配的比例</div></div>
      <div class="card"><div class="k">论证</div><div class="v">${r.argument_established === false ? '不成立' : '成立'}</div>
        <div class="s">${r.argument_established === false
          ? esc((r.argument_missing || []).join('；').slice(0, 90) || '结论无法由断言推出')
          : '结论能由这些断言推出'}</div></div>
      <div class="card"><div class="k">迭代轮次</div><div class="v">${r.iterations ?? '—'}</div>
        <div class="s">耗时 ${num(r.elapsed_seconds, 1)} 秒</div></div>
    </div>`;

  // 直接回答问题的结论 —— 放在最前面。原来的界面里根本没有"结论"这一块，
  // 用户问"哪个阶段变化最大"时只能自己从三元组里猜。
  if (hyp.conclusion) {
    html += `<div class="subhead">结论</div>
      <div class="conclusion">${cleanEv(hyp.conclusion)}</div>`;
  }

  // 断言列表：解释就是一组断言，链条关系由断言顺序自己体现，不再另设"机制链条"。
  // 审计里被判"与问题无关"（part_of_answer=false）的条目不进支持率分母 —— 这里逐条标出来，
  // 说明"11 条断言"与"支持率 5/5"为什么对不上。
  const auditItems = (r.audit || {}).items || [];
  const judged = new Map();
  auditItems.forEach((it) => judged.set(String(it.statement || '').trim(), it));
  const stmtOfBinary = (b) => `(${b.head}) --[${b.relation}]--> (${b.tail})`;
  const stmtOfHyper = (h) => `(${(h.entities || []).join(', ')}) -> ${h.description}`;
  const judgeTag = (stmt) => {
    const it = judged.get(String(stmt || '').trim());
    if (!it) return '';
    if (it.part_of_answer === false) {
      return '<span class="tag tag-warn">未计入支持率（审计判为与问题无关）</span>';
    }
    return `<span class="tag tag-green">计入支持率（${it.source === 'internal' ? '内部图谱'
      : it.source === 'external' ? '外部检索' : '无依据'}）</span>`;
  };
  const isCounted = (stmt) => {
    const it = judged.get(String(stmt || '').trim());
    return it ? it.part_of_answer !== false : false;
  };

  const nAssertions = (hyp.binary_relations || []).length + (hyp.hyperedges || []).length;
  if (nAssertions) {
    const nCounted = auditItems.filter((it) => it.part_of_answer !== false).length;
    html += `<div class="subhead">断言 (${nAssertions} 条)${
      nCounted ? `　红框 ${nCounted} 条计入断言支持率，其余为审计判定的"与问题无关"` : ''}</div>`;
    (hyp.binary_relations || []).forEach((b, i) => {
      const stmt = stmtOfBinary(b);
      html += `<div class="evidence ${isCounted(stmt) ? 'ev-counted' : 'ev-excluded'}">
        <div class="mech-line">
          <span class="mech-index">${i + 1}</span>
          <span class="mech-body">${esc(pretty(b.head))} <b>--[${esc(b.relation)}]--&gt;</b> ${esc(pretty(b.tail))}</span>
          ${b.confidence ? `<span class="tag">置信度 ${num(b.confidence, 2)}</span>` : ''}
          ${judgeTag(stmt)}
        </div>
        ${b.evidence ? `<div class="src">${cleanEv(b.evidence)}</div>` : ''}
      </div>`;
    });
    (hyp.hyperedges || []).forEach((h, i) => {
      const stmt = stmtOfHyper(h);
      html += `<div class="evidence ${isCounted(stmt) ? 'ev-counted' : 'ev-excluded'}">
        <div class="mech-head">
          <span class="mech-index">超边 ${i + 1}</span>
          ${h.confidence ? `<span class="tag">置信度 ${num(h.confidence, 2)}</span>` : ''}
          ${judgeTag(stmt)}
        </div>
        <div class="mech-body mech-body-block">${esc(pretty((h.entities || []).join(', ')))} <b>→</b> ${esc(pretty(h.description))}</div>
        ${h.evidence ? `<div class="src">${cleanEv(h.evidence)}</div>` : ''}
      </div>`;
    });
  }

  if (hyp.evidence_gaps?.length) {
    html += `<div class="subhead">证据缺口 (${hyp.evidence_gaps.length})</div>
      <p class="muted">检索轨迹里补不上的地方 —— 这既是结论的边界，也是下一步该做的实验。</p>`;
    html += hyp.evidence_gaps.map((g) =>
      `<div class="evidence gap">${cleanEv(g)}</div>`).join('');
  }

  const ed = hyp.experiment_design || {};
  const edRows = [
    ['模型系统', ed.model_system], ['干预', ed.intervention], ['读出', ed.readout],
    ['对照', ed.control], ['预期结果', ed.expected_outcome], ['证伪条件', ed.falsifiable_if],
  ].filter(([, v]) => v);
  if (edRows.length) {
    html += `<div class="subhead">实验设计</div>
      <div class="kv">${edRows.map(([k, v]) => `<dt>${k}</dt><dd>${cleanEv(v)}</dd>`).join('')}</div>`;
  }

  // 生成前机制证据检索：链条里的分子细节是"查出来的"还是"模型凭记忆写的"，全看这一步。
  const mr = res.mechanism_retrieval || {};
  if (mr.enabled) {
    const tools = (mr.tools_used || []).map(esc).join(', ') || '无';
    html += `<div class="subhead">生成前机制证据检索（与外部核验同一套工具）</div>
      <div class="evidence">
        <span class="tag ${mr.ok ? 'tag-green' : 'tag-sage'}">${mr.ok ? '检索成功' : '未取得证据'}</span>
        工具调用 <b>${mr.n_tool_calls ?? 0}</b> 次 · 证据 ${mr.evidence_chars ?? 0} 字符
        <div class="src">用到工具：${tools}${mr.error ? ' · 错误：' + esc(String(mr.error)) : ''}</div>
        <div class="src">材料在生成前注入提示词，断言依据因此可追溯；评测智能体用的是同一套工具。</div>
      </div>`;
    if (mr.evidence_text) {
      html += `<details class="mech-raw"><summary>查看检索到的全部材料（${mr.evidence_chars ?? 0} 字符，含每条工具返回与检索综合）</summary>
        <pre>${esc(String(mr.evidence_text))}</pre></details>`;
    }
  }

  if (ex.evidence?.length) {
    html += `<div class="subhead">图谱内匹配证据 (${ex.evidence.length})</div>`;
    html += ex.evidence.slice(0, 8).map((e) => `<div class="evidence">
        ${e.type === 'hyperedge'
          ? `(${esc((e.entities || []).map(pretty).join(', '))}) ${cleanEv((e.description || '').slice(0, 170))}`
          : `${esc(e.head)} --[${esc(e.relation)}]--&gt; ${esc(e.tail)}`}
        <div class="src">置信度 ${num(e.confidence, 2)}${e.evidence_sentence ? ' · ' + esc(String(e.evidence_sentence).slice(0, 170)) : ''}</div>
      </div>`).join('');
  }
  const items = (r.audit || {}).items || [];
  if (items.length) {
    html += `<div class="subhead">轨迹审计（逐条断言，${items.length} 条）</div>`;
    html += items.slice(0, 20).map((it) => {
      const tag = !it.supported
        ? '<span class="tag">无依据</span>'
        : (it.source === 'internal'
          ? '<span class="tag tag-green">内部图谱</span>'
          : '<span class="tag tag-sage">外部检索</span>');
      return `<div class="evidence">
        ${tag} <b>${esc(it.statement || '')}</b>
        ${it.evidence ? `<div class="src">依据：${esc(String(it.evidence).slice(0, 220))}</div>` : ''}
      </div>`;
    }).join('');
  }
  html += `<div class="subhead">系统总结</div>
    <p style="white-space:pre-wrap;margin:0">${esc(res.summary || res.nl || '—')}</p>`;

  // 贝叶斯惊奇度
  const sp = r.surprise || res.surprise || {};
  if (sp.enabled) {
    const block = (key, label) => {
      const s = sp[key] || {};
      if (!s.n) return '';
      const dir = s.direction_distribution || {};
      const dirTxt = Object.entries(dir).map(([k, v]) => `${k}×${v}`).join(', ') || '—';
      return `<div class="card"><div class="k">${esc(label)}</div>
        <div class="v">${num(s.mean_normalized_surprise, 3)}</div>
        <div class="s">n=${s.n} · σ=${num(s.std_normalized_surprise, 3)} ·
          KL=${num(s.mean_kl, 3)} · surprisal率=${pct(s.surprisal_rate)}</div>
        <div class="s">方向: ${esc(dirTxt)}</div></div>`;
    };
    const cards = block('surprise', '贝叶斯惊奇度');
    if (cards) {
      html += `<div class="subhead">贝叶斯惊奇度（归一化 Δμ，越大=信息量越大）</div>
        <div class="cards cards-sm">${cards}</div>
        <div class="muted">先验只看最终断言，后验看完整生成上下文；Δμ 是上下文把信念推动的幅度。
          惊奇度高说明信息量大，<b>不等于</b>高价值新发现——证据证伪同样产生高惊奇度。</div>`;
    } else if (sp.note || sp.error) {
      html += `<div class="subhead">贝叶斯惊奇度</div>
        <p class="muted">${esc(sp.note || sp.error)}</p>`;
    }
  }

  html += `<details style="margin-top:10px"><summary>原始 JSON</summary>
      <pre class="json">${esc(JSON.stringify(res, null, 2).slice(0, 20000))}</pre></details>`;
  $('#r-result').innerHTML = html;
}

/* ------------------------------ 批量推理 ------------------------------ */

$('#br-run').addEventListener('click', async () => {
  const queries = lines($('#br-queries').value);
  if (!queries.length) { toast('请输入至少一个问题', 'err'); return; }
  const btn = $('#br-run'); btn.disabled = true;
  clearBox('#br-summary'); clearBox('#br-table');
  try {
    const job = await post('/api/reason-batch', {
      queries, kg: state.kg,
      max_iterations: Number($('#br-iters').value) || 3,
      assertion_threshold: Number($('#br-thresh').value) || 0.6,
      ...llmPayload(),
      mechanism_retrieval_external: $('#br-mech-ext').checked,
      surprise: $('#br-surprise').checked,
      surprise_samples: Number($('#br-surprise-n').value) || 30,
      compare_hyperedge: $('#br-compare').checked,
      use_hyperedge: true,
    });
    runJob('batch-reason', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function renderBatchReason(r) {
  if (!r) return;
  state.lastReasonFile = r.result_file || '';
  const s = r.summary || {};
  const cards = [['问题数', s.n_queries ?? 0, '', true]];
  for (const [key, label] of [['with_hyperedge', '含超边'], ['without_hyperedge', '不含超边']]) {
    const g = s[key];
    if (!g) continue;
    cards.push([label + ' 断言支持率', pct(g.assertion_support_rate_mean), `n=${g.n}`]);
    cards.push([label + ' 达标率', pct(g.threshold_rate), '']);
    const sc = g.source_counts || {};
    cards.push([label + ' 依据来源', `${sc.internal ?? 0} / ${sc.external ?? 0}`,
                `内部/外部，无依据 ${sc.none ?? 0}`]);
  }
  $('#br-summary').innerHTML = cards.map(([k, v, sub, accent]) =>
    `<div class="card${accent ? ' accent' : ''}"><div class="k">${esc(k)}</div>
      <div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`).join('');

  const rows = r.records || [];
  $('#br-table').innerHTML = `<table><thead><tr>
      <th class="num">#</th><th>配置</th><th>问题</th><th class="num">断言支持率</th>
      <th class="num">断言数</th><th class="num">迭代轮次</th><th class="num">依据来源</th><th class="num">耗时(s)</th><th>错误</th>
    </tr></thead><tbody>
    ${rows.map((x, i) => `<tr>
      <td class="num">${i + 1}</td>
      <td><span class="tag ${x.use_hyperedge ? 'tag-green' : ''}">${x.use_hyperedge ? '含超边' : '不含超边'}</span></td>
      <td>${esc(x.query)}</td>
      <td class="num">${pct(x.assertion_support_rate)}</td>
      <td class="num">${x.n_supported ?? '—'}/${x.n_assertions ?? '—'}</td>
      <td class="num">${x.iterations ?? '—'}</td>
      <td class="num">${(x.source_counts || {}).internal ?? 0} / ${(x.source_counts || {}).external ?? 0}</td>
      <td class="num">${num(x.elapsed_seconds, 1)}</td>
      <td>${x.error ? `<span class="tag tag-red">${esc(String(x.error).slice(0, 60))}</span>` : ''}</td>
    </tr>`).join('')}</tbody></table>`;
}

$('#br-download').addEventListener('click', () => {
  if (!state.lastReasonFile) { toast('没有可下载的结果', 'err'); return; }
  const rel = state.lastReasonFile.replace(/^.*[\\/]output[\\/]/, '').replace(/\\/g, '/');
  window.open('/api/files/download?rel=' + encodeURIComponent(rel));
});

/* ------------------------------ 外部断言核验 ------------------------------ */

// 断言类型二选一：只显示当前类型对应的输入框
function syncAssertionKind() {
  const isHyper = $('#v-kind-hyper').checked;
  $('#v-hyper-fields').style.display = isHyper ? '' : 'none';
  $('#v-binary-fields').style.display = isHyper ? 'none' : '';
}
$$('input[name="v-kind"]').forEach((el) => el.addEventListener('change', syncAssertionKind));
syncAssertionKind();

$('#v-run').addEventListener('click', async () => {
  const isHyper = $('#v-kind-hyper').checked;
  const body = {
    kind: isHyper ? 'hyperedge' : 'binary',
    head: $('#v-head').value.trim(),
    relation: $('#v-rel').value.trim(),
    tail: $('#v-tail').value.trim(),
    description: $('#v-desc').value.trim(),
    max_iterations: Number($('#v-iters').value) || 20,
    enable_web_search: $('#v-web').checked,
  };
  if (isHyper) {
    const ents = $('#v-ents').value.split(/[,，、]/).map((s) => s.trim()).filter(Boolean);
    if (ents.length < 3) {
      toast('超边至少需要 3 个成员实体', 'err'); return;
    }
    body.entities = ents;
    body.head = ''; body.relation = ''; body.tail = '';
  } else if (!body.head || !body.tail) {
    toast('请填写头实体与尾实体', 'err'); return;
  }
  const btn = $('#v-run'); btn.disabled = true;
  $('#v-result').innerHTML = '<p class="muted">正在调用外部核验智能体…</p>';
  try {
    renderValidation(await post('/api/validate', body));
  } catch (e) {
    $('#v-result').innerHTML = `<p class="muted">核验失败：${esc(e.message)}</p>`;
  } finally { btn.disabled = false; }
});

function renderValidation(d) {
  const r = d.result || {};
  $('#v-result').innerHTML = `
    <div class="cards cards-sm">
      <div class="card accent"><div class="k">判定</div>
        <div class="verdict">${verdictTag(r.judgment, VERDICT_ZH[r.judgment])}</div></div>
      <div class="card"><div class="k">置信度</div><div class="v">${num(r.confidence, 2)}</div></div>
      <div class="card"><div class="k">工具调用</div><div class="v">${r.n_tool_calls ?? 0}</div></div>
      <div class="card"><div class="k">证据条数</div><div class="v">${r.n_evidence ?? 0}</div></div>
    </div>
    <div class="kv"><dt>断言</dt><dd class="mono">${esc(r.statement || '')}</dd>
      <dt>类型</dt><dd>${esc(r.kind || '')}</dd>
      <dt>使用工具</dt><dd>${esc((r.tools_used || []).join(', ') || '—')}</dd>
      <dt>可用数据源</dt><dd>${esc((d.sources || []).join(', '))}</dd>
      <dt>判定依据</dt><dd>${esc(r.reasoning || '—')}</dd></div>
    <div class="subhead">外部证据 (${(r.evidence || []).length})</div>
    ${(r.evidence || []).map((x) => `<div class="evidence">
        〔${esc(x.source || '')}〕
        <div class="src">${esc(String(x.detail || '').slice(0, 500))}</div></div>`).join('')
      || '<p class="muted">无</p>'}
  `;
}

function renderSources() {
  if (!state.sources || !state.sources.length) {
    $('#sources-block').innerHTML = '<p class="muted">暂无数据源信息</p>';
    return;
  }
  const groups = {};
  for (const s of state.sources) {
    const key = s.kind_zh || s.kind || '其他';
    (groups[key] ||= []).push(s);
  }
  const html = Object.entries(groups).map(([kind, items]) => `
    <div class="subhead">${esc(kind)}</div>
    <div class="cards cards-sm">
      ${items.map((s) => `
        <div class="card ${s.available ? '' : 'card-off'}">
          <div class="k">
            <span class="dot ${s.available ? 'dot-ok' : 'dot-err'}"
                  style="display:inline-block;margin-right:5px;vertical-align:middle"></span>
            ${esc(s.name)}
          </div>
          <div class="v" style="font-size:15px">${s.available ? '可用' : '停用'}</div>
          ${s.scope ? `<div class="s">${esc(s.scope)}</div>` : ''}
        </div>`).join('')}
    </div>`).join('');
  $('#sources-block').innerHTML = html;
}

/* ------------------------------ 联网检索基线 ------------------------------ */

$('#w-run').addEventListener('click', async () => {
  const queries = lines($('#w-queries').value);
  if (!queries.length) { toast('请输入至少一个问题', 'err'); return; }
  const btn = $('#w-run'); btn.disabled = true;
  clearBox('#w-summary'); clearBox('#w-results');
  try {
    const job = await post('/api/baseline/web', {
      queries,
      ...llmPayload(),
      max_iterations: Number($('#w-iters').value) || 20,
    });
    runJob('web', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function renderWeb(r) {
  if (!r) return;
  state.webResults = r.results || [];
  $('#w-summary').innerHTML = [
    ['问题数', r.n ?? 0, '', true],
    ['平均工具调用', num(r.mean_tool_calls, 2), ''],
  ].map(([k, v, s, accent]) => `<div class="card${accent ? ' accent' : ''}"><div class="k">${esc(k)}</div>
      <div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`).join('');

  $('#w-results').innerHTML = state.webResults.map((x, i) => `
    <div class="panel" style="margin-bottom:12px">
      <div class="panel-head"><h2>Q${i + 1}. ${esc(x.query)}</h2>
        <span class="tag">工具调用 ${x.n_tool_calls}</span>
        <span class="tag">${num(x.elapsed_seconds, 1)}s</span>
        ${x.error ? `<span class="tag tag-red">${esc(x.error)}</span>` : ''}</div>
      <p style="white-space:pre-wrap">${esc((x.answer || '').slice(0, 4000))}</p>
      <details><summary>ReAct 步骤 (${(x.steps || []).length})</summary>
        <div class="job-logs" style="max-height:260px">${(x.steps || []).map((s) =>
          `<div>[${esc(s.type)}] ${esc(s.tool || '')} ${esc(JSON.stringify(s.args || s.content || '').slice(0, 280))}</div>`).join('')}</div>
      </details>
      ${x.entities?.length ? `<p class="muted">识别实体：${esc(x.entities.join('、'))}</p>` : ''}
    </div>`).join('');
}

/* ------------------------------ 四方法对比 ------------------------------ */

$('#c-run').addEventListener('click', async () => {
  const queries = lines($('#c-queries').value);
  if (!queries.length) { toast('请输入评测问题', 'err'); return; }
  const methods = [];
  // 顺序与 scripts/evaluate_comparison.py 的 METHOD_ORDER 一致
  if ($('#c-none').checked) methods.push('none');
  if ($('#c-web').checked) methods.push('web');
  if ($('#c-rag').checked) methods.push('rag');
  if ($('#c-binary').checked) methods.push('binary');
  if ($('#c-hyper').checked) methods.push('hyper');
  if (!methods.length) { toast('至少选择一种方法', 'err'); return; }

  const btn = $('#c-run'); btn.disabled = true;
  clearBox('#c-table');
  try {
    const job = await post('/api/comparison', {
      queries, kg: state.kg, methods,
      ...llmPayload(),
      iterations: Number($('#c-iters').value) || 3,
      threshold: Number($('#c-thresh').value) || 0.6,
      top_k: Number($('#c-topk').value) || 5,
      rag_source: $('#c-ragsource').value,
      web_iterations: Number($('#c-webiters').value) || 8,
      mechanism_retrieval_external: $('#c-mech-ext').checked,
      surprise: $('#c-surprise').checked,
      surprise_samples: Number($('#c-surprise-n').value) || 30,
      bootstrap: Number($('#c-bootstrap').value) || 2000,
      figures: $('#c-figures').checked,
      concurrency: Number($('#c-conc').value) || 3,
    });
    runJob('comparison', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

const FIGURE_TITLES = {
  support_rate_distribution: '断言支持率分布',
  threshold_rate: '达标率（Wilson 95% CI）',
  source_share: '依据来源（内部 / 外部 / 无依据）',
  surprise_distribution: '贝叶斯惊奇度分布',
};

//: 论文级图的统一小标题（renderComparison 与 figGrid 两处共用一份文案）
const FIGURE_HEADING = '论文级图（矢量 SVG/PDF）';

function renderComparison(r) {
  if (!r) return;
  state.lastComparisonMd = r.table_md || '';

  let html = '';

  // 1) 论文级图（可直接下载 SVG/PDF/PNG）
  const figs = r.figures || {};
  const figNames = Object.keys(figs);
  if (figNames.length) {
    html += `<div class="subhead">${FIGURE_HEADING}</div><div class="fig-grid">`;
    for (const name of figNames) {
      const fmts = figs[name] || {};
      // 优先内嵌 SVG：矢量图放大到 4K 投影也不糊；PNG 只留给下载。
    const imgRel = fmts.svg || fmts.png;
      html += `<div class="fig-card">
        <div class="fig-title">${esc(FIGURE_TITLES[name] || name)}</div>
        ${imgRel ? `<img class="fig-img" loading="lazy"
             src="/api/files/image?rel=${encodeURIComponent(imgRel)}"
             alt="${esc(name)}" />` : ''}
        <div class="fig-actions">
          ${Object.entries(fmts).map(([fmt, rel]) =>
            `<a class="btn btn-sm" href="/api/files/download?rel=${encodeURIComponent(rel)}">下载 ${esc(fmt.toUpperCase())}</a>`
          ).join('')}
        </div>
      </div>`;
    }
    html += `</div>`;
  }

  // 2) 分布统计（含置信区间与显著性）
  const st = r.statistics || {};
  const supDist = (st.assertion_support_rate || {}).distributions || {};
  const comparisons = (st.assertion_support_rate || {}).comparisons || [];
  if (Object.keys(supDist).length) {
    const rows = [];
    for (const m of (st.method_order || Object.keys(supDist))) {
      const e = supDist[m] || {};
      const thr = (st.threshold_rate || {})[m] || {};
      const fmtCI = (d) => (d.ci_low == null ? '—'
        : `${num(d.mean, 3)} [${num(d.ci_low, 3)}, ${num(d.ci_high, 3)}]`);
      rows.push(`<tr>
        <td><b>${esc(METHOD_LABELS[m] || m)}</b></td>
        <td class="num">${e.mean == null ? 'N/A' : `${num(e.mean, 3)} ± ${num(e.std, 3)}`}</td>
        <td class="num">${e.ci_low == null ? 'N/A' : fmtCI(e)}</td>
        <td class="num">${thr.rate == null ? 'N/A'
          : `${num(thr.rate, 3)} [${num(thr.ci_low, 3)}, ${num(thr.ci_high, 3)}]`}</td>
        <td class="num">${e.n ?? '—'}</td>
      </tr>`);
    }
    html += `<div class="subhead">分布统计（均值 ± 标准差 / 95% 置信区间）</div>
      <div class="table-wrap"><table><thead><tr>
        <th>方法</th><th class="num">断言支持率</th><th class="num">95% CI</th>
        <th class="num">达标率 [Wilson CI]</th><th class="num">n</th>
      </tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
  }

  if (comparisons.length) {
    html += `<div class="subhead">方法间配对检验（Wilcoxon，Holm 校正）</div>
      <div class="table-wrap"><table><thead><tr>
        <th>对照</th><th class="num">均值差 Δ</th><th class="num">p (Holm)</th><th class="num">Cliff's δ</th><th class="num">效应量</th><th>结论</th>
      </tr></thead><tbody>${comparisons.map((c) => `<tr>
        <td>${esc(METHOD_LABELS[c.method_a] || c.method_a)} vs ${esc(METHOD_LABELS[c.method_b] || c.method_b)}</td>
        <td class="num">${num(c.mean_diff, 3)}</td>
        <td class="num">${c.p_value_holm == null ? '—' : num(c.p_value_holm, 4)}</td>
        <td class="num">${num(c.cliffs_delta, 3)}</td>
        <td>${esc(c.effect_size || '—')}</td>
        <td>${c.significant_after_holm
          ? '<span class="tag tag-green">显著</span>'
          : '<span class="tag">不显著</span>'}</td>
      </tr>`).join('')}</tbody></table></div>`;
  }

  // 3) 表 6 markdown
  html += `<div class="subhead">表 6（Markdown）</div>
    <pre class="json" style="max-height:none;white-space:pre-wrap">${esc(r.table_md || '')}</pre>`;

  // 4) 产物下载
  const files = r.files || {};
  const labels = { markdown: '表 6 (MD)', csv: '表 6 (CSV)', stats: '统计 JSON', json: '完整结果 JSON' };
  const links = Object.entries(files).map(([k, p]) => {
    let rel = String(p).replace(/\\/g, '/');
    const i = rel.indexOf('/output/');
    rel = i >= 0 ? rel.slice(i + '/output/'.length) : rel;
    return `<a class="btn btn-sm" href="/api/files/download?rel=${encodeURIComponent(rel)}">下载 ${esc(labels[k] || k)}</a>`;
  }).join('');
  if (links) html += `<div class="subhead">产物下载</div><div class="row">${links}</div>`;

  $('#c-table').innerHTML = html;
}

$('#c-copy').addEventListener('click', async () => {
  if (!state.lastComparisonMd) { toast('没有可复制的内容', 'err'); return; }
  try {
    await navigator.clipboard.writeText(state.lastComparisonMd);
    toast('已复制 Markdown 表格', 'ok');
  } catch { toast('复制失败，请手动选择文本', 'err'); }
});

/* --------------------------- 统计与质检 --------------------------- */
//
// 后端新接口返回的已经是相对 output/ 的路径；老接口（四方法对比）返回绝对路径。
// 统一在这里兜住两种情况，免得每个渲染函数各写一遍 indexOf('/output/')。

function outputRel(p) {
  const rel = String(p || '').replace(/\\/g, '/');
  const i = rel.indexOf('/output/');
  return i >= 0 ? rel.slice(i + '/output/'.length) : rel;
}

function dlBtn(rel, label) {
  if (!rel) return '';
  return `<a class="btn btn-sm" href="/api/files/download?rel=${encodeURIComponent(outputRel(rel))}">下载 ${esc(label)}</a>`;
}

function figGrid(figures, titles) {
  const names = Object.keys(figures || {});
  if (!names.length) return '';
  let html = `<div class="subhead">${FIGURE_HEADING}</div><div class="fig-grid">`;
  for (const name of names) {
    const fmts = figures[name] || {};
    // 优先内嵌 SVG：矢量图放大到 4K 投影也不糊；PNG 只留给下载。
    const imgRel = fmts.svg || fmts.png;
    html += `<div class="fig-card">
      <div class="fig-title">${esc((titles || {})[name] || name)}</div>
      ${imgRel ? `<img class="fig-img" loading="lazy"
           src="/api/files/image?rel=${encodeURIComponent(imgRel)}"
           alt="${esc(name)}" />` : ''}
      <div class="fig-actions">
        ${Object.entries(fmts).map(([fmt, rel]) => dlBtn(rel, fmt.toUpperCase())).join('')}
      </div>
    </div>`;
  }
  return html + `</div>`;
}

function rawJsonBlock(obj, label) {
  if (!obj || !Object.keys(obj).length) return '';
  return `<details><summary>${esc(label || '原始 JSON')}</summary>
    <pre class="json" style="max-height:420px">${esc(JSON.stringify(obj, null, 2))}</pre>
  </details>`;
}

const METRIC_LABELS = { confidence: '置信度', clarity: '清晰度', relevance: '相关性' };
const ITEM_LABELS = { entity: '实体', binary: '二元关系', hyperedge: '超边' };

function fmtNum(v, digits = 4) { return v == null ? '—' : num(v, digits); }

/* 1) 指标分布（小提琴图） */

$('#sq-run').addEventListener('click', async () => {
  const btn = $('#sq-run'); btn.disabled = true;
  clearBox('#sq-table'); clearBox('#sq-figures');
  // 勾几份就统计几份；一份时后端保持原来的单图模式
  const kgs = checkedKgs('#sq-kg-list');
  if (!kgs.length) {
    btn.disabled = false;
    toast('请至少勾选一份图谱', 'err');
    return;
  }
  try {
    const job = await post('/api/stats/quality', {
      kg: kgs[0],
      kgs,
      bins: Number($('#sq-bins').value) || 10,
      figures: $('#sq-figures-on').checked,
    });
    runJob('stats-quality', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function renderQualityStats(r) {
  if (!r) return;
  const names = r.kgs || [r.kg];
  const multi = names.length > 1;

  const rowsOf = (summary) => {
    let out = '';
    for (const [t, metrics] of Object.entries(summary || {})) {
      for (const [m, d] of Object.entries(metrics || {})) {
        out += `<tr>
          <td>${esc(ITEM_LABELS[t] || t)}</td>
          <td>${esc(METRIC_LABELS[m] || m)}</td>
          <td class="num">${d.n || 0}</td>
          <td class="num">${d.mean == null ? '—' : `${fmtNum(d.mean)} ± ${fmtNum(d.std)}`}</td>
          <td class="num">${fmtNum(d.median)}</td>
          <td class="num">${fmtNum(d.p25)}</td>
          <td class="num">${fmtNum(d.p75)}</td>
          <td class="num">${d.min == null ? '—' : `${num(d.min, 3)} / ${num(d.max, 3)}`}</td>
        </tr>`;
      }
    }
    return out;
  };
  const tableHead = `<thead><tr>
      <th>条目类型</th><th>指标</th><th class="num">n</th><th class="num">均值 ± 标准差</th>
      <th class="num">中位数</th><th class="num">P25</th><th class="num">P75</th>
      <th class="num">最小 / 最大</th>
    </tr></thead>`;

  let html = '';
  if (multi) {
    // 多份：先给规模对比，再逐份给三维指标
    const scale = names.map((n) => {
      const cc = (r.counts_by_kg || {})[n] || {};
      return `<tr><td>${esc(n)}</td><td class="num">${cc.entity || 0}</td>
        <td class="num">${cc.binary || 0}</td><td class="num">${cc.hyperedge || 0}</td></tr>`;
    }).join('');
    html += `<div class="subhead">规模对比（${names.length} 份图谱）</div>
      <div class="table-wrap"><table><thead><tr><th>图谱</th>
        <th class="num">实体</th><th class="num">二元关系</th><th class="num">超边</th>
      </tr></thead><tbody>${scale}</tbody></table></div>`;
    for (const n of names) {
      html += `<div class="subhead">${esc(n)} · 三维度指标</div>
        <div class="table-wrap"><table>${tableHead}
        <tbody>${rowsOf((r.summary_by_kg || {})[n])}</tbody></table></div>`;
    }
  } else {
    const counts = r.counts || {};
    html += `<div class="subhead">三维度指标（均值 ± 标准差，含分位数）</div>
      <div class="muted">条目数：实体 ${counts.entity || 0} · 二元关系 ${counts.binary || 0} · 超边 ${counts.hyperedge || 0}</div>
      <div class="table-wrap"><table>${tableHead}<tbody>${rowsOf(r.summary)}</tbody></table></div>`;
  }
  html += `<div class="row">${dlBtn((r.files || {}).csv, '明细 CSV')}${dlBtn((r.files || {}).json, '统计 JSON')}</div>`;
  $('#sq-table').innerHTML = html;

  // 图标题：单份时按条目类型；多份时是"指标 × 条目类型"的多组对比
  const labels = { overview: '总览：三维指标 + 数量（折线，横轴为各图谱）' };
  for (const [m, zh] of Object.entries(METRIC_LABELS)) labels[m] = `${zh}分布（按条目类型）`;
  for (const [m, zh] of Object.entries(METRIC_LABELS)) {
    for (const [t, tz] of Object.entries(ITEM_LABELS)) {
      labels[`${m}__${t}`] = `${zh} · ${tz}（多组对比）`;
    }
  }
  $('#sq-figures').innerHTML = figGrid(r.figures, labels)
    + rawJsonBlock(r.distributions, '分箱直方图数据');
}

/* 2) 冲突与重复 */

$('#sc-run').addEventListener('click', async () => {
  const btn = $('#sc-run'); btn.disabled = true;
  clearBox('#sc-body');
  try {
    const job = await post('/api/stats/conflict', {
      kg: state.kg,
      hyperedge_threshold: Number($('#sc-thresh').value) || 0.5,
      use_llm: $('#sc-llm').checked,
      ...llmPayload(),
    });
    runJob('stats-conflict', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function rateCell(v) { return v == null ? '—' : pct(v); }

function renderConflictStats(r) {
  if (!r) return;
  const ri = r.runtime_interception || {};
  const conf = r.conflict || {};
  const ded = r.dedup || {};
  const g = ded.global || {};

  let html = '';

  // 元数据里没有 conflict_stats 时（例如 P1 这类 --no-conflict 的配置），
  // 显示 0% 会让人误以为"跑过但没冲突"，必须说清楚是"该配置压根没启用"。
  const riKnown = ri.binary_candidates != null || ri.hyperedge_candidates != null;
  html += `<div class="subhead">① 运行期拦截（构建阶段就丢弃的矛盾关系）</div>`;
  if (!riKnown) {
    html += `<div class="row muted">该配置未启用运行期冲突消解（KG 元数据里没有
      <code>conflict_stats</code>，例如消融组 P1/P3 用了 <code>--no-conflict</code>），
      因此没有运行期拦截率可言。下面第 ③ 段的"事后残留率"才是对这类配置有意义的指标。</div>`;
  } else {
    html += `<div class="table-wrap"><table><thead><tr>
      <th>类型</th><th class="num">候选数</th><th class="num">被丢弃</th><th class="num">拦截率</th>
    </tr></thead><tbody>
      <tr><td>二元关系</td><td class="num">${ri.binary_candidates ?? '—'}</td>
        <td class="num">${ri.binary_discarded ?? '—'}</td>
        <td class="num">${rateCell(ri.binary_interception_rate)}</td></tr>
      <tr><td>超边</td><td class="num">${ri.hyperedge_candidates ?? '—'}</td>
        <td class="num">${ri.hyperedge_discarded ?? '—'}</td>
        <td class="num">${rateCell(ri.hyperedge_interception_rate)}</td></tr>
    </tbody></table></div>`;
  }

  html += `<div class="subhead">② 重复性检测（实体/关系的合并情况）</div>
    <div class="cards cards-sm">
      <div class="card"><div class="k">实体合并</div><div class="v">${g.entity_merged ?? '—'}</div></div>
      <div class="card"><div class="k">二元关系合并</div><div class="v">${g.binary_merged ?? '—'}</div></div>
      <div class="card"><div class="k">超边合并</div><div class="v">${g.hyperedge_merged ?? '—'}</div></div>
      <div class="card"><div class="k">合并组数</div><div class="v">${g.merge_groups_count ?? '—'}</div></div>
      <div class="card"><div class="k">最大组规模</div><div class="v">${g.merge_group_sizes?.max ?? '—'}</div></div>
      <div class="card"><div class="k">平均组规模</div><div class="v">${fmtNum(g.merge_group_sizes?.avg, 2)}</div></div>
    </div>`;
  if (!g.entity_merged && !g.binary_merged && !g.hyperedge_merged && !g.merge_groups_count) {
    html += `<div class="row muted">全为 0：要么该配置没启用去重（例如消融组里的
      <code>--no-dedup</code>），要么这份 KG 的全局去重映射本来就是空的。</div>`;
  }

  const rdr = conf.residual_duplicate_rate || {};
  const rcr = conf.residual_conflict_rate || {};
  const llmRan = (r.config || {}).use_llm !== false;
  if (llmRan && (Object.keys(rdr).length || Object.keys(rcr).length)) {
    html += `<div class="subhead">③ 事后残留率（LLM 逐组判定）</div>
      <div class="table-wrap"><table><thead><tr>
        <th>类型</th><th class="num">残留重复率</th><th class="num">残留冲突率</th><th class="num">候选组</th><th class="num">重复对数</th><th class="num">冲突对数</th>
      </tr></thead><tbody>
        <tr><td>二元关系</td>
          <td class="num">${rateCell(rdr.binary)}</td><td class="num">${rateCell(rcr.binary)}</td>
          <td class="num">${conf.candidate_groups?.binary_groups ?? '—'}</td>
          <td class="num">${conf.duplicate_counts?.binary ?? '—'}</td>
          <td class="num">${conf.conflict_counts?.binary ?? '—'}</td></tr>
        <tr><td>超边</td>
          <td class="num">${rateCell(rdr.hyperedge)}</td><td class="num">${rateCell(rcr.hyperedge)}</td>
          <td class="num">${conf.candidate_groups?.hyperedge_groups ?? '—'}</td>
          <td class="num">${conf.duplicate_counts?.hyperedge ?? '—'}</td>
          <td class="num">${conf.conflict_counts?.hyperedge ?? '—'}</td></tr>
      </tbody></table></div>`;
  } else {
    html += `<div class="row muted">③ 事后残留率：本次未做 LLM 逐组判定（勾选"用 LLM 判定候选组"后才有）</div>`;
  }

  html += `<div class="row">${dlBtn((r.files || {}).json, '完整结果 JSON')}</div>`;
  html += rawJsonBlock({ conflict: conf, dedup: ded }, '原始 JSON（冲突 / 去重）');
  $('#sc-body').innerHTML = html;
}

/* 3) LLM 抽样验证 */

$('#sv-run').addEventListener('click', async () => {
  const types = [];
  if ($('#sv-entity').checked) types.push('entity');
  if ($('#sv-binary').checked) types.push('binary');
  if ($('#sv-hyper').checked) types.push('hyperedge');
  if (!types.length) { toast('至少选择一种条目类型', 'err'); return; }

  const btn = $('#sv-run'); btn.disabled = true;
  clearBox('#sv-body');
  try {
    const job = await post('/api/stats/verify', {
      kg: state.kg, types,
      sample: Number($('#sv-sample').value) || 10,
      seed: Number($('#sv-seed').value) || 0,
      concurrency: Number($('#sv-conc').value) || 3,
      max_iterations: Number($('#sv-iters').value) || 20,
      web_search: $('#sv-web').checked,
      ...llmPayload(),
    });
    runJob('stats-verify', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function renderVerifyStats(r) {
  if (!r) return;
  const stats = r.stats || {};
  const details = r.details || {};

  let html = `<div class="subhead">抽取准确性（论文表 5 口径）</div>
    <div class="table-wrap"><table><thead><tr>
      <th>条目类型</th><th class="num">抽样数</th><th class="num">正确</th><th class="num">部分正确</th><th class="num">错误</th>
      <th class="num">未知</th><th class="num">加权正确率</th>
    </tr></thead><tbody>`;
  for (const [t, d] of Object.entries(stats)) {
    if (!d) continue;
    const wc = d.weighted_correctness;
    const tag = wc == null ? ''
      : wc >= 0.85 ? '<span class="tag tag-green">高</span>'
      : wc >= 0.6 ? '<span class="tag tag-warn">中</span>'
      : '<span class="tag tag-red">低</span>';
    html += `<tr>
      <td>${esc(ITEM_LABELS[t] || t)}</td>
      <td class="num">${d.sample_size ?? '—'}</td>
      <td class="num">${d.correct ?? 0}</td>
      <td class="num">${d.partial ?? 0}</td>
      <td class="num">${d.incorrect ?? 0}</td>
      <td class="num">${d.unknown ?? 0}</td>
      <td class="num">${wc == null ? '—' : pct(wc)} ${tag}</td>
    </tr>`;
  }
  html += `</tbody></table></div>`;

  for (const [t, rows] of Object.entries(details)) {
    if (!Array.isArray(rows) || !rows.length) continue;
    html += `<div class="subhead">${esc(ITEM_LABELS[t] || t)} 逐条明细</div>
      <div class="table-wrap"><table><thead><tr>
        <th>断言</th><th>判定</th><th class="num">置信度</th><th>用到的工具</th><th>理由</th>
      </tr></thead><tbody>`;
    for (const row of rows) {
      const stmt = row.statement || row.name || row.triple || row.description || '';
      html += `<tr>
        <td>${esc(String(stmt).slice(0, 160))}</td>
        <td>${verdictTag(row.judgment, VERDICT_ZH[row.judgment])}</td>
        <td class="num">${fmtNum(row.confidence, 2)}</td>
        <td>${esc((row.tools_used || []).join(', ').slice(0, 80))}</td>
        <td>${esc(String(row.reasoning || '').slice(0, 240))}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }

  html += `<div class="row">${dlBtn((r.files || {}).json, '完整结果 JSON')}</div>`;
  $('#sv-body').innerHTML = html;
}

/* ---------------------------- 基线对比 ---------------------------- */

$('#bc-run').addEventListener('click', async () => {
  const ours = $('#bc-ours').value;
  const single = $('#bc-single').value.trim();
  const karma = $('#bc-karma').value.trim();
  if (!ours && !single && !karma) { toast('至少要给一个方法的产物', 'err'); return; }

  const btn = $('#bc-run'); btn.disabled = true;
  clearBox('#bc-body');
  try {
    const job = await post('/api/baseline/compare', {
      single_agent: single, karma, ours,
      verify: $('#bc-verify').checked,
      sample: Number($('#bc-sample').value) || 100,
      ...llmPayload(),
    });
    runJob('baseline-compare', job, btn);
  } catch (e) { btn.disabled = false; toast('提交失败: ' + e.message, 'err'); }
});

function renderBaselineCompare(r) {
  if (!r) return;
  const rows = r.rows || [];
  if (!rows.length) { $('#bc-body').innerHTML = '<p class="muted">没有结果</p>'; return; }
  let html = `<div class="table-wrap"><table><thead><tr>`
    + rows[0].map((c, i) => `<th${i >= 2 ? ' class="num"' : ''}>${esc(c)}</th>`).join('')
    + `</tr></thead><tbody>`;
  for (const row of rows.slice(1)) {
    // "N/A（占位）" 标成灰色 tag，避免读者把它当成真实观测值
    html += '<tr>' + row.map((c, i) => {
      const cell = c === 'N/A（占位）'
        ? '<span class="tag tag-warn">N/A（占位）</span>'
        : esc(c);
      return `<td${i >= 2 ? ' class="num"' : ''}>${cell}</td>`;
    }).join('') + '</tr>';
  }
  html += `</tbody></table></div>`;
  html += `<div class="row">${dlBtn((r.files || {}).markdown, '表 7 (MD)')}`
    + `${dlBtn((r.files || {}).csv, '表 7 (CSV)')}${dlBtn((r.files || {}).json, '完整 JSON')}</div>`;
  $('#bc-body').innerHTML = html;
  state.lastBaselineMd = r.markdown || '';
}

$('#bc-copy').addEventListener('click', async () => {
  if (!state.lastBaselineMd) { toast('没有可复制的内容', 'err'); return; }
  try {
    await navigator.clipboard.writeText(state.lastBaselineMd);
    toast('已复制 Markdown 表格', 'ok');
  } catch { toast('复制失败，请手动选择文本', 'err'); }
});

/* ------------------------------ 任务 ------------------------------ */

/**
 * 后端任务的 kind → 前端视图名。
 *
 * 两边命名本来就不一样（后端 `reason_batch` / `web_baseline` / `stats_quality`，
 * 前端视图 `batch-reason` / `web` / `stats-quality`），这里显式对上，
 * 任务列表才能给你一个"查看结果"的入口。
 */
const JOB_VIEW_BY_KIND = {
  reason: 'reason',
  reason_batch: 'batch-reason',
  web_baseline: 'web',
  comparison: 'comparison',
  stats_quality: 'stats-quality',
  stats_conflict: 'stats-conflict',
  stats_verify: 'stats-verify',
  baseline_compare: 'baseline-compare',
};

//: 后端任务状态 -> 中文（列表里不再直接印 running / succeeded 这类英文）
const JOB_STATUS_ZH = {
  queued: '进行中', running: '进行中', succeeded: '已完成', failed: '失败', cancelled: '已中止',
};

/**
 * 从任务列表打开某个已完成任务的结果。
 *
 * 为什么需要它：`/api/reason`、`/api/comparison` 这些**只在内存里返回结果、不落盘**，
 * 唯一入口就是 `/api/jobs/{job_id}`。没有这个按钮，一旦提交它的那个标签页关掉或
 * 刷新过（而 job id 又没被记住，比如改代码之前提交的任务），结果就再也找不回来了。
 */
window.openJobResult = async function (jobId, view) {
  const spec = JOBS[view];
  if (!spec) { toast('该任务类型暂不支持在这里查看结果', 'err'); return; }
  try {
    const job = await api(`/api/jobs/${jobId}`);
    if (job.status !== 'succeeded') {
      toast(`任务尚未成功完成（${job.status}${job.error ? '：' + job.error : ''}）`, 'err');
      return;
    }
    showView(view);                                  // 切到对应的页面
    if (spec.panel && $(spec.panel)) $(spec.panel).style.display = '';
    spec.render(job.result);
    jobStore.remember(view, jobId);                  // 顺手记住，之后刷新也还在
    toast('已载入该任务的结果', 'ok');
  } catch (e) { toast('读取结果失败: ' + e.message, 'err'); }
};

async function refreshJobs() {
  try {
    const d = await api('/api/jobs?limit=200');
    const isLive = (j) => j.status === 'running' || j.status === 'queued';
    const running = d.items.filter(isLive).length;
    const shown = d.items.slice(0, 50);
    $('#jobs-count').textContent = d.items.length
      ? `共 ${d.items.length} 个，其中运行中 ${running} 个`
      : '';
    $('#jobs-list').innerHTML = shown.length ? shown.map((j) => {
      const view = JOB_VIEW_BY_KIND[j.kind];
      return `
      <div class="item">
        <div class="item-head">
          <span class="item-title">${esc(VIEW_TITLES[view] || j.kind)} <span class="mono">${esc(j.job_id)}</span></span>
          <span class="tag ${j.status === 'succeeded' ? 'tag-green'
            : j.status === 'failed' ? 'tag-red'
            : j.status === 'running' ? 'tag-warn' : ''}">${esc(JOB_STATUS_ZH[j.status] || j.status)}</span>
        </div>
        <div class="item-sub">${esc(j.message || '')} · 进度 ${(j.progress * 100).toFixed(0)}%
          · 耗时 ${j.elapsed}s ${j.error ? ' · ' + esc(String(j.error).slice(0, 120)) : ''}</div>
        <div class="progress"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div>
        ${j.status === 'succeeded' && view ? `
          <div class="row" style="margin-top:6px">
            <button class="btn-mini"
              onclick="openJobResult(${jsArg(j.job_id)}, ${jsArg(view)})">查看结果</button>
          </div>` : ''}
        ${isLive(j) ? `
          <div class="row" style="margin-top:6px">
            <button class="btn-mini btn-danger"
              onclick="cancelJob(${jsArg(j.job_id)}, this)">中止任务</button>
          </div>` : ''}
        ${j.logs?.length ? `<details><summary>日志 (${j.logs.length})</summary>
          <div class="job-logs">${j.logs.slice(-40).map((l) => `<div>${esc(l.msg)}</div>`).join('')}</div>
        </details>` : ''}
      </div>`;
    }).join('') : '<p class="muted">暂无任务</p>';
  } catch (e) { /* 静默 */ }
}
$('#jobs-refresh').addEventListener('click', refreshJobs);

$('#jobs-clear').addEventListener('click', async () => {
  try {
    const r = await post('/api/jobs/clear');
    await refreshJobs();
    // 正在跑的任务不会被清掉，必须说清楚 —— 否则用户会以为"清空了但列表没变"是 bug
    toast(r.kept_running
      ? `已清空 ${r.removed} 个已结束任务；${r.kept_running} 个运行中的保留（它们还在跑）`
      : `已清空 ${r.removed} 个已结束任务`, 'ok');
  } catch (e) { toast('清空失败: ' + e.message, 'err'); }
});

/* ------------------------------ 产物 ------------------------------ */

async function refreshFiles(rel) {
  try {
    const d = await api(`/api/files?rel=${encodeURIComponent(rel || '')}`);
    $('#files-path').textContent = 'output/' + (d.path || '');
    const items = d.items || [];
    $('#files-list').innerHTML =
      (rel ? `<div class="item clickable" onclick="refreshFiles('')">
        <span class="item-title">⬆ 返回上级目录</span></div>` : '') +
      (items.length ? items.map((f) => `
        <div class="item clickable" onclick="${f.is_dir
          ? `refreshFiles(${jsArg(f.rel)})` : `previewFile(${jsArg(f.rel)})`}">
          <div class="item-head">
            <span class="item-title">${f.is_dir ? '📁' : '📄'} ${esc(f.name)}</span>
            <span class="tag">${f.is_dir ? '目录' : (f.size_kb + ' KB')}</span>
          </div>
          <div class="item-sub">${new Date(f.mtime * 1000).toLocaleString()}</div>
        </div>`).join('') : '<p class="muted">目录为空</p>');
  } catch (e) { /* 静默 */ }
}
window.refreshFiles = refreshFiles;

async function previewFile(rel) {
  try {
    const d = await api(`/api/files/preview?rel=${encodeURIComponent(rel)}&max_chars=200000`);
    $('#preview-panel').style.display = '';
    $('#preview-title').textContent = d.name + `（${d.size_kb} KB${d.truncated ? '，已截断' : ''}）`;
    let body = `<div class="row" style="margin-bottom:8px">
        <a class="btn btn-sm" href="/api/files/download?rel=${encodeURIComponent(rel)}">下载文件</a>
      </div>`;
    if (d.suffix === '.csv') body += renderCsvTable(d.content);
    else body += `<pre class="json" style="max-height:none">${esc(d.content)}</pre>`;
    $('#preview-body').innerHTML = body;
    $('#preview-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (e) {
    toast('预览失败: ' + e.message, 'err');
  }
}
window.previewFile = previewFile;

/** 简单 CSV 解析（支持引号包裹与转义引号）。 */
function parseCsv(text) {
  const rows = [];
  let row = [], cell = '', inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') { cell += '"'; i++; }
        else inQuotes = false;
      } else cell += c;
    } else if (c === '"') inQuotes = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (c !== '\r') cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

function renderCsvTable(text) {
  const rows = parseCsv(text).filter((r) => r.some((c) => c !== ''));
  if (!rows.length) return '<p class="muted">空文件</p>';
  const head = rows[0];
  return `<div class="table-wrap"><table><thead><tr>${head.map((h) =>
    `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>
    ${rows.slice(1, 501).map((r) => `<tr>${head.map((_, i) =>
      `<td>${esc(r[i] ?? '')}</td>`).join('')}</tr>`).join('')}
    </tbody></table></div>
    ${rows.length > 501 ? `<p class="muted">仅显示前 500 行，共 ${rows.length - 1} 行。请下载查看全部。</p>` : ''}`;
}

$('#files-refresh').addEventListener('click', () => refreshFiles(''));
$('#preview-close').addEventListener('click', () => { $('#preview-panel').style.display = 'none'; });

/* ------------------------------ 参数配置 ------------------------------ */

async function refreshConfig() {
  try {
    const c = await api('/api/config');
    state.sources = c.external_sources || [];
    const sec = (title, obj) => obj ? `<div class="subhead">${esc(title)}</div>
      <pre class="json">${esc(JSON.stringify(obj, null, 2))}</pre>` : '';
    $('#config-body').innerHTML =
      sec('外部数据源可用性', c.external_sources) +
      sec('外部断言核验口径', c.external_verification && {
        method: c.external_verification.method,
        metric: c.external_verification.metric,
        judgments: c.external_verification.judgments,
        extraction_judgments: c.external_verification.extraction_judgments,
        hyperedge_policy: c.external_verification.hyperedge_policy,
      }) +
      sec('流水线关键阈值', c.pipeline);
    if ($('#view-validate').classList.contains('active')) renderSources();
  } catch (e) {
    $('#config-body').innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`;
  }
}
$('#config-refresh').addEventListener('click', refreshConfig);

/* ------------------------------ 启动 ------------------------------ */

// 子图容器尺寸变化时重绘（并适应窗口），避免布局与画布尺寸不匹配
let _graphResizeTimer = null;
window.addEventListener('resize', () => {
  if (!$('#view-browse').classList.contains('active')) return;
  clearTimeout(_graphResizeTimer);
  _graphResizeTimer = setTimeout(() => {
    if (graph.nodes.length) { renderGraph(); fitGraph(); }
    else drawGraph();
  }, 200);
});

(async function init() {
  loadLLMSettings();
  syncLLMInputs();
  fillLLMDefaults();
  // 顺序有讲究：
  //   1) 先把上次选的 KG 带进健康检查 —— 下拉的 option 要等它填好，
  //      否则 restoreForm 恢复 #kg-select 时没有对应 option，赋值会失败；
  //   2) 健康检查会顺手 loadKG，所以这一步只能做一次，不能"先按默认加载、再改回来"；
  //   3) 再恢复其余表单值（此时各下拉的 option 都在了）；
  //   4) 最后把上次没看完的任务结果接回面板。
  const saved = formAll();
  await refreshHealth(false, saved['kg-select'] || '');
  restoreForm();
  syncFormState();
  syncAssertionKind();
  await resumeJobs();
  setInterval(() => refreshHealth(true), 30000);
})();
