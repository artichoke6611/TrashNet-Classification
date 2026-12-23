/* TrashNet 展示页：交互式识别 + 统计结果动态渲染（无外部依赖，可离线运行） */
const $ = (id) => document.getElementById(id);
const COLORS = { baseline: '#2563eb', deep: '#ea580c', wide: '#0d9488' };
const NAMES = { baseline: 'CNN-Base', deep: 'CNN-Deep', wide: 'CNN-Wide' };
let state = { models: [], selected: 'baseline', file: null, results: null, matrixModel: 'baseline' };

function esc(text) {
  return String(text ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmtPct(v, digits = 2) {
  return (v === '待测' || v === undefined || v === null || v === '')
    ? '待测' : `${(Number(v) * 100).toFixed(digits)}%`;
}

async function loadInfo() {
  const [mResp, rResp] = await Promise.all([fetch('/api/models'), fetch('/api/results')]);
  state.models = (await mResp.json()).models;
  state.results = await rResp.json();
  renderModelPills();
  renderPredictTabs();
  renderOverview();
  renderMatrixTabs();
  renderMatrix();
  renderCases();
}

function renderModelPills() {
  $('model-pills').innerHTML = state.models.map((m) =>
    `<span class="pill ${m.available ? 'ready' : 'pending'}">${esc(m.name)}：${m.available ? '已就绪' : '待测'}</span>`
  ).join('');
}

function renderPredictTabs() {
  const firstReady = state.models.find((m) => m.available);
  if (firstReady && !state.models.find((m) => m.key === state.selected)?.available) {
    state.selected = firstReady.key;
  }
  $('predict-tabs').innerHTML = state.models.map((m) =>
    `<button type="button" class="tab ${m.key === state.selected ? 'active' : ''} ${m.available ? '' : 'disabled'}"
       data-model="${m.key}" ${m.available ? '' : 'disabled'}>${esc(m.name)}${m.available ? '' : '（待测）'}</button>`
  ).join('');
  $('predict-tabs').querySelectorAll('button[data-model]').forEach((btn) => {
    btn.onclick = () => { state.selected = btn.dataset.model; renderPredictTabs(); $('predict-result').classList.add('hidden'); };
  });
}

function renderOverview() {
  const rows = state.results.summary || [];
  const measured = rows.filter((r) => r.public_accuracy !== '待测');
  const base = measured[0];
  const pendingCount = state.models.filter((m) => !m.available).length +
    rows.filter((r) => r.real_accuracy === '待测').length;
  const kpis = [
    ['CNN-Base 公开准确率', base ? fmtPct(base.public_accuracy) : '待测', false],
    ['CNN-Base 宏平均 F1', base && base.public_macro_f1 !== '待测' ? Number(base.public_macro_f1).toFixed(4) : '待测', false],
    ['公开测试图片数', base ? `${base.public_correct} / ${base.public_total}` : '待测', false],
    ['待测项目', `${pendingCount} 项`, pendingCount > 0],
  ];
  $('kpi-grid').innerHTML = kpis.map(([label, val, pending]) =>
    `<div class="kpi"><div class="k-label">${esc(label)}</div><div class="k-val ${pending ? 'pending' : ''}">${esc(val)}</div></div>`
  ).join('');

  $('acc-bars').innerHTML = rows.map((r, idx) => {
    const key = ['baseline', 'deep', 'wide'][idx];
    const val = r.public_accuracy;
    if (val === '待测') {
      return `<div class="acc-row"><span>${esc(r.model)}</span>
        <div class="acc-track"></div><span class="acc-pending">待测</span></div>`;
    }
    const pct = Number(val) * 100;
    return `<div class="acc-row"><span>${esc(r.model)}</span>
      <div class="acc-track"><div class="acc-fill" style="width:${pct}%;background:${COLORS[key]}"></div></div>
      <strong>${pct.toFixed(2)}%</strong></div>`;
  }).join('');

  const headers = ['模型', '公开准确率', '宏平均 F1', '实拍准确率', '下降幅度'];
  const body = rows.map((r) => [r.model, fmtPct(r.public_accuracy),
    r.public_macro_f1 === '待测' ? '待测' : Number(r.public_macro_f1).toFixed(4),
    fmtPct(r.real_accuracy), r.accuracy_drop === '待测' ? '待测' : fmtPct(r.accuracy_drop)]);
  $('summary-table').innerHTML =
    `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>` +
    body.map((row) => `<tr>${row.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('') +
    '</tbody>';
}

function renderMatrixTabs() {
  $('matrix-tabs').innerHTML = state.models.map((m) =>
    `<button type="button" class="tab ${m.key === state.matrixModel ? 'active' : ''}" data-m="${m.key}">${esc(m.name)}</button>`
  ).join('');
  $('matrix-tabs').querySelectorAll('button[data-m]').forEach((btn) => {
    btn.onclick = () => { state.matrixModel = btn.dataset.m; renderMatrixTabs(); renderMatrix(); };
  });
}

function renderMatrix() {
  const metrics = state.results.metrics?.[state.matrixModel]?.test;
  const zh = state.results.labels_cn || {};
  const cls = state.results.classes || [];
  if (!metrics) {
    $('confusion-wrap').innerHTML = `<p class="note">${esc(NAMES[state.matrixModel])} 尚未完成公开测试，混淆矩阵待测。</p>`;
    $('class-bars').innerHTML = '<p class="note">该模型逐类准确率待测。</p>';
    return;
  }
  $('class-bars').innerHTML = cls.map((c) => {
    const acc = metrics.per_class[c].accuracy * 100;
    return `<div class="acc-row"><span>${esc(zh[c] || c)}</span>
      <div class="acc-track"><div class="acc-fill" style="width:${acc}%;background:${COLORS[state.matrixModel]}"></div></div>
      <strong>${acc.toFixed(1)}%</strong></div>`;
  }).join('');

  const mat = metrics.confusion_matrix;
  const max = Math.max(...mat.flat(), 1);
  const heat = (v) => {
    const a = (0.06 + 0.72 * v / max).toFixed(2);
    const fg = v / max > 0.55 ? '#fff' : '#1c2b3a';
    return `background:rgba(37,99,235,${a});color:${fg}`;
  };
  $('confusion-wrap').innerHTML =
    `<table class="confusion"><thead><tr><th>真实 \\ 预测</th>${cls.map((c) => `<th>${esc(zh[c] || c)}</th>`).join('')}</tr></thead><tbody>` +
    cls.map((c, i) => `<tr><th>${esc(zh[c] || c)}</th>${mat[i].map((v) =>
      `<td style="${heat(v)}">${v}</td>`).join('')}</tr>`).join('') +
    '</tbody></table>';
}

function renderCases() {
  const cases = state.results.error_cases || [];
  $('case-count').textContent = `${cases.length} 个代表性案例`;
  if (!cases.length) {
    $('case-grid').innerHTML = '<p class="note">暂无案例，请先运行 evaluate.py。</p>';
    return;
  }
  $('case-grid').innerHTML = cases.map((c) => {
    const img = `/api/image?path=${encodeURIComponent(c.path)}`;
    const preds = ['baseline', 'deep', 'wide'].map((m) => {
      const p = c[`${m}_pred`] || '待测';
      const ok = c[`${m}_correct`];
      const cls = ok === '1' ? 'ok' : (ok === '0' ? 'bad' : '');
      return `<span class="${cls}">${NAMES[m].replace('CNN-', '')}:${esc(state.results.labels_cn?.[p] || p)}${ok === '1' ? ' 对' : ok === '0' ? ' 错' : ''}</span>`;
    }).join(' · ');
    const tags = String(c.case_type || '').split(';').filter(Boolean)
      .map((t) => `<span>${esc(t)}</span>`).join('');
    return `<div class="case-card">
      <img src="${img}" alt="${esc(c.path)}" loading="lazy">
      <div class="case-body">
        <div class="case-title">真实：${esc(c.truth_zh || c.truth)}</div>
        <div class="case-preds">${preds}</div>
        <div class="case-tags">${tags}</div>
        <div class="case-note">${esc(c.analysis || '')}</div>
      </div></div>`;
  }).join('');
}

function setFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  state.file = file;
  $('preview').src = URL.createObjectURL(file);
  $('preview-wrap').classList.remove('hidden');
  $('dropzone').classList.add('hidden');
  $('predict-btn').disabled = false;
  $('predict-result').classList.add('hidden');
}

$('dropzone').onclick = () => $('file-input').click();
$('file-input').onchange = (e) => setFile(e.target.files[0]);
$('change-btn').onclick = () => { $('file-input').value = ''; $('file-input').click(); };
const dz = $('dropzone');
dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('drag'); };
dz.ondragleave = () => dz.classList.remove('drag');
dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('drag'); setFile(e.dataTransfer.files[0]); };

$('predict-btn').onclick = async () => {
  if (!state.file) return;
  const btn = $('predict-btn');
  btn.disabled = true;
  btn.textContent = '识别中…';
  $('predict-result').classList.remove('hidden');
  $('predict-error').classList.add('hidden');
  const form = new FormData();
  form.append('file', state.file);
  form.append('model', state.selected);
  try {
    const resp = await fetch('/api/predict', { method: 'POST', body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '识别失败');
    const zh = data.labels_cn;
    $('predict-label').textContent = `${data.label_cn} (${data.label})`;
    $('predict-conf').textContent = `最高得分 ${(Math.max(...data.scores_list) * 100).toFixed(2)}% · ${data.model_name} · 六类概率和 ${data.sum_scores.toFixed(4)}`;
    const bars = data.classes.map((name, i) => {
      const val = data.scores_list[i];
      const top = name === data.label;
      return `<div class="score-row ${top ? 'top' : ''}"><span>${esc(zh[name] || name)}</span>
        <div class="score-track"><div class="score-fill" style="width:${(val * 100).toFixed(2)}%"></div></div>
        <span class="score-val">${(val * 100).toFixed(2)}%</span></div>`;
    }).join('');
    $('score-bars').innerHTML = bars;
  } catch (err) {
    $('predict-error').textContent = err.message;
    $('predict-error').classList.remove('hidden');
    $('score-bars').innerHTML = '';
    $('predict-label').textContent = '—';
    $('predict-conf').textContent = '';
  } finally {
    btn.disabled = false;
    btn.textContent = '开始识别';
  }
};

loadInfo().catch((err) => {
  $('case-grid').innerHTML = `<p class="error-text">无法读取统计结果：${esc(err.message)}</p>`;
});
