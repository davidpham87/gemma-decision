"""Generate self-contained Material Design 3 HTML Web Auditor for 3-dataset APO.

Reads results/apo_3ds/{thruvislies_covid19,crisismmd,shopify_product_catalogue}_audit_bundle.json
and emits docs/apo-3ds-auditor.html (plus optional artifact copy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = _ROOT / "results" / "apo_3ds"
OUT_HTML = _ROOT / "docs" / "apo-3ds-auditor.html"
DATASETS = ("thruvislies_covid19", "crisismmd", "shopify_product_catalogue")

_CSS = """
:root {
  color-scheme: dark;
  --bg: #111318; --surf: #191c20; --surf2: #1d2024; --surf3: #282a2f;
  --border: #44474f; --text: #e2e2e9; --muted: #b0b4be;
  --pri: #abc7ff; --pri-c: #294777; --on-pri-c: #d7e3ff;
  --ok: #81c995; --ok-c: #1b3d28; --bad: #f28b82; --bad-c: #5c1916;
  --warn: #fdd663; --warn-c: #423500; --purp: #c58af9; --purp-c: #3c2257;
  --info: #8ab4f8; --info-c: #1f3760;
  --sans: "Roboto", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "Roboto Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
[data-theme="light"] {
  color-scheme: light;
  --bg: #f6f7fb; --surf: #ffffff; --surf2: #eef1f7; --surf3: #e3e7f0;
  --border: #c6cbd6; --text: #1a1c20; --muted: #4b5262;
  --pri: #1a56b0; --pri-c: #d7e3ff; --on-pri-c: #0b305f;
  --ok: #137333; --ok-c: #e6f4ea; --bad: #c5221f; --bad-c: #fce8e6;
  --warn: #8d6700; --warn-c: #fef7e0; --purp: #6a21b3; --purp-c: #f3e8fd;
  --info: #1967d2; --info-c: #e8f0fe;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.45; }
.shell { max-width: 1400px; margin: 0 auto; padding: 16px 20px 48px; }
header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
  padding: 14px 18px; background: var(--surf); border: 1px solid var(--border); border-radius: 16px; margin-bottom: 14px; }
h1 { margin: 0; font-size: 1.2rem; font-weight: 600; }
.sub { color: var(--muted); font-size: 0.82rem; margin-top: 2px; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.btn { border: 1px solid var(--border); background: var(--surf2); color: var(--text);
  padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 0.82rem; font-weight: 500; }
.btn:hover { background: var(--surf3); }
.btn.active { background: var(--pri-c); color: var(--on-pri-c); border-color: var(--pri); }
.btn:disabled { opacity: 0.45; cursor: default; }
.card { background: var(--surf); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; margin-bottom: 14px; }
.card-h { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.card-h h2 { margin: 0; font-size: 1rem; font-weight: 600; }
.grid-kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.kpi { background: var(--surf2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.kpi .lbl { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi .val { font-family: var(--mono); font-size: 0.98rem; font-weight: 600; margin-top: 3px; }
.kpi .delta { font-family: var(--mono); font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
.badge { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px;
  font-size: 0.73rem; font-family: var(--mono); background: var(--surf3); color: var(--text); border: 1px solid var(--border); }
.b-ok { background: var(--ok-c); color: var(--ok); border-color: var(--ok); }
.b-bad { background: var(--bad-c); color: var(--bad); border-color: var(--bad); }
.b-warn { background: var(--warn-c); color: var(--warn); border-color: var(--warn); }
.b-info { background: var(--info-c); color: var(--info); border-color: var(--info); }
.b-purp { background: var(--purp-c); color: var(--purp); border-color: var(--purp); }
.mono { font-family: var(--mono); }
.two { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr); gap: 14px; }
.two > * { min-width: 0; }
@media (max-width: 1100px) { .two { grid-template-columns: 1fr; } }
.node-list { display: flex; flex-direction: column; gap: 8px; max-height: 620px; overflow: auto; padding-right: 4px; }
.node { background: var(--surf2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; cursor: pointer; }
.node.sel { border-color: var(--pri); background: var(--surf3); box-shadow: 0 0 0 1px var(--pri); }
.node-top { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: space-between; }
.node-q { margin: 5px 0 4px; font-weight: 500; font-size: 0.86rem; }
.node-f { font-family: var(--mono); font-size: 0.76rem; color: var(--info); background: var(--bg); padding: 4px 7px; border-radius: 6px; overflow-x: auto; }
.node-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 5px; font-size: 0.75rem; color: var(--muted); }
.q2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
.quad { background: var(--surf2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 0.79rem; }
.quad strong { display: block; margin-bottom: 3px; font-family: var(--mono); font-size: 0.74rem; color: var(--pri); }
table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.03em; background: var(--surf2); position: sticky; top: 0; }
tr.clickable { cursor: pointer; }
tr.clickable:hover, tr.sel { background: var(--surf3); }
.tbl-wrap { max-height: 320px; overflow: auto; border: 1px solid var(--border); border-radius: 10px; }
.spark-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 10px 0; }
.spark { background: var(--surf2); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }
.spark svg { width: 100%; height: 64px; display: block; }
.bar-row { display: grid; grid-template-columns: 205px 1fr 160px; gap: 8px; align-items: center; padding: 4px 0; border-bottom: 1px dashed var(--border); font-size: 0.78rem; }
.bar-row > :last-child { white-space: nowrap; }
.bar-track { position: relative; height: 16px; background: var(--surf2); border-radius: 4px; overflow: hidden; }
.bar-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--muted); opacity: 0.6; }
.bar-fill { position: absolute; top: 2px; bottom: 2px; border-radius: 3px; }
.bar-pos { background: var(--ok); left: 50%; }
.bar-neg { background: var(--bad); right: 50%; }
.cel-box { font-family: var(--mono); font-size: 0.8rem; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; overflow-x: auto; }
.scrubber { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.scrubber input[type=range] { flex: 1; min-width: 140px; }
details pre { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow: auto; max-height: 280px; font-family: var(--mono); font-size: 0.74rem; }
.sample-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
.trace-step { background: var(--surf2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; margin-bottom: 6px; font-size: 0.78rem; }
.small-muted { color: var(--muted); font-size: 0.76rem; }
.choice-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }
@media (max-width: 720px) { .choice-grid { grid-template-columns: 1fr; } }
.choice-pos, .choice-neg { border-radius: 7px; padding: 5px 8px; font-size: 0.76rem; line-height: 1.35; border: 1px solid var(--border); }
.choice-pos { background: var(--ok-c); border-color: var(--ok); color: var(--text); }
.choice-neg { background: var(--bad-c); border-color: var(--bad); color: var(--text); }
.choice-tag { font-family: var(--mono); font-weight: 700; font-size: 0.72rem; margin-right: 4px; }
"""

_JS = r"""
const DATA = __DATA_JSON__;
const DS_ORDER = Object.keys(DATA);
const S = { ds: DS_ORDER[0], iter: 0, node: null, filter: 'ALL', sampleIdx: 0, timer: null };

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, d=4) => (typeof v === 'number' && !Number.isNaN(v)) ? v.toFixed(d) : '—';
const bCls = s => ({TP:'b-ok',TN:'b-info',FP:'b-bad',FN:'b-warn',ACCEPT_POS:'b-ok',ACCEPT_NEG:'b-info',ABSTAIN_ESCALATE:'b-warn'}[s] || '');

function sparkSvg(vals, curIdx, color) {
  if (!vals.length) return '';
  const w = 320, h = 64, lo = Math.min(...vals), hi = Math.max(...vals), span = Math.max(hi - lo, 1e-6);
  const pts = vals.map((v, i) => [8 + (vals.length > 1 ? i / (vals.length - 1) : 0.5) * (w - 16), h - 8 - ((v - lo) / span) * (h - 16)]);
  const poly = pts.map(p => p.join(',')).join(' ');
  const [cx, cy] = pts[Math.min(curIdx, pts.length - 1)];
  return `<svg viewBox="0 0 ${w} ${h}" role="img"><polyline fill="none" stroke="${color}" stroke-width="2.2" points="${poly}"/>`
       + `<circle cx="${cx}" cy="${cy}" r="4" fill="${color}" stroke="var(--bg)" stroke-width="1.5"/></svg>`;
}

function selectDs(id) {
  stopPlay(); S.ds = id;
  const b = DATA[id];
  S.iter = b.iterations.length - 1;
  S.node = b.loo_audit[0]?.node_id || Object.keys(b.final_policy.judgments)[0];
  S.filter = 'ALL'; S.sampleIdx = 0; render();
}

function stopPlay() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }
function togglePlay() {
  if (S.timer) { stopPlay(); render(); return; }
  const n = DATA[S.ds].iterations.length;
  if (S.iter >= n - 1) S.iter = 0;
  S.timer = setInterval(() => {
    if (S.iter >= n - 1) { stopPlay(); render(); return; }
    S.iter++; render();
  }, 650);
  render();
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
}

function renderHeader(b) {
  const m = b.meta;
  return `<header>
    <div>
      <h1>APO 3-Dataset Policy &amp; Rubric Web Auditor</h1>
      <div class="sub">${esc(m.title)} · ${esc(m.domain)} · ${esc(m.embedding_model)} · License: <strong>${esc(m.license)}</strong> · Redacted: <strong>${m.redacted ? 'Yes' : 'No'}</strong></div>
    </div>
    <div class="tabs">
      ${DS_ORDER.map(id => `<button class="btn ${S.ds===id?'active':''}" onclick="selectDs('${id}')">${esc(DATA[id].meta.title)}</button>`).join('')}
      <button class="btn" onclick="toggleTheme()">Light / Dark</button>
    </div>
  </header>`;
}

function renderKpis(b) {
  const m = b.meta, t0 = b.iterations[0].metrics.test, tf = b.iterations[b.iterations.length - 1].metrics.test;
  const items = [
    ['Test ROC-AUC', fmt(tf.roc_auc, 4), `v0 ${fmt(t0.roc_auc, 4)} → ${(tf.roc_auc - t0.roc_auc >= 0 ? '+' : '')}${fmt(tf.roc_auc - t0.roc_auc, 4)}`],
    ['Test PR-AUC', fmt(tf.pr_auc, 4), `v0 ${fmt(t0.pr_auc, 4)} · pos ${fmt(m.pos_rate_test*100, 2)}%`],
    ['Test Log-Loss', fmt(tf.log_loss, 4), `v0 ${fmt(t0.log_loss, 4)} → ${(tf.log_loss - t0.log_loss >= 0 ? '+' : '')}${fmt(tf.log_loss - t0.log_loss, 4)}`],
    ['Test F1', fmt(tf.f1, 4), `P=${fmt(tf.precision, 3)} R=${fmt(tf.recall, 3)}`],
    ['Splits (tr/va/te)', `${m.n_train}/${m.n_val}/${m.n_test}`, `pos ${m.n_pos_train}/${m.n_pos_val}/${m.n_pos_test}`],
    ['Accepted / Cache', `${m.n_accepted_iters}/${m.n_iters || (b.iterations.length - 1)}`, `SoA hit ${fmt(b.cache_summary.hit_rate*100, 1)}%`],
    ['CEL C99 Parity', `${b.cel.verify_exact_diff} diff`, `Replay err ${m.replay_max_diff}`],
    ['Reviewer Ready', m.reviewer_ready ? 'PASS' : 'FAIL', `${m.elapsed_sec}s · ${b.final_policy.decisions.features.length} nodes`],
  ];
  return `<section class="card"><div class="grid-kpi">${items.map(([l,v,d]) =>
    `<div class="kpi"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div><div class="delta">${esc(d)}</div></div>`).join('')}</div></section>`;
}

function renderBaselines(b) {
  const bl = b.baselines || {};
  const mods = ['img', 'txt', 'mm', 'concat_768d'].filter(k => bl[k]);
  if (!mods.length) return '';
  const tf = b.iterations[b.iterations.length - 1].metrics.test;
  const rows = [];
  for (const mod of mods) {
    const lr = bl[mod].logreg, xg = bl[mod].xgboost;
    if (lr) rows.push([mod, `LogReg (α=${lr.alpha})`, lr.test, `${lr.fit_ms}ms`, '']);
    if (xg) rows.push([mod, `XGBoost (d=${xg.max_depth}, t=${xg.best_iter})`, xg.test, `${xg.fit_ms}ms`, '']);
  }
  rows.push(['APO DAG', `APO Policy (${b.meta.n_iters || b.iterations.length - 1} iters, ${b.final_policy.decisions.features.length} nodes)`, tf, `${b.meta.elapsed_sec}s`, 'sel']);
  return `<section class="card">
    <div class="card-h"><h2>0. Embedding Baselines (Logistic Regression &amp; XGBoost) vs. APO Policy</h2><span class="badge b-info">Identical locked test split</span></div>
    <div class="tbl-wrap"><table><thead><tr><th>Input</th><th>Model</th><th>Test AUC</th><th>PR-AUC</th><th>Log-Loss</th><th>F1 (P / R)</th><th>Fit</th></tr></thead><tbody>
      ${rows.map(([inp, nm, t, ms, cls]) => `<tr class="${cls}"><td class="mono">${esc(inp)}</td><td>${esc(nm)}</td><td class="mono">${fmt(t.roc_auc,4)}</td><td class="mono">${fmt(t.pr_auc,4)}</td><td class="mono">${fmt(t.log_loss,4)}</td><td class="mono">${fmt(t.f1,4)} (${fmt(t.precision,3)}/${fmt(t.recall,3)})</td><td class="mono">${esc(ms)}</td></tr>`).join('')}
    </tbody></table></div>
  </section>`;
}

function renderReplay(b) {
  const iters = b.iterations, rec = iters[S.iter], n = iters.length;
  const valLLs = iters.map(x => x.metrics.val.log_loss), teAUCs = iters.map(x => x.metrics.test.roc_auc);
  const diff = rec.diff || rec.attempted_diff;
  const added = Object.keys(diff?.judgments?.added || {}), mod = Object.keys(diff?.judgments?.modified || {});
  return `<section class="card">
    <div class="card-h">
      <h2>1. Policy Evolution Replay · iter ${rec.iteration} (${esc(rec.op)} → <span class="mono">${esc(rec.target)}</span>)</h2>
      <div>
        <span class="badge ${rec.accepted ? 'b-ok' : 'b-bad'}">${rec.accepted ? 'ACCEPTED' : 'REJECTED'}</span>
        ${rec.sample_orth !== undefined ? `<span class="badge b-info">orth=${fmt(rec.sample_orth, 3)} |corr|=${fmt(rec.res_corr, 3)}</span>` : ''}
        <span class="badge">preserved=${fmt(rec.stability_test.correct_preserved_rate*100, 2)}%</span>
      </div>
    </div>
    <div class="scrubber">
      <button class="btn" ${S.iter<=0?'disabled':''} onclick="stopPlay();S.iter--;render()">Prev</button>
      <button class="btn ${S.timer?'active':''}" onclick="togglePlay()">${S.timer?'Pause':'Play'}</button>
      <input type="range" min="0" max="${n-1}" value="${S.iter}" oninput="stopPlay();S.iter=+this.value;render()">
      <button class="btn" ${S.iter>=n-1?'disabled':''} onclick="stopPlay();S.iter++;render()">Next</button>
      <span class="badge mono">v${rec.version} · tau=${fmt(rec.tau, 4)} · ${fmt(rec.eval_ms, 1)}ms</span>
    </div>
    <div class="spark-row">
      <div class="spark"><div class="node-top"><span class="small-muted">Val Log-Loss (lower is better)</span><span class="mono">${fmt(valLLs[S.iter], 5)}</span></div>${sparkSvg(valLLs, S.iter, '#8ab4f8')}</div>
      <div class="spark"><div class="node-top"><span class="small-muted">Test ROC-AUC (higher is better)</span><span class="mono">${fmt(teAUCs[S.iter], 5)}</span></div>${sparkSvg(teAUCs, S.iter, '#81c995')}</div>
    </div>
    <div class="node-meta">
      <span class="badge b-ok">FP→TN: ${rec.flips_test.fp_to_tn}</span>
      <span class="badge b-info">FN→TP: ${rec.flips_test.fn_to_tp}</span>
      <span class="badge b-warn">TP→FN: ${rec.flips_test.tp_to_fn}</span>
      <span class="badge b-bad">TN→FP: ${rec.flips_test.tn_to_fp}</span>
      <span class="badge">Added: ${added.length ? esc(added.join(', ')) : 'none'}</span>
      <span class="badge">Modified: ${mod.length ? esc(mod.join(', ')) : 'none'}</span>
      <span class="badge">SoA hit/miss: ${rec.cache.hits}/${rec.cache.misses}</span>
    </div>
  </section>`;
}

function kindBadge(k) {
  if (k === 'rubric') return 'b-ok';
  if (k === 'positive_description') return 'b-warn';
  return 'b-purp';
}

function nodeFormula(nd) {
  if (nd.kind === 'positive_description') {
    const m = nd.modality || 'mm', t = nd.temperature ?? 0.05;
    return `softmax((x_${m}·v_pos - x_${m}·v_neg) / ${t})  [T=${t}, ch=${m}]`;
  }
  return nd.formula || nd.child_agg?.op || '—';
}

function renderChoices(nd) {
  if (nd.kind === 'positive_description' && (nd.pos?.length || nd.neg?.length)) {
    const posHtml = (nd.pos || []).map(p => `<div><span class="choice-tag" style="color:var(--ok)">+</span>${esc(p)}</div>`).join('');
    const negHtml = (nd.neg || []).map(n => `<div><span class="choice-tag" style="color:var(--bad)">−</span>${esc(n)}</div>`).join('');
    return `<div class="choice-grid"><div class="choice-pos">${posHtml}</div><div class="choice-neg">${negHtml}</div></div>`;
  }
  if (nd.pos_label || nd.neg_label) {
    return `<div class="node-meta">${nd.pos_label ? `<span class="badge b-ok">+ ${esc(nd.pos_label)}</span>` : ''}${nd.neg_label ? `<span class="badge b-bad">− ${esc(nd.neg_label)}</span>` : ''}</div>`;
  }
  return '';
}

function renderNodeDetail(b) {
  const nid = S.node, nd = b.final_policy.judgments[nid];
  if (!nd) return '';
  const diag = b.node_2x2.find(x => x.node_id === nid);
  const loo = b.loo_audit.find(x => x.node_id === nid);
  const fi = b.base_model.feature_ids.indexOf(nid);
  const coef = fi >= 0 ? b.base_model.coefficients[fi] : null;
  const med = fi >= 0 ? b.base_model.train_medians[fi] : null;
  const q = diag?.quadrants || {};
  return `<div class="card" style="margin:0">
    <div class="card-h">
      <h2 class="mono">${esc(nid)}</h2>
      <div>
        <span class="badge ${kindBadge(nd.kind)}">${esc(nd.kind)}</span>
        ${nd.modality ? `<span class="badge b-info">${esc(nd.modality)}</span>` : ''}
        ${nd.kind==='positive_description' ? `<span class="badge b-warn">T=${esc(nd.temperature ?? 0.05)}</span>` : ''}
        ${nd.group ? `<span class="badge">${esc(nd.group)}</span>` : ''}
      </div>
    </div>
    <div class="node-q">${esc(nd.question)}</div>
    <div class="small-muted">${esc(nd.semantic_label)}</div>
    ${renderChoices(nd)}
    <div class="node-f" style="margin-top:8px">Formula: ${esc(nodeFormula(nd))}</div>
    <div class="node-meta">
      ${nd.child_agg ? `<span class="badge">child_agg: ${esc(nd.child_agg.op)} ${esc(JSON.stringify(nd.child_agg.params||{}))}</span>` : ''}
      ${nd.chunk_agg ? `<span class="badge">chunk_agg: ${esc(nd.chunk_agg.op)}</span>` : ''}
      ${coef !== null ? `<span class="badge b-info">base coef=${fmt(coef, 4)} · train med=${fmt(med, 4)}</span>` : ''}
    </div>
    ${nd.children ? `<div class="node-meta" style="margin-top:6px"><span class="small-muted">Children:</span>${nd.children.map(c => `<button class="btn" style="padding:2px 8px;font-size:0.72rem" onclick="S.node='${c}';render()">${esc(c)}</button>`).join('')}</div>` : ''}
    ${nd.training_evidence ? `<div class="small-muted" style="margin-top:6px">Train evidence: kind=${esc(nd.training_evidence.error_kind)}, cluster=${nd.training_evidence.cluster_id}, n=${nd.training_evidence.n_cluster}, rows=${esc((nd.training_evidence.row_indices||[]).join(', '))}</div>` : ''}
    ${diag ? `<div style="margin-top:10px"><div class="small-muted"><strong>2×2 Node Diagnostics (train mid=${fmt(diag.train_mid,3)}, span95=${fmt(diag.train_span95,3)})</strong></div>
      <div class="q2x2">
        ${['pos_high_conf','pos_low_conf','neg_high_conf','neg_low_conf'].map(k => `<div class="quad"><strong>${k}</strong>n=${q[k].count} (${q[k].share_pct}%) · gold+=${fmt(q[k].gold_pos_rate*100,1)}% · FP=${q[k].fp} FN=${q[k].fn}</div>`).join('')}
      </div></div>` : ''}
    ${loo ? `<div style="margin-top:10px"><div class="small-muted"><strong>LOO Counterfactual Impact (Rank #${loo.rank})</strong></div>
      <div class="node-meta">
        <span class="badge">ΔTestLL: ${fmt(loo.delta_test_log_loss, 5)}</span>
        <span class="badge">ΔAUC: ${fmt(loo.delta_test_roc_auc, 5)}</span>
        <span class="badge">ΔF1: ${fmt(loo.delta_test_f1, 4)}</span>
        <span class="badge b-ok">Rescued: ${loo.rescued}</span>
        <span class="badge b-bad">Hurt: ${loo.hurt}</span>
      </div>
      ${loo.counterfactual_examples.length ? `<div class="tbl-wrap" style="margin-top:6px"><table><thead><tr><th>Row</th><th>y</th><th>p(with)</th><th>p(w/o)</th><th>Impact</th></tr></thead><tbody>
        ${loo.counterfactual_examples.map(e => `<tr><td class="mono">${e.row_idx}</td><td>${e.y_true}</td><td class="mono">${fmt(e.p_with,4)}</td><td class="mono">${fmt(e.p_without,4)}</td><td><span class="badge ${e.rescued?'b-ok':'b-bad'}">${e.rescued?'rescued':'hurt'}</span></td></tr>`).join('')}
      </tbody></table></div>` : '<div class="small-muted">No counterfactual test flips.</div>'}
    </div>` : ''}
  </div>`;
}

function renderPolicyAndNodes(b) {
  const rank = k => k === 'rubric' ? 0 : (k === 'positive_description' ? 1 : 2);
  const entries = Object.entries(b.final_policy.judgments).sort(([a,va],[c,vc]) => rank(va.kind) - rank(vc.kind) || a.localeCompare(c));
  const nRub = entries.filter(([,v]) => v.kind === 'rubric').length;
  const nPd = entries.filter(([,v]) => v.kind === 'positive_description').length;
  const nCh = entries.length - nRub - nPd;
  return `<section class="card">
    <div class="card-h">
      <h2>2. Policies, Nested Rubrics &amp; How Every Node Is Computed</h2>
      <span class="badge">${entries.length} nodes (${nRub} rubrics · ${nPd} positive_description · ${nCh} contrastive_head)</span>
    </div>
    <div class="two">
      <div class="node-list">${entries.map(([id, nd]) => `<div class="node ${S.node===id?'sel':''}" onclick="S.node='${id}';render()">
        <div class="node-top">
          <span class="mono"><strong>${esc(id)}</strong></span>
          <div><span class="badge ${kindBadge(nd.kind)}">${esc(nd.kind)}</span> ${nd.modality?`<span class="badge b-info">${esc(nd.modality)}</span>`:''} ${nd.kind==='positive_description'?`<span class="badge b-warn">T=${esc(nd.temperature??0.05)}</span>`:''} ${nd.child_agg?`<span class="badge">agg:${esc(nd.child_agg.op)}</span>`:''}</div>
        </div>
        <div class="node-q">${esc(nd.question)}</div>
        ${renderChoices(nd)}
        <div class="node-f" style="margin-top:5px">${esc(nodeFormula(nd))}</div>
      </div>`).join('')}</div>
      ${renderNodeDetail(b)}
    </div>
  </section>`;
}

function renderCelAndLoo(b) {
  const cel = b.cel, modes = Object.entries(cel.modes);
  return `<div class="two">
    <section class="card">
      <div class="card-h"><h2>3. Aggregate-Criteria CEL &amp; Decision Modes</h2><span class="badge b-ok">C99 0-diff verified</span></div>
      <div class="cel-box">${esc(cel.expression)}</div>
      <div class="small-muted" style="margin:6px 0 8px">Base stack formula: <span class="mono">${esc(b.base_model.fit_formula)}</span> + ${b.residual_trees.length} Newton residual tree(s)</div>
      <div class="tbl-wrap"><table><thead><tr><th>CEL Mode</th><th>op.* params</th><th>F1</th><th>P</th><th>R</th><th>Acc</th></tr></thead><tbody>
        ${modes.map(([k,v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${esc(JSON.stringify(v.op_params))}</td>
          <td class="mono">${fmt(v.test_metrics.f1,4)}</td><td class="mono">${fmt(v.test_metrics.precision,3)}</td>
          <td class="mono">${fmt(v.test_metrics.recall,3)}</td><td class="mono">${fmt(v.test_metrics.accuracy,3)}</td></tr>`).join('')}
      </tbody></table></div>
      <details style="margin-top:10px"><summary class="btn" style="display:inline-block">Inspect Full Final Policy JSON</summary>
        <pre>${esc(JSON.stringify(b.final_policy, null, 2))}</pre></details>
    </section>
    <section class="card">
      <div class="card-h"><h2>4. LOO Node Importance Ranking</h2><span class="badge">${b.loo_audit.length} active nodes</span></div>
      <div class="tbl-wrap"><table><thead><tr><th>#</th><th>Node</th><th>ΔTestLL</th><th>ΔAUC</th><th>Flips (+R/-H)</th></tr></thead><tbody>
        ${b.loo_audit.map(r => `<tr class="clickable ${S.node===r.node_id?'sel':''}" onclick="S.node='${r.node_id}';render()">
          <td class="mono">${r.rank}</td><td class="mono">${esc(r.node_id)}</td>
          <td class="mono">${fmt(r.delta_test_log_loss,5)}</td><td class="mono">${fmt(r.delta_test_roc_auc,5)}</td>
          <td class="mono">${r.n_flips_test} (+${r.rescued}/-${r.hurt})</td></tr>`).join('')}
      </tbody></table></div>
    </section>
  </div>`;
}

function renderSampleAuditor(b) {
  const all = b.sample_explanations;
  const filtered = all.filter(s => S.filter === 'ALL' ? true : (S.filter === 'ABSTAIN' ? s.verdict === 'ABSTAIN_ESCALATE' : s.status === S.filter));
  if (S.sampleIdx >= filtered.length) S.sampleIdx = 0;
  const ex = filtered[S.sampleIdx];
  const maxAbs = ex ? Math.max(...ex.contributions.map(c => Math.abs(c.ablation_delta_logit)), 0.05) : 1;
  return `<section class="card">
    <div class="card-h">
      <h2>5. Per-Decision Question Contribution Auditor (Locked Test)</h2>
      <div class="tabs">
        ${['ALL','TP','TN','FP','FN','ABSTAIN'].map(f => `<button class="btn ${S.filter===f?'active':''}" onclick="S.filter='${f}';S.sampleIdx=0;render()">${f}</button>`).join('')}
      </div>
    </div>
    ${!ex ? '<div class="small-muted">No sampled rows in this slice.</div>' : `
    <div class="sample-head">
      <select class="btn" onchange="S.sampleIdx=+this.value;render()">
        ${filtered.map((s,i) => `<option value="${i}" ${i===S.sampleIdx?'selected':''}>Row ${s.row_idx} · ${s.status} · p=${fmt(s.prob,3)} · ${s.verdict}</option>`).join('')}
      </select>
      <span class="badge ${bCls(ex.status)}">${ex.status} (y=${ex.y_true}, pred=${ex.pred})</span>
      <span class="badge ${bCls(ex.verdict)}">${ex.verdict}</span>
      <span class="badge mono">p=${fmt(ex.prob,4)} | logit=${fmt(ex.logit,3)} | tau=${fmt(ex.tau,3)} | conf=${fmt(ex.margin_conf,3)}</span>
      <span class="badge">${esc(ex.meta)}</span>
    </div>
    <div class="small-muted" style="margin-bottom:8px">Bars show <strong>fixed-model train-median ablation Δlogit</strong> (green = pushed toward ${esc(b.meta.pos_name)}, red = pushed toward ${esc(b.meta.neg_name)}). Base intercept = <span class="mono">${fmt(ex.base_intercept,4)}</span>.</div>
    <div style="margin-bottom:12px">
      ${ex.contributions.slice(0, 10).map(c => {
        const w = Math.min(48, Math.abs(c.ablation_delta_logit) / maxAbs * 48);
        const pos = c.ablation_delta_logit >= 0;
        return `<div class="bar-row">
          <div class="mono" title="${esc(c.question)}">${esc(c.node_id)}<div class="small-muted">${esc(c.modality)} · s=${fmt(c.score,3)} (med ${fmt(c.train_median,3)})</div></div>
          <div class="bar-track"><div class="bar-mid"></div><div class="bar-fill ${pos?'bar-pos':'bar-neg'}" style="width:${w}%"></div></div>
          <div class="mono" style="text-align:right;color:${pos?'var(--ok)':'var(--bad)'}">${pos?'+':''}${fmt(c.ablation_delta_logit,3)} (${pos?'+':''}${fmt(c.ablation_delta_prob,3)} p)</div>
        </div>`;
      }).join('')}
    </div>
    <div class="two">
      <div>
        <div class="small-muted" style="margin-bottom:6px"><strong>CEL Aggregate-Criteria Clause Trace</strong></div>
        ${ex.cel_trace.map(c => `<div class="trace-step"><span class="badge ${c.fired?'b-ok':'b-bad'}">${c.fired?'TRUE':'FALSE'}</span> <span class="mono">${esc(c.feature)} (${fmt(c.score,4)}) >= op.${esc(c.param)} (${fmt(c.threshold,4)})</span> <span class="small-muted">[${esc(c.role)}]</span></div>`).join('')}
      </div>
      <div>
        <div class="small-muted" style="margin-bottom:6px"><strong>Residual Decision Tree Path(s)</strong></div>
        ${ex.tree_traces.length ? ex.tree_traces.map(t => `<div class="trace-step"><strong>Step ${t.step} → Leaf #${t.leaf_id} (Δlogit ${t.logit_delta>=0?'+':''}${fmt(t.logit_delta,4)})</strong><div class="mono small-muted">${t.path.map(p => `${esc(p.feature)}=${fmt(p.score,3)} ${p.direction} ${fmt(p.threshold,3)}`).join(' → ')}</div></div>`).join('') : '<div class="small-muted">No Newton residual tree steps accepted on val.</div>'}
      </div>
    </div>
    <div class="tbl-wrap" style="margin-top:10px"><table><thead><tr><th>Question Asked</th><th>Node</th><th>Score</th><th>Train Med</th><th>Lin Δlogit</th><th>Abl Δlogit</th></tr></thead><tbody>
      ${ex.contributions.map(c => `<tr><td>${esc(c.question)}</td><td class="mono">${esc(c.node_id)}</td><td class="mono">${fmt(c.score,4)}</td><td class="mono">${fmt(c.train_median,4)}</td><td class="mono">${c.linear_logit_contrib>=0?'+':''}${fmt(c.linear_logit_contrib,4)}</td><td class="mono">${c.ablation_delta_logit>=0?'+':''}${fmt(c.ablation_delta_logit,4)}</td></tr>`).join('')}
    </tbody></table></div>
    `}
  </section>`;
}

function render() {
  const b = DATA[S.ds];
  document.getElementById('app').innerHTML = renderHeader(b) + renderKpis(b) + renderBaselines(b) + renderReplay(b) + renderPolicyAndNodes(b) + renderCelAndLoo(b) + renderSampleAuditor(b);
}
selectDs(DS_ORDER[0]);
"""


def build_html() -> str:
    """Bundle all 3 dataset audit JSONs into a self-contained HTML auditor."""
    payload = {}
    for ds in DATASETS:
        p = BUNDLE_DIR / f"{ds}_audit_bundle.json"
        if p.exists():
            payload[ds] = json.loads(p.read_text())
    if not payload:
        raise FileNotFoundError(f"No audit bundles found under {BUNDLE_DIR}")
    data_js = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    script = _JS.replace("__DATA_JSON__", data_js)
    return (
        "<!DOCTYPE html>\n<html lang='en' data-theme='dark'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<link rel='icon' type='image/svg+xml' href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='13' fill='%23111318' stroke='%238ab4f8' stroke-width='2.5'/%3E%3Ccircle cx='16' cy='16' r='5' fill='%2381c995'/%3E%3C/svg%3E\">"
        "<title>APO 3-Dataset Policy &amp; Rubric Web Auditor</title>"
        f"<style>{_CSS}</style></head><body><div class='shell' id='app'></div>"
        f"<script>{script}</script></body></html>\n"
    )


def main() -> None:
    html = build_html()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html)
    print(f"Wrote {OUT_HTML} ({len(html):,} bytes)")
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html)
        print(f"Copied to {dest} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
