/* GHOST-LATTICE // deck application
   Real Numerai data only. Every panel renders from an API payload; nothing
   is simulated, and the browser never sees the Numerai secret key. */

import { createDeck } from './scene.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const G = window.gsap;

const state = {
  config: null,
  overview: null,
  model: null,
  rounds: null,
  scores: null,
  ortho: null,
  lb: null,
  preds: null,
  submissions: null,
  canonPrint: null,
  section: 'core',
  round: null,
  selectedRound: null,
  modelKey: 'starlabxai',
  file: null,
  predQuery: '',
  predSort: 'desc',
  deck: null,
  timers: [],
};

const SECTIONS = {
  core: { idx: '01', label: 'Core', title: 'Core Lattice' },
  rounds: { idx: '02', label: 'Rounds', title: 'Round Ledger' },
  predictions: { idx: '03', label: 'Predictions', title: 'Signal Matrix' },
  scores: { idx: '04', label: 'Scores', title: 'Score Canon' },
  orthogonality: { idx: '05', label: 'Orthogonality', title: 'Orthogonality' },
  account: { idx: '06', label: 'Account', title: 'Account' },
  uplink: { idx: '07', label: 'Uplink', title: 'Uplink' },
};

/* ------------------------------------------------------------------ format */
const num = (v) => (v === null || v === undefined || v === '' ? null : Number(v));
const fmt = (v, d = 4) => {
  const n = num(v);
  if (n === null || Number.isNaN(n)) return '--';
  return (n >= 0 ? '+' : '') + n.toFixed(d);
};
const plain = (v, d = 2) => {
  const n = num(v);
  return n === null || Number.isNaN(n) ? '--' : n.toFixed(d);
};
const pct = (v, d = 2) => {
  const n = num(v);
  return n === null || Number.isNaN(n) ? '--' : (n * 100).toFixed(d) + '%';
};
const nmr = (v) => {
  const n = num(v);
  return n === null ? '--' : n.toFixed(n >= 100 ? 1 : 3);
};
const when = (v, withTime = true) => {
  if (!v) return '--';
  const d = new Date(v);
  if (Number.isNaN(d.getTime())) return String(v);
  const s = d.toISOString().replace('T', ' ').slice(0, withTime ? 16 : 10);
  return s + ' UTC';
};
const esc = (v) => String(v ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const cls = (v) => (num(v) === null ? 'dim' : num(v) >= 0 ? 'pos' : 'neg');
const tag = (text, tone = '') => `<span class="tag ${tone}">${esc(text)}</span>`;

function statusTone(status) {
  return ({ open: 'acid', staking_closed: 'ember', scoring: 'violet', resolved: '' }[status] || '');
}

/* ------------------------------------------------------------------ models */
const DEFAULT_MODELS = [
  { key: 'starlabxai', name: 'starlabxai', architecture: 'phantom-ridge-readout' },
  { key: 'phantom', name: 'phantom', architecture: 'complex-tree CP28 readout (projection off)' },
];

function modelSpecs() {
  const list = state.config?.models;
  return Array.isArray(list) && list.length ? list : DEFAULT_MODELS;
}

function modelLabel(key) {
  return (modelSpecs().find((m) => m.key === key) || {}).name || key;
}

function latestScoredRound(all, key) {
  for (const r of all || []) {
    const s = (r.scores_by_model || {})[key] || {};
    if (Object.keys(s).length) return r;
  }
  return null;
}

// One row per model slot for a round, using /api/rounds data so the table still
// works when the detailed score endpoint is slow or unavailable.
function roundModelRows(round, all, apiModels) {
  if (apiModels && apiModels.length) {
    return apiModels.map((m) => {
      const find = (name) => (m.scores || []).find((s) => s.field === name);
      return {
        key: m.key, name: m.name, architecture: m.architecture,
        file: m.file, submitted: m.submitted,
        meta: find('corr_w_meta_model'), cwbm: find('cwbm'),
        mmc: find('canon_neutral_mmc') || find('neutral_mmc'),
      };
    });
  }
  return modelSpecs().map((spec) => {
    const file = (round?.submissions || {})[spec.key]
      || (spec.key === 'starlabxai' ? round?.submission : null);
    const sc = (round?.scores_by_model || {})[spec.key] || {};
    return {
      key: spec.key, name: spec.name, architecture: spec.architecture,
      file, submitted: Boolean(file),
      meta: sc.corr_w_meta_model, cwbm: sc.cwbm,
      mmc: sc.canon_neutral_mmc || sc.neutral_mmc,
    };
  });
}

function modelsTableHtml(rows) {
  const body = rows.map((m) => `<tr class="${m.key === state.modelKey ? 'ours' : ''}">
    <td>${esc(m.name)}</td>
    <td class="dim">${esc(m.file?.filename || (m.submitted ? 'submitted' : 'not uploaded'))}</td>
    <td class="${cls(m.meta?.value)}">${fmt(m.meta?.value, 4)}</td>
    <td class="${cls(m.cwbm?.value)}">${fmt(m.cwbm?.value, 4)}</td>
    <td class="${cls(m.mmc?.value)}">${fmt(m.mmc?.value, 4)}</td></tr>`).join('');
  return `<div class="scroll"><table class="tbl"><thead><tr>
    <th>model</th><th>file</th><th>meta corr</th><th>cwbm</th><th>mmc</th></tr></thead>
    <tbody>${body || '<tr><td colspan="5" class="dim">no model data</td></tr>'}</tbody></table></div>`;
}

/* ------------------------------------------------------------------ charts */
function prepCanvas(canvas, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth || canvas.parentElement.clientWidth || 360;
  const h = cssHeight || Number(canvas.dataset.h) || 150;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function grid(ctx, w, h, padL, padR, padT, padB, rows = 4) {
  ctx.strokeStyle = 'rgba(120,160,200,0.09)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= rows; i++) {
    const y = padT + ((h - padT - padB) * i) / rows;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  }
}

function lineChart(canvas, series, opts = {}) {
  const h = opts.height || 150;
  const { ctx, w } = prepCanvas(canvas, h);
  const padL = 38, padR = 8, padT = 10, padB = 20;
  grid(ctx, w, h, padL, padR, padT, padB);
  const vals = series.flatMap((s) => s.values.map(num)).filter((v) => v !== null);
  if (!vals.length) return;
  let lo = Math.min(...vals, 0), hi = Math.max(...vals, 0);
  if (hi - lo < 1e-9) { hi += 1e-4; lo -= 1e-4; }
  const span = hi - lo;
  const n = Math.max(...series.map((s) => s.values.length));
  const X = (i) => padL + (w - padL - padR) * (n <= 1 ? 0.5 : i / (n - 1));
  const Y = (v) => padT + (h - padT - padB) * (1 - (v - lo) / span);

  ctx.font = '8px ui-monospace, monospace';
  ctx.fillStyle = 'rgba(116,135,158,0.9)';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = lo + (span * i) / 4;
    ctx.fillText(v.toFixed(3), padL - 6, Y(v) + 3);
  }

  if (lo < 0 && hi > 0) {
    ctx.strokeStyle = 'rgba(120,160,200,0.4)';
    ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(padL, Y(0)); ctx.lineTo(w - padR, Y(0)); ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.4;
    ctx.shadowColor = s.color;
    ctx.shadowBlur = s.glow === false ? 0 : 8;
    ctx.beginPath();
    let started = false;
    s.values.forEach((raw, i) => {
      const v = num(raw);
      if (v === null) return;
      if (!started) { ctx.moveTo(X(i), Y(v)); started = true; } else ctx.lineTo(X(i), Y(v));
    });
    ctx.stroke();
    ctx.shadowBlur = 0;
    if (s.dots) {
      ctx.fillStyle = s.color;
      s.values.forEach((raw, i) => {
        const v = num(raw);
        if (v === null) return;
        ctx.beginPath(); ctx.arc(X(i), Y(v), 1.5, 0, Math.PI * 2); ctx.fill();
      });
    }
  }

  if (opts.labels && opts.labels.length) {
    ctx.fillStyle = 'rgba(116,135,158,0.75)';
    ctx.font = '8px ui-monospace, monospace';
    ctx.textAlign = 'center';
    const step = Math.max(1, Math.ceil(opts.labels.length / 6));
    opts.labels.forEach((lab, i) => {
      if (i % step) return;
      ctx.fillText(String(lab).slice(0, 10), X(i), h - 5);
    });
  }
}

function barChart(canvas, items, opts = {}) {
  const h = opts.height || 150;
  const { ctx, w } = prepCanvas(canvas, h);
  const padL = opts.padL || 6, padR = 6, padT = 8, padB = opts.labels ? 34 : 8;
  if (!items.length) return;
  grid(ctx, w, h, padL, padR, padT, padB, 3);
  const values = items.map((i) => Math.abs(i.value));
  const max = Math.max(...values, 1e-9);
  const bw = (w - padL - padR) / items.length;
  items.forEach((item, i) => {
    const bh = (h - padT - padB) * (Math.abs(item.value) / max);
    const x = padL + i * bw + Math.max(1, bw * 0.16);
    const width = Math.max(1, bw * 0.68);
    const positive = item.value >= 0;
    const color = item.color || (positive ? '#39ffd0' : '#ff2d55');
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 7;
    const zero = padT + (h - padT - padB);
    ctx.fillRect(x, positive ? zero - bh : zero, width, bh);
    ctx.shadowBlur = 0;
    if (opts.labels) {
      ctx.save();
      ctx.translate(x + width / 2, h - padB + 6);
      ctx.rotate(-Math.PI / 3.2);
      ctx.fillStyle = 'rgba(116,135,158,0.8)';
      ctx.font = '7px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(String(item.label).replace('feature_', ''), 0, 0);
      ctx.restore();
    }
  });
  ctx.strokeStyle = 'rgba(120,160,200,0.35)';
  ctx.beginPath();
  ctx.moveTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
}

function histogram(canvas, bins) {
  const h = 120;
  const { ctx, w } = prepCanvas(canvas, h);
  if (!bins || !bins.length) return;
  const max = Math.max(...bins.map((b) => b.n), 1);
  const bw = w / bins.length;
  bins.forEach((b, i) => {
    const bh = (h - 16) * (b.n / max);
    const mid = (b.x0 + b.x1) / 2;
    const col = mid < 0.5 ? `rgba(155,123,255,${0.35 + 0.45 * (1 - mid)})`
      : `rgba(57,255,208,${0.35 + 0.45 * mid})`;
    ctx.fillStyle = col;
    ctx.fillRect(i * bw + 0.5, h - 12 - bh, Math.max(1, bw - 1), bh);
  });
  ctx.strokeStyle = 'rgba(120,160,200,0.3)';
  ctx.beginPath(); ctx.moveTo(0, h - 12); ctx.lineTo(w, h - 12); ctx.stroke();
  ctx.fillStyle = 'rgba(116,135,158,0.8)';
  ctx.font = '8px ui-monospace, monospace';
  ctx.textAlign = 'left'; ctx.fillText('0.0', 2, h - 2);
  ctx.textAlign = 'center'; ctx.fillText('0.5', w / 2, h - 2);
  ctx.textAlign = 'right'; ctx.fillText('1.0', w - 2, h - 2);
}

function percentileMeter(value, labelLeft = 'crowd-like', labelRight = 'orthogonal') {
  const v = Math.max(0, Math.min(1, num(value) ?? 0));
  const p = (v * 100).toFixed(1);
  return `<div class="meter">
    <div class="track"></div>
    <div class="mark" style="left:${p}%" data-v="${p}"></div>
    <div class="lab" style="left:0">${esc(labelLeft)}</div>
    <div class="lab" style="right:0">${esc(labelRight)}</div>
  </div>`;
}

function gaugeSvg(value, maxValue, color = '#39ffd0') {
  const v = Math.max(0, Math.min(1, Math.abs(num(value) ?? 0) / (maxValue || 1)));
  const r = 54, cx = 62, cy = 62;
  const a0 = Math.PI * 0.75, a1 = Math.PI * 2.25;
  const a = a0 + (a1 - a0) * v;
  const pt = (ang, rad) => [cx + Math.cos(ang) * rad, cy + Math.sin(ang) * rad];
  const [sx, sy] = pt(a0, r);
  const [ex, ey] = pt(a1, r);
  const [mx, my] = pt(a, r);
  const [ix, iy] = pt(a, r - 12);
  return `<div class="gauge">
    <svg viewBox="0 0 124 124" aria-hidden="true">
      <path d="M${sx} ${sy} A${r} ${r} 0 1 1 ${ex} ${ey}" fill="none"
        stroke="rgba(120,160,200,0.16)" stroke-width="2" stroke-linecap="round"/>
      <path d="M${sx} ${sy} A${r} ${r} 0 1 1 ${ex} ${ey}" fill="none"
        stroke="${color}" stroke-width="2" stroke-linecap="round"
        stroke-dasharray="${(a1 - a0) * r * v} 999" opacity="0.9"
        style="filter: drop-shadow(0 0 5px ${color})"/>
      <line x1="${cx}" y1="${cy}" x2="${mx}" y2="${my}" stroke="${color}" stroke-width="1.4"
        style="filter: drop-shadow(0 0 4px ${color})"/>
      <circle cx="${ix}" cy="${iy}" r="2.4" fill="${color}"/>
      <circle cx="${cx}" cy="${cy}" r="2" fill="rgba(223,230,240,0.6)"/>
    </svg>
  </div>`;
}

function countUp(el, to, decimals = 4) {
  if (!G || !el) return;
  const obj = { v: 0 };
  G.to(obj, {
    v: num(to) || 0, duration: 1, ease: 'power2.out',
    onUpdate: () => { el.textContent = (obj.v >= 0 ? '+' : '') + obj.v.toFixed(decimals); },
  });
}

/* ------------------------------------------------------------------ fetch */
async function getJSON(path, timeout = 90000) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeout);
  try {
    const res = await fetch(path, { cache: 'no-store', signal: ctrl.signal });
    const data = await res.json().catch(() => ({ error: 'invalid JSON' }));
    if (!res.ok) throw Object.assign(new Error(data.error || `http ${res.status}`), { data });
    return data;
  } finally {
    clearTimeout(t);
  }
}

async function postJSON(path, body, headers = {}) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({ error: 'invalid JSON' }));
  if (!res.ok) throw Object.assign(new Error(data.error || `http ${res.status}`), { data });
  return data;
}

/* ------------------------------------------------------------------ boot */
const boot = {
  el: $('#boot'),
  bar: $('#boot .bar span'),
  status: $('#boot .status'),
  step(n, text) {
    if (this.bar) this.bar.style.width = Math.round((n / 6) * 100) + '%';
    if (this.status) this.status.textContent = text;
  },
  done() {
    const el = this.el;
    if (!el) return;
    el.style.pointerEvents = 'none';
    const drop = () => el.remove();
    G.to(el, { opacity: 0, duration: 0.8, ease: 'power2.inOut', onComplete: drop });
    // GSAP owns requestAnimationFrame; if that throttles, never trap the user
    // behind the boot plate.
    setTimeout(drop, 1400);
  },
};

const CORE_LOAD = [
  ['config', '/api/config'],
  ['overview', '/api/overview'],
  ['model', '/api/model'],
  ['backtest', '/api/backtest'],
  ['rounds', '/api/rounds?limit=14'],
];
const REST_LOAD = [
  ['ortho', '/api/orthogonality'],
  ['valortho', '/api/validation-orthogonality'],
  ['lb', '/api/leaderboard?limit=300'],
  ['submissions', '/api/submissions'],
  ['canonPrint', '/api/canon-print'],
];
const LABELS = {
  config: 'handshake', overview: 'account uplink', model: 'lattice memory',
  backtest: 'tree backtest', rounds: 'round ledger', ortho: 'orthogonality scan',
  valortho: 'validation similarity',
  lb: 'peer constellation', submissions: 'signal archive',
};

async function loadGroup(list, offset = 0) {
  let done = 0;
  await Promise.all(list.map(async ([key, path]) => {
    try {
      state[key] = await getJSON(path, 60000);
    } catch (err) {
      state[key] = { error: err.message };
    }
    done += 1;
    boot.step(Math.min(6, offset + done), `${LABELS[key] || key} · ${state[key]?.error ? 'FAILED' : 'LOCKED'}`);
  }));
}

async function loadRest() {
  await loadGroup(REST_LOAD, 3);
  const files = state.submissions?.files || [];
  state.file = state.file || files[0]?.file || null;

  // Prefer the newest round that has actually printed a value; fall back to
  // the newest round with a submission so the panel still says "pending".
  const allRounds = state.rounds?.rounds || [];
  const candidates = allRounds
    .filter((r) => (r.submission || Object.values(r.submissions || {}).some(Boolean))
      && ['scoring', 'resolved'].includes(r.status))
    .map((r) => r.number);
  let fallback = null;
  for (const n of candidates.slice(0, 4)) {
    try {
      const d = await getJSON(`/api/scores?round=${n}&model=${encodeURIComponent(state.modelKey)}`, 90000);
      const has = (d.scores || []).some((s) => s.value != null);
      if (has) { state.scores = d; state.selectedRound = n; break; }
      fallback = fallback || d;
    } catch (err) {
      state.scores = state.scores || { error: err.message };
    }
  }
  if (!state.scores || state.scores.error) {
    const scored = allRounds.find((r) =>
      Object.values(r.scores_by_model || {}).some((s) => Object.keys(s || {}).length));
    if (scored) {
      try {
        state.scores = await getJSON(`/api/scores?round=${scored.number}&model=${encodeURIComponent(state.modelKey)}`, 90000);
        state.selectedRound = scored.number;
      } catch (err) {
        state.scores = state.scores?.error ? state.scores : { error: err.message, round: scored.number };
      }
    }
  }
  if (!state.scores && fallback) {
    state.scores = fallback;
    state.selectedRound = fallback.round;
  }

  if (state.file) {
    try {
      state.preds = await getJSON(`/api/predictions?file=${encodeURIComponent(state.file)}`, 120000);
    } catch (err) {
      state.preds = { error: err.message };
    }
  }
  boot.step(6, 'lattice online');
}



/* ------------------------------------------------------------------ HUD */
function renderHUD() {
  // A transient account failure must not blank the round the ledger already
  // knows about.
  const round = state.overview?.round;
  const roundNo = round?.round ?? state.rounds?.current ?? state.round;
  $('#chip-round').textContent = roundNo ?? '--';
  const auth = state.config?.authenticated;
  const led = $('#led-link');
  led.className = 'led ' + (auth ? 'on' : 'warn');
  $('#link-label').textContent = auth ? 'AUTHENTICATED' : 'PUBLIC READ';

  const r = (state.rounds?.rounds || []).find((x) => x.number === state.round);
  if (r) {
    $('#chip-phase').textContent = (r.status || '').replace('_', ' ');
    $('#ticker').innerHTML =
      `<b>ROUND ${r.number}</b> · ${esc(r.status)} · stake closes ${esc(when(r.close_staking_time))}` +
      ` · predictions close ${esc(when(r.close_time))} · resolves ${esc(when(r.resolve_time, false))}`;
  }
  tick();
  renderDeadline();
}

function tick() {
  const clock = $('#clock');
  if (clock) clock.textContent = new Date().toISOString().slice(11, 19) + ' UTC';
  const el = $('#chip-count');
  const round = state.overview?.round;
  if (el && round?.seconds_to_close != null) {
    const s = Math.max(0, round.seconds_to_close - (Date.now() - state.bootAt) / 1000);
    const d = Math.floor(s / 86400);
    const hh = String(Math.floor((s % 86400) / 3600)).padStart(2, '0');
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const ss = String(Math.floor(s % 60)).padStart(2, '0');
    el.textContent = s <= 0
      ? 'CLOSED'
      : d > 0 ? `${d}d ${hh}h`
      : s > 3600 ? `${hh}:${mm}:${ss}`
      : `${mm}:${ss}`;
  }
}

/* ------------------------------------------------------------ deadlines */
function closeTarget() {
  const rounds = state.rounds?.rounds || [];
  const r = rounds.find((x) => x.number === state.round) || rounds[0];
  if (!r?.close_time) return null;
  return { r, ms: new Date(r.close_time).getTime() - Date.now() };
}

function humanLeft(ms) {
  const totalH = Math.floor(ms / 3600000);
  const d = Math.floor(totalH / 24);
  if (d > 0) return `${d}d ${totalH % 24}h`;
  const h = Math.floor(ms / 3600000);
  if (h > 0) return `${h}h ${Math.floor((ms % 3600000) / 60000)}m`;
  return `${Math.max(1, Math.floor(ms / 60000))}m`;
}

function alertsEnabled() {
  return 'Notification' in window
    && Notification.permission === 'granted'
    && localStorage.getItem('gl-alerts') === '1';
}

async function toggleAlerts() {
  if (!('Notification' in window)) {
    toast('this browser has no notification API', true);
    return;
  }
  if (Notification.permission === 'denied') {
    toast('notifications are blocked in browser settings', true);
    return;
  }
  const permission = Notification.permission === 'granted'
    ? 'granted' : await Notification.requestPermission();
  const on = permission === 'granted' && !alertsEnabled();
  localStorage.setItem('gl-alerts', on ? '1' : '0');
  renderDeadline();
  toast(on ? 'deadline alerts armed for this browser' : 'deadline alerts off', !on && permission !== 'granted');
}

function maybeAlert() {
  const c = closeTarget();
  if (!c || c.r.status !== 'open' || c.ms <= 0 || !alertsEnabled()) return;
  for (const hours of [24, 6, 1]) {
    if (c.ms > hours * 3600000) continue;
    const key = `gl-alert:${c.r.number}:${hours}`;
    if (localStorage.getItem(key)) continue;
    localStorage.setItem(key, '1');
    try {
      new Notification(`Round ${c.r.number} closes in ${hours}h`, {
        body: 'Ghost-Lattice deck · open Uplink to submit predictions.',
        tag: key,
      });
    } catch { /* notification can fail silently */ }
    toast(`round ${c.r.number} closes in ${hours}h — submit in Uplink`, true);
  }
}

function renderDeadline() {
  const el = $('#deadline');
  if (!el) return;
  const c = closeTarget();
  if (!c) { el.classList.add('hidden'); return; }
  el.classList.remove('hidden');
  const { r, ms } = c;
  const open = r.status === 'open' && ms > 0;
  el.classList.toggle('closed', !open);
  el.classList.toggle('urgent', open && ms < 6 * 3600000);
  const text = $('#dl-text');
  if (open) {
    text.innerHTML = `<strong>ROUND ${r.number}</strong> closes in ${humanLeft(ms)}` +
      `<span class="dl-detail"> · submit before ${esc(when(r.close_time))}</span>`;
  } else {
    text.innerHTML = `<strong>ROUND ${r.number}</strong> submissions closed` +
      (r.resolve_time ? ` · resolves ${esc(when(r.resolve_time, false))}` : '');
  }
  const btn = $('#dl-notify');
  if (btn) btn.textContent = alertsEnabled() ? 'alerts on' : 'enable alerts';
}

function renderReadout() {
  const o = state.ortho || {};
  const meta = o.meta?.value;
  const bench = o.benchmark?.value;
  const example = o.example?.value;
  const mmc = state.scores?.scores?.find((s) => s.field === 'neutral_mmc' || s.field === 'canon_neutral_mmc');
  const cells = [
    ['META CORR', fmt(meta, 4), o.meta?.percentile != null ? `pct ${pct(o.meta.percentile, 1)}` : 'no print', 'acid'],
    ['CWBM', fmt(bench, 4), o.benchmark?.percentile != null ? `pct ${pct(o.benchmark.percentile, 1)}` : 'no print', 'violet'],
    ['MMC', mmc ? fmt(mmc.value, 4) : '--', mmc ? `day ${mmc.day}` : 'pending', ''],
    ['VS EXAMPLE', fmt(example, 4), 'round ' + (o.example?.round ?? '--'), ''],
    ['AVAILABLE NMR', nmr(state.overview?.account?.available_nmr), 'not staked', 'ember'],
  ];
  $('#readout').innerHTML = cells.map(([k, v, s, tone]) => `
    <div class="cell"><div class="k">${esc(k)}</div>
      <div class="v ${tone}">${esc(v)}</div><div class="s">${esc(s)}</div></div>`).join('');
}

/* ------------------------------------------------------------------ panel nav */
function mountRail() {
  $('#rail').innerHTML = Object.entries(SECTIONS).map(([key, s]) => `
    <button data-section="${key}" class="${key === state.section ? 'active' : ''}">
      <span class="idx">${s.idx}</span><span class="lbl">${s.label}</span>
      <span class="dot"></span>
    </button>`).join('');
  $$('#rail button').forEach((btn) => {
    btn.addEventListener('click', () => openSection(btn.dataset.section));
  });
}

function openSection(key, opts = {}) {
  if (!SECTIONS[key]) key = 'core';
  // Any panel change stops a live score poll; the Scores mount restarts it.
  if (state.scoreTimer) {
    clearInterval(state.scoreTimer);
    state.scoreTimer = null;
  }
  state.section = key;
  if (window.location.hash.slice(1) !== key) {
    history.replaceState(null, '', '#' + key);
  }
  $$('#rail button').forEach((b) => b.classList.toggle('active', b.dataset.section === key));
  const spec = SECTIONS[key];
  $('#c-eyebrow').textContent = `SECTOR ${spec.idx} // NUMERAI`;
  $('#c-title').textContent = spec.title;
  $('#console').classList.remove('hidden');

  const render = RENDERERS[key];
  const out = render ? render(opts) : { html: '<div class="lede">no panel</div>' };
  $('#c-body').innerHTML = out.html;
  out.mount?.();

  if (G) {
    G.from('#c-body > *', {
      y: 14, opacity: 0, duration: 0.55, stagger: 0.035,
      ease: 'power2.out', clearProps: 'all',
    });
  }
  if (key === 'predictions' && state.preds?.scatter) {
    state.deck?.setPredictions(state.preds);
  }
  if (key === 'rounds' && state.selectedRound != null) {
    state.deck?.selectRound(state.selectedRound);
  }
  state.deck?.focus(key);
  $('#c-body').scrollTop = 0;
}

/* ------------------------------------------------------------------ core */
const RENDERERS = {
  core() {
    const bt = state.backtest || {};
    const btTree = bt.tree || {};
    const btBase = bt.baselines || [];
    const btBest = btBase[0] || {};
    const btStar = btBase.find((b) => b.key && b.key[0] === 'starlabxai') || {};
    const btPos = (t) => (t.folds ? `${Math.round((t.pos || 0) * t.folds)}/${t.folds} folds > 0` : 'folds > 0');
    const round = state.rounds?.rounds?.find((r) => r.number === state.round)
      || state.rounds?.rounds?.[0] || {};
    const files = state.submissions?.files || [];
    const currentFile = files.find((f) => String(f.round) === String(state.round)) || files[0];
    const meta = state.ortho || {};
    const allRounds = state.rounds?.rounds || [];
    const slotRows = roundModelRows(round, allRounds);
    const scoredRound = allRounds.find((r) =>
      Object.values(r.scores_by_model || {}).some((s) => Object.keys(s || {}).length)) || round;
    const scoredRows = roundModelRows(scoredRound, allRounds);

    const phase = round.status || '--';
    const html = `
      <div class="block">
        <div class="stat-grid" style="grid-template-columns:1.3fr 1fr">
          <div class="stat">
            <div class="k">active round</div>
            <div class="v" style="font-size:34px">${round.number ?? '--'}</div>
            <div class="s">${tag(phase, statusTone(phase))}</div>
          </div>
          <div class="stat ${meta.meta?.value != null ? 'acid' : ''}">
            <div class="k">meta-model corr</div>
            <div class="v">${fmt(meta.meta?.value, 4)}</div>
            <div class="s">${meta.meta?.percentile != null ? pct(meta.meta.percentile, 1) + ' percentile' : (state.ortho ? 'awaiting print' : 'scanning orthogonality…')}</div>
          </div>
        </div>
        ${round.number ? roundTimeline(round) : ''}
        <div class="kv">
          <div class="k">predictions close</div><div class="v">${when(round.close_time)}</div>
          <div class="k">stake closes</div><div class="v">${when(round.close_staking_time)}</div>
          <div class="k">scores begin</div><div class="v">${when(round.score_time)}</div>
          <div class="k">resolves</div><div class="v">${when(round.resolve_time)}</div>
        </div>
      </div>

      <div class="block">
        <h3>model slots <em>round ${round.number ?? '--'} submission + latest score</em></h3>
        <div class="scroll" style="margin-bottom:8px">
          <table class="tbl"><thead><tr><th>model</th><th>file</th><th>latest meta</th><th>cwbm</th></tr></thead>
          <tbody>${slotRows.map((row) => {
            const latest = latestScoredRound(allRounds, row.key);
            const sc = (latest?.scores_by_model || {})[row.key] || {};
            return `<tr>
              <td>${esc(row.name)}<div class="dim" style="font-size:7px">${esc(row.architecture || '')}</div></td>
              <td class="dim">${esc(row.file?.filename || 'not uploaded')}</td>
              <td class="${cls(sc.corr_w_meta_model?.value)}">${latest ? fmt(sc.corr_w_meta_model?.value, 4) : '--'}<div class="dim" style="font-size:7px">${latest ? 'r' + latest.number : 'no print'}</div></td>
              <td class="${cls(sc.cwbm?.value)}">${latest ? fmt(sc.cwbm?.value, 4) : '--'}</td></tr>`;
          }).join('')}</tbody></table>
        </div>
        <div class="btn-row">
          ${modelSpecs().map((m) => `<button class="btn ghost" data-model-key="${esc(m.key)}">${esc(m.name)} scores →</button>`).join('')}
        </div>
        <div class="hint">Each slot submits its own file. Latest score = newest round with a Numerai print.</div>
      </div>

      <div class="block">
        <h3>submitted signal <em>${esc(currentFile?.file || 'none')}</em></h3>
        ${!state.submissions ? '<div class="hint">reading signal archive…</div>' : currentFile ? `<div class="stat-grid">
          <div class="stat"><div class="k">rows</div><div class="v">${currentFile.rows}</div><div class="s">unique tickers</div></div>
          <div class="stat"><div class="k">signal std</div><div class="v">${plain(currentFile.meta?.checks?.signal_std, 4)}</div><div class="s">ranked 0…1</div></div>
          <div class="stat"><div class="k">vs example</div><div class="v ${cls(currentFile.meta?.checks?.signal_correlation_to_example)}">${fmt(currentFile.meta?.checks?.signal_correlation_to_example, 4)}</div><div class="s">spearman</div></div>
          <div class="stat"><div class="k">readout</div><div class="v">${currentFile.meta?.readout_rows ?? '--'}</div><div class="s">rows · ${currentFile.meta?.readout_eras ?? '--'} eras</div></div>
        </div>
        <div class="kv">
          <div class="k">submission id</div><div class="v" style="font-size:9px">${esc(currentFile.meta?.submission_id || 'not uploaded')}</div>
          <div class="k">live era</div><div class="v">${esc(currentFile.meta?.live_era || '--')}</div>
          <div class="k">alpha</div><div class="v">${currentFile.meta?.alpha ?? '--'}</div>
        </div>` : '<div class="lede">No exported CSV on disk.</div>'}
      </div>

      <div class="block">
        <h3>gap-17 walk-forward backtest <em>${esc(bt.source || 'numerai_v6_complex_tree_test.json')}</em></h3>
        <div class="chart-box"><canvas class="chart" data-h="160" id="core-era"></canvas></div>
        <div class="legend"><span><i style="background:#39ffd0"></i>phantom tree (${esc(btTree.key?.[0] || '--')})</span>
          <span><i style="background:#9b7bff"></i>starlabxai ridge</span>
          <span><i style="background:#ffb347"></i>old phantom ridge (live config)</span></div>
        <div class="stat-grid" style="margin-top:10px">
          <div class="stat"><div class="k">phantom tree</div><div class="v ${cls(btTree.corr)}">${fmt(btTree.corr, 4)}</div><div class="s">mean corr · ${btPos(btTree)}</div></div>
          <div class="stat"><div class="k">sharpe</div><div class="v ${cls(btTree.sharpe)}">${fmt(btTree.sharpe, 2)}</div><div class="s">tree · ${btTree.folds ?? '--'} folds</div></div>
          <div class="stat"><div class="k">best ridge</div><div class="v ${cls(btBest.corr)}">${fmt(btBest.corr, 4)}</div><div class="s">alpha ${esc(btBest.key?.[2] ?? '--')} · cap ${esc(btBest.key?.[1] ?? '--')}</div></div>
          <div class="stat"><div class="k">starlabxai ridge</div><div class="v ${cls(btStar.corr)}">${fmt(btStar.corr, 4)}</div><div class="s">mean corr · ${btPos(btStar)}</div></div>
        </div>
        <div class="hint">${esc(bt.setup?.n_folds ?? '--')} test blocks of 4 eras
          (${esc((bt.setup?.test_span || []).join(' .. ') || '--')}) with a ${esc(bt.setup?.gap ?? '--')}-era label gap,
          ${esc(bt.setup?.features || 'CP28 observables, projection OFF')}, target_jupiter_60.
          This is a backtest, not live scores. Live slot scores are in the block above.</div>
      </div>

      <div class="block">
        <h3>what is actually scored <em>round ${scoredRound?.number ?? '--'}</em></h3>
        <div class="scroll" style="margin-bottom:8px">
          <table class="tbl"><thead><tr><th>model</th><th>meta corr</th><th>cwbm</th><th>mmc</th></tr></thead>
          <tbody>${scoredRows.map((row) => {
            const sc = { corr_w_meta_model: row.meta, cwbm: row.cwbm, canon_neutral_mmc: row.mmc };
            return `<tr>
              <td>${esc(row.name)}</td>
              <td class="${cls(sc.corr_w_meta_model?.value)}">${fmt(sc.corr_w_meta_model?.value, 6)}</td>
              <td class="${cls(sc.cwbm?.value)}">${fmt(sc.cwbm?.value, 6)}</td>
              <td class="${cls(sc.canon_neutral_mmc?.value)}">${sc.canon_neutral_mmc ? fmt(sc.canon_neutral_mmc.value, 6) : '--'}</td></tr>`;
          }).join('')}</tbody></table>
        </div>
        <div class="hint">Only NCORR and NMMC pay. corr_w_meta_model and cwbm are
          similarity diagnostics — low values flag independence, not profit.</div>
      </div>`;

    return {
      html,
      mount() {
        const ch = (state.backtest || {}).chart || {};
        if ((ch.labels || []).length) {
          lineChart($('#core-era'), [
            { values: ch.tree || [], color: '#39ffd0', dots: true },
            { values: ch.starlabxai || [], color: '#9b7bff', glow: false, dots: true },
            { values: ch.phantom_live || [], color: '#ffb347', glow: false, dots: true },
          ], { height: 160, labels: (ch.labels || []).map((d) => String(d).slice(2, 7)) });
        }
        $$('[data-model-key]').forEach((btn) => btn.addEventListener('click', () => openModelScores(btn.dataset.modelKey)));
      },
    };
  },

  /* ---------------------------------------------------------------- rounds */
  rounds() {
    const all = state.rounds?.rounds || [];
    if (state.rounds?.error) {
      return { html: `<div class="note bad">round ledger unreachable: ${esc(state.rounds.error)}</div>` };
    }
    const sel = all.find((r) => r.number === state.selectedRound) || all[0] || {};
    const fieldOf = (scores, name) => (scores || []).find((s) => s.field === name);
    const modelTable = (subs, byModel) => {
      const keys = [...new Set([...Object.keys(subs || {}), ...Object.keys(byModel || {})])];
      const rows = keys.map((k) => {
        const f = (subs || {})[k];
        const m = (byModel || {})[k] || {};
        const mmc = m.canon_neutral_mmc || m.neutral_mmc;
        return `<tr><td>${esc(k)}</td>
          <td class="dim">${esc(f?.filename || 'no file')}</td>
          <td class="${cls(m.corr_w_meta_model?.value)}">${fmt(m.corr_w_meta_model?.value, 4)}</td>
          <td class="${cls(m.cwbm?.value)}">${fmt(m.cwbm?.value, 4)}</td>
          <td class="${cls(mmc?.value)}">${fmt(mmc?.value, 4)}</td></tr>`;
      }).join('');
      return rows || '<tr><td colspan="5" class="dim">no model data</td></tr>';
    };
    const list = all.map((r) => {
      const subs = r.submissions || (r.submission ? { starlabxai: r.submission } : {});
      const byModel = r.scores_by_model || {};
      const lines = Object.keys(subs).map((k) => {
        const m = byModel[k] || {};
        const tail = m.corr_w_meta_model || m.cwbm
          ? ` · meta ${fmt(m.corr_w_meta_model?.value, 4)} · cwbm ${fmt(m.cwbm?.value, 4)}`
          : '';
        return `<div class="t">${esc(k)} · ${esc(subs[k]?.filename || 'no file')}${tail}</div>`;
      }).join('') || '<div class="t">no file</div>';
      return `
      <div class="round-item ${r.number === sel.number ? 'sel' : ''}" data-round="${r.number}">
        <div><div class="n">${r.number}</div>
          <div class="t">${esc(when(r.close_time, false))}</div></div>
        <div style="text-align:right">${tag(r.status, statusTone(r.status))}${lines}</div>
      </div>`;
    }).join('');

    const cfg = (sel.configs || []);
    const payout = cfg.filter((c) => c.isPayout);
    const formula = payout.length
      ? payout.map((c) => `${plain(c.maxMultiplier, 0)} × ${shortMetric(c.displayName)}`).join('  +  ')
      : 'payout configuration unavailable';

    const html = `
      <div class="lede">Every round Numerai publishes for this tournament, with the
        actual score configuration the round will be paid on.</div>
      <div class="block">
        <h3>ledger <em>${all.length} rounds</em></h3>
        <div class="scroll" style="max-height:230px;padding:6px">${list || '<div class="lede">no rounds</div>'}</div>
      </div>

      <div class="block">
        <h3>round ${sel.number ?? '--'} <em>${esc(sel.status || '')}</em></h3>
        ${roundTimeline(sel)}
        <div class="kv">
          <div class="k">opens</div><div class="v">${when(sel.open_time)}</div>
          <div class="k">stake closes</div><div class="v">${when(sel.close_staking_time)}</div>
          <div class="k">predictions close</div><div class="v">${when(sel.close_time)}</div>
          <div class="k">scores begin</div><div class="v">${when(sel.score_time)}</div>
          <div class="k">resolves</div><div class="v">${when(sel.resolve_time)}</div>
          <div class="k">data datestamp</div><div class="v">${sel.data_datestamp ?? '--'}</div>
        </div>
        <div class="scroll" style="margin-top:8px">
          <table class="tbl"><thead><tr><th>model</th><th>file</th><th>meta corr</th><th>cwbm</th><th>mmc</th></tr></thead>
          <tbody>${modelTable(sel.submissions, sel.scores_by_model)}</tbody></table>
        </div>
        <div class="btn-row" style="margin-top:10px">
          <button class="btn ghost" id="btn-round-scores">load score series</button>
          <button class="btn ghost" id="btn-round-preds">open signal matrix</button>
        </div>
      </div>

      <div class="block">
        <h3>payout formula <em>from round config</em></h3>
        <div class="note"><b>${esc(formula)}</b><br>
          Multipliers are read live from this round's score config, not hardcoded.</div>
        <div class="scroll" style="margin-top:8px">
          <table class="tbl"><thead><tr><th>metric</th><th>mult</th><th>pays</th><th>canon</th><th>days</th></tr></thead>
          <tbody>${cfg.map((c) => `<tr>
            <td>${esc(c.displayName)}</td>
            <td class="${c.isPayout ? 'pos' : 'dim'}">${plain(c.maxMultiplier, 1)}</td>
            <td>${c.isPayout ? 'yes' : 'no'}</td>
            <td>${c.isCanonScore ? 'yes' : 'no'}</td>
            <td>${c.totalScoreDays ?? '--'}</td></tr>`).join('') || '<tr><td colspan="5" class="dim">no config</td></tr>'}
          </tbody></table>
        </div>
        <div class="hint">Universe: ${esc([...new Set(cfg.map((c) => c.universe).filter(Boolean))].join(', ') || '--')}</div>
      </div>

      <div class="block" id="round-series-block">
        <h3>score series <em>${state.scores?.round === sel.number ? 'loaded' : 'idle'}</em></h3>
        <div id="round-series"><div class="hint">Press “load score series”. Nothing is fabricated before Numerai prints it.</div></div>
      </div>`;

    return {
      html,
      mount() {
        $$('.round-item').forEach((el) => el.addEventListener('click', () => {
          state.selectedRound = Number(el.dataset.round);
          state.scores = null;
          openSection('rounds');
          state.deck?.focus('rounds');
        }));
        $('#btn-round-scores')?.addEventListener('click', () => loadRoundScores(sel.number, '#round-series'));
        $('#btn-round-preds')?.addEventListener('click', () => openSection('predictions'));
        if (state.scores?.round === sel.number) renderRoundSeries(sel.number, '#round-series');
      },
    };
  },

  /* ----------------------------------------------------------- predictions */
  predictions() {
    const p = state.preds;
    const files = state.submissions?.files || [];
    const options = files.map((f) => `<option value="${esc(f.file)}" ${f.file === state.file ? 'selected' : ''}>${esc(f.file)} · round ${esc(f.round)}</option>`).join('');
    if (!p || p.error) {
      return {
        html: `<div class="note bad">${esc(p?.error || 'no predictions loaded')}</div>`,
        mount() {
          $('#pred-file')?.addEventListener('change', swapFile);
        },
      };
    }

    const rows = zipPredictions(p);
    const shown = filterPredictions(rows).slice(0, 140);

    const html = `
      <div class="field">
        <label>signal archive</label>
        <select class="input" id="pred-file">${options}</select>
      </div>

      <div class="stat-grid">
        <div class="stat"><div class="k">tickers</div><div class="v">${p.rows}</div><div class="s">round ${esc(p.round)}</div></div>
        <div class="stat acid"><div class="k">vs example</div><div class="v">${fmt(p.stats?.example_corr, 4)}</div><div class="s">pearson</div></div>
        <div class="stat"><div class="k">signal std</div><div class="v">${plain(p.stats?.std, 4)}</div><div class="s">mean ${plain(p.stats?.mean, 4)}</div></div>
        <div class="stat"><div class="k">unique values</div><div class="v">${p.stats?.unique ?? '--'}</div><div class="s">ties: none</div></div>
      </div>

      <div class="block">
        <h3>distribution <em>40 bins · 0…1</em></h3>
        <div class="chart-box"><canvas class="chart" data-h="120" id="pred-hist"></canvas></div>
      </div>

      <div class="block">
        <h3>feature exposure <em>${esc(p.feature_note || '')}</em></h3>
        <div class="chart-box"><canvas class="chart" data-h="170" id="pred-load"></canvas></div>
        <div class="legend"><span><i style="background:#39ffd0"></i>positive loading</span>
          <span><i style="background:#ff2d55"></i>negative loading</span></div>
        <div class="hint">Pearson correlation between the submitted signal and each
          live feature.${p.exposure_source === 'snapshot'
            ? ' Values come from the archived exposure snapshot shipped with the deck, not a live join.'
            : ''} This is an exposure map, not a guarantee of returns.</div>
        <div class="btn-row" style="margin-top:8px">
          <button class="btn ghost" id="btn-project">project into space</button>
        </div>
      </div>

      <div class="block">
        <h3>extremes <em>top / bottom of book</em></h3>
        <div class="split">
          <div><div class="kicker">long</div>${p.top.map((t) => `<div class="kv"><div class="k">${esc(t.ticker)}</div><div class="v pos">${plain(t.signal, 4)}</div></div>`).join('')}</div>
          <div><div class="kicker">short</div>${p.bottom.map((t) => `<div class="kv"><div class="k">${esc(t.ticker)}</div><div class="v neg">${plain(t.signal, 4)}</div></div>`).join('')}</div>
        </div>
      </div>

      <div class="block">
        <h3>ticker matrix <em>${rows.length} rows</em></h3>
        <div class="btn-row" style="margin-bottom:8px">
          <input class="input" id="pred-search" placeholder="filter ticker…" style="flex:1" value="${esc(state.predQuery)}">
          <button class="btn ghost" id="pred-sort">${state.predSort === 'desc' ? 'signal ↓' : 'signal ↑'}</button>
        </div>
        <div class="scroll">
          <table class="tbl"><thead><tr><th>ticker</th><th>signal</th><th>rank</th></tr></thead>
          <tbody id="pred-rows">${predRowsHTML(shown, rows.length)}</tbody></table>
        </div>
        <div class="hint" id="pred-count">showing ${shown.length} of ${filterPredictions(rows).length}</div>
      </div>`;

    return {
      html,
      mount() {
        $('#pred-file')?.addEventListener('change', swapFile);
        $('#btn-project')?.addEventListener('click', () => {
          state.deck?.setPredictions(p);
          state.deck?.focus('predictions');
          toast('prediction cloud projected · click a point');
        });
        histogram($('#pred-hist'), p.histogram);
        barChart($('#pred-load'), (p.loadings || []).slice(0, 12).map((l) => ({
          label: l.feature, value: l.corr,
        })), { height: 170, labels: true });
        $('#pred-search')?.addEventListener('input', (e) => {
          state.predQuery = e.target.value;
          refreshPredRows(rows);
        });
        $('#pred-sort')?.addEventListener('click', () => {
          state.predSort = state.predSort === 'desc' ? 'asc' : 'desc';
          openSection('predictions');
        });
      },
    };
  },

  /* ---------------------------------------------------------------- scores */
  scores() {
    const d = state.scores;
    const allRounds = state.rounds?.rounds || [];
    const rounds = allRounds.filter((r) => r.submission
      || Object.values(r.submissions || {}).some(Boolean)
      || ['scoring', 'resolved'].includes(r.status));
    const options = rounds.map((r) => `<option value="${r.number}" ${r.number === state.selectedRound ? 'selected' : ''}>round ${r.number} · ${r.status}</option>`).join('');
    const modelOptions = modelSpecs().map((m) =>
      `<option value="${esc(m.key)}" ${m.key === state.modelKey ? 'selected' : ''}>${esc(m.name)}</option>`).join('');
    const selectors = `<div class="split">
      <div class="field"><label>round</label><select class="input" id="score-round">${options}</select></div>
      <div class="field"><label>model slot</label><select class="input" id="score-model">${modelOptions}</select></div>
    </div>`;
    if (!d || d.error) {
      const selRound = rounds.find((r) => r.number === state.selectedRound)
        || allRounds.find((r) => r.number === state.selectedRound) || allRounds[0] || null;
      return {
        html: `${selectors}
          <div class="block">
            <h3>models in round ${selRound?.number ?? '--'} <em>submission + latest score</em></h3>
            ${modelsTableHtml(roundModelRows(selRound, allRounds))}
          </div>
          <div class="note bad">${esc(d?.error || 'scores unavailable')}</div>`,
        mount() {
          bindScoreSelect();
          retryScores(d?.round ?? state.selectedRound);
        },
      };
    }

    const cfg = d.configs || [];
    const payout = cfg.filter((c) => c.isPayout);
    const formula = payout.length
      ? payout.map((c) => `${plain(c.maxMultiplier, 0)} × ${shortMetric(c.displayName)}`).join(' + ')
      : '—';
    const latest = d.scores || [];
    const fieldOf = (scores, name) => (scores || []).find((s) => s.field === name);
    const roundEntry = allRounds.find((r) => r.number === d.round) || null;
    const seriesNames = Object.keys(d.series || {});
    const canon = d.canon || {};
    const canonMetrics = canon.metrics || [];
    const canonPrinted = canon.printed || [];
    const archived = state.canonPrint?.rounds?.[String(d.round)] || null;
    const canonCards = canonMetrics.map((n) => {
      const s = latest.find((x) => x.field === n);
      return `<div class="stat">
        <div class="k">${esc(n)}</div>
        <div class="v ${cls(s?.value)}" style="font-size:19px">${s ? fmt(s.value, 6) : '--'}</div>
        <div class="s">${s
          ? `day ${s.day ?? '--'} of ${canon.total_days || '--'} · pct ${s.percentile != null ? pct(s.percentile, 1) : '--'}`
          : 'waiting for first print'}</div>
      </div>`;
    }).join('');

    const cards = latest.map((s) => `
      <div class="stat">
        <div class="k">${esc(s.field)}</div>
        <div class="v ${cls(s.value)}" style="font-size:19px">${fmt(s.value, 6)}</div>
        <div class="s">${s.percentile != null ? 'percentile ' + pct(s.percentile, 2) : 'no percentile'} · day ${s.day ?? '--'}</div>
      </div>`).join('') || '<div class="stat"><div class="k">scores</div><div class="v">--</div><div class="s">nothing printed yet</div></div>';

    const html = `
      ${selectors}
      <div class="note">
        <b>${esc(d.model_name || modelLabel(state.modelKey))} · Round ${d.round}</b> · ${esc(d.status || '')} · ${d.round_resolved ? 'resolved' : 'unresolved'}<br>
        Scores begin ${esc(when(d.score_time))} · resolves ${esc(when(d.resolve_time))}<br>
        ${canonMetrics.length
          ? `Canon configs print from ${esc(when(canon.start))} and finalise ${esc(when(canon.end))}.`
          : 'Canonical values only finalise at resolve; early days are partial.'}
        ${archived?.first_print_at
          ? `<br>First canon print archived ${esc(when(archived.first_print_at))} · ${Object.keys(archived.metrics || {}).length} metric(s).`
          : `<br>First canon print not archived yet${canonNear(canon) ? ' · the watcher runs every 30 min' : ''}.`}
      </div>

      <div class="block">
        <h3>models in round ${d.round} <em>submission + latest score</em></h3>
        ${modelsTableHtml(roundModelRows(roundEntry, allRounds, (d.models || []).length ? d.models : null))}
        <div class="hint">Each slot is scored on its own submission. Use the model slot selector above to load that slot's detailed score. Values are the latest prints Numerai reports for round ${d.round}.</div>
      </div>

      ${canonMetrics.length ? `<div class="block">
        <h3>canonical scoreboard <em>${esc(d.model_name || modelLabel(state.modelKey))} · ${canonPrinted.length ? 'printing' : 'waiting'}</em></h3>
        <div class="stat-grid">${canonCards}</div>
        <div class="hint" id="score-live">${canonPrinted.length
          ? 'Canonical values printed · updates stop after the first day.'
          : `Canon values begin ${esc(when(canon.start))} · ${canonNear(canon)
              ? 'polling every 30s while this panel is open.'
              : 'live polling starts 7 days before.'}`}</div>
      </div>` : ''}

      <div class="block">
        <h3>latest prints <em>${esc(d.model_name || modelLabel(state.modelKey))} · ${esc(when(d.checked_utc))}</em></h3>
        <div class="stat-grid">${cards}</div>
      </div>

      <div class="block">
        <h3>payout formula <em>round config</em></h3>
        <div class="note"><b>${esc(formula)}</b></div>
        <div class="hint">A low meta-model correlation amplifies NMMC only if the
          differing signal is positively correlated with the target.</div>
      </div>

      <div class="block">
        <h3>score trajectory <em>daily prints</em></h3>
        <div class="chart-box"><canvas class="chart" data-h="170" id="score-series"></canvas></div>
        <div class="legend" id="score-legend"></div>
        ${seriesNames.length ? '' : '<div class="hint">No daily values for this round yet.</div>'}
      </div>

      <div class="block">
        <h3>metric detail</h3>
        <div class="scroll">
          <table class="tbl"><thead><tr><th>metric</th><th>value</th><th>pct</th><th>day</th><th>date</th></tr></thead>
          <tbody>${(d.daily_scores || []).filter((r) => r.value != null).slice(-40).reverse().map((r) => `
            <tr><td>${esc(r.displayName)}</td>
              <td class="${cls(r.value)}">${fmt(r.value, 6)}</td>
              <td class="dim">${r.percentile != null ? pct(r.percentile, 1) : '--'}</td>
              <td>${r.day ?? '--'}</td><td class="dim">${esc(when(r.date, false))}</td></tr>`).join('')
            || '<tr><td colspan="5" class="dim">pending</td></tr>'}
          </tbody></table>
        </div>
      </div>`;

    return {
      html,
      mount() {
        bindScoreSelect();
        startScorePoll(d);
        const names = Object.keys(d.series || {}).filter((n) => (d.series[n] || []).some((p) => p.value != null));
        const palette = ['#39ffd0', '#9b7bff', '#ffb347', '#ff2d55', '#7fe3c8'];
        const series = names.slice(0, 5).map((n, i) => ({
          values: d.series[n].map((p) => p.value),
          color: palette[i % palette.length],
          width: 1.5,
        }));
        const points = Math.max(...names.map((n) => (d.series[n] || []).length), 0);
        lineChart($('#score-series'), series.map((s) => ({ ...s, dots: points <= 2 })), {
          height: 170,
          labels: (d.series[names[0]] || []).map((p) => 'd' + (p.day ?? '?')),
        });
        if (points <= 1) {
          const host = $('#score-series')?.parentElement;
          if (host) host.insertAdjacentHTML('beforeend',
            `<div class="hint">${names.length} metric(s) printed on day 1. The trajectory appears on the next scoring day (${esc(when(d.score_time))}).</div>`);
        }
        $('#score-legend').innerHTML = names.slice(0, 5).map((n, i) =>
          `<span><i style="background:${palette[i % palette.length]}"></i>${esc(n)}</span>`).join('');
      },
    };
  },

  /* --------------------------------------------------------- orthogonality */
  orthogonality() {
    const o = state.ortho || {};
    if (o.error && !o.meta) {
      return { html: `<div class="note bad">${esc(o.error)}</div>` };
    }
    const gates = [
      ['meta model', o.meta, '#39ffd0', 0.2],
      ['benchmark', o.benchmark, '#9b7bff', 0.2],
      ['example preds', o.example, '#ffb347', 0.2],
    ];
    const peers = o.peers || {};
    const q = peers.mmc_quantiles || {};
    const qmax = Math.max(...Object.values(q).map((v) => Math.abs(v) || 0), 0.01);

    const html = `
      <div class="lede">How unlike the crowd is Phantom? Numerai does not publish
        other models' prediction vectors, so these three references are the only
        honest measurements of similarity available.</div>

      <div class="block">
        <h3>similarity gates <em>round ${o.round ?? '--'}</em></h3>
        ${gates.map(([name, e, color, max]) => !e ? '' : `
          <div class="stat" style="margin-bottom:8px">
            <div class="k">${esc(name)}</div>
            <div style="display:flex;align-items:center;gap:14px">
              <div style="width:104px;flex:none">${gaugeSvg(e.value, max, color)}</div>
              <div style="flex:1">
                <div class="v ${cls(e.value)}" style="font-size:26px">${fmt(e.value, 4)}</div>
                <div class="s">${e.percentile != null ? 'percentile ' + pct(e.percentile, 2) : 'percentile --'}
                  · dissimilarity ${pct(e.dissimilarity, 1)}</div>
                ${e.percentile != null ? percentileMeter(e.percentile) : ''}
              </div>
            </div>
          </div>`).join('')}
        <div class="note warn"><b>Low similarity is not alpha.</b> A model can be
          orthogonal because it found something new, or because it is noise.
          MMC only pays for the first case.</div>
      </div>

      ${valBlock(o)}

      <div class="block">
        <h3>peer MMC distribution <em>top ${peers.count ?? 0} accounts</em></h3>
        <div class="split">
          ${Object.entries(q).map(([k, v]) => `
            <div class="stat" style="padding:7px 9px">
              <div class="k">${esc(k)}</div>
              <div class="v ${cls(v)}" style="font-size:14px">${fmt(v, 4)}</div>
              <div class="s">${(Math.abs(v) / qmax * 100).toFixed(0)}% of range</div>
            </div>`).join('')}
        </div>
        <div class="hint">Those are peer leaderboard MMC values, not your model's.
          Your MMC prints after round ${o.round ?? '--'} scores.</div>
      </div>

      <div class="block">
        <h3>what would settle it <em>after the scoring window</em></h3>
        <div class="kv">
          <div class="k">NCORR</div><div class="v">is the signal right?</div>
          <div class="k">NMMC</div><div class="v">is it right <em>and</em> different?</div>
          <div class="k">canon</div><div class="v">final at ${esc(when(state.scores?.resolve_time, false))}</div>
        </div>
      </div>`;

    return {
      html,
      mount() {
        const v = o.meta?.dissimilarity ?? 0;
        state.deck?.setOrthogonality(v);
        drawValidationChart();
      },
    };
  },

  /* --------------------------------------------------------------- account */
  account() {
    const o = state.overview || {};
    if (o.error) return { html: `<div class="note bad">${esc(o.error)}</div>` };
    const acct = o.account;
    if (!acct) {
      const auth = o.authenticated ?? state.config?.authenticated;
      const err = o.errors?.account;
      return {
        html: (auth
          ? `<div class="note bad"><b>Account query failed.</b> ${esc(err || 'Numerai did not answer')}.
             Credentials are present; this is a transient API failure, not a read-only deployment.</div>`
          : `<div class="note warn">No credentials on this deployment.
             Account data stays hidden until <b>NUMERAI_PUBLIC_ID</b> and
             <b>NUMERAI_SECRET_KEY</b> are present. Public round, leaderboard and
             prediction panels still work.</div>`) + this.automation(o),
      };
    }
    const row = o.account_row || {};
    const models = acct.models || [];
    const stake = o.stake;
    const payouts = o.pending_payouts || {};
    const pending = (payouts.pending || []).length;
    const actual = (payouts.actual || []).length;

    const html = `
      <div class="stat-grid">
        <div class="stat acid"><div class="k">available nmr</div><div class="v">${nmr(acct.available_nmr)}</div><div class="s">wallet balance</div></div>
        <div class="stat violet"><div class="k">account rank</div><div class="v">${row.rank ?? '--'}</div><div class="s">of ${o.account_leaderboard_size ?? '--'}</div></div>
        <div class="stat"><div class="k">1y return</div><div class="v ${cls(row.return1y)}">${row.return1y != null ? pct(row.return1y, 1) : '--'}</div><div class="s">account leaderboard</div></div>
        <div class="stat"><div class="k">stake</div><div class="v">${stake != null ? nmr(stake) : '0'}</div><div class="s">${pending} pending · ${actual} settled</div></div>
      </div>

      <div class="block">
        <h3>account <em>${esc(acct.email)}</em></h3>
        <div class="kv">
          <div class="k">id</div><div class="v" style="font-size:9px">${esc(acct.id)}</div>
          <div class="k">joined</div><div class="v">${when(acct.inserted_at, false)}</div>
          <div class="k">mfa</div><div class="v">${acct.mfa_enabled ? 'enabled' : 'disabled'}</div>
          <div class="k">models</div><div class="v">${models.length}</div>
        </div>
      </div>

      <div class="block">
        <h3>model slots</h3>
        ${models.map((m) => `
          <div class="stat" style="margin-bottom:8px">
            <div class="k">${esc(m.name)}</div>
            <div class="v" style="font-size:11px;word-break:break-all">${esc(m.id)}</div>
            <div class="s">${(m.submissions || []).length} submissions</div>
            <div class="scroll" style="margin-top:6px;max-height:150px">
              <table class="tbl"><thead><tr><th>file</th><th>id</th></tr></thead><tbody>
                ${(m.submissions || []).map((s) => `<tr><td>${esc(s.filename)}</td>
                  <td class="dim" style="font-size:8px">${esc(s.id)}</td></tr>`).join('')}
              </tbody></table>
            </div>
          </div>`).join('') || '<div class="lede">no models</div>'}
      </div>

      <div class="block">
        <h3>api tokens <em>scopes</em></h3>
        ${(acct.api_tokens || []).map((t) => `
          <div style="border:1px solid var(--line);padding:8px 10px;margin-bottom:6px">
            <div class="k" style="font-size:8px;letter-spacing:1.4px;color:var(--muted-2);text-transform:uppercase">${esc(t.name)}</div>
            <div style="display:flex;gap:4px;flex-wrap:wrap;margin-top:5px">
              ${(t.scopes || []).map((s) => `<span class="tag ${s.includes('stake') ? 'acid' : s.includes('delete') ? 'blood' : ''}">${esc(s)}</span>`).join('')}
            </div>
          </div>`).join('') || '<div class="lede">no tokens</div>'}
        <div class="hint">Scopes are read from the account. No secret is ever sent
          to this browser.</div>
      </div>

      <div class="block">
        <h3>wallet <em>${(o.wallet || []).length} transactions</em></h3>
        ${(o.wallet || []).length
          ? `<div class="scroll"><table class="tbl"><thead><tr><th>type</th><th>nmr</th><th>when</th></tr></thead><tbody>
              ${(o.wallet || []).slice(0, 30).map((w) => `<tr>
                <td>${esc(w.type || w.kind || '—')}</td>
                <td class="${cls(w.nmr ?? w.amount)}">${w.nmr ?? w.amount ?? '--'}</td>
                <td class="dim">${esc(when(w.insertedAt || w.createdAt, false))}</td></tr>`).join('')}
            </tbody></table></div>`
          : '<div class="lede">Wallet is empty — nothing has been staked or paid out yet.</div>'}
      </div>`;

    return { html: html + this.automation(o) };
  },

  /* Scheduled GitHub Actions, read from the runs API.  A failed ping or a
     failed canon archive shows here so a silent outage cannot hide. */
  automation(o) {
    const runs = o.workflows;
    if (!runs) {
      return `
        <div class="block">
          <h3>automation <em>github actions</em></h3>
          <div class="note warn"><b>Workflow state unavailable.</b>
            ${esc(o.errors?.workflows || 'GitHub did not answer')}. The ping and the
            canon archive may still be running — this panel just cannot see them.</div>
        </div>`;
    }
    const stateTag = (r) => {
      if (r.error) return '<span class="tag blood">unreadable</span>';
      const c = r.conclusion || r.status || 'unknown';
      if (c === 'success') return '<span class="tag acid">success</span>';
      if (c === 'failure' || c === 'timed_out' || c === 'cancelled')
        return `<span class="tag blood">${esc(c)}</span>`;
      if (r.status && r.status !== 'completed')
        return `<span class="tag">${esc(r.status)}</span>`;
      return `<span class="tag">${esc(c)}</span>`;
    };
    const bad = runs.filter((r) => r.error ||
      ['failure', 'timed_out', 'cancelled'].includes(r.conclusion));
    const stale = runs.filter((r) => {
      if (!r.updated_at) return false;
      const age = (Date.now() - new Date(r.updated_at).getTime()) / 3600000;
      return r.name === 'keep-alive' ? age > 1 : age > 3;
    });
    return `
      <div class="block">
        <h3>automation <em>github actions</em></h3>
        ${bad.length ? `<div class="note bad"><b>${bad.map((r) => esc(r.name)).join(', ')}
          ${bad.length > 1 ? 'are' : 'is'} failing.</b>
          ${bad.some((r) => r.name === 'keep-alive')
            ? 'The Render deck can fall asleep without the 5-minute ping.'
            : 'Round canon prints may not be archived.'}
          Open the run link below for the log.</div>` : ''}
        ${stale.length ? `<div class="note warn"><b>No recent run for
          ${stale.map((r) => esc(r.name)).join(', ')}.</b> Cron jobs stop on their own
          after 60 days without repository activity, and a failed run stops the next
          scheduled one until it is re-enabled.</div>` : ''}
        <div class="scroll"><table class="tbl"><thead><tr>
          <th>job</th><th>state</th><th>last run</th><th>run</th></tr></thead><tbody>
          ${runs.map((r) => `<tr>
            <td>${esc(r.name)}<div class="dim" style="font-size:8px">${esc(r.job || '')}</div></td>
            <td>${stateTag(r)}</td>
            <td class="dim">${r.updated_at ? when(r.updated_at, false) : '--'}</td>
            <td class="dim">${r.html_url
              ? `<a href="${esc(r.html_url)}" target="_blank" rel="noreferrer">#${r.number ?? '?'} <span>↗</span></a>`
              : esc(r.error || '--')}</td></tr>`).join('')}
        </tbody></table></div>
        <div class="hint">Read from <b>${esc(o.repo || 'the repo')}</b> every 60 seconds.
          A red row means the scheduled job itself failed, not the deck request.</div>
      </div>`;
  },

  /* ---------------------------------------------------------------- uplink */
  uplink() {
    const files = state.submissions?.files || [];
    const auth = state.config?.authenticated;
    const options = files.map((f) => `<option value="${esc(f.file)}">${esc(f.file)} · ${f.rows} rows · round ${esc(f.round)}</option>`).join('');
    const html = `
      ${auth ? '' : `<div class="note warn">This deployment is read-only.
        Numerai credentials are not present, so uploads are refused server-side.
        Public data panels still work.</div>`}
      ${state.config?.upload_token_required
        ? `<div class="note warn">This deployment also requires the upload key
           (<b>X-Ghost-Key</b>). Enter it below before transmitting.</div>` : ''}

      <div class="block">
        <h3>transmit existing signal <em>validated CSV</em></h3>
        <div class="field">
          <label>archive file</label>
          <select class="input" id="up-file">${options || '<option>no files</option>'}</select>
        </div>
        <div class="field">
          <label>data datestamp</label>
          <input class="input" id="up-datestamp" placeholder="auto from meta (e.g. 20261204)">
        </div>
        <div class="field">
          <label>upload key <span class="dim">only if GL_UPLOAD_TOKEN is set</span></label>
          <input class="input" id="up-token" type="password" autocomplete="off"
                 placeholder="X-Ghost-Key">
        </div>
        <label class="check" style="margin-bottom:10px">
          <input type="checkbox" id="up-confirm">
          <span>I understand this posts a live submission to Numerai for model
          ${esc(state.config?.model_id || '')}. The newest submission for the round is the one that counts.</span>
        </label>
        <button class="btn" id="up-go" ${auth ? '' : 'disabled'}>transmit</button>
        <div id="up-result" style="margin-top:10px"></div>
      </div>

      <div class="block">
        <h3>regenerate <em>runs phantom writer</em></h3>
        <div class="split">
          <div class="field"><label>round</label>
            <input class="input" id="gen-round" value="${state.round ?? ''}"></div>
          <div class="field"><label>alpha (optional)</label>
            <input class="input" id="gen-alpha" placeholder="1000"></div>
        </div>
        <div class="split">
          <div class="field"><label>readout rows (optional)</label>
            <input class="input" id="gen-rows" placeholder="2400"></div>
          <div class="field"><label>&nbsp;</label>
            <label class="check" style="padding-top:9px"><input type="checkbox" id="gen-upload">
              <span>upload after validation</span></label></div>
        </div>
        <button class="btn ghost" id="gen-go">run writer</button>
        <div class="log hidden" id="gen-log" style="margin-top:10px"></div>
      </div>

      <div class="block">
        <h3>direct uplinks</h3>
        <div class="link-list">
          <a href="https://numer.ai/rounds" target="_blank" rel="noreferrer">Numerai rounds <span>↗</span></a>
          <a href="https://numer.ai/leaderboard" target="_blank" rel="noreferrer">Model leaderboard <span>↗</span></a>
          <a href="https://numer.ai/submissions" target="_blank" rel="noreferrer">Submissions <span>↗</span></a>
          <a href="https://numer.ai/models" target="_blank" rel="noreferrer">Models <span>↗</span></a>
          <a href="https://numer.ai/account" target="_blank" rel="noreferrer">Account <span>↗</span></a>
        </div>
      </div>`;

    return {
      html,
      mount() {
        $('#up-go')?.addEventListener('click', async () => {
          const result = $('#up-result');
          if (!$('#up-confirm')?.checked) {
            toast('confirm the transmission first', true);
            return;
          }
          const body = { file: $('#up-file').value };
          const ds = $('#up-datestamp').value.trim();
          if (ds) body.data_datestamp = Number(ds);
          const token = $('#up-token')?.value.trim();
          const headers = token ? { 'X-Ghost-Key': token } : {};
          result.innerHTML = '<div class="hint">transmitting…</div>';
          try {
            const out = await postJSON('/api/upload', body, headers);
            result.innerHTML = `<div class="note"><b>submission ${esc(out.submission_id)}</b><br>
              ${esc(out.file)} · ${out.checks.rows} rows · datestamp ${esc(out.data_datestamp ?? 'auto')}</div>`;
            toast('submission accepted · ' + out.submission_id.slice(0, 8));
            state.deck?.flash(1.8);
            state.deck?.shock();
            refreshSilent();
          } catch (err) {
            result.innerHTML = `<div class="note bad">${esc(err.message)}</div>`;
            toast(err.message, true);
          }
        });

        $('#gen-go')?.addEventListener('click', async () => {
          const log = $('#gen-log');
          log.classList.remove('hidden');
          log.textContent = 'dispatching…\n';
          const body = { round: Number($('#gen-round').value), upload: $('#gen-upload').checked };
          const alpha = $('#gen-alpha').value.trim();
          const rows = $('#gen-rows').value.trim();
          if (alpha) body.alpha = Number(alpha);
          if (rows) body.rows = Number(rows);
          const token = $('#up-token')?.value.trim();
          try {
            const out = await postJSON('/api/generate', body,
              token ? { 'X-Ghost-Key': token } : {});
            pollJob(out.job_id);
          } catch (err) {
            log.textContent += 'FAILED: ' + err.message;
          }
        });
      },
    };
  },
};

/* ------------------------------------------------------------------ helpers */
function shortMetric(name) {
  return ({
    neutral_corr: 'NCORR', neutral_mmc: 'NMMC',
    neutral_bmc: 'NBMC', neutral_fnc: 'NFNC',
  }[name] || name || '').toUpperCase();
}

function roundTimeline(r) {
  if (!r || !r.number) return '';
  const now = Date.now();
  const steps = [
    ['open', r.open_time],
    ['stake shut', r.close_staking_time],
    ['submit shut', r.close_time],
    ['scoring', r.score_time],
    ['resolve', r.resolve_time],
  ];
  return `<div class="timeline">${steps.map(([label, t]) => {
    const ts = t ? new Date(t).getTime() : null;
    const done = ts && now > ts;
    const isNow = label === 'open' && !done;
    return `<div class="step ${done ? 'done' : ''} ${isNow ? 'now' : ''}">
      <div class="bar"></div>${esc(label)}</div>`;
  }).join('')}</div>`;
}

function valBlock() {
  const v = state.valortho;
  if (!v || v.error || !(v.references || []).length) return '';
  const refs = v.references;
  const palette = ['#39ffd0', '#9b7bff', '#ffb347'];
  return `<div class="block">
    <h3>validation eras <em>${esc(v.window?.since)} → ${esc(v.window?.through)}</em></h3>
    <div class="stat-grid" style="grid-template-columns:${refs.length === 1 ? '1fr' : '1fr 1fr'}">
      ${refs.map((r) => `<div class="stat">
        <div class="k">${esc(r.key === 'meta_model' ? 'meta model' : r.label)}</div>
        <div class="v ${cls(r.summary.mean)}">${fmt(r.summary.mean, 4)}</div>
        <div class="s">${r.summary.n_eras} eras · ${Math.round((r.summary.hit_rate || 0) * 100)}% positive</div>
      </div>`).join('')}
    </div>
    <div class="chart-box"><canvas class="chart" data-h="150" id="val-ortho"></canvas></div>
    <div class="legend">${refs.map((r, i) =>
      `<span><i style="background:${palette[i % 3]}"></i>${esc(r.label)}</span>`).join('')}</div>
    <div class="hint">Per-era Spearman vs published reference predictions,
      ${v.window?.rows ? v.window.rows.toLocaleString() : '--'} rows across
      ${v.window?.eras ?? '--'} eras.
      ${v.window?.out_of_sample ? 'Every era is after the retrain holdout start.' : 'Includes fitted eras.'}
      This is not the live corr_w_meta_model score.</div>
    ${refs.some((r) => r.key === 'example_model')
      ? `<div class="note warn" style="margin-top:8px">Numerai no longer serves
         <b>meta_model.parquet</b> for v6.0, so the example model is the published
         crowd proxy. The builder prefers a meta-model file automatically if one
         appears.</div>` : ''}
  </div>`;
}

function drawValidationChart() {
  const canvas = $('#val-ortho');
  const refs = state.valortho?.references || [];
  if (!canvas || !refs.length) return;
  const palette = ['#39ffd0', '#9b7bff', '#ffb347'];
  const dates = [...new Set(refs.flatMap((r) => r.series.map((p) => p.date)))].sort();
  const series = refs.slice(0, 3).map((r, i) => {
    const map = new Map(r.series.map((p) => [p.date, p.corr]));
    return {
      values: dates.map((d) => (map.has(d) ? map.get(d) : null)),
      color: palette[i % 3], width: 1.4, dots: true,
    };
  });
  lineChart(canvas, series, { height: 150, labels: dates.map((d) => d.slice(2, 7)) });
}

function zipPredictions(p) {
  if (p._zip) return p._zip;
  p._zip = (p.tickers || []).map((t, i) => ({ ticker: t, signal: p.signal[i], i }));
  return p._zip;
}

function filterPredictions(rows) {
  const q = state.predQuery.trim().toUpperCase();
  const filtered = q ? rows.filter((r) => r.ticker.toUpperCase().includes(q)) : rows;
  return [...filtered].sort((a, b) =>
    state.predSort === 'desc' ? b.signal - a.signal : a.signal - b.signal);
}

function predRowsHTML(rows, total) {
  return rows.map((r) => `<tr><td>${esc(r.ticker)}</td>
    <td class="${r.signal >= 0.5 ? 'pos' : 'neg'}">${plain(r.signal, 4)}</td>
    <td class="dim">${r.i + 1}</td></tr>`).join('')
    || `<tr><td colspan="3" class="dim">no match in ${total}</td></tr>`;
}

function refreshPredRows(rows) {
  const shown = filterPredictions(rows).slice(0, 140);
  const body = $('#pred-rows');
  if (!body) return;
  body.innerHTML = predRowsHTML(shown, rows.length);
  const count = $('#pred-count');
  if (count) count.textContent = `showing ${shown.length} of ${filterPredictions(rows).length}`;
}

async function swapFile(ev) {
  state.file = ev.target.value;
  boot.step(2, 'loading signal archive');
  try {
    state.preds = await getJSON(`/api/predictions?file=${encodeURIComponent(state.file)}`, 120000);
    openSection('predictions');
  } catch (err) {
    toast(err.message, true);
  }
}

function bindScoreSelect() {
  const load = async (n) => {
    if (!n) return;
    state.selectedRound = n;
    try {
      state.scores = await getJSON(`/api/scores?round=${n}&model=${encodeURIComponent(state.modelKey)}`, 60000);
      openSection('scores');
    } catch (err) {
      toast(err.message, true);
    }
  };
  $('#score-round')?.addEventListener('change', (e) => load(Number(e.target.value)));
  $('#score-model')?.addEventListener('change', (e) => {
    state.modelKey = e.target.value;
    const n = Number($('#score-round')?.value) || state.selectedRound;
    if (n) load(n); else openSection('scores');
  });
}

async function openModelScores(key) {
  state.modelKey = key;
  const all = state.rounds?.rounds || [];
  const scored = latestScoredRound(all, key);
  const n = scored?.number || state.selectedRound || state.round;
  if (!n) { openSection('scores'); return; }
  state.selectedRound = n;
  try {
    state.scores = await getJSON(`/api/scores?round=${n}&model=${encodeURIComponent(key)}`, 60000);
  } catch (err) {
    state.scores = { error: err.message, round: n };
  }
  openSection('scores');
}

// A transient boot failure (or an aborted fetch) leaves the panel dead; keep
// trying so live score polling can still start once Numerai answers.
function retryScores(round) {
  if (!round) return;
  let tries = 0;
  state.scoreTimer = setInterval(async () => {
    if (++tries > 20) {
      clearInterval(state.scoreTimer);
      state.scoreTimer = null;
      return;
    }
    try {
      const d = await getJSON(`/api/scores?round=${round}&model=${encodeURIComponent(state.modelKey)}`, 60000);
      clearInterval(state.scoreTimer);
      state.scoreTimer = null;
      state.scores = d;
      openSection('scores');
    } catch { /* retry */ }
  }, 15000);
}

function canonNear(canon) {
  const start = canon?.start ? Date.parse(canon.start) : 0;
  return !start || Date.now() >= start - 7 * 86400000;
}

function startScorePoll(d) {
  const canon = d?.canon || {};
  if (!(canon.metrics || []).length) return;
  if ((canon.printed || []).length) return;      // already on screen
  if (!canonNear(canon)) return;                 // weeks early; don't hammer

  state.scoreTimer = setInterval(async () => {
    try {
      const next = await getJSON(`/api/scores?round=${d.round}&model=${encodeURIComponent(state.modelKey)}&live=1`, 30000);
      const printed = next.canon?.printed || [];
      const host = $('#score-live');
      if (printed.length) {
        clearInterval(state.scoreTimer);
        state.scoreTimer = null;
        state.scores = next;
        openSection('scores');
        const hit = (next.scores || []).find((s) => printed.includes(s.field));
        toast(`round ${next.round} canon printed${hit ? ` · ${hit.field} ${fmt(hit.value, 4)}` : ''}`);
        return;
      }
      if (host) {
        host.textContent = `Canon values begin ${when(canon.start)} · last checked ${when(next.checked_utc)} · polling every 30s.`;
      }
    } catch { /* keep the last state; next tick retries */ }
  }, 30000);
}

async function loadRoundScores(number, target) {
  const host = $(target);
  if (host) host.innerHTML = '<div class="hint">reading Numerai score rows…</div>';
  try {
    const d = await getJSON(`/api/scores?round=${number}&model=${encodeURIComponent(state.modelKey)}`, 60000);
    state.scores = d;
    if (target === '#round-series') renderRoundSeries(number, '#round-series');
    else openSection('scores');
  } catch (err) {
    if (host) host.innerHTML = `<div class="note bad">${esc(err.message)}</div>`;
  }
}

function renderRoundSeries(number, target) {
  const host = $(target);
  const d = state.scores;
  if (!host || !d || d.error) return;
  const names = Object.keys(d.series || {}).filter((n) =>
    (d.series[n] || []).some((p) => p.value != null));
  if (!names.length) {
    host.innerHTML = `<div class="note warn">No canonical values printed for round ${number} yet.
      Numerai scores begin ${esc(when(d.score_time))}.</div>`;
    return;
  }
  host.innerHTML = `<div class="chart-box" style="margin-bottom:8px">
      <canvas class="chart" data-h="150" id="round-series-canvas"></canvas></div>
    <div class="legend">${names.map((n, i) =>
      `<span><i style="background:${['#39ffd0', '#9b7bff', '#ffb347'][i % 3]}"></i>${esc(n)}</span>`).join('')}</div>`;
  lineChart($('#round-series-canvas'), names.slice(0, 3).map((n, i) => ({
    values: d.series[n].map((p) => p.value),
    color: ['#39ffd0', '#9b7bff', '#ffb347'][i % 3],
  })), { height: 150, labels: (d.series[names[0]] || []).map((p) => 'd' + (p.day ?? '?')) });
}

/* ------------------------------------------------------------------ 3D hooks */
function mountDeck() {
  try {
    state.deck = createDeck($('#stage'), {
      onRound(round) {
        state.selectedRound = round.number;
        state.scores = null;
        openSection('rounds');
        toast(`round ${round.number} · ${round.status}`);
      },
      onPeer(peer) {
        if (!peer) return;
        openSection('orthogonality');
        toast(`${peer.username} · rank ${peer.rank} · MMC ${fmt(peer.mmc, 4)} · ${nmr(peer.stake)} NMR`);
      },
      onTicker(t, index) {
        toast(`${t.ticker} · signal ${plain(t.signal, 4)}`);
      },
      onHover(info, x, y) {
        const tip = $('#tip');
        if (!info) {
          tip.style.opacity = 0;
          return;
        }
        if (info.kind === 'round') {
          tip.innerHTML = `<b>ROUND ${info.data.number}</b> · ${esc(info.data.status)}`;
        } else if (info.kind === 'peer') {
          tip.innerHTML = `<b>${esc(info.data.username)}</b> · rank ${info.data.rank} · MMC ${fmt(info.data.mmc, 4)}`;
        } else {
          tip.innerHTML = `<b>${esc(info.data.ticker)}</b> · ${plain(info.data.signal, 4)}`;
        }
        tip.style.left = x + 'px';
        tip.style.top = y + 'px';
        tip.style.opacity = 1;
      },
    });
    state.deck.setRounds(state.rounds?.rounds || []);
    state.deck.setPeers((state.ortho?.peers?.scatter || []));
    if (state.preds?.scatter) state.deck.setPredictions(state.preds);
    state.deck.setOrthogonality(state.ortho?.meta?.dissimilarity || 0);
  } catch (err) {
    console.error('deck failed', err);
    toast('3D stage unavailable — panels still live', true);
  }
}

/* ------------------------------------------------------------------ toast */
let toastTimer = null;
function toast(message, bad = false) {
  const el = $('#toast');
  el.textContent = message;
  el.className = 'show' + (bad ? ' bad' : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = ''; }, 4200);
}

/* ------------------------------------------------------------------ jobs */
async function pollJob(id) {
  const log = $('#gen-log');
  let last = 0;
  while (true) {
    let job;
    try {
      job = await getJSON(`/api/jobs/${id}`, 30000);
    } catch (err) {
      log.textContent += '\npoll failed: ' + err.message;
      return;
    }
    const lines = job.log || [];
    if (lines.length !== last) {
      log.textContent = lines.join('\n');
      log.scrollTop = log.scrollHeight;
      last = lines.length;
    }
    if (job.status === 'done' || job.status === 'failed') {
      log.textContent += `\n\n[${job.status.toUpperCase()}] exit ${job.exit_code ?? '--'}`;
      toast(job.status === 'done' ? 'writer finished' : 'writer failed', job.status !== 'done');
      if (job.upload && job.status === 'done') {
        state.deck?.markSubmission(job.round);
        refreshSilent();
      }
      return;
    }
    await new Promise((r) => setTimeout(r, 1400));
  }
}

/* ------------------------------------------------------------------ refresh */
async function refreshSilent() {
  try {
    state.overview = await getJSON('/api/overview', 60000);
    state.round = state.overview?.round?.round || state.round;
    renderHUD();
    renderReadout();
  } catch { /* keep last */ }
  try {
    state.rounds = await getJSON('/api/rounds?limit=14', 60000);
    if (state.deck) state.deck.setRounds(state.rounds.rounds || []);
  } catch { /* keep last */ }
}

/* ------------------------------------------------------------------ init */
async function main() {
  state.bootAt = Date.now();
  mountRail();
  boot.step(0, 'opening channel');

  // Stage 1: enough to fly the deck. Stage 2 streams in behind it.
  await loadGroup(CORE_LOAD, 0);
  state.round = state.overview?.round?.round || state.rounds?.current || null;
  const rounds = state.rounds?.rounds || [];
  state.selectedRound = state.round || (rounds[0]?.number) || null;

  renderHUD();
  renderReadout();
  mountDeck();
  const deep = window.location.hash.slice(1);
  openSection(SECTIONS[deep] ? deep : 'core');
  boot.done();

  // Console collapse.
  $('#console .close')?.addEventListener('click', () => $('#console').classList.add('hidden'));

  window.addEventListener('hashchange', () => {
    const key = window.location.hash.slice(1);
    if (SECTIONS[key] && key !== state.section) openSection(key);
  });

  $('#dl-go')?.addEventListener('click', () => openSection('uplink'));
  $('#dl-notify')?.addEventListener('click', toggleAlerts);
  renderDeadline();
  setInterval(() => { renderDeadline(); maybeAlert(); }, 30000);

  setInterval(tick, 1000);
  setInterval(refreshSilent, 60000);

  loadRest().then(() => {
    renderHUD();
    renderReadout();
    if (state.deck) {
      state.deck.setPeers(state.ortho?.peers?.scatter || []);
      state.deck.setOrthogonality(state.ortho?.meta?.dissimilarity || 0);
      state.deck.setRounds(state.rounds?.rounds || []);
    }
    // One re-render so panels that opened before stage 2 landed get their data.
    openSection(state.section);
  });

  if (state.config?.authenticated) {
    toast('authenticated uplink · uploads enabled server-side');
  } else {
    toast('public read-only mode · no Numerai key on this deployment');
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', main);
} else {
  main();
}
