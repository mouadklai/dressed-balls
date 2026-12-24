/* Small helpers shared by the demonstrations: colours, tooltip, segmented buttons, one SVG plot. */
(function () {
'use strict';
const $ = s => document.querySelector(s), root = document.documentElement;
const css = name => { const d = document.createElement('i'); d.style.color = `var(--${name})`; document.body.append(d); const c = getComputedStyle(d).color.match(/[\d.]+/g).slice(0, 3).map(Number); d.remove(); return c; };
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const RAMPS = {
  light: { solute: ['#dfe3ea', '#eab8ae', '#d8604f', '#b3101c', '#4f060d'], dom: ['#eceef2', '#a9c4de', '#4f8cc4', '#125a9e', '#082f57'], size: ['#d9dce3', '#93b4d6', '#1565b0', '#0a2f56'] },
  dark: { solute: ['#465062', '#6e2531', '#c1303a', '#f07f66', '#ffe6d6'], dom: ['#333c4a', '#1d4a78', '#2f78bd', '#7db4ea', '#e2f0ff'], size: ['#4a5566', '#2b5f95', '#4d94e0', '#d5e8ff'] } };
const isDark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
const cache = {};
function ramp(name) {
  const key = name + isDark(); if (cache[key]) return cache[key];
  const stops = RAMPS[isDark() ? 'dark' : 'light'][name].map(hex), out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) { const x = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)); for (let c = 0; c < 3; c++) out[3 * i + c] = stops[k][c] + (x - k) * (stops[k + 1][c] - stops[k][c]); }
  return cache[key] = out;
}
const rampBar = (name, a, b) => `<span>${a}<i style="background:linear-gradient(90deg,${RAMPS[isDark() ? 'dark' : 'light'][name].join(',')})"></i>${b}</span>`;
const square = (colour, label) => `<span><i class="sq" style="background:${colour}"></i>${label}</span>`;
/* distinct but quiet colours for the cells */
const cellColour = i => { const h = (i * 137.508) % 360, l = [58, 70, 46, 64][i % 4], s = [48, 38, 44, 58][(i >> 2) % 4], a = s / 100 * Math.min(l / 100, 1 - l / 100), f = n => { const k = (n + h / 30) % 12; return Math.round(255 * (l / 100 - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); }; return [f(0), f(8), f(4)]; };
const themed = []; const onTheme = f => themed.push(f);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => themed.forEach(f => f()));
new MutationObserver(() => themed.forEach(f => f())).observe(root, { attributes: true, attributeFilter: ['data-theme'] });

const tip = $('#tip');
function showTip(e, html) { tip.innerHTML = html; tip.hidden = false; const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.transform = `translate(${Math.min(innerWidth - w - 8, Math.max(8, e.clientX + 14))}px,${e.clientY - h - 12 < 4 ? e.clientY + 18 : e.clientY - h - 12}px)`; }
const hideTip = () => { tip.hidden = true; };
function segment(el, attr, f) {
  if (typeof el === 'string') el = $(el);
  el.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; for (const o of el.querySelectorAll('button')) o.setAttribute('aria-pressed', o === b); f(b.dataset[attr]); });
}
const num = (v, d = 0) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (v, d = 1) => (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(v), d) + '%';
const seconds = s => s < 1 ? num(s, 2) + ' s' : s < 100 ? num(s, 1) + ' s' : s < 5400 ? num(s / 60, s < 600 ? 1 : 0) + ' min' : num(s / 3600, 1) + ' h';

/* Plot({x:{min,max,log,ticks,fmt,label}, y:{...}, series:[{name,colour,xy:[[x,y]],dash,width,label}], dots:[{x,y,r,colour,name,label,html,hollow}], marks:[{x|y,label,colour}]}) */
class Plot {
  constructor(el, spec) { this.el = typeof el === 'string' ? $(el) : el; this.spec = spec; new ResizeObserver(() => this.draw()).observe(this.el); onTheme(() => this.draw());
    this.el.addEventListener('pointermove', e => this.hover(e)); this.el.addEventListener('pointerleave', () => { hideTip(); const l = this.el.querySelector('.cross'); if (l) l.setAttribute('visibility', 'hidden'); }); }
  set(spec) { Object.assign(this.spec, spec); this.draw(); }
  draw() {
    const W = this.el.clientWidth, H = this.el.clientHeight, s = this.spec; if (!W || !H) return;
    const m = Object.assign({ l: 52, r: 14, t: 12, b: 42 }, s.margin), scale = (a, lo, hi) => a.log ? v => lo + (Math.log(v / a.min) / Math.log(a.max / a.min)) * (hi - lo) : v => lo + (v - a.min) / (a.max - a.min) * (hi - lo);
    const X = this.X = scale(s.x, m.l, W - m.r), Y = this.Y = scale(s.y, H - m.b, m.t), f = a => a.fmt || (v => v); this.m = m;
    let o = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${s.aria || ''}"><g stroke="var(--line)" stroke-width="1">`;
    for (const t of s.y.ticks) o += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/>`;
    o += '</g>';
    for (const t of s.y.ticks) o += `<text x="${m.l - 8}" y="${Y(t) + 4}" text-anchor="end">${f(s.y)(t)}</text>`;
    for (const t of s.x.ticks) o += `<text x="${X(t)}" y="${H - m.b + 18}" text-anchor="middle">${f(s.x)(t)}</text>`;
    if (s.x.label) o += `<text x="${(m.l + W - m.r) / 2}" y="${H - 5}" text-anchor="middle">${s.x.label}</text>`;
    if (s.y.label) o += `<text x="${m.l - 40}" y="${m.t - 16}">${s.y.label}</text>`;
    for (const k of s.marks || []) o += k.x !== undefined ? `<line x1="${X(k.x)}" x2="${X(k.x)}" y1="${m.t}" y2="${H - m.b}" stroke="${k.colour || 'var(--soft)'}" stroke-dasharray="${k.solid ? '' : '4 4'}"/>${k.label ? `<text x="${X(k.x) + (k.left ? -6 : 6)}" text-anchor="${k.left ? 'end' : 'start'}" y="${m.t + 12}">${k.label}</text>` : ''}` : `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(k.y)}" y2="${Y(k.y)}" stroke="${k.colour || 'var(--ink)'}" stroke-width="1.2"/>`;
    for (const r of s.series || []) {
      if (!r.xy.length) continue;
      o += `<path d="M${r.xy.map(p => X(p[0]).toFixed(1) + ' ' + Math.max(m.t - 6, Math.min(H - m.b, Y(p[1]))).toFixed(1)).join('L')}" fill="none" stroke="${r.colour}" stroke-width="${r.width || 2}" stroke-linejoin="round" ${r.dash ? `stroke-dasharray="${r.dash}"` : ''}/>`;
      if (r.label) { const p = r.at ? r.at(r.xy) : r.xy[r.xy.length - 1], end = X(p[0]) > W - 110; o += `<text class="${r.hot ? 'hot' : 'v'}" x="${X(p[0]) + (end ? -6 : 6)}" y="${Y(p[1]) + (r.dy || -8)}" text-anchor="${end ? 'end' : 'start'}">${r.label}</text>`; }
    }
    this.pts = [];
    for (const d of s.dots || []) {
      const x = X(d.x) + (d.dx || 0), y = Math.max(m.t, Math.min(H - m.b, Y(d.y))); this.pts.push([x, y, d]);
      o += d.bar ? `<line x1="${x - 24}" x2="${x + 24}" y1="${y}" y2="${y}" stroke="${d.colour}" stroke-width="3"/>` : `<circle cx="${x}" cy="${y}" r="${d.r || 5}" fill="${d.colour}" fill-opacity="${d.op || 1}" stroke="var(--bg)" stroke-width="1.5"/>`;
      if (d.label) { const end = x > W - 120 && !d.left ? 1 : d.left; o += `<text class="${d.hot ? 'hot' : 'v'}" x="${x + (end ? -11 : 11)}" y="${y + 4 + (d.dy || 0)}" text-anchor="${end ? 'end' : 'start'}">${d.label}</text>`; }
    }
    this.el.innerHTML = o + `<line class="cross" stroke="var(--soft)" y1="${m.t}" y2="${H - m.b}" visibility="hidden"/></svg>`;
  }
  hover(e) {
    if (!this.X) return;
    const b = this.el.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top, s = this.spec; let best = null, bd = 24 * 24;
    for (const p of this.pts) { const d = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (d < bd && p[2].html) { bd = d; best = p[2]; } }
    if (best) return showTip(e, best.html);
    const cross = this.el.querySelector('.cross');
    if (s.tip && x > this.m.l && x < b.width - this.m.r) {
      const t = (x - this.m.l) / (b.width - this.m.r - this.m.l), v = s.x.log ? s.x.min * (s.x.max / s.x.min) ** t : s.x.min + t * (s.x.max - s.x.min);
      cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
      const rows = s.series.filter(r => r.name && r.xy.length && v <= r.xy[r.xy.length - 1][0]).map(r => { let k = r.xy.findIndex(p => p[0] >= v); const q = r.xy[k], p = r.xy[Math.max(0, k - 1)], w = q[0] > p[0] ? (v - p[0]) / (q[0] - p[0]) : 0; return `${r.name}: <b>${s.tip.y(p[1] + w * (q[1] - p[1]))}</b>`; });
      if (rows.length) return showTip(e, s.tip.x(v) + '<br>' + rows.join('<br>'));
    }
    hideTip(); if (cross) cross.setAttribute('visibility', 'hidden');
  }
}
window.UI = { $, css, ramp, rampBar, square, cellColour, onTheme, showTip, hideTip, segment, num, signed, seconds, Plot, isDark };
for (const b of document.querySelectorAll('[data-copy]')) b.onclick = async () => { const t = $('#' + b.dataset.copy).textContent; try { await navigator.clipboard.writeText(t); } catch { const r = document.createRange(); r.selectNodeContents($('#' + b.dataset.copy)); getSelection().removeAllRanges(); getSelection().addRange(r); document.execCommand('copy'); } b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
const link = (url, text, soon) => url ? `<a href="${url}">${text}</a>` : `<span>${soon}</span>`, S = window.SITE;
$('#links').innerHTML = link(S.code, 'Code on GitHub', 'Code: link coming') + link(S.arxiv, 'Read the paper', 'arXiv link coming soon');
$('#use-links').innerHTML = link(S.code, 'Get the code', 'Code: link coming') + link(S.notebook, 'Open the notebook', 'Notebook: link coming');
document.querySelectorAll('.soil-state').forEach(e => { e.textContent = S.soil; });
$('#code-bib').textContent = `@misc{klai2026dressedballs,
  title  = {Finite volumes on dressed balls: a geometry-first method for transport,
            flow, drainage and reactions in complex pore spaces},
  author = {Klai, Mouad},
  year   = {2026},
  note   = {${S.arxiv ? S.arxiv : 'arXiv preprint, link to be added'}}
}`;
})();
