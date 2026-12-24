/* The hero, the construction in 3D and the four experiments, all on crop A of the soil. */
(function () {
'use strict';
const { $, css, ramp, rampBar, square, cellColour, onTheme, showTip, hideTip, segment, num, signed, seconds, Plot, isDark } = UI;
const soil = Core.openSoil(DB.soil), { N, n, nvox, labels, span, voxel, index, volume, centre, radius } = soil, meta = DB.soil;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches, NONE = 65535, HOUR = 24e-6 ** 2 / 6.7e-10 / 3600;   // one time unit in hours
window.SOIL = soil;
const byCell = Array.from({ length: n }, () => []); for (let k = 0; k < nvox; k++) if (labels[k] !== NONE) byCell[labels[k]].push(k);
const layer = k => (voxel[k] / (N * N)) | 0;

/* colour every voxel from a value per cell (or per voxel) through a ramp */
function shade(view, pane, name, value, { only, alpha = 0 } = {}) {
  const r = ramp(name), off = css('ghost');
  view.paint(pane, o => {
    for (let k = 0, j = 0; k < nvox; k++, j += 4) {
      const v = value(k); if (v < 0 || v !== v) { o[j] = off[0]; o[j + 1] = off[1]; o[j + 2] = off[2]; o[j + 3] = alpha; continue; }
      const i = 3 * Math.min(255, (v * 255) | 0); o[j] = r[i]; o[j + 1] = r[i + 1]; o[j + 2] = r[i + 2]; o[j + 3] = 255;
    }
  });
}
const cellValue = c => k => labels[k] === NONE ? -1 : c[labels[k]];

/* ---------- tracer, shared by the hero and the Peclet experiment ---------- */
const STEPS = 600, PV = 3;
const poreVolume = volume.reduce((a, b) => a + b, 0);
let speed = 0;
function newTracer(pe) {
  const f = soil.flowModel(), inflow = f.inflow.reduce((a, b) => a + b, 0);
  speed = inflow / (N * N * meta.porosity);
  return new Core.Tracer(volume, soil.dressed.graph, f, speed * meta.pore_size / pe, PV * poreVolume / inflow / STEPS);
}

/* ---------- hero ---------- */
{
  const view = new Viewer($('#hero3d'), soil, { yaw: -.5, pitch: .36, zoom: 1.22, spin: still ? 0 : .07 });
  let tr = null, hold = 0, count = 0;
  const show = () => { shade(view, 0, 'solute', cellValue(tr.c)); $('#hero-read').textContent = `${num(tr.steps * PV / STEPS, 2)} pore volumes injected.`; };
  const start = () => { tr = newTracer(10); if (still) for (let i = 0; i < 80; i++) tr.step(); show(); };
  shade(view, 0, 'solute', () => 0);
  view.tick = dt => {
    if (!tr) { if (++count > 2) start(); return; }
    if (still) return;
    if (tr.steps >= 300) { hold += dt; if (hold > 2.5) { tr.reset(); hold = 0; } return; }
    tr.step(); if (tr.steps % 2 === 0) show();
  };
  onTheme(() => tr && show());
}

/* ---------- construction ---------- */
{
  const view = new Viewer($('#build3d'), soil, { labels: false, yaw: -.62, pitch: .4, zoom: 1.15 });
  let stage = 0, chosen = -1;
  const g = soil.dressed.graph, edges = soil.edges;
  const big = radius.reduce((a, r) => Math.max(a, r), 0), units = radius.reduce((a, r) => a + (r < 1.01 ? 1 : 0), 0);
  const text = [
    `<b>57,924 pore voxels.</b> This is what the scanner sees, after each voxel has been called pore or solid. The usual model solves one equation in each of them.`,
    `<b>${num(n)} balls.</b> The largest balls that fit are placed on the skeleton of the pores. What is left uncovered is covered again, with smaller and smaller balls. Here the largest has a radius of ${num(big, 1)} voxels, and ${num(100 * units / n, 0)}% have a radius of one voxel.`,
    `<b>${num(n)} cells.</b> Where balls overlap, the flat plane between them decides. Voxels left in the gaps join a neighbouring cell. The cells now fill the pores exactly. Click on one to see it with its neighbours.`,
    `<b>${num(edges.length / 2)} connections.</b> Two cells exchange mass if they share at least one voxel face. The shared area and the distance between centres are read on the image.`];
  const grey = () => { const c = isDark() ? [150, 157, 168] : [196, 200, 207]; view.paint(0, o => { for (let k = 0; k < nvox; k++) o.set([c[0], c[1], c[2], 255], 4 * k); }); };
  const cells = () => {
    const near = new Set(); if (chosen >= 0) for (let k = g.ptr[chosen]; k < g.ptr[chosen + 1]; k++) near.add(g.col[k]);
    const red = css('red'), blue = css('blue'), pale = isDark() ? [44, 50, 61] : [226, 228, 233];
    view.paint(0, o => { for (let k = 0; k < nvox; k++) { const l = labels[k], c = l === NONE ? pale : chosen < 0 ? cellColour(l) : l === chosen ? red : near.has(l) ? blue : pale; o.set([c[0], c[1], c[2], 255], 4 * k); } });
  };
  const show = () => {
    const p = view.panes[0]; p.mode = ['surface', 'balls', 'surface', 'network'][stage]; p.ballScale = stage === 3 ? .34 : 1; view.smooth = stage === 0 ? 0 : stage === 2 ? .35 : 1;
    if (stage === 0) grey(); else if (stage === 2) cells(); else shade(view, 0, 'size', k => labels[k] === NONE ? -1 : Math.log(radius[labels[k]]) / Math.log(big));
    $('#build-text').innerHTML = text[stage]; $('#build3d').classList.toggle('click', stage === 2);
    const out = $('#build-cell');
    if (stage === 1) out.innerHTML = `<div class="key">${rampBar('size', 'radius 1', `${num(big, 1)} voxels`)}</div>`;
    else if (stage === 2 && chosen >= 0) {
      const m = []; for (let k = g.ptr[chosen]; k < g.ptr[chosen + 1]; k++) m.push([g.col[k], g.val[k]]); m.sort((a, b) => b[1] - a[1]);
      out.innerHTML = `<table><tbody><tr><th>Ball radius</th><td>${num(radius[chosen], 2)} voxels</td></tr><tr><th>Volume of the cell</th><td>${volume[chosen]} voxels</td></tr><tr><th>Neighbours</th><td>${m.length}</td></tr><tr><th>Strongest link, area / distance</th><td>${m.length ? num(m[0][1], 2) : '–'}</td></tr></tbody></table><p style="margin-top:12px">${''}<button type="button" id="build-all">Show all the cells</button></p>`;
      $('#build-all').onclick = () => { chosen = -1; show(); };
    } else out.innerHTML = '';
  };
  view.onPick = p => { if (stage !== 2) return; chosen = p.voxel >= 0 && labels[p.voxel] !== NONE ? labels[p.voxel] : -1; show(); };
  segment('.steps', 's', s => { stage = +s; chosen = -1; show(); });
  $('#build-cut').oninput = e => view.setCut(+e.target.value);
  onTheme(show); show();
}

/* ---------- diffusion: three models, each in its own thread ---------- */
{
  const view = new Viewer($('#diff3d'), soil, { panes: 3, names: ['Voxels', 'Dressed balls', 'Ball network'], zoom: 1.12 }), DT = 50, END = 16000, ball = soil.ballGraph(), HEAD = [['Voxels', nvox, 'unknowns, the reference'], ['Dressed balls', n, 'unknowns, nothing fitted'], ['Ball network', ball.graph.n, 'unknowns, one factor fitted']];
  $('#diff-heads').innerHTML = HEAD.map(h => `<span><b>${h[0]}</b>${num(h[1])} ${h[2]}</span>`).join('');
  const job = `${Core.workerSource}
    let sim; onmessage=e=>{const m=e.data; if(m.model){const g=new Core.Graph(m.model.n,m.model.edges,m.model.trans); sim=new Core.Diffusion({graph:g,volume:m.model.volume,lo:m.model.lo,hi:m.model.hi});}
    if(m.reset) sim.reset(); if(m.step){ sim.step(m.dt); postMessage({run:m.run,c:Float32Array.from(sim.c),t:sim.t,out:sim.out,ms:sim.ms}); }}`;
  const url = URL.createObjectURL(new Blob([job], { type: 'text/javascript' }));
  const COLOUR = ['var(--ink)', 'var(--red)', 'var(--blue)'], NAME = ['Voxels', 'Dressed balls', 'Ball network'];
  let sims = null, run = 0, playing = true, mode = 'sync', opened = false;
  const errors = [[], [], []], last = () => sims.map(s => s.t);
  const plotErr = new Plot('#diff-err', { aria: 'Field difference with the voxels against time', x: { min: 0, max: END * HOUR, ticks: [0, 1, 2, 3], label: 'time (hours)' }, y: { min: 0, max: .5, ticks: [0, .1, .2, .3, .4, .5], fmt: v => Math.round(v * 100) + '%' }, series: [], margin: { l: 44 }, tip: { x: v => num(v, 2) + ' h', y: v => num(100 * v, 1) + '%' } });
  const plotOut = new Plot('#diff-out', { aria: 'Cumulative flux through the outlet', x: { min: 0, max: END * HOUR, ticks: [0, 1, 2, 3], label: 'time (hours)' }, y: { min: 0, max: 16000, ticks: [0, 4000, 8000, 12000, 16000], fmt: v => num(v / 1000) }, series: [], margin: { l: 34 }, tip: { x: v => num(v, 2) + ' h', y: v => num(v / 1000, 2) + ' thousand voxel volumes at c = 1' } });
  function boot() {
    const v = soil.voxels(), models = [v, soil.dressed, ball];
    sims = models.map((m, i) => {
      const w = new Worker(url), s = { w, i, busy: false, t: 0, ms: 0, out: [[0, 0]], c: new Float32Array(m.graph.n) };
      w.postMessage({ model: { n: m.graph.n, edges: m.graph.edges, trans: m.graph.trans, volume: m.volume, lo: m.lo, hi: m.hi } });
      w.onmessage = e => { s.busy = false; if (e.data.run !== run) return; s.c = e.data.c; s.t = e.data.t; s.ms = e.data.ms; s.out.push([s.t * HOUR, e.data.out]); s.fresh = true; };
      return s;
    });
  }
  const idOf = [k => k, k => labels[k], k => labels[k] === NONE ? -1 : ball.toBall[labels[k]]];
  function draw(i) { const c = sims[i].c, id = idOf[i]; shade(view, i, 'solute', k => { if (!span[k]) return -1; const q = id(k); return q < 0 || q === NONE ? -1 : c[q]; }, { alpha: 0 }); }
  function compare() {
    if (sims.some(s => s.t !== sims[0].t) || !sims[0].t) return;
    for (const i of [1, 2]) { let a = 0, b = 0; const c = sims[i].c, r = sims[0].c, id = idOf[i]; for (let k = 0; k < nvox; k++) if (span[k]) { const q = id(k); if (q < 0 || q === NONE) continue; a += (c[q] - r[k]) ** 2; b += r[k] ** 2; } errors[i].push([sims[0].t * HOUR, Math.sqrt(a / b)]); }
  }
  function charts() {
    plotErr.set({ series: [1, 2].map(i => ({ name: NAME[i], colour: COLOUR[i], xy: errors[i], label: errors[i].length > 4 ? NAME[i] : '', hot: i === 1, at: xy => xy[Math.min(xy.length - 1, i === 1 ? 170 : 36)], dy: i === 1 ? -10 : -12 })) });
    plotOut.set({ series: [0, 2, 1].map(i => ({ name: NAME[i], colour: COLOUR[i], xy: sims[i].out })) });
    const max = Math.max(...sims.map(s => s.ms), 1);
    $('#diff-time').innerHTML = sims.map((s, i) => `<div><span class="t"><span>${NAME[i]}</span><b>${num(s.ms / 1000, 2)} s</b></span><span class="b"><i style="width:${100 * s.ms / max}%;background:${COLOUR[i]}"></i></span></div>`).join('') +
      `<span class="readout">${mode === 'race' ? sims.map((s, i) => `${NAME[i]}: ${num(s.t * HOUR, 1)} h simulated`).join('<br>') : `${num(sims[0].t * HOUR, 2)} of ${num(END * HOUR, 1)} hours simulated`}${sims[1].ms && sims[0].t === sims[1].t ? `<br>The voxels take <b>${num(sims[0].ms / sims[1].ms, 0)} times</b> longer than the dressed balls on this device.` : ''}</span>`;
  }
  const reset = () => { run++; for (const s of sims) { s.w.postMessage({ reset: true }); s.t = 0; s.ms = 0; s.out = [[0, 0]]; s.c = new Float32Array(s.c.length); s.fresh = true; } errors.forEach(e => { e.length = 0; }); };
  const play = on => { playing = on; $('#diff-run').textContent = on ? 'Pause' : 'Run'; };
  view.tick = () => {
    if (!opened) { opened = true; boot(); sims.forEach((s, i) => draw(i)); charts(); return; }
    let changed = false; const arrived = sims.every(s => !s.busy);
    if (mode === 'sync') { if (arrived && sims.every(s => s.fresh)) { compare(); changed = true; } }
    else changed = sims.some(s => s.fresh);
    if (changed) { sims.forEach((s, i) => { if (s.fresh) { draw(i); s.fresh = false; } }); charts(); }
    if (!playing) return;
    if (sims.every(s => s.t >= END)) return play(false);
    for (const s of sims) if (!s.busy && s.t < END && (mode === 'race' ? !s.fresh : arrived && !s.fresh)) { s.busy = true; s.w.postMessage({ step: true, dt: DT, run }); }
  };
  $('#diff-run').onclick = () => { if (!playing && sims && sims.every(s => s.t >= END)) reset(); play(!playing); };
  $('#diff-reset').onclick = () => { reset(); play(true); };
  segment('#diff-mode', 'm', m => { mode = m; reset(); play(true); });
  $('#diff-cut').oninput = e => view.setCut(+e.target.value);
  const key = () => { $('#diff-key').innerHTML = rampBar('solute', 'concentration 0', '1'); if (sims) sims.forEach((s, i) => draw(i)); }; onTheme(key); key();
  view.onHover = e => { if (!sims) return; const p = view.pick(e); if (p.voxel < 0 || !span[p.voxel]) return hideTip(); const vals = sims.map((s, i) => { const q = idOf[i](p.voxel); return q < 0 ? '–' : num(s.c[q], 3); }); showTip(e, NAME.map((a, i) => `${a}: <b>${vals[i]}</b>`).join('<br>')); };
  view.onLeave = hideTip;
}

/* ---------- flow and tracer ---------- */
{
  const view = new Viewer($('#tr3d'), soil, { yaw: -.5, zoom: 1.02 }), CK = meta.check;
  let tr = null, pe = 10, curve = [], by = 'tracer', playing = true, through = null;
  const saved = p => meta.transport[p].voxel.map((c, k) => [k * 4 * PV / STEPS, c]);
  const plot = new Plot('#tr-chart', { aria: 'Outlet concentration against pore volumes injected', x: { min: 0, max: 1.5, ticks: [0, .25, .5, .75, 1, 1.25, 1.5], label: 'pore volumes injected' }, y: { min: 0, max: 1, ticks: [0, .25, .5, .75, 1] }, series: [], margin: { l: 42 }, tip: { x: v => num(v, 2) + ' pore volumes', y: v => num(v, 3) } });
  const chart = () => { const near = [1, 10, 100].find(p => Math.abs(Math.log10(pe / p)) < .02);
    plot.set({ series: [1, 10, 100].map((p, i) => ({ name: `Voxels, Pe ${p}`, colour: near === p ? 'var(--ink)' : 'var(--ghost)', width: near === p ? 2.2 : 1.4, dash: near === p ? '' : '5 4', xy: saved(p).filter(q => q[0] <= 1.5), label: near === p || !near ? `voxels, Pe ${p}` : '', at: xy => xy[[60, 34, 22][i]], dy: near === p ? 22 : [22, 22, 22][i] })).concat({ name: 'Dressed balls, now', colour: 'var(--red)', width: 2.6, xy: curve, label: curve.length > 20 ? 'dressed balls' : '', hot: true, at: xy => xy[Math.min(xy.length - 1, 50)], dy: -12 }) }); };
  const read = () => {
    const near = [1, 10, 100].find(p => Math.abs(Math.log10(pe / p)) < .02), half = curve.findIndex(c => c[1] >= .5);
    let t = `<p>Permeability from the cells: <b>${num(CK.K * 576e-12 / 9.869e-13, 1)} darcy</b>. Voxel Stokes flow: <b>${num(CK.K_stokes * 576e-12 / 9.869e-13, 1)} darcy</b>. Difference <b>${signed(100 * (CK.K / CK.K_stokes - 1))}</b>.</p>`;
    if (half > 0) t += `<p>Half of the inlet concentration arrives after <b>${num(curve[half][0], 2)}</b> pore volumes.</p>`;
    if (near && curve.length > 200) { const v = saved(near); let s = 0, m = 0; for (const [x, c] of curve) { const k = Math.round(x / (4 * PV / STEPS)); if (Math.abs(x - v[k][0]) < 1e-9) { s += Math.abs(c - v[k][1]); m++; } } t += `<p>Mean difference with the voxel curve so far: <b>${num(100 * s / m, 2)}%</b> of the inlet concentration.</p>`; }
    $('#tr-read').innerHTML = t;
  };
  const show = () => {
    const f = soil.flowModel();
    if (by === 'tracer') { shade(view, 0, 'solute', cellValue(tr.c)); $('#tr-key').innerHTML = rampBar('solute', 'concentration 0', '1'); }
    else if (by === 'pressure') { shade(view, 0, 'dom', cellValue(f.p)); $('#tr-key').innerHTML = rampBar('dom', 'pressure at the outlet', 'at the inlet'); }
    else {
      if (!through) { const q = new Float64Array(n); for (let k = 0; k < f.Q.length; k++) { q[soil.edges[2 * k]] += Math.abs(f.Q[k]) / 2; q[soil.edges[2 * k + 1]] += Math.abs(f.Q[k]) / 2; } through = q.map(v => Math.max(0, Math.min(1, 1 + Math.log10(Math.max(v / f.total, 1e-9)) / 4))); }
      shade(view, 0, 'dom', cellValue(through)); $('#tr-key').innerHTML = rampBar('dom', 'less than 1/10,000 of the flow in the cell', 'all of it');
    }
  };
  const restart = () => { tr = newTracer(pe); curve = [[0, 0]]; show(); chart(); read(); };
  const play = on => { playing = on; $('#tr-run').textContent = on ? 'Pause' : 'Run'; };
  view.tick = () => {
    if (!tr) return restart();
    if (!playing) return; if (tr.steps >= STEPS / 2) return play(false);
    for (let i = 0; i < 2; i++) { tr.step(); curve.push([tr.steps * PV / STEPS, tr.outlet()]); }
    if (by === 'tracer') show(); if (tr.steps % 6 === 0 || tr.steps >= STEPS / 2) { chart(); read(); }
  };
  $('#tr-run').onclick = () => { if (!playing && tr && tr.steps >= STEPS / 2) restart(); play(!playing); };
  $('#tr-reset').onclick = () => { restart(); play(true); };
  $('#tr-pe').oninput = e => { pe = 10 ** +e.target.value; $('#tr-pe-out').textContent = pe < 10 ? num(pe, 1).replace(/\.0$/, '') : num(pe); restart(); play(true); };
  segment('#tr-show', 'c', c => { by = c; show(); }); onTheme(() => tr && show());
}

/* ---------- drainage ---------- */
{
  const d = meta.drain, view = new Viewer($('#dr3d'), soil, { panes: 2, names: ['Voxels', 'Dressed balls'], zoom: 1.12 }), step = [Core.decode(d.vox), Core.decode(d.sub)], sw = [d.s_vox, d.s_sub].map(s => s.map(v => 1 - v));
  view.panes.forEach(p => { p.ghost = true; });
  const kPa = d.radii.map(r => 2 * .072 / (r * 24e-6) / 1000);
  const plot = new Plot('#dr-chart', { aria: 'Water saturation against suction', x: { min: kPa[0] * .95, max: kPa[23] * 1.05, log: true, ticks: [1, 2, 3, 4, 6].filter(t => t > kPa[0]), label: 'suction (kPa)' }, y: { min: 0, max: 1, ticks: [0, .25, .5, .75, 1], fmt: v => Math.round(100 * v) + '%' }, series: [], margin: { l: 48 }, tip: { x: v => num(v, 1) + ' kPa', y: v => num(100 * v, 0) + '%' } });
  let k = 14;
  const show = () => {
    const air = css('ochre'), water = css('blue');
    let both = 0, any = 0;
    for (let v = 0; v < nvox; v++) { const a = step[0][v] <= k, b = step[1][v] <= k; both += a && b; any += a || b; }
    step.forEach((s, p) => view.paint(p, o => { for (let v = 0; v < nvox; v++) { const a = s[v] <= k, c = a ? air : water; o.set([c[0], c[1], c[2], a ? 255 : 58], 4 * v); } }));
    $('#dr-out').textContent = `${num(kPa[k], 1)} kPa`;
    plot.set({ series: [['Voxels', 'var(--ink)', 0], ['Dressed balls', 'var(--red)', 1]].map(([name, colour, i]) => ({ name, colour, xy: kPa.map((x, j) => [x, sw[i][j]]), label: name.toLowerCase(), hot: i === 1, at: xy => xy[i ? 21 : 20], dy: i ? -14 : 26 })), marks: [{ x: kPa[k], colour: 'var(--soft)' }] });
    $('#dr-read').innerHTML = `<p>Air enters pores wider than <b>${num(2 * d.radii[k] * 24)} µm</b>. Water left: <b>${num(100 * sw[0][k])}%</b> on the voxels, <b>${num(100 * sw[1][k])}%</b> on the dressed balls.</p>` + (any ? `<p>Of the voxels filled with air in either model, <b>${num(100 * both / any)}%</b> are filled in both.</p>` : '<p>No pore is wide enough yet.</p>') + `<p>Mean difference along the whole curve: <b>${num(100 * d.mae, 0)}%</b> of the pore volume. On the larger crop C it is 1.4%.</p>`;
    $('#dr-key').innerHTML = square('var(--ochre)', 'air') + square('var(--blue)', 'water (transparent)');
  };
  $('#dr-step').oninput = e => { k = +e.target.value; show(); }; onTheme(show); show();
}

/* ---------- microbes ---------- */
{
  const host = $('#bio3d'), view = new Viewer(host, soil, { labels: false, zoom: 1.12 }), TOTAL = 5760, SIZE = 52000; host.classList.add('click');
  const bio = new Core.Microbes(volume, soil.dressed.graph); let spots = [], series = [], playing = false; const marks = [];
  const names = [['dom', 'dissolved matter', 'var(--blue)'], ['bio', 'living bacteria', 'var(--red)'], ['co2', 'CO₂', 'var(--ink)'], ['som', 'dead matter', 'var(--ochre)']];
  const plot = new Plot('#bio-chart', { aria: 'Carbon pools against time', x: { min: 0, max: 48, ticks: [0, 12, 24, 36, 48], label: 'time (hours)' }, y: { min: 0, max: .8, ticks: [0, .2, .4, .6, .8], fmt: v => num(v, 1) }, series: [], margin: { l: 42 }, tip: { x: v => num(v, 1) + ' h', y: v => num(v, 3) + ' µg' } });
  const paint = () => shade(view, 0, 'dom', cellValue(bio.c.map(c => c / Core.BIO.domPerVoxel * .999)));
  const chart = () => {
    plot.set({ series: names.map(([key, name, colour]) => ({ name, colour, xy: series.map(s => [s.t, s[key]]) })) });
    const e = series[series.length - 1], dom0 = series[0].dom;
    $('#bio-read').innerHTML = `<div class="key">${names.map(q => square(q[2], q[1])).join('')}</div>` + (spots.length ? `<p><b>${spots.length}</b> ${spots.length > 1 ? 'colonies' : 'colony'}, <b>${num(e.t, 1)} hours</b>. Dissolved matter used: <b>${num(100 * (1 - e.dom / dom0), e.dom / dom0 > .95 ? 1 : 0)}%</b>. CO₂ released: <b>${e.co2 < .01 ? num(1000 * e.co2, 2) + ' ng' : num(e.co2, 3) + ' µg'}</b> of carbon.</p>` : '<p>Click on the pores to place a colony, or scatter 20 of them.</p>');
  };
  const record = () => { const t = bio.totals(); series.push({ t: bio.t * 24, ...t }); };
  const reset = () => { const u = bio.uptake; bio.reset(); bio.uptake = u; spots.forEach(s => bio.inoculate(s.cell, SIZE)); series = []; record(); paint(); chart(); };
  const add = v => { if (labels[v] === NONE || spots.length >= 60) return; spots.push({ cell: labels[v], voxel: v }); };
  const place = () => {                 // rings that follow the colonies on screen
    while (marks.length < spots.length) { const m = document.createElement('span'); m.className = 'mark'; host.append(m); marks.push(m); } while (marks.length > spots.length) marks.pop().remove();
    if (view.dead || !view.canvas.width) return;
    const [V, P] = view.matrices(view.canvas.width, view.canvas.height);
    spots.forEach((s, i) => { const q = [0, 1, 2].map(a => centre[3 * s.cell + a] + .5 - N / 2), e = [0, 1, 2].map(r => V[r] * q[0] + V[4 + r] * q[1] + V[8 + r] * q[2] + V[12 + r]); marks[i].style.transform = `translate(${((P[0] * e[0] / -e[2]) * .5 + .5) * host.clientWidth}px,${(.5 - (P[5] * e[1] / -e[2]) * .5) * host.clientHeight}px)`; });
  };
  const render = view.render.bind(view); view.render = () => { render(); place(); };
  const play = on => { playing = on; $('#bio-run').textContent = on ? 'Pause' : bio.t > 0 && bio.t < 1.999 ? 'Continue' : 'Run two days'; };
  let seed = 7; const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const main = []; for (let k = 0; k < nvox; k++) if (span[k] && labels[k] !== NONE) main.push(k);
  const scatter = () => { spots = []; while (spots.length < 20) add(main[(random() * main.length) | 0]); reset(); };
  view.tick = dt => {
    if (!playing) return;
    const stop = performance.now() + Math.max(11, 600 * dt); let k = 0;
    while (performance.now() < stop && bio.t < 2 - 1e-9 && k < 40) { bio.step(); if (Math.round(bio.t * 2880) % 48 === 0) record(); k++; }
    paint(); if (bio.t >= 2 - 1e-9) { play(false); } chart();
  };
  view.onPick = p => { if (p.voxel < 0 || labels[p.voxel] === NONE) return; if (bio.t > 0 && !playing) { spots.push({ cell: labels[p.voxel], voxel: p.voxel }); reset(); } else { add(p.voxel); bio.inoculate(labels[p.voxel], SIZE); if (!playing) { series = []; record(); } } chart(); view.dirty = true; };
  view.onHover = e => { const p = view.pick(e); if (p.voxel < 0 || labels[p.voxel] === NONE) return hideTip(); showTip(e, `Dissolved matter: <b>${num(100 * bio.c[labels[p.voxel]] / Core.BIO.domPerVoxel)}%</b> of the start`); }; view.onLeave = hideTip;
  $('#bio-run').onclick = () => { if (!spots.length) scatter(); if (bio.t >= 2 - 1e-9) reset(); play(!playing); };
  $('#bio-scatter').onclick = () => { scatter(); play(true); };
  $('#bio-one').onclick = () => { const o = main[(random() * main.length) | 0], c = labels[o], near = main.map(v => [v, [0, 1, 2].reduce((s, a) => s + (centre[3 * labels[v] + a] - centre[3 * c + a]) ** 2, 0)]).sort((a, b) => a[1] - b[1]); spots = []; for (let i = 0; spots.length < 20; i += 9) add(near[i][0]); reset(); play(true); };
  $('#bio-clear').onclick = () => { spots = []; play(false); reset(); };
  $('#bio-rate').oninput = e => { bio.uptake = +e.target.value; $('#bio-rate-out').textContent = num(bio.uptake, 1).replace('.0', ''); };
  $('#bio-key').innerHTML = rampBar('dom', 'used up', 'intact');
  onTheme(() => { paint(); $('#bio-key').innerHTML = rampBar('dom', 'used up', 'intact'); });
  scatter(); play(false);
}
})();
