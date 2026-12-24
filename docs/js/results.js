/* Charts of the saved results of the paper. */
(function () {
'use strict';
const { $, css, ramp, rampBar, square, cellColour, onTheme, segment, num, signed, seconds, Plot, isDark } = UI, D = DB.numbers;
const mean = a => a.reduce((s, v) => s + v, 0) / a.length, pc = v => v >= .1 ? num(100 * v) + '%' : num(100 * v, 1) + '%';

/* ---------- accuracy against time ---------- */
{
  const TABS = { diffusion: ['Diffusion', 'Error of the concentration field at t = 8000, crop C.'], flow: ['Flow', 'Mean error of the permeability over seven soil blocks; time on crop C.'], transport: ['Transport', 'Mean difference of the outlet concentration at Pe = 10, crop C. The voxel time includes the Stokes flow.'], drainage: ['Drainage', 'Mean error of the saturation along the drainage curve, crop C.'], decomposition: ['Decomposition', 'Error of the CO₂ after two days, against lattice Boltzmann, crop S. The dressed balls and the reference share a time-splitting error that partly cancels, so 0.2% flatters the method; at an equal time step it is within 1% of the voxels.'] };
  const LABEL = { voxel: 'voxels', LBM: 'lattice Boltzmann', VGA_chol: 'voxel graph', stokes: 'voxel Stokes', morphology: 'voxels', dressed: 'dressed balls', balls_D: 'dressed balls', S_sub: 'dressed balls', dressed_chol: 'dressed balls', calib: 'dressed balls', S_cell: 'dressed, trapping on cells', balls_T: 'throat law', throat: 'throat law', chareyre: 'hydraulic radius law', darcy: 'dressed, λ = 1', graph: 'ball network', S_graph: 'ball network', graph_HP: 'ball network', graph_cal: 'calibrated ball network', PNM: 'pore network', regions: 'skeleton regions' };
  const OURS = ['dressed', 'balls_D', 'S_sub', 'dressed_chol', 'calib'], REF = ['voxel', 'LBM', 'VGA_chol', 'stokes', 'morphology'], NUDGE = { graph: -9, graph_cal: 13, throat: -13, darcy: -14, chareyre: 14, S_cell: 13, PNM: -10, regions: -12 };
  const plot = new Plot('#acc-chart', { aria: 'Error against computing time', x: { min: .05, max: 6000, log: true, ticks: [.1, 1, 10, 100, 1000], fmt: v => v < 60 ? v + ' s' : v === 100 ? '100 s' : '1,000 s', label: 'computing time on the author’s laptop' }, y: { min: .0005, max: 3, log: true, ticks: [.001, .01, .1, 1], fmt: v => 100 * v + '%' }, margin: { l: 58, r: 20 } });
  const show = k => {
    plot.set({ dots: D.points[k].map(([m, t, e]) => { const zero = e < .0008, ours = OURS.includes(m); return { x: t, y: zero ? .0006 : e, r: ours ? 9 : 6, colour: ours ? 'var(--red)' : REF.includes(m) ? 'var(--ink)' : 'var(--grey)', label: LABEL[m], hot: ours, left: t > 600, dy: NUDGE[m] || (m === 'LBM' && k === 'diffusion' ? -20 : 0), html: `<b>${LABEL[m]}</b><br>${seconds(t)}<br>${e ? 'error ' + pc(e) : 'the reference'}` }; }), marks: [{ x: D.build_C, label: 'building the cells, once', colour: 'var(--red)' }] });
    $('#acc-text').textContent = TABS[k][1] + ' The reference sits on the bottom line.';
  };
  $('#acc-tabs').innerHTML = Object.entries(TABS).map(([k, v], i) => `<button type="button" data-k="${k}" aria-pressed="${!i}">${v[0]}</button>`).join(''); segment('#acc-tabs', 'k', show); show('diffusion');
}

/* ---------- effective diffusivity, 26 cases ---------- */
{
  const M = [['dressed', 'Dressed balls', 'var(--red)', 3], ['regions', 'Skeleton regions, raw', 'var(--ochre)', 5], ['graph', 'Ball network, raw', 'var(--blue)', 4]];
  new Plot('#deff-chart', { aria: 'Effective diffusivity divided by the voxel value', x: { min: -.6, max: 25.6, ticks: D.deff.map((c, i) => i).filter(i => !i || D.deff[i][0] !== D.deff[i - 1][0]), fmt: i => D.deff[i][0], label: 'soil block, one mark for each connected axis' }, y: { min: .7, max: 30, log: true, ticks: [1, 2, 5, 10, 20], fmt: v => '× ' + v }, margin: { l: 48, r: 16, t: 22 }, marks: [{ y: 1 }],
    dots: M.flatMap(([k, name, colour, col]) => D.deff.map((c, i) => ({ x: i, y: c[col], colour, r: 5, html: `<b>${name}</b><br>block ${c[0]}, axis x<sub>${c[1]}</sub><br>${k === 'dressed' ? signed(100 * (c[col] - 1)) : num(c[col], 1) + ' times the voxel value'}` }))) });
  const key = document.createElement('div'); key.className = 'key'; key.innerHTML = M.map(m => square(m[2], m[1])).join('') + '<span>line at 1: the voxel value</span>'; $('#deff-chart').after(key);
}

/* ---------- decomposition: swipe ---------- */
{
  const d = DB.decomp, S = d.N, K = 5, cv = $('#sw-canvas'), ctx = cv.getContext('2d'); cv.width = cv.height = S * K;
  const mask = Core.bits(d.mask, S * S), field = k => (field[k] = field[k] || Core.decode(d.fields[k])), NAME = { dressed: 'Dressed balls', graph: 'Calibrated ball network', regions: 'Skeleton regions', VGA: 'Voxel graph' };
  const small = document.createElement('canvas'); small.width = small.height = S; const sc = small.getContext('2d'); let model = 'dressed', time = '0.5', diff = false;
  const image = f => { const im = sc.createImageData(S, S), solid = isDark() ? [70, 76, 87] : [204, 202, 196]; for (let i = 0; i < S * S; i++) im.data.set([...(mask[i] ? f(i) : solid), 255], 4 * i); sc.putImageData(im, 0, 0); return small; };
  const draw = () => {
    const a = field(`${model}_${time}`), b = field(`LBM_${time}`), r = ramp('dom'), of = c => i => [r[3 * c[i]], r[3 * c[i] + 1], r[3 * c[i] + 2]], x = $('#sw-pos').value / 100 * S * K, open = css('card'), red = css('red'), blue = css('blue');
    ctx.imageSmoothingEnabled = false;
    if (diff) { ctx.drawImage(image(i => { const e = Math.max(-1, Math.min(1, (a[i] - b[i]) / 254 / .3)), t = Math.abs(e), p = e > 0 ? red : blue; return p.map((v, k) => Math.round(open[k] * (1 - t) + v * t)); }), 0, 0, S * K, S * K); }
    else {
      ctx.drawImage(image(of(b)), 0, 0, S * K, S * K); ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, S * K); ctx.clip(); ctx.drawImage(image(of(a)), 0, 0, S * K, S * K); ctx.restore();
      ctx.fillStyle = `rgb(${red})`; ctx.fillRect(x - 1.5, 0, 3, S * K); ctx.beginPath(); ctx.arc(x, S * K / 2, 13, 0, 7); ctx.fill();
    }
    ctx.strokeStyle = `rgb(${red})`; ctx.lineWidth = 2.5; for (const [y, z] of d.spots) { ctx.beginPath(); ctx.arc((z + .5) * K, (y + .5) * K, 7, 0, 7); ctx.stroke(); }
    $('#sw-l').textContent = diff ? NAME[model] + ' minus lattice Boltzmann' : NAME[model]; document.querySelector('#sw-box .tag.r').hidden = diff;
    $('#sw-key').innerHTML = (diff ? square('var(--blue)', 'too low') + square('var(--red)', 'too high') + '<span>full colour: 30% of the start</span>' : rampBar('dom', 'used up', 'intact')) + '<span>rings: bacteria within two slices</span>';
    $('#sw-stats').innerHTML = `<div class="big3"><div><b>${pc(d.errors[`${model}_${time}`])}</b>difference of the field on this slice</div><div><b>${signed(100 * (d.co2[model] / d.co2.LBM - 1))}</b>CO₂ after two days</div><div><b>${seconds(d.wall[model])}</b>for the two days, against ${seconds(d.wall.LBM)}</div></div><h4>Difference of the field at this time, all models</h4><div class="hbars">${['VGA', 'dressed', 'graph', 'regions'].map(m => { const e = d.errors[`${m}_${time}`]; return `<div><span class="t"><span>${NAME[m]}, ${num(d.n[m])} unknowns</span><b>${pc(e)}</b></span><span class="b"><i style="width:${Math.max(.4, 100 * e / .46)}%;background:var(--${{ VGA: 'ink', dressed: 'red', graph: 'blue', regions: 'ochre' }[m]})"></i></span></div>`; }).join('')}</div>`;
  };
  $('#sw-model').onchange = e => { model = e.target.value; draw(); }; segment('#sw-time', 't', t => { time = t; draw(); }); $('#sw-diff').onchange = e => { diff = e.target.checked; draw(); }; $('#sw-pos').oninput = draw; onTheme(draw); draw();
}

/* ---------- sandstone ---------- */
{
  const s = DB.sandstone, cv = $('#sa-canvas'), ctx = cv.getContext('2d'); cv.width = cv.height = 750;
  const T = [['LR_vox', '6 µm voxels', '6 µm scan, one unknown per voxel'], ['LR_r1', '6 µm, cells', '6 µm scan, dressed cells, r<sub>min</sub> = 1'], ['HR_r1', '2 µm, r 1', '2 µm scan, dressed cells, r<sub>min</sub> = 1'], ['HR_r2', '2 µm, r 2', '2 µm scan, dressed cells, r<sub>min</sub> = 2'], ['HR_r3', '2 µm, r 3', '2 µm scan, dressed cells, r<sub>min</sub> = 3']]; let on = 'HR_r3', what = 'deff';
  const pic = {}; for (const k in s.cells) pic[k] = { n: s.cells[k].n, c: Core.decode(s.cells[k].cells) }; const grey = { n: 50, g: Core.decode(s.grey_LR) };
  const plot = new Plot('#sa-chart', { aria: 'Errors against the 2 micrometre voxels', x: { min: -.5, max: 4.5, ticks: [0, 1, 2, 3, 4], fmt: i => T[i][1] }, y: {}, margin: { l: 58, r: 8, b: 30, t: 14 } });
  const draw = () => {
    const cell = pic[on], n = cell ? cell.n : grey.n, c = document.createElement('canvas'); c.width = c.height = n; const x = c.getContext('2d'), im = x.createImageData(n, n), solid = isDark() ? [70, 76, 87] : [204, 202, 196];
    for (let i = 0; i < n * n; i++) { const v = cell ? (cell.c[i] ? cellColour(cell.c[i] * 7) : solid) : [grey.g[i], grey.g[i], grey.g[i]]; im.data.set([...v, 255], 4 * i); }
    x.putImageData(im, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(c, 0, 0, 750, 750);
    const m = s.models[on], e = m.deff.map(v => 100 * v), lo = Math.min(...e), hi = Math.max(...e);
    $('#sa-read').innerHTML = `<p>${T.find(t => t[0] === on)[2]}</p><div class="big3"><div><b>${num(m.n)}</b>unknowns in a 0.45 mm block, on average</div><div><b>${signed(mean(e))}</b>mean error of D<sub>eff</sub>, from ${signed(lo, 0)} to ${signed(hi, 0)}</div><div><b>${signed(100 * mean(m.K), 0)}</b>mean error of the permeability</div></div>`;
    const K = what === 'K', all = T.flatMap(([k], i) => s.models[k][what].map((v, j) => ({ x: i, dx: ((j * 7) % 11 - 5) * 3, y: 100 * v, r: 4.5, op: k === on ? 1 : .45, colour: k === 'LR_vox' ? 'var(--ink)' : 'var(--red)', html: `${T[i][1]}: <b>${signed(100 * v)}</b>` })).concat({ x: i, y: 100 * mean(s.models[k][what]), bar: true, colour: 'var(--ink)' }));
    plot.set({ dots: all, marks: [{ y: 0 }], y: K ? { min: -20, max: 120, ticks: [0, 40, 80, 120], fmt: v => signed(v, 0) } : { min: -25, max: 10, ticks: [-20, -10, 0, 10], fmt: v => v ? signed(v, 0) : '0' }, x: Object.assign(plot.spec.x, { fmt: i => $('#sa-chart').clientWidth < 460 ? T[i][1].replace(' voxels', '').replace(', cells', ' r 1').replace(', ', ' ') : T[i][1] }) });
  };
  $('#sa-tabs').innerHTML = T.map(t => `<button type="button" data-k="${t[0]}" aria-pressed="${t[0] === on}">${t[1].replace(/r (\d)/, 'r<sub>min</sub> = $1')}</button>`).join('');
  segment('#sa-tabs', 'k', k => { on = k; draw(); }); segment('#sa-what', 'q', q => { what = q; draw(); }); onTheme(draw); draw();
}

/* ---------- cost ---------- */
{
  const B = D.bench, SET = { soil: [['Voxels', 'soil_C_128_voxel', 'ink'], ['Dressed balls', 'soil_C_128_dressed_r1', 'red']], rock: [['Voxels', 'benth_HR_block_225_voxel', 'ink'], ['Dressed balls, r<sub>min</sub> = 1', 'benth_HR_block_225_dressed_r1', 'red'], ['Dressed balls, r<sub>min</sub> = 2', 'benth_HR_block_225_dressed_r2', 'red']] }; let img = 'soil', kind = 'each';
  const draw = () => {
    const runs = Math.round(10 ** +$('#co-n').value), rows = SET[img].map(([name, k, c]) => ({ name, c, n: B[k].n, once: B[k].once, run: runs * B[k][kind], each: B[k][kind] })), max = Math.max(...rows.map(r => r.once + r.run)); $('#co-n-out').textContent = num(runs);
    $('#co-bars').innerHTML = rows.map(r => `<div><span class="t"><span>${r.name}, ${num(r.n)} unknowns</span><b>${seconds(r.once + r.run)}</b></span><span class="b"><i style="width:${100 * r.once / max}%;background:var(--ghost);border-radius:0"></i><i style="width:${100 * r.run / max}%;background:var(--${r.c})"></i></span></div>`).join('') + `<span class="key">${square('var(--ghost)', 'building, once')}${square('var(--ink)', 'runs on the voxels')}${square('var(--red)', 'runs on the dressed balls')}</span>`;
    const v = rows[0], d = rows[1], even = Math.max(1, Math.ceil((d.once - v.once) / (v.each - d.each) - 1e-9)), tv = v.once + v.run, td = d.once + d.run, what = kind === 'each' ? 'transient run' : 'steady solve';
    $('#co-text').innerHTML = (td < tv ? `The dressed balls are <b>${num(tv / td, tv / td < 10 ? 1 : 0)} times faster</b> here.` : `The voxels are <b>${num(td / tv, 1)} times faster</b> here.`) + ` The construction is paid back ${even === 1 ? `after <b>one</b> ${what}` : `after <b>${num(even)}</b> ${what}s`}${rows[2] && td < tv ? `, and with r<sub>min</sub> = 2 the total is <b>${num(tv / (rows[2].once + rows[2].run))} times</b> shorter` : ''}.`;
  };
  segment('#co-img', 'i', i => { img = i; draw(); }); segment('#co-kind', 'k', k => { kind = k; draw(); }); $('#co-n').oninput = draw; draw();
}
})();
