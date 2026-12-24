/* The 2D laboratory. The calculation runs in a background thread. */
(function () {
'use strict';
const { $, css, ramp, rampBar, square, cellColour, onTheme, showTip, hideTip, segment, num, signed, isDark } = UI;
const W = 180, H = 120, SCALE = 6, box = $('#lab-box'), cv = $('#lab-canvas'), ctx = cv.getContext('2d'); cv.width = W * SCALE; cv.height = H * SCALE;
let pore = new Uint8Array(W * H).fill(1), view = 'cells', brush = 0, rMin = 1, res = null, run = 0, picture = null, hover = -1, timer = 0, seed = 5;
const small = document.createElement('canvas'); small.width = W; small.height = H; const sctx = small.getContext('2d');
const url = URL.createObjectURL(new Blob([Core2D.workerSource + 'onmessage=e=>{const m=e.data;const r=Core2D.analyse(m.pore,m.H,m.W,m.r);postMessage({run:m.run,r})}'], { type: 'text/javascript' }));
let worker = null, busy = false, again = false;
function compute() {
  if (busy) { again = true; return; }
  if (!worker) { worker = new Worker(url); worker.onmessage = e => { busy = false; $('#lab-busy').hidden = true; if (again) { again = false; return compute(); } res = e.data.r; hover = -1; draw(); read(); }; }
  busy = true; clearTimeout(timer); timer = setTimeout(() => { $('#lab-busy').hidden = !busy; }, 200); worker.postMessage({ run: ++run, pore, H, W, r: rMin });
}
const random = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
const disk = (y, x, r, v) => { for (let j = Math.max(0, Math.floor(y - r)); j <= Math.min(H - 1, y + r); j++) for (let i = Math.max(0, Math.floor(x - r)); i <= Math.min(W - 1, x + r); i++) if ((j - y) ** 2 + (i - x) ** 2 <= r * r) pore[j * W + i] = v; };
const PRESETS = {
  grains() { pore.fill(1); const g = []; for (let k = 0; k < 6000 && g.length < 60; k++) { const r = 6 + 11 * random() ** 1.6, y = random() * H, x = random() * W; if (g.every(q => Math.hypot(q[0] - y, q[1] - x) > q[2] + r + 4.5)) { g.push([y, x, r]); disk(y, x, r, 0); } } },
  soil() { let f = Float32Array.from({ length: W * H }, () => random() - .5); for (let p = 0; p < 3; p++) for (const [s, len, cnt, skip] of [[1, W, H, W], [W, H, W, 1]]) { const o = new Float32Array(W * H), R = 5; for (let l = 0; l < cnt; l++) for (let i = 0; i < len; i++) { let a = 0; for (let d = -R; d <= R; d++) a += f[l * skip + ((i + d + len) % len) * s]; o[l * skip + i * s] = a; } f = o; } const cut = Float32Array.from(f).sort()[Math.floor(W * H * .37)]; pore = Uint8Array.from(f, v => v > cut ? 1 : 0); },
  cracks() { pore.fill(0); for (let k = 0; k < 15; k++) { let y = random() * H, x = k < 6 ? 0 : random() * W, a = k < 6 ? (random() - .5) * .8 : random() * 6.28; const r = 1.6 + 2.6 * random(); for (let s = 0; s < 260; s++) { disk(y, x, r, 1); a += (random() - .5) * .22; y += Math.sin(a); x += Math.cos(a); if (y < 0 || y >= H) a = -a; } } },
  pipe() { pore.fill(0); for (let x = 0; x < W; x++) { const h = 30 - 24 * Math.exp(-(((x - 90) / 20) ** 2)); for (let y = 0; y < H; y++) if (Math.abs(y - 59.5) <= h) pore[y * W + x] = 1; } },
  sandstone() { const s = Core.bits(DB.sandstone.pore_HR, 150 * 150); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) pore[y * W + x] = s[Math.floor((y + .5) * 150 / W + 25) * 150 + Math.floor((x + .5) * 150 / W)]; },
  blank() { pore.fill(1); } };
function load(name) { picture = null; $('#lab-threshold-row').hidden = true; PRESETS[name](); $('#lab-new').disabled = !['grains', 'soil', 'cracks'].includes(name); res = null; draw(); compute(); }

function draw() {
  const solid = isDark() ? [70, 76, 87] : [204, 202, 196], open = css('card'), im = sctx.createImageData(W, H), d = im.data, v = res ? view : 'pores';
  const name = v === 'field' ? 'solute' : 'dom', r = ramp(name), red = css('red'), blue = css('blue'); let worst = 0;
  if (v === 'error') for (let i = 0; i < W * H; i++) if (res.field[i] >= 0 && res.fieldRef[i] >= 0) worst = Math.max(worst, Math.abs(res.field[i] - res.fieldRef[i]));
  for (let i = 0; i < W * H; i++) {
    let c = pore[i] ? open : solid;
    if (pore[i] && res) {
      if (v === 'cells' || v === 'links') { const l = res.labels[i]; if (l >= 0) { c = cellColour(l); if (v === 'links') c = c.map((x, k) => Math.round(open[k] * .72 + x * .28)); if (l === hover) c = red; } }
      else if (v === 'balls' && res.labels[i] >= 0 && !res.inBall[i]) c = open;
      else if (v === 'field' && res.field[i] >= 0) { const k = 3 * Math.min(255, (res.field[i] * 255) | 0); c = [r[k], r[k + 1], r[k + 2]]; }
      else if (v === 'error' && res.field[i] >= 0 && res.fieldRef[i] >= 0) { const e = (res.field[i] - res.fieldRef[i]) / Math.max(worst, .02), t = Math.min(1, Math.abs(e)), p = e > 0 ? red : blue; c = p.map((x, k) => Math.round(open[k] * (1 - t) + x * t)); }
    }
    d.set([c[0], c[1], c[2], 255], 4 * i);
  }
  sctx.putImageData(im, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(small, 0, 0, cv.width, cv.height);
  const at = b => [(b.x + .5) * SCALE, (b.y + .5) * SCALE];
  if (v === 'balls') { const it = Math.max(...res.balls.map(b => b.it)); for (const b of res.balls) { const k = 3 * Math.round(255 * (1 - (b.it - 1) / Math.max(1, it))), s = ramp('size'); ctx.beginPath(); ctx.arc(...at(b), Math.max(.5, b.r) * SCALE, 0, 7); ctx.fillStyle = `rgb(${s[k]},${s[k + 1]},${s[k + 2]})`; ctx.globalAlpha = .8; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = `rgb(${open})`; ctx.lineWidth = 1; ctx.stroke(); } }
  if (v === 'links') { ctx.strokeStyle = `rgb(${css('ink')})`; for (const f of res.cells.faces) { const a = res.balls[f.i], b = res.balls[f.j], on = hover >= 0 && (f.i === hover || f.j === hover); ctx.globalAlpha = on ? 1 : hover >= 0 ? .16 : .75; ctx.lineWidth = Math.min(6, .8 + .9 * f.T); ctx.beginPath(); ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); ctx.stroke(); } ctx.globalAlpha = 1; ctx.fillStyle = `rgb(${red})`; for (const b of res.balls) { ctx.beginPath(); ctx.arc(...at(b), Math.min(5, 1.2 + b.r * .5), 0, 7); ctx.fill(); } }
  $('#lab-key').innerHTML = !res ? '' : { pores: square(`rgb(${solid})`, 'solid'), balls: rampBar('size', 'last balls placed', 'first'), cells: 'One colour per cell. Point at a cell to read it.', links: 'Lines join cells that share a face. Thicker means easier to cross.', field: rampBar('solute', 'concentration 0', '1'), error: square('var(--blue)', 'dressed balls too low') + square('var(--red)', 'too high') + `<span>strongest colour: ${num(Math.max(worst, .02), 3)}</span>` }[v];
}
function read() {
  const e = res.deff / res.deffRef - 1, empty = res.npore === W * H; $('#lab-npix').textContent = num(res.npore); $('#lab-ncell').textContent = num(res.balls.length);
  $('#lab-dpix').textContent = res.crosses ? num(res.deffRef, 4) : '0'; $('#lab-dcell').textContent = res.crosses ? num(res.deff, 4) : '0'; $('#lab-err').textContent = res.crosses ? signed(100 * e) : '–';
  if (empty) { $('#lab-ncell').textContent = $('#lab-dcell').textContent = $('#lab-err').textContent = '–'; $('#lab-msg').textContent = 'There is no solid yet, so there is no wall to fit balls against. Paint some grains with the solid brush.'; return; }
  $('#lab-msg').innerHTML = !res.npore ? 'There is no pore left. Paint some with the pore brush.' : !res.crosses ? 'No pore path crosses this image from left to right, so nothing gets through. A single slice of a real rock often looks like this: the connections pass above and below it, which is why the method works in 3D.' : `<b>${num(res.npore / Math.max(1, res.balls.length), 1)} pixels per cell.</b> ${rMin === 1 ? 'Raise r<sub>min</sub> to use fewer, larger cells.' : 'Lower r<sub>min</sub> to follow the pores more closely.'}`;
}
const where = e => { const b = cv.getBoundingClientRect(); return [(e.clientY - b.top) / b.height * H, (e.clientX - b.left) / b.width * W]; };
let from = null;
const stroke = e => { const p = where(e), q = from || p, L = Math.hypot(p[0] - q[0], p[1] - q[1]), R = +$('#lab-size').value; for (let s = 0; s <= L; s += .7) disk(q[0] + (p[0] - q[0]) * (L ? s / L : 0) - .5, q[1] + (p[1] - q[1]) * (L ? s / L : 0) - .5, R, brush); from = p; const keep = res; res = null; draw(); res = keep; };
cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); from = null; hideTip(); picture = null; $('#lab-threshold-row').hidden = true; stroke(e); });
cv.addEventListener('pointermove', e => {
  if (from) return stroke(e);
  if (!res || e.pointerType !== 'mouse') return; const [y, x] = where(e).map(Math.floor), i = y * W + x, l = pore[i] ? res.labels[i] : -1;
  if (view === 'field' || view === 'error') { if (pore[i] && res.fieldRef[i] >= 0) showTip(e, `Pixels: <b>${num(res.fieldRef[i], 3)}</b><br>Dressed balls: <b>${res.field[i] < 0 ? '–' : num(res.field[i], 3)}</b>`); else hideTip(); return; }
  if (l !== hover) { hover = l; if (view === 'cells' || view === 'links') draw(); }
  if (l < 0 || view === 'pores') return hideTip();
  const f = res.cells.faces.filter(q => q.i === l || q.j === l), s = f.reduce((a, q) => a + q.sin * q.count, 0) / Math.max(1, f.reduce((a, q) => a + q.count, 0));
  showTip(e, `Ball radius <b>${num(res.balls[l].r, 2)}</b>, placed in round ${res.balls[l].it}<br>Cell: <b>${res.cells.volume[l]}</b> pixels, <b>${f.length}</b> neighbours<br>Mean misalignment of its faces, sin θ: <b>${num(s, 2)}</b>`);
});
const lift = () => { if (from) { from = null; compute(); } }; cv.addEventListener('pointerup', lift); cv.addEventListener('pointercancel', lift);
cv.addEventListener('pointerleave', () => { hideTip(); if (hover >= 0) { hover = -1; draw(); } });
segment('#lab-view', 'v', v => { view = v; draw(); }); segment('#lab-brush', 'b', b => { brush = +b; });
$('#lab-preset').onchange = e => load(e.target.value); $('#lab-new').onclick = () => load($('#lab-preset').value);
$('#lab-rmin').oninput = e => { rMin = +e.target.value; $('#lab-rmin-out').textContent = rMin; $('#lab-rmin-s').textContent = rMin > 1 ? 's' : ''; compute(); };
const threshold = () => { const t = +$('#lab-threshold').value; $('#lab-threshold-out').textContent = t; pore = Uint8Array.from(picture, v => v < t ? 1 : 0); res = null; draw(); compute(); };
$('#lab-threshold').oninput = threshold;
$('#lab-file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return; let im; try { im = await createImageBitmap(f); } catch { $('#lab-msg').textContent = 'This file could not be read as a picture. PNG and JPEG work.'; return; }
  const k = Math.max(W / im.width, H / im.height), c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d'); x.drawImage(im, (W - im.width * k) / 2, (H - im.height * k) / 2, im.width * k, im.height * k);
  const p = x.getImageData(0, 0, W, H).data; picture = Uint8Array.from({ length: W * H }, (_, i) => Math.round(.3 * p[4 * i] + .59 * p[4 * i + 1] + .11 * p[4 * i + 2]));
  const h = new Float64Array(256); picture.forEach(v => h[v]++); let sum = 0, best = 0, cut = 128, w0 = 0, s0 = 0; h.forEach((q, v) => { sum += q * v; });      // Otsu
  for (let v = 0; v < 255; v++) { w0 += h[v]; s0 += v * h[v]; const w1 = W * H - w0; if (!w0 || !w1) continue; const b = w0 * w1 * (s0 / w0 - (sum - s0) / w1) ** 2; if (b > best) { best = b; cut = v + 1; } }
  $('#lab-threshold').value = cut; $('#lab-threshold-row').hidden = false; e.target.value = ''; threshold();
};
onTheme(draw); PRESETS.grains(); draw();
new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting)) { o.disconnect(); compute(); } }, { rootMargin: '600px' }).observe(box);
})();
