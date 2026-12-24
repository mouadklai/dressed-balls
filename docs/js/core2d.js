/* The construction of the paper on a two-dimensional image: covering, dressing, interfaces, diffusion.
   Differences with 3D: the skeleton is that of Zhang and Suen, areas are lengths, and the floor on the
   projected area is 1/2 of the counted length (1/3 of the counted area in 3D). */
(function (root) {
const factory = function (root) {
'use strict';
const INF = 1e20;

/* Exact squared distance to the nearest zero pixel (Felzenszwalb and Huttenlocher). Outside is not solid. */
function distance2(mask, H, W) {
  const f = new Float64Array(H * W);
  for (let i = 0; i < f.length; i++) f[i] = mask[i] ? INF : 0;
  const L = Math.max(H, W), g = new Float64Array(L), v = new Int32Array(L), z = new Float64Array(L + 1);
  const line = (start, step, n) => {
    for (let q = 0; q < n; q++) g[q] = f[start + q * step];
    let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < n; q++) {
      let s = (g[q] + q * q - g[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]);
      while (s <= z[k]) { k--; s = (g[q] + q * q - g[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]); }
      v[++k] = q; z[k] = s; z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; f[start + q * step] = (q - v[k]) ** 2 + g[v[k]]; }
  };
  for (let x = 0; x < W; x++) line(x, W, H);
  for (let y = 0; y < H; y++) line(y * W, 1, W);
  return f;
}

/* Thinning of Zhang and Suen (1984). */
function skeleton(mask, H, W) {
  const w = W + 2, a = new Uint8Array(w * (H + 2));
  let live = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[y * W + x]) { const i = (y + 1) * w + x + 1; a[i] = 1; live.push(i); }
  for (let changed = true; changed;) {
    changed = false;
    for (let pass = 0; pass < 2; pass++) {
      const drop = [];
      for (const i of live) {
        const p2 = a[i - w], p3 = a[i - w + 1], p4 = a[i + 1], p5 = a[i + w + 1], p6 = a[i + w], p7 = a[i + w - 1], p8 = a[i - 1], p9 = a[i - w - 1];
        const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (b < 2 || b > 6) continue;
        const t = (!p2 & p3) + (!p3 & p4) + (!p4 & p5) + (!p5 & p6) + (!p6 & p7) + (!p7 & p8) + (!p8 & p9) + (!p9 & p2);
        if (t !== 1) continue;
        if (pass === 0 ? (p2 & p4 & p6) || (p4 & p6 & p8) : (p2 & p4 & p8) || (p2 & p6 & p8)) continue;
        if (pass === 0 && b === 3 && ((p4 & p5 & p6) || (p6 & p7 & p8))) continue;      // keeps 2 x 2 blocks alive
        drop.push(i);
      }
      if (drop.length) { changed = true; for (const i of drop) a[i] = 0; live = live.filter(i => a[i]); }
    }
  }
  const out = new Uint8Array(H * W);
  for (const i of live) out[(((i / w) | 0) - 1) * W + (i % w) - 1] = 1;
  return out;
}

/* Algorithm 1. A ball is {y, x, r, it}. */
function cover(pore, H, W, { rMin = 1, gap = .5, maxIterations = 50 } = {}) {
  const left = Uint8Array.from(pore), balls = [], perIteration = [];
  for (let it = 1; it <= maxIterations; it++) {
    if (!left.some(v => v)) break;
    const sk = skeleton(left, H, W), d2 = distance2(left, H, W), candidates = [];
    for (let i = 0; i < sk.length; i++) if (sk[i]) {
      const r = Math.sqrt(d2[i]), y = (i / W) | 0, x = i % W;
      if (r >= rMin && y - r >= -1 && x - r >= -1 && y + r <= H + 1 && x + r <= W + 1) candidates.push({ y, x, r, it });
    }
    candidates.sort((a, b) => b.r - a.r);
    const fresh = [];
    for (const c of candidates) {
      let ok = true;
      for (const k of fresh) { const s = c.r + k.r - gap; if ((c.y - k.y) ** 2 + (c.x - k.x) ** 2 < s * s) { ok = false; break; } }
      if (ok) fresh.push(c);
    }
    if (!fresh.length) break;
    for (const b of fresh) each(b, H, W, i => { left[i] = 0; });
    balls.push(...fresh); perIteration.push(fresh.length);
  }
  return { balls, perIteration };
}
function each(b, H, W, f) {
  const r2 = b.r * b.r + 1e-9;
  for (let y = Math.max(0, Math.floor(b.y - b.r)); y <= Math.min(H - 1, Math.ceil(b.y + b.r)); y++)
    for (let x = Math.max(0, Math.floor(b.x - b.r)); x <= Math.min(W - 1, Math.ceil(b.x + b.r)); x++) {
      const d = (y - b.y) ** 2 + (x - b.x) ** 2;
      if (d <= r2) f(y * W + x, d);
    }
}

/* Dressing: power distance inside the balls, then growth into the gaps in order of distance. */
function dress(pore, balls, H, W) {
  const n = H * W, labels = new Int32Array(n).fill(-1), best = new Float64Array(n).fill(Infinity);
  balls.forEach((b, k) => each(b, H, W, (i, d) => {
    const p = d - b.r * b.r;
    if (pore[i] && p < best[i]) { best[i] = p; labels[i] = k; }
  }));
  const inBall = Uint8Array.from(labels, l => l >= 0 ? 1 : 0), d2 = distance2(Uint8Array.from(inBall, v => 1 - v), H, W);
  const heap = []; let age = 0;
  const less = (a, b) => a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]);
  const push = e => { let i = heap.push(e) - 1; while (i) { const p = (i - 1) >> 1; if (!less(heap[i], heap[p])) break; [heap[i], heap[p]] = [heap[p], heap[i]]; i = p; } };
  const pop = () => { const top = heap[0], e = heap.pop(); if (heap.length) { heap[0] = e; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && less(heap[c + 1], heap[c])) c++; if (!less(heap[c], heap[i])) break; [heap[i], heap[c]] = [heap[c], heap[i]]; i = c; } } return top; };
  const spread = i => {
    const y = (i / W) | 0, x = i % W;
    for (const j of [y > 0 ? i - W : -1, x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y < H - 1 ? i + W : -1])
      if (j >= 0 && pore[j] && labels[j] < 0) { labels[j] = labels[i]; push([d2[j], age++, j]); }
  };
  for (let i = 0; i < n; i++) if (inBall[i]) spread(i);
  while (heap.length) spread(pop()[2]);
  return { labels, inBall };
}

/* Volumes, vector areas, projected areas, distances. The inlet is the left side, the outlet the right side. */
function measure(labels, balls, H, W) {
  const n = balls.length, volume = new Float64Array(n), map = new Map(), faces = [];
  for (let i = 0; i < labels.length; i++) if (labels[i] >= 0) volume[labels[i]]++;
  const add = (i, j, axis) => {
    const a = labels[i], b = labels[j];
    if (a < 0 || b < 0 || a === b) return;
    const lo = Math.min(a, b), hi = Math.max(a, b), key = lo * n + hi;
    let f = map.get(key);
    if (!f) { f = { i: lo, j: hi, S: [0, 0], count: 0 }; map.set(key, f); faces.push(f); }
    f.S[axis] += a < b ? 1 : -1; f.count++;
  };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (y < H - 1) add(i, i + W, 0);
    if (x < W - 1) add(i, i + 1, 1);
  }
  const edges = new Int32Array(2 * faces.length), trans = new Float64Array(faces.length);
  faces.forEach((f, k) => {
    const a = balls[f.i], b = balls[f.j], dy = b.y - a.y, dx = b.x - a.x, d = Math.hypot(dy, dx);
    const ny = dy / d, nx = dx / d, along = f.S[0] * ny + f.S[1] * nx;
    f.d = d; f.A = Math.max(along, f.count / 2); f.T = f.A / Math.max(d, .5);
    const S = Math.hypot(...f.S); f.sin = S ? Math.abs(f.S[0] * nx - f.S[1] * ny) / S : 1;
    edges[2 * k] = f.i; edges[2 * k + 1] = f.j; trans[k] = f.T;
  });
  const side = x0 => {
    const m = new Map();
    for (let y = 0; y < H; y++) { const l = labels[y * W + x0]; if (l >= 0) m.set(l, (m.get(l) || 0) + 1); }
    const c = [...m.keys()], plane = x0 === 0 ? -.5 : W - .5;
    return { c, t: c.map(k => m.get(k) / Math.max(.5, Math.abs(balls[k].x - plane))) };
  };
  return { n, volume, faces, edges, trans, lo: side(0), hi: side(W - 1) };
}

/* Pixels joined to both the inlet and the outlet through pixel sides. */
function spanning(pore, H, W) {
  const reach = x0 => {
    const seen = new Uint8Array(H * W), stack = [];
    for (let y = 0; y < H; y++) if (pore[y * W + x0]) { seen[y * W + x0] = 1; stack.push(y * W + x0); }
    while (stack.length) {
      const i = stack.pop(), y = (i / W) | 0, x = i % W;
      for (const j of [y > 0 ? i - W : -1, x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y < H - 1 ? i + W : -1])
        if (j >= 0 && pore[j] && !seen[j]) { seen[j] = 1; stack.push(j); }
    }
    return seen;
  };
  const a = reach(0), b = reach(W - 1);
  return a.map((v, i) => v & b[i]);
}

/* Steady diffusion on the pixels: the reference of the same image. */
function pixels(pore, H, W) {
  const id = new Int32Array(H * W).fill(-1); let n = 0;
  for (let i = 0; i < id.length; i++) if (pore[i]) id[i] = n++;
  const e = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x; if (id[i] < 0) continue;
    if (x < W - 1 && id[i + 1] >= 0) e.push(id[i], id[i + 1]);
    if (y < H - 1 && id[i + W] >= 0) e.push(id[i], id[i + W]);
  }
  const side = x0 => { const c = []; for (let y = 0; y < H; y++) if (id[y * W + x0] >= 0) c.push(id[y * W + x0]); return { c, t: c.map(() => 2) }; };
  return { id, n, edges: Int32Array.from(e), trans: new Float64Array(e.length / 2).fill(1), lo: side(0), hi: side(W - 1) };
}
function solve(m) {
  const graph = new root.Core.Graph(m.n, m.edges, m.trans);
  return root.Core.steady({ graph, lo: m.lo, hi: m.hi }, 1e-8);
}

/* Everything, on the part of the pore space that crosses the image. */
function analyse(pore, H, W, rMin) {
  const { balls, perIteration } = cover(pore, H, W, { rMin });
  const { labels, inBall } = dress(pore, balls, H, W), cells = measure(labels, balls, H, W);
  const span = spanning(pore, H, W), crosses = span.some(v => v);
  const out = { H, W, balls, perIteration, labels, inBall, cells, span, crosses, npore: pore.reduce((a, b) => a + b, 0) };
  const ref = pixels(crosses ? span : pore, H, W), model = crosses ? measure(labels.map((l, i) => span[i] ? l : -1), balls, H, W) : cells;
  const a = solve(ref), b = solve(model), field = new Float32Array(H * W).fill(-1), fieldRef = new Float32Array(H * W).fill(-1);
  for (let i = 0; i < field.length; i++) if (pore[i] && (!crosses || span[i])) {
    fieldRef[i] = a.x[ref.id[i]]; if (labels[i] >= 0) field[i] = b.x[labels[i]];
  }
  return Object.assign(out, { field, fieldRef, x: b.x, deffRef: a.flux * W / H, deff: b.flux * W / H });
}

root.Core2D = { distance2, skeleton, cover, dress, measure, spanning, pixels, solve, analyse };
};
factory(root);
root.Core2D.workerSource = root.Core.workerSource + '(' + factory + ')(self);';
})(typeof window !== 'undefined' ? window : globalThis);
