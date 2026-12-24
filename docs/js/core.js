/* The numerical method, as used by every 3D experiment of the page.
   Same discretisation as the Python package (diffusion.py, flow.py, transport.py, microbes.py);
   the linear systems are solved by preconditioned iterations instead of a direct factorisation. */
(function (root) {
const factory = function (root) {
'use strict';
const TYPES = { u8: Uint8Array, i8: Int8Array, u16: Uint16Array, f32: Float32Array };

function decode(a) {
  const s = atob(a.d), b = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
  return new TYPES[a.t](b.buffer);
}
function bits(a, n) {
  const p = decode(a), out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (p[i >> 3] >> (7 - (i & 7))) & 1;
  return out;
}

/* Links between cells in compressed rows. T is symmetric: T_ij = area / distance. */
class Graph {
  constructor(n, edges, trans) {
    this.n = n; this.m = trans.length; this.edges = edges; this.trans = trans;
    const ptr = new Int32Array(n + 1);
    for (let k = 0; k < edges.length; k++) ptr[edges[k] + 1]++;
    for (let i = 0; i < n; i++) ptr[i + 1] += ptr[i];
    const at = ptr.slice(0, n), col = new Int32Array(2 * this.m), val = new Float64Array(2 * this.m),
      link = new Int32Array(2 * this.m), sum = new Float64Array(n);
    for (let k = 0; k < this.m; k++) {
      const i = edges[2 * k], j = edges[2 * k + 1], t = trans[k];
      col[at[i]] = j; val[at[i]] = t; link[at[i]++] = k;
      col[at[j]] = i; val[at[j]] = t; link[at[j]++] = ~k;
      sum[i] += t; sum[j] += t;
    }
    Object.assign(this, { ptr, col, val, link, sum });
  }
}

/* Conjugate gradients for (diag + f L) x = b, with L the Laplacian of the links. */
class SymmetricSolver {
  constructor(graph, diag, factor) {
    this.g = graph; this.f = factor;
    this.d = new Float64Array(graph.n);
    for (let i = 0; i < graph.n; i++) this.d[i] = (diag[i] + factor * graph.sum[i]) || 1;
    this.r = new Float64Array(graph.n); this.z = new Float64Array(graph.n);
    this.p = new Float64Array(graph.n); this.q = new Float64Array(graph.n);
  }
  apply(x, y) {
    const { ptr, col, val, n } = this.g, f = this.f, d = this.d;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = ptr[i], e = ptr[i + 1]; k < e; k++) s += val[k] * x[col[k]];
      y[i] = d[i] * x[i] - f * s;
    }
  }
  solve(b, x, tol = 1e-8, maxit = 5000) {
    const n = this.g.n, { r, z, p, q, d } = this;
    this.apply(x, q);
    let rz = 0, bb = 0;
    for (let i = 0; i < n; i++) {
      r[i] = b[i] - q[i]; z[i] = r[i] / d[i]; p[i] = z[i]; rz += r[i] * z[i]; bb += b[i] * b[i] / d[i];
    }
    const stop = tol * tol * (bb || 1);
    let it = 0;
    while (rz > stop && it < maxit) {
      this.apply(p, q);
      let pq = 0; for (let i = 0; i < n; i++) pq += p[i] * q[i];
      const a = rz / pq; let rn = 0;
      for (let i = 0; i < n; i++) { x[i] += a * p[i]; r[i] -= a * q[i]; z[i] = r[i] / d[i]; rn += r[i] * z[i]; }
      const beta = rn / rz; rz = rn;
      for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
      it++;
    }
    return it;
  }
}

/* A model = volumes, links, contacts with the inlet (lo) and the outlet (hi). */
function steady(model, tol = 1e-9) {
  const { graph: g, lo, hi } = model, diag = new Float64Array(g.n), b = new Float64Array(g.n), x = new Float64Array(g.n);
  lo.c.forEach((c, k) => { diag[c] += lo.t[k]; b[c] += lo.t[k]; });
  hi.c.forEach((c, k) => { diag[c] += hi.t[k]; });
  new SymmetricSolver(g, diag, 1).solve(b, x, tol, 20000);
  let flux = 0;
  hi.c.forEach((c, k) => { flux += hi.t[k] * x[c]; });
  return { x, flux };
}

/* Through-diffusion: c = 1 at the inlet, 0 at the outlet, empty at t = 0, implicit Euler. */
class Diffusion {
  constructor(model) { this.m = model; this.b = new Float64Array(model.graph.n); this.reset(); }
  reset() { this.c = new Float64Array(this.m.graph.n); this.t = 0; this.out = 0; this.dt = 0; this.ms = 0; this.iterations = 0; }
  step(dt) {
    const { graph: g, lo, hi, volume } = this.m, start = performance.now();
    if (dt !== this.dt) {
      const diag = new Float64Array(g.n);
      for (let i = 0; i < g.n; i++) diag[i] = volume[i];
      lo.c.forEach((c, k) => { diag[c] += dt * lo.t[k]; });
      hi.c.forEach((c, k) => { diag[c] += dt * hi.t[k]; });
      this.solver = new SymmetricSolver(g, diag, dt); this.dt = dt;
    }
    const b = this.b, c = this.c;
    for (let i = 0; i < g.n; i++) b[i] = volume[i] * c[i];
    for (let k = 0; k < lo.c.length; k++) b[lo.c[k]] += dt * lo.t[k];
    this.iterations += this.solver.solve(b, c, 1e-7);
    let f = 0;
    for (let k = 0; k < hi.c.length; k++) f += hi.t[k] * c[hi.c[k]];
    this.out += dt * f; this.t += dt;
    this.ms += performance.now() - start;
  }
}

/* Slow flow: pressure on the cells, then the fluxes through every link. */
function flow(graph, lo, hi, N) {
  const { x: p, flux } = steady({ graph, lo, hi }, 1e-11);
  const Q = new Float64Array(graph.m), inflow = new Float64Array(graph.n), outflow = new Float64Array(graph.n);
  for (let k = 0; k < graph.m; k++) Q[k] = graph.trans[k] * (p[graph.edges[2 * k]] - p[graph.edges[2 * k + 1]]);
  lo.c.forEach((c, k) => { inflow[c] += lo.t[k] * (1 - p[c]); });
  hi.c.forEach((c, k) => { outflow[c] += hi.t[k] * p[c]; });
  return { p, Q, inflow, outflow, K: flux * (N + 1) / (N * N), total: flux };
}

/* Tracer: first-order upwind advection + two-point diffusion, implicit Euler, BiCGStab. */
class Tracer {
  constructor(volume, graph, fl, D, dt) {
    this.v = volume; this.g = graph; this.fl = fl; this.dt = dt; this.D = D;
    const n = graph.n, nn = graph.col.length;
    this.val = new Float64Array(nn); this.diag = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let d = volume[i] + dt * (fl.outflow[i] + D * graph.sum[i]);
      for (let k = graph.ptr[i]; k < graph.ptr[i + 1]; k++) {
        const l = graph.link[k], q = l >= 0 ? fl.Q[l] : -fl.Q[~l];       // flux leaving i
        if (q > 0) d += dt * q;
        this.val[k] = dt * ((q < 0 ? q : 0) - D * graph.val[k]);
      }
      this.diag[i] = d;
    }
    this.w = Array.from({ length: 7 }, () => new Float64Array(n));
    this.b = new Float64Array(n); this.reset();
    this.sink = fl.outflow.reduce((a, b) => a + b, 0);
  }
  reset() { this.c = new Float64Array(this.g.n); this.steps = 0; }
  apply(x, y) {
    const { ptr, col, n } = this.g, val = this.val, d = this.diag;
    for (let i = 0; i < n; i++) {
      let s = d[i] * x[i];
      for (let k = ptr[i], e = ptr[i + 1]; k < e; k++) s += val[k] * x[col[k]];
      y[i] = s;
    }
  }
  step() {
    const n = this.g.n, { b, c, diag: d, v, dt } = this, [r, r0, p, q, s, t, y] = this.w;
    for (let i = 0; i < n; i++) b[i] = v[i] * c[i] + dt * this.fl.inflow[i];
    this.apply(c, q);
    let rho = 0, bb = 0;
    for (let i = 0; i < n; i++) { r[i] = b[i] - q[i]; r0[i] = r[i]; p[i] = r[i]; rho += r[i] * r[i]; bb += b[i] * b[i]; }
    const stop = 1e-14 * (bb || 1);
    let rr = rho;
    for (let it = 0; it < 400 && rr > stop; it++) {
      for (let i = 0; i < n; i++) y[i] = p[i] / d[i];
      this.apply(y, q);
      let h = 0; for (let i = 0; i < n; i++) h += r0[i] * q[i];
      const a = rho / h;
      for (let i = 0; i < n; i++) { c[i] += a * y[i]; s[i] = r[i] - a * q[i]; }
      for (let i = 0; i < n; i++) y[i] = s[i] / d[i];
      this.apply(y, t);
      let ts = 0, tt = 0; for (let i = 0; i < n; i++) { ts += t[i] * s[i]; tt += t[i] * t[i]; }
      const w = tt > 0 ? ts / tt : 0; rr = 0; let rn = 0;
      for (let i = 0; i < n; i++) { c[i] += w * y[i]; r[i] = s[i] - w * t[i]; rr += r[i] * r[i]; rn += r0[i] * r[i]; }
      if (w === 0) break;
      const beta = rn / rho * a / w; rho = rn;
      for (let i = 0; i < n; i++) p[i] = r[i] + beta * (p[i] - w * q[i]);
    }
    this.steps++;
  }
  outlet() {
    let s = 0; const o = this.fl.outflow, c = this.c;
    for (let i = 0; i < c.length; i++) s += o[i] * c[i];
    return s / this.sink;
  }
}

/* Microbial decomposition with the kinetics and parameters of the paper (micrograms, days). */
const BIO = { respiration: .2, mortality: .5, recycled: .55, vDom: 9.6, kDom: 1e-9, voxel: 24 ** 3, D: 100950,
  domPerVoxel: 289.5 / 23056832, bacterium: 5.41e-8 };
class Microbes {
  constructor(volume, graph, dtSeconds = 30) {
    this.v = volume; this.g = graph; this.dt = dtSeconds / 86400;
    this.solver = new SymmetricSolver(graph, volume, BIO.D * this.dt);
    this.b = new Float64Array(graph.n); this.uptake = 1; this.reset();
  }
  reset() {
    const n = this.g.n;
    this.c = new Float64Array(n).fill(BIO.domPerVoxel);           // DOM, microgram per voxel
    this.last = this.c.slice(); this.before = this.c.slice();
    this.B = new Float64Array(n); this.active = [];
    this.som = 0; this.co2 = 0; this.t = 0; this.added = 0;
  }
  inoculate(cell, bacteria) {
    if (!this.B[cell]) this.active.push(cell);
    this.B[cell] += bacteria * BIO.bacterium; this.added += bacteria * BIO.bacterium;
  }
  step(substeps = 70) {
    const { v, c, B, b, dt } = this, h = dt / substeps, k = BIO.kDom, vm = BIO.vDom * this.uptake;
    for (const i of this.active) {
      const vol = v[i] * BIO.voxel; let dom = c[i] * v[i], m = B[i];
      for (let s = 0; s < substeps; s++) {
        const x = dom / vol, up = Math.min(vm * x / (x + k) * m * h, dom), dead = BIO.mortality * m * h, resp = BIO.respiration * m * h;
        m += up - dead - resp; dom += BIO.recycled * dead - up;
        this.som += (1 - BIO.recycled) * dead; this.co2 += resp;
      }
      B[i] = m; c[i] = dom / v[i];
    }
    let want = 0, got = 0;
    for (let i = 0; i < c.length; i++) { want += b[i] = v[i] * c[i]; c[i] = 2 * this.last[i] - this.before[i]; }      // first guess: extrapolate the last two steps
    this.solver.solve(b, c, 1e-6);
    for (let i = 0; i < c.length; i++) { if (c[i] < 0) c[i] = 0; got += v[i] * c[i]; }
    for (let i = 0; i < c.length; i++) c[i] *= want / got;                                                         // the solver stops early, the mass does not
    [this.before, this.last] = [this.last, this.before]; this.last.set(c);
    this.t += dt;
  }
  totals() {
    let dom = 0, bio = 0;
    for (let i = 0; i < this.c.length; i++) dom += this.c[i] * this.v[i];
    for (const i of this.active) bio += this.B[i];
    return { dom, bio, som: this.som, co2: this.co2 };
  }
}

/* The block of soil: voxels, dressed cells and ball graph. */
function openSoil(d) {
  const N = d.N, NN = N * N * N, pore = bits(d.pore, NN), labels = decode(d.labels), span = bits(d.span, d.nvox);
  const voxel = new Int32Array(d.nvox), index = new Int32Array(NN).fill(-1);      // voxel -> image, image -> voxel
  for (let i = 0, k = 0; i < NN; i++) if (pore[i]) { voxel[k] = i; index[i] = k++; }
  const n = d.n, volume = new Float64Array(n), spanning = new Uint8Array(n);
  for (let k = 0; k < d.nvox; k++) if (labels[k] < 65535) { volume[labels[k]]++; if (span[k]) spanning[labels[k]] = 1; }
  const contact = (c, keep) => {
    const ids = decode(c.c), t = decode(c.t), out = { c: [], t: [] };
    ids.forEach((i, k) => { if (!keep || keep[i]) { out.c.push(i); out.t.push(t[k]); } });
    return { c: Int32Array.from(out.c), t: Float64Array.from(out.t) };
  };
  const edges = decode(d.edges);
  const soil = { N, n, nvox: d.nvox, pore, labels, span, voxel, index, volume, spanning, edges,
    centre: decode(d.centre), radius: decode(d.radius), meta: d };
  soil.dressed = { name: 'dressed', volume, graph: new Graph(n, edges, decode(d.trans)),
    lo: contact(d.lo, spanning), hi: contact(d.hi, spanning) };
  soil.flowModel = () => soil._flow || (soil._flow = flow(new Graph(n, edges, decode(d.g)), contact(d.glo), contact(d.ghi), N));
  soil.voxels = () => {
    if (soil._voxels) return soil._voxels;
    const e = [], step = [N * N, N, 1];
    for (let k = 0; k < d.nvox; k++) {
      const i = voxel[k], z = (i / (N * N)) | 0, y = ((i / N) | 0) % N, x = i % N;
      if (z < N - 1 && index[i + step[0]] >= 0) e.push(k, index[i + step[0]]);
      if (y < N - 1 && index[i + step[1]] >= 0) e.push(k, index[i + step[1]]);
      if (x < N - 1 && index[i + step[2]] >= 0) e.push(k, index[i + step[2]]);
    }
    const side = z0 => {
      const c = [];
      for (let k = 0; k < d.nvox; k++) if (span[k] && ((voxel[k] / (N * N)) | 0) === z0) c.push(k);
      return { c: Int32Array.from(c), t: new Float64Array(c.length).fill(2) };
    };
    return soil._voxels = { name: 'voxel', volume: new Float64Array(d.nvox).fill(1),
      graph: new Graph(d.nvox, Int32Array.from(e), new Float64Array(e.length / 2).fill(1)), lo: side(0), hi: side(N - 1) };
  };
  soil.ballGraph = () => {
    if (soil._graph) return soil._graph;
    const b = d.graph, cell = decode(b.cell), toBall = new Int32Array(n).fill(-1);
    cell.forEach((c, k) => { toBall[c] = k; });
    return soil._graph = { name: 'graph', volume: Float64Array.from(decode(b.volume)), toBall,
      graph: new Graph(cell.length, decode(b.edges), decode(b.trans)), lo: contact(b.lo), hi: contact(b.hi) };
  };
  return soil;
}

root.Core = { decode, bits, Graph, SymmetricSolver, steady, Diffusion, flow, Tracer, Microbes, BIO, openSoil };
};
factory(root);
/* The same code for a background thread (works from a file as well as from a web server). */
root.Core.workerSource = '(' + factory + ')(self);';
})(typeof window !== 'undefined' ? window : globalThis);
