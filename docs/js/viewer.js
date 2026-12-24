/* A small WebGL2 viewer for a block of pore space. Every voxel has its own colour, stored in a texture,
   so a field is shown by writing one colour per voxel. One canvas can hold several synchronised panes. */
(function () {
'use strict';
const TEX = 512;

/* ---------- geometry of the pore surface, shared by all viewers ---------- */
function surface(soil) {
  if (soil._surface) return soil._surface;
  const { N, pore, voxel, index, nvox } = soil, M = N + 1, dirs = [
    [0, 1, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]], [0, -1, [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]],
    [1, 1, [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]], [1, -1, [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
    [2, 1, [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]], [2, -1, [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]]];
  const cornerId = new Int32Array(M * M * M).fill(-1), corners = [], quads = [], owner = [];
  for (let k = 0; k < nvox; k++) {
    const i = voxel[k], p = [(i / (N * N)) | 0, ((i / N) | 0) % N, i % N];
    for (const [ax, s, cs] of dirs) {
      const q = [p[0], p[1], p[2]]; q[ax] += s;
      if (q[ax] >= 0 && q[ax] < N && pore[(q[0] * N + q[1]) * N + q[2]]) continue;
      for (const c of cs) {
        const a = p[0] + c[0], b = p[1] + c[1], d = p[2] + c[2], key = (a * M + b) * M + d;
        if (cornerId[key] < 0) { cornerId[key] = corners.length / 3; corners.push(a, b, d); }
        quads.push(cornerId[key]);
      }
      owner.push(k);
    }
  }
  /* smooth copy of the surface: Laplacian smoothing, corners on the box stay on the box */
  const nc = corners.length / 3, base = Float32Array.from(corners);
  let pos = base;
  for (let it = 0; it < 5; it++) {
    const sum = new Float32Array(3 * nc), cnt = new Uint16Array(nc);
    for (let f = 0; f < quads.length; f += 4) for (let e = 0; e < 4; e++) {
      const a = quads[f + e], b = quads[f + (e + 1) % 4];
      for (let d = 0; d < 3; d++) { sum[3 * a + d] += pos[3 * b + d]; sum[3 * b + d] += pos[3 * a + d]; }
      cnt[a]++; cnt[b]++;
    }
    const next = new Float32Array(3 * nc);
    for (let c = 0; c < nc; c++) for (let d = 0; d < 3; d++) {
      const v = base[3 * c + d], j = 3 * c + d;
      next[j] = v === 0 || v === N ? v : pos[j] + (it % 2 ? -.3 : .75) * (sum[j] / cnt[c] - pos[j]);
    }
    pos = next;
  }
  const nor = new Float32Array(3 * nc);
  for (let f = 0; f < quads.length; f += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map(e => 3 * quads[f + e]);
    const u = [0, 1, 2].map(k => pos[c + k] - pos[a + k]), w = [0, 1, 2].map(k => pos[d + k] - pos[b + k]);
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    for (const v of [a, b, c, d]) for (let k = 0; k < 3; k++) nor[v + k] += n[k];
  }
  /* how enclosed a point is: share of pore space around it */
  const R = 4, S = new Float32Array(M * M * M), at = (a, b, c) => (a * M + b) * M + c;
  for (let a = 1; a < M; a++) for (let b = 1; b < M; b++) { let row = 0; for (let c = 1; c < M; c++) { row += pore[((a - 1) * N + b - 1) * N + c - 1]; S[at(a, b, c)] = S[at(a - 1, b, c)] + S[at(a, b - 1, c)] - S[at(a - 1, b - 1, c)] + row; } }
  const shade = new Float32Array(nc);
  for (let c = 0; c < nc; c++) {
    const lo = [0, 1, 2].map(d => Math.max(0, base[3 * c + d] - R)), hi = [0, 1, 2].map(d => Math.min(N, base[3 * c + d] + R));
    const v = S[at(hi[0], hi[1], hi[2])] - S[at(lo[0], hi[1], hi[2])] - S[at(hi[0], lo[1], hi[2])] - S[at(hi[0], hi[1], lo[2])]
      + S[at(lo[0], lo[1], hi[2])] + S[at(lo[0], hi[1], lo[2])] + S[at(hi[0], lo[1], lo[2])] - S[at(lo[0], lo[1], lo[2])];
    shade[c] = v / ((2 * R) ** 3);
  }
  const nq = owner.length, stride = 11, data = new Float32Array(4 * nq * stride), idx = new Uint32Array(6 * nq);
  for (let f = 0; f < nq; f++) {
    for (let e = 0; e < 4; e++) {
      const c = quads[4 * f + e], o = (4 * f + e) * stride, L = Math.hypot(nor[3 * c], nor[3 * c + 1], nor[3 * c + 2]) || 1;
      for (let d = 0; d < 3; d++) { data[o + d] = base[3 * c + d]; data[o + 3 + d] = pos[3 * c + d]; data[o + 6 + d] = nor[3 * c + d] / L; }
      data[o + 9] = shade[c]; data[o + 10] = owner[f];
    }
    idx.set([0, 1, 2, 0, 2, 3].map(v => v + 4 * f), 6 * f);
  }
  return soil._surface = { data, idx };
}
/* the pore voxels cut by the plane x1 = cut */
function cap(soil, cut) {
  const { N, index } = soil, y = Math.min(N - 1, Math.floor(cut)), v = [], idx = [];
  for (let z = 0; z < N; z++) for (let x = 0; x < N; x++) {
    const k = index[(z * N + y) * N + x]; if (k < 0) continue;
    const n = v.length / 11;
    for (const [a, b] of [[0, 0], [0, 1], [1, 1], [1, 0]]) v.push(z + a, cut, x + b, z + a, cut, x + b, 0, -1, 0, .1, k);
    idx.push(n, n + 1, n + 2, n, n + 2, n + 3);
  }
  return { data: Float32Array.from(v), idx: Uint32Array.from(idx) };
}

/* ---------- shaders ---------- */
const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform mat4 uView, uProj; uniform float uN, uCut, uSmooth; uniform sampler2D uColour;
vec4 colourOf(float id){ int i=int(id+.5); return texelFetch(uColour, ivec2(i%${TEX}, i/${TEX}), 0); }
`;
const VS_SURFACE = COMMON + `
layout(location=0) in vec3 aBlock; layout(location=1) in vec3 aSmooth; layout(location=2) in vec3 aNormal;
layout(location=3) in float aShade; layout(location=4) in float aId;
out vec3 vPos, vNormal, vView; out float vShade; flat out vec4 vColour; flat out float vId;
void main(){ vec3 p=mix(aBlock,aSmooth,uSmooth); vPos=p; vec4 v=uView*vec4(p-uN*.5,1.); vView=v.xyz;
  vNormal=mat3(uView)*aNormal; vShade=aShade; vColour=colourOf(aId); vId=aId; gl_Position=uProj*v; }`;
const FS_SURFACE = COMMON + `
in vec3 vPos, vNormal, vView; in float vShade; flat in vec4 vColour; flat in float vId;
uniform int uPass; out vec4 o;
void main(){
  if (vPos.y < uCut-.01) discard;
  if (uPass==2){ if (vColour.a<.02) discard; float i=vId+1.; o=vec4(mod(i,256.),mod(floor(i/256.),256.),floor(i/65536.),255.)/255.; return; }
  bool ghost=vColour.a<.99; if (vColour.a<.02 || (uPass==0)==ghost) discard;
  vec3 f=normalize(cross(dFdx(vView),dFdy(vView)));
  vec3 s=normalize(vNormal); if(dot(s,vView)>0.) s=-s;
  vec3 n=normalize(mix(f,s,uSmooth*.92));
  vec3 L=normalize(vec3(-.45,.75,.6)); float d=max(dot(n,L),0.), b=max(dot(n,normalize(vec3(.7,-.2,.5))),0.);
  float ao=1.-clamp((vShade-.22)*.75,0.,.45);
  vec3 h=normalize(L-normalize(vView)); float sp=pow(max(dot(n,h),0.),40.)*.14;
  vec3 c=vColour.rgb*(.42+.62*d+.16*b)*ao+sp*ao;
  if (ghost){ float rim=1.-abs(dot(n,normalize(vView))); o=vec4(vColour.rgb*(.6+.5*d), vColour.a*(.35+.9*rim)); }
  else o=vec4(c,1.);
}`;
const VS_BALL = COMMON + `
layout(location=0) in vec2 aQuad; layout(location=1) in vec4 aBall; layout(location=2) in float aId;
uniform float uScale; out vec2 vQ; out vec3 vC; out float vR; flat out vec4 vColour;
void main(){ vQ=aQuad*1.04; vec4 v=uView*vec4(aBall.xyz+.5-uN*.5,1.); vC=v.xyz; vR=aBall.w*uScale; vColour=colourOf(aId);
  if (aBall.y+.5<uCut) vR=0.; gl_Position=uProj*vec4(v.xy+vQ*vR,v.z+vR*.0,1.); }`;
const FS_BALL = COMMON + `
in vec2 vQ; in vec3 vC; in float vR; flat in vec4 vColour; out vec4 o;
void main(){ float r=dot(vQ,vQ); if(r>1.||vColour.a<.02) discard; vec3 n=vec3(vQ,sqrt(1.-r));
  vec4 p=uProj*vec4(vC+n*vR,1.); gl_FragDepth=p.z/p.w*.5+.5;
  float d=max(dot(n,normalize(vec3(-.45,.75,.6))),0.), sp=pow(max(dot(n,normalize(vec3(-.3,.5,1.))),0.),40.)*.22;
  o=vec4(vColour.rgb*(.36+.74*d)+sp,1.); }`;
const VS_LINE = COMMON + `
layout(location=0) in vec3 aPos; layout(location=1) in float aId; uniform vec4 uFlat; flat out vec4 vColour; out float vY;
void main(){ vY=aPos.y; vColour=uFlat.a>0.?uFlat:vec4(colourOf(aId).rgb,.8); gl_Position=uProj*uView*vec4(aPos-uN*.5,1.); }`;
const FS_LINE = COMMON + `flat in vec4 vColour; in float vY; uniform vec4 uFlat; out vec4 o;
void main(){ if(uFlat.a<=0. && vY<uCut) discard; o=vColour; }`;

/* ---------- small matrix helpers (column major) ---------- */
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; };
const perspective = (f, asp, n, r) => new Float32Array([f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (r + n) / (n - r), -1, 0, 0, 2 * r * n / (n - r), 0]);
const visible = new Set();
const seen = new IntersectionObserver(es => es.forEach(e => { const v = e.target._viewer; v.onScreen = e.isIntersecting; v.onScreen ? visible.add(v) : visible.delete(v); if (v.onScreen) v.dirty = true; }), { rootMargin: '80px' });

class Viewer {
  constructor(host, soil, { names, panes = 1, yaw = -.62, pitch = .42, zoom = 1, spin = 0, labels = true } = {}) {
    this.host = host; this.soil = soil; this.canvas = document.createElement('canvas'); this.canvas._viewer = this;
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('role', 'img'); this.canvas.setAttribute('aria-label', host.dataset.label || '3D view of the pore space');
    host.prepend(this.canvas);
    const gl = this.gl = this.canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: false });
    if (!gl) { host.insertAdjacentHTML('beforeend', '<p class="nogl">This view needs WebGL 2, which this browser does not offer.</p>'); this.dead = true; }
    Object.assign(this, { yaw, pitch, zoom, spin, cut: 0, smooth: 1, dirty: true, onScreen: false, stacked: false });
    this.panes = Array.from({ length: panes }, () => ({ mode: 'surface', colours: new Uint8Array(TEX * Math.ceil(soil.nvox / TEX) * 4), fresh: true, ballScale: 1 }));
    if (!this.dead) this.setup();
    this.labels = [];
    if (labels) for (let p = 0; p < panes; p++) for (const [t, x] of [['inlet', 0], ['outlet', soil.N]]) {
      const el = document.createElement('span'); el.className = 'axis'; el.textContent = t; el.hidden = true; host.append(el); this.labels.push({ el, p, x });
    }
    this.names = (names || []).map(t => { const el = document.createElement('span'); el.className = 'pane'; el.textContent = t; el.hidden = true; host.append(el); return el; });      // shown when the panes are stacked
    this.controls();
    new ResizeObserver(() => { this.dirty = true; }).observe(host);
    seen.observe(this.canvas);
  }
  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
    return { p, u };
  }
  mesh(m) {
    const gl = this.gl, vao = gl.createVertexArray(), vb = gl.createBuffer(), ib = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, m.data, gl.STATIC_DRAW);
    [[3, 0], [3, 12], [3, 24], [1, 36], [1, 40]].forEach(([n, o], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 44, o); });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW); gl.bindVertexArray(null);
    return { vao, n: m.idx.length, vb, ib };
  }
  setup() {
    const gl = this.gl, s = this.soil, N = s.N;
    this.pSurface = this.program(VS_SURFACE, FS_SURFACE); this.pBall = this.program(VS_BALL, FS_BALL); this.pLine = this.program(VS_LINE, FS_LINE);
    this.surface = this.mesh(surface(s));
    this.home = s._home || (s._home = Uint32Array.from({ length: s.n }, (_, i) => s.index[(s.centre[3 * i] * N + s.centre[3 * i + 1]) * N + s.centre[3 * i + 2]]));
    const E = [[0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 1, 1], [0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 1], [1, 0, 0, 1, 1, 0], [1, 0, 1, 1, 1, 1], [1, 0, 0, 1, 0, 1], [1, 1, 0, 1, 1, 1]];
    const box = Float32Array.from(E.flatMap(e => [e[0], e[1], e[2], 0, e[3], e[4], e[5], 0].map(v => v * N)));
    this.box = this.lines(box);
    for (const p of this.panes) {
      p.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, p.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, TEX, p.colours.length / 4 / TEX, 0, gl.RGBA, gl.UNSIGNED_BYTE, p.colours);
    }
    gl.enable(gl.DEPTH_TEST); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  lines(data) {
    const gl = this.gl, vao = gl.createVertexArray(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12); gl.bindVertexArray(null);
    return { vao, n: data.length / 4 };
  }
  ballMesh() {
    if (this.balls) return this.balls;
    const gl = this.gl, s = this.soil, data = new Float32Array(5 * s.n);
    for (let i = 0; i < s.n; i++) data.set([s.centre[3 * i], s.centre[3 * i + 1], s.centre[3 * i + 2], s.radius[i], this.home[i]], 5 * i);
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 20, 0); gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16); gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null); return this.balls = { vao, n: s.n };
  }
  network() {
    if (this.net) return this.net;
    const s = this.soil, m = s.edges.length / 2, d = new Float32Array(8 * m);
    for (let k = 0; k < m; k++) for (let e = 0; e < 2; e++) { const i = s.edges[2 * k + e], o = 8 * k + 4 * e; for (let a = 0; a < 3; a++) d[o + a] = s.centre[3 * i + a] + .5; d[o + 3] = this.home[i]; }
    return this.net = this.lines(d);
  }
  /* paint(k) must return [r, g, b, a] or write into out; called for every voxel */
  paint(p, fill) { const pane = this.panes[p]; fill(pane.colours); pane.fresh = true; this.dirty = true; }
  setCut(v) { this.cut = v; this.dirty = true; if (this.dead) return; const gl = this.gl; if (this.capMesh) { gl.deleteVertexArray(this.capMesh.vao); gl.deleteBuffer(this.capMesh.vb); gl.deleteBuffer(this.capMesh.ib); } this.capMesh = v > 0 ? this.mesh(cap(this.soil, v)) : null; }

  rects() {
    const W = this.canvas.width, H = this.canvas.height, n = this.panes.length, st = this.stacked = n > 1 && this.host.clientWidth < 620;
    return this.panes.map((_, i) => st ? [0, Math.round(H * (n - 1 - i) / n), W, Math.round(H / n)] : [Math.round(W * i / n), 0, Math.round(W / n), H]);
  }
  matrices(w, h) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), N = this.soil.N;
    /* x0 to the right, x2 up, x1 away from the reader */
    const R = [[cy, sy, 0], [-sy * sp, cy * sp, cp], [sy * cp, -cy * cp, sp]], f = 2.6, asp = w / h, dist = N * 2.36 / this.zoom / Math.min(1, asp * .92);
    const V = new Float32Array([R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, 0, 0, -dist, 1]);
    return [V, perspective(f * .78, asp, Math.max(1, dist - N * 1.3), dist + N * 1.6)];
  }
  bind(prog, V, P, tex) {
    const gl = this.gl, u = prog.u; gl.useProgram(prog.p); gl.uniformMatrix4fv(u.uView, false, V); gl.uniformMatrix4fv(u.uProj, false, P);
    gl.uniform1f(u.uN, this.soil.N); if (u.uCut) gl.uniform1f(u.uCut, this.cut); if (u.uSmooth) gl.uniform1f(u.uSmooth, this.smooth);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); if (u.uColour) gl.uniform1i(u.uColour, 0);
  }
  surfaces(V, P, tex, pass) {
    const gl = this.gl; this.bind(this.pSurface, V, P, tex); gl.uniform1i(this.pSurface.u.uPass, pass);
    for (const m of [this.surface, this.capMesh]) if (m) { gl.bindVertexArray(m.vao); gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_INT, 0); }
  }
  render() {
    if (this.dead) return;
    const gl = this.gl, c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.round(this.host.clientWidth * dpr), h = Math.round(this.host.clientHeight * dpr);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const rects = this.rects();
    this.names.forEach((el, i) => { el.hidden = !this.stacked; el.style.top = 100 * i / this.panes.length + '%'; });
    this.panes.forEach((pane, i) => {
      const r = rects[i], [V, P] = this.matrices(r[2], r[3]); gl.viewport(...r);
      if (pane.fresh) { gl.bindTexture(gl.TEXTURE_2D, pane.tex); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEX, pane.colours.length / 4 / TEX, gl.RGBA, gl.UNSIGNED_BYTE, pane.colours); pane.fresh = false; }
      if (pane.mode === 'surface') {
        this.surfaces(V, P, pane.tex, 0);
        if (pane.ghost) { gl.enable(gl.BLEND); gl.depthMask(false); this.surfaces(V, P, pane.tex, 1); gl.depthMask(true); gl.disable(gl.BLEND); }
      } else {
        const b = this.ballMesh(); this.bind(this.pBall, V, P, pane.tex); gl.uniform1f(this.pBall.u.uScale, pane.ballScale);
        gl.bindVertexArray(b.vao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.n);
        if (pane.mode === 'network') { const l = this.network(); this.bind(this.pLine, V, P, pane.tex); gl.uniform4f(this.pLine.u.uFlat, 0, 0, 0, 0); gl.bindVertexArray(l.vao); gl.drawArrays(gl.LINES, 0, l.n); }
      }
      gl.enable(gl.BLEND); this.bind(this.pLine, V, P, pane.tex); gl.uniform4f(this.pLine.u.uFlat, .72, .76, .82, .38); gl.bindVertexArray(this.box.vao); gl.drawArrays(gl.LINES, 0, this.box.n); gl.disable(gl.BLEND);
      const N = this.soil.N;
      for (const l of this.labels) if (l.p === i) {
        const m = mul(P, V), q = [l.x - N / 2 + (l.x ? 3 : -3), -N / 2, -N / 2 - 5], e = [0, 1, 3].map(k => m[k] * q[0] + m[4 + k] * q[1] + m[8 + k] * q[2] + m[12 + k]);
        const px = (r[0] + (e[0] / e[2] * .5 + .5) * r[2]) / dpr, py = (h - r[1] - (e[1] / e[2] * .5 + .5) * r[3]) / dpr;
        l.el.hidden = false; l.el.style.transform = `translate(${px.toFixed(1)}px,${py.toFixed(1)}px) translate(-50%,0)`;
      }
    });
  }
  /* pore voxel under the pointer, or -1 */
  pick(ev) {
    if (this.dead) return { voxel: -1, pane: 0 };
    const gl = this.gl, b = this.canvas.getBoundingClientRect(), sx = this.canvas.width / b.width, x = Math.round((ev.clientX - b.left) * sx), y = Math.round(this.canvas.height - (ev.clientY - b.top) * sx);
    const rects = this.rects(), pane = Math.max(0, rects.findIndex(r => x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]));
    if (!this.fb) {
      this.fb = gl.createFramebuffer(); this.pickTex = gl.createTexture(); this.pickDepth = gl.createRenderbuffer();
      gl.bindTexture(gl.TEXTURE_2D, this.pickTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, 1, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepth);
    }
    const r = rects[pane], [V, P] = this.matrices(r[2], r[3]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.viewport(r[0] - x, r[1] - y, r[2], r[3]); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this.surfaces(V, P, this.panes[pane].tex, 2);
    const px = new Uint8Array(4); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { voxel: px[0] + 256 * px[1] + 65536 * px[2] - 1, pane };
  }
  turn(dx, dy) { this.yaw += dx; this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch + dy)); this.dirty = true; }
  controls() {
    const c = this.canvas; let last = null, moved = 0; const touches = new Map(); let pinch = 0;
    c.addEventListener('pointerdown', e => { touches.set(e.pointerId, e); last = e; moved = 0; c.setPointerCapture(e.pointerId); this.spin = 0; });
    c.addEventListener('pointermove', e => {
      if (!last) { if (this.onHover && e.pointerType === 'mouse') this.onHover(e); return; }
      if (touches.size > 1) {
        touches.set(e.pointerId, e); const [a, b] = [...touches.values()], d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
        if (pinch) this.setZoom(this.zoom * d / pinch); pinch = d; moved = 99; return;
      }
      const dx = e.clientX - last.clientX, dy = e.clientY - last.clientY; moved += Math.abs(dx) + Math.abs(dy);
      this.turn(dx * .008, e.pointerType === 'touch' ? 0 : dy * .008); last = e;
    });
    const up = e => { touches.delete(e.pointerId); pinch = 0; if (last && moved < 6 && e.type === 'pointerup' && this.onPick) this.onPick(this.pick(e), e); if (!touches.size) last = null; };
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
    c.addEventListener('pointerleave', () => this.onLeave && this.onLeave());
    c.addEventListener('wheel', e => { if (e.ctrlKey || e.metaKey) { e.preventDefault(); this.setZoom(this.zoom * Math.exp(-e.deltaY * .002)); } }, { passive: false });
    c.addEventListener('keydown', e => {
      const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[e.key];
      if (k) { this.turn(...k); this.spin = 0; e.preventDefault(); } else if (e.key === '+' || e.key === '=') this.setZoom(this.zoom * 1.15); else if (e.key === '-') this.setZoom(this.zoom / 1.15);
    });
    const z = document.createElement('div'); z.className = 'zoom';
    for (const [t, l, f] of [['+', 'Zoom in', 1.2], ['−', 'Zoom out', 1 / 1.2]]) { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.setAttribute('aria-label', l); b.onclick = () => this.setZoom(this.zoom * f); z.append(b); }
    this.host.append(z);
  }
  setZoom(z) { this.zoom = Math.max(.6, Math.min(5, z)); this.dirty = true; }
}
let then = 0;
function frame(now) {
  const dt = Math.min(.05, (now - then) / 1000); then = now;
  for (const v of visible) { if (v.tick) v.tick(dt); if (v.spin) { v.yaw += v.spin * dt; v.dirty = true; } if (v.dirty) { v.dirty = false; v.render(); } }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
window.Viewer = Viewer;
})();
