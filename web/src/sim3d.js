/* Endotrainer AR - simulacion 3D (solo web). Cuerpo blando PBD volumetrico (tetraedros) para la diseccion linfatica pelvica,
   registro AR (homografia de 4 marcas -> pose de camara) y deteccion de marcas de color. Sin dependencias (sirve en Node para pruebas).
   Coordenadas: las del modo 6 (normalizadas, y hacia abajo); z = altura sobre el pad (hacia la camara). Valores APROXIMADOS. */
(function (root, factory) { const S = factory(); if (typeof module === "object" && module.exports) module.exports = S; else root.EndoSim3D = S; })(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const OPEN = "ABIERTA", CLOSED = "CERRADA";
  const r3 = (v) => Math.round(v * 1000) / 1000;
  function pointInPoly(x, y, P) { let inside = false; for (let i = 0, j = P.length - 1; i < P.length; j = i++) { const [xi, yi] = P[i], [xj, yj] = P[j]; if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside; } return inside; }
  function segDist(px, py, ax, ay, bx, by) { const vx = bx - ax, vy = by - ay, L = vx * vx + vy * vy; let t = L ? ((px - ax) * vx + (py - ay) * vy) / L : 0; t = Math.max(0, Math.min(1, t)); return Math.hypot(px - ax - t * vx, py - ay - t * vy); }
  function structDist(s, x, y) { const P = s.pts; if (P.length === 1) return Math.max(0, Math.hypot(x - P[0][0], y - P[0][1]) - s.width);
    let d = Infinity; for (let i = 1; i < P.length; i++) d = Math.min(d, segDist(x, y, P[i - 1][0], P[i - 1][1], P[i][0], P[i][1])); return Math.max(0, d - s.width / 2); }
  // 5 tetraedros por cubo, alternando la orientacion por paridad para que las caras coincidan
  const TA = [[1, 2, 4, 7], [0, 1, 2, 4], [3, 1, 2, 7], [5, 1, 4, 7], [6, 2, 4, 7]];
  const TB = [[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]];
  const TE = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], TF = [[1, 2, 3, 0], [0, 3, 2, 1], [0, 1, 3, 2], [0, 2, 1, 3]];

  class SoftBody3D {
    constructor(cfg, structures, target) {
      this.cfg = cfg; this.structs = structures || []; this.target = target || null;
      const [[x0, y0], [x1, y1]] = cfg.field, [nx, ny, nz] = cfg.grid; this.dims = [nx, ny, nz];
      const NX = nx + 1, NY = ny + 1, NZ = nz + 1, N = NX * NY * NZ; this.N = N;
      const idx = (i, j, k) => (k * NY + j) * NX + i; this.idx = idx;
      this.thick = (x, y) => cfg.thickness * (1 - cfg.thickness_var + cfg.thickness_var * Math.cos(2 * x) * Math.cos(3 * y));
      this.rest = new Float64Array(3 * N); this.pinned = new Uint8Array(N);
      for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
        const n = idx(i, j, k), x = x0 + ((x1 - x0) * i) / nx, y = y0 + ((y1 - y0) * j) / ny;
        this.rest.set([x, y, (this.thick(x, y) * k) / nz], 3 * n); if (k === 0) this.pinned[n] = 1;
      }
      this.layerH = cfg.thickness / nz;
      const tets = [];
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = [0, 1, 2, 3, 4, 5, 6, 7].map((b) => idx(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)));
        for (const t of ((i + j + k) & 1 ? TB : TA)) tets.push(t.map((q) => c[q]));
      }
      this.M = tets.length; this.tet = new Int32Array(4 * this.M); tets.forEach((t, q) => this.tet.set(t, 4 * q));
      this.restVol = new Float64Array(this.M); this.cen = new Float64Array(3 * this.M);
      const X = this.rest;
      for (let q = 0; q < this.M; q++) {
        let v = this._vol(X, q); if (v < 0) { const a = this.tet[4 * q + 2]; this.tet[4 * q + 2] = this.tet[4 * q + 3]; this.tet[4 * q + 3] = a; v = -v; }
        this.restVol[q] = v;
        for (let d = 0; d < 3; d++) { let s = 0; for (let e = 0; e < 4; e++) s += X[3 * this.tet[4 * q + e] + d]; this.cen[3 * q + d] = s / 4; }
      }
      const emap = new Map(), ea = [], eb = []; this.tetEdges = new Int32Array(6 * this.M);
      for (let q = 0; q < this.M; q++) TE.forEach(([u, w], e) => { let a = this.tet[4 * q + u], b = this.tet[4 * q + w]; if (a > b) [a, b] = [b, a];
        const key = a * N + b; let id = emap.get(key); if (id === undefined) { id = ea.length; emap.set(key, id); ea.push(a); eb.push(b); } this.tetEdges[6 * q + e] = id; });
      this.E = ea.length; this.ea = Int32Array.from(ea); this.eb = Int32Array.from(eb); this.restLen = new Float64Array(this.E);
      for (let e = 0; e < this.E; e++) this.restLen[e] = this._dist(X, this.ea[e], this.eb[e]);
      const fmap = new Map(); this.faceTets = [];
      for (let q = 0; q < this.M; q++) TF.forEach((f) => { const v = f.slice(0, 3).map((u) => this.tet[4 * q + u]), key = v.slice().sort((a, b) => a - b).join(",");
        let id = fmap.get(key); if (id === undefined) { id = this.faceTets.length; fmap.set(key, id); this.faceTets.push([]); } this.faceTets[id].push([q, v, this.tet[4 * q + f[3]]]); });
      this.inTarget = new Uint8Array(this.M); this.nTarget = 0;
      if (this.target) for (let q = 0; q < this.M; q++) if (pointInPoly(this.cen[3 * q], this.cen[3 * q + 1], this.target)) { this.inTarget[q] = 1; this.nTarget++; }
      // ganglios embebidos: tetraedro contenedor + baricentricas; tetraedros "encima" para la exposicion
      this.nodes = this.structs.filter((s) => s.kind === "ganglio").map((s) => {
        const [x, y] = s.pts[0], z = cfg.node_depth * this.thick(x, y), p = [x, y, z]; let best = null;
        for (let q = 0; q < this.M; q++) { const b = this._bary(X, q, p), m = Math.min(...b); if (!best || m > best.m) best = { q, b, m }; if (m >= -1e-9) break; }
        const above = []; for (let q = 0; q < this.M; q++) if (Math.hypot(this.cen[3 * q] - x, this.cen[3 * q + 1] - y) <= s.width + cfg.expose_margin && this.cen[3 * q + 2] > z - 0.5 * this.layerH) above.push(q);
        return { name: s.name, width: s.width, rest: p, q: best.q, b: best.b, above };
      });
      this.vessels = this.structs.filter((s) => s.kind !== "ganglio" && s.kind !== "zona");
      this.reset();
    }
    _dist(X, a, b) { return Math.hypot(X[3 * a] - X[3 * b], X[3 * a + 1] - X[3 * b + 1], X[3 * a + 2] - X[3 * b + 2]); }
    _vol(X, q) {
      const t = this.tet, a = 3 * t[4 * q], b = 3 * t[4 * q + 1], c = 3 * t[4 * q + 2], d = 3 * t[4 * q + 3];
      const ux = X[b] - X[a], uy = X[b + 1] - X[a + 1], uz = X[b + 2] - X[a + 2], vx = X[c] - X[a], vy = X[c + 1] - X[a + 1], vz = X[c + 2] - X[a + 2], wx = X[d] - X[a], wy = X[d + 1] - X[a + 1], wz = X[d + 2] - X[a + 2];
      return (ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)) / 6;
    }
    _bary(X, q, p) {
      const v = [0, 1, 2, 3].map((e) => [X[3 * this.tet[4 * q + e]], X[3 * this.tet[4 * q + e] + 1], X[3 * this.tet[4 * q + e] + 2]]);
      const vol = (A, B, Cc, D) => { const u = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], w = [Cc[0] - A[0], Cc[1] - A[1], Cc[2] - A[2]], z = [D[0] - A[0], D[1] - A[1], D[2] - A[2]];
        return u[0] * (w[1] * z[2] - w[2] * z[1]) - u[1] * (w[0] * z[2] - w[2] * z[0]) + u[2] * (w[0] * z[1] - w[1] * z[0]); };
      const V = vol(v[0], v[1], v[2], v[3]);
      return [vol(p, v[1], v[2], v[3]) / V, vol(v[0], p, v[2], v[3]) / V, vol(v[0], v[1], p, v[3]) / V, vol(v[0], v[1], v[2], p) / V];
    }
    reset() {
      this.x = Float64Array.from(this.rest); this.prev = Float64Array.from(this.rest);
      this.active = new Uint8Array(this.M).fill(1); this.edgeCnt = new Int32Array(this.E); this.nodeRef = new Int32Array(this.N);
      for (let q = 0; q < this.M; q++) { for (let e = 0; e < 6; e++) this.edgeCnt[this.tetEdges[6 * q + e]]++; for (let e = 0; e < 4; e++) this.nodeRef[this.tet[4 * q + e]]++; }
      this.grabbed = {}; this.prevState = {}; this.lastClear = {}; this.traction = {}; this.tractionMax = 0; this.grasps = 0;
      this.tears = []; this.bleeds = []; this.removed = 0; this.t0 = null; this.topoVersion = 0; this.banner = null; this.bannerUntil = -1e9; this.steps = 0;
    }
    _deactivate(q) { if (!this.active[q]) return false; this.active[q] = 0; this.removed++; for (let e = 0; e < 6; e++) this.edgeCnt[this.tetEdges[6 * q + e]]--; for (let e = 0; e < 4; e++) this.nodeRef[this.tet[4 * q + e]]--; this.topoVersion++; return true; }
    _grabNodes(tx, ty) {
      const c = this.cfg, X = this.x; let zmax = -1, cand = [];
      for (let n = 0; n < this.N; n++) if (this.nodeRef[n] > 0 && !this.pinned[n] && Math.hypot(X[3 * n] - tx, X[3 * n + 1] - ty) <= c.grab_radius) { cand.push(n); zmax = Math.max(zmax, X[3 * n + 2]); }
      return cand.filter((n) => X[3 * n + 2] >= zmax - 0.6 * this.layerH);
    }
    nearestVessel(x, y) { let best = [Infinity, null]; for (const s of this.vessels) { if (!s.critical) continue; const d = structDist(s, x, y); if (d < best[0]) best = [d, s.name]; } return best; }
    /** tips: {mano: [x,y] | null} (coords del pad); states: {mano: ABIERTA|CERRADA}. Devuelve los desgarros nuevos. */
    step(tips, states, now, iterations) {
      const c = this.cfg, X = this.x, P = this.prev, R = this.rest, it = iterations || c.iterations, out = []; this.steps++;
      for (const h of Object.keys({ ...tips, ...this.grabbed })) {
        const tip = tips[h], s = states[h], ps = this.prevState[h];
        if (tip && s === CLOSED && ps !== CLOSED && !this.grabbed[h]) {
          const nodes = this._grabNodes(tip[0], tip[1]);
          if (nodes.length) { this.grabbed[h] = { nodes, off: nodes.map((n) => [X[3 * n] - tip[0], X[3 * n + 1] - tip[1], X[3 * n + 2]]), t: now, g: [tip[0], tip[1]] }; this.grasps++; }
        }
        if (this.grabbed[h] && (!tip || s !== CLOSED)) delete this.grabbed[h];
        this.prevState[h] = s;
      }
      const pin = () => { for (const [h, g] of Object.entries(this.grabbed)) { const tip = tips[h], lift = c.lift * Math.min(1, (now - g.t) / c.lift_time);
        g.nodes.forEach((n, i) => { X[3 * n] = tip[0] + g.off[i][0]; X[3 * n + 1] = tip[1] + g.off[i][1]; X[3 * n + 2] = g.off[i][2] + lift; }); } };
      const fixed = new Uint8Array(this.pinned); for (const g of Object.values(this.grabbed)) for (const n of g.nodes) fixed[n] = 1;
      for (let n = 0; n < this.N; n++) { if (fixed[n] || !this.nodeRef[n]) continue;
        for (let d = 0; d < 3; d++) { const i = 3 * n + d, v = (X[i] - P[i]) * c.damping; P[i] = X[i]; X[i] += v + c.home_k * (R[i] - X[i]); } }
      pin();
      for (let k = 0; k < it; k++) {
        for (let e = 0; e < this.E; e++) { if (!this.edgeCnt[e]) continue;
          const a = this.ea[e], b = this.eb[e], wa = fixed[a] ? 0 : 1, wb = fixed[b] ? 0 : 1; if (!(wa + wb)) continue;
          const dx = X[3 * b] - X[3 * a], dy = X[3 * b + 1] - X[3 * a + 1], dz = X[3 * b + 2] - X[3 * a + 2], L = Math.hypot(dx, dy, dz); if (L < 1e-12) continue;
          const s = (c.edge_stiffness * (L - this.restLen[e])) / (L * (wa + wb));
          X[3 * a] += wa * s * dx; X[3 * a + 1] += wa * s * dy; X[3 * a + 2] += wa * s * dz; X[3 * b] -= wb * s * dx; X[3 * b + 1] -= wb * s * dy; X[3 * b + 2] -= wb * s * dz; }
        for (let q = 0; q < this.M; q++) { if (!this.active[q]) continue; this._volProject(q, fixed); }
      }
      pin();
      // actualizar centroides de tetraedros activos con la posicion deformada X
      for (let q = 0; q < this.M; q++) {
        if (!this.active[q]) continue;
        const i0 = 3 * this.tet[4 * q], i1 = 3 * this.tet[4 * q + 1], i2 = 3 * this.tet[4 * q + 2], i3 = 3 * this.tet[4 * q + 3];
        this.cen[3 * q] = (X[i0] + X[i1] + X[i2] + X[i3]) * 0.25;
        this.cen[3 * q + 1] = (X[i0 + 1] + X[i1 + 1] + X[i2 + 1] + X[i3 + 1]) * 0.25;
        this.cen[3 * q + 2] = (X[i0 + 2] + X[i1 + 2] + X[i2 + 2] + X[i3 + 2]) * 0.25;
      }
      // traccion (estiramiento de los nodos agarrados respecto a su reposo) y desgarro
      this.traction = {};
      for (const [h, g] of Object.entries(this.grabbed)) {
        let tr = 0; for (const n of g.nodes) tr = Math.max(tr, Math.hypot(X[3 * n] - R[3 * n], X[3 * n + 1] - R[3 * n + 1], X[3 * n + 2] - R[3 * n + 2]));
        this.traction[h] = tr; this.tractionMax = Math.max(this.tractionMax, tr);
        if (tr > c.tear_threshold) {
          const [gx, gy] = g.g;
          // los nodos agarrados ya se movieron con la pinza: los centroides deformados (this.cen) estan junto a su centro ACTUAL,
          // no junto al punto inicial del agarre (review 1.3.36 item 4); se retiran los de ambas zonas
          let cx = 0, cy = 0; for (const nd of g.nodes) { cx += X[3 * nd]; cy += X[3 * nd + 1]; }
          cx /= g.nodes.length || 1; cy /= g.nodes.length || 1;
          let n = 0; for (let q = 0; q < this.M; q++) { const qx = this.cen[3 * q], qy = this.cen[3 * q + 1];
            if ((Math.hypot(qx - cx, qy - cy) <= c.tear_radius || Math.hypot(qx - gx, qy - gy) <= c.tear_radius) && this._deactivate(q)) n++; }
          const [vd, vn] = this.nearestVessel(gx, gy), ev = { t: r3(now), mano: h, x: r3(gx), y: r3(gy), traccion: r3(tr), tetraedros: n, estructura_cercana: vn, dist_estructura: r3(vd), cerca_estructura_critica: vd <= c.tear_vessel_warn };
          this.tears.push(ev); this.bleeds.push({ x: gx, y: gy, t: now }); out.push(ev); delete this.grabbed[h]; if (this.t0 === null) this.t0 = now;
          this.banner = ev.cerca_estructura_critica ? `DESGARRO junto a ${vn}: sangrado` : "DESGARRO del tejido: sangrado menor"; this.bannerUntil = now + 2.5;
        }
      }
      // limpieza con pinza abierta: retira la capa activa mas alta bajo la punta
      const want = { open: OPEN, closed: CLOSED }[c.require_jaw];
      for (const [h, tip] of Object.entries(tips)) {
        if (!tip || (want && states[h] !== want) || this.grabbed[h] || now - (this.lastClear[h] ?? -1e9) < c.clear_interval) continue;
        let zmax = -1; const near = [];
        for (let q = 0; q < this.M; q++) if (this.active[q] && Math.hypot(this.cen[3 * q] - tip[0], this.cen[3 * q + 1] - tip[1]) <= c.clear_radius) { near.push(q); zmax = Math.max(zmax, this.cen[3 * q + 2]); }
        let n = 0; for (const q of near) if (this.cen[3 * q + 2] >= zmax - 0.5 * this.layerH && this._deactivate(q)) n++;
        if (n) { this.lastClear[h] = now; if (this.t0 === null) this.t0 = now; }
      }
      this.now = now; return out;
    }
    _volProject(q, fixed) {   // restriccion de volumen (sin reservas de memoria: bucle caliente)
      const X = this.x, t = this.tet, i0 = t[4 * q], i1 = t[4 * q + 1], i2 = t[4 * q + 2], i3 = t[4 * q + 3];
      const a = 3 * i0, b = 3 * i1, c = 3 * i2, d = 3 * i3;
      const x0 = X[a], y0 = X[a + 1], z0 = X[a + 2], x1 = X[b], y1 = X[b + 1], z1 = X[b + 2], x2 = X[c], y2 = X[c + 1], z2 = X[c + 2], x3 = X[d], y3 = X[d + 1], z3 = X[d + 2];
      // gradientes (x6): g0 = (p3-p1)x(p2-p1), g1 = (p2-p0)x(p3-p0), g2 = (p3-p0)x(p1-p0), g3 = (p1-p0)x(p2-p0)
      const ax = x3 - x1, ay = y3 - y1, az = z3 - z1, bx = x2 - x1, by = y2 - y1, bz = z2 - z1;
      const g0x = ay * bz - az * by, g0y = az * bx - ax * bz, g0z = ax * by - ay * bx;
      const ux = x1 - x0, uy = y1 - y0, uz = z1 - z0, vx = x2 - x0, vy = y2 - y0, vz = z2 - z0, wx = x3 - x0, wy = y3 - y0, wz = z3 - z0;
      const g1x = vy * wz - vz * wy, g1y = vz * wx - vx * wz, g1z = vx * wy - vy * wx;
      const g2x = wy * uz - wz * uy, g2y = wz * ux - wx * uz, g2z = wx * uy - wy * ux;
      const g3x = uy * vz - uz * vy, g3y = uz * vx - ux * vz, g3z = ux * vy - uy * vx;
      const w0 = fixed[i0] ? 0 : 1, w1 = fixed[i1] ? 0 : 1, w2 = fixed[i2] ? 0 : 1, w3 = fixed[i3] ? 0 : 1;
      const wsum = (w0 * (g0x * g0x + g0y * g0y + g0z * g0z) + w1 * (g1x * g1x + g1y * g1y + g1z * g1z) + w2 * (g2x * g2x + g2y * g2y + g2z * g2z) + w3 * (g3x * g3x + g3y * g3y + g3z * g3z)) / 36;
      if (wsum < 1e-18) return;
      const vol = (ux * g1x + uy * g1y + uz * g1z) / 6;
      const lam = (-this.cfg.volume_stiffness * (vol - this.restVol[q])) / wsum / 6;
      if (w0) { X[a] += lam * g0x; X[a + 1] += lam * g0y; X[a + 2] += lam * g0z; }
      if (w1) { X[b] += lam * g1x; X[b + 1] += lam * g1y; X[b + 2] += lam * g1z; }
      if (w2) { X[c] += lam * g2x; X[c + 1] += lam * g2y; X[c + 2] += lam * g2z; }
      if (w3) { X[d] += lam * g3x; X[d + 1] += lam * g3y; X[d + 2] += lam * g3z; }
    }
    /** triangulos de superficie (caras de tetraedros activos no compartidas), orientados hacia fuera */
    surface() {
      const out = [];
      for (const ft of this.faceTets) { const act = ft.filter(([q]) => this.active[q]); if (act.length !== 1) continue; const [, v] = act[0]; out.push(v[0], v[1], v[2]); }
      return Uint32Array.from(out);
    }
    nodePos(i) { const nd = this.nodes[i], X = this.x, p = [0, 0, 0]; for (let e = 0; e < 4; e++) { const n = this.tet[4 * nd.q + e]; for (let d = 0; d < 3; d++) p[d] += nd.b[e] * X[3 * n + d]; } return p; }
    exposure(i) { const a = this.nodes[i].above; if (!a.length) return 1; let n = 0; for (const q of a) if (!this.active[q]) n++; return n / a.length; }
    clearedPct() { if (!this.nTarget) return 0; let n = 0; for (let q = 0; q < this.M; q++) if (this.inTarget[q] && !this.active[q]) n++; return Math.round((1000 * n) / this.nTarget) / 10; }
    maxDisp() { let m = 0; for (let n = 0; n < this.N; n++) if (this.nodeRef[n]) m = Math.max(m, Math.hypot(this.x[3 * n] - this.rest[3 * n], this.x[3 * n + 1] - this.rest[3 * n + 1], this.x[3 * n + 2] - this.rest[3 * n + 2])); return m; }
    report() {
      const now = this.now ?? 0, exp = this.nodes.map((_, i) => this.exposure(i));
      return { malla: { nodos: this.N, tetraedros: this.M, aristas: this.E }, zona_objetivo_despejada_pct: this.clearedPct(),
        ganglios_expuestos: exp.filter((e) => e >= this.cfg.node_exposed_fraction).length, ganglios_total: this.nodes.length,
        exposicion_por_ganglio: Object.fromEntries(this.nodes.map((n, i) => [n.name, Math.round(exp[i] * 100) / 100])),
        agarres_grasa: this.grasps, traccion_max: r3(this.tractionMax), umbral_desgarro: this.cfg.tear_threshold, desgarros: this.tears.length,
        desgarros_cerca_de_critica: this.tears.filter((e) => e.cerca_estructura_critica).length, eventos_desgarro: this.tears.slice(), sangrados_menores: this.bleeds.length,
        tetraedros_retirados: this.removed, tiempo_s: this.t0 === null ? 0 : Math.round((now - this.t0) * 10) / 10,
        limites: "Simulacion 3D aproximada (PBD): rigidez, umbral de desgarro y sangrado no estan calibrados con tejido real." };
    }
  }

  // ---------------- registro AR ----------------
  /** homografia 3x3 (fila mayor, h33=1) que lleva src[i] -> dst[i] (4 pares) */
  function homography(src, dst) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) { const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u); A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v); }
    for (let c = 0; c < 8; c++) { let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]]; if (Math.abs(A[c][c]) < 1e-12) return null;
      for (let r = 0; r < 8; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
    return [...b.map((v, i) => v / A[i][i]), 1];
  }
  const applyH = (H, x, y) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; };
  function invH(H) {
    if (!H) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const [a, b, c, d, e, f, g, h, i] = H, A = e * i - f * h, B = -(d * i - f * g), Cc = d * h - e * g, det = a * A + b * B + c * Cc;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), Cc, -(a * h - b * g), a * e - b * d].map((v) => v / det);
  }
  /** pose (R fila mayor, t) del plano z=0 a partir de H y la focal (punto principal en el centro). Convencion OpenCV. */
  /** focal estimada de la homografia (pixeles cuadrados, punto principal conocido); null si el plano esta casi frontal */
  function focalFromH(H, cx, cy) {
    if (!H) return null;
    const h = [H[0] - cx * H[6], H[1] - cx * H[7], H[3] - cy * H[6], H[4] - cy * H[7], H[6], H[7]];   // [h11,h12,h21,h22,h31,h32]
    const est = [];
    if (Math.abs(h[4] * h[5]) > 1e-12) est.push(-(h[0] * h[1] + h[2] * h[3]) / (h[4] * h[5]));
    const d = h[4] * h[4] - h[5] * h[5]; if (Math.abs(d) > 1e-12) est.push(-(h[0] * h[0] + h[2] * h[2] - h[1] * h[1] - h[3] * h[3]) / d);
    const ok = est.filter((v) => v > 0 && Number.isFinite(v)).map(Math.sqrt);
    return ok.length ? ok.reduce((x, y) => x + y, 0) / ok.length : null;
  }
  function poseFromH(H, f, cx, cy) {
    const det = H && (H[0] * (H[4] * H[8] - H[5] * H[7]) - H[1] * (H[3] * H[8] - H[5] * H[6]) + H[2] * (H[3] * H[7] - H[4] * H[6]));
    if (!H || !Number.isFinite(det) || Math.abs(det) < 1e-12 || !Number.isFinite(f) || !f) return { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 2] };
    const Ki = (u, v, w) => [(u - cx * w) / f, (v - cy * w) / f, w];
    let b1 = Ki(H[0], H[3], H[6]), b2 = Ki(H[1], H[4], H[7]), b3 = Ki(H[2], H[5], H[8]);
    const denom = Math.hypot(...b1) + Math.hypot(...b2);
    if (denom < 1e-12) return { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 2] };
    let lam = 2 / denom; if (b3[2] * lam < 0) lam = -lam;
    let r1 = b1.map((v) => v * lam), r2 = b2.map((v) => v * lam); const t = b3.map((v) => v * lam);
    const n1 = Math.hypot(...r1) || 1; r1 = r1.map((v) => v / n1); const dot = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
    r2 = r2.map((v, k) => v - dot * r1[k]); const n2 = Math.hypot(...r2) || 1; r2 = r2.map((v) => v / n2);
    const r3v = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]];
    return { R: [r1[0], r2[0], r3v[0], r1[1], r2[1], r3v[1], r1[2], r2[2], r3v[2]], t };
  }
  /** blobs de un rango HSV (escala OpenCV) en una imagen RGBA reducida: centroides y areas, de mayor a menor */
  function colorBlobs(rgba, w, h, r, minArea, rgbToHsv) {
    const lab = new Int32Array(w * h).fill(-1), m = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) { const q = rgbToHsv(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]);
      m[i] = q[0] >= r.lower[0] && q[0] <= r.upper[0] && q[1] >= r.lower[1] && q[1] <= r.upper[1] && q[2] >= r.lower[2] && q[2] <= r.upper[2] ? 1 : 0; }
    const blobs = [], stack = [];
    for (let i = 0; i < w * h; i++) { if (!m[i] || lab[i] >= 0) continue; const id = blobs.length; let a = 0, sx = 0, sy = 0; stack.push(i); lab[i] = id;
      while (stack.length) { const p = stack.pop(), x = p % w, y = (p - x) / w; a++; sx += x; sy += y;
        for (const q of [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1]) if (q >= 0 && m[q] && lab[q] < 0) { lab[q] = id; stack.push(q); } }
      blobs.push({ x: sx / a, y: sy / a, area: a }); }
    return blobs.filter((b) => b.area >= minArea).sort((a, b) => b.area - a.area);
  }
  /** ordena 4 puntos como [sup-izq, sup-der, inf-der, inf-izq] (en pantalla) */
  function orderCorners(pts) {
    const c = [pts.reduce((s, p) => s + p[0], 0) / 4, pts.reduce((s, p) => s + p[1], 0) / 4];
    const s = pts.slice().sort((a, b) => Math.atan2(a[1] - c[1], a[0] - c[0]) - Math.atan2(b[1] - c[1], b[0] - c[0]));
    let k = 0; for (let i = 1; i < 4; i++) if (s[i][0] + s[i][1] < s[k][0] + s[k][1]) k = i;
    return [0, 1, 2, 3].map((i) => s[(k + i) % 4]);
  }
  const rectCorners = ([[x0, y0], [x1, y1]]) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  /** calidad adaptativa: sube/baja de nivel segun la media de ms del 3D respecto al presupuesto (sim + render) */
  class AdaptiveQuality {
    constructor(levels, budgetMs) { this.levels = levels; this.budget = budgetMs; this.level = 0; this.hist = []; this.cool = 0; }
    push(ms) { this.hist.push(ms); if (this.hist.length > 30) this.hist.shift(); if (this.cool > 0) { this.cool--; return this.level; }
      const avg = this.hist.reduce((a, b) => a + b, 0) / this.hist.length;
      if (this.hist.length >= 15 && avg > this.budget && this.level < this.levels.length - 1) { this.level++; this.hist = []; this.cool = 30; }
      else if (this.hist.length >= 30 && avg < 0.5 * this.budget && this.level > 0) { this.level--; this.hist = []; this.cool = 60; }
      return this.level; }
    get q() { return this.levels[this.level]; }
  }
  return { SoftBody3D, focalFromH, homography, applyH, invH, poseFromH, colorBlobs, orderCorners, rectCorners, AdaptiveQuality, structDist, pointInPoly, OPEN, CLOSED };
});
