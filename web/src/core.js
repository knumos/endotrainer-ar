/* Endotrainer AR - logica pura (sin DOM). Misma geometria que endotrainer/core/geometry.py y anatomy.py.
   Usable en el navegador (window.EndoCore) y en node (module.exports) para los tests de paridad. */
(function (root) {
  "use strict";
  const REF_W = 1280, REF_H = 720, HALF = REF_H / 2;
  const MODEL_XM = REF_W / REF_H, MODEL_YM = 1.0;
  const rad = (d) => (d * Math.PI) / 180;
  const pyRound = (v) => { const r = Math.round(v); return (Math.abs(v % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; }; // round-half-even como Python

  class Transform {
    constructor(w, h, rotDeg = 0, scale = 1, offset = [0, 0]) {
      this.w = w; this.h = h;
      const base = Math.min(w / REF_W, h / REF_H) * HALF;
      this.base = base; this.u = base * scale; this.s = this.u / HALF; this.rotDeg = rotDeg;
      this.cos = Math.cos(rad(rotDeg)); this.sin = Math.sin(rad(rotDeg));
      this.cx = w / 2 + offset[0] * base; this.cy = h / 2 + offset[1] * base;
    }
    toPxF(x, y) { return [this.cx + (this.cos * x - this.sin * y) * this.u, this.cy + (this.sin * x + this.cos * y) * this.u]; }
    toPx(x, y) { const p = this.toPxF(x, y); return [pyRound(p[0]), pyRound(p[1])]; }
    toPxMany(pts) { return pts.map((p) => this.toPxF(p[0], p[1])); }
    toNorm(px, py) {
      const dx = (px - this.cx) / this.u, dy = (py - this.cy) / this.u;
      return [this.cos * dx + this.sin * dy, -this.sin * dx + this.cos * dy];
    }
    pt(dx, dy) { return this.toPx(dx / 360, dy / 360); }        // px de referencia -> pantalla (como Canvas.pt)
    ptF(dx, dy) { return this.toPxF(dx / 360, dy / 360); }
    modelToDisplay(g) { // [a,b,c,d,e,f] para ctx.setTransform: x' = a*x + c*y + e ; y' = b*x + d*y + f
      const a = this.u * this.cos / g, b = -this.u * this.sin / g, c = this.u * this.sin / g, d = this.u * this.cos / g;
      const tx = this.cx - (a * g * MODEL_XM + b * g * MODEL_YM), ty = this.cy - (c * g * MODEL_XM + d * g * MODEL_YM);
      return [a, c, b, d, tx, ty];
    }
  }

  function bevelTransform(w, h, bevelDeg, horizonLock, scale = 1, bevelOffset = 0) {
    const r = rad(bevelDeg);
    return new Transform(w, h, horizonLock ? 0 : -bevelDeg, scale, [bevelOffset * Math.sin(r), bevelOffset * (1 - Math.cos(r))]);
  }

  function distPointSeg(p, a, b) {
    const abx = b[0] - a[0], aby = b[1] - a[1];
    let L2 = abx * abx + aby * aby; if (L2 === 0) L2 = 1e-9;
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / L2));
    return Math.hypot(a[0] + abx * t - p[0], a[1] + aby * t - p[1]);
  }
  function distPointPolyline(p, pts, closed = false) {
    if (pts.length === 1) return Math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]);
    const a = closed ? pts.concat([pts[0]]) : pts;
    let m = Infinity;
    for (let i = 0; i < a.length - 1; i++) m = Math.min(m, distPointSeg(p, a[i], a[i + 1]));
    return m;
  }
  function pointInPolygon(p, P) {
    let inside = false;
    for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
      if ((P[i][1] > p[1]) !== (P[j][1] > p[1]) && p[0] < ((P[j][0] - P[i][0]) * (p[1] - P[i][1])) / (P[j][1] - P[i][1]) + P[i][0]) inside = !inside;
    }
    return inside;
  }

  const KIND_COLOR = { arteria: "arteria", vena: "vena", nervio: "nervio", ureter: "ureter", bronquio: "bronquio", ligamento: "ligamento", nogo: "nogo",
    ganglio: "objetivo", margen: "objetivo", zona: "peligro", via: "trayectoria" };

  function makeStructure(d) {
    return Object.assign({ width: 0.05, critical: false, target: false, closed: false, label_t: 0.5, label_off: [0.06, 0], color: null }, d);
  }
  const structColor = (st) => st.color || KIND_COLOR[st.kind] || "objetivo";

  /** Distancia (px) desde p hasta el BORDE de la estructura (0 = dentro o tocando). = Structure.distance_px */
  function distancePx(st, p, T) {
    const P = T.toPxMany(st.pts);
    if (st.kind === "ganglio") return Math.max(0, Math.hypot(p[0] - P[0][0], p[1] - P[0][1]) - st.width * T.u);
    if (st.kind === "zona") return pointInPolygon(p, P) ? 0 : distPointPolyline(p, P, true);
    return Math.max(0, distPointPolyline(p, P, st.closed) - (st.width * T.u) / 2);
  }

  function labelPoint(st, T) {
    const a = st.pts; let x, y;
    if (a.length === 1) { [x, y] = a[0]; } else {
      const seg = []; const cum = [0];
      for (let i = 0; i < a.length - 1; i++) { seg.push(Math.hypot(a[i + 1][0] - a[i][0], a[i + 1][1] - a[i][1])); cum.push(cum[i] + seg[i]); }
      const t = st.label_t * cum[cum.length - 1];
      let i = 0; while (i + 1 < cum.length && cum[i + 1] <= t) i++;
      i = Math.min(i, seg.length - 1);
      const f = (t - cum[i]) / (seg[i] || 1);
      x = a[i][0] + f * (a[i + 1][0] - a[i][0]); y = a[i][1] + f * (a[i + 1][1] - a[i][1]);
    }
    return T.toPx(x + st.label_off[0], y + st.label_off[1]);
  }

  class AlertManager {
    constructor(cfg) {
      const c = cfg || {};
      this.warn = c.warn_distance ?? 0.10; this.crit = c.critical_distance ?? 0.025;
      this.cooldown = c.cooldown_s ?? 1.5; this.collRatio = c.collision_ratio ?? 0.06;
      this.reset();
    }
    reset() {
      this.invasions = 0; this.perStructure = {}; this.collisions = 0;
      this.lastCount = new Map(); this.inside = new Set();
      this.levels = {}; this.banner = null; this.collisionNow = false;
    }
    _count(key, now) {
      if (this.inside.has(key)) return false;
      this.inside.add(key);
      if (now - (this.lastCount.has(key) ? this.lastCount.get(key) : -1e9) < this.cooldown) return false;
      this.lastCount.set(key, now); return true;
    }
    update(tips, structures, T, now, collision = false, handNames = {}) {
      this.levels = {}; let worst = [0, null];
      const warnPx = this.warn * T.u, critPx = this.crit * T.u;
      for (const [hand, p] of Object.entries(tips)) {
        if (!p) { for (const st of structures) this.inside.delete(hand + "|" + st.name); continue; }
        for (const st of structures) {
          if (!st.critical) continue;
          const d = distancePx(st, p, T);
          const lvl = d <= critPx ? 2 : d <= warnPx ? 1 : 0;
          const key = hand + "|" + st.name;
          if (lvl === 2) { if (this._count(key, now)) { this.invasions++; this.perStructure[st.name] = (this.perStructure[st.name] || 0) + 1; } }
          else this.inside.delete(key);
          if (lvl) {
            this.levels[st.name] = Math.max(lvl, this.levels[st.name] || 0);
            if (lvl > worst[0] || (lvl === worst[0] && worst[1] && d < worst[1][2])) worst = [lvl, [st.name, handNames[hand] || hand, d]];
          }
        }
      }
      this.collisionNow = false;
      if (collision) {
        const a = tips.izquierda, b = tips.derecha;
        if (a && b && Math.hypot(a[0] - b[0], a[1] - b[1]) < this.collRatio * Math.min(T.w, T.h)) {
          this.collisionNow = true; if (this._count("choque", now)) this.collisions++;
        } else this.inside.delete("choque");
      }
      if (this.collisionNow) this.banner = ["peligro", "¡CHOQUE DE INSTRUMENTOS! Separa los planos de trabajo"];
      else if (worst[0] === 2) this.banner = ["peligro", `PELIGRO: contacto con ${worst[1][0]} (${worst[1][1]})`];
      else if (worst[0] === 1) this.banner = ["objetivo", `Precaución: cerca de ${worst[1][0]} (${worst[1][1]})`];
      else this.banner = null;
      return this.levels;
    }
  }

  /** Mascara de grasa del modo 6 en espacio del MODELO (G px por unidad), como overlays/dissection.py */
  class DissectionMask {
    constructor(d) {
      this.d = d; this.G = d.grid_px_per_unit;
      this.W = Math.trunc(2 * MODEL_XM * this.G); this.H = Math.trunc(2 * MODEL_YM * this.G);
      this.reset();
    }
    toModel(x, y) { return [(x + MODEL_XM) * this.G, (y + MODEL_YM) * this.G]; }
    _fillPoly(mask, pts) {
      const P = pts.map((p) => this.toModel(p[0], p[1]).map(Math.trunc));
      let y0 = Infinity, y1 = -Infinity, x0 = Infinity, x1 = -Infinity;
      for (const p of P) { y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); }
      for (let y = Math.max(0, y0); y <= Math.min(this.H - 1, y1); y++)
        for (let x = Math.max(0, x0); x <= Math.min(this.W - 1, x1); x++)
          if (pointInPolygon([x + 0.5, y + 0.5], P) || distPointPolyline([x, y], P, true) <= 0.5) mask[y * this.W + x] = 255;
    }
    reset() {
      this.fat = new Uint8Array(this.W * this.H); this._fillPoly(this.fat, this.d.field);
      this.target = new Uint8Array(this.W * this.H); this._fillPoly(this.target, this.d.target);
      this.targetPx = Math.max(1, this.target.reduce((s, v) => s + (v > 0), 0));
      this.t0 = null; this.tLast = null; this._expCache = new Map();
    }
    /** borra un disco alrededor de la punta (coords normalizadas); devuelve el centro en px de modelo */
    fatAt(x, y) { const [fx, fy] = this.toModel(x, y), mx = Math.trunc(fx), my = Math.trunc(fy); return mx >= 0 && mx < this.W && my >= 0 && my < this.H && this.fat[my * this.W + mx] > 0; }
    clear(nx, ny, now, radius) {
      const r = Math.max(1, Math.trunc(radius * this.G));
      const [fx, fy] = this.toModel(nx, ny); const mx = Math.trunc(fx), my = Math.trunc(fy);
      if (mx >= 0 && mx < this.W && my >= 0 && my < this.H && this.fat[my * this.W + mx]) { if (this.t0 === null) this.t0 = now; this.tLast = now; }
      for (let y = Math.max(0, my - r); y <= Math.min(this.H - 1, my + r); y++)
        for (let x = Math.max(0, mx - r); x <= Math.min(this.W - 1, mx + r); x++)
          if ((x - mx) ** 2 + (y - my) ** 2 <= r * r) this.fat[y * this.W + x] = 0;
      return [mx, my, r];
    }
    _structPixels(st) {
      if (this._expCache.has(st.name)) return this._expCache.get(st.name);
      const P = (st.restPts || st.pts).map((p) => this.toModel(p[0], p[1]).map(Math.trunc));
      const thick = Math.max(1, Math.trunc(st.width * this.G));
      const lim = st.kind === "ganglio" ? thick : thick / 2;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of P) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
      const idx = [];
      for (let y = Math.max(0, Math.floor(y0 - lim)); y <= Math.min(this.H - 1, Math.ceil(y1 + lim)); y++)
        for (let x = Math.max(0, Math.floor(x0 - lim)); x <= Math.min(this.W - 1, Math.ceil(x1 + lim)); x++)
          if (distPointPolyline([x, y], P, false) <= lim) idx.push(y * this.W + x);
      this._expCache.set(st.name, idx); return idx;
    }
    exposure(st) {
      const idx = this._structPixels(st); if (!idx.length) return 1;
      let covered = 0; for (const i of idx) if (this.fat[i]) covered++;
      return 1 - covered / idx.length;
    }
    metrics(structures, now) {
      let n = 0; for (let i = 0; i < this.fat.length; i++) if (this.target[i] && this.fat[i]) n++;
      const nodes = structures.filter((s) => s.kind === "ganglio");
      const exposed = nodes.filter((s) => this.exposure(s) >= this.d.node_exposed_fraction).length;
      const t = this.t0 === null ? 0 : now - this.t0;
      return { zona_objetivo_despejada_pct: Math.round(1000 * (1 - n / this.targetPx)) / 10, ganglios_expuestos: exposed,
        ganglios_total: nodes.length, tiempo_s: Math.round(t * 10) / 10 };
    }
  }


  /** Tejido 2D del modo 6 (= endotrainer/core/tissue.py): malla PBD con restricciones de distancia (Jacobi). */
  class TissueSim {
    constructor(cfg) {
      this.cfg = { ...cfg }; let sp = cfg.spacing, nx, ny;
      for (;;) { nx = Math.round((2 * MODEL_XM) / sp) + 1; ny = Math.round((2 * MODEL_YM) / sp) + 1; if (nx * ny <= cfg.max_nodes) break; sp *= 1.1; }
      this.nx = nx; this.ny = ny; this.sx = (2 * MODEL_XM) / (nx - 1); this.sy = (2 * MODEL_YM) / (ny - 1);
      const n = nx * ny; this.rest = new Float64Array(2 * n);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const k = j * nx + i; this.rest[2 * k] = -MODEL_XM + i * this.sx; this.rest[2 * k + 1] = -MODEL_YM + j * this.sy; }
      const E = [];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const k = j * nx + i;
        if (i + 1 < nx) E.push(k, k + 1); if (j + 1 < ny) E.push(k, k + nx); if (i + 1 < nx && j + 1 < ny) E.push(k, k + nx + 1, k + 1, k + nx); }
      this.E = Int32Array.from(E); const m = E.length / 2; this.L0 = new Float64Array(m); this.deg = new Float64Array(n);
      for (let e = 0; e < m; e++) { const a = this.E[2 * e], b = this.E[2 * e + 1];
        this.L0[e] = Math.hypot(this.rest[2 * b] - this.rest[2 * a], this.rest[2 * b + 1] - this.rest[2 * a + 1]); this.deg[a]++; this.deg[b]++; }
      this.corr = new Float64Array(2 * n); this.reset();
    }
    get nNodes() { return this.nx * this.ny; }
    reset() { this.x = Float64Array.from(this.rest); this.xp = Float64Array.from(this.rest); this.grab = {}; this.prevState = {};
      this.grabs = 0; this.tears = []; this.maxTraction = 0; this.bleeds = []; this.banner = null; this.bannerUntil = -1e9; this.lastNow = 0; }
    dispAt(x, y) {
      const fx = Math.min(Math.max((x + MODEL_XM) / this.sx, 0), this.nx - 1.000001), fy = Math.min(Math.max((y + MODEL_YM) / this.sy, 0), this.ny - 1.000001);
      const i = Math.trunc(fx), j = Math.trunc(fy), a = fx - i, b = fy - j, k = j * this.nx + i, X = this.x, R = this.rest, nx = this.nx;
      const D = (q, c) => X[2 * q + c] - R[2 * q + c];
      return [0, 1].map((c) => D(k, c) * (1 - a) * (1 - b) + D(k + 1, c) * a * (1 - b) + D(k + nx, c) * (1 - a) * b + D(k + nx + 1, c) * a * b);
    }
    traction(h, tip) { const g = this.grab[h]; return !g || !tip ? 0 : Math.hypot(tip[0] - g.tip0[0], tip[1] - g.tip0[1]); }
    _fatNear(tip, fatAt) { const r = this.cfg.grab_radius; if (fatAt(tip[0], tip[1])) return true;
      for (let a = 0; a < 8; a++) if (fatAt(tip[0] + r * Math.cos((a * Math.PI) / 4), tip[1] + r * Math.sin((a * Math.PI) / 4))) return true; return false; }
    _pin(ntips) { for (const [h, g] of Object.entries(this.grab)) { const t = ntips[h]; g.idx.forEach((q, n) => { this.x[2 * q] = g.off[2 * n] + t[0]; this.x[2 * q + 1] = g.off[2 * n + 1] + t[1]; }); } }
    step(ntips, states, fatAt, now, vesselDist) {
      const c = this.cfg, ev = [], N = this.nNodes; this.lastNow = now;
      for (const h of [...new Set([...Object.keys(ntips), ...Object.keys(states), ...Object.keys(this.grab)])].sort()) {
        const tip = ntips[h] ?? null, s = states[h] ?? null;
        if (s !== CLOSED || !tip) delete this.grab[h];
        else if ((this.prevState[h] ?? null) !== CLOSED && !(h in this.grab) && this._fatNear(tip, fatAt)) {
          const idx = []; for (let q = 0; q < N; q++) if (Math.hypot(this.x[2 * q] - tip[0], this.x[2 * q + 1] - tip[1]) <= c.grab_radius) idx.push(q);
          if (idx.length) { const off = new Float64Array(2 * idx.length); idx.forEach((q, n) => { off[2 * n] = this.x[2 * q] - tip[0]; off[2 * n + 1] = this.x[2 * q + 1] - tip[1]; });
            this.grab[h] = { idx, off, tip0: [tip[0], tip[1]], t: now }; this.grabs++; }
        }
        this.prevState[h] = s;
      }
      const X = this.x, P = this.xp, R = this.rest;
      for (let i = 0; i < 2 * N; i++) { const v = (X[i] - P[i]) * c.damping; P[i] = X[i]; X[i] = X[i] + v; X[i] = X[i] + (R[i] - X[i]) * c.home_k; }
      const E = this.E, M = this.L0.length, C = this.corr;
      for (let it = 0; it < c.iterations; it++) {
        this._pin(ntips); C.fill(0);
        for (let e = 0; e < M; e++) { const a = E[2 * e], b = E[2 * e + 1], dx = X[2 * b] - X[2 * a], dy = X[2 * b + 1] - X[2 * a + 1], L = Math.hypot(dx, dy);
          const k = L > 1e-12 ? ((L - this.L0[e]) / Math.max(L, 1e-12)) * 0.5 * c.stiffness : 0;
          C[2 * a] += k * dx; C[2 * a + 1] += k * dy; C[2 * b] += -(k * dx); C[2 * b + 1] += -(k * dy); }
        for (let q = 0; q < N; q++) { X[2 * q] = X[2 * q] + C[2 * q] / this.deg[q]; X[2 * q + 1] = X[2 * q + 1] + C[2 * q + 1] / this.deg[q]; }
      }
      this._pin(ntips);
      for (const h of Object.keys(this.grab).sort()) {
        const tr = this.traction(h, ntips[h]); this.maxTraction = Math.max(this.maxTraction, tr);
        if (tr > c.tear_traction) {
          const t0 = this.grab[h].tip0; delete this.grab[h];
          const near = vesselDist ? vesselDist(t0[0], t0[1]) : [1e9, null], r = (v, d) => Math.round(v * 10 ** d) / 10 ** d;
          const e = { t: r(now, 2), mano: h, x: r(t0[0], 4), y: r(t0[1], 4), traccion: r(tr, 3), sangrado: "menor", cerca_de_vaso: near[0] <= c.bleed_near_vessel ? near[1] : null };
          this.tears.push(e); ev.push(e); this.bleeds.push([t0, now]);
          this.banner = "DESGARRO DE GRASA: sangrado menor" + (e.cerca_de_vaso ? ` junto a ${e.cerca_de_vaso}` : ""); this.bannerUntil = now + c.banner_s;
        }
      }
      if (now > this.bannerUntil) this.banner = null;
      return ev;
    }
    lastTip(h) { const g = this.grab[h]; if (!g) return null; const q = g.idx[0]; return [this.x[2 * q] - g.off[0], this.x[2 * q + 1] - g.off[1]]; }
    strainedEdges(minStrain = 0.06, full = 0.5) {
      const out = [], X = this.x, E = this.E;
      for (let e = 0; e < this.L0.length; e++) { const a = E[2 * e], b = E[2 * e + 1], sN = Math.hypot(X[2 * b] - X[2 * a], X[2 * b + 1] - X[2 * a + 1]) / this.L0[e] - 1;
        if (sN > minStrain) out.push([a, b, Math.min(1, Math.max(0, sN / full))]); }
      return out;
    }
    maxDisp() { let m = 0; for (let q = 0; q < this.nNodes; q++) m = Math.max(m, Math.hypot(this.x[2 * q] - this.rest[2 * q], this.x[2 * q + 1] - this.rest[2 * q + 1])); return m; }
    report() { return { agarres_grasa: this.grabs, traccion_max: Math.round(this.maxTraction * 1000) / 1000, desgarros: this.tears.length,
      sangrados_menores: this.bleeds.length, eventos_desgarro: this.tears.map((e) => ({ ...e })), malla_nodos: this.nNodes, umbral_desgarro: this.cfg.tear_traction }; }
  }


  /** Hilo de sutura (= endotrainer/core/suture.py) */
  function needlePoints(n) {
    const ref = []; for (let i = -150; i <= 150; i += 10) ref.push([i / 360, Math.trunc(40 * Math.sin(i * 0.03)) / 360]);
    return linspaceIdxRound(ref.length, n).map((k) => ref[k]);
  }
  function linspaceIdxRound(len, n) {   // = np.linspace(0, len-1, n).round() (redondeo bancario como numpy)
    const out = []; for (let i = 0; i < n; i++) { const v = n === 1 ? 0 : (i * (len - 1)) / (n - 1), f = Math.floor(v), d = v - f;
      out.push(d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1); } return out;
  }
  function percentile(v, q) { const a = Array.from(v).sort((x, y) => x - y); if (!a.length) return null;
    const r = (q / 100) * (a.length - 1), i = Math.floor(r), f = r - i; return i + 1 >= a.length ? a[i] : a[i] + (a[i + 1] - a[i]) * f; }
  function tensionLabel(sag, c) { return sag === null ? "sin datos" : sag < c.sag_tight ? "tensa" : sag < c.sag_loose ? "adecuada" : "floja"; }
  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  class SutureMonitor {
    constructor(cfg, n) { this.cfg = { ...cfg }; this.n = n; this.planned = needlePoints(n); this.reset(); }
    reset() { this.done = {}; this.cur = null; this.absent = 0; this.present = 0; this.armed = false; this.lastCount = 0; this.lastFeedback = ""; }
    /** pts: array plano [x0,y0,x1,y1,...] normalizado */
    sag(pts, a, b) {
      const c = this.cfg, vx = b[0] - a[0], vy = b[1] - a[1], L = Math.hypot(vx, vy), N = pts.length / 2;
      if (L < 1e-6 || !N) return null;
      const t = new Float64Array(N), perp = new Float64Array(N); let cur = -1, dmin = Infinity;
      for (let k = 0; k < N; k++) { const px = pts[2 * k] - a[0], py = pts[2 * k + 1] - a[1]; t[k] = (px * vx + py * vy) / (L * L); perp[k] = Math.abs(px * vy - py * vx) / L;
        const d = Math.hypot(px, py); if (d < dmin) { dmin = d; cur = k; } }
      if (dmin > c.tolerance) return null;
      const path = [cur], r = c.sag_walk_step; let reached = false;
      for (let it = 0; it < Math.trunc(4 / r); it++) {
        if (Math.hypot(pts[2 * cur] - b[0], pts[2 * cur + 1] - b[1]) <= c.tolerance * 0.5) { reached = true; break; }
        let best = -1;
        for (const rr of [r, r * (c.sag_gap_factor || 3)]) { if (best >= 0) break;   // salto de huecos pequenos
          const tmax = 1.0 + (c.tolerance * 0.5) / L;
          for (let k = 0; k < N; k++) if (Math.hypot(pts[2 * k] - pts[2 * cur], pts[2 * k + 1] - pts[2 * cur + 1]) <= rr && t[k] > t[cur] && t[k] <= tmax && perp[k] <= c.sag_corridor * L && (best < 0 || t[k] > t[best])) best = k; }
        if (best < 0) return null; cur = best; path.push(cur);
      }
      if (!reached) return null;
      const sel = path.filter((k) => c.sag_t_range[0] < t[k] && t[k] < c.sag_t_range[1]).map((k) => perp[k]);
      return sel.length < 3 ? null : percentile(sel, c.sag_percentile) / L;
    }
    update(pts, step, now) {
      const c = this.cfg; if (step !== this.cur) { this.cur = step; this.absent = 0; this.present = 0; this.armed = false; }
      if (step == null || step >= this.n || step in this.done) return null;
      const P = this.planned[step], N = pts.length / 2; let cnt = 0, sx = 0, sy = 0;
      for (let k = 0; k < N; k++) if (Math.hypot(pts[2 * k] - P[0], pts[2 * k + 1] - P[1]) <= c.tolerance) { cnt++; sx += pts[2 * k]; sy += pts[2 * k + 1]; }
      this.lastCount = cnt;
      if (cnt < c.min_pixels) { this.absent++; this.present = 0; if (this.absent >= c.arm_frames) this.armed = true; return null; }
      this.absent = 0; if (!this.armed) return null;
      if (++this.present < c.confirm_frames) return null;
      const cross = [sx / cnt, sy / cnt], off = Math.hypot(cross[0] - P[0], cross[1] - P[1]);
      const rec = { punto: step + 1, t: Math.round(now * 100) / 100, cruce: [r4(cross[0]), r4(cross[1])], desviacion: r4(off), centrado: off <= c.centered_fraction * c.tolerance,
        espaciado: null, espaciado_plan: null, espaciado_ok: null, tension_sag: null, tension: "sin datos" };
      const prev = this.done[step - 1];
      if (prev) { const q = prev._cross, Q = this.planned[step - 1], sp = Math.hypot(cross[0] - q[0], cross[1] - q[1]), spp = Math.hypot(P[0] - Q[0], P[1] - Q[1]), sg = this.sag(pts, q, cross);
        Object.assign(rec, { espaciado: r4(sp), espaciado_plan: r4(spp), espaciado_ok: Math.abs(sp - spp) <= c.spacing_tolerance * spp, tension_sag: sg === null ? null : r4(sg), tension: tensionLabel(sg, c) }); }
      rec._cross = cross; this.done[step] = rec; this.lastFeedback = SutureMonitor.feedback(rec); this.present = 0; this.armed = false;
      return rec;
    }
    static feedback(r) {
      let s = `Punto ${r.punto}: ` + (r.centrado ? "centrado" : `desviado ${r.desviacion.toFixed(3)}`);
      if (r.espaciado !== null) s += ` · espaciado ${r.espaciado.toFixed(3)} (plan ${r.espaciado_plan.toFixed(3)}) ${r.espaciado_ok ? "OK" : "IRREGULAR"} · tensión ${r.tension}`;
      return s;
    }
    report() {
      const recs = Object.keys(this.done).map(Number).sort((a, b) => a - b).map((i) => { const { _cross, ...r } = this.done[i]; return r; });
      const sp = recs.filter((r) => r.espaciado !== null).map((r) => r.espaciado), mean = sp.length ? sp.reduce((a, b) => a + b, 0) / sp.length : null;
      const cv = sp.length && mean ? Math.sqrt(sp.reduce((a, x) => a + (x - mean) ** 2, 0) / sp.length) / mean : null, tens = {};
      for (const r of recs) if (r.espaciado !== null) tens[r.tension] = (tens[r.tension] || 0) + 1;
      return { puntos_hechos: recs.length, puntos_total: this.n, por_punto: recs, espaciado_medio: mean === null ? null : r4(mean),
        espaciado_cv: cv === null ? null : Math.round(cv * 1000) / 1000, tension: tens, limites: "Estimacion 2D aproximada: la tension es la flecha visual del hilo, no una fuerza." };
    }
  }
  function sutureDemoThread(planned, k, demo) {
    const cr = []; for (let i = 0; i <= k; i++) cr.push([planned[i][0] + demo.offsets[i][0], planned[i][1] + demo.offsets[i][1]]);
    const start = [planned[0][0] - 0.15, planned[0][1] - 0.2], out = [start]; let prev = start;
    cr.forEach((c, i) => { const sag = i === 0 ? 0.05 : demo.sags[i - 1], vx = c[0] - prev[0], vy = c[1] - prev[1], L = Math.hypot(vx, vy);
      const nx = L > 0 ? -vy / L : 0, ny = L > 0 ? vx / L : 0;
      for (let s = 1; s <= demo.samples; s++) { const t = s / demo.samples, b = 4 * t * (1 - t) * sag * L; out.push([prev[0] + vx * t + nx * b, prev[1] + vy * t + ny * b]); }
      prev = c; });
    out.push([prev[0], prev[1] + demo.tail]); return out;
  }
  /** mascara de hilo (HSV + apertura y cierre 3x3) sobre RGBA w x h -> Uint8Array */
  function inHsvRange(r, g, b, lo, hi) {
    const v = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (v < lo[2] || v > hi[2]) return false;
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b), d = v - mn;
    const s = v === 0 ? 0 : Math.round((255 * d) / v);
    if (s < lo[1] || s > hi[1]) return false;
    let h = 0;
    if (d !== 0) { if (v === r) h = (60 * (g - b)) / d; else if (v === g) h = 120 + (60 * (b - r)) / d; else h = 240 + (60 * (r - g)) / d; }
    if (h < 0) h += 360;
    const hh = Math.round(h / 2) % 180;
    return hh >= lo[0] && hh <= hi[0];
  }
  function threadMask(rgba, w, h, r) {
    let m = new Uint8Array(w * h);
    const lo = r.lower, hi = r.upper;
    for (let i = 0; i < w * h; i++) {
      m[i] = inHsvRange(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2], lo, hi) ? 1 : 0;
    }
    const morph = (src, erode) => { const o = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = erode ? 1 : 0;
        for (let dy = -1; dy <= 1 && v === (erode ? 1 : 0); dy++) for (let dx = -1; dx <= 1; dx++) { const yy = y + dy, xx = x + dx;
          const s = yy < 0 || yy >= h || xx < 0 || xx >= w ? (erode ? 1 : 0) : src[yy * w + xx]; if (erode && !s) { v = 0; break; } if (!erode && s) { v = 1; break; } }
        o[y * w + x] = v; } return o; };
    m = morph(morph(m, true), false); m = morph(morph(m, false), true); return m;
  }

  /** RGB -> HSV en la escala de OpenCV (H 0-179, S,V 0-255) */
  function rgbToHsvCv(r, g, b) {
    const v = Math.max(r, g, b), mn = Math.min(r, g, b), d = v - mn;
    const s = v === 0 ? 0 : (255 * d) / v;
    let h = 0;
    if (d !== 0) { if (v === r) h = (60 * (g - b)) / d; else if (v === g) h = 120 + (60 * (b - r)) / d; else h = 240 + (60 * (r - g)) / d; }
    if (h < 0) h += 360;
    return [Math.round(h / 2) % 180, Math.round(s), v];
  }
  function hsvFromSample(rgba, w, h, x, y, k = 7, dh = 10, ds = 70, dv = 70) {
    const H = [], S = [], V = [];
    for (let yy = Math.max(0, y - k); yy <= Math.min(h - 1, y + k); yy++)
      for (let xx = Math.max(0, x - k); xx <= Math.min(w - 1, x + k); xx++) {
        const i = (yy * w + xx) * 4; const q = rgbToHsvCv(rgba[i], rgba[i + 1], rgba[i + 2]); H.push(q[0]); S.push(q[1]); V.push(q[2]);
      }
    const med = (a) => { a.sort((p, q) => p - q); const m = a.length >> 1; return Math.trunc(a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2); };
    const hh = med(H), ss = med(S), vv = med(V);
    return { lower: [Math.max(0, hh - dh), Math.max(0, ss - ds), Math.max(0, vv - dv)], upper: [Math.min(179, hh + dh), 255, 255] };
  }

  /** Tracker HSV de dos marcadores sobre una imagen reducida (RGBA). Mismo suavizado/retencion que color_marker.py */
  class ColorTracker {
    constructor(markers, opts = {}) {
      this.markers = JSON.parse(JSON.stringify(markers));
      this.minArea = opts.min_area ?? 80; this.smoothing = opts.smoothing ?? 0.5; this.hold = opts.hold_frames ?? 5;
      this.trailLen = opts.trail_len ?? 40;
      this.state = {}; this.lost = {}; this.trails = {}; this.opening = {};
      this.secondRatio = opts.second_blob_min_ratio ?? 0.25; this.maxJawPx = null;
      for (const k in this.markers) { this.state[k] = null; this.lost[k] = 0; this.trails[k] = []; this.opening[k] = null; }
    }
    _detect(rgba, w, h, r, f) {
      const n = w * h, m = new Uint8Array(n), lo = r.lower, hi = r.upper;
      for (let i = 0; i < n; i++) {
        if (inHsvRange(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2], lo, hi)) m[i] = 1;
      }
      // componentes conexas (4-vecinos); la mayor gana
      const lab = new Int32Array(n); const blobs = []; const stack = [];
      for (let i = 0; i < n; i++) {
        if (!m[i] || lab[i]) continue;
        let a = 0, sx = 0, sy = 0; stack.push(i); lab[i] = 1;
        while (stack.length) {
          const j = stack.pop(); const x = j % w, y = (j / w) | 0; a++; sx += x; sy += y;
          if (x > 0 && m[j - 1] && !lab[j - 1]) { lab[j - 1] = 1; stack.push(j - 1); }
          if (x < w - 1 && m[j + 1] && !lab[j + 1]) { lab[j + 1] = 1; stack.push(j + 1); }
          if (y > 0 && m[j - w] && !lab[j - w]) { lab[j - w] = 1; stack.push(j - w); }
          if (y < h - 1 && m[j + w] && !lab[j + w]) { lab[j + w] = 1; stack.push(j + w); }
        }
        blobs.push([(sx / a + 0.5) * f, (sy / a + 0.5) * f, a * f * f]);
      }
      blobs.sort((p, q) => q[2] - p[2]);
      const best = blobs[0];
      if (!best || best[2] < this.minArea) return null;
      let [x, y] = best, opening = 0;
      for (const b of blobs.slice(1, 3)) {          // segunda mordaza (mismo color): punto medio + apertura
        if (b[2] < Math.max(this.minArea * 0.5, this.secondRatio * best[2])) break;
        const d = Math.hypot(b[0] - best[0], b[1] - best[1]);
        if (this.maxJawPx == null || d <= this.maxJawPx) { x = (x + b[0]) / 2; y = (y + b[1]) / 2; opening = d; break; }
      }
      return [x, y, best[2], opening];
    }
    /** rgba de tamano w x h; f = factor de escala a pantalla. Devuelve {mano: [x,y] | null} en px de pantalla */
    update(rgba, w, h, f) {
      const tips = {};
      for (const [name, r] of Object.entries(this.markers)) {
        const d = this._detect(rgba, w, h, r, f); const prev = this.state[name];
        if (!d) {
          this.lost[name]++;
          if (prev && this.lost[name] <= this.hold) tips[name] = [Math.trunc(prev[0]), Math.trunc(prev[1])];
          else { this.state[name] = null; this.trails[name] = []; tips[name] = null; this.opening[name] = null; }
          continue;
        }
        this.lost[name] = 0; let [x, y] = d; this.opening[name] = d[3];
        if (prev) { const k = this.smoothing; x = k * prev[0] + (1 - k) * x; y = k * prev[1] + (1 - k) * y; }
        this.state[name] = [x, y];
        this.trails[name].push([Math.trunc(x), Math.trunc(y)]); if (this.trails[name].length > this.trailLen) this.trails[name].shift();
        tips[name] = [Math.trunc(x), Math.trunc(y)];
      }
      return tips;
    }
  }

  /** Pinza ABIERTA/CERRADA con histeresis + agarres + 'pinza sobre estructura critica' (= core/grasp.py) */
  const OPEN = "ABIERTA", CLOSED = "CERRADA";
  class GraspMonitor {
    constructor(cfg) { this.cfg = { ...cfg }; this.thr = {};
      // antirrebote de cierre y retencion por oclusion (APROXIMADO; igual que endotrainer/core/grasp.py)
      this.debounce = Math.max(0, Number(this.cfg.close_debounce_s ?? 0.08));
      this.holdS = Math.min(0.3, Math.max(0, Number(this.cfg.occlusion_hold_s ?? 0.3))); this.reset(); }
    reset() { this.state = {}; this.opening = {}; this.grasps = {}; this.closedTime = {}; this.critical = 0; this.perStructure = {}; this.events = []; this.banner = null; this.bannerUntil = -1e9; this._last = null; this._pending = {}; this._lostT0 = {}; this.holding = {}; }
    thresholds(h) { return this.thr[h] || [this.cfg.close_threshold, this.cfg.open_threshold]; }
    calibrate(closed, opened) {
      const out = {};
      for (const [h, c] of Object.entries(closed)) { const o = opened[h]; if (c == null || o == null || o - c < this.cfg.calib_min_span) continue;
        out[h] = [c + this.cfg.calib_close_frac * (o - c), c + this.cfg.calib_open_frac * (o - c)]; }
      if (!Object.keys(out).length) throw new Error("Calibración de pinza fallida: no se vio la diferencia abierta/cerrada");
      Object.assign(this.thr, out); return out;
    }
    update(openings, tips, structures, T, now) {
      const dt = this._last === null ? 0 : Math.max(0, now - this._last); this._last = now; const ev = [];
      for (const [hand, o] of Object.entries(openings)) {
        const prev = this.state[hand] ?? null; this.opening[hand] = o;
        if (o == null) {
          delete this._pending[hand]; if (!(hand in this._lostT0)) this._lostT0[hand] = now; const t0 = this._lostT0[hand];
          if (prev === CLOSED && this.holdS > 0 && now - t0 < this.holdS) { this.holding[hand] = true; this.closedTime[hand] = (this.closedTime[hand] || 0) + dt; }
          else { this.state[hand] = null; this.holding[hand] = false; }
          continue;
        }
        delete this._lostT0[hand]; this.holding[hand] = false;
        const [c, op] = this.thresholds(hand);
        let nw = prev;
        if (prev === null) nw = o < (c + op) / 2 ? CLOSED : OPEN;
        else if (prev === OPEN && (o < c || hand in this._pending)) {
          if (o > op) { delete this._pending[hand]; nw = OPEN; }
          else { if (!(hand in this._pending)) this._pending[hand] = now;
            nw = now - this._pending[hand] >= this.debounce - 1e-9 ? CLOSED : OPEN; if (nw === CLOSED) delete this._pending[hand]; }
        } else if (prev === CLOSED && o > op) nw = OPEN;
        if (prev === CLOSED && nw === CLOSED) this.closedTime[hand] = (this.closedTime[hand] || 0) + dt;
        if (prev === OPEN && nw === CLOSED) {
          this.grasps[hand] = (this.grasps[hand] || 0) + 1;
          let hit = null; const p = tips[hand];
          if (p && T && structures && structures.length) { let best = null; for (const s of structures) if (s.critical) { const d = distancePx(s, p, T); if (!best || d < best[0]) best = [d, s.name]; }
            if (best && best[0] <= this.cfg.critical_distance * T.u) hit = best[1]; }
          if (hit) { this.critical++; this.perStructure[hit] = (this.perStructure[hit] || 0) + 1; this.banner = `PINZA SOBRE ESTRUCTURA CRÍTICA: ${hit}`; this.bannerUntil = now + this.cfg.banner_s; }
          const e = { t: Math.round(now * 100) / 100, mano: hand, estructura_critica: hit }; this.events.push(e); ev.push(e);
        }
        this.state[hand] = nw;
      }
      if (now > this.bannerUntil) this.banner = null;
      return ev;
    }
    report() {
      return { agarres_por_mano: { ...this.grasps }, tiempo_cerrada_s: Object.fromEntries(Object.entries(this.closedTime).map(([k, v]) => [k, Math.round(v * 10) / 10])),
        pinza_sobre_critica_total: this.critical, pinza_sobre_critica_por_estructura: { ...this.perStructure },
        umbrales_calibrados: Object.fromEntries(Object.entries(this.thr).map(([k, v]) => [k, v.map((x) => Math.round(x * 1e4) / 1e4)])) };
    }
  }

  function bevelClock(bevel) {
    const total = ((Math.round(bevel * 2) % 720) + 720) % 720;
    const hh = Math.trunc(total / 60) || 12, mm = total % 60;
    return `${hh}:${String(mm).padStart(2, "0")}`;
  }

  function structuresFor(data, modeId) {
    const m = data.modes.find((x) => x.id === modeId);
    const raw = m.anatomy_set ? data.anatomy_sets[m.anatomy_set] : m.anatomy || [];
    return raw.map(makeStructure);
  }
  function stepText(mode, i) {
    if (mode.step_template) {
      const t = mode.step_template, n = mode.needle_points;
      return t.text.replace("{i}", i + 1).replace("{n}", n).replace("{side}", i % 2 === 0 ? t.side_even : t.side_odd);
    }
    return (mode.steps || [])[i] || "";
  }
  const nSteps = (mode) => (mode.step_template ? mode.needle_points : (mode.steps || []).length);

  const api = { REF_W, REF_H, HALF, MODEL_XM, MODEL_YM, Transform, bevelTransform, distPointPolyline, pointInPolygon,
    KIND_COLOR, makeStructure, structColor, distancePx, labelPoint, AlertManager, DissectionMask, rgbToHsvCv, hsvFromSample,
    ColorTracker, GraspMonitor, TissueSim, SutureMonitor, needlePoints, sutureDemoThread, threadMask, percentile, OPEN, CLOSED, bevelClock, structuresFor, stepText, nSteps, pyRound };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.EndoCore = api;
})(typeof window !== "undefined" ? window : globalThis);
