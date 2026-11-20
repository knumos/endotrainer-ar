/* Endotrainer AR - version web (iPad / escritorio). Dibujo con Canvas 2D usando EndoCore (misma geometria que Python). */
window.EndoApp = function () {
  "use strict";
  const C = window.EndoCore;
  const DATA = window.ENDO_DATA;
  const PAL = DATA.colors_rgb;
  const rgb = (c, a = 1) => { const v = typeof c === "string" ? PAL[c] : c; return a === 1 ? `rgb(${v[0]},${v[1]},${v[2]})` : `rgba(${v[0]},${v[1]},${v[2]},${a})`; };
  const barState = (pct, okAt, midFrac = 0.5) => (pct >= okAt ? "ok" : pct >= midFrac * okAt ? "mid" : "low");
  const shortNode = (name) => String(name || "").replace("Ganglio ", "").split(" (")[0];
  function nodeBarRow(items, thr, label) {
    const chips = items.map(([name, frac]) => { const pct = 100 * frac; return { name: `${shortNode(name)} ${pct.toFixed(0)}%`, pct, state: barState(pct, 100 * thr) }; });
    return chips.length ? { bars: true, label: label || "Ganglios:", chips } : null;
  }
  const FONT = '"DejaVu Sans", "Helvetica Neue", Helvetica, Arial, sans-serif';
  const HANDS = Object.keys(DATA.markers_default);

  // ---------------- estado ----------------
  const LS_KEY = "endotrainer_markers_v1";
  const savedMarkers = (() => { try { return JSON.parse(localStorage.getItem(LS_KEY)) || null; } catch (e) { return null; } })();
  const st = {
    mode: 0, steps: {}, alpha: DATA.overlay.alpha, showLegend: true, bevel: 0, lock: false,
    bevelStep: DATA.optic.bevel_step_deg, bevelOffset: DATA.optic.bevel_offset,
    tracking: true, markers: savedMarkers || JSON.parse(JSON.stringify(DATA.markers_default)),
    touchHand: "izquierda", touchTip: null, calibrating: null,
    alerts: new C.AlertManager(DATA.alerts), tips: {}, prevTips: {}, path: {},
    session: { t0: null, last: null, modeTime: {} }, demo: true, demoTips: null, demoAnim: true,
    fps: 0, lastT: null, camStatus: "Demo (sin cámara)", frozenNow: null,
  };
  const modes = {}; const anatomy = {};
  for (const m of DATA.modes) { modes[m.id] = m; st.steps[m.id] = 0; anatomy[m.id] = C.structuresFor(DATA, m.id); }
  // ---------------- 3D (modo 7, solo web) ----------------
  const S3 = window.EndoSim3D, C3 = DATA.sim3d;
  if (C3 && S3) { modes[7] = C3.mode; st.steps[7] = 0; anatomy[7] = C.structuresFor(DATA, 6); }
  let sim3 = null, view3 = null; const perf3 = { sim: [], render: [], frame: [] };
  const REG_KEY = "endotrainer_reg3d_v1";
  st.reg = { manual: C3 ? JSON.parse(JSON.stringify(C3.manual_corners_default)) : null, det: null, lost: 999, src: "manual", place: false, useMarkers: true, cal: false,
    range: C3 ? { lower: C3.markers.lower, upper: C3.markers.upper } : null, H: null, Hi: null, pose: null, blobs: 0 };
  try { const r = JSON.parse(localStorage.getItem(REG_KEY)); if (r && r.manual) st.reg.manual = r.manual; if (r && r.range) st.reg.range = r.range; } catch (e) {}
  const saveReg = () => { try { localStorage.setItem(REG_KEY, JSON.stringify({ manual: st.reg.manual, range: st.reg.range })); } catch (e) {} };
  const quality = C3 && S3 ? new S3.AdaptiveQuality(C3.quality_levels, C3.budget_ms.sim + C3.budget_ms.render) : null;
  st.demoMarkers = true; st.forceQuality = null;
  function ensure3d() {
    if (!sim3) sim3 = new S3.SoftBody3D(C3, anatomy[7], DATA.dissection.target);
    if (!view3 && window.THREE) { try { view3 = window.EndoView3D(DATA, sim3); } catch (e) { view3 = { available: () => false, error: () => String(e) }; } }
    return sim3;
  }
  function demoPadCorners() { const T0 = C.bevelTransform(W, H, 0, false, 1, st.bevelOffset); return C3.manual_corners_default.map((p) => T0.toPxF(p[0], p[1])); }
  function register3d(T, smallRgba) {
    const g = st.reg, pad = S3.rectCorners(C3.markers.pad_rect);
    if (g.useMarkers) {
      if (!smallRgba) { sctx.drawImage(disp, 0, 0, small.width, small.height); smallRgba = sctx.getImageData(0, 0, small.width, small.height).data; }
      const f = W / small.width, bl = S3.colorBlobs(smallRgba, small.width, small.height, g.range, C3.markers.min_area / (f * f) * 4, C.rgbToHsvCv);
      g.blobs = bl.length;
      if (bl.length >= 4) {
        const c = S3.orderCorners(bl.slice(0, 4).map((b) => [(b.x + 0.5) * f, (b.y + 0.5) * f])), a = C3.markers.smoothing;
        g.det = g.det && g.lost < C3.markers.lost_frames ? g.det.map((p, i) => [a * p[0] + (1 - a) * c[i][0], a * p[1] + (1 - a) * c[i][1]]) : c; g.lost = 0;
      } else g.lost++;
    } else g.lost = 999;
    const useDet = g.det && g.lost < C3.markers.lost_frames;
    g.src = useDet ? "marcas" : "manual";
    const scr = useDet ? g.det : g.manual.map((p) => T.toPxF(p[0], p[1]));
    g.screen = scr;
    g.H = S3.homography(pad, scr) || g.H || S3.homography(pad, C3.manual_corners_default.map((p) => T.toPxF(p[0], p[1])));
    g.Hi = S3.invH(g.H);
    // focal: estimada de la perspectiva de las 4 marcas si es fiable (0.4-3 x ancho), si no la de la configuracion
    const fe = S3.focalFromH(g.H, W / 2, H / 2), f = fe && fe > 0.4 * W && fe < 3 * W ? fe : C3.focal_per_width * W;
    g.fsm = g.fsm ? 0.8 * g.fsm + 0.2 * f : f; g.pose = { ...S3.poseFromH(g.H, g.fsm, W / 2, H / 2), f: g.fsm };
  }
  const handName = (k) => (st.markers[k] && st.markers[k].label) || k;
  const handNames = () => Object.fromEntries(HANDS.map((k) => [k, handName(k)]));
  const newTracker = () => new C.ColorTracker(st.markers, { second_blob_min_ratio: DATA.grasp.second_blob_min_ratio });
  let tracker = newTracker();
  const grasp = new C.GraspMonitor(DATA.grasp);
  try { Object.assign(grasp.thr, JSON.parse(localStorage.getItem("endotrainer_jaw_thr_v1")) || {}); } catch (e) {}
  st.fingerJawClosed = false; st.jawCal = null; st.jawCalClosed = null; st.msg = ""; st.openings = {};
  const diss = new C.DissectionMask(DATA.dissection);
  const tissue = DATA.tissue && DATA.tissue.enabled ? new C.TissueSim(DATA.tissue) : null;
  const tissueFrameMs = [];
  // hilo de sutura (modo 1)
  const TH_KEY = "endotrainer_thread_v1";
  st.threadColor = DATA.suture.color; st.threadRanges = JSON.parse(JSON.stringify(Object.fromEntries(Object.entries(DATA.suture.colors).map(([k, v]) => [k, { lower: v.lower, upper: v.upper }]))));
  try { Object.assign(st.threadRanges, JSON.parse(localStorage.getItem(TH_KEY)) || {}); } catch (e) {}
  st.threadCal = false; st.threadPts = null; st.demoThread = null;
  const suture = new C.SutureMonitor(DATA.suture, C.nSteps(DATA.modes.find((m) => m.id === 1)));
  const tcan = Object.assign(document.createElement("canvas"), { width: 640, height: 360 }), tctx = tcan.getContext("2d", { willReadFrequently: true });

  // ---------------- DOM ----------------
  const $ = (id) => document.getElementById(id);
  const canvas = $("view"), ctx = canvas.getContext("2d");
  const video = $("video");
  const mk = (w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };
  let W = 1280, H = 720;
  let disp = mk(W, H), dctx = disp.getContext("2d", { willReadFrequently: true });
  let fillL = mk(W, H), structL = mk(W, H), bandL = mk(W, H);
  const small = mk(320, 180), sctx = small.getContext("2d", { willReadFrequently: true });
  // textura de grasa en espacio del modelo
  const fatTex = mk(diss.W, diss.H), fatCtx = fatTex.getContext("2d", { willReadFrequently: true });   // CPU: lectura barata para la deformacion
  function seeded(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function resetFat() {
    diss.reset(); if (tissue) tissue.reset();
    for (const s of anatomy[6] || []) if (s.restPts) s.pts = s.restPts.map((p) => [...p]);
    const g = PAL.grasa, rnd = seeded(7);
    fatCtx.globalCompositeOperation = "source-over"; fatCtx.clearRect(0, 0, diss.W, diss.H);
    const tex = mk(diss.W, diss.H), t = tex.getContext("2d");
    t.fillStyle = rgb(g); t.fillRect(0, 0, diss.W, diss.H);
    for (let i = 0; i < 900; i++) {
      const k = 0.8 + rnd() * 0.25; t.fillStyle = `rgb(${g.map((v) => Math.min(255, Math.trunc(v * k))).join(",")})`;
      t.beginPath(); t.arc(rnd() * diss.W, rnd() * diss.H, 6 + rnd() * 12, 0, 7); t.fill();
    }
    fatCtx.filter = "blur(2px)"; fatCtx.drawImage(tex, 0, 0); fatCtx.filter = "none";
    fatCtx.globalCompositeOperation = "destination-in";            // recorta a la mascara inicial (campo)
    const m = fatCtx.createImageData(diss.W, diss.H);
    for (let i = 0; i < diss.fat.length; i++) m.data[4 * i + 3] = diss.fat[i];
    const mc = mk(diss.W, diss.H); mc.getContext("2d").putImageData(m, 0, 0); fatCtx.drawImage(mc, 0, 0);
    fatCtx.globalCompositeOperation = "destination-out";
  }
  resetFat();

  function resize(w, h) {
    if (w === W && h === H) return;
    W = w; H = h;
    for (const c of [canvas, disp, fillL, structL, bandL]) { c.width = w; c.height = h; }
    dctx = disp.getContext("2d", { willReadFrequently: true });
    const sw = 320, sh = Math.max(1, Math.round((320 * h) / w)); small.width = sw; small.height = sh;
  }
  resize(1280, 721); resize(1280, 720);

  // ---------------- marco sintetico (demo) ----------------
  function drawInstrument(c, tip, hand, opening) {
    const base = hand === "izquierda" ? [Math.trunc(W * 0.08), H] : [Math.trunc(W * 0.92), H];
    const t = Math.max(3, Math.trunc(W / 150));
    c.lineCap = "round";
    c.strokeStyle = "rgb(170,170,170)"; c.lineWidth = t * 2; c.beginPath(); c.moveTo(...base); c.lineTo(...tip); c.stroke();
    c.strokeStyle = "rgb(210,210,210)"; c.lineWidth = Math.max(1, t >> 1); c.beginPath(); c.moveTo(...base); c.lineTo(...tip); c.stroke();
    const col = hand === "izquierda" ? "rgb(0,255,255)" : "rgb(0,255,0)", r = Math.max(5, Math.trunc(W / 110));
    if (opening) {   // dos mordazas, una marca de color en cada una
      const dx = tip[0] - base[0], dy = tip[1] - base[1], n = Math.hypot(dx, dy) || 1, px = (-dy / n) * opening / 2, py = (dx / n) * opening / 2;
      for (const sg of [-1, 1]) { const j = [Math.round(tip[0] + sg * px), Math.round(tip[1] + sg * py)];
        c.strokeStyle = "rgb(190,190,190)"; c.lineWidth = Math.max(2, t); c.beginPath(); c.moveTo(...tip); c.lineTo(...j); c.stroke();
        c.fillStyle = col; c.beginPath(); c.arc(j[0], j[1], r, 0, 7); c.fill(); }
    } else { c.fillStyle = col; c.beginPath(); c.arc(tip[0], tip[1], r, 0, 7); c.fill(); }
  }
  function syntheticFrame(c, t, tips) {
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "rgb(90,50,40)"; c.fillRect(0, 0, W, H);
    const step = Math.max(20, Math.trunc(W / 32)); c.fillStyle = "rgb(110,65,55)";
    for (let x = 0; x < W; x += step) c.fillRect(x, 0, 1, H);
    for (let y = 0; y < H; y += step) c.fillRect(0, y, W, 1);
    c.fillStyle = "rgb(160,90,70)"; c.beginPath(); c.ellipse(W >> 1, H >> 1, Math.trunc(W / 3), Math.trunc(H / 3), 0, 0, 7); c.fill();
    if (st.demoThread && st.demoThread.length > 1) { const b = DATA.suture.colors[st.threadColor].bgr_demo;
      c.strokeStyle = `rgb(${b[2]},${b[1]},${b[0]})`; c.lineWidth = Math.max(6, Math.trunc(W / 200)); c.lineJoin = "round";
      c.beginPath(); c.moveTo(...st.demoThread[0]); for (const p of st.demoThread.slice(1)) c.lineTo(...p); c.stroke(); }
    if (st.mode === 7 && st.demoMarkers && C3) { c.fillStyle = "rgb(255,215,0)"; for (const p of demoPadCorners()) { c.beginPath(); c.arc(p[0], p[1], Math.max(8, W / 70), 0, 7); c.fill(); } }
    for (const [hand, p] of Object.entries(tips || {})) if (p) drawInstrument(c, [p[0], p[1]], hand, p[2]);
  }

  // ---------------- capa de dibujo (equivalente a Canvas de drawing.py) ----------------
  class Layered {
    constructor(T) {
      this.T = T; this.s = Math.min(W / C.REF_W, H / C.REF_H);
      this.f = fillL.getContext("2d"); this.f.clearRect(0, 0, W, H);
      this.g = structL.getContext("2d"); this.g.clearRect(0, 0, W, H);
      this.postFill = []; this.panels = []; this.strokes = []; this.texts = []; this.after = [];
    }
    sc(v) { return Math.max(1, Math.round(v * this.s)); }
    rectPoly(a, b) { const T = this.T; return [T.pt(a[0], a[1]), T.pt(b[0], a[1]), T.pt(b[0], b[1]), T.pt(a[0], b[1])]; }
    static path(c, pts, closed) { c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); if (closed) c.closePath(); }
    fillPoly(pts, col) { const c = this.f; c.fillStyle = rgb(col); Layered.path(c, pts, true); c.fill(); }
    structLine(pts, wpx, col, closed) { const c = this.g; c.strokeStyle = rgb(col); c.lineWidth = Math.max(1, wpx); c.lineCap = c.lineJoin = "round"; Layered.path(c, pts, closed); c.stroke(); }
    structCircle(p, r, col) { const c = this.g; c.fillStyle = rgb(col); c.beginPath(); c.arc(p[0], p[1], r, 0, 7); c.fill(); }
    polyline(pts, col, t = 2, closed = false) { const w = this.sc(t); this.strokes.push((c) => { c.strokeStyle = rgb(col); c.lineWidth = w; c.lineCap = c.lineJoin = "round"; Layered.path(c, pts, closed); c.stroke(); }); }
    polylinePx(pts, col, wpx, closed = false) { this.strokes.push((c) => { c.strokeStyle = rgb(col); c.lineWidth = wpx; c.lineJoin = "round"; Layered.path(c, pts, closed); c.stroke(); }); }
    circle(p, r, col, t = -1) { const rr = this.sc(r), w = t < 0 ? 0 : this.sc(t); this.strokes.push((c) => this._circ(c, p, rr, col, w)); }
    circlePx(p, r, col, t = -1) { this.strokes.push((c) => this._circ(c, p, Math.max(1, r), col, t < 0 ? 0 : t)); }
    _circ(c, p, r, col, w) { c.beginPath(); c.arc(p[0], p[1], r, 0, 7); if (w) { c.strokeStyle = rgb(col); c.lineWidth = w; c.stroke(); } else { c.fillStyle = rgb(col); c.fill(); } }
    refEllipse(cRef, axRef, col, t = 2) {
      const T = this.T, c0 = T.pt(cRef[0], cRef[1]), ax = [Math.max(1, Math.trunc(axRef[0] * T.s)), Math.max(1, Math.trunc(axRef[1] * T.s))], w = this.sc(t);
      this.strokes.push((c) => { c.strokeStyle = rgb(col); c.lineWidth = w; c.beginPath(); c.ellipse(c0[0], c0[1], ax[0], ax[1], (T.rotDeg * Math.PI) / 180, 0, 7); c.stroke(); });
    }
    rect(p1, p2, col, t = 2) { const w = this.sc(t); this.strokes.push((c) => { c.strokeStyle = rgb(col); c.lineWidth = w; c.strokeRect(p1[0], p1[1], p2[0] - p1[0], p2[1] - p1[1]); }); }
    fillBox(p1, p2, col) { this.strokes.push((c) => { c.fillStyle = typeof col === "string" && !PAL[col] ? col : rgb(col); c.fillRect(p1[0], p1[1], p2[0] - p1[0], p2[1] - p1[1]); }); }
    panel(p1, p2, a = 0.55) { this.panels.push((c) => { c.fillStyle = `rgba(0,0,0,${a})`; c.fillRect(p1[0], p1[1], p2[0] - p1[0], p2[1] - p1[1]); }); }
    fontPx(size) { return Math.max(8, Math.trunc(size * this.s)); }
    text(s, org, col = "texto", size = 16, bold = false, anchor = "ls") { this.texts.push([s, org, col, this.fontPx(size), bold, anchor]); }
    textW(s, size = 16, bold = false) { ctx.font = `${bold ? "bold " : ""}${this.fontPx(size)}px ${FONT}`; return ctx.measureText(s).width; }
    /** contorno de la banda de seguridad alrededor de una estructura (no la tapa) */
    band(pts, closed, bandW, col, t, isZone) {
      this.strokes.push((c) => {
        const b = bandL.getContext("2d"); b.clearRect(0, 0, W, H); b.globalCompositeOperation = "source-over";
        b.strokeStyle = rgb(col); b.lineCap = b.lineJoin = "round"; b.lineWidth = bandW + t; Layered.path(b, pts, closed || isZone); b.stroke();
        b.globalCompositeOperation = "destination-out"; b.lineWidth = Math.max(1, bandW - t); b.stroke();
        if (isZone) b.fill();
        b.globalCompositeOperation = "source-over"; c.drawImage(bandL, 0, 0);
      });
    }
    compose() {
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; ctx.drawImage(disp, 0, 0);
      ctx.globalAlpha = st.alpha; ctx.drawImage(fillL, 0, 0);
      ctx.globalAlpha = Math.min(0.95, st.alpha * DATA.overlay.struct_alpha_factor); ctx.drawImage(structL, 0, 0);
      ctx.globalAlpha = 1;
      for (const f of this.postFill) f(ctx);
      for (const f of this.panels) f(ctx);
      for (const f of this.strokes) f(ctx);
      for (const [s, org, col, px, bold, anchor] of this.texts) {
        ctx.font = `${bold ? "bold " : ""}${px}px ${FONT}`;
        ctx.textAlign = { l: "left", m: "center", r: "right" }[anchor[0]];
        ctx.textBaseline = { a: "top", t: "top", m: "middle", s: "alphabetic", b: "bottom", d: "bottom" }[anchor[1]];
        ctx.lineJoin = "round"; ctx.lineWidth = 2 * Math.max(1, px >> 3); ctx.strokeStyle = "#000"; ctx.strokeText(s, org[0], org[1]);
        ctx.fillStyle = typeof col === "string" ? rgb(col) : rgb(col); ctx.fillText(s, org[0], org[1]);
      }
      for (const f of this.after) f(ctx);
    }
  }

  // ---------------- dibujo de estructuras (= anatomy.draw_structure) ----------------
  function drawStructure(cv, s, level, showLabel = true, outline = true) {
    const T = cv.T, P = T.toPxMany(s.pts).map((p) => [C.pyRound(p[0]), C.pyRound(p[1])]);
    const wpx = Math.max(2, Math.trunc(s.width * T.u)), col = C.structColor(s);
    if (s.kind === "ganglio") {
      if (s.critical) cv.structCircle(P[0], Math.trunc(wpx * 1.6), "peligro");
      cv.structCircle(P[0], wpx, col);
      if (outline) cv.circlePx(P[0], wpx, "objetivo", 2);
    } else if (s.kind === "zona") { cv.fillPoly(P, col); cv.polyline(P, col, 2, true); }
    else if (s.kind === "margen" || s.kind === "via") cv.polyline(P, col, Math.max(2, wpx / Math.max(T.s, 1e-6)), s.closed);
    else { if (s.critical) cv.structLine(P, Math.trunc(wpx * 1.7), "peligro", s.closed); cv.structLine(P, wpx, col, s.closed); }
    if (level) {
      const lc = level === 2 ? "peligro" : "objetivo";
      if (s.kind === "ganglio") cv.circlePx(P[0], Math.trunc(wpx * 1.8), lc, 4);
      else if (s.kind === "zona") cv.band(P, true, 8, lc, level === 2 ? 4 : 2, true);
      else cv.band(P, s.closed, Math.trunc(wpx * 2.0) + 8, lc, level === 2 ? 4 : 2, false);
    }
    if (showLabel) cv.text(s.name, C.labelPoint(s, T), s.critical && level === 2 ? "peligro" : "texto", 14, true, "lm");
  }

  // ---------------- esquemas por modo (= overlays/*.py draw) ----------------
  const linspaceIdx = (len, n) => Array.from({ length: n }, (_, i) => C.pyRound(n === 1 ? 0 : (i * (len - 1)) / (n - 1)));
  function zonesDraw(cv, m, step) {
    (m.zones_ref || []).forEach((z, i) => {
      const active = step === i + 1, poly = cv.rectPoly(z.a, z.b), col = active ? "siguiente" : "objetivo";
      cv.fillPoly(poly, col); cv.polyline(poly, col, active ? 3 : 1, true);
      cv.text(z.label, cv.T.pt(z.a[0] + 6, z.a[1] + 6), "texto", 15, true, "lt");
    });
  }
  const SCHEMA = {
    1(cv, m, step) {
      const T = cv.T, poly = cv.rectPoly([-180, -80], [180, 80]);
      cv.fillPoly(poly, "referencia"); cv.polyline(poly, "referencia", 1, true);
      const pts = []; for (let i = -150; i <= 150; i += 10) pts.push(T.pt(i, Math.trunc(40 * Math.sin(i * 0.03))));
      cv.polyline(pts, "trayectoria", 3);
      linspaceIdx(pts.length, C.nSteps(m)).forEach((k, i) => {
        const r = suture.done[i], p = pts[k], col = i < step || r ? "hecho" : i === step ? "siguiente" : "objetivo";
        if (r && r.espaciado !== null) cv.text(r.tension + (r.espaciado_ok ? "" : " · esp!"), [p[0], p[1] + cv.sc(24)], { adecuada: "hecho", tensa: "objetivo", floja: "peligro" }[r.tension] || "texto2", 12, true, "mt");
        if (i === step) cv.circle(p, 14, "siguiente", 3);
        cv.circle(p, 7, col); cv.text(String(i + 1), [p[0], p[1] - cv.sc(16)], col, 15, true, "mb");
      });
    },
    2: zonesDraw, 4: zonesDraw,
    3(cv, m, step) {
      cv.refEllipse([0, 30], [160, 100], "referencia", step === 0 ? 3 : 2);
      // Cierre transversal, no bolsa de tabaco alrededor del defecto.
      if (step === 3) {
        const pts = []; for (let x = -70; x <= 70; x += 20) pts.push(cv.T.pt(x, 30));
        cv.polyline(pts, "siguiente", 1, false); pts.forEach((p) => cv.circle(p, 4, "siguiente"));
      }
    },
    5(cv, m, step) {
      cv.refEllipse([0, 20], [200, 130], "referencia", step === 0 ? 3 : 2);
      cv.text("Campo uniportal", cv.T.pt(0, 20 - 138), "referencia", 14, true, "mb");
      const pts = []; for (let i = -120; i <= 120; i += 8) pts.push(cv.T.pt(i, 20 + Math.trunc(25 * Math.sin(i * 0.04))));
      cv.polyline(pts, step === 2 || step === 3 ? "siguiente" : "trayectoria", 3);
      pts.filter((_, i) => i % 6 === 0).forEach((p) => cv.circle(p, 5, "objetivo"));
    },
    7(cv) {
      cv.postFill.push((c) => {
        const t0 = performance.now(), q = st.q3 || C3.quality_levels[0];
        const img = view3 && view3.available() ? view3.render(st.reg.pose, W, H, q.pixel_ratio, Object.fromEntries(Object.entries(st.padTips || {}).map(([k, p]) => [k, p ? [p[0], p[1], grasp.state[k]] : null])), st.session.last ?? 0) : null;
        if (img) c.drawImage(img, 0, 0, W, H);
        else { c.fillStyle = "rgba(0,0,0,0.6)"; c.fillRect(0, H / 2 - 30, W, 60); c.fillStyle = "#fff"; c.font = `bold 18px ${FONT}`; c.textAlign = "center"; c.fillText("WebGL no disponible: usa el modo 6 (2D) " + (view3 && view3.error ? view3.error() || "" : ""), W / 2, H / 2 + 6); c.textAlign = "left"; }
        const ms = performance.now() - t0; perf3.render.push(ms); if (perf3.render.length > 120) perf3.render.shift();
        if (st.forceQuality === null) quality.push(avg(perf3.sim.slice(-1)) + ms);
        // marcas / esquinas
        const g = st.reg, P = g.screen || [];
        c.lineWidth = 2; c.strokeStyle = g.src === "marcas" ? "rgba(80,255,120,0.9)" : st.reg.place ? "rgba(255,210,0,0.95)" : "rgba(255,255,255,0.35)";
        c.beginPath(); P.forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p))); c.closePath(); c.stroke();
        P.forEach((p) => { c.beginPath(); c.arc(p[0], p[1], st.reg.place ? 16 : 7, 0, 7); c.stroke(); });
        if (sim3 && sim3.bannerUntil > (st.session.last ?? 0)) { c.fillStyle = "rgba(170,0,0,0.85)"; c.fillRect(0, 60, W, 44); c.fillStyle = "#fff"; c.font = `bold 22px ${FONT}`; c.textAlign = "center"; c.fillText(sim3.banner, W / 2, 90); c.textAlign = "left"; }
        else if (sim3) { const tr = Math.max(0, ...Object.values(sim3.traction)); if (tr > C3.warn_traction) { c.fillStyle = "rgba(230,140,0,0.85)"; c.fillRect(0, 60, W, 40); c.fillStyle = "#000"; c.font = `bold 20px ${FONT}`; c.textAlign = "center"; c.fillText(`TRACCIÓN ALTA ${tr.toFixed(2)} (desgarro > ${C3.tear_threshold})`, W / 2, 87); c.textAlign = "left"; } }
      });
    },
    6(cv) {
      const T = cv.T;
      cv.postFill.push((c) => {
        const M = T.modelToDisplay(diss.G);
        c.save(); c.setTransform(...M); c.globalAlpha = DATA.dissection.fat_opacity; c.imageSmoothingEnabled = true; c.drawImage(deformedFat(), 0, 0); c.restore();
        drawTissueMarks(c, T);
      });
      cv.polyline(DATA.dissection.target.map((p) => T.toPx(p[0], p[1])), "objetivo", 2, true);
    },
  };

  // ---------------- tejido: grasa deformada + marcas ----------------
  const fatDef = mk(diss.W, diss.H), fatDefCtx = fatDef.getContext("2d");
  function deformedFat() {
    if (!tissue) return fatTex; const md = tissue.maxDisp(); if (md < 1e-3) return fatTex;
    const t0 = performance.now(), Wm = diss.W, Hm = diss.H, G = diss.G, tx = tissue.x, tr = tissue.rest, nx = tissue.nx, ny = tissue.ny;
    // caja de nodos desplazados (+ margen = desplazamiento max + 1 celda): solo se remapea ahi
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let q = 0; q < tissue.nNodes; q++) if (Math.abs(tx[2 * q] - tr[2 * q]) + Math.abs(tx[2 * q + 1] - tr[2 * q + 1]) > 1e-3) {
      x0 = Math.min(x0, tr[2 * q]); x1 = Math.max(x1, tr[2 * q]); y0 = Math.min(y0, tr[2 * q + 1]); y1 = Math.max(y1, tr[2 * q + 1]); }
    const pad = md + tissue.sx;
    const bx0 = Math.max(0, Math.floor((x0 - pad + C.MODEL_XM) * G)), bx1 = Math.min(Wm - 1, Math.ceil((x1 + pad + C.MODEL_XM) * G));
    const by0 = Math.max(0, Math.floor((y0 - pad + C.MODEL_YM) * G)), by1 = Math.min(Hm - 1, Math.ceil((y1 + pad + C.MODEL_YM) * G));
    const bw = bx1 - bx0 + 1, bh = by1 - by0 + 1;
    const src = fatCtx.getImageData(bx0, by0, bw, bh), out = fatDefCtx.createImageData(bw, bh), S = src.data, O = out.data;
    const csx = tissue.sx * G, csy = tissue.sy * G;   // celda de la malla en px de modelo
    for (let y = by0; y <= by1; y += 2) {   // paso 2: se calcula 1 de cada 2x2 y se replica (4x menos coste en iPad)
      const fy = Math.min(y / csy, ny - 1.000001), j = Math.trunc(fy), b = fy - j;
      for (let x = bx0; x <= bx1; x += 2) {
        const fx = Math.min(x / csx, nx - 1.000001), i = Math.trunc(fx), a = fx - i, k = 2 * (j * nx + i), k1 = k + 2, k2 = k + 2 * nx, k3 = k2 + 2;
        const w0 = (1 - a) * (1 - b), w1 = a * (1 - b), w2 = (1 - a) * b, w3 = a * b;
        const dx = (tx[k] - tr[k]) * w0 + (tx[k1] - tr[k1]) * w1 + (tx[k2] - tr[k2]) * w2 + (tx[k3] - tr[k3]) * w3;
        const dy = (tx[k + 1] - tr[k + 1]) * w0 + (tx[k1 + 1] - tr[k1 + 1]) * w1 + (tx[k2 + 1] - tr[k2 + 1]) * w2 + (tx[k3 + 1] - tr[k3 + 1]) * w3;
        const sx = x - dx * G - bx0, sy = y - dy * G - by0, ix = Math.floor(sx), iy = Math.floor(sy), o = 4 * ((y - by0) * bw + (x - bx0));
        if (ix < 0 || iy < 0 || ix >= bw - 1 || iy >= bh - 1) continue;   // alfa 0 = sin grasa
        const ux = sx - ix, uy = sy - iy, i00 = 4 * (iy * bw + ix), i10 = i00 + 4, i01 = i00 + 4 * bw, i11 = i01 + 4;
        const v0 = (1 - ux) * (1 - uy), v1 = ux * (1 - uy), v2 = (1 - ux) * uy, v3 = ux * uy;
        O[o] = S[i00] * v0 + S[i10] * v1 + S[i01] * v2 + S[i11] * v3; O[o + 1] = S[i00 + 1] * v0 + S[i10 + 1] * v1 + S[i01 + 1] * v2 + S[i11 + 1] * v3;
        O[o + 2] = S[i00 + 2] * v0 + S[i10 + 2] * v1 + S[i01 + 2] * v2 + S[i11 + 2] * v3; O[o + 3] = S[i00 + 3] * v0 + S[i10 + 3] * v1 + S[i01 + 3] * v2 + S[i11 + 3] * v3;
        const r1 = x + 1 <= bx1, r2 = y + 1 <= by1;
        for (let c = 0; c < 4; c++) { const v = O[o + c]; if (r1) O[o + 4 + c] = v; if (r2) { O[o + 4 * bw + c] = v; if (r1) O[o + 4 * bw + 4 + c] = v; } }
      }
    }
    fatDefCtx.globalCompositeOperation = "copy"; fatDefCtx.drawImage(fatTex, 0, 0); fatDefCtx.globalCompositeOperation = "source-over";
    fatDefCtx.putImageData(out, bx0, by0); tissue.lastDeformMs = performance.now() - t0; (tissue.deformMs = tissue.deformMs || []).push(tissue.lastDeformMs);
    return fatDef;
  }
  function drawTissueMarks(c, T) {
    if (!tissue) return; const now = tissue.lastNow;
    c.save(); c.globalAlpha = 0.85;
    for (const [[x, y], t0] of tissue.bleeds) {
      const k = Math.min(1, Math.max(0, (now - t0) / DATA.tissue.bleed_s)), d = tissue.dispAt(x, y), p = T.toPx(x + d[0], y + d[1]), r = Math.max(3, Math.trunc((0.025 + 0.03 * k) * T.u));
      c.fillStyle = "rgb(150,20,20)"; c.beginPath(); c.arc(p[0], p[1], r, 0, 7); c.fill();
      c.fillStyle = "rgb(120,10,10)"; c.beginPath(); c.arc(p[0] + r / 2, p[1] + r, Math.max(2, r / 2), 0, 7); c.fill();
    }
    c.lineWidth = 1;
    for (const [a, b, k] of tissue.strainedEdges()) {
      if (!diss.fatAt((tissue.rest[2 * a] + tissue.rest[2 * b]) / 2, (tissue.rest[2 * a + 1] + tissue.rest[2 * b + 1]) / 2)) continue;
      const pa = T.toPx(tissue.x[2 * a], tissue.x[2 * a + 1]), pb = T.toPx(tissue.x[2 * b], tissue.x[2 * b + 1]);
      c.strokeStyle = `rgb(255,${Math.trunc(230 * (1 - k))},0)`; c.beginPath(); c.moveTo(...pa); c.lineTo(...pb); c.stroke();
    }
    for (const h of Object.keys(tissue.grab)) {
      const g = tissue.grab[h], p0 = T.toPx(...g.tip0), tip = tissue.lastTip(h), col = tissue.traction(h, tip) > DATA.tissue.warn_traction ? "rgb(255,0,0)" : "rgb(255,220,0)";
      c.strokeStyle = col; c.fillStyle = col; c.lineWidth = 2; c.beginPath(); c.moveTo(...p0); c.lineTo(...T.toPx(...tip)); c.stroke(); c.beginPath(); c.arc(p0[0], p0[1], 4, 0, 7); c.fill();
    }
    c.restore();
  }
  function tissueBanner() {
    if (!tissue) return null; if (tissue.banner) return ["peligro", tissue.banner];
    for (const h of Object.keys(tissue.grab)) { const tr = tissue.traction(h, tissue.lastTip(h)); if (tr > DATA.tissue.warn_traction) return ["objetivo", `Tracción ${h}: ${tr.toFixed(2)} / ${DATA.tissue.tear_traction}`]; }
    return null;
  }

  // ---------------- HUD (= hud.py) ----------------
  function drawDial(cv, center, bevel, lock) {
    const r = cv.sc(30);
    cv.panel([center[0] - cv.sc(66), center[1] - r - cv.sc(8)], [center[0] + cv.sc(66), center[1] + r + cv.sc(34)]);
    cv.circle(center, 30, "referencia", 2);
    for (let k = 0; k < 12; k++) { const a = (k * 30 * Math.PI) / 180; cv.circle([center[0] + r * 0.82 * Math.sin(a), center[1] - r * 0.82 * Math.cos(a)], 1.5, "texto2"); }
    const a = (bevel * Math.PI) / 180, tip = [center[0] + r * Math.sin(a), center[1] - r * Math.cos(a)];
    cv.polyline([center, tip], "objetivo", 3); cv.circle(tip, 5, "objetivo");
    cv.text(`Bisel ${C.bevelClock(bevel)} (${bevel >= 0 ? "+" : ""}${bevel.toFixed(0)}°)`, [center[0], center[1] + r + cv.sc(6)], "texto", 12, true, "mt");
    cv.text(lock ? "Horizonte fijo" : "Horizonte libre", [center[0], center[1] + r + cv.sc(20)], lock ? "trayectoria" : "texto2", 11, false, "mt");
  }
  function drawHud(cv, m, metrics) {
    const s = (v) => cv.sc(v), step = m ? st.steps[m.id] : 0;
    if (m) {
      const n = C.nSteps(m); cv.panel([0, 0], [W, n ? s(78) : s(48)]);
      cv.text(m.title, [s(16), s(12)], "texto", 24, true, "lt");
      if (n) cv.text(`Paso ${step + 1}/${n} → ${C.stepText(m, step)}`, [s(16), s(48)], "texto2", 16, false, "lt");
    }
    cv.text(`FPS ${st.fps.toFixed(1).padStart(4)}`, [W - s(12), s(12)], "trayectoria", 15, true, "rt");
    let y = s(34);
    if (st.tracking || st.touchTip) for (const k of HANDS) {
      const ok = !!st.tips[k], col = st.markers[k].color || "mano_der", jaw = grasp.state[k];
      cv.text(`${handName(k)}: ${ok ? "OK" : "--"}${ok && jaw ? " · " + jaw : ""}`, [W - s(12), y], ok ? (jaw === C.CLOSED ? "peligro" : col) : "hecho", 14, true, "rt"); y += s(18);
    }
    const extra = [st.camStatus, st.calibrating ? `CALIBRANDO ${handName(st.calibrating)}: toca el marcador` : "", st.threadCal ? `CALIBRANDO HILO (${st.threadColor}): toca el hilo` : "", st.msg, `Opacidad ${st.alpha.toFixed(2)}`].filter(Boolean).join(" · ");
    cv.text(extra, [W - s(12), y], "texto2", 13, false, "rt"); y += s(18);
    const tb = st.mode === 6 ? tissueBanner() : null;
    const critAlert = st.alerts.banner && st.alerts.banner[0] === "peligro";
    const banner = st.alerts.collisionNow ? st.alerts.banner : grasp.banner ? ["peligro", grasp.banner] : critAlert ? st.alerts.banner : tb || st.alerts.banner;
    if (banner) {
      const [col, msg] = banner, bw = Math.trunc(cv.textW(msg, 20, true)) + s(40), x0 = (W - bw) >> 1, y0 = s(92);
      cv.panel([x0, y0], [x0 + bw, y0 + s(36)], 0.75); cv.rect([x0, y0], [x0 + bw, y0 + s(36)], col, 3);
      cv.text(msg, [W >> 1, y0 + s(18)], col, 20, true, "mm");
    }
    drawDial(cv, [W - s(80), y + s(46)], st.bevel, st.lock);
    if (metrics && metrics.length) {
      const lh = s(20), x0 = s(12), y0 = s(92), BAR_W = s(34), GAP = s(10), size = 14;
      const chipW = (name) => cv.textW(name, size) + s(6) + BAR_W + GAP;
      const rows = [];
      const maxW = Math.min(W * 0.5, W - s(24));
      for (const it of metrics) {
        if (it && it.bars) {
          const lab = it.label || "", chips = it.chips || [], lw = lab ? cv.textW(lab, size) + s(8) : 0;
          let cur = [], w = lw;
          for (const ch of chips) {
            const cw = chipW(ch.name);
            if (cur.length && w + cw > maxW - s(24)) { rows.push({ label: rows.some((r) => r.bars) ? "" : lab, lw, chips: cur, bars: true }); cur = []; w = lw; }
            cur.push(ch); w += cw;
          }
          if (cur.length || lab) rows.push({ label: rows.some((r) => r.bars) && cur.length < chips.length ? "" : lab, lw, chips: cur, bars: true });
        } else rows.push({ text: it, bars: false });
      }
      const widthOf = (r) => r.bars ? r.lw + (r.chips || []).reduce((a, c) => a + chipW(c.name), 0) : cv.textW(r.text, size);
      const bw = Math.max(s(24), ...rows.map((r) => widthOf(r) + s(24)));
      cv.panel([x0, y0], [x0 + bw, y0 + lh * rows.length + s(10)]);
      const colOf = (st) => ({ ok: "hecho", mid: "objetivo", low: "peligro" }[st] || "texto2");
      rows.forEach((r, i) => {
        const yy = y0 + s(6) + i * lh;
        if (!r.bars) { cv.text(r.text, [x0 + s(12), yy], "texto", size, i === 0, "lt"); return; }
        let cx = x0 + s(12);
        if (r.label) { cv.text(r.label, [cx, yy], "texto", size, false, "lt"); cx += r.lw; }
        for (const ch of r.chips) {
          cv.text(ch.name, [cx, yy], "texto", size, false, "lt");
          const bx = cx + cv.textW(ch.name, size) + s(6), by0 = yy + s(5), by1 = yy + s(13);
          cv.fillBox([bx, by0], [bx + BAR_W, by1], [70, 70, 70]);
          const fw = Math.round(BAR_W * Math.max(0, Math.min(100, +ch.pct || 0)) / 100);
          if (fw > 0) cv.fillBox([bx, by0], [bx + fw, by1], colOf(ch.state));
          cx = bx + BAR_W + GAP;
        }
      });
    }
    if (st.showLegend && m && m.legend && m.legend.length) {
      const lh = s(24), bw = Math.max(...m.legend.map((l) => cv.textW(l[1], 15))) + s(48);
      const x0 = W - bw - s(12), y0 = H - s(44) - lh * m.legend.length;
      cv.panel([x0, y0 - s(8)], [x0 + bw, y0 + lh * m.legend.length]);
      m.legend.forEach(([col, t], i) => { const yy = y0 + i * lh + (lh >> 1); cv.circle([x0 + s(16), yy - s(2)], 7, col); cv.text(t, [x0 + s(32), yy], "texto", 15, false, "lm"); });
    }
    cv.panel([0, H - s(36)], [W, H]);
    cv.text(`Modo: ${m ? m.name : "Sin overlay"} | ${st.demo ? "Demo" : "Cámara"} · Web`, [s(16), H - s(16)], "texto", 17, true, "lm");
  }

  // ---------------- ciclo ----------------
  function transform() { const m = modes[st.mode]; return C.bevelTransform(W, H, st.bevel, st.lock, m ? m.scale : 1, st.bevelOffset); }
  function demoAnimTips(now) {
    const T = transform(), tt = now;
    const jaw = 0.12 * T.u;   // demo: la pinza izquierda se cierra a ratos, la derecha va abierta
    return { izquierda: [...T.toPx(0.15 + 0.35 * Math.sin(tt * 0.7), 0.35 * Math.sin(tt * 1.1)), Math.sin(tt * 0.5) > 0.6 ? 0 : jaw], derecha: [...T.toPx(0.55 + 0.25 * Math.cos(tt * 0.9), 0.30 * Math.cos(tt * 0.6)), jaw] };
  }
  function frame(now) {
    // 1) fuente (camara o demo) en 'disp', contra-rotada si el horizonte esta fijo
    const src = mk1;
    const sc = src.getContext("2d");
    if (!st.demo && video.readyState >= 2 && video.videoWidth) { resize(video.videoWidth, video.videoHeight); if (src.width !== W || src.height !== H) { src.width = W; src.height = H; } sc.drawImage(video, 0, 0, W, H); }
    else { if (src.width !== W || src.height !== H) { src.width = W; src.height = H; } syntheticFrame(sc, now, st.demoTips || (st.demoAnim && !st.touchTip ? demoAnimTips(now) : {})); }
    dctx.setTransform(1, 0, 0, 1, 0, 0); dctx.fillStyle = "#000"; dctx.fillRect(0, 0, W, H);
    if (st.lock && st.bevel % 360 !== 0) { dctx.translate(W / 2, H / 2); dctx.rotate((st.bevel * Math.PI) / 180); dctx.translate(-W / 2, -H / 2); }
    dctx.drawImage(src, 0, 0); dctx.setTransform(1, 0, 0, 1, 0, 0);
    const T = transform();
    // 2) tracking + dedo/raton
    const tips = Object.fromEntries(HANDS.map((k) => [k, null]));
    let smallRgba = null;
    if (st.tracking) {
      sctx.drawImage(disp, 0, 0, small.width, small.height);
      smallRgba = sctx.getImageData(0, 0, small.width, small.height).data;
      tracker.maxJawPx = DATA.grasp.max_jaw_distance * T.u;
      Object.assign(tips, tracker.update(smallRgba, small.width, small.height, W / small.width));
    }
    const openings = Object.fromEntries(HANDS.map((k) => [k, st.tracking && tips[k] && tracker.opening[k] != null ? tracker.opening[k] / T.base : null]));
    if (st.touchTip) { tips[st.touchHand] = st.touchTip; openings[st.touchHand] = st.fingerJawClosed ? 0 : 2 * DATA.grasp.open_threshold; }
    st.openings = openings;
    for (const k of HANDS) {
      const p = tips[k], q = st.prevTips[k];
      if (p && q) { const d = Math.hypot(p[0] - q[0], p[1] - q[1]) / T.base; if (d > DATA.path_min_step) st.path[k] = (st.path[k] || 0) + d; }
    }
    st.prevTips = { ...tips }; st.tips = tips;
    const m = modes[st.mode];
    if (m && m.id === 1) {   // hilo: mascara HSV a 640 px de ancho -> pixeles normalizados -> monitor de puntos
      const tw = 640, th = Math.max(1, Math.round((640 * H) / W)); if (tcan.width !== tw || tcan.height !== th) { tcan.width = tw; tcan.height = th; }
      tctx.drawImage(disp, 0, 0, tw, th);
      const mask = C.threadMask(tctx.getImageData(0, 0, tw, th).data, tw, th, st.threadRanges[st.threadColor]), f = W / tw, buf = [];
      for (let y = 0; y < th; y += 2) for (let x = 0; x < tw; x += 2) if (mask[y * tw + x]) { const n = T.toNorm(x * f, y * f); buf.push(n[0], n[1]); }
      st.threadPts = Float64Array.from(buf);
      const rec = suture.update(st.threadPts, st.steps[1], now);
      if (rec) { st.msg = suture.lastFeedback; toast(st.msg); if (DATA.suture.auto_advance && st.steps[1] + 1 < C.nSteps(m)) st.steps[1]++; }
    } else st.threadPts = null;
    let atips = tips, padTips = null; st.padTips = null;
    if (m && m.id === 7) {   // registro AR -> puntas en coords del pad -> puntas "virtuales" en px del modelo 2D (alertas/pinza coherentes con modo 6)
      ensure3d(); register3d(T, smallRgba);
      padTips = Object.fromEntries(Object.entries(tips).map(([k, p]) => [k, p ? S3.applyH(st.reg.Hi, p[0], p[1]) : null]));
      st.padTips = padTips;
      atips = Object.fromEntries(Object.entries(padTips).map(([k, p]) => [k, p ? T.toPx(p[0], p[1]) : null]));
    }
    if (m) {
      st.alerts.update(atips, anatomy[m.id], T, now, !!m.collision, handNames());
      grasp.update(openings, atips, anatomy[m.id], T, now);
      if (m.id === 7) {
        const q = st.forceQuality !== null ? C3.quality_levels[st.forceQuality] : quality.q, t0 = performance.now();
        st.q3 = q; st.f3 = (st.f3 || 0) + 1;
        if (st.f3 % q.sim_every === 0) for (const e of sim3.step(padTips, { ...grasp.state }, now, q.iterations)) toast(sim3.banner);
        for (const s of anatomy[7]) if (s.kind === "ganglio") { const i = sim3.nodes.findIndex((n) => n.name === s.name); if (i >= 0) { const p = sim3.nodePos(i); s.pts = [[p[0], p[1]]]; } }
        perf3.sim.push(performance.now() - t0); if (perf3.sim.length > 120) perf3.sim.shift();
      }
      const want = { closed: C.CLOSED, open: C.OPEN }[DATA.dissection.require_jaw || "any"];
      if (m.id === 6) for (const [k, p] of Object.entries(tips)) if (p && (!want || grasp.state[k] === want)) {
        const n = T.toNorm(p[0], p[1]), [mx, my, r] = diss.clear(n[0], n[1], now, DATA.dissection.radius);
        fatCtx.beginPath(); fatCtx.arc(mx, my, r, 0, 7); fatCtx.fill();
      }
      if (m.id === 6 && tissue) {
        const t0 = performance.now();
        const ntips = Object.fromEntries(Object.entries(tips).map(([k, p]) => [k, p ? T.toNorm(p[0], p[1]) : null]));
        const vessels = anatomy[6].filter((s) => s.kind === "arteria" || s.kind === "vena");
        const vd = (x, y) => { const p = T.toPx(x, y); let best = [1e9, null]; for (const s of vessels) { const d = C.distancePx(s, p, T) / T.u; if (d < best[0]) best = [d, s.name]; } return best; };
        for (const e of tissue.step(ntips, { ...grasp.state }, (x, y) => diss.fatAt(x, y), now, vd)) {
          const [mx, my, r] = diss.clear(e.x, e.y, now, DATA.tissue.tear_clear_radius); if (diss.t0 === null) diss.t0 = now;
          fatCtx.beginPath(); fatCtx.arc(mx, my, r, 0, 7); fatCtx.fill();
        }
        for (const s of anatomy[6]) if (s.kind === "ganglio") { if (!s.restPts) s.restPts = s.pts.map((p) => [...p]);
          s.pts = s.restPts.map(([x, y]) => { const d = tissue.dispAt(x, y); return [x + d[0], y + d[1]]; }); }
        tissueFrameMs.push(performance.now() - t0); if (tissueFrameMs.length > 120) tissueFrameMs.shift();
      }
    } else { st.alerts.levels = {}; st.alerts.banner = null; }
    const mname = m ? m.name : "Sin overlay";
    if (st.session.t0 === null) st.session.t0 = now;
    if (st.session.last !== null) st.session.modeTime[mname] = (st.session.modeTime[mname] || 0) + (now - st.session.last);
    st.session.last = now;
    // 3) dibujo
    const cv = new Layered(T); let metrics = null;
    if (m) {
      SCHEMA[m.id](cv, m, st.steps[m.id]);
      if (m.id === 7) for (const s of anatomy[7]) { const lv = st.alerts.levels[s.name] || 0, lp = C.labelPoint(s, T), n = T.toNorm(lp[0], lp[1]), q = S3.applyH(st.reg.H, n[0], n[1]);
        if (s.kind !== "ganglio" || sim3.exposure(sim3.nodes.findIndex((x) => x.name === s.name)) >= C3.node_exposed_fraction || lv) cv.text(s.name + (lv === 2 ? " ⚠" : ""), q, lv === 2 ? "peligro" : lv ? "objetivo" : "texto", 14, true, "lm"); }
      else for (const s of anatomy[m.id]) { const vis = m.id === 6 ? diss.exposure(s) > DATA.dissection.label_visible_fraction : true; drawStructure(cv, s, st.alerts.levels[s.name] || 0, vis, vis); }
      const a = st.alerts;
      metrics = [`Invasiones: ${a.invasions}` + (m.collision ? ` · Choques: ${a.collisions}` : "")];
      for (const [k, v] of Object.entries(a.perStructure)) metrics.push(`  ${k}: ${v}`);
      if (Object.keys(st.path).length) metrics.push("Recorrido " + Object.entries(st.path).map(([k, v]) => `${handName(k)} ${v.toFixed(2)}`).join(" · "));
      if (Object.keys(grasp.grasps).length) metrics.push("Agarres " + Object.entries(grasp.grasps).map(([k, v]) => `${handName(k)} ${v}`).join(" · ") + (Object.keys(grasp.closedTime).length ? " · cerrada " + Object.values(grasp.closedTime).map((v) => v.toFixed(1) + "s").join(" · ") : ""));
      if (grasp.critical) metrics.push(`Pinza sobre crítica: ${grasp.critical}`);
      if (m.id === 7) { const r = sim3.report(), tr = Math.max(0, ...Object.values(sim3.traction)), zp = r.zona_objetivo_despejada_pct;
        metrics.push({ bars: true, label: "", chips: [{ name: `Zona despejada ${zp} %`, pct: zp, state: barState(zp, 90) }] });
        const nb = nodeBarRow(sim3.nodes.map((n, i) => [n.name, sim3.exposure(i)]), C3.node_exposed_fraction, "Ganglios:");
        if (nb) metrics.push(nb);
        metrics.push(`Agarres ${r.agarres_grasa} · tracción ${tr.toFixed(2)} / ${C3.tear_threshold} · Desgarros: ${r.desgarros} (junto a crítica ${r.desgarros_cerca_de_critica})`,
          `Registro: ${st.reg.src === "marcas" ? "4 marcas" : "manual"} (${st.reg.blobs} manchas) · calidad ${st.q3.name} · 3D ${avg(perf3.sim).toFixed(1)}+${avg(perf3.render).toFixed(1)} ms`); }
      if (m.id === 6) { const d = diss.metrics(anatomy[6], now), zp = d.zona_objetivo_despejada_pct;
        metrics.push({ bars: true, label: "", chips: [{ name: `Zona despejada ${zp} %`, pct: zp, state: barState(zp, 90) }] });
        const nb = nodeBarRow((anatomy[6] || []).filter((s) => s.kind === "ganglio").map((s) => [s.name, diss.exposure(s)]), DATA.dissection.node_exposed_fraction, "Ganglios:");
        if (nb) metrics.push(nb);
        metrics.push(`Tiempo: ${d.tiempo_s} s`);
        if (tissue) { const tj = tissue.report(); metrics.push(`Tracciones: ${tj.agarres_grasa} · máx ${tj.traccion_max.toFixed(2)} · Desgarros: ${tj.desgarros}`); } }
    }
    for (const k of HANDS) {
      const p = tips[k]; if (!p) continue;
      const col = st.markers[k].color || "mano_der";
      cv.circlePx(p, cv.sc(13), st.alerts.collisionNow ? "peligro" : col, 3);
      cv.text(handName(k), [p[0] + cv.sc(16), p[1] - cv.sc(12)], col, 13, true, "lm");
    }
    if (m && m.id === 1 && metrics) {
      const r = suture.report(); metrics.push(`Puntos con hilo: ${r.puntos_hechos}/${r.puntos_total} (${st.threadColor})`);
      if (r.espaciado_medio !== null) metrics.push(`Espaciado medio ${r.espaciado_medio.toFixed(3)} · CV ${r.espaciado_cv.toFixed(2)}`);
      if (Object.keys(r.tension).length) {
        const tensState = { adecuada: "ok", tensa: "low", floja: "mid" };
        const chips = Object.entries(r.tension).map(([k, v]) => ({ name: `${k} ×${v}`, pct: 100, state: tensState[k] || "mid" }));
        metrics.push({ bars: true, label: "Tensión (APROXIMADO):", chips });
      }
      if (st.threadPts) metrics.push(`Hilo: ${st.threadPts.length / 2} px · en punto ${suture.lastCount}`);
    }
    if (st.threadPts && st.threadPts.length) cv.after.push((c) => { c.fillStyle = "rgb(255,80,255)";
      for (let k = 0; k < st.threadPts.length / 2; k += 2) { const p = T.toPx(st.threadPts[2 * k], st.threadPts[2 * k + 1]); c.fillRect(p[0], p[1], 2, 2); } });
    drawHud(cv, m, metrics);
    if (st.tracking) cv.after.push((c) => {
      for (const k of HANDS) { const t = tracker.trails[k]; c.strokeStyle = rgb(st.markers[k].color || "mano_der");
        for (let i = 1; i < t.length; i++) { c.lineWidth = 1 + Math.trunc((2 * i) / Math.max(1, t.length)); c.beginPath(); c.moveTo(...t[i - 1]); c.lineTo(...t[i]); c.stroke(); } }
    });
    cv.compose();
    syncUi();
  }
  const mk1 = mk(1280, 720);
  const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

  let running = true;
  function loop(ts) {
    const now = ts / 1000;
    if (st.lastT !== null) st.fps = 0.9 * st.fps + 0.1 / Math.max(now - st.lastT, 1e-6);
    st.lastT = now;
    if (running) frame(now);
    requestAnimationFrame(loop);
  }

  // ---------------- camara ----------------
  let stream = null, camReqId = 0;
  async function startCamera(choice) {
    const req = ++camReqId;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      st.camStatus = window.isSecureContext ? "Este navegador no permite cámara" : "Cámara bloqueada: abre por HTTPS o localhost"; st.demo = true; return;
    }
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    const v = { width: { ideal: 1280 }, height: { ideal: 720 } };
    if (choice === "environment" || choice === "user") v.facingMode = { ideal: choice }; else v.deviceId = { exact: choice };
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: v, audio: false });
      if (req !== camReqId) { s.getTracks().forEach((t) => t.stop()); return; }
      stream = s; video.srcObject = s; await video.play();
      if (req !== camReqId) { s.getTracks().forEach((t) => t.stop()); return; }
      st.demo = false; st.camStatus = "";
      const activeId = s.getVideoTracks()[0]?.getSettings?.()?.deviceId || choice;
      await listCameras(activeId);
    } catch (e) { if (req === camReqId) { st.demo = true; st.camStatus = `Sin cámara (${e.name || e}) · demo`; } }
  }
  async function listCameras(preferred) {
    const sel = $("camsel"), keep = preferred || sel.value, req = camReqId;
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    if (req === camReqId) fillCameraOptions(sel, devs, keep);
  }
  function fillCameraOptions(sel, devs, keep) {
    // Device labels and IDs are data, never HTML.
    sel.replaceChildren();
    const add = (value, text) => {
      const option = document.createElement("option");
      option.value = value; option.textContent = text; sel.appendChild(option);
    };
    add("demo", "Demo (sin cámara)"); add("environment", "Trasera"); add("user", "Frontal");
    devs.forEach((d, i) => add(d.deviceId, `${d.label || "Cámara " + (i + 1)}${/usb|uvc|external|extern/i.test(d.label) ? " (USB-C)" : ""}`));
    sel.value = [...sel.options].some((o) => o.value === keep) ? keep : sel.options[0].value;
  }

  // ---------------- interaccion ----------------
  function setMode(i) { st.mode = i; }
  function step(d) { const m = modes[st.mode]; if (m && C.nSteps(m)) st.steps[m.id] = (st.steps[m.id] + d + C.nSteps(m)) % C.nSteps(m); }
  function jawCalStep() {
    if (st.jawCal === null) { st.jawCal = "closed"; st.msg = "PINZA: cierra ambas pinzas y pulsa Calibrar pinza"; }
    else if (st.jawCal === "closed") { st.jawCalClosed = { ...st.openings }; st.jawCal = "open"; st.msg = "PINZA: abre ambas pinzas del todo y pulsa otra vez"; }
    else { try { const r = grasp.calibrate(st.jawCalClosed || {}, { ...st.openings }); st.msg = "Pinza calibrada: " + Object.entries(r).map(([k, v]) => `${handName(k)} ${v[0].toFixed(3)}/${v[1].toFixed(3)}`).join(", ");
        try { localStorage.setItem("endotrainer_jaw_thr_v1", JSON.stringify(grasp.thr)); } catch (e) {} } catch (e) { st.msg = e.message; } st.jawCal = null; }
    toast(st.msg);
  }
  function resetCounters() {
    if (sim3) sim3.reset();
    suture.reset(); grasp.reset(); st.alerts.reset(); st.path = {}; st.prevTips = {};
    for (const k of Object.keys(st.steps)) st.steps[k] = 0; st.steps[1] = 0;
    st.msg = ""; st.session = { t0: null, last: null, modeTime: {} };
    perf3.sim.length = 0; perf3.render.length = 0; perf3.frame.length = 0; tissueFrameMs.length = 0;
    for (const k of HANDS) tracker.trails[k] = [];
    resetFat();
  }
  function toCanvas(ev) { const r = canvas.getBoundingClientRect(); return [Math.round(((ev.clientX - r.left) / r.width) * W), Math.round(((ev.clientY - r.top) / r.height) * H)]; }
  // colocacion manual del modelo 3D: arrastra una esquina, arrastra dentro para mover, pellizca para escalar/rotar
  const ptrs = new Map(); let drag = null;
  function placeAnchor() { const T = transform(); drag = { corners: st.reg.manual.map((q) => T.toPxF(q[0], q[1])), pts: new Map([...ptrs].map(([k, v]) => [k, [...v]])) };
    if (ptrs.size === 1) { const p = [...ptrs.values()][0]; let best = -1, bd = 60 * (W / 1280); drag.corners.forEach((c, i) => { const d = Math.hypot(c[0] - p[0], c[1] - p[1]); if (d < bd) { bd = d; best = i; } }); drag.corner = best; } }
  function placeDown(ev, p) { ptrs.set(ev.pointerId, p); placeAnchor(); }
  function placeMove(ev, p) {
    ptrs.set(ev.pointerId, p); if (!drag) return; const T = transform(), ids = [...drag.pts.keys()].filter((k) => ptrs.has(k)); let out;
    if (ids.length >= 2) { const [a0, b0] = ids.slice(0, 2).map((k) => drag.pts.get(k)), [a1, b1] = ids.slice(0, 2).map((k) => ptrs.get(k));
      const c0 = [(a0[0] + b0[0]) / 2, (a0[1] + b0[1]) / 2], c1 = [(a1[0] + b1[0]) / 2, (a1[1] + b1[1]) / 2];
      const s = Math.hypot(b1[0] - a1[0], b1[1] - a1[1]) / Math.max(1, Math.hypot(b0[0] - a0[0], b0[1] - a0[1])), r = Math.atan2(b1[1] - a1[1], b1[0] - a1[0]) - Math.atan2(b0[1] - a0[1], b0[0] - a0[0]);
      out = drag.corners.map(([x, y]) => { const dx = (x - c0[0]) * s, dy = (y - c0[1]) * s; return [c1[0] + dx * Math.cos(r) - dy * Math.sin(r), c1[1] + dx * Math.sin(r) + dy * Math.cos(r)]; }); }
    else if (ids.length === 1) { const p0 = drag.pts.get(ids[0]), d = [p[0] - p0[0], p[1] - p0[1]];
      out = drag.corners.map((c, i) => (drag.corner < 0 || drag.corner === i ? [c[0] + d[0], c[1] + d[1]] : c)); }
    if (out) st.reg.manual = out.map((q) => T.toNorm(q[0], q[1]));
  }
  function calibrateMarkerAt(p) {
    const x = Math.max(0, Math.min(W - 1, Math.round(p[0]))), y = Math.max(0, Math.min(H - 1, Math.round(p[1]))), k = 7;
    const x0 = Math.max(0, x - k), y0 = Math.max(0, y - k), img = dctx.getImageData(x0, y0, Math.min(W, x + k + 1) - x0, Math.min(H, y + k + 1) - y0);
    st.reg.range = C.hsvFromSample(img.data, img.width, img.height, x - x0, y - y0, k, 8, 70, 70); saveReg();
    toast(`Marcas 3D calibradas: H ${st.reg.range.lower[0]}–${st.reg.range.upper[0]}`); return st.reg.range;
  }
  function calibrateThreadAt(p) {
    const x = Math.max(0, Math.min(W - 1, Math.round(p[0]))), y = Math.max(0, Math.min(H - 1, Math.round(p[1]))), k = 7;
    const x0 = Math.max(0, x - k), y0 = Math.max(0, y - k), img = dctx.getImageData(x0, y0, Math.min(W, x + k + 1) - x0, Math.min(H, y + k + 1) - y0);
    const r = C.hsvFromSample(img.data, img.width, img.height, x - x0, y - y0, k, 10, 60, 60);
    st.threadRanges[st.threadColor] = r; try { localStorage.setItem(TH_KEY, JSON.stringify(st.threadRanges)); } catch (e) {}
    toast(`Hilo ${st.threadColor} calibrado: H ${r.lower[0]}–${r.upper[0]}`); return r;
  }
  function calibrateAt(hand, p) {
    const x = Math.max(0, Math.min(W - 1, p[0])), y = Math.max(0, Math.min(H - 1, p[1])), k = 7;
    const x0 = Math.max(0, x - k), y0 = Math.max(0, y - k), img = dctx.getImageData(x0, y0, Math.min(W, x + k + 1) - x0, Math.min(H, y + k + 1) - y0);
    const r = C.hsvFromSample(img.data, img.width, img.height, x - x0, y - y0, k);
    Object.assign(st.markers[hand], r); tracker = newTracker();
    try { localStorage.setItem(LS_KEY, JSON.stringify(st.markers)); } catch (e) {}
    toast(`Calibrado ${handName(hand)}: H ${r.lower[0]}–${r.upper[0]}, S≥${r.lower[1]}, V≥${r.lower[2]}`);
    return r;
  }
  canvas.addEventListener("pointerdown", (ev) => {
    ev.preventDefault(); const p = toCanvas(ev);
    if (st.calibrating) { calibrateAt(st.calibrating, p); st.calibrating = null; return; }
    if (st.threadCal) { calibrateThreadAt(p); st.threadCal = false; return; }
    if (st.reg.cal) { calibrateMarkerAt(p); st.reg.cal = false; return; }
    if (st.mode === 7 && st.reg.place) { placeDown(ev, p); canvas.setPointerCapture(ev.pointerId); return; }
    canvas.setPointerCapture(ev.pointerId); st.touchTip = p;
  });
  canvas.addEventListener("pointermove", (ev) => { if (ptrs.has(ev.pointerId)) { ev.preventDefault(); placeMove(ev, toCanvas(ev)); return; } if (st.touchTip) { ev.preventDefault(); st.touchTip = toCanvas(ev); } });
  const up = (ev) => { if (ev && ptrs.delete(ev.pointerId)) { placeAnchor(); saveReg(); return; } st.touchTip = null; st.prevTips[st.touchHand] = null; };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  let toastT = null;
  function toast(msg) { const t = $("toast"); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => (t.hidden = true), 3500); }

  function report(now) {
    now = now ?? st.session.last ?? performance.now() / 1000;
    const m = modes[st.mode], r = (v) => Math.round(v * 10) / 10;
    return { version: DATA.version, plataforma: "web", fecha: new Date().toISOString().slice(0, 19),
      modo_final: m ? m.name : "Sin overlay", duracion_s: r(now - (st.session.t0 ?? now)),
      tiempo_por_modo_s: Object.fromEntries(Object.entries(st.session.modeTime).map(([k, v]) => [k, r(v)])),
      invasiones_total: st.alerts.invasions, invasiones_por_estructura: { ...st.alerts.perStructure }, colisiones_instrumentos: st.alerts.collisions,
      recorrido_por_mano_unidades: Object.fromEntries(Object.entries(st.path).map(([k, v]) => [k, Math.round(v * 100) / 100])),
      nota_recorrido: "unidades normalizadas (1.0 = media altura del campo); independiente de la resolución",
      diseccion: { ...diss.metrics(anatomy[6], now), ...(tissue ? { tejido: tissue.report() } : {}) }, pinza: grasp.report(), sutura: suture.report(), ...(sim3 ? { diseccion_3d: { ...sim3.report(), registro: st.reg.src, calidad: st.q3 ? st.q3.name : null,
        ms_medio: { sim: Math.round(avg(perf3.sim) * 100) / 100, render: Math.round(avg(perf3.render) * 100) / 100 } } } : {}), bisel_deg: st.bevel, horizonte_bloqueado: st.lock };
  }
  function summaryCanvas(rep) {
    // Tarjeta de debrief: tapa por completo el HUD de la sesion (fondo casi opaco) y resume lo esencial.
    const out = mk(W, H), c = out.getContext("2d"), s = Math.min(W / 1280, H / 720), sc = (v) => Math.max(1, Math.round(v * s));
    c.filter = "blur(8px)"; c.drawImage(canvas, 0, 0); c.filter = "none";
    c.fillStyle = "rgba(0,0,0,0.88)"; c.fillRect(0, 0, W, H);
    const cx0 = sc(60), cy0 = sc(36), cw = W - 2 * cx0, ch = H - 2 * cy0;
    c.fillStyle = "rgb(28,26,24)"; c.fillRect(cx0, cy0, cw, ch); c.strokeStyle = "rgb(90,90,90)"; c.lineWidth = 2; c.strokeRect(cx0, cy0, cw, ch);
    const errs = rep.invasiones_total + rep.colisiones_instrumentos + rep.pinza.pinza_sobre_critica_total;
    const ok = errs === 0, vcol = ok ? "rgb(80,200,80)" : "rgb(255,160,40)";
    c.fillStyle = vcol; c.fillRect(cx0, cy0, cw, sc(8));
    const f = (sz, b) => `${b ? "bold " : ""}${Math.max(8, Math.trunc(sz * s))}px ${FONT}`;
    let x = cx0 + sc(36), y = cy0 + sc(30); c.textBaseline = "top"; c.textAlign = "left";
    const line = (txt, sz, b, col = "#eee", gap = 10) => { c.font = f(sz, b); c.fillStyle = col; c.fillText(txt, x, y); y += sc(sz + gap); };
    line(`RESUMEN DE SESIÓN · ${rep.modo_final} · ${rep.duracion_s} s`, 24, true, "#fff", 14);
    line(rep.fecha, 14, false, "#aaa", 14);
    line(ok ? "SIN ERRORES DE SEGURIDAD · sigue avanzando" : `REPETIR · ${errs} error(es) de seguridad`, 28, true, vcol, 18);
    line(`Invasiones: ${rep.invasiones_total}` + Object.entries(rep.invasiones_por_estructura).map(([k, v]) => ` · ${k} ${v}`).join(""), 18, true);
    line(`Choques de instrumentos: ${rep.colisiones_instrumentos} · Pinza sobre crítica: ${rep.pinza.pinza_sobre_critica_total}`, 18, false);
    line(`Agarres: ${Object.entries(rep.pinza.agarres_por_mano).map(([k, v]) => k + " " + v).join(", ") || 0}` +
      (Object.keys(rep.recorrido_por_mano_unidades).length ? " · Recorrido " + Object.entries(rep.recorrido_por_mano_unidades).map(([k, v]) => `${k} ${v}`).join(", ") : ""), 16, false);
    if (rep.sutura.puntos_hechos) line(`Sutura: ${rep.sutura.puntos_hechos}/${rep.sutura.puntos_total} puntos · espaciado CV ${rep.sutura.espaciado_cv} · tensión ${Object.entries(rep.sutura.tension).map(([k, v]) => k + " " + v).join(", ") || "-"}`, 16, false);
    const d = rep.diseccion; line(`Disección: zona despejada ${d.zona_objetivo_despejada_pct} % · ganglios ${d.ganglios_expuestos}/${d.ganglios_total} · ${d.tiempo_s} s`, 16, false);
    if (rep.diseccion_3d) { const e = rep.diseccion_3d; line(`Disección 3D: despejada ${e.zona_objetivo_despejada_pct} % · ganglios ${e.ganglios_expuestos}/${e.ganglios_total} · desgarros ${e.desgarros} (junto a crítica ${e.desgarros_cerca_de_critica})`, 16, false); }
    y += sc(8); line("Consejos", 18, true, "#fff", 8);
    const tips = [];
    if (rep.invasiones_total) tips.push("Identifica y separa la estructura crítica antes de acercar la punta.");
    if (rep.colisiones_instrumentos) tips.push("Trabaja en planos distintos para no cruzar instrumentos.");
    if (rep.pinza.pinza_sobre_critica_total) tips.push("No cierres la pinza sobre estructuras críticas.");
    if (!tips.length) tips.push("Sesión segura: repite buscando menor tiempo y recorrido.");
    for (const tp of tips.slice(0, 4)) line("· " + tp, 16, false, "#ddd", 8);
    c.font = f(13, false); c.fillStyle = "#999"; c.fillText("Resumen orientativo (APROXIMADO) · JSON + PNG descargados", x, cy0 + ch - sc(28));
    return out;
  }
  function download(name, blob) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000); }
  function saveSession() {
    const rep = report(), stem = "session_" + rep.fecha.replace(/[-:T]/g, "").replace(/(\d{8})(\d{6})/, "$1_$2");
    download(stem + ".json", new Blob([JSON.stringify(rep, null, 2)], { type: "application/json" }));
    summaryCanvas(rep).toBlob((b) => download(stem + ".png", b), "image/png");
    toast("Sesión guardada (JSON + PNG)");
  }

  // ---------------- barra de controles ----------------
  function fillModeButtons(mb, list) {
    // Shared/remote mode names and titles must remain literal text.
    mb.replaceChildren();
    const off = document.createElement("button");
    off.dataset.mode = "0"; off.title = "Sin overlay (0)"; off.textContent = "Off"; mb.appendChild(off);
    for (const m of list) {
      const button = document.createElement("button"), number = document.createElement("b");
      button.dataset.mode = String(m.id); button.title = `${m.title} (${m.id})`;
      number.textContent = String(m.id);
      button.appendChild(number); button.appendChild(document.createTextNode(` ${m.name}`));
      mb.appendChild(button);
    }
  }
  function setTab(tab) {
    st.tab = tab;
    for (const [b, pnl, id] of [["tabTrain", "panelTrain", "train"], ["tabSet", "panelSet", "settings"]]) {
      const on = id === tab; $(b).classList.toggle("on", on); $(b).setAttribute("aria-selected", String(on)); $(pnl).hidden = !on;
    }
  }
  function buildUi() {
    $("tabTrain").addEventListener("click", () => setTab("train")); $("tabSet").addEventListener("click", () => setTab("settings")); setTab("train");
    const mb = $("modes");
    fillModeButtons(mb, [...DATA.modes, ...(modes[7] ? [modes[7]] : [])]);
    mb.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setMode(+b.dataset.mode)));
    const on = (id, f) => $(id).addEventListener("click", f);
    on("prev", () => step(-1)); on("next", () => step(1));
    on("legend", () => (st.showLegend = !st.showLegend));
    on("bevm", () => (st.bevel -= st.bevelStep)); on("bevp", () => (st.bevel += st.bevelStep)); on("bev0", () => (st.bevel = 0));
    on("lock", () => (st.lock = !st.lock));
    on("track", () => (st.tracking = !st.tracking));
    on("place3d", () => { st.reg.place = !st.reg.place; if (st.reg.place) toast("Colocar 3D: arrastra esquinas, mueve o pellizca. Vuelve a pulsar para terminar."); });
    on("markers3d", () => { st.reg.useMarkers = !st.reg.useMarkers; });
    on("cal3d", () => (st.reg.cal = !st.reg.cal));
    on("reset3d", () => { st.reg.manual = JSON.parse(JSON.stringify(C3.manual_corners_default)); saveReg(); });
    on("thread", () => { const ks = Object.keys(st.threadRanges); st.threadColor = ks[(ks.indexOf(st.threadColor) + 1) % ks.length]; });
    on("threadcal", () => (st.threadCal = !st.threadCal));
    on("jaw", () => (st.fingerJawClosed = !st.fingerJawClosed)); on("jawcal", jawCalStep);
    on("hand", () => (st.touchHand = st.touchHand === "izquierda" ? "derecha" : "izquierda"));
    on("calL", () => (st.calibrating = st.calibrating === "izquierda" ? null : "izquierda"));
    on("calR", () => (st.calibrating = st.calibrating === "derecha" ? null : "derecha"));
    on("calReset", () => { st.markers = JSON.parse(JSON.stringify(DATA.markers_default)); tracker = newTracker(); try { localStorage.removeItem(LS_KEY); } catch (e) {} toast("Colores por defecto restaurados"); });
    on("reset", resetCounters); on("save", saveSession);
    on("fs", () => { const d = document.documentElement; (document.fullscreenElement ? document.exitFullscreen() : (d.requestFullscreen || d.webkitRequestFullscreen || (() => {})).call(d))?.catch?.(() => {}); });
    $("opacity").addEventListener("input", (e) => (st.alpha = +e.target.value));
    $("camsel").addEventListener("change", (e) => { const v = e.target.value; if (v === "demo") { camReqId++; if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null; st.demo = true; st.camStatus = "Demo (sin cámara)"; } else startCamera(v); });
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
      const k = e.key;
      if (/^[0-7]$/.test(k) && modes[+k] !== undefined || k === "0") setMode(+k);
      else if (k === "n") step(1); else if (k === "b") step(-1); else if (k === "h") st.showLegend = !st.showLegend;
      else if (k === "[") st.bevel -= st.bevelStep; else if (k === "]") st.bevel += st.bevelStep; else if (k === "r") st.bevel = 0;
      else if (k === "l") st.lock = !st.lock; else if (k === "t") st.tracking = !st.tracking; else if (k === "c") resetCounters();
      else if (k === "e") saveSession(); else if (k === "+" || k === "=") st.alpha = Math.min(0.9, st.alpha + 0.05); else if (k === "-") st.alpha = Math.max(0.05, st.alpha - 0.05);
      else if (k === "v") st.threadCal = !st.threadCal; else if (k === "o") $("thread").click();
      else if (k === "g") st.fingerJawClosed = !st.fingerJawClosed; else if (k === "j") jawCalStep();
      else if (k === "p" && st.mode === 7) $("place3d").click();
      else if (k === "k") st.calibrating = st.calibrating ? null : "izquierda";
    });
  }
  function syncUi() {
    document.querySelectorAll("#modes button").forEach((b) => b.classList.toggle("on", +b.dataset.mode === st.mode));
    const m = modes[st.mode], n = m ? C.nSteps(m) : 0;
    $("stepinfo").textContent = n ? `${st.steps[m.id] + 1}/${n}` : "–";
    $("prev").disabled = $("next").disabled = !n;
    $("legend").classList.toggle("on", st.showLegend); $("lock").classList.toggle("on", st.lock); $("track").classList.toggle("on", st.tracking);
    $("hand").textContent = `Dedo: ${handName(st.touchHand)}`;
    $("jaw").textContent = st.fingerJawClosed ? "Pinza dedo: CERRADA" : "Pinza dedo: abierta"; $("jaw").classList.toggle("on", st.fingerJawClosed);
    $("jawcal").classList.toggle("on", st.jawCal !== null);
    $("place3d").classList.toggle("on", st.reg.place); $("markers3d").classList.toggle("on", st.reg.useMarkers); $("cal3d").classList.toggle("on", st.reg.cal);
    $("markers3d").textContent = st.reg.useMarkers ? `Marcas 3D: ${st.reg.src === "marcas" ? "OK" : "buscando"}` : "Marcas 3D: off";
    document.querySelectorAll(".only3d").forEach((b) => (b.hidden = st.mode !== 7));
    $("thread").textContent = `Hilo: ${st.threadColor}`; $("threadcal").classList.toggle("on", st.threadCal);
    $("calL").classList.toggle("on", st.calibrating === "izquierda"); $("calR").classList.toggle("on", st.calibrating === "derecha");
    $("bevval").textContent = `${st.bevel >= 0 ? "+" : ""}${st.bevel}°`;
    if (+$("opacity").value !== st.alpha) $("opacity").value = st.alpha;
    $("opv").textContent = st.alpha.toFixed(2);
  }

  // ---------------- API para pruebas (playwright) ----------------
  window.endo = {
    padToNorm(x, y) { const T = transform(); if (!st.reg.H) register3d(T, null); const q = S3.applyH(st.reg.H, x, y); return T.toNorm(q[0], q[1]); },
    tracker: () => tracker, sim3d: () => sim3, view3d: () => view3, perf3, quality, ensure3d,
    state: st, data: DATA, modes, anatomy, diss, grasp, tissue, tissueFrameMs, suture,
    setDemoThreadNorm(poly) { const T = transform(); st.demoThread = poly ? poly.map((p) => T.toPx(p[0], p[1])) : null; },
    setMode, setTab, step, resetCounters, report, saveSession, calibrateAt, calibrateMarkerAt, demoPadCorners,
    pause() { running = false; }, resume() { running = true; },
    /** dibuja instrumentos sinteticos con marcadores en estas posiciones normalizadas (o null) */
    setDemoTipsNorm(t) { const T = transform(); st.demoTips = t ? Object.fromEntries(Object.entries(t).map(([k, p]) => [k, p ? [...T.toPx(p[0], p[1]), p.length > 2 ? p[2] * T.u : 0] : null])) : null; },
    setDemoTipsPx(t) { st.demoTips = t; },
    renderAt(now, n = 1, dt = 0.04) { for (let i = 0; i < n; i++) frame(now + i * dt); },
    transform, size: () => [W, H],
    set(k, v) { st[k] = v; },
  };

  buildUi();
  const qs = new URLSearchParams(location.search);
  if (qs.has("mode")) st.mode = +qs.get("mode");
  if (qs.has("test")) st.demoAnim = false;
  if (qs.get("demo") === "1" || qs.has("test")) { st.demo = true; } else startCamera("environment");
  if (!qs.has("test")) requestAnimationFrame(loop); else frame(0);
};
