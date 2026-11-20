/* Pruebas del cuerpo blando 3D (modo 7) y del registro AR:  node --test tests/js/*.test.js  (Node 24: no usar "tests/js") */
const test = require("node:test"), assert = require("node:assert");
const S = require("../../web/src/sim3d.js"), C = require("../../web/src/core.js");
const data = require("../../shared/endotrainer_data.json");
const cfg = data.sim3d, A = C.structuresFor(data, 6), TGT = data.dissection.target;
const make = () => new S.SoftBody3D(cfg, A, TGT);
const finite = (b) => b.x.every(Number.isFinite);
const minVolRatio = (b) => { let m = Infinity; for (let q = 0; q < b.M; q++) if (b.active[q]) m = Math.min(m, b._vol(b.x, q) / b.restVol[q]); return m; };
// guion: agarra en (0.15,0.4), tracciona suave, suelta; vuelve a agarrar y tracciona hasta desgarrar; limpia con pinza abierta sobre el ganglio 2
function script(b, iters) {
  let t = 0; const st = (tips, s) => { b.step(tips, s, t, iters); t += 0.04; };
  for (let i = 0; i < 10; i++) st({ izquierda: [0.15, 0.4] }, { izquierda: S.CLOSED });
  for (let i = 0; i < 10; i++) st({ izquierda: [0.15 + 0.005 * i, 0.4] }, { izquierda: S.CLOSED });
  const soft = { ...b.traction }; for (let i = 0; i < 40; i++) st({ izquierda: [0.6, 0.6] }, { izquierda: "ABIERTA_LEJOS" });
  const back = b.maxDisp();
  for (let i = 0; i < 3; i++) st({ izquierda: [0.4, 0.5] }, { izquierda: S.CLOSED });
  for (let i = 0; i < 60 && !b.tears.length; i++) st({ izquierda: [0.4 + 0.01 * i, 0.5 + 0.006 * i] }, { izquierda: S.CLOSED });
  for (let i = 0; i < 120; i++) { const a = i * 0.3, r = 0.02 + 0.1 * ((i % 40) / 40); st({ derecha: [0.3 + r * Math.cos(a), -0.05 + r * Math.sin(a)] }, { derecha: S.OPEN }); }
  return { soft, back };
}
test("malla: 1500-3000 tetraedros, volumen positivo, ganglios embebidos dentro de un tetraedro", () => {
  const b = make(); assert.ok(b.M >= 1500 && b.M <= 3000, String(b.M));
  for (let q = 0; q < b.M; q++) assert.ok(b.restVol[q] > 0);
  assert.equal(b.nodes.length, 3); for (const n of b.nodes) assert.ok(Math.min(...n.b) >= -1e-9 && n.above.length > 0);
  assert.ok(b.surface().length > 0);
});
test("estabilidad: 500 pasos con traccion periodica sin NaN, sin inversion y vuelve al reposo", () => {
  const b = make();
  for (let i = 0; i < 500; i++) { const c = (i % 100) < 40; b.step({ izquierda: [0.15 + 0.08 * Math.sin(i * 0.1), 0.4] }, { izquierda: c ? S.CLOSED : "NINGUNO" }, i * 0.04); }
  assert.ok(finite(b)); assert.ok(minVolRatio(b) > 0.5, String(minVolRatio(b)));
  for (let i = 0; i < 300; i++) b.step({}, {}, 20 + i * 0.04);
  assert.ok(b.maxDisp() < 0.01, String(b.maxDisp()));
});
test("agarre con pinza cerrada levanta y desplaza la grasa; al abrir se suelta", () => {
  const b = make(); let t = 0;
  for (let i = 0; i < 12; i++) b.step({ izquierda: [0.15 + 0.004 * i, 0.4] }, { izquierda: S.CLOSED }, (t += 0.04));
  assert.equal(b.grasps, 1); assert.ok(b.grabbed.izquierda); assert.ok(b.traction.izquierda > 0.05 && b.traction.izquierda < cfg.tear_threshold);
  b.step({ izquierda: [0.2, 0.4] }, { izquierda: S.OPEN }, (t += 0.04)); assert.ok(!b.grabbed.izquierda);
  assert.equal(b.tears.length, 0);
});
test("desgarro al superar el umbral: retira tetraedros, sangrado, evento con estructura critica cercana", () => {
  const b = make(); script(b);
  assert.equal(b.tears.length, 1); const e = b.tears[0];
  assert.ok(e.traccion > cfg.tear_threshold && e.tetraedros > 0); assert.equal(b.bleeds.length, 1);
  assert.ok(typeof e.estructura_cercana === "string" && typeof e.cerca_estructura_critica === "boolean");
  assert.ok(!b.grabbed.izquierda);
});
test("desgarro desde una esquina: el evento retira tetraedros y no deja NaN (humo del item 4 de la revision 1.3.36)", () => {
  const b = make(); let t = 0;
  let k = 0; for (let n = 1; n < b.N; n++) if (b.rest[3 * n] + b.rest[3 * n + 1] < b.rest[3 * k] + b.rest[3 * k + 1]) k = n;   // esquina
  const gx = b.rest[3 * k], gy = b.rest[3 * k + 1];
  for (let i = 0; i < 4; i++) b.step({ izquierda: [gx, gy] }, { izquierda: S.CLOSED }, (t += 0.04));
  assert.ok(b.grabbed.izquierda, "agarre");
  for (let i = 0; i < 200 && !b.tears.length; i++) b.step({ izquierda: [gx - 0.01 * i, gy - 0.01 * i] }, { izquierda: S.CLOSED }, (t += 0.04));
  assert.equal(b.tears.length, 1); assert.ok(b.tears[0].tetraedros > 0, "tetraedros retirados: " + b.tears[0].tetraedros); assert.ok(finite(b));
});
test("limpieza con pinza abierta expone el ganglio obturador 2 y despeja zona objetivo", () => {
  const b = make(); script(b); const r = b.report();
  assert.ok(r.exposicion_por_ganglio["Ganglio obturador 2"] >= cfg.node_exposed_fraction, JSON.stringify(r.exposicion_por_ganglio));
  assert.ok(r.zona_objetivo_despejada_pct > 3); assert.ok(r.ganglios_expuestos >= 1);
  const b2 = make(); for (let i = 0; i < 50; i++) b2.step({ derecha: [0.3, -0.05] }, { derecha: S.CLOSED }, i * 0.04);
  assert.equal(b2.removed, 0, "la pinza cerrada no retira grasa");
});
test("determinismo: misma secuencia -> mismas posiciones y mismo informe", () => {
  const a = make(), b = make(); script(a); script(b);
  assert.deepEqual(Array.from(a.x), Array.from(b.x)); assert.deepEqual(a.report(), b.report());
  const c = make(); script(c, 3); assert.ok(finite(c));   // calidad baja: estable
});
test("registro: homografia de 4 esquinas, inversa y pose (plano z=0 reproyecta)", () => {
  const pad = S.rectCorners(cfg.markers.pad_rect), scr = [[300, 150], [980, 170], [1100, 640], [180, 620]];
  const H = S.homography(pad, scr), Hi = S.invH(H);
  pad.forEach((p, i) => { const q = S.applyH(H, ...p); assert.ok(Math.hypot(q[0] - scr[i][0], q[1] - scr[i][1]) < 1e-6); });
  const r = S.applyH(Hi, 640, 400), q = S.applyH(H, ...r); assert.ok(Math.hypot(q[0] - 640, q[1] - 400) < 1e-6);
  const f = S.focalFromH(H, 640, 360), P = S.poseFromH(H, f, 640, 360), R = P.R;
  for (const [x, y] of [[0, 0], [0.5, -0.3], [-1, 0.7]]) { const X = [R[0] * x + R[1] * y + P.t[0], R[3] * x + R[4] * y + P.t[1], R[6] * x + R[7] * y + P.t[2]];
    const u = (f * X[0]) / X[2] + 640, v = (f * X[1]) / X[2] + 360, h = S.applyH(H, x, y); assert.ok(X[2] > 0 && Math.hypot(u - h[0], v - h[1]) < 2, `${u},${v} vs ${h}`); }
  assert.ok(f > 0.4 * 1280 && f < 3 * 1280, String(f));
  assert.deepEqual(S.orderCorners([scr[2], scr[0], scr[3], scr[1]]), scr);
});
test("marcas de color: 4 manchas amarillas encontradas y ordenadas", () => {
  const w = 160, h = 90, px = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < w * h; i++) px.set([120, 40, 40, 255], 4 * i);
  const dot = (cx, cy) => { for (let y = cy - 3; y <= cy + 3; y++) for (let x = cx - 3; x <= cx + 3; x++) px.set([255, 215, 0, 255], 4 * (y * w + x)); };
  [[20, 15], [140, 12], [150, 80], [10, 75]].forEach(([x, y]) => dot(x, y)); px.set([255, 215, 0, 255], 4 * (50 * w + 80));
  const b = S.colorBlobs(px, w, h, cfg.markers, 10, C.rgbToHsvCv); assert.equal(b.length, 4);
  const c = S.orderCorners(b.map((q) => [q.x, q.y])); assert.deepEqual(c.map((p) => p.map(Math.round)), [[20, 15], [140, 12], [150, 80], [10, 75]]);
});
test("calidad adaptativa baja de nivel si se pasa del presupuesto y sube si sobra", () => {
  const q = new S.AdaptiveQuality(cfg.quality_levels, 8); for (let i = 0; i < 20; i++) q.push(20); assert.equal(q.level, 1);
  for (let i = 0; i < 200; i++) q.push(1); assert.equal(q.level, 0);
});
