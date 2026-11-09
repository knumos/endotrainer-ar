/* Tests unitarios de la logica web:  node --test tests/js/*.test.js  (Node 24: no usar "tests/js") */
const test = require("node:test"), assert = require("node:assert");
const C = require("../../web/src/core.js");
const data = require("../../shared/endotrainer_data.json");

test("to_px / to_norm son inversas con bisel y escala", () => {
  const T = C.bevelTransform(1024, 768, 45, false, 0.82, 0.1);
  const [x, y] = T.toNorm(...T.toPxF(0.3, -0.4));
  assert.ok(Math.abs(x - 0.3) < 1e-9 && Math.abs(y + 0.4) < 1e-9);
});
test("reloj del bisel como Python", () => {
  assert.equal(C.bevelClock(0), "12:00"); assert.equal(C.bevelClock(45), "1:30"); assert.equal(C.bevelClock(-15), "11:30"); assert.equal(C.bevelClock(360), "12:00");
});
test("alerta critica cuenta una vez y respeta el enfriamiento", () => {
  const T = new C.Transform(1280, 720), s = C.structuresFor(data, 2), am = new C.AlertManager(data.alerts);
  const ure = s.find((x) => x.kind === "ureter"), p = T.toPx(...ure.pts[3]), far = [5, 5];
  am.update({ izquierda: p }, s, T, 0); am.update({ izquierda: p }, s, T, 0.1);
  assert.equal(am.invasions, 1);
  am.update({ izquierda: far }, s, T, 0.2); am.update({ izquierda: p }, s, T, 0.5); assert.equal(am.invasions, 1);   // enfriamiento
  am.update({ izquierda: far }, s, T, 2.0); am.update({ izquierda: p }, s, T, 2.2); assert.equal(am.invasions, 2);
});
test("choque de instrumentos solo en modos con colision", () => {
  const T = new C.Transform(1280, 720), am = new C.AlertManager(data.alerts);
  am.update({ izquierda: [600, 400], derecha: [620, 405] }, [], T, 0, true); assert.equal(am.collisions, 1);
  am.update({ izquierda: [600, 400], derecha: [620, 405] }, [], T, 1, false); assert.equal(am.collisions, 1);
});
test("tracker HSV encuentra un marcador cian y uno verde", () => {
  const w = 64, h = 36, px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) px.set([90, 50, 40, 255], i * 4);
  const dot = (cx, cy, c) => { for (let y = cy - 3; y <= cy + 3; y++) for (let x = cx - 3; x <= cx + 3; x++) px.set([...c, 255], (y * w + x) * 4); };
  dot(10, 10, [0, 255, 255]); dot(50, 20, [0, 255, 0]);
  const t = new C.ColorTracker(data.markers_default, { min_area: 80, smoothing: 0 });
  const tips = t.update(px, w, h, 4);
  assert.deepEqual(tips.izquierda, [42, 42]); assert.deepEqual(tips.derecha, [202, 82]);
});
test("calibracion HSV desde una muestra", () => {
  const px = new Uint8ClampedArray(15 * 15 * 4); for (let i = 0; i < 225; i++) px.set([0, 255, 255, 255], i * 4);
  const r = C.hsvFromSample(px, 15, 15, 7, 7); assert.deepEqual(r.lower, [80, 185, 185]); assert.deepEqual(r.upper, [100, 255, 255]);
});
test("todos los modos tienen titulo, leyenda y pasos", () => {
  for (const m of data.modes) { assert.ok(m.title && m.legend.length); assert.ok(C.nSteps(m) > 0, m.name); }
});

test("tracker mide la apertura de dos mordazas del mismo color", () => {
  const w = 80, h = 40, px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) px.set([90, 50, 40, 255], i * 4);
  const dot = (cx, cy) => { for (let y = cy - 3; y <= cy + 3; y++) for (let x = cx - 3; x <= cx + 3; x++) px.set([0, 255, 255, 255], (y * w + x) * 4); };
  dot(20, 20); dot(30, 20);
  const t = new C.ColorTracker(data.markers_default, { min_area: 80, smoothing: 0 }); t.maxJawPx = 200;
  const tips = t.update(px, w, h, 4);
  assert.equal(t.opening.izquierda, 40); assert.deepEqual(tips.izquierda, [102, 82]);
});
test("histeresis de la pinza", () => {
  const g = new C.GraspMonitor({ ...data.grasp, close_debounce_s: 0, occlusion_hold_s: 0 }), seq = [0.08, 0.04, 0.03, 0.05, 0.07], out = [];
  seq.forEach((o, i) => { g.update({ izquierda: o }, {}, [], null, i); out.push(g.state.izquierda); });
  assert.deepEqual(out, ["ABIERTA", "ABIERTA", "CERRADA", "CERRADA", "ABIERTA"]); assert.equal(g.grasps.izquierda, 1);
});
test("antirrebote 80 ms y oclusion <= 300 ms (valores por defecto)", () => {
  const g = new C.GraspMonitor(data.grasp), at = (o, t) => { g.update({ izquierda: o }, {}, [], null, t); return g.state.izquierda; };
  at(0.08, 0); assert.equal(at(0.02, 0.033), "ABIERTA"); assert.equal(at(0.08, 0.066), "ABIERTA");   // rebote de 1 frame
  at(0.02, 0.1); at(0.02, 0.133); assert.equal(at(0.02, 0.2), "CERRADA"); assert.equal(g.grasps.izquierda, 1);
  assert.equal(at(null, 0.3), "CERRADA"); assert.equal(at(null, 0.55), "CERRADA"); assert.equal(at(null, 0.61), null);  // tope 0,3 s
});
test("mascara de hilo violeta con apertura 3x3 elimina ruido de 1 px", () => {
  const w = 30, h = 20, px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) px.set([90, 50, 40, 255], i * 4);
  for (let y = 8; y < 12; y++) for (let x = 2; x < 28; x++) px.set([150, 40, 170, 255], (y * w + x) * 4);
  px.set([150, 40, 170, 255], (2 * w + 2) * 4);
  const m = C.threadMask(px, w, h, data.suture.colors.violeta);
  assert.equal(m[10 * w + 15], 1); assert.equal(m[2 * w + 2], 0);
});
test("sutura: no cuenta un punto sin armar (hilo ausente antes)", () => {
  const s = new C.SutureMonitor(data.suture, 8), P = s.planned[0], pts = [];
  for (let k = 0; k < 20; k++) pts.push(P[0] + 0.001 * k, P[1]);
  const a = Float64Array.from(pts); for (let i = 0; i < 6; i++) assert.equal(s.update(a, 0, i), null);
  for (let i = 0; i < 3; i++) s.update(new Float64Array(0), 0, 10 + i);
  let r = null; for (let i = 0; i < 3; i++) r = s.update(a, 0, 20 + i);
  assert.equal(r.punto, 1); assert.equal(r.centrado, true);
});


test("HSV sin arrays conserva exactamente rgbToHsvCv para los 256^3 RGB", () => {
  const fs = require("node:fs"), vm = require("node:vm");
  // Exercise the private hot-path helper without widening the public core API.
  const src = fs.readFileSync(require.resolve("../../web/src/core.js"), "utf8");
  const helper = src.match(/  function inHsvRange\([^]*?\n  }/)[0];
  const inRange = vm.runInThisContext(`(${helper})`);
  for (let r = 0; r < 256; r++) for (let g = 0; g < 256; g++) for (let b = 0; b < 256; b++) {
    const hsv = C.rgbToHsvCv(r, g, b);
    if (!inRange(r, g, b, hsv, hsv) ||
        inRange(r, g, b, [hsv[0] + 1, 0, 0], [180, 255, 255]) ||
        inRange(r, g, b, [0, hsv[1] + 1, 0], [180, 256, 255])) {
      assert.fail(`HSV diferente para RGB ${r},${g},${b}`);
    }
  }
});
