/* Lee casos de paridad (generados por tests/test_web.py desde Python) y devuelve los resultados de EndoCore en JSON. */
const C = require("../web/src/core.js");
const fs = require("fs");
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const data = JSON.parse(fs.readFileSync(cases.data_path, "utf8"));
const out = { transforms: [], dissection: null, structures: {}, modes: data.modes.map((m) => [m.id, m.name]) };
for (const m of data.modes) out.structures[m.id] = C.structuresFor(data, m.id).map((s) => s.name);
for (const tc of cases.transforms) {
  const T = C.bevelTransform(tc.w, tc.h, tc.bevel, tc.lock, tc.scale, data.optic.bevel_offset);
  const structs = C.structuresFor(data, tc.mode);
  const am = new C.AlertManager(data.alerts);
  const r = { to_px: tc.norm_pts.map((p) => T.toPx(p[0], p[1])), to_norm: tc.px_pts.map((p) => T.toNorm(p[0], p[1])),
    dist: tc.px_pts.map((p) => structs.map((s) => C.distancePx(s, p, T))), labels: structs.map((s) => C.labelPoint(s, T)), levels: [] };
  for (const p of tc.px_pts) { am.update({ izquierda: p, derecha: null }, structs, T, 0, false, {}); r.levels.push(am.levels); am.reset(); }
  out.transforms.push(r);
}
const d = new C.DissectionMask(data.dissection);
const st6 = C.structuresFor(data, 6);
cases.dissection_path.forEach((p, i) => d.clear(p[0], p[1], 1000 + i * 0.25, data.dissection.radius));
out.dissection = { metrics: d.metrics(st6, 1000 + cases.dissection_path.length * 0.25), exposure: Object.fromEntries(st6.map((s) => [s.name, d.exposure(s)])) };
if (cases.grasp_seq) {
  const g = new C.GraspMonitor({ ...data.grasp, close_debounce_s: 0, occlusion_hold_s: 0 }); out.grasp = { states: [] };
  cases.grasp_seq.forEach((o, i) => { g.update({ izquierda: o }, {}, [], null, i * 0.1); out.grasp.states.push(g.state.izquierda); });
  out.grasp.report = g.report();
  // agarre sobre estructura critica con la misma Transform/anatomia
  const T = C.bevelTransform(1280, 720, 30, false, 1, data.optic.bevel_offset), A = C.structuresFor(data, 2), g2 = new C.GraspMonitor(data.grasp);
  out.grasp.crit = cases.grasp_pts.map((p, i) => { g2.reset(); g2.update({ izquierda: 0.1 }, { izquierda: p }, A, T, 0); g2.update({ izquierda: 0.0 }, { izquierda: p }, A, T, 0.1); g2.update({ izquierda: 0.0 }, { izquierda: p }, A, T, 0.2); return g2.events[0].estructura_critica; });
}
if (cases.grasp_db_seq) {
  const g = new C.GraspMonitor(data.grasp); out.grasp_db = { states: [] };
  cases.grasp_db_seq.forEach((o, i) => { g.update({ izquierda: o }, {}, [], null, i / 30); out.grasp_db.states.push(g.state.izquierda ?? null); });
  out.grasp_db.report = g.report();
}
if (cases.grasp_timed) {   // [[t, apertura|null], ...] con valores por defecto
  const g = new C.GraspMonitor(data.grasp); out.grasp_timed = { states: [] };
  cases.grasp_timed.forEach(([t, o]) => { g.update({ izquierda: o }, {}, [], null, t); out.grasp_timed.states.push(g.state.izquierda ?? null); });
  out.grasp_timed.report = g.report();
}
if (cases.tissue_seq) {
  const fatBox = (x, y) => x >= -0.6 && x <= 0.6 && y >= -0.6 && y <= 0.8;
  const t = new C.TissueSim(data.tissue); const disp = [];
  cases.tissue_seq.forEach(([p, s], i) => { t.step({ izquierda: p }, { izquierda: s }, fatBox, 1000 + 0.05 * i); disp.push(t.maxDisp()); });
  out.tissue = { x: Array.from(t.x), disp, report: t.report(), dispAt: t.dispAt(0.05, 0.25) };
}
if (cases.suture_seq) {
  const n = 8, m = new C.SutureMonitor(data.suture, n); let step = 0;
  cases.suture_seq.forEach((p, i) => { if (m.update(Float64Array.from(p), step, 1000 + 0.1 * i) && step + 1 < n) step++; });
  out.suture = m.report();
}
process.stdout.write(JSON.stringify(out));
