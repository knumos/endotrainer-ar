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
process.stdout.write(JSON.stringify(out));
