/* Schema/source regressions use only inert content; no network or browser. */
const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const C = require("../../web/src/content.js");
const { chromiumOptions } = require("../../tools/chromium_options.js");
const root = path.resolve(__dirname, "../..");
const real = JSON.parse(fs.readFileSync(path.join(root, "shared/endotrainer_data.json"), "utf8"));
const clone = () => JSON.parse(JSON.stringify(real));
const location = new URL("https://lab.example/web/index.html");
const response = (d, url = "") => ({ ok: true, url, headers: { get: () => null }, text: async () => JSON.stringify(d) });

test("real embedded and same-origin datasets retain every mode and station", async () => {
  assert.equal(C.validate(real), real);
  const remote = clone(); remote.modes[1].name = 'Estación <docente> & práctica';
  const result = await C.loadData(real, location, async (url, options) => {
    assert.equal(url, "https://lab.example/shared/endotrainer_data.json");
    assert.equal(options.mode, "same-origin"); assert.equal(options.redirect, "error");
    return response(remote, url);
  });
  assert.equal(result.source, "same-origin"); assert.deepEqual(result.data, remote);
});

test("reject absent modes, wrong types, duplicate IDs and unsupported IDs", () => {
  for (const edit of [
    (d) => { delete d.modes; }, (d) => { d.modes = {}; },
    (d) => { d.modes[1].id = 1; }, (d) => { d.modes[0].id = 8; },
    (d) => { d.modes[0].steps = [42]; }, (d) => { d.markers_default.izquierda.lower = [180, 0, 0]; },
    (d) => { d.overlay.alpha = 2; }, (d) => { d.alerts.warn_distance = -1; },
    (d) => { d.sim3d.grid = [40, 40, 40]; }, (d) => { d.tissue.iterations = 1000; },
    (d) => { d.tissue.max_nodes = 100000; }, (d) => { d.colors_rgb.texto = [0, 256, 0]; },
    (d) => { d.dissection.grid_px_per_unit = 10000; }, (d) => { d.optic.bevel_step_deg = NaN; },
  ]) { const d = clone(); edit(d); assert.throws(() => C.validate(d)); }
});

test("reject excessive text, array sizes, depth and missing baseline fields", () => {
  const d = clone(); d.modes[0].name = "a".repeat(4097); assert.throws(() => C.validate(d));
  const a = clone(); a.extra = new Array(4097).fill(0); assert.throws(() => C.validate(a));
  const b = clone(); b.extra = {}; let p = b.extra; for (let i = 0; i < 25; i++) p = p.next = {};
  assert.throws(() => C.validate(b));
  const e = clone(); delete e.sim3d.budget_ms; assert.throws(() => C.validate(e, real));
});

test("only same-origin HTTP(S) JSON URLs can be fetched", async () => {
  assert.equal(C.safeDataUrl("../shared/endotrainer_data.json", location), "https://lab.example/shared/endotrainer_data.json");
  for (const u of ["https://other.example/content.json", "file:///tmp/content.json", "data:text/plain,notes", "/notes.txt", "https://reader@lab.example/content.json"]) assert.equal(C.safeDataUrl(u, location), null);
  const fetcher = () => { throw new Error("must not fetch"); };
  const external = new URL("https://lab.example/web/?data=https://other.example/content.json");
  const a = await C.loadData(real, external, fetcher); assert.equal(a.data, real); assert.ok(a.notice);
  const b = await C.loadData(real, new URL("https://lab.example/web/?embedded"), fetcher); assert.equal(b.data, real);
  const c = await C.loadData(real, new URL("file:///tmp/web/index.html"), fetcher); assert.equal(c.data, real);
});

test("invalid alternate data or redirects fall back to validated embedded content", async () => {
  for (const r of [response({ modes: [] }), response(real, "https://other.example/data.json"), { ok: false }]) {
    const x = await C.loadData(real, location, async () => r); assert.equal(x.data, real); assert.ok(x.notice);
  }
  await assert.rejects(C.loadData({ modes: [] }, location, async () => response(real)));
});

test("bound JSON responses by declared and actual byte size", async () => {
  await assert.rejects(C.readJson({ ok: true, headers: { get: () => String(C.MAX_BYTES + 1) } }));
  let cancelled = false, released = false;
  const reader = { read: async () => ({ done: false, value: new Uint8Array(C.MAX_BYTES + 1) }), cancel: async () => { cancelled = true; }, releaseLock: () => { released = true; } };
  await assert.rejects(C.readJson({ ok: true, headers: { get: () => null }, body: { getReader: () => reader } }));
  assert.ok(cancelled && released);
  assert.deepEqual(await C.readJson(response(real)), clone());
});

test("Chromium sandbox and unsafe renderer exceptions are separate opt-ins", () => {
  const defaults = chromiumOptions("chromium", ["--use-angle=swiftshader"], {});
  assert.equal(defaults.chromiumSandbox, true); assert.ok(!defaults.args.includes("--no-sandbox"));
  assert.ok(!defaults.args.includes("--enable-unsafe-swiftshader"));
  const explicit = chromiumOptions("chromium", [], { ENDOTRAINER_CHROMIUM_NO_SANDBOX: "1" });
  assert.equal(explicit.chromiumSandbox, false); assert.ok(explicit.args.includes("--no-sandbox"));
  assert.ok(!explicit.args.includes("--enable-unsafe-swiftshader"));
  const soft = chromiumOptions("chromium", [], { ENDOTRAINER_ALLOW_UNSAFE_SWIFTSHADER: "1" });
  assert.equal(soft.chromiumSandbox, true); assert.ok(soft.args.includes("--enable-unsafe-swiftshader"));
});
