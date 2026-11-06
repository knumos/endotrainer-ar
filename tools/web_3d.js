/* Secuencia demo del modo 7 (Disección 3D) + tiempos en Chrome headless (WebGL SwiftShader), con y sin estrangulado de CPU.
   Uso: NODE_PATH=<dir con playwright-core>/node_modules node tools/web_3d.js OUTDIR [CHROME_PATH] */
const { chromium } = require("playwright-core");
const { chromiumOptions } = require("./chromium_options.js");
const fs = require("fs"), path = require("path");
const out = process.argv[2] || "out/web3d", exe = process.argv[3] || "/usr/bin/google-chrome";
fs.mkdirSync(out, { recursive: true });
(async () => {
  const browser = await chromium.launch(chromiumOptions(exe, ["--use-angle=swiftshader", "--ignore-gpu-blocklist"]));
  const page = await browser.newPage({ viewport: { width: 1180, height: 820 }, deviceScaleFactor: 1 });
  const errors = []; page.on("pageerror", (e) => errors.push(String(e)));
  const url = "file://" + path.resolve(__dirname, "..", "web", "index.html") + "?test=1";
  await page.goto(url); await page.waitForFunction(() => window.endo);
  const save = async (name) => { const b64 = await page.evaluate(() => document.getElementById("view").toDataURL("image/png").split(",")[1]); fs.writeFileSync(path.join(out, name + ".png"), Buffer.from(b64, "base64")); };
  const res = {};
  res.seq = await page.evaluate(() => {
    endo.setMode(7); endo.ensure3d(); endo.state.forceQuality = 0; endo.tracker().smoothing = 0; let now = 1000; const O = 0.12, CL = 0;
    const run = (tips, n) => { for (let i = 0; i < n; i++) { endo.setDemoTipsNorm(typeof tips === "function" ? tips(i) : tips); endo.renderAt(now); now += 0.04; } };
    const R = endo.derecha = [0.85, 0.55, O];
    run({ izquierda: [-0.9, 0.6, O], derecha: R }, 6); window._s = [JSON.parse(JSON.stringify(endo.sim3d().report()))];
    return "ok"; });
  await save("web3d_1_inicio");
  // posiciones en coords del pad (las de la anatomia) -> pantalla a traves del registro actual
  res.trac = await page.evaluate(() => { const s = endo.sim3d(); let now = 1000.3; const R = [0.85, 0.55, 0.12];
    const at = (x, y, o) => [...endo.padToNorm(x, y), o];
    const run = (f, n) => { for (let i = 0; i < n; i++) { endo.setDemoTipsNorm(f(i)); endo.renderAt(now); now += 0.04; } };
    run(() => ({ izquierda: at(0.15, 0.4, 0.12), derecha: R }), 1);
    run(() => ({ izquierda: at(0.15, 0.4, 0), derecha: R }), 12);
    run((i) => ({ izquierda: at(0.15 + 0.006 * i, 0.4 + 0.004 * i, 0), derecha: R }), 14);
    window._now = now; return { traccion: s.traction, agarres: s.grasps, desgarros: s.tears.length }; });
  await save("web3d_2_traccion");
  res.tear = await page.evaluate(() => { const s = endo.sim3d(); let now = window._now; const R = [0.85, 0.55, 0.12], at = (x, y, o) => [...endo.padToNorm(x, y), o];
    for (let i = 0; i < 40 && !s.tears.length; i++) { endo.setDemoTipsNorm({ izquierda: at(0.234 + 0.01 * i, 0.456 + 0.006 * i, 0), derecha: R }); endo.renderAt(now); now += 0.04; }
    for (let i = 0; i < 20; i++) { endo.setDemoTipsNorm({ izquierda: at(0.6, 0.65, 0.12), derecha: R }); endo.renderAt(now); now += 0.04; }
    window._now = now; return s.tears; });
  await save("web3d_3_desgarro");
  res.clear = await page.evaluate(() => { const s = endo.sim3d(); let now = window._now; const L = [-0.9, 0.65, 0.12], at = (x, y, o) => [...endo.padToNorm(x, y), o];
    for (let i = 0; i < 300; i++) { const a = i * 0.25, r = 0.02 + 0.1 * ((i % 75) / 75);
      endo.setDemoTipsNorm({ izquierda: L, derecha: at(0.3 + r * Math.cos(a), -0.05 + r * Math.sin(a), 0.12) }); endo.renderAt(now); now += 0.04; }
    window._now = now; const r = s.report(); return { despejada: r.zona_objetivo_despejada_pct, ganglios: r.exposicion_por_ganglio, retirados: r.tetraedros_retirados }; });
  await save("web3d_4_limpieza");
  res.report = await page.evaluate(() => { const r = endo.report(); return r.diseccion_3d; });
  // bisel + horizonte fijo (las marcas siguen el video contra-rotado)
  res.bevel = await page.evaluate(() => { endo.set("bevel", 15); endo.set("lock", true); endo.renderAt(window._now, 20); return endo.state.reg.src; });
  await save("web3d_5_bisel15_lock");
  res.manual = await page.evaluate(() => { endo.set("bevel", 0); endo.set("lock", false); endo.set("demoMarkers", false); endo.renderAt(window._now + 1, 20); return endo.state.reg.src; });
  await save("web3d_6_manual");
  // tiempos: barrido con agarre/limpieza continuos
  const cdp = await page.context().newCDPSession(page);
  res.perf = {};
  res.desglose_x1 = await page.evaluate(() => { const Tm = (f) => { let now = 100; const a = []; for (let i = 0; i < 60; i++) { const t = performance.now(); f(now); a.push(performance.now() - t); now += 0.04; } return +(a.slice(20).reduce((x, y) => x + y) / 40).toFixed(1); };
    endo.setDemoTipsNorm({ izquierda: [0, 0.2, 0.12], derecha: [0.4, -0.1, 0.12] }); const r = {};
    r.modo6_2d = (endo.setMode(6), Tm((n) => endo.renderAt(n))); endo.setMode(7); r.modo7 = Tm((n) => endo.renderAt(n));
    endo.state.tracking = false; endo.state.reg.useMarkers = false; r.modo7_sin_lectura_de_pixeles = Tm((n) => endo.renderAt(n)); endo.state.tracking = true; endo.state.reg.useMarkers = true; return r; });
  for (const rate of (process.env.QUICK ? [] : [1, 4, 6])) {
    await cdp.send("Emulation.setCPUThrottlingRate", { rate });
    for (const fq of [0, null]) {
      res.perf[`cpu_x${rate}_` + (fq === null ? "adaptativa" : "alta")] = await page.evaluate((fq) => {
        endo.resetCounters(); endo.set("demoMarkers", true); endo.state.forceQuality = fq; if (fq === null) { endo.quality.level = 0; endo.quality.hist = []; }
        let now = 5000; const fr = [], sim = [], ren = [];
        for (let i = 0; i < 150; i++) { const a = i * 0.08; endo.setDemoTipsNorm({ izquierda: [0.1 * Math.cos(a), 0.25 + 0.05 * Math.sin(a), (i % 50) < 30 ? 0 : 0.12], derecha: [0.35 + 0.1 * Math.cos(a * 1.3), -0.05, 0.12] });
          const t = performance.now(); endo.renderAt(now); fr.push(performance.now() - t); sim.push(endo.perf3.sim.at(-1)); ren.push(endo.perf3.render.at(-1)); now += 0.033; }
        const m = (a) => +(a.slice(30).reduce((x, y) => x + y, 0) / (a.length - 30)).toFixed(1), p95 = (a) => +a.slice(30).sort((x, y) => x - y)[Math.floor(0.95 * (a.length - 30))].toFixed(1);
        return { frame_ms: m(fr), frame_p95: p95(fr), sim_ms: m(sim), render3d_ms: m(ren), nivel_final: endo.state.q3.name };
      }, fq);
    }
  }
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 1 });
  res.errors = errors;
  console.log(JSON.stringify(res, null, 1));
  fs.writeFileSync(path.join(out, "web3d_result.json"), JSON.stringify(res, null, 1));
  await browser.close();
})();
