/* Capturas headless de web/index.html en modo demo (cada modo + demos de alerta/choque/bisel/diseccion).
   Uso: NODE_PATH=<dir con playwright-core>/node_modules node tools/web_screens.js OUTDIR [CHROME_PATH] */
const { chromium } = require("playwright-core");
const { chromiumOptions } = require("./chromium_options.js");
const fs = require("fs"), path = require("path");
const out = process.argv[2] || "out/web"; const exe = process.argv[3] || "/usr/bin/google-chrome";
fs.mkdirSync(out, { recursive: true });
(async () => {
  const browser = await chromium.launch(chromiumOptions(exe, ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]));
  const url = "file://" + path.resolve(__dirname, "..", "web", "index.html");
  const page = await browser.newPage({ viewport: { width: 1180, height: 820 }, deviceScaleFactor: 1, hasTouch: true });
  const errors = []; page.on("pageerror", (e) => errors.push(String(e))); page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  const fresh = async () => { await page.goto(url + "?test=1"); await page.waitForFunction(() => window.endo); };
  const saveCanvas = async (name) => {
    const b64 = await page.evaluate(() => document.getElementById("view").toDataURL("image/png").split(",")[1]);
    fs.writeFileSync(path.join(out, name + ".png"), Buffer.from(b64, "base64")); console.log("OK", name);
  };
  await fresh();
  for (let m = 0; m <= 6; m++) { await page.evaluate((m) => { endo.setMode(m); endo.setDemoTipsNorm({}); endo.renderAt(1000, 2); }, m); await saveCanvas("web_mode_" + m); }
  await page.evaluate(() => { endo.setMode(1); endo.state.steps[1] = 3; endo.renderAt(1000); }); await saveCanvas("web_mode_1_step4");
  // alerta modo 2 (mismas posiciones que la demo de Python)
  await fresh();
  const r2 = await page.evaluate(() => { endo.setMode(2); const A = endo.anatomy[2]; const ure = A.find((s) => s.name.startsWith("Uréter")), obt = A.find((s) => s.name.startsWith("N. obturador"));
    endo.setDemoTipsNorm({ izquierda: ure.pts[2], derecha: [obt.pts[1][0] + 0.09, obt.pts[1][1]] }); endo.renderAt(1000, 6); return [endo.state.alerts.invasions, endo.state.alerts.levels]; });
  console.log("mode2", JSON.stringify(r2)); await saveCanvas("web_demo_mode2_alert");
  await fresh();
  const r5 = await page.evaluate(() => { endo.setMode(5); endo.setDemoTipsNorm({ izquierda: [0.2, 0.2], derecha: [0.27, 0.22] }); endo.renderAt(1000, 6); return endo.state.alerts.collisions; });
  console.log("mode5 collisions", r5); await saveCanvas("web_demo_mode5_collision");
  for (const lock of [false, true]) { await fresh(); await page.evaluate((lock) => { endo.setMode(4); endo.set("bevel", 45); endo.set("lock", lock); endo.setDemoTipsNorm({}); endo.renderAt(1000); }, lock); await saveCanvas("web_demo_mode4_bevel45_" + (lock ? "lock" : "free")); }
  await fresh();
  const r6 = await page.evaluate(() => { endo.setMode(6); const T = endo.transform(); let now = 1000; const path = [];
    for (let row = 0; row < 7; row++) { const y = -0.38 + row * 0.76 / 6; let xs = Array.from({ length: 14 }, (_, i) => -0.15 + i * 0.65 / 13); if (row % 2) xs.reverse(); xs.forEach((x) => path.push([x, y])); }
    for (const p of path.slice(0, Math.trunc(path.length * 0.7))) { endo.setDemoTipsNorm({ izquierda: [p[0], p[1], 0.12], derecha: [0.75, 0.6, 0.12] }); endo.renderAt(now); now += 0.25; }
    const nerve = endo.anatomy[6].find((s) => s.name.startsWith("N. obturador")); endo.setDemoTipsNorm({ izquierda: [...nerve.pts[1], 0.12], derecha: [0.75, 0.6, 0.12] }); endo.renderAt(now, 6);
    return endo.report(now + 0.2).diseccion; });
  console.log("mode6", JSON.stringify(r6)); await saveCanvas("web_demo_mode6_dissection");
  // pagina completa (UI tactil) en iPad horizontal y vertical
  await page.evaluate(() => { endo.setMode(2); endo.renderAt(1000, 3); });
  for (const closed of [false, true]) { await fresh(); const r = await page.evaluate((closed) => { endo.setMode(2);
      const ure = endo.anatomy[2].find((s) => s.name.startsWith("Uréter")); const p = ure.pts[3];
      let now = 1000; for (let k = 0; k < 4; k++) { endo.setDemoTipsNorm({ izquierda: [p[0], p[1] + 0.004, 0.12], derecha: [0.75, 0.6, 0.12] }); endo.renderAt(now); now += 0.1; }
      if (closed) for (let k = 0; k < 4; k++) { endo.setDemoTipsNorm({ izquierda: [p[0], p[1] + 0.004, 0], derecha: [0.75, 0.6, 0.12] }); endo.renderAt(now); now += 0.1; }
      return [endo.grasp.state, endo.grasp.critical]; }, closed); console.log("jaws", closed, JSON.stringify(r)); await saveCanvas(closed ? "web_demo_jaws_closed_critical" : "web_demo_jaws_open"); }
  await fresh();
  const tsum = { frames: [] };
  for (const [ph, x, y, closed, n] of await page.evaluate(() => endo.data.tissue.demo_script)) {
    const r = await page.evaluate(([ph, x, y, closed, n]) => { endo.setMode(6); const fr = [];
      window._tnow = window._tnow || 1000;
      for (let k = 0; k < n; k++) { endo.setDemoTipsNorm({ izquierda: [x, y, closed ? 0 : 0.12], derecha: [0.75, 0.6, 0.12] }); const t = performance.now(); endo.renderAt(window._tnow); fr.push(performance.now() - t); window._tnow += 0.05; }
      return fr; }, [ph, x, y, closed, n]);
    tsum.frames.push(...r);
    if (["agarre", "traccion", "suelta", "desgarro"].includes(ph)) await saveCanvas("web_demo_tissue_" + ph);
  }
  const trep = await page.evaluate(() => [endo.tissue.report(), endo.tissueFrameMs.slice(), (endo.tissue.deformMs||[]).reduce((s,v)=>s+v,0)/Math.max(1,(endo.tissue.deformMs||[]).length)]);
  const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  console.log("tissue", JSON.stringify({ agarres: trep[0].agarres_grasa, desgarros: trep[0].desgarros, traccion_max: trep[0].traccion_max,
    frame_ms_medio: +avg(tsum.frames).toFixed(1), frame_ms_max: +Math.max(...tsum.frames).toFixed(1), sim_ms_medio: +avg(trep[1]).toFixed(2), deform_ms_ult: trep[2] && +trep[2].toFixed(1) }));
  await fresh();
  const srep = await page.evaluate(() => { endo.setMode(1); const d = endo.data.suture.demo, n = endo.suture.n; let now = 1000; const fr = [];
    endo.setDemoTipsNorm({ izquierda: [-0.9, 0.6, 0.12], derecha: [0.9, 0.6, 0.12] });
    for (let k = 0; k < n; k++) for (const [kk, nf] of [[k - 1, d.approach_frames], [k, d.pass_frames]]) {
      endo.setDemoThreadNorm(EndoCore.sutureDemoThread(endo.suture.planned, kk, d));
      for (let f = 0; f < nf; f++) { const t = performance.now(); endo.renderAt(now); fr.push(performance.now() - t); now += 0.1; }
      if (k === 3 && kk === k) window._mid = true;
    }
    const r = endo.suture.report(); return { hechos: r.puntos_hechos, tension: r.tension, cv: r.espaciado_cv, frame_ms: +(fr.reduce((a, b) => a + b, 0) / fr.length).toFixed(1) }; });
  console.log("suture", JSON.stringify(srep)); await saveCanvas("web_demo_suture_done");
  await page.screenshot({ path: path.join(out, "web_ui_ipad_landscape.png") });
  await page.setViewportSize({ width: 820, height: 1180 }); await page.waitForTimeout(100);
  await page.screenshot({ path: path.join(out, "web_ui_ipad_portrait.png") });
  // camara falsa de Chrome por getUserMedia (en http://localhost seria igual; file:// en Chrome headless lo permite)
  await page.setViewportSize({ width: 1180, height: 820 });
  await page.goto(url + "?mode=3"); await page.waitForTimeout(2500);
  const cam = await page.evaluate(() => [endo.state.demo, endo.state.camStatus, endo.size(), [...document.getElementById("camsel").options].map((o) => o.text)]);
  console.log("camera", JSON.stringify(cam)); await saveCanvas("web_fake_camera");
  console.log("errors", JSON.stringify(errors));
  await browser.close();
})();
