/* Content boundary: JSON is data, with bounded resources and same-origin sources. */
(function (root) {
  "use strict";
  const MAX_BYTES = 2 * 1024 * 1024;
  const object = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const need = (ok, field) => { if (!ok) throw new Error("Contenido no válido: " + field); };
  const number = (v, min, max, field, integer = false) => need(typeof v === "number" && Number.isFinite(v) && v >= min && v <= max && (!integer || Number.isInteger(v)), field);
  const text = (v, field) => need(typeof v === "string" && v.length <= 4096, field);
  const array = (v, min, max, field) => need(Array.isArray(v) && v.length >= min && v.length <= max, field);
  function point(p) { array(p, 2, 2, "punto"); p.forEach((v) => number(v, -20, 20, "coordenada")); }
  function polygon(v, min = 3) { array(v, min, 1024, "puntos"); v.forEach(point); }
  function color(v) { array(v, 3, 3, "RGB"); v.forEach((n) => number(n, 0, 255, "RGB", true)); }
  function hsv(r) {
    need(object(r), "rango HSV");
    for (const k of ["lower", "upper"]) { array(r[k], 3, 3, k); r[k].forEach((n, i) => number(n, 0, i ? 255 : 179, "HSV", true)); }
    need(r.lower.every((n, i) => n <= r.upper[i]), "orden HSV");
  }
  function structure(s) {
    need(object(s), "estructura"); text(s.name, "nombre estructura"); text(s.kind, "tipo estructura"); polygon(s.pts, 1);
    number(s.width, 0.00001, 10, "ancho estructura");
    for (const k of ["critical", "target", "closed"]) need(typeof s[k] === "boolean", k);
    if (s.label_off !== undefined) point(s.label_off);
    if (s.label_t !== undefined) number(s.label_t, 0, 1, "posición etiqueta");
  }
  function mode(m, id) {
    need(object(m), "modo"); number(m.id, 1, 7, "id modo", true);
    if (id !== undefined) need(m.id === id, "id modo");
    for (const k of ["key", "name", "title"]) text(m[k], k);
    number(m.scale, 0.01, 10, "escala"); need(typeof m.collision === "boolean", "collision");
    array(m.steps, 0, 256, "pasos"); m.steps.forEach((s) => text(s, "paso"));
    array(m.legend, 0, 128, "leyenda"); m.legend.forEach((l) => { array(l, 2, 2, "leyenda"); if (Array.isArray(l[0])) color(l[0]); else text(l[0], "color leyenda"); text(l[1], "leyenda"); });
    if (m.anatomy !== undefined) { array(m.anatomy, 0, 256, "anatomía"); m.anatomy.forEach(structure); }
    if (m.anatomy_set !== undefined) text(m.anatomy_set, "conjunto anatómico");
    if (m.needle_points !== undefined) number(m.needle_points, 1, 128, "puntos aguja", true);
  }
  function compatible(v, base, path = "") {
    // Alternate data must retain the structure needed by the current bundle.
    if (path.endsWith(".legend")) return; // color may be a palette name or RGB
    if (Array.isArray(base)) {
      need(Array.isArray(v), path);
      if (path === "modes") v.forEach((m) => { const b = base.find((x) => x.id === m.id); need(!!b, "modo soportado"); compatible(m, b, "modo"); });
      else if (base.length && v.length) {
        const tuple = new Set(base.map((x) => Array.isArray(x) ? "array" : typeof x)).size > 1;
        if (tuple) { need(v.length === base.length, path); v.forEach((x, i) => compatible(x, base[i], path + "[]")); }
        else v.forEach((x) => compatible(x, base[0], path + "[]"));
      }
    } else if (object(base)) {
      need(object(v), path);
      for (const k of Object.keys(base).filter((k) => !k.startsWith("_"))) {
        need(Object.prototype.hasOwnProperty.call(v, k), path + "." + k);
        compatible(v[k], base[k], path ? path + "." + k : k);
      }
    } else need(typeof v === typeof base && (base !== null || v === null), path);
  }
  function validate(d, baseline = null) {
    let count = 0;
    function walk(v, depth) {
      need(++count <= 100000 && depth <= 24, "complejidad");
      if (typeof v === "number") number(v, -1e9, 1e9, "número finito");
      else if (typeof v === "string") text(v, "texto");
      else if (Array.isArray(v)) { array(v, 0, 4096, "lista"); v.forEach((x) => walk(x, depth + 1)); }
      else if (object(v)) {
        need(Object.keys(v).length <= 1024, "objeto");
        for (const [k, x] of Object.entries(v)) { need(!["__proto__", "constructor", "prototype"].includes(k), "clave reservada"); walk(x, depth + 1); }
      } else need(v === null || typeof v === "boolean", "tipo JSON");
    }
    walk(d, 0); need(object(d), "raíz"); text(d.version, "versión");
    for (const k of ["reference", "colors_rgb", "alerts", "optic", "overlay", "anatomy_sets", "dissection", "markers_default", "grasp", "tissue", "suture", "sim3d"]) need(object(d[k]), k);
    for (const k of ["width", "height"]) number(d.reference[k], 16, 8192, k, true);
    Object.values(d.colors_rgb).forEach(color);
    for (const k of ["grasa", "texto", "texto2", "objetivo", "peligro", "mano_izq", "mano_der"]) need(!!d.colors_rgb[k], k);
    number(d.overlay.alpha, 0, 1, "opacidad"); number(d.overlay.struct_alpha_factor, 0, 20, "opacidad estructuras");
    for (const k of ["warn_distance", "critical_distance", "collision_ratio"]) number(d.alerts[k], 0, 5, k);
    number(d.alerts.cooldown_s, 0, 3600, "cooldown"); need(d.alerts.critical_distance <= d.alerts.warn_distance, "distancias alerta");
    number(d.optic.bevel_step_deg, 0.01, 360, "paso bisel"); number(d.optic.bevel_offset, -10, 10, "bisel");
    array(d.modes, 1, 6, "modes"); const ids = new Set();
    for (const m of d.modes) { mode(m); need(m.id <= 6 && !ids.has(m.id), "IDs únicos 1–6"); ids.add(m.id); }
    need(ids.has(1) && ids.has(6), "modos de sutura y disección");
    for (const m of [...d.modes, d.sim3d.mode]) if (m && m.anatomy_set !== undefined) { const a = d.anatomy_sets[m.anatomy_set]; array(a, 1, 256, "conjunto anatómico"); a.forEach(structure); }
    for (const h of ["izquierda", "derecha"]) { hsv(d.markers_default[h]); text(d.markers_default[h].label, "mano"); text(d.markers_default[h].color, "color mano"); }
    const g = d.grasp;
    for (const k of ["open_threshold", "close_threshold", "max_jaw_distance", "second_blob_min_ratio", "critical_distance", "calib_close_frac", "calib_open_frac", "calib_min_span"]) number(g[k], 0, 10, k);
    need(g.close_threshold < g.open_threshold, "histéresis pinza");
    for (const k of ["banner_s", "close_debounce_s", "occlusion_hold_s"]) number(g[k], 0, 3600, k);
    const ds = d.dissection;
    number(ds.grid_px_per_unit, 1, 512, "resolución disección", true); polygon(ds.field); polygon(ds.target);
    const xs = ds.field.map((p) => p[0]), ys = ds.field.map((p) => p[1]);
    need((Math.max(...xs) - Math.min(...xs)) * ds.grid_px_per_unit <= 2048 && (Math.max(...ys) - Math.min(...ys)) * ds.grid_px_per_unit <= 2048, "tamaño máscara");
    for (const k of ["radius", "fat_opacity", "node_exposed_fraction", "label_visible_fraction"]) number(ds[k], 0, 1, k);
    need(["any", "open", "closed"].includes(ds.require_jaw), "pinza disección");
    const t = d.tissue; need(typeof t.enabled === "boolean", "tejido");
    number(t.spacing, 0.01, 2, "paso malla"); number(t.max_nodes, 4, 2000, "nodos", true); number(t.iterations, 1, 32, "iteraciones", true);
    for (const k of ["damping", "home_k", "stiffness"]) number(t[k], 0, 1, k);
    for (const k of ["grab_radius", "tear_traction", "warn_traction", "tear_clear_radius", "bleed_near_vessel", "bleed_s", "banner_s"]) number(t[k], 0, 100, k);
    const su = d.suture; need(object(su.colors), "colores hilo"); text(su.color, "hilo"); need(!!su.colors[su.color], "hilo seleccionado");
    Object.values(su.colors).forEach((r) => { hsv(r); color(r.bgr_demo); });
    for (const k of ["min_pixels", "arm_frames", "confirm_frames"]) number(su[k], 1, 4096, k, true);
    for (const k of ["tolerance", "spacing_tolerance", "centered_fraction", "sag_corridor", "sag_tight", "sag_loose", "sag_gap_factor"]) number(su[k], 0.000001, 10, k);
    number(su.sag_walk_step, 0.002, 10, "sag_walk_step");
    number(su.sag_percentile, 0, 100, "percentil"); need(typeof su.auto_advance === "boolean", "avance");
    const s = d.sim3d; mode(s.mode, 7); polygon(s.field, 2); array(s.grid, 3, 3, "malla 3D"); s.grid.forEach((n) => number(n, 2, 40, "malla 3D", true));
    need(s.grid.reduce((a, b) => a * b, 1) <= 12000, "volumen malla 3D"); number(s.iterations, 1, 32, "iteraciones 3D", true);
    polygon(s.manual_corners_default, 4); need(s.manual_corners_default.length === 4, "esquinas"); hsv(s.markers); polygon(s.markers.pad_rect, 2);
    array(s.quality_levels, 1, 8, "calidad");
    s.quality_levels.forEach((q) => { text(q.name, "calidad"); number(q.iterations, 1, 32, "iteraciones calidad", true); number(q.pixel_ratio, 0.1, 2, "resolución calidad"); number(q.sim_every, 1, 30, "intervalo simulación", true); });
    if (baseline) compatible(d, baseline);
    return d;
  }
  function safeDataUrl(value, location) {
    try {
      if (typeof value !== "string" || value.length > 2048 || !/^https?:$/.test(location.protocol)) return null;
      const u = new URL(value, location.href);
      return u.origin === location.origin && /^https?:$/.test(u.protocol) && !u.username && !u.password && /\.json$/i.test(u.pathname) ? u.href : null;
    } catch (_) { return null; }
  }
  async function readJson(response) {
    need(response.ok, "respuesta HTTP");
    const length = Number(response.headers && response.headers.get("content-length"));
    need(!Number.isFinite(length) || length <= MAX_BYTES, "tamaño JSON");
    let textValue;
    if (response.body && response.body.getReader) {
      const reader = response.body.getReader(), decoder = new TextDecoder(); let bytes = 0; textValue = "";
      try {
        for (;;) { const part = await reader.read(); if (part.done) break; bytes += part.value.byteLength; need(bytes <= MAX_BYTES, "tamaño JSON"); textValue += decoder.decode(part.value, { stream: true }); }
        textValue += decoder.decode();
      } catch (e) { await reader.cancel(); throw e; }
      finally { reader.releaseLock(); }
    } else { textValue = await response.text(); need(new TextEncoder().encode(textValue).length <= MAX_BYTES, "tamaño JSON"); }
    return JSON.parse(textValue);
  }
  async function loadData(embedded, location, fetcher) {
    validate(embedded);
    const q = new URLSearchParams(location.search);
    if (q.has("embedded") || !fetcher || !/^https?:$/.test(location.protocol)) return { data: embedded, source: "embedded" };
    const url = safeDataUrl(q.get("data") || "../shared/endotrainer_data.json", location);
    if (!url) return { data: embedded, source: "embedded", notice: "Fuente de datos no admitida; se usa contenido embebido." };
    const controller = new AbortController(); let timer;
    try {
      const timeout = new Promise((_, reject) => { timer = setTimeout(() => { controller.abort(); reject(new Error("tiempo agotado")); }, 1500); });
      const request = (async () => {
        const r = await fetcher(url, { cache: "no-store", mode: "same-origin", credentials: "same-origin", redirect: "error", signal: controller.signal });
        need(!r.url || safeDataUrl(r.url, location) === url, "redirección");
        return validate(await readJson(r), embedded);
      })();
      const data = await Promise.race([request, timeout]);
      return { data, source: "same-origin" };
    } catch (_) { return { data: embedded, source: "embedded", notice: "Datos locales no disponibles o no válidos; se usa contenido embebido." }; }
    finally { clearTimeout(timer); }
  }
  const api = { validate, safeDataUrl, readJson, loadData, MAX_BYTES };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.EndoContent = api;
})(typeof window !== "undefined" ? window : globalThis);
