/* Endotrainer AR - render 3D (three.js, vendorizado) del cuerpo blando + anatomia fija, con la camara puesta por la pose del pad. */
window.EndoView3D = function (DATA, sim) {
  "use strict";
  const THREE = window.THREE, S = window.EndoSim3D, cfg = DATA.sim3d, PAL = DATA.colors_rgb;
  const col = (k) => new THREE.Color(...(PAL[k] || [200, 200, 200]).map((v) => v / 255));
  const colHecho = col("hecho"), colObj = col("objetivo");   // 1.3.37: una vez, no un new Color por ganglio y frame
  const canvas = document.createElement("canvas"); canvas.width = 1280; canvas.height = 720;
  let renderer = null, err = null;
  try { renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, preserveDrawingBuffer: true, powerPreference: "high-performance" }); renderer.setClearColor(0x000000, 0); }
  catch (e) { err = String(e); }
  const scene = new THREE.Scene(), cam = new THREE.Camera(); cam.matrixAutoUpdate = false;
  scene.add(new THREE.AmbientLight(0xffffff, 0.35)); const sun = new THREE.DirectionalLight(0xffffff, 1.0); scene.add(sun);
  const P = (x, y, z) => new THREE.Vector3(x, y, -z);   // pad (x der, y abajo, z arriba) -> mundo OpenCV (z hacia dentro del pad)
  // grasa: malla de superficie de los tetraedros activos, color por desplazamiento
  // Como maximo 4 caras x 3 indices por tet, incluso tras diseccion.
  const pos = new Float32Array(3 * sim.N), colr = new Float32Array(3 * sim.N), idxBuf = new Uint32Array(12 * sim.M);
  const idxAttr = new THREE.BufferAttribute(idxBuf, 1);
  const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.BufferAttribute(pos, 3)); geo.setAttribute("color", new THREE.BufferAttribute(colr, 3)); geo.setIndex(idxAttr);
  const fatMat = new THREE.MeshLambertMaterial({ vertexColors: true, transparent: true, opacity: cfg.fat_opacity, side: THREE.DoubleSide, depthWrite: true });
  const fat = new THREE.Mesh(geo, fatMat); fat.renderOrder = 2; scene.add(fat);
  let topo = -1;
  // estructuras fijas bajo la grasa (tubos sobre el pad)
  const kindCol = cfg.colors, FC = cfg.colors.grasa.map((v) => v / 255);
  for (const s of sim.vessels) {
    const r = s.width / 2, curve = new THREE.CatmullRomCurve3(s.pts.map(([x, y]) => P(x, y, r * 0.9)));
    const m = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, r, 8, false), new THREE.MeshLambertMaterial({ color: new THREE.Color(...(kindCol[s.kind] || [220, 220, 220]).map((v) => v / 255)) }));
    m.renderOrder = 1; scene.add(m);
  }
  const pad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0x7a2a22, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
  const [[fx0, fy0], [fx1, fy1]] = cfg.field; pad.scale.set(fx1 - fx0, fy1 - fy0, 1); pad.position.copy(P((fx0 + fx1) / 2, (fy0 + fy1) / 2, 0.001)); scene.add(pad);
  const nodeMeshes = sim.nodes.map((n) => { const m = new THREE.Mesh(new THREE.SphereGeometry(n.width * 0.8, 16, 12), new THREE.MeshLambertMaterial({ color: col("objetivo") })); m.renderOrder = 1; scene.add(m); return m; });
  const bleedGeo = new THREE.CircleGeometry(1, 24), bleedMat = new THREE.MeshBasicMaterial({ color: 0xe00000, transparent: true, opacity: 0.9, depthTest: false }), bleeds = [];
  const tipMeshes = {};
  function tipMesh(h) { if (!tipMeshes[h]) { const g = new THREE.Group(); const sh = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.5, 8), new THREE.MeshLambertMaterial({ color: 0xbbbbbb }));
    sh.rotation.x = Math.PI / 2; sh.position.z = -0.25; g.add(sh); g.jaw = new THREE.Mesh(new THREE.SphereGeometry(0.025, 12, 8), new THREE.MeshLambertMaterial({ color: 0x00ffff })); g.add(g.jaw); scene.add(g); tipMeshes[h] = g; } return tipMeshes[h]; }
  /** pose: {R,t,f}; size [W,H]; pr = pixel ratio; tips {mano: [x,y,estado]} en coords del pad */
  function render(pose, W, H, pr, tips, now) {
    if (!renderer) return null;
    const w = Math.max(64, Math.round(W * pr)), h = Math.max(36, Math.round(H * pr));
    if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false);
    const n = 0.05, fz = 50, f = pose.f, R = pose.R, t = pose.t;
    cam.projectionMatrix.set(2 * f / W, 0, 0, 0, 0, 2 * f / H, 0, 0, 0, 0, -(fz + n) / (fz - n), -2 * fz * n / (fz - n), 0, 0, -1, 0);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    const V = new THREE.Matrix4().set(R[0], R[1], R[2], t[0], -R[3], -R[4], -R[5], -t[1], -R[6], -R[7], -R[8], -t[2], 0, 0, 0, 1);   // OpenCV -> GL
    cam.matrix.copy(V).invert(); cam.matrixWorld.copy(cam.matrix); cam.matrixWorldInverse.copy(V);
    sun.position.set(cam.matrix.elements[12] - 1.5, cam.matrix.elements[13] - 1.5, cam.matrix.elements[14]); sun.target.position.set(0, 0, 0);
    const X = sim.x;
    for (let i = 0; i < sim.N; i++) { pos[3 * i] = X[3 * i]; pos[3 * i + 1] = X[3 * i + 1]; pos[3 * i + 2] = -X[3 * i + 2];
      const d = Math.min(1, Math.hypot(X[3 * i] - sim.rest[3 * i], X[3 * i + 1] - sim.rest[3 * i + 1], X[3 * i + 2] - sim.rest[3 * i + 2]) / cfg.tear_threshold);
      colr[3 * i] = FC[0]; colr[3 * i + 1] = FC[1] * (1 - 0.7 * d); colr[3 * i + 2] = FC[2] * (1 - 0.8 * d); }
    geo.attributes.position.needsUpdate = true; geo.attributes.color.needsUpdate = true;
    if (topo !== sim.topoVersion) { const surf = sim.surface(); idxBuf.set(surf); idxBuf.fill(0, surf.length); idxAttr.needsUpdate = true; geo.setDrawRange(0, surf.length); topo = sim.topoVersion; }
    geo.computeVertexNormals();
    sim.nodes.forEach((nd, i) => { const p = sim.nodePos(i), e = sim.exposure(i); nodeMeshes[i].position.copy(P(...p)); nodeMeshes[i].material.color.copy(e >= cfg.node_exposed_fraction ? colHecho : colObj); });
    while (bleeds.length < sim.bleeds.length) { const m = new THREE.Mesh(bleedGeo, bleedMat); m.renderOrder = 3; scene.add(m); bleeds.push(m); }
    while (bleeds.length > sim.bleeds.length) scene.remove(bleeds.pop());
    for (let i = 0; i < sim.bleeds.length; i++) { const m = bleeds[i], b = sim.bleeds[i], s = cfg.bleed_radius * Math.min(1, 0.3 + (now - b.t) / cfg.bleed_grow_s); m.position.copy(P(b.x, b.y, 0.02)); m.scale.set(s, s, 1); }
    for (const [h, g] of Object.entries(tipMeshes)) g.visible = false;
    for (const [h, tp] of Object.entries(tips)) { if (!tp) continue; const g = tipMesh(h), gr = sim.grabbed[h];
      const z = gr ? cfg.lift * Math.min(1, (now - gr.t) / cfg.lift_time) + Math.max(...gr.off.map((o) => o[2])) : sim.thick(tp[0], tp[1]) + 0.03;
      g.visible = true; g.position.copy(P(tp[0], tp[1], z)); g.jaw.material.color.set(tp[2] === S.CLOSED ? 0xff3030 : 0x00ffff); }
    renderer.render(scene, cam);
    return canvas;
  }
  return { render, canvas, error: () => err, available: () => !!renderer, info: () => renderer ? renderer.info.render : null };
};
