"""Reproduce una grabacion cruda (sessions/video/AAAAMMDD_HHMMSS.avi + .jsonl) con el simulador 3D COMPLETO (hoja ArUco,
tracker, calibracion por mano, profundidad, alineacion y logica del drill) y cuenta lo que hizo el ejercicio.

uso:
  python tools/replay_sim.py sessions/video/20261213_130354_1.avi --drill drill_transferencia \
         [--config config.yaml] [--calib calibracion_pinzas.json] [--set entrenamiento.x=y ...] [--out res.json] [--trace t.jsonl]

- Sin ventana ni render 3D (el renderer se sustituye por la imagen de camara): solo vision + drill. Un proceso a la vez (taichi).
- Eventos: agarres, transferencias, colocadas, errores (con motivo: soltada / perdida de vista / mano equivocada...) y, en cada
  cierre de la pinza receptora, la distancia de su punta a la ficha que lleva la otra (por que no hubo transferencia).
No graba ni modifica nada (salvo --out / --trace)."""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HANDS = ("izquierda", "derecha")


def load_jsonl(path):
    out = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("i") is not None:
                    out[int(r["i"])] = r
    return out


def build_sim(drill, local_cfg, calib_path=None, w=1280, h=720, preset="baja"):
    from endotrainer.sim3d import app3d
    from endotrainer.tracking.color_marker import DEFAULT_MARKERS
    sim = app3d.Sim3D(w, h, preset, "cpu", local_cfg, None, procedure=drill, verbose=False)
    t = local_cfg.get("tracking", {})
    markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
    t2, g_, _ = app3d.live_jaw_defaults(t, local_cfg.get("grasp"))
    sim.setup_tracking(markers, t2, g_)
    _al = sim.cal_cfg.get("alineacion") if isinstance(sim.cal_cfg.get("alineacion"), dict) else {}
    sim.cal_cfg_align(_al.get("por_mano"))
    if calib_path:
        sim.cal_load(calib_path, set((g_ or {}).get("por_mano") or {}))
    sim.mouse["enabled"] = False
    sim.renderer.render = lambda raw, *a, **k: raw.copy()     # sin render 3D: solo vision + drill
    return sim


def _snap(sim, raw, now, out_dir):
    """Imagen de camara (sin espejo ni optica) con fichas/dianas del drill y las puntas (px del tracker y pos 3D) proyectadas."""
    import cv2
    import numpy as np
    rt = sim.__dict__.get("_pose_rt"); d = sim.tissue.drill
    if rt is None or rt[0] is None:
        return
    R, tv = rt; K = np.asarray(sim.K, float)

    def pr(P):
        C = np.asarray(P, float).reshape(-1, 3) @ np.asarray(R, float).T + np.ravel(tv)[None]
        return [(int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])) for c in C]
    for g in getattr(d, "goals", []):
        cv2.circle(raw, pr(d.p3(g))[0], 10, (0, 220, 255), 2)
    for o in getattr(d, "obj", []):
        cv2.circle(raw, pr(d.p3(o["xy"], o["dz"]))[0], 7, (0, 120, 255) if o["state"] != "llevada" else (255, 0, 255), -1)
    for h, tl in (getattr(sim, "_last_tools", None) or {}).items():
        if tl.get("pos") is not None:
            cv2.drawMarker(raw, pr(tl["pos"])[0], (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f"snap_{now:06.2f}.png"), raw)


def replay(avi, drill, local_cfg, calib_path=None, trace_path=None, max_frames=None, snaps=(), snap_dir="."):
    import cv2
    import numpy as np
    rec = load_jsonl(os.path.splitext(avi)[0] + ".jsonl")
    cap = cv2.VideoCapture(avi)
    if not cap.isOpened():
        raise SystemExit(f"no se puede abrir {avi}")
    w, h = int(cap.get(3)), int(cap.get(4)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sim = build_sim(drill, local_cfg, calib_path, w, h)
    d = sim.tissue.drill
    ev = []; cur = {"now": 0.0}
    orig_err = d._error

    def _err(kind, now, text):
        ev.append({"t": round(now, 2), "tipo": "error", "kind": kind, "texto": text}); orig_err(kind, now, text)
    d._error = _err
    if hasattr(d, "_on_transfer"):
        orig_tr = d._on_transfer

        def _tr(o, src, dst, now):
            ev.append({"t": round(now, 2), "tipo": "transferencia", "de": src, "a": dst}); orig_tr(o, src, dst, now)
        d._on_transfer = _tr
    orig_upd = d._update
    prev_jaw = {}; cierres = []; trace = []

    def _upd(now, tools):
        before = [(o["state"], o["by"]) for o in d.obj] if hasattr(d, "obj") else []
        for hnd, tl in tools.items():                       # cierre nuevo: distancia a fichas libres / llevadas por la otra
            jaw = tl.get("jaw")
            if jaw == "CERRADA" and prev_jaw.get(hnd) == "ABIERTA" and hasattr(d, "obj"):
                p = np.asarray(tl["pos"], float)
                ds = [{"estado": o["state"], "por": o["by"], "d_mm": round(d.dist_xy(p, o["xy"]) * 1000, 1),
                       "dz_mm": round(float(p[2] - d.z0 - o["dz"]) * 1000, 1)} for o in d.obj if o["state"] != "en_diana"]
                for o, x in zip([o for o in d.obj if o["state"] != "en_diana"], ds):
                    src = tools.get(o["by"]) if o["state"] == "llevada" and o["by"] not in (None, hnd) else None
                    if src is not None and tl.get("rayo") is not None and src.get("rayo") is not None:
                        ro, rd, _ = tl["rayo"]; q = np.asarray(src["rayo"][2], float) - ro
                        x["d_rayo_mm"] = round(float(np.linalg.norm(q - (q @ rd) * rd)) * 1000, 1)
                cierres.append({"t": round(now, 2), "mano": hnd, "fichas": ds,
                                "lleva_otra": any(o["state"] == "llevada" and o["by"] not in (None, hnd) for o in d.obj)})
            if jaw is not None:
                prev_jaw[hnd] = jaw
        for hnd in HANDS:
            if hnd not in tools:
                prev_jaw.pop(hnd, None)
        orig_upd(now, tools)
        after = [(o["state"], o["by"]) for o in d.obj] if hasattr(d, "obj") else []
        for k, (a, b) in enumerate(zip(before, after)):
            if a != b:
                ev.append({"t": round(now, 2), "tipo": "ficha", "ficha": k, "de": list(a), "a": list(b)})
        if trace_path is not None:
            trace.append({"t": round(now, 3), "tools": {hh: {"pos": [round(float(x) * 1000, 1) for x in tl["pos"]], "jaw": tl.get("jaw")}
                                                       for hh, tl in tools.items()},
                          "fichas": [{"xy": [round(float(x) * 1000, 1) for x in o["xy"]], "st": o["state"], "by": o["by"]} for o in getattr(d, "obj", [])]})
    d._update = _upd
    i = 0
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        now = float(rec[i]["t"]) if i in rec and rec[i].get("t") is not None else i / fps
        cur["now"] = now
        raw = f.copy() if snaps else None
        sim.frame(f, now)
        if snaps and any(abs(now - ts) < 0.02 for ts in snaps):
            _snap(sim, raw, now, snap_dir)
        i += 1
    cap.release()
    rep = d.report()
    res = {"avi": os.path.basename(avi), "drill": drill, "frames": i, "completado": bool(rep.get("completado")),
           "objetivos": rep.get("objetivos"), "objetivos_total": rep.get("objetivos_total"), "errores": rep.get("errores"),
           "errores_detalle": rep.get("errores_detalle"), "transferencias": getattr(d, "transfers", None),
           "agarres_por_mano": dict(sim.grasp.report().get("agarres_por_mano", {})) if sim.grasp is not None else {},
           "eventos": ev, "cierres": cierres}
    if trace_path:
        with open(trace_path, "w", encoding="utf-8") as fh:
            for r in trace:
                fh.write(json.dumps(r) + "\n")
    try:
        sim.renderer.release()
    except Exception:  # noqa
        pass
    return res


def _set(cfg, kv):
    k, v = kv.split("=", 1)
    import yaml
    v = yaml.safe_load(v); node = cfg; ks = k.split(".")
    for x in ks[:-1]:
        node = node.setdefault(x, {})
    node[ks[-1]] = v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("avi"); ap.add_argument("--drill", required=True); ap.add_argument("--config"); ap.add_argument("--calib")
    ap.add_argument("--set", action="append", default=[]); ap.add_argument("--out"); ap.add_argument("--trace")
    ap.add_argument("--max-frames", type=int); ap.add_argument("--snap", help="tiempos (s) separados por comas: PNG con fichas y puntas")
    ap.add_argument("--snap-dir", default=".")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        import yaml
        with open(a.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    for kv in a.set:
        _set(cfg, kv)
    from endotrainer.sim3d import entrenamiento as ent
    ent.set_local(cfg.get("entrenamiento"))
    snaps = [float(x) for x in a.snap.split(",")] if a.snap else []
    res = replay(a.avi, a.drill, cfg, a.calib, a.trace, a.max_frames, snaps, a.snap_dir)
    s = {k: v for k, v in res.items() if k not in ("eventos", "cierres")}
    print(json.dumps(s, indent=1, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main()
