"""Reproduce una grabacion cruda (sessions/video/AAAAMMDD_HHMMSS.avi) con el tracker REAL y saca metricas (regresiones).

uso:
  python tools/replay_video.py sessions/video/20261111_013000.avi [--config config.yaml] [--jaw-robust]
         [--size 1280x720] [--compare] [--baseline metricas.json] [--out metricas.json]

- Tiempos: los del JSONL de al lado (campo t por indice i) si existe; si no, indice / fps del AVI.
- --compare: compara frame a frame el estado de la pinza grabado (JSONL) con el de la reproduccion (% de acuerdo).
- --baseline: compara las metricas con un JSON anterior (salida de --out) y lista las diferencias.
No graba ni modifica nada; solo lee el AVI/JSONL y (con --out) escribe un JSON de metricas."""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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


def replay(avi, tracking_cfg=None, grasp_cfg=None, size=None, jsonl=None):
    import cv2
    from endotrainer import shared
    from endotrainer.core.grasp import GraspMonitor
    from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS, tracker_kwargs, grasp_cfg as gcfg
    from endotrainer.tracking.quality import TrackingQuality
    t = dict(tracking_cfg or {})
    markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
    tr = ColorMarkerTracker(markers, t.get("min_area", 80), t.get("trail_len", 40), t.get("smoothing", 0.5), t.get("hold_frames", 5),
                            one_euro=t.get("one_euro"), **tracker_kwargs(t))
    g = GraspMonitor(gcfg({**shared.data()["grasp"], **(grasp_cfg or {})}, t)); q = TrackingQuality()
    rec = load_jsonl(jsonl)
    cap = cv2.VideoCapture(avi)
    if not cap.isOpened():
        raise SystemExit(f"no se puede abrir {avi}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    G = shared.data()["grasp"]; i = 0; same = diff = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        now = float(rec[i]["t"]) if i in rec and rec[i].get("t") is not None else i / fps
        hu = f.shape[0] / 2
        dets = tr.update(f, G["max_jaw_distance"] * hu, G["second_blob_min_ratio"], now=now); tips = tr.tips(dets)
        ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), hu)) for k in tips}
        g.update(ops, tips, [], None, now, held=tr.held_hands(), stale=tr.stale_hands())
        q.update(tr, g, now)
        if i in rec and isinstance(rec[i].get("pinza"), dict):
            for k, v in rec[i]["pinza"].items():
                if g.state.get(k) == v:
                    same += 1
                else:
                    diff += 1
        i += 1
    cap.release()
    out = {"frames_video": i, "fps_avi": round(fps, 2), "calidad_tracking": q.report(), "pinza": g.report()}
    if rec:
        out["comparacion_jsonl"] = {"frames_con_registro": len(rec), "estados_iguales": same, "estados_distintos": diff,
                                    "acuerdo_pct": None if same + diff == 0 else round(100.0 * same / (same + diff), 1)}
    return out


def _flat(d, p=""):
    o = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            o.update(_flat(v, f"{p}{k}."))
        else:
            o[f"{p}{k}"] = v
    return o


def compare(a, b):
    """Diferencias {clave: (antes, ahora)} entre dos salidas de replay."""
    fa, fb = _flat(a), _flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("avi"); ap.add_argument("--config"); ap.add_argument("--jaw-robust", action="store_true")
    ap.add_argument("--size"); ap.add_argument("--compare", action="store_true"); ap.add_argument("--baseline"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        import yaml
        with open(a.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    t = dict(cfg.get("tracking") or {})
    if a.jaw_robust:
        t["jaw_robust"] = True
    size = tuple(int(x) for x in a.size.lower().split("x")) if a.size else None
    jl = os.path.splitext(a.avi)[0] + ".jsonl"
    res = replay(a.avi, t, cfg.get("grasp"), size, jl if (a.compare or os.path.exists(jl)) else None)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            d = compare(json.load(f), res)
        print("DIFERENCIAS vs baseline:", "ninguna" if not d else "")
        for k, (x, y) in d.items():
            print(f"  {k}: {x} -> {y}")
    if a.out:
        from endotrainer.core.storage import private_open
        with private_open(a.out, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main()
