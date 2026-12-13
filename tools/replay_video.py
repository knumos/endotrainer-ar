"""Banco de regresion: reproduce grabaciones crudas (sessions/video/AAAAMMDD_HHMMSS[_n].avi) con el tracker REAL y saca metricas.

uso (una grabacion o un lote):
  python tools/replay_video.py sessions/video/20261213_130354_1.avi [--config config.yaml] [--calib calibracion_pinzas.json]
  python tools/replay_video.py sessions/video            # lote: todos los .avi de la carpeta (o varios archivos/patrones)
         [--set tracking.jaw_robust=true ...] [--jaw-robust] [--size 1280x720] [--compare]
         [--baseline base.json] [--out metricas.json] [--trace traza.jsonl]

- Tiempos: los del JSONL de al lado (campo t por indice i) si existe; si no, indice / fps del AVI.
- --config: config.yaml de la maquina (tracking.*, grasp.*); se aplican los mismos defectos que la sesion 3D en vivo
  (live_jaw_defaults). --calib: umbrales por mano de calibracion_pinzas.json (como la app al arrancar).
- Metricas por mano (por_mano): acuerdo de estado con el JSONL (%), % frames con 2 cintas, frames 'agotada', cierres falsos
  (CERRADA < cierre_corto_s entre dos ABIERTA, o CERRADA sostenida por 'agotada'), aperturas abiertas cortas (ABIERTA < 0,25 s
  dentro de un cierre: soltarian lo agarrado), perdidas de seguimiento, cambios de estado por minuto y distribucion de la
  apertura con 2 cintas (p10/p50/p90). Si el JSONL trae "verdad" (clips sinteticos de tools/bench_sintetico.py) tambien el
  acierto contra la verdad.
- --baseline: compara con una salida anterior (--out) y marca REGRESIONES (acuerdo/verdad -2 puntos, cierres falsos o
  aperturas cortas +2, perdidas +5 %). Codigo de salida 1 si hay regresiones (util en CI / antes de cambiar defectos).
No graba ni modifica nada; solo lee los AVI/JSONL y (con --out / --trace) escribe JSON."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HANDS = ("izquierda", "derecha")
CIERRE_CORTO_S = 0.25          # CERRADA mas corta entre dos ABIERTA = cierre falso (parpadeo)
APERTURA_CORTA_S = 0.25        # ABIERTA mas corta entre dos CERRADA = apertura espuria (soltaria lo agarrado)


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


def _pct(a, b):
    return None if not b else round(100.0 * a / b, 1)


def _quant(v):
    import numpy as np
    if not v:
        return {"n": 0}
    a = np.asarray(v, float)
    return {"n": int(a.size), "p10": round(float(np.percentile(a, 10)), 4), "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4)}


def runs(seq):
    """[(valor, t0, t1, [extras])] de una secuencia [(t, valor, extra)] (tramos consecutivos iguales)."""
    out = []
    for t, v, x in seq:
        if out and out[-1][0] == v:
            out[-1][2] = t; out[-1][3].append(x)
        else:
            out.append([v, t, t, [x]])
    return out


def hand_metrics(frames, hand, dur_s):
    """Metricas de una mano a partir de la traza [{t, st, op, mode, blobs, vis, rec, verdad}]."""
    n = len(frames)
    vis = [f for f in frames if f["vis"].get(hand)]
    dos = [f for f in vis if f["blobs"].get(hand) == 2]
    agot = sum(1 for f in vis if f["mode"].get(hand) == "agotada")
    seq = [(f["t"], (f["st"].get(hand) if f["vis"].get(hand) else "PERDIDA"), f["mode"].get(hand)) for f in frames]
    rr = runs(seq)
    falsos = cortos = 0
    for k, (v, t0, t1, xs) in enumerate(rr):
        prev_v = rr[k - 1][0] if k else None; next_v = rr[k + 1][0] if k + 1 < len(rr) else None
        nxt_t = rr[k + 1][1] if k + 1 < len(rr) else t1
        if v == "CERRADA":
            agot_frac = sum(1 for x in xs if x == "agotada") / max(1, len(xs))
            if (prev_v == "ABIERTA" and next_v == "ABIERTA" and nxt_t - t0 < CIERRE_CORTO_S) or agot_frac > 0.5:
                falsos += 1
        if v == "ABIERTA" and prev_v == "CERRADA" and next_v == "CERRADA" and nxt_t - t0 < APERTURA_CORTA_S:
            cortos += 1
    perdidas = sum(1 for v, *_ in rr if v == "PERDIDA")
    cambios = sum(1 for k in range(1, len(rr)) if {rr[k - 1][0], rr[k][0]} == {"ABIERTA", "CERRADA"})
    same = diff = 0; vs = vd = 0
    for f in frames:
        r = f.get("rec")
        if isinstance(r, dict) and hand in r:
            if r.get(hand) == f["st"].get(hand) or (r.get(hand) is None and not f["vis"].get(hand)):
                same += 1
            else:
                diff += 1
        v = f.get("verdad")
        if isinstance(v, dict) and v.get(hand) in ("ABIERTA", "CERRADA") and f["vis"].get(hand):
            if v.get(hand) == f["st"].get(hand):
                vs += 1
            else:
                vd += 1
    m = {"frames_visibles_pct": _pct(len(vis), n), "dos_cintas_pct": _pct(len(dos), len(vis)), "frames_agotada": agot,
         "cierres_falsos": falsos, "aperturas_cortas": cortos, "perdidas": perdidas,
         "cambios_por_min": None if dur_s <= 0 else round(60.0 * cambios / dur_s, 1),
         "apertura_dos_cintas": _quant([f["op"][hand] for f in dos if f["op"].get(hand) is not None]),
         "acuerdo_jsonl_pct": _pct(same, same + diff)}
    if vs + vd:
        m["acierto_verdad_pct"] = _pct(vs, vs + vd)
    return m


def replay(avi, tracking_cfg=None, grasp_cfg=None, size=None, jsonl=None, calib=None, live=False, trace=None):
    """Una grabacion -> metricas. calib: dict de calibracion_pinzas.json (mordazas por mano). live: defectos de la sesion 3D.
    trace: lista donde se anaden los frames (o None)."""
    import cv2
    from endotrainer import shared
    from endotrainer.core.grasp import GraspMonitor
    from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS, tracker_kwargs, grasp_cfg as gcfg
    from endotrainer.tracking.quality import TrackingQuality
    t = dict(tracking_cfg or {}); g_cfg = dict(grasp_cfg or {})
    if live:
        from endotrainer.sim3d.app3d import live_jaw_defaults
        t, g2, _ = live_jaw_defaults(t, g_cfg); g_cfg = dict(g2 or {})
    markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
    tr = ColorMarkerTracker(markers, t.get("min_area", 80), t.get("trail_len", 40), t.get("smoothing", 0.5), t.get("hold_frames", 5),
                            one_euro=t.get("one_euro"), **tracker_kwargs(t))
    g = GraspMonitor(gcfg({**shared.data()["grasp"], **g_cfg}, t)); q = TrackingQuality()
    for h, v in ((calib or {}).get("mordazas") or {}).items():
        try:
            g.thr[h] = (float(v[0]), float(v[1]))
        except (TypeError, ValueError, IndexError):
            pass
    rec = load_jsonl(jsonl)
    cap = cv2.VideoCapture(avi)
    if not cap.isOpened():
        raise SystemExit(f"no se puede abrir {avi}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    G = shared.data()["grasp"]; i = 0; same = diff = 0; frames = []; t_first = t_last = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        now = float(rec[i]["t"]) if i in rec and rec[i].get("t") is not None else i / fps
        t_first = now if t_first is None else t_first; t_last = now
        hu = f.shape[0] / 2
        dets = tr.update(f, G["max_jaw_distance"] * hu, G["second_blob_min_ratio"], now=now); tips = tr.tips(dets)
        ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), hu)) for k in tips}
        g.update(ops, tips, [], None, now, held=tr.held_hands(), stale=tr.stale_hands())
        q.update(tr, g, now)
        r_ = rec.get(i, {})
        if isinstance(r_.get("pinza"), dict):
            for k, v in r_["pinza"].items():
                if g.state.get(k) == v:
                    same += 1
                else:
                    diff += 1
        fr = {"i": i, "t": round(now, 3), "st": {k: g.state.get(k) for k in HANDS},
              "vis": {k: tips.get(k) is not None for k in HANDS},
              "op": {k: (None if ops.get(k) is None else round(float(ops[k]), 4)) for k in HANDS},
              "mode": {k: (tr.jaw_mode.get(k) if hasattr(tr, "jaw_mode") else None) for k in HANDS},
              "blobs": {k: (tr.jaw_blobs.get(k) if hasattr(tr, "jaw_blobs") else None) for k in HANDS},
              "rec": r_.get("pinza"), "verdad": r_.get("verdad")}
        frames.append(fr)
        if trace is not None:
            trace.append(fr)
        i += 1
    cap.release()
    dur = 0.0 if t_first is None else float(t_last - t_first)
    out = {"frames_video": i, "fps_avi": round(fps, 2), "calidad_tracking": q.report(), "pinza": g.report(),
           "por_mano": {h: hand_metrics(frames, h, dur) for h in HANDS}}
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


def regressions(base, new):
    """Lista de textos con las regresiones de 'new' frente a 'base' (salidas de replay de UNA grabacion)."""
    out = []
    for h in HANDS:
        a = (base.get("por_mano") or {}).get(h) or {}; b = (new.get("por_mano") or {}).get(h) or {}
        for k, tol, worse in (("acuerdo_jsonl_pct", 2.0, -1), ("acierto_verdad_pct", 2.0, -1), ("cierres_falsos", 2, 1),
                              ("aperturas_cortas", 2, 1), ("frames_visibles_pct", 5.0, -1)):
            x, y = a.get(k), b.get(k)
            if x is None or y is None:
                continue
            if (y - x) * worse > tol:
                out.append(f"{h}.{k}: {x} -> {y}")
    return out


def expand(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*.avi")))
        elif any(c in p for c in "*?["):
            out += sorted(glob.glob(p))
        else:
            out.append(p)
    return out


def _set(cfg, kv):
    import yaml
    k, v = kv.split("=", 1); node = cfg; ks = k.split(".")
    for x in ks[:-1]:
        node = node.setdefault(x, {})
    node[ks[-1]] = yaml.safe_load(v)


def run_batch(avis, cfg=None, calib=None, size=None, live=True):
    cfg = cfg or {}
    res = {}
    for avi in avis:
        jl = os.path.splitext(avi)[0] + ".jsonl"
        res[os.path.basename(avi)] = replay(avi, cfg.get("tracking") or {}, cfg.get("grasp"), size,
                                            jl if os.path.exists(jl) else None, calib=calib, live=live)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("avi", nargs="+"); ap.add_argument("--config"); ap.add_argument("--calib"); ap.add_argument("--jaw-robust", action="store_true")
    ap.add_argument("--set", action="append", default=[]); ap.add_argument("--no-live", action="store_true")
    ap.add_argument("--size"); ap.add_argument("--compare", action="store_true"); ap.add_argument("--baseline"); ap.add_argument("--out")
    ap.add_argument("--trace")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        import yaml
        with open(a.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    if a.jaw_robust:
        cfg.setdefault("tracking", {})["jaw_robust"] = True
    for kv in a.set:
        _set(cfg, kv)
    calib = None
    if a.calib:
        with open(a.calib, encoding="utf-8") as f:
            calib = json.load(f)
    size = tuple(int(x) for x in a.size.lower().split("x")) if a.size else None
    avis = expand(a.avi)
    if not avis:
        raise SystemExit("no hay .avi (graba con session.record_video: true; salen en sessions/video/)")
    single = len(avis) == 1 and not os.path.isdir(a.avi[0])
    if single:
        jl = os.path.splitext(avis[0])[0] + ".jsonl"
        tr = [] if a.trace else None
        res = replay(avis[0], cfg.get("tracking") or {}, cfg.get("grasp"), size, jl if (a.compare or os.path.exists(jl)) else None,
                     calib=calib, live=not a.no_live, trace=tr)
        if a.trace:
            with open(a.trace, "w", encoding="utf-8") as f:
                for fr in tr:
                    f.write(json.dumps(fr) + "\n")
    else:
        res = run_batch(avis, cfg, calib, size, live=not a.no_live)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    reg = []
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            base = json.load(f)
        d = compare(base, res)
        print("DIFERENCIAS vs baseline:", "ninguna" if not d else "")
        for k, (x, y) in d.items():
            print(f"  {k}: {x} -> {y}")
        pairs = [(base, res)] if single else [(base[k], res[k]) for k in res if k in base]
        for b_, r_ in pairs:
            reg += regressions(b_, r_)
        print("REGRESIONES:", "ninguna" if not reg else "")
        for x in reg:
            print("  " + x)
    if a.out:
        from endotrainer.core.storage import private_open
        if os.path.isfile(a.out) and not os.path.islink(a.out):
            os.remove(a.out)                                  # --out explicito: se sobrescribe
        with private_open(a.out, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    if reg and argv is None:
        sys.exit(1)
    return res


if __name__ == "__main__":
    main()
