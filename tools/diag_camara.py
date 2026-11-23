#!/usr/bin/env python3
"""Diagnostico de camara (herramienta; copiada de phys/exp-rendimiento 35ece14 en 1.3.26). No cambia nada del simulador ni de config.yaml.
Prueba combinaciones backend x formato (FOURCC) x resolucion y MIDE los fps reales que entrega la camara, el tiempo
por lectura y el coste del tracking de color a esa resolucion. Saca una tabla (informes/diag_camara_*.md/.csv/.json)
y recomienda los valores de camera.* para config.yaml.

Uso (Windows: diag_camara_windows.bat):
  python tools/diag_camara.py                       # camara 0, todo
  python tools/diag_camara.py --camera 1 --secs 3
  python tools/diag_camara.py --backends dshow,msmf --formats MJPG,YUY2 --sizes 640x480,1280x720
  python tools/diag_camara.py --listar              # que indices de camara abren
1.3.44: metodo "simulador" (por defecto, primero): abre EXACTAMENTE como el simulador (endotrainer/core/cam_formato.py:
verifica el FOURCC real y los FPS de ~1 s y reintenta hasta 3 veces con otras secuencias) y anota la secuencia que funciono.
Sirve igual para una webcam USB que para un movil usado como webcam (p. ej. Flip 7 por USB)."""
import argparse, csv, json, os, sys, time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BACKENDS = {"any": cv2.CAP_ANY, "dshow": getattr(cv2, "CAP_DSHOW", 700), "msmf": getattr(cv2, "CAP_MSMF", 1400),
            "v4l2": getattr(cv2, "CAP_V4L2", 200), "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", 1200)}
DEFAULT_SIZES = ["640x480", "800x600", "1280x720", "1920x1080"]
DEFAULT_FORMATS = ["MJPG", "YUY2", "NV12", ""]          # "" = formato por defecto del driver
TARGET_FPS = 25.0                                        # APROXIMADO: minimo para que el 3D se sienta fluido


def default_backends():
    if sys.platform.startswith("win"):
        return ["dshow", "msmf"]
    if sys.platform == "darwin":
        return ["avfoundation"]
    return ["v4l2"]


def fourcc_str(v):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if v and s.isprintable() else None


def tracking_cost_ms(frame, n=10):
    """Coste aproximado del tracker de color a esta resolucion (blur 5x5 + HSV + 2 inRange + morfologia 3x3)."""
    k = np.ones((3, 3), np.uint8); t0 = time.perf_counter()
    for _ in range(n):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        for lo, hi in (((80, 120, 70), (100, 255, 255)), ((40, 100, 70), (80, 255, 255))):
            m = cv2.inRange(hsv, np.array(lo), np.array(hi))
            cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    return (time.perf_counter() - t0) / n * 1000


def probe(index, backend, fourcc, size, secs=2.0, warmup=5, capture_cls=None, method="set", clock=None):
    """Abre la camara con (backend, FOURCC, tamano) y mide. method="set": como el simulador (FOURCC antes y despues
    del tamano con cap.set); method="params": FOURCC/tamano/fps como parametros de apertura (OpenCV >= 4.6), que es
    como DirectShow fija el formato de forma fiable en algunos drivers."""
    cap_cls = capture_cls or cv2.VideoCapture
    w, h = (int(v) for v in size.lower().split("x"))
    row = {"backend": backend, "metodo": method, "pedido_formato": fourcc or "(driver)", "pedido": f"{w}x{h}", "abre": False}
    t0 = time.perf_counter()
    if method == "simulador":                 # 1.3.44: misma apertura que el simulador (verificacion + reintentos)
        from endotrainer.core import cam_formato as CF
        cap, _f, inf = CF.abrir_verificado(cap_cls, index, BACKENDS.get(backend, cv2.CAP_ANY), fourcc or None, w, h, 30,
                                           extra=lambda c: c.set(cv2.CAP_PROP_BUFFERSIZE, 1), clock=clock or time.perf_counter)
        row.update(secuencia=inf.get("secuencia"), secuencia_ok=inf.get("secuencia_ok"), intentos=len(inf["intentos"]),
                   intentos_detalle=inf["intentos"], aviso=inf.get("aviso"))
        if cap is None:
            return {**row, "nota": "no abre o no entrega imagen (el simulador abriria sin forzar formato)"}
    elif method == "params":
        prm = ([cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc)] if fourcc else []) + \
              [cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h, cv2.CAP_PROP_FPS, 30]
        cap = cap_cls(index, BACKENDS.get(backend, cv2.CAP_ANY), prm)
    else:
        cap = cap_cls(index, BACKENDS.get(backend, cv2.CAP_ANY))
    try:
        if not cap.isOpened():
            return {**row, "nota": "no abre"}
        row["abre"] = True
        code = cv2.VideoWriter_fourcc(*fourcc) if fourcc else None
        if method == "set":
            if code is not None:
                cap.set(cv2.CAP_PROP_FOURCC, code)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h); cap.set(cv2.CAP_PROP_FPS, 30)
            if code is not None:
                cap.set(cv2.CAP_PROP_FOURCC, code)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        ok, f = cap.read()
        row["primer_frame_ms"] = round((time.perf_counter() - t0) * 1000)
        if not ok or f is None or not getattr(f, "size", 0):
            return {**row, "nota": "abre pero no entrega imagen"}
        for _ in range(warmup):
            cap.read()
        n, reads, t_end = 0, [], time.perf_counter() + secs
        ts = time.perf_counter(); last = f
        while time.perf_counter() < t_end:
            r0 = time.perf_counter(); ok, fr = cap.read(); reads.append((time.perf_counter() - r0) * 1000)
            if ok and fr is not None:
                n += 1; last = fr
        dur = time.perf_counter() - ts
        got_fourcc = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
        row.update({"real": f"{last.shape[1]}x{last.shape[0]}", "formato_real": got_fourcc or "?",
                    "fps_driver": round(float(cap.get(cv2.CAP_PROP_FPS) or 0), 1),
                    "fps_medido": round(n / dur, 1) if dur > 0 else 0.0,
                    "lectura_ms_media": round(float(np.mean(reads)), 1) if reads else None,
                    "lectura_ms_p95": round(float(np.percentile(reads, 95)), 1) if reads else None,
                    "tracking_ms": round(tracking_cost_ms(last), 2),
                    "formato_aplicado": (not fourcc) or got_fourcc == fourcc,
                    "tamano_aplicado": (last.shape[1], last.shape[0]) == (w, h)})
        row["nota"] = "" if row["formato_aplicado"] and row["tamano_aplicado"] else \
            ("el driver cambia " + ", ".join(x for x, ok_ in (("formato", row["formato_aplicado"]), ("tamano", row["tamano_aplicado"])) if not ok_))
        return row
    finally:
        cap.release()


def recommend(rows, target=TARGET_FPS):
    """La mejor combinacion: >= target fps reales con tamano aplicado, preferencia 1280x720 > 960/800 > 640; si nada
    llega, la de mas fps. Devuelve (fila, texto config.yaml) o (None, motivo)."""
    ok = [r for r in rows if r.get("fps_medido") and r.get("tamano_aplicado")]
    if not ok:
        return None, "ninguna combinacion entrego imagen con el tamano pedido"
    def px(r):
        w, h = (int(v) for v in r["real"].split("x")); return w * h
    good = [r for r in ok if r["fps_medido"] >= target and px(r) <= 1280 * 720]
    best = max(good, key=lambda r: (px(r), r["fps_medido"], r["formato_aplicado"])) if good else max(ok, key=lambda r: (r["fps_medido"], -px(r)))
    w, h = best["real"].split("x")
    fc = best["pedido_formato"] if best["pedido_formato"] != "(driver)" else ""
    fc_yaml = fc or '""'
    cfg = (f"camera:\n  width: {w}\n  height: {h}\n  fps: 30\n  backend: {best['backend']}\n  fourcc: {fc_yaml}\n"
           f"  threaded: true\n  buffersize: 1")
    if best.get("metodo") == "params":
        cfg += "\n  # nota: esta combinacion solo entrego imagen abriendo con parametros; el simulador estable no los usa"
    return best, cfg


def list_cameras(backends, max_index=5, capture_cls=None):
    cap_cls = capture_cls or cv2.VideoCapture; out = []
    for b in backends:
        for i in range(max_index):
            c = cap_cls(i, BACKENDS.get(b, cv2.CAP_ANY))
            try:
                if c.isOpened():
                    ok, f = c.read()
                    out.append({"backend": b, "indice": i, "imagen": bool(ok and f is not None),
                                "tamano": None if not ok or f is None else f"{f.shape[1]}x{f.shape[0]}"})
            finally:
                c.release()
    return out


COLS = ["backend", "metodo", "secuencia", "intentos", "pedido_formato", "pedido", "formato_real", "real", "fps_driver", "fps_medido", "lectura_ms_media",
        "lectura_ms_p95", "tracking_ms", "primer_frame_ms", "nota"]


def to_markdown(rows, best, cfg, meta):
    lines = [f"# Diagnostico de camara · {meta['fecha']}", "", f"- Camara: indice {meta['camara']} · OpenCV {cv2.__version__} · {sys.platform}",
             f"- Duracion por prueba: {meta['secs']} s · objetivo: >= {TARGET_FPS:.0f} fps reales", "",
             "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in COLS) + " |")
    lines += ["", "## Recomendacion", ""]
    if best is None:
        lines.append(f"Sin recomendacion: {cfg}")
    else:
        lines += [f"Mejor: {best['backend']} · {best['pedido_formato']} · {best['real']} · **{best['fps_medido']} fps medidos**"
                  + ("" if best["fps_medido"] >= TARGET_FPS else f" (no llega a {TARGET_FPS:.0f}: la camara/USB limita)"), "",
                  "Pon esto en config.yaml (bloque camera):", "", "```yaml", cfg, "```"]
        if best["real"] != "1280x720":
            lines += ["", "Nota: con otra resolucion el simulador trabaja a ese tamano (render y tracking mas baratos). "
                      "Si usas calib_camera.json, recalibra a esa resolucion. Los umbrales de area del tracking estan en px: "
                      "a 640x480 una cinta ocupa ~1/3 de px que a 1280x720 (revisar tracking.min_area con --setup)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Diagnostico de camara (formatos, resoluciones y fps reales)")
    ap.add_argument("--camera", type=int, default=0); ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--backends", default=",".join(default_backends()))
    ap.add_argument("--formats", default=",".join(f or "driver" for f in DEFAULT_FORMATS))
    ap.add_argument("--sizes", default=",".join(DEFAULT_SIZES)); ap.add_argument("--out", default="informes")
    ap.add_argument("--listar", action="store_true", help="solo lista los indices de camara que abren")
    ap.add_argument("--metodos", default="simulador,set,params",
                    help="simulador (apertura real del simulador 1.3.44, con verificacion y reintentos), set y/o params")
    a = ap.parse_args(argv)
    backends = [b.strip().lower() for b in a.backends.split(",") if b.strip()]
    if a.listar:
        for r in list_cameras(backends):
            print(r)
        return 0
    formats = ["" if f.strip().lower() in ("driver", "") else f.strip().upper()[:4] for f in a.formats.split(",")]
    sizes = [s.strip() for s in a.sizes.split(",") if s.strip()]
    methods = [m.strip() for m in a.metodos.split(",") if m.strip() in ("simulador", "set", "params")]
    combos = [(b, m, fc, sz) for b in backends for m in methods for fc in formats for sz in sizes if not (m in ("params", "simulador") and not fc)]
    rows = []; total = len(combos); k = 0
    for b, m, fc, sz in combos:
        k += 1
        print(f"[{k}/{total}] {b} {m} {fc or '(driver)'} {sz} ...", end=" ", flush=True)
        try:
            r = probe(a.camera, b, fc, sz, a.secs, method=m)
        except Exception as e:      # noqa: BLE001  (un backend roto no para el diagnostico)
            r = {"backend": b, "metodo": m, "pedido_formato": fc or "(driver)", "pedido": sz, "abre": False, "nota": f"error {e!r}"[:120]}
        rows.append(r)
        print(f"{r.get('formato_real', '-')} {r.get('real', '-')} {r.get('fps_medido', '-')} fps {r.get('nota', '')}"
              + (f" · secuencia {r.get('secuencia')} ({r.get('intentos')} intento/s)" if m == "simulador" else "")
              + (f" · {r['aviso']}" if r.get("aviso") else ""))
    best, cfg = recommend(rows)
    meta = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "camara": a.camera, "secs": a.secs}
    from endotrainer.core.storage import private_dir, private_open    # 1.3.26: 0700/0600 y exclusivo, como el resto
    private_dir(a.out)
    stem = os.path.join(a.out, datetime.now().strftime("diag_camara_%Y%m%d_%H%M%S"))
    md = to_markdown(rows, best, cfg, meta)
    with private_open(stem + ".md", "w") as f:
        f.write(md)
    with private_open(stem + ".json", "w") as f:
        json.dump({"meta": meta, "filas": rows, "recomendada": best, "config": cfg}, f, indent=1, ensure_ascii=False)
    with private_open(stem + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)
    print("\n" + md); print("Guardado en", os.path.abspath(stem + ".md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
