"""Clips SINTETICOS para el banco de regresion (tools/replay_video.py): dos pinzas con funda de color por mordaza sobre una
hoja clara, con apertura, distancia (escala), giro, oclusiones y brillo controlados y la VERDAD por frame en el JSONL.

uso:
  python tools/bench_sintetico.py OUT_DIR [--escenario todos|base|escala|oclusion|brillo|fusion] [--seg 8] [--size 640x360]
  python tools/replay_video.py OUT_DIR               # -> por_mano.*.acierto_verdad_pct (acierto contra la verdad)

Cada clip: OUT_DIR/sint_<escenario>.avi (MJPG) + .jsonl ({"i","t","verdad":{"izquierda","derecha"}}). La verdad es ABIERTA si
el angulo de la mordaza > 18 grados, CERRADA si < 4 y null en la transicion (no cuenta). Colores dentro de los rangos HSV de
fabrica Y de los de Oswaldo (izquierda H 95, derecha H 46). Sin camara ni datos de nadie."""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ESCENARIOS = ("base", "escala", "oclusion", "brillo", "fusion")
HSV = {"izquierda": (95, 210, 210), "derecha": (46, 210, 200)}


def _bgr(hsv):
    import cv2
    import numpy as np
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def apertura_deg(t, fase=0.0, periodo=2.4):
    """Ciclo abrir-cerrar: 0.9 s cerrada, 0.3 s abriendo, 0.9 s abierta (50 grados), 0.3 s cerrando."""
    u = ((t + fase) % periodo) / periodo
    if u < 0.375:
        return 0.0
    if u < 0.5:
        return 50.0 * (u - 0.375) / 0.125
    if u < 0.875:
        return 50.0
    return 50.0 * (1.0 - (u - 0.875) / 0.125)


def verdad(a):
    return "ABIERTA" if a > 18.0 else ("CERRADA" if a < 4.0 else None)


def frame(w, h, t, esc, rng):
    import cv2
    import numpy as np
    img = np.full((h, w, 3), 205, np.uint8)
    img = cv2.add(img, rng.integers(0, 8, img.shape, dtype=np.uint8))
    if esc == "brillo":
        g = 0.65 + 0.35 * (0.5 + 0.5 * math.sin(t * 1.3))
        img = (img.astype(np.float32) * g).astype(np.uint8)
    else:
        g = 1.0
    s = 1.0
    if esc == "escala":
        s = 0.65 + 0.7 * (0.5 + 0.5 * math.sin(t * 0.9))      # la pinza se aleja/acerca (tamano de la funda x0,65-1,35)
    ver = {}
    for k, hand in enumerate(("izquierda", "derecha")):
        a = apertura_deg(t, fase=1.2 * k)
        sgn = -1 if hand == "izquierda" else 1
        cx = w * (0.5 + sgn * 0.17) + 12 * math.sin(t * 0.7 + k); cy = h * 0.42 + 8 * math.cos(t * 0.5 + k)
        base = (w * (0.5 + sgn * 0.55), h * 1.05)
        d = np.array([cx - base[0], cy - base[1]]); d /= np.linalg.norm(d)
        L = 34 * s * (h / 360); th = max(3, int(round(7 * s * (h / 360))))
        cv2.line(img, (int(base[0]), int(base[1])), (int(cx), int(cy)), (int(25 * g), int(25 * g), int(28 * g)), max(4, int(10 * s * h / 360)))
        col = _bgr((HSV[hand][0], HSV[hand][1], int(HSV[hand][2] * g)))
        oculta = esc == "oclusion" and ((t + 0.7 * k) % 3.0) < 0.35          # oclusiones breves (otra pinza / mano)
        if not oculta:
            for sg in ((-1, 1) if a > 0.5 or esc != "fusion" else (0,)):
                ang = math.radians(sg * a / 2.0)
                dx = d[0] * math.cos(ang) - d[1] * math.sin(ang); dy = d[0] * math.sin(ang) + d[1] * math.cos(ang)
                off = 0 if sg == 0 else sg * (th * 0.45 if a < 0.5 else 0)
                q0 = 0.0 if sg == 0 else 0.5         # la funda cubre la parte DISTAL de la mordaza (no el pivote)
                p0 = (int(cx + dx * L * q0 + off * -d[1]), int(cy + dy * L * q0 + off * d[0]))
                p1 = (int(cx + dx * L + off * -d[1]), int(cy + dy * L + off * d[0]))
                cv2.line(img, p0, p1, col, th if sg else int(th * 1.6))
        ver[hand] = None if oculta else verdad(a)
    return img, ver


def make(out_dir, esc, seg=8.0, size=(640, 360), fps=30.0, seed=0):
    import cv2
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    w, h = size; rng = np.random.default_rng(seed)
    avi = os.path.join(out_dir, f"sint_{esc}.avi")
    vw = cv2.VideoWriter(avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    with open(os.path.splitext(avi)[0] + ".jsonl", "w", encoding="utf-8") as f:
        for i in range(int(seg * fps)):
            t = i / fps
            img, ver = frame(w, h, t, esc, rng)
            vw.write(img)
            f.write(json.dumps({"i": i, "t": round(t, 4), "verdad": ver}) + "\n")
    vw.release()
    return avi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out"); ap.add_argument("--escenario", default="todos"); ap.add_argument("--seg", type=float, default=8.0)
    ap.add_argument("--size", default="640x360")
    a = ap.parse_args(argv)
    size = tuple(int(x) for x in a.size.lower().split("x"))
    escs = ESCENARIOS if a.escenario == "todos" else (a.escenario,)
    for e in escs:
        print(make(a.out, e, a.seg, size))


if __name__ == "__main__":
    main()
