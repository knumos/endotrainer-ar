#!/usr/bin/env python3
"""Endotrainer AR Overlay Prototype (autocontenido).

Lee una camara USB y superpone guias para practica en box-trainer:
 1 Anastomosis manual | 2 Linfadenectomia | 3 TAMIS | 4 VATS | 5 VATS Uniportal
Teclas: 1-5 modos, 0 sin overlay, s screenshot, q salir.
Uso: python endotrainer_ar_prototype.py [--camera 0] [--test] [--render-all out/]
"""
import argparse, math, os, sys, time
from datetime import datetime
import cv2
import numpy as np

ALPHA = 0.45
C_GUIDE = (0, 255, 255)    # amarillo
C_SAFE = (0, 200, 0)       # verde
C_DANGER = (0, 0, 255)     # rojo
C_INFO = (255, 200, 0)     # celeste
C_WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def P(w, h, fx, fy):
    return int(w * fx), int(h * fy)


def label(img, text, org, color=C_WHITE, scale=0.5, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def blend(frame, layer, alpha=ALPHA):
    mask = layer.any(axis=2)
    out = frame.copy()
    out[mask] = cv2.addWeighted(frame, 1 - alpha, layer, alpha, 0)[mask]
    return out


def draw_anastomosis(frame):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    cx, cy = w // 2, h // 2
    ax, ay = int(w * 0.18), int(h * 0.12)
    # Bocas intestinales (dos asas enfrentadas)
    cv2.ellipse(layer, (cx - ax - 20, cy), (int(w * .05), ay), 0, 0, 360, C_INFO, 2)
    cv2.ellipse(layer, (cx + ax + 20, cy), (int(w * .05), ay), 0, 0, 360, C_INFO, 2)
    cv2.line(layer, (cx, cy - ay - 30), (cx, cy + ay + 30), C_GUIDE, 1)
    n = 8
    for i in range(n):
        y = cy - ay + int(2 * ay * i / (n - 1))
        a, b = (cx - 40, y), (cx + 40, y)
        cv2.circle(layer, a, 5, C_SAFE, -1)
        cv2.circle(layer, b, 5, C_DANGER, -1)
        cv2.arrowedLine(layer, a, b, C_GUIDE, 2, tipLength=0.15)
    out = blend(frame, layer)
    label(out, "ANASTOMOSIS MANUAL - trayectoria de sutura", (20, 70), C_GUIDE, 0.6)
    label(out, "Entrada (verde) -> Salida (rojo), 4-5 mm entre puntos", (20, 95))
    return out


def draw_lymphadenectomy(frame):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    zone = np.array([P(w, h, .30, .25), P(w, h, .70, .25), P(w, h, .75, .70), P(w, h, .25, .70)])
    cv2.fillPoly(layer, [zone], (0, 120, 0))
    cv2.polylines(layer, [zone], True, C_SAFE, 2)
    # Estructuras criticas: arteria y vena
    art = np.array([P(w, h, .20, .80), P(w, h, .45, .55), P(w, h, .55, .30), P(w, h, .60, .10)])
    ven = np.array([P(w, h, .80, .85), P(w, h, .62, .55), P(w, h, .58, .30)])
    cv2.polylines(layer, [art], False, C_DANGER, 6)
    cv2.polylines(layer, [ven], False, (255, 80, 0), 6)
    for fx, fy in [(.40, .40), (.62, .45), (.48, .62)]:
        cv2.circle(layer, P(w, h, fx, fy), int(w * .025), C_GUIDE, 2)
    out = blend(frame, layer)
    label(out, "LINFADENECTOMIA - zona de diseccion", (20, 70), C_SAFE, 0.6)
    label(out, "ARTERIA", P(w, h, .12, .78), C_DANGER)
    label(out, "VENA", P(w, h, .80, .82), (255, 80, 0))
    label(out, "Ganglios (amarillo)", P(w, h, .32, .22), C_GUIDE)
    return out


def draw_tamis(frame):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    c = (w // 2, h // 2)
    r = int(min(w, h) * 0.38)
    cv2.circle(layer, c, r, C_INFO, 3)                          # plataforma/puerto
    cv2.circle(layer, (c[0] + r // 4, c[1] - r // 5), r // 4, C_DANGER, 2)  # lesion
    cv2.circle(layer, (c[0] + r // 4, c[1] - r // 5), r // 4 + 18, C_SAFE, 1)  # margen 1 cm
    lc = (c[0] + r // 4, c[1] - r // 5)
    for k in range(12):
        a = 2 * math.pi * k / 12
        pt = (int(lc[0] + (r // 4 + 18) * math.cos(a)), int(lc[1] + (r // 4 + 18) * math.sin(a)))
        cv2.circle(layer, pt, 3, C_GUIDE, -1)
    for k, txt in enumerate(["12", "3", "6", "9"]):
        a = -math.pi / 2 + k * math.pi / 2
        label(layer, txt, (int(c[0] + (r + 15) * math.cos(a)) - 8, int(c[1] + (r + 15) * math.sin(a)) + 5), C_INFO)
    out = blend(frame, layer)
    label(out, "TAMIS - marcado de margen y reseccion", (20, 70), C_INFO, 0.6)
    label(out, "Lesion (rojo) / margen 1 cm (verde, puntos de marcado)", (20, 95))
    return out


VATS_STATIONS = {"2R": (.38, .22), "4R": (.40, .38), "7": (.52, .58), "10R": (.33, .52),
                 "5": (.66, .33), "6": (.70, .20), "8": (.52, .75), "9": (.45, .85)}


def draw_vats(frame):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    cv2.line(layer, P(w, h, .52, .05), P(w, h, .52, .48), C_INFO, 8)  # traquea
    cv2.line(layer, P(w, h, .52, .48), P(w, h, .38, .60), C_INFO, 6)
    cv2.line(layer, P(w, h, .52, .48), P(w, h, .66, .60), C_INFO, 6)
    cv2.ellipse(layer, P(w, h, .64, .30), (int(w * .06), int(h * .05)), 0, 180, 360, C_DANGER, 6)  # arco aortico
    out_l = []
    for name, (fx, fy) in VATS_STATIONS.items():
        col = C_GUIDE if name not in ("5", "6") else (255, 0, 255)
        cv2.circle(layer, P(w, h, fx, fy), int(w * .03), col, -1)
        out_l.append((name, P(w, h, fx, fy)))
    out = blend(frame, layer)
    for name, (x, y) in out_l:
        label(out, name, (x - 10, y + 5), C_WHITE, 0.55, 2)
    label(out, "VATS - estaciones ganglionares mediastinicas", (20, 70), C_GUIDE, 0.6)
    label(out, "Derecha: 2R 4R 7 10R | Izquierda: 5 6 (magenta) | 8 9", (20, 95))
    label(out, "Traquea", P(w, h, .54, .10), C_INFO)
    label(out, "Ao", P(w, h, .72, .27), C_DANGER)
    return out


def draw_uniportal(frame):
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    port = P(w, h, .50, .95)
    # Bronquio y lineas de seccion (sleeve)
    cv2.line(layer, P(w, h, .25, .40), P(w, h, .75, .40), C_INFO, 18)
    for fx in (.42, .58):
        cv2.line(layer, P(w, h, fx, .30), P(w, h, fx, .50), C_DANGER, 2)
    cv2.rectangle(layer, P(w, h, .42, .34), P(w, h, .58, .46), (0, 0, 160), -1)
    # Zona de conflicto de instrumentos cerca del puerto
    cone = np.array([port, P(w, h, .30, .60), P(w, h, .70, .60)])
    cv2.fillPoly(layer, [np.array([port, P(w, h, .42, .80), P(w, h, .58, .80)])], (0, 0, 200))
    cv2.polylines(layer, [cone], True, C_GUIDE, 2)
    for fx in (.38, .50, .62):  # ejes de camara e instrumentos
        cv2.line(layer, port, P(w, h, fx, .45), C_SAFE, 1)
    cv2.circle(layer, port, int(w * .04), C_WHITE, 2)
    out = blend(frame, layer)
    label(out, "VATS UNIPORTAL - reseccion en manguito (sleeve)", (20, 70), C_GUIDE, 0.6)
    label(out, "Lineas de seccion bronquial", P(w, h, .40, .27), C_DANGER)
    label(out, "Zona de conflicto de instrumentos", P(w, h, .36, .86), C_DANGER)
    label(out, "Puerto unico", (port[0] + 30, port[1] - 5), C_WHITE)
    return out


MODES = {0: ("Sin overlay", None), 1: ("Anastomosis", draw_anastomosis),
         2: ("Linfadenectomia", draw_lymphadenectomy), 3: ("TAMIS", draw_tamis),
         4: ("VATS", draw_vats), 5: ("VATS Uniportal", draw_uniportal)}


def draw_hud(img, mode, fps):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 40), (30, 30, 30), -1)
    label(img, f"Modo {mode}: {MODES[mode][0]}", (10, 27), C_GUIDE, 0.7, 2)
    label(img, f"FPS {fps:4.1f}", (w - 120, 27), C_SAFE, 0.6)
    label(img, "1-5 modos | 0 sin overlay | s captura | q salir", (10, h - 12), C_WHITE, 0.5)
    return img


def synthetic_frame(w=1280, h=720, t=0.0):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 50, 90)
    for i in range(0, w, 40):
        cv2.line(img, (i, 0), (i, h), (55, 65, 110), 1)
    for j in range(0, h, 40):
        cv2.line(img, (0, j), (w, j), (55, 65, 110), 1)
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (70, 90, 160), -1)
    x = int(w * (0.5 + 0.3 * math.sin(t)))
    cv2.line(img, (x, h), (x - 60, h // 2), (180, 180, 180), 10)  # instrumento simulado
    label(img, "MODO PRUEBA - sin camara", (w // 2 - 140, h - 50), (200, 200, 200), 0.6)
    return img


def render(frame, mode, fps):
    fn = MODES[mode][1]
    out = fn(frame) if fn else frame.copy()
    return draw_hud(out, mode, fps)


def main():
    ap = argparse.ArgumentParser(description="Endotrainer AR Overlay Prototype")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--test", action="store_true", help="usar imagen sintetica")
    ap.add_argument("--render-all", metavar="DIR", help="renderiza modos 0-5 a PNG y sale")
    a = ap.parse_args()

    if a.render_all:
        os.makedirs(a.render_all, exist_ok=True)
        for m in MODES:
            p = os.path.join(a.render_all, f"mode_{m}.png")
            cv2.imwrite(p, render(synthetic_frame(a.width, a.height), m, 0.0))
            print("OK", p)
        return 0

    cap = None
    if not a.test:
        cap = cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if not cap.isOpened():
            print(f"[aviso] No se pudo abrir la camara {a.camera}; usando modo prueba.")
            cap = None
    mode, fps, last = 1, 0.0, time.time()
    os.makedirs("screenshots", exist_ok=True)
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                print("[aviso] Fallo de lectura; usando modo prueba.")
                cap.release(); cap = None
                continue
        else:
            frame = synthetic_frame(a.width, a.height, time.time())
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)); last = now
        out = render(frame, mode, fps)
        try:
            cv2.imshow("Endotrainer AR", out)
            k = cv2.waitKey(1) & 0xFF
        except cv2.error:
            print("[error] Sin soporte de ventana (OpenCV headless). Usa --render-all DIR.")
            break
        if k == ord('q'):
            break
        if ord('0') <= k <= ord('5'):
            mode = k - ord('0')
        elif k == ord('s'):
            p = os.path.join("screenshots", datetime.now().strftime("endotrainer_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(p, out); print("Captura:", p)
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
