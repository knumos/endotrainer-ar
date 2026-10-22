"""Overlay: vats."""
import math
import numpy as np
import cv2
from endotrainer.core.drawing import *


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
