"""Overlay: lymphadenectomy."""
import math
import numpy as np
import cv2
from endotrainer.core.drawing import *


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
