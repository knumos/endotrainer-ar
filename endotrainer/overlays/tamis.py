"""Overlay: tamis."""
import math
import numpy as np
import cv2
from endotrainer.core.drawing import *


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
