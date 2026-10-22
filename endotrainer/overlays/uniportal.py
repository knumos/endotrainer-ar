"""Overlay: uniportal."""
import math
import numpy as np
import cv2
from endotrainer.core.drawing import *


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
