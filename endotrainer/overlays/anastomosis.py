"""Overlay: anastomosis."""
import math
import numpy as np
import cv2
from endotrainer.core.drawing import *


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
