"""Segmentacion del hilo de sutura por color (HSV + apertura/cierre 3x3). Devuelve pixeles de hilo en coords normalizadas.
Por defecto violeta; naranja opcional (peor contraste sobre tejido rojizo). Calibrable con un clic (hsv_from_sample)."""
import cv2
import numpy as np
from .color_marker import hsv_from_sample

K3 = np.ones((3, 3), np.uint8)


class ThreadDetector:
    def __init__(self, cfg, color=None):
        self.colors = {k: {"lower": list(v["lower"]), "upper": list(v["upper"])} for k, v in cfg["colors"].items()}
        self.color = color or cfg.get("color", "violeta")

    def calibrate(self, frame, x, y):
        self.colors[self.color].update(hsv_from_sample(frame, x, y, dh=10, ds=60, dv=60))
        return self.colors[self.color]

    def toggle_color(self):
        ks = list(self.colors); self.color = ks[(ks.index(self.color) + 1) % len(ks)]
        return self.color

    def mask(self, frame):
        r = self.colors[self.color]
        m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(r["lower"]), np.array(r["upper"]))
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K3)

    def points(self, frame, T, stride=2):
        ys, xs = np.nonzero(self.mask(frame)[::stride, ::stride])
        if len(xs) == 0:
            return np.zeros((0, 2))
        dx, dy = (xs * stride - T.cx) / T.u, (ys * stride - T.cy) / T.u
        return np.stack([T.cos * dx + T.sin * dy, -T.sin * dx + T.cos * dy], 1)
