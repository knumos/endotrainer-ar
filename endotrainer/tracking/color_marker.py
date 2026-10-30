"""Tracking HSV de dos instrumentos (izquierda = marcador cian, derecha = verde; configurable).
Suavizado exponencial, retencion breve al perder el marcador, estelas y longitud de recorrido por mano.
Calibracion: hsv_from_sample() a partir de un clic sobre el marcador."""
from collections import deque
import cv2
import numpy as np
from .base import InstrumentTracker, TipDetection

DEFAULT_MARKERS = {
    "izquierda": {"lower": [80, 120, 80], "upper": [100, 255, 255], "label": "Izq.", "color": "mano_izq"},
    "derecha": {"lower": [45, 120, 80], "upper": [75, 255, 255], "label": "Der.", "color": "mano_der"},
}


def hsv_from_sample(frame, x, y, k=7, dh=10, ds=70, dv=70):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1].reshape(-1, 3)
    h, s, v = np.median(patch, 0).astype(int)
    return {"lower": [max(0, h - dh), max(0, s - ds), max(0, v - dv)], "upper": [min(179, h + dh), 255, 255]}


class ColorMarkerTracker(InstrumentTracker):
    def __init__(self, markers=None, min_area=80, trail_len=40, smoothing=0.5, hold_frames=5, min_step_px=1.5):
        self.markers = {k: dict(v) for k, v in (markers or DEFAULT_MARKERS).items()}
        self.min_area, self.smoothing, self.hold, self.min_step = min_area, smoothing, hold_frames, min_step_px
        self.trails = {k: deque(maxlen=trail_len) for k in self.markers}
        self.reset_metrics()
        self.state = {k: None for k in self.markers}
        self.lost = {k: 0 for k in self.markers}

    def reset_metrics(self):
        self.path_length = {k: 0.0 for k in self.markers}   # px de pantalla

    def calibrate(self, name, frame, x, y):
        self.markers[name].update(hsv_from_sample(frame, x, y))
        return self.markers[name]

    def _detect(self, hsv, r):
        mask = cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea); a = cv2.contourArea(c)
        if a < self.min_area:
            return None
        m = cv2.moments(c)
        return m["m10"] / m["m00"], m["m01"] / m["m00"], a

    def update(self, frame):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        dets = []
        for name, r in self.markers.items():
            d = self._detect(hsv, r)
            prev = self.state[name]
            if d is None:
                self.lost[name] += 1
                if prev is not None and self.lost[name] <= self.hold:
                    dets.append(TipDetection(name, int(prev[0]), int(prev[1]), 0.5, 0))
                else:
                    self.state[name] = None; self.trails[name].clear()
                continue
            self.lost[name] = 0
            x, y, a = d
            if prev is not None:
                k = self.smoothing
                x, y = k * prev[0] + (1 - k) * x, k * prev[1] + (1 - k) * y
                step = float(np.hypot(x - prev[0], y - prev[1]))
                if step >= self.min_step:
                    self.path_length[name] += step
            self.state[name] = (x, y)
            self.trails[name].append((int(x), int(y)))
            dets.append(TipDetection(name, int(x), int(y), 1.0, a))
        return dets

    def tips(self, dets):
        out = {k: None for k in self.markers}
        for d in dets:
            out[d.name] = (d.x, d.y)
        return out

    def draw(self, frame, detections, trail=None):
        from endotrainer.core.drawing import bgr
        for name, t in self.trails.items():
            col = bgr(self.markers[name].get("color", "mano_der"))
            for i in range(1, len(t)):
                cv2.line(frame, t[i - 1], t[i], col, 1 + (2 * i) // max(1, len(t)), cv2.LINE_AA)
        return frame
