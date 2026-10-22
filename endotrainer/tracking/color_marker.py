"""Tracker basico por marcador de color (cinta de color en la punta del instrumento) en HSV."""
from collections import deque
import cv2
import numpy as np
from .base import InstrumentTracker, TipDetection


class ColorMarkerTracker(InstrumentTracker):
    def __init__(self, markers=None, min_area=80, trail_len=40):
        # markers: {nombre: {"lower": [h,s,v], "upper": [h,s,v]}}
        self.markers = markers or {"verde": {"lower": [40, 80, 60], "upper": [85, 255, 255]}}
        self.min_area = min_area
        self.trails = {k: deque(maxlen=trail_len) for k in self.markers}
        self.path_length = {k: 0.0 for k in self.markers}  # base para metricas (economia de movimiento)

    def update(self, frame):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        dets = []
        for name, r in self.markers.items():
            mask = cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"]))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            a = cv2.contourArea(c)
            if a < self.min_area:
                continue
            m = cv2.moments(c)
            x, y = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
            t = self.trails[name]
            if t:
                self.path_length[name] += float(np.hypot(x - t[-1][0], y - t[-1][1]))
            t.append((x, y))
            dets.append(TipDetection(name, x, y, 1.0, a))
        return dets

    def draw(self, frame, detections, trail=None):
        for name, t in self.trails.items():
            for i in range(1, len(t)):
                cv2.line(frame, t[i - 1], t[i], (0, 255, 0), 2)
        for d in detections:
            cv2.circle(frame, (d.x, d.y), 10, (0, 255, 0), 2)
            cv2.putText(frame, f"{d.name} ({d.x},{d.y})", (d.x + 12, d.y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return frame
