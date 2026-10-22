"""Fuente de video: camara USB con fallback sintetico."""
import math, time
import cv2
import numpy as np
from endotrainer.core.drawing import label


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


class Camera:
    def __init__(self, index=0, width=1280, height=720, test=False):
        self.w, self.h, self.cap = width, height, None
        if not test:
            cap = cv2.VideoCapture(index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if cap.isOpened():
                self.cap = cap
            else:
                print(f"[aviso] No se pudo abrir la camara {index}; usando modo prueba.")

    def read(self):
        if self.cap is not None:
            ok, f = self.cap.read()
            if ok:
                return f
            print("[aviso] Fallo de lectura; usando modo prueba.")
            self.cap.release(); self.cap = None
        return synthetic_frame(self.w, self.h, time.time())

    def release(self):
        if self.cap is not None:
            self.cap.release()
