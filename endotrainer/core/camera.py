"""Fuente de video: camara USB (backend configurable, DSHOW en Windows como el original) con fallback sintetico."""
import math, sys, time
import cv2
import numpy as np

BACKENDS = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2}


def synthetic_frame(w=1280, h=720, t=0.0):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    for i in range(0, w, 40):
        cv2.line(img, (i, 0), (i, h), (55, 65, 110), 1)
    for j in range(0, h, 40):
        cv2.line(img, (0, j), (w, j), (55, 65, 110), 1)
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (70, 90, 160), -1)
    x = int(w * (0.5 + 0.3 * math.sin(t)))
    cv2.line(img, (x, h), (x - 60, h // 2), (180, 180, 180), 10)
    cv2.putText(img, "MODO PRUEBA - sin camara", (w - 330, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    return img


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, backend="auto", test=False):
        self.w, self.h, self.cap = width, height, None
        if test:
            return
        if backend == "auto" and sys.platform.startswith("win"):
            backend = "dshow"  # como el original
        cap = cv2.VideoCapture(index, BACKENDS.get(backend, cv2.CAP_ANY))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if cap.isOpened():
            self.cap = cap
        else:
            print(f"[aviso] No se pudo abrir la camara {index}. Prueba --camera 1 o 2. Usando modo prueba.")

    def read(self):
        if self.cap is not None:
            ok, f = self.cap.read()
            if ok:
                return f
            print("[aviso] Error leyendo frame; usando modo prueba.")
            self.cap.release(); self.cap = None
        return synthetic_frame(self.w, self.h, time.time())

    def release(self):
        if self.cap is not None:
            self.cap.release()
