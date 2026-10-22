"""Fuente de video multiplataforma con reintento y fallback sintetico."""
import math, sys, time
import cv2
import numpy as np

BACKENDS = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2,
            "avfoundation": cv2.CAP_AVFOUNDATION}


def auto_backends():
    if sys.platform.startswith("win"):
        return ["dshow", "msmf", "any"]
    if sys.platform == "darwin":
        return ["avfoundation", "any"]
    return ["v4l2", "any"]


def synthetic_frame(w=1280, h=720, t=0.0):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    step = max(20, w // 32)
    img[:, ::step] = (55, 65, 110); img[::step, :] = (55, 65, 110)
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (70, 90, 160), -1)
    x = int(w * (0.5 + 0.3 * math.sin(t)))
    cv2.line(img, (x, h), (x - w // 20, h // 2), (180, 180, 180), max(3, w // 128))
    return img


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, backend="auto", test=False,
                 max_failures=15, reopen_interval=2.0):
        self.index, self.w, self.h, self.fps, self.backend = index, width, height, fps, backend
        self.max_failures, self.reopen_interval = max_failures, reopen_interval
        self.cap, self.fail, self.last_try, self.last_frame, self.status = None, 0, 0.0, None, ""
        self.test = test
        if test:
            self.status = "Modo prueba (sin cámara)"
        else:
            self._open()

    def _open(self):
        self.last_try = time.time()
        for b in (auto_backends() if self.backend == "auto" else [self.backend]):
            cap = cv2.VideoCapture(self.index, BACKENDS.get(b, cv2.CAP_ANY))
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                self.cap, self.fail, self.status = cap, 0, ""
                print(f"[camara] {self.index} abierta con backend {b}")
                return True
            cap.release()
        self.cap = None
        self.status = f"Sin cámara {self.index}: reintentando (prueba --camera 1 o 2)"
        return False

    def read(self):
        if self.cap is not None:
            ok, f = self.cap.read()
            if ok:
                self.fail, self.status, self.last_frame = 0, "", f
                return f
            self.fail += 1
            self.status = f"Fallo de lectura ({self.fail}), reintentando..."
            if self.fail >= self.max_failures:
                self.cap.release(); self.cap = None
        elif not self.test and time.time() - self.last_try > self.reopen_interval:
            self._open()
        if self.last_frame is not None:
            return self.last_frame.copy()
        return synthetic_frame(self.w, self.h, time.time())

    def release(self):
        if self.cap is not None:
            self.cap.release()
