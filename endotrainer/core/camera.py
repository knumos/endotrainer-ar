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


MARKER_BGR = {"izquierda": (255, 255, 0), "derecha": (0, 255, 0)}   # cian / verde


def draw_instrument(img, tip, hand, opening=None):
    """Instrumento simulado con marcador de color en la punta (para --test y demos).
    opening (px): dibuja dos mordazas con una marca de color cada una, separadas perpendicularmente al vastago."""
    h, w = img.shape[:2]
    base = (int(w * 0.08), h) if hand == "izquierda" else (int(w * 0.92), h)
    t = max(3, w // 150)
    cv2.line(img, base, tip, (170, 170, 170), t * 2, cv2.LINE_AA)
    cv2.line(img, base, tip, (210, 210, 210), max(1, t // 2), cv2.LINE_AA)
    r = max(5, w // 110)
    if opening:
        dx, dy = tip[0] - base[0], tip[1] - base[1]; n = math.hypot(dx, dy) or 1.0
        px, py = -dy / n * opening / 2, dx / n * opening / 2
        for sgn in (-1, 1):
            j = (int(round(tip[0] + sgn * px)), int(round(tip[1] + sgn * py)))
            cv2.line(img, tip, j, (190, 190, 190), max(2, t), cv2.LINE_AA)
            cv2.circle(img, j, r, MARKER_BGR[hand], -1, cv2.LINE_AA)
    else:
        cv2.circle(img, tip, r, MARKER_BGR[hand], -1, cv2.LINE_AA)
    return img


def synthetic_frame(w=1280, h=720, t=0.0, tips=None, thread=None, thread_bgr=(170, 40, 150)):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    step = max(20, w // 32)
    img[:, ::step] = (55, 65, 110); img[::step, :] = (55, 65, 110)
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (70, 90, 160), -1)
    if thread is not None and len(thread) > 1:   # hilo de sutura (px de pantalla)
        cv2.polylines(img, [np.asarray(thread, np.int32)], False, tuple(int(c) for c in thread_bgr), max(3, w // 320), cv2.LINE_AA)
    if tips is None:
        x = int(w * (0.5 + 0.3 * math.sin(t)))
        cv2.line(img, (x, h), (x - w // 20, h // 2), (180, 180, 180), max(3, w // 128))
    else:
        for hand, p in tips.items():
            if p is not None:
                draw_instrument(img, (int(p[0]), int(p[1])), hand, p[2] if len(p) > 2 else None)
    return img


def live_frame(sim, raw, now, fresh, previous=None):
    """No simulation/scoring call at all when capture is stale or unavailable."""
    if fresh:
        return sim.frame(raw, now)
    out = (previous if previous is not None else raw).copy()
    cv2.putText(out, "IMAGEN CONGELADA / SIN IMAGEN NUEVA - PUNTUACION EN PAUSA",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


class ScoringClock:
    """Only intervals bounded by two fresh frames count toward training time."""
    def __init__(self):
        self.value = None
        self._last = None
        self._active = False

    def advance(self, now, fresh=True):
        if self.value is None:
            self.value = now
        elif fresh and self._active:
            self.value += max(0.0, now - self._last)
        self._last, self._active = now, bool(fresh)
        return self.value


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, backend="auto", test=False,
                 max_failures=15, reopen_interval=2.0):
        self.index, self.w, self.h, self.fps, self.backend = index, width, height, fps, backend
        self.max_failures, self.reopen_interval = max_failures, reopen_interval
        self.cap, self.fail, self.last_try, self.last_frame, self.status = None, 0, 0.0, None, ""
        self.test = test
        self.fresh = False
        self.frame_state = "sintetica" if test else "sin_imagen"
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
        self.fresh = False
        if self.test:
            self.fresh, self.frame_state = True, "sintetica"
            return synthetic_frame(self.w, self.h, time.time())
        if self.cap is not None:
            ok, f = self.cap.read()
            if ok and f is not None and f.size:
                self.fail, self.status, self.last_frame = 0, "", f
                self.fresh, self.frame_state = True, "vigente"
                return f
            self.fail += 1
            self.status = f"Fallo de lectura ({self.fail}), reintentando..."
            if self.fail >= self.max_failures:
                self.cap.release(); self.cap = None
        elif not self.test and time.time() - self.last_try > self.reopen_interval:
            self._open()
        self.frame_state = "congelada" if self.last_frame is not None else "sin_imagen"
        if self.last_frame is not None:
            return self.last_frame.copy()
        return synthetic_frame(self.w, self.h, time.time())

    def release(self):
        if self.cap is not None:
            self.cap.release()
