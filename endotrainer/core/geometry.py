"""Transformacion unica modelo -> pantalla.

Coordenadas normalizadas: origen en el centro del campo, 1.0 = media altura de referencia (360 px a 1280x720).
x a la derecha, y hacia abajo. Dibujo, hit-tests, mascara de diseccion y tracking usan ESTA misma transformacion.
"""
import math
import numpy as np

REF_W, REF_H = 1280, 720
HALF = REF_H / 2.0
MODEL_XM, MODEL_YM = REF_W / REF_H, 1.0   # extension del modelo en unidades normalizadas (+-1.78, +-1)


class Transform:
    def __init__(self, w, h, rot_deg=0.0, scale=1.0, offset=(0.0, 0.0)):
        self.w, self.h = w, h
        base = min(w / REF_W, h / REF_H) * HALF          # px por unidad normalizada (sin escala de modo)
        self.u = base * scale                             # px por unidad normalizada
        self.s = self.u / HALF                            # px por px de referencia (compatibilidad)
        self.rot_deg = rot_deg
        r = math.radians(rot_deg)
        self.cos, self.sin = math.cos(r), math.sin(r)
        self.cx, self.cy = w / 2 + offset[0] * base, h / 2 + offset[1] * base

    def to_px_f(self, x, y):
        return (self.cx + (self.cos * x - self.sin * y) * self.u,
                self.cy + (self.sin * x + self.cos * y) * self.u)

    def to_px(self, x, y):
        X, Y = self.to_px_f(x, y)
        return int(round(X)), int(round(Y))

    def to_px_many(self, pts):
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        X = self.cx + (self.cos * p[:, 0] - self.sin * p[:, 1]) * self.u
        Y = self.cy + (self.sin * p[:, 0] + self.cos * p[:, 1]) * self.u
        return np.stack([X, Y], 1)

    def to_norm(self, px, py):
        dx, dy = (px - self.cx) / self.u, (py - self.cy) / self.u
        return self.cos * dx + self.sin * dy, -self.sin * dx + self.cos * dy

    def model_to_display_matrix(self, g):
        """Matriz 2x3 de la rejilla del modelo (g px por unidad, origen en (-XM,-YM)) a pantalla, para warpAffine."""
        # norm = model/g - (XM, YM); display = c + u*R*norm
        a, b = self.u * self.cos / g, -self.u * self.sin / g
        c, d = self.u * self.sin / g, self.u * self.cos / g
        tx = self.cx - (a * g * MODEL_XM + b * g * MODEL_YM)
        ty = self.cy - (c * g * MODEL_XM + d * g * MODEL_YM)
        return np.array([[a, b, tx], [c, d, ty]], np.float64)

    def norm_to_model(self, x, y, g):
        return (x + MODEL_XM) * g, (y + MODEL_YM) * g


def bevel_transform(w, h, bevel_deg, horizon_lock, scale=1.0, bevel_offset=0.0):
    """Optica de 30 grados: al girar el bisel la escena gira -bevel en la imagen y el centro del campo se desplaza.
    Con horizonte bloqueado el video se contra-rota (+bevel) y el overlay queda sin rotacion."""
    r = math.radians(bevel_deg)
    off = (bevel_offset * math.sin(r), bevel_offset * (1 - math.cos(r)))
    return Transform(w, h, 0.0 if horizon_lock else -bevel_deg, scale, off)


def dist_point_polyline(p, pts, closed=False):
    p = np.asarray(p, np.float64); pts = np.asarray(pts, np.float64)
    if len(pts) == 1:
        return float(np.hypot(*(p - pts[0])))
    a = pts if not closed else np.vstack([pts, pts[:1]])
    A, B = a[:-1], a[1:]
    AB = B - A
    L2 = (AB ** 2).sum(1); L2[L2 == 0] = 1e-9
    t = np.clip(((p - A) * AB).sum(1) / L2, 0, 1)
    proj = A + AB * t[:, None]
    return float(np.sqrt(((proj - p) ** 2).sum(1)).min())
