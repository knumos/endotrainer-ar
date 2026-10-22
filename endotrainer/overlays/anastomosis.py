"""Anastomosis manual intracorporea (geometria del original, escalada). Cada paso = un punto de aguja."""
import numpy as np
from .base import Overlay


class Anastomosis(Overlay):
    name, title = "Anastomosis", "ANASTOMOSIS MANUAL"
    legend = [("trayectoria", "Trayectoria ideal de sutura"), ("objetivo", "Puntos de aguja"),
              ("siguiente", "Siguiente punto"), ("hecho", "Puntos completados"),
              ("referencia", "Zona de tensión recomendada")]

    def _points(self, cv):
        return [cv.pt(i, int(40 * np.sin(i * 0.03))) for i in range(-150, 151, 10)]

    def needle_points(self, cv):
        pts, n = self._points(cv), int(self.cfg.get("needle_points", 8))
        idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
        return [pts[i] for i in idx]

    def n_steps(self):
        return int(self.cfg.get("needle_points", 8))

    def step_text(self, i):
        side = "entrada (borde izquierdo)" if i % 2 == 0 else "salida (borde derecho)"
        return f"Punto {i + 1}/{self.n_steps()}: aguja perpendicular al tejido, {side}; avanza siguiendo la curva."

    def draw(self, cv, step):
        cv.fill_rect(cv.pt(-180, -80), cv.pt(180, 80), "referencia")
        cv.rect(cv.pt(-180, -80), cv.pt(180, 80), "referencia", 1)
        cv.polyline(self._points(cv), "trayectoria", 3)
        for i, p in enumerate(self.needle_points(cv)):
            col = "hecho" if i < step else ("siguiente" if i == step else "objetivo")
            if i == step:
                cv.circle(p, 14, "siguiente", 3)
            cv.circle(p, 7, col)
            cv.text(str(i + 1), (p[0], p[1] - cv.sc(16)), col, 15, True, "mb")
