"""Anastomosis manual intracorporea. Cada paso = un punto de aguja."""
import numpy as np
from .base import Overlay


class Anastomosis(Overlay):
    mode_id = 1

    def _points(self, cv):
        return [cv.pt(i, int(40 * np.sin(i * 0.03))) for i in range(-150, 151, 10)]

    def needle_points(self, cv):
        pts, n = self._points(cv), self.n_steps()
        return [pts[i] for i in np.linspace(0, len(pts) - 1, n).round().astype(int)]

    def n_steps(self):
        return int(self.cfg.get("needle_points", self.data.get("needle_points", 8)))

    def step_text(self, i):
        t = self.data["step_template"]
        side = t["side_even"] if i % 2 == 0 else t["side_odd"]
        return t["text"].format(i=i + 1, n=self.n_steps(), side=side)

    def draw(self, cv, step):
        poly = cv.rect_poly((-180, -80), (180, 80))
        cv.fill_poly(poly, "referencia"); cv.polyline(poly, "referencia", 1, closed=True)
        cv.polyline(self._points(cv), "trayectoria", 3)
        done = getattr(self, "suture_done", {}) or {}
        for i, p in enumerate(self.needle_points(cv)):
            col = "hecho" if (i < step or i in done) else ("siguiente" if i == step else "objetivo")
            r = done.get(i)
            if r is not None and r.get("espaciado") is not None:   # feedback por punto: tension + espaciado
                tcol = {"adecuada": "hecho", "tensa": "objetivo", "floja": "peligro"}.get(r["tension"], "texto2")
                cv.text(r["tension"] + ("" if r["espaciado_ok"] else " · esp!"), (p[0], p[1] + cv.sc(24)), tcol, 12, True, "mt")
            if i == step:
                cv.circle(p, 14, "siguiente", 3)
            cv.circle(p, 7, col)
            cv.text(str(i + 1), (p[0], p[1] - cv.sc(16)), col, 15, True, "mb")
