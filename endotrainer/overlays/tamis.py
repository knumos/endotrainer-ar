"""TAMIS: plataforma, margen de reseccion (estructura objetivo), sutura de cierre y pared anterior no-go (APROX.)."""
import numpy as np
from .base import Overlay



class Tamis(Overlay):
    mode_id = 3


    def draw(self, cv, step):
        cv.ref_ellipse((0, 30), (160, 100), "referencia", 3 if step == 0 else 2)
        pts = [cv.pt(70 * np.cos(np.radians(a)), 30 + 40 * np.sin(np.radians(a))) for a in range(0, 360, 15)]
        col = "siguiente" if step == 3 else "trayectoria"
        cv.polyline(pts, col, 1, closed=True)
        for p in pts:
            cv.circle(p, 4, col)
