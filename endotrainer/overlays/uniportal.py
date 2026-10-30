"""VATS uniportal: campo, sleeve, zona del puerto (no-go de instrumentos) y alerta de choque entre instrumentos."""
import numpy as np
from .base import Overlay


class Uniportal(Overlay):
    mode_id = 5


    def draw(self, cv, step):
        cv.ref_ellipse((0, 20), (200, 130), "referencia", 3 if step == 0 else 2)
        x, y = cv.pt(0, 20 - 138); cv.text("Campo uniportal", (x, y), "referencia", 14, True, "mb")
        pts = [cv.pt(i, 20 + int(25 * np.sin(i * 0.04))) for i in range(-120, 121, 8)]
        cv.polyline(pts, "siguiente" if step in (2, 3) else "trayectoria", 3)
        for p in pts[::6]:
            cv.circle(p, 5, "objetivo")
