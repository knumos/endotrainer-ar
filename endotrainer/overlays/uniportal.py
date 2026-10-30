"""VATS uniportal: campo, sleeve, zona del puerto (no-go de instrumentos) y alerta de choque entre instrumentos."""
import numpy as np
from endotrainer.core.anatomy import Structure
from .base import Overlay


class Uniportal(Overlay):
    name, title = "VATS Uniportal", "VATS UNIPORTAL · SLEEVE"
    legend = [("referencia", "Campo uniportal"), ("trayectoria", "Línea de anastomosis (sleeve)"),
              ("objetivo", "Puntos de sutura"), ("bronquio", "Bronquio"),
              ("peligro", "Zona de conflicto en el puerto / choque")]
    steps = ["Coloca la óptica en la parte posterior del puerto; instrumentos por debajo.",
             "Evita cruzar instrumentos en la zona roja: alterna planos, no en paralelo.",
             "Sutura la pared posterior del bronquio siguiendo la línea verde.",
             "Completa la cara anterior y comprueba la tensión de la anastomosis."]
    collision = True
    scale = 0.82   # el campo se ve mas estrecho a traves del puerto unico

    def build_anatomy(self):
        k = 1 / 360
        return [Structure("Bronquio", "bronquio", [(-150 * k, 20 * k), (150 * k, 20 * k)], 0.10, False, label_t=0.0, label_off=(-0.05, -0.12)),
                Structure("Zona del puerto (conflicto)", "zona", [(-60 * k, -70 * k), (60 * k, -70 * k), (60 * k, 0), (-60 * k, 0)],
                          critical=True, label_t=0.0, label_off=(-0.05, -0.08))]

    def draw(self, cv, step):
        cv.ref_ellipse((0, 20), (200, 130), "referencia", 3 if step == 0 else 2)
        x, y = cv.pt(0, 20 - 138); cv.text("Campo uniportal", (x, y), "referencia", 14, True, "mb")
        pts = [cv.pt(i, 20 + int(25 * np.sin(i * 0.04))) for i in range(-120, 121, 8)]
        cv.polyline(pts, "siguiente" if step in (2, 3) else "trayectoria", 3)
        for p in pts[::6]:
            cv.circle(p, 5, "objetivo")
