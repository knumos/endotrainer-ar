"""VATS uniportal: campo de trabajo, anastomosis en manguito (sleeve) y zona de conflicto de instrumentos."""
import numpy as np
from .base import Overlay


class Uniportal(Overlay):
    name, title = "VATS Uniportal", "VATS UNIPORTAL · SLEEVE"
    legend = [("referencia", "Campo uniportal"), ("trayectoria", "Línea de anastomosis (sleeve)"),
              ("objetivo", "Puntos de sutura"), ("peligro", "Zona de conflicto de instrumentos")]
    steps = ["Coloca la óptica en la parte posterior del puerto; instrumentos por debajo.",
             "Evita cruzar instrumentos en la zona roja: alterna planos, no en paralelo.",
             "Sutura la pared posterior del bronquio siguiendo la línea verde.",
             "Completa la cara anterior y comprueba la tensión de la anastomosis."]

    def draw(self, cv, step):
        c = cv.pt(0, 20)
        cv.ellipse(c, (cv.sc(200), cv.sc(130)), "referencia", 3 if step == 0 else 2)
        cv.text("Campo uniportal", (c[0], c[1] - cv.sc(138)), "referencia", 14, True, "mb")
        pts = [cv.pt(i, 20 + int(25 * np.sin(i * 0.04))) for i in range(-120, 121, 8)]
        cv.polyline(pts, "siguiente" if step in (2, 3) else "trayectoria", 3)
        for p in pts[::6]:
            cv.circle(p, 5, "objetivo")
        p1, p2 = cv.pt(-60, -70), cv.pt(60, 0)
        cv.fill_rect(p1, p2, "peligro")
        cv.rect(p1, p2, "peligro", 3 if step == 1 else 2)
        cv.text("Conflicto de instrumentos", (c[0], p1[1] - cv.sc(6)), "peligro", 14, True, "mb")
