"""TAMIS: plataforma, margen de reseccion (estructura objetivo), sutura de cierre y pared anterior no-go (APROX.)."""
import numpy as np
from endotrainer.core.anatomy import Structure
from .base import Overlay


def _ellipse_pts(cx, cy, ax, ay, a0=0, a1=360, step=10):
    return [(cx + ax * np.cos(np.radians(a)), cy + ay * np.sin(np.radians(a))) for a in range(a0, a1 + 1, step)]


class Tamis(Overlay):
    name, title = "TAMIS", "TAMIS"
    legend = [("referencia", "Plataforma / canal anal"), ("objetivo", "Margen de resección (≈1 cm)"),
              ("trayectoria", "Sutura de cierre"), ("peligro", "Pared anterior: no-go")]
    steps = ["Centra la plataforma y la óptica en el canal (azul).",
             "Marca el margen de resección con puntos de coagulación (amarillo).",
             "Reseca siguiendo el margen, espesor completo, sin perder el plano.",
             "Cierra el defecto con sutura continua siguiendo el anillo verde."]

    def build_anatomy(self):
        k = 1 / 360
        return [Structure("Margen de resección", "margen", _ellipse_pts(0, 30 * k, 90 * k, 55 * k, 0, 350), 0.012,
                          target=True, closed=True, label_t=0.9, label_off=(0.05, -0.05)),
                Structure("Pared anterior (próstata / vagina)", "ureter", _ellipse_pts(0, 30 * k, 125 * k, 78 * k, 225, 315), 0.03,
                          True, label_t=0.5, label_off=(-0.45, -0.1), color="peligro")]

    def draw(self, cv, step):
        cv.ref_ellipse((0, 30), (160, 100), "referencia", 3 if step == 0 else 2)
        pts = [cv.pt(70 * np.cos(np.radians(a)), 30 + 40 * np.sin(np.radians(a))) for a in range(0, 360, 15)]
        col = "siguiente" if step == 3 else "trayectoria"
        cv.polyline(pts, col, 1, closed=True)
        for p in pts:
            cv.circle(p, 4, col)
