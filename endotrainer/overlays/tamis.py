"""TAMIS: plataforma, margen de reseccion y sutura de cierre (anillo cerrado)."""
import numpy as np
from .base import Overlay


class Tamis(Overlay):
    name, title = "TAMIS", "TAMIS"
    legend = [("referencia", "Plataforma / canal anal"), ("objetivo", "Margen de resección"),
              ("trayectoria", "Sutura de cierre")]
    steps = ["Centra la plataforma y la óptica en el canal (azul).",
             "Marca el margen de resección con puntos de coagulación (amarillo).",
             "Reseca siguiendo el margen, espesor completo, sin perder el plano.",
             "Cierra el defecto con sutura continua siguiendo el anillo verde."]

    def draw(self, cv, step):
        c = cv.pt(0, 30)
        cv.ellipse(c, (cv.sc(160), cv.sc(100)), "referencia", 3 if step == 0 else 2)
        cv.ellipse(c, (cv.sc(90), cv.sc(55)), "siguiente" if step in (1, 2) else "objetivo", 3 if step in (1, 2) else 2)
        cv.text("Margen", (c[0] + cv.sc(95), c[1] - cv.sc(40)), "objetivo", 14, True, "ls")
        pts = [(int(c[0] + cv.sc(70) * np.cos(np.radians(a))), int(c[1] + cv.sc(40) * np.sin(np.radians(a))))
               for a in range(0, 360, 15)]
        col = "siguiente" if step == 3 else "trayectoria"
        cv.polyline(pts, col, 1, closed=True)   # anillo cerrado (el original dejaba un hueco)
        for p in pts:
            cv.circle(p, 4, col)
