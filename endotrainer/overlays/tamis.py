"""TAMIS: plataforma, margen de reseccion (estructura objetivo), sutura de cierre y pared anterior no-go (APROX.)."""
from .base import Overlay



class Tamis(Overlay):
    mode_id = 3


    def draw(self, cv, step):
        cv.ref_ellipse((0, 30), (160, 100), "referencia", 3 if step == 0 else 2)
        # Cierre transversal, no bolsa de tabaco alrededor del defecto.
        if step == 3:
            pts = [cv.pt(x, 30) for x in range(-70, 71, 20)]
            cv.polyline(pts, "siguiente", 1, closed=False)
            for p in pts:
                cv.circle(p, 4, "siguiente")
