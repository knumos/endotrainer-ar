"""VATS izquierda: estaciones mediastinicas 4L/5 (ventana aortopulmonar), 7 y 10/11 + estructuras (APROXIMADO). La 4R no es accesible desde el hemitorax izquierdo."""
from .base import Overlay


class Vats(Overlay):
    mode_id = 4


    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.zones):
            active = step == i + 1
            poly = cv.rect_poly(a, b)
            cv.fill_poly(poly, "siguiente" if active else "objetivo")
            cv.polyline(poly, "siguiente" if active else "objetivo", 3 if active else 1, closed=True)
            x, y = cv.pt(a[0] + 6, a[1] + 6)
            cv.text(lab, (x, y), "texto", 15, True, "lt")
