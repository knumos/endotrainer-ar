"""VATS: estaciones mediastinicas 4R/4L, 7, 10/11 + estructuras (APROXIMADO, revisar)."""
from endotrainer.core.anatomy import Structure
from .base import Overlay


class Vats(Overlay):
    name, title = "VATS", "VATS · LINFADENECTOMÍA MEDIASTÍNICA"
    legend = [("objetivo", "Estaciones / ganglios"), ("arteria", "Arteria pulmonar"), ("bronquio", "Bronquio"),
              ("nervio", "Nervios (recurrente / frénico)"), ("peligro", "Halo rojo: no-go (alerta)")]
    STATIONS = [((-220, -160), (-60, -40), "4R / 4L"), ((40, -140), (200, -20), "7 (subcarinal)"),
                ((-100, 20), (80, 140), "10 / 11")]
    steps = ["Identifica AP, bronquio, recurrente y frénico (halo rojo) antes de disecar.",
             "Estación 4R/4L: paratraqueal baja; cuidado con el nervio laríngeo recurrente.",
             "Estación 7: subcarinal, en bloque, controla arterias bronquiales.",
             "Estaciones 10/11: hiliares e interlobares, tracción del pulmón hacia fuera.",
             "Hemostasia y control aerostático."]

    def build_anatomy(self):
        return [
            Structure("Arteria pulmonar", "arteria", [(-0.55, -0.02), (-0.10, -0.06), (0.30, 0.02)], 0.08, True, label_t=0.95, label_off=(0.06, 0.08)),
            Structure("Bronquio", "bronquio", [(-0.08, 0.02), (-0.08, 0.45)], 0.09, True, label_t=0.9, label_off=(0.08, 0)),
            Structure("N. laríngeo recurrente", "nervio", [(-0.72, -0.64), (-0.62, -0.30), (-0.66, -0.08)], 0.025, True, label_t=0.0, label_off=(-0.62, -0.02)),
            Structure("N. frénico", "nervio", [(0.72, -0.62), (0.76, -0.10), (0.70, 0.45)], 0.025, True, label_t=0.1, label_off=(0.05, 0)),
            Structure("Ganglio 4", "ganglio", [(-0.38, -0.22)], 0.05, target=True, label_off=(0.07, 0.04)),
            Structure("Ganglio 7", "ganglio", [(0.33, -0.22)], 0.055, target=True, label_off=(0.07, 0.04)),
            Structure("Ganglio 10", "ganglio", [(0.10, 0.28)], 0.045, target=True, label_off=(0.07, 0)),
        ]

    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.STATIONS):
            active = step == i + 1
            poly = cv.rect_poly(a, b)
            cv.fill_poly(poly, "siguiente" if active else "objetivo")
            cv.polyline(poly, "siguiente" if active else "objetivo", 3 if active else 1, closed=True)
            x, y = cv.pt(a[0] + 6, a[1] + 6)
            cv.text(lab, (x, y), "texto", 15, True, "lt")
