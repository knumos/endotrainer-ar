"""VATS: linfadenectomia mediastinica (estaciones 4R/4L, 7, 10/11) y estructuras hiliares."""
from .base import Overlay


class Vats(Overlay):
    name, title = "VATS", "VATS · LINFADENECTOMÍA MEDIASTÍNICA"
    legend = [("objetivo", "Estaciones ganglionares"), ("peligro", "Estructuras hiliares (AP / bronquio)")]
    STATIONS = [((-220, -160), (-60, -40), "4R / 4L"), ((40, -140), (200, -20), "7 (subcarinal)"),
                ((-100, 20), (80, 140), "10 / 11")]
    steps = ["Identifica arteria pulmonar y bronquio (rojo) antes de disecar.",
             "Estación 4R/4L: paratraqueal baja; cuidado con la vena ácigos / nervio recurrente.",
             "Estación 7: subcarinal, en bloque, controla arterias bronquiales.",
             "Estaciones 10/11: hiliares e interlobares, tracción del pulmón hacia fuera.",
             "Hemostasia y control aerostático."]

    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.STATIONS):
            p1, p2 = cv.pt(*a), cv.pt(*b)
            active = step == i + 1
            cv.fill_rect(p1, p2, "siguiente" if active else "objetivo")
            cv.rect(p1, p2, "siguiente" if active else "objetivo", 3 if active else 2)
            cv.text(lab, (p1[0] + cv.sc(6), p2[1] - cv.sc(6)) if lab == "10 / 11" else (p1[0] + cv.sc(6), p1[1] + cv.sc(6)), "texto", 15, True, "lb" if lab == "10 / 11" else "lt")
        c = cv.pt(-30, -10)
        cv.circle(c, 28, "peligro", 4 if step == 0 else 2)
        cv.text("AP / Bronquio", (c[0] - cv.sc(34), c[1]), "peligro", 14, True, "rm")
