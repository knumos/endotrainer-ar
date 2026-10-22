"""Linfadenectomia pelvica / paraortica (estaciones toracicas solo en modo VATS)."""
from .base import Overlay


class Lymphadenectomy(Overlay):
    name, title = "Linfadenectomía", "LINFADENECTOMÍA PÉLVICA / PARAÓRTICA"
    legend = [("objetivo", "Zonas de disección"), ("peligro", "Estructura crítica: vaso / nervio")]
    ZONES = [((-200, -150), (-50, -30), "Ilíaca"), ((20, -120), (180, 20), "Obturatriz"),
             ((-80, 40), (100, 160), "Paraórtica")]
    steps = ["Identifica y marca la estructura crítica (vaso / nervio) antes de disecar.",
             "Zona ilíaca: disección de lateral a medial, tracción suave del tejido ganglionar.",
             "Zona obturatriz: mantén visible el nervio; no coagules a ciegas.",
             "Zona paraórtica: disección en bloque siguiendo el plano vascular.",
             "Revisa hemostasia y recuento de piezas."]

    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.ZONES):
            p1, p2 = cv.pt(*a), cv.pt(*b)
            active = step == i + 1
            cv.fill_rect(p1, p2, "siguiente" if active else "objetivo")
            cv.rect(p1, p2, "siguiente" if active else "objetivo", 3 if active else 2)
            cv.text(lab, (p1[0] + cv.sc(6), p1[1] + cv.sc(6)), "texto", 15, True, "lt")
        c = cv.pt(0, -40)
        cv.circle(c, 25, "peligro", 4 if step == 0 else 2)
        cv.text("Vaso / Nervio", (c[0], c[1] - cv.sc(30)), "peligro", 14, True, "mb")
