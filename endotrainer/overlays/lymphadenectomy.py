"""Linfadenectomia pelvica / paraortica. Anatomia ESQUEMATICA y APROXIMADA (revisar)."""
from endotrainer.core.anatomy import Structure
from .base import Overlay


def pelvic_anatomy():
    """Compartida con el modo 6 (diseccion). Coordenadas normalizadas (1.0 = media altura)."""
    return [
        Structure("A. ilíaca externa", "arteria", [(-0.95, -0.62), (-0.72, -0.05), (-0.56, 0.62)], 0.07, True, label_t=0.04, label_off=(-0.40, -0.06)),
        Structure("V. ilíaca externa", "vena", [(-0.62, -0.64), (-0.38, -0.05), (-0.20, 0.62)], 0.085, True, label_t=0.9, label_off=(0.08, 0)),
        Structure("Uréter (no-go)", "ureter", [(-1.05, -0.40), (-0.55, -0.32), (0.05, -0.50), (0.55, -0.75)], 0.04, True, label_t=0.75, label_off=(0.05, -0.07)),
        Structure("N. obturador", "nervio", [(-0.10, -0.38), (0.12, 0.05), (0.28, 0.55)], 0.03, True, label_t=0.85, label_off=(0.06, 0)),
        Structure("Ganglio obturador 1", "ganglio", [(0.02, -0.20)], 0.06, target=True, label_off=(0.08, 0)),
        Structure("Ganglio obturador 2", "ganglio", [(0.30, -0.05)], 0.055, target=True, label_off=(0.08, 0)),
        Structure("Ganglio ilíaco ext.", "ganglio", [(-0.30, 0.18)], 0.05, target=True, label_off=(0.08, 0)),
    ]


class Lymphadenectomy(Overlay):
    name, title = "Linfadenectomía", "LINFADENECTOMÍA PÉLVICA / PARAÓRTICA"
    legend = [("objetivo", "Zonas / ganglios a disecar"), ("arteria", "Arteria"), ("vena", "Vena"),
              ("nervio", "Nervio"), ("ureter", "Uréter"), ("peligro", "Halo rojo: no-go (alerta)")]
    ZONES = [((-200, -150), (-50, -30), "Ilíaca"), ((20, -120), (180, 20), "Obturatriz"),
             ((-80, 40), (100, 160), "Paraórtica")]
    steps = ["Identifica uréter, vasos ilíacos y nervio obturador (halo rojo) antes de disecar.",
             "Zona ilíaca: disección de lateral a medial, tracción suave del tejido ganglionar.",
             "Zona obturatriz: mantén visible el nervio obturador; no coagules a ciegas.",
             "Zona paraórtica: disección en bloque siguiendo el plano vascular.",
             "Revisa hemostasia y recuento de piezas."]

    def build_anatomy(self):
        return pelvic_anatomy()

    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.ZONES):
            active = step == i + 1
            poly = cv.rect_poly(a, b)
            cv.fill_poly(poly, "siguiente" if active else "objetivo")
            cv.polyline(poly, "siguiente" if active else "objetivo", 3 if active else 1, closed=True)
            x, y = cv.pt(a[0] + 6, a[1] + 6)
            cv.text(lab, (x, y), "texto", 15, True, "lt")
