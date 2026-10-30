"""Linfadenectomia pelvica / paraortica. Anatomia ESQUEMATICA y APROXIMADA (revisar)."""
from .base import Overlay


def pelvic_anatomy():
    """Compartida con el modo 6; definida en shared/endotrainer_data.json (anatomy_sets.pelvic)."""
    from endotrainer import shared
    return shared.structures_for(2)


class Lymphadenectomy(Overlay):
    mode_id = 2


    def draw(self, cv, step):
        for i, (a, b, lab) in enumerate(self.zones):
            active = step == i + 1
            poly = cv.rect_poly(a, b)
            cv.fill_poly(poly, "siguiente" if active else "objetivo")
            cv.polyline(poly, "siguiente" if active else "objetivo", 3 if active else 1, closed=True)
            x, y = cv.pt(a[0] + 6, a[1] + 6)
            cv.text(lab, (x, y), "texto", 15, True, "lt")
