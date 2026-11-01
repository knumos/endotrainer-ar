"""EndoAnat R9: estación 4L medial al ligamento arterioso (IASLC) y etiqueta de la pared membranosa en el sleeve bronquial."""
import json
import os
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _data():
    with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
        return json.load(f)


class TestEstacion4L(unittest.TestCase):
    def test_4l_medial_al_ligamento(self):
        v = _data()["sim3d_gpu"]["procedures"]["vats"]
        S = {s["name"]: s for s in v["structures"]}; N = {n["name"]: n for n in v["nodes"]}
        (x0, y0, z0), (x1, y1, z1) = S["Lig. arterioso"]["pts"]
        c = N["Ganglio 4L"]["c"]
        t = (c[1] - y0) / (y1 - y0); z_lig = z0 + t * (z1 - z0)
        # z = hacia la óptica = lateral en el hemitórax izquierdo: 4L debe quedar medial (z menor) al ligamento
        self.assertLess(c[2], z_lig - 0.003)
        # entre la AP (límite inferior) y el cayado
        ap = S["Arteria pulmonar"]; arco = S["Cayado aórtico"]
        self.assertGreater(c[1] - N["Ganglio 4L"]["r"], max(p[1] for p in ap["pts"]))
        self.assertLess(c[1], min(p[1] for p in arco["pts"]))
        # dentro de la grasa (no por debajo del suelo de la malla)
        self.assertGreaterEqual(c[2] - N["Ganglio 4L"]["r"], -1e-9)

    def test_sin_conflictos(self):
        try:
            import sys
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            from check_anatomy3d import conflicts
        except Exception as e:   # numpy/cv2 ausentes
            self.skipTest(str(e))
        self.assertEqual(conflicts("vats"), [])


class TestSleeveMembranosa(unittest.TestCase):
    def test_etiqueta_coherente_con_el_arco_membranoso(self):
        a = _data()["sim3d_gpu"]["procedures"]["uniportal"]["anastomosis"]
        col = a["colors"]; th = a["mesentery"]["theta_deg"]
        d = abs((th - col["membranosa_centro_deg"] + 180) % 360 - 180)
        if d < 5:        # el punto marcado es el centro de la pared membranosa
            self.assertNotIn("unión", a["mesentery"]["label"].lower())
            self.assertIn("membranosa", a["mesentery"]["label"].lower())
        else:            # si se marca una unión, debe estar en el borde del arco membranoso
            self.assertAlmostEqual(d, col["membranosa_arco_deg"] / 2, delta=10)


if __name__ == "__main__":
    unittest.main()
