"""EndoAnat R11: ganglios enteros bajo la superficie de la grasa (R8.2) y ejes _mapa propios por procedimiento (R8.4)."""
import json
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _data():
    with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
        return json.load(f)


class TestGangliosBajoLaGrasa(unittest.TestCase):
    def test_ningun_ganglio_asoma(self):
        try:
            sys.path.insert(0, ROOT)
            from endotrainer.sim3d.app3d import PROCEDURES, engine_of, proc_cfg
            from endotrainer.sim3d.scene import fat_top
        except Exception as e:   # numpy/cv2 ausentes
            self.skipTest(str(e))
        for p in PROCEDURES:
            if engine_of(p) != "tissue" or p == "tamis":   # la lesión de TAMIS protruye en la luz a propósito
                continue
            c = proc_cfg(p)
            for n in c.get("nodes", []):
                x, y, z = n["c"]
                with self.subTest(proc=p, ganglio=n["name"]):
                    self.assertGreaterEqual(float(fat_top(x, y, c)) - (z + n["r"]), 0.0005)
                    self.assertGreaterEqual(z - n["r"], -1e-9)

    def test_sin_conflictos(self):
        try:
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            from check_anatomy3d import conflicts
        except Exception as e:
            self.skipTest(str(e))
        for p in ("ivor_toracica", "ivor_abdominal", "hemicolectomia_der", "hemicolectomia_izq", "gastrectomia_distal"):
            self.assertEqual(conflicts(p), [], p)


class TestMapaPropio(unittest.TestCase):
    def test_procedimientos_tissue_con_mapa(self):
        try:
            sys.path.insert(0, ROOT)
            from endotrainer.sim3d.app3d import PROCEDURES, engine_of
        except Exception as e:
            self.skipTest(str(e))
        P = _data()["sim3d_gpu"]["procedures"]
        for p in PROCEDURES:
            if engine_of(p) != "tissue":
                continue
            c = P.get(p, {})
            with self.subTest(proc=p):
                self.assertIn("_mapa", c)

    def test_vats_frenico_anterior_vago_posterior(self):
        v = _data()["sim3d_gpu"]["procedures"]["vats"]
        S = {s["name"]: s for s in v["structures"]}
        # 1.3.45 (revision de orientacion de Anat): espejo x -> W - x, x = anterior (frenico) -> posterior (vago)
        xf = max(p[0] for p in S["N. frénico"]["pts"]); xv = min(p[0] for p in S["N. vago izq."]["pts"])
        self.assertLess(xf, xv)   # x = anterior -> posterior (vats._mapa)
        self.assertIn("posterior", v["_mapa"])


if __name__ == "__main__":
    unittest.main()
