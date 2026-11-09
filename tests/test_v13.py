"""v1.3.0: Ivor Lewis (abdominal, toracica, anastomosis) y hemicolectomias D2 (dcha., izq., anastomosis ileocolica)."""
import gc
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False

DISEC = ["ivor_abdominal", "ivor_toracica", "hemicolectomia_der", "hemicolectomia_izq", "gastrectomia_distal", "resection_anterior_baja"]
SUT = ["ivor_anastomosis", "anastomosis_ileocolica", "anastomosis_gastroyeyunal", "anastomosis_colorrectal"]


@unittest.skipUnless(HAVE, "taichi")
class TestV13(unittest.TestCase):
    def test_anatomia_sin_conflictos(self):
        from check_anatomy3d import conflicts, clearances
        for p in DISEC:
            self.assertEqual(conflicts(p), [], p)
            crit = [s for s in app3d.proc_cfg(p)["structures"] if s["critical"]]
            self.assertGreaterEqual(len(crit), 4, p)

    def test_d2_jsccr(self):
        """D2 = pericolicos (2x1) + intermedios (2x2); sin principales (2x3 = D3)."""
        for p in ("hemicolectomia_der", "hemicolectomia_izq"):
            st = [n["name"].split()[1].split("-")[0] for n in app3d.proc_cfg(p)["nodes"]]
            self.assertTrue(all(s[-1] in "12" for s in st), st)
            self.assertTrue(any(s[-1] == "1" for s in st) and any(s[-1] == "2" for s in st))
            self.assertIn("JSCCR", app3d.proc_cfg(p)["_fuentes"])

    def _reinit_taichi(self):
        """Libera campos nativos de Taichi acumulados en el suite (ReposoTodos + DISEC)."""
        import taichi as ti
        from endotrainer.sim3d import backend
        ti.reset()
        backend._ACTIVE = None
        backend.init(["cpu"], verbose=False)

    def test_diseccion_estable_y_alerta(self):
        from endotrainer.sim3d.tissue import Tissue3D
        for p in DISEC:
            self._reinit_taichi()
            c = app3d.proc_cfg(p); T = Tissue3D(c, "baja")
            self.assertEqual(len({int(n) for n in T.scene.node_of_tet if n >= 0}), len(c["nodes"]), p)
            s = [x for x in c["structures"] if x["critical"]][0]; q = np.asarray(s["pts"]); q = (q[0] + q[-1]) / 2
            for i in range(20):
                T.step(1 / 30, {"izquierda": {"pos": q + [0, 0, s["radius"] + 0.001], "jaw": 1.0, "cautery": False}}, i / 30)
            self.assertTrue(np.isfinite(T.positions()).all(), p)
            self.assertGreaterEqual(T.invasions, 1, p)
            del T
            gc.collect()

    def test_suturas_con_nudo(self):
        from endotrainer.sim3d.bowel import Anastomosis3D
        for p in SUT:
            self._reinit_taichi()
            c = app3d.proc_cfg(p); A = Anastomosis3D(c, "baja")
            self.assertEqual(A.scene.segment, c["anastomosis"]["segment"])
            self.assertTrue(np.isfinite(A.positions()).all())
            del A
            gc.collect()
