"""Pruebas del simulador 3D (requieren taichi; se omiten si no esta instalado). Ejecutar con .venv_gpu."""
import unittest
import numpy as np
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False


def jmin(X, T):
    a, b, c, d = (X[T[:, i]] for i in range(4))
    return float(np.min(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)))


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestPelvis3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.tissue import Tissue3D
        cls.c = app3d.cfg3d(); cls.t = Tissue3D(cls.c, "baja")

    def test_reposo_sin_inversiones(self):
        s = self.t.scene; X0 = s.X.copy(); sign = np.sign(jmin(X0, s.T) or 1)
        for _ in range(60):
            self.t.step(1 / 60, {})
        X = self.t.solver.positions()
        self.assertTrue(np.isfinite(X).all())
        self.assertLess(np.max(np.abs(X - X0)), 0.01)          # hundimiento en reposo < 1 cm
        self.assertGreater(jmin(X, s.T) * sign, 0)              # ningun tetraedro invertido
        self.assertIn("diseccion_3d", {"diseccion_3d": self.t.report()} if "tets" in self.t.report() else self.t.report())


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestAnastomosis3D(unittest.TestCase):
    def setUp(self):
        from endotrainer.sim3d.bowel import Anastomosis3D
        self.A = Anastomosis3D(app3d.cfg3d(), "test")

    def run_(self, n, hand, pos, jaw):
        for _ in range(n):
            self.A.step(1 / 60, {hand: {"pos": pos, "jaw": jaw}})

    def stitch(self, k):
        from endotrainer.sim3d.bowel import OPEN, CLOSED
        for q in "AB":
            p = self.A.plan[k][q]
            self.run_(2, "izquierda", p, OPEN); self.run_(50, "izquierda", p, CLOSED); self.run_(2, "izquierda", p, OPEN)

    def test_pared_y_segmento(self):
        r = self.A.report()["anastomosis_3d"] if "anastomosis_3d" in self.A.report() else self.A.report()
        self.assertEqual(r["segmento"], "delgado"); self.assertAlmostEqual(r["pared_mm"], 2.0, 1)

    def test_reposo_estable(self):
        X0 = self.A.solver.positions()
        self.run_(60, "izquierda", np.array([0.0, 0.0, 0.2]), 0.0)
        self.assertLess(np.max(np.abs(self.A.solver.positions() - X0)), 0.004)

    def test_punto_transmural_y_borde_mesenterico(self):
        self.stitch(0)
        self.assertEqual(len(self.A.anchors), 2)
        r = self.A.report(); r = r.get("anastomosis_3d", r)
        p = r["por_punto"][0]
        self.assertTrue(p["transmural"]); self.assertFalse(p["pared_posterior"])
        self.assertTrue(r["borde_mesenterico_cerrado"])

    def test_tension_sin_oscilacion(self):
        from endotrainer.sim3d.bowel import OPEN, CLOSED
        self.stitch(0)
        last = self.A._anchor_pos(self.A.anchors[-1]); u = np.array([0, -0.5, 0.85]); u /= np.linalg.norm(u)
        self.run_(2, "derecha", last + u * 0.006, OPEN)
        Ts = []
        for _ in range(40):
            self.A.step(1 / 60, {"derecha": {"pos": last + u * 0.014, "jaw": CLOSED}}); Ts.append(self.A.tension)
        tail = np.array(Ts[-15:])
        self.assertGreater(tail.mean(), 0.1)
        self.assertLess(np.max(np.abs(np.diff(tail))), 0.5)     # sin saltos 6 N <-> 0 entre cuadros
        self.assertLessEqual(tail.max(), self.A.a["pullthrough_N"] + 1e-6)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestAR(unittest.TestCase):
    def test_display_to_source_identidad(self):
        from endotrainer.sim3d.ar import display_to_source
        q = display_to_source((640, 360), 1280, 720, 0.0)
        self.assertAlmostEqual(q[0], 640, 3); self.assertAlmostEqual(q[1], 360, 3)


if __name__ == "__main__":
    unittest.main()
