"""Hemicolectomías por fases: mecanismos APROXIMADOS, sin resección ni clips."""
import unittest
import numpy as np
try:
    import taichi
    from endotrainer.sim3d import backend, app3d
    backend.init(["cpu"], verbose=False)
    from endotrainer.sim3d.tissue import Tissue3D, OPEN
    HAVE = True
except ImportError:
    HAVE = False

HEMIS = ("hemicolectomia_der", "hemicolectomia_izq")


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestLigation(unittest.TestCase):
    def setUp(self):
        self.t = Tissue3D(app3d.proc_cfg(HEMIS[0]), "baja")
        self.v = next(s for s in self.t.scene.structures if s.get("ligate"))
        self.p = np.asarray(self.v["pts"][-1]) + [0, 0, self.v["radius"]]

    def energy(self, n=10):
        for i in range(n):
            self.t._ligate("izquierda", self.p, True, (i + 1) / 30, 1 / 30)

    def test_sustained_energy_and_report(self):
        self.energy(1)
        self.assertEqual(self.t.vasos_ligados, {})
        self.energy(10)
        self.assertIn(self.v["name"], self.t.report()["vasos_ligados"])
        self.assertEqual(self.t.report()["pediculos_total"], 4)
        self.t.reset()
        self.assertEqual(self.t.vasos_ligados, {})

    def test_single_long_frame_not_enough(self):
        self.t._ligate("izquierda", self.p, True, 5, 5)
        self.assertFalse(self.t.vasos_ligados)

    def test_interruption_resets(self):
        self.energy(5)
        self.t._ligate("izquierda", self.p, False, .2, 1 / 30)
        self.energy(5)
        self.assertFalse(self.t.vasos_ligados)
        self.t._ligate("izquierda", self.p, True, 2, 1 / 30)
        self.assertLess(self.t._ligation_hold["izquierda"][1], .1)

    def test_critical_energy_warning_and_invasion(self):
        # Surface-contact point in the existing critical thermal zone.
        v = self.t.scene.structures[0]
        x = self.t.positions()[np.unique(self.t.surface())]
        from endotrainer.sim3d.scene import poly_dist
        q = x[np.argmin(np.abs(poly_dist(x, v["pts"]) - v["radius"]))]
        for i in range(12):
            self.t._ligate("izquierda", q, True, i / 30, 1 / 30)
            self.t._clear_and_energy("izquierda", q, OPEN, True, i / 30, 1 / 30)
            self.t._alerts("izquierda", q, i / 30)
        self.assertFalse(self.t.vasos_ligados)
        self.assertGreater(self.t.thermal, 0)
        self.assertGreater(self.t.invasions, 0)

    def test_preserved_vessels_never_ligate(self):
        for proc in HEMIS:
            t = Tissue3D(app3d.proc_cfg(proc), "baja")
            for s in t.scene.structures:
                if s.get("critical"):
                    for i in range(12):
                        t._ligate("izquierda", np.asarray(s["pts"][0]), True, i / 30, 1 / 30)
            self.assertFalse(t.vasos_ligados)
