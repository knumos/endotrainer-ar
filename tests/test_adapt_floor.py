"""Calidad adaptativa: el suelo de subpasos depende del preset (alta/ultra no bajan a min_substeps -> tets invertidos)."""
import types
import unittest


class TestAdaptFloor(unittest.TestCase):
    def setUp(self):
        try:
            from endotrainer.sim3d.app3d import adapt_floor, Sim3D, proc_cfg
        except Exception as e:      # numpy/cv2/taichi ausentes
            self.skipTest(str(e))
        self.adapt_floor, self.Sim3D, self.proc_cfg = adapt_floor, Sim3D, proc_cfg

    def test_valores(self):
        f = self.adapt_floor
        self.assertEqual(f(24, 10), 17)    # ultra
        self.assertEqual(f(20, 10), 14)    # alta
        self.assertEqual(f(14, 10), 10)    # media: igual que antes
        self.assertEqual(f(10, 10), 10)    # baja
        self.assertEqual(f(6, 10), 10)     # test: < min_substeps, _adapt no baja nunca
        self.assertEqual(f(24, 10, 0.0), 10)   # min_substeps_frac 0 = comportamiento anterior

    def _fake(self, nominal, sim_ms):
        c = self.proc_cfg("pelvis")
        t = types.SimpleNamespace(substeps=nominal, sim_ms=[sim_ms])
        return types.SimpleNamespace(tissue=t, c=c, max_sub=nominal, _slow=0, _fast=0)

    def test_adapt_no_baja_del_suelo(self):
        for nominal, floor in ((24, 17), (20, 14), (14, 10), (10, 10)):
            s = self._fake(nominal, 1e3)            # siempre lento
            for _ in range(2000):
                self.Sim3D._adapt(s)
            self.assertEqual(s.tissue.substeps, floor, nominal)

    def test_adapt_sube_hasta_nominal(self):
        s = self._fake(24, 1e3)
        for _ in range(400):
            self.Sim3D._adapt(s)
        s.tissue.sim_ms = [0.0]                     # rapido otra vez
        for _ in range(120 * 10):
            self.Sim3D._adapt(s)
        self.assertEqual(s.tissue.substeps, 24)

    def test_alta_en_el_suelo_sin_inversiones(self):
        """pelvis alta asentada a 20 subpasos y luego 30 frames en el suelo (14): 0 tets invertidos (a 10: decenas)."""
        try:
            import numpy as np
            from endotrainer.sim3d import backend
            backend.init(["cpu"], verbose=False)
            from endotrainer.sim3d.scene import Scene
            from endotrainer.sim3d.xpbd import XPBDSolver
        except Exception as e:
            self.skipTest(str(e))
        g = self.proc_cfg("pelvis"); n0 = int(g["presets"]["alta"]["substeps"])
        sc = Scene(g, "alta"); s = XPBDSolver(sc, g); bad = 0
        for _ in range(20):
            s.step(g["dt"], n0)
        for _ in range(30):
            s.step(g["dt"], self.adapt_floor(n0, g["min_substeps"])); P = s.positions()[sc.T]
            J = np.linalg.det(np.stack([P[:, k] - P[:, 0] for k in (1, 2, 3)], -1)) / 6 / sc.vol
            bad = max(bad, int((J <= 0).sum()))
        self.assertEqual(bad, 0)


if __name__ == "__main__":
    unittest.main()
