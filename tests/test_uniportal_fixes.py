"""phys/uniportal-fixes: mano desplazada determinista (derecha) e histeresis temporal del recuento de choques de ejes."""
import importlib.util
import unittest
import numpy as np

try:
    from endotrainer.sim3d import app3d
except Exception as e:   # noqa
    app3d = None


@unittest.skipIf(app3d is None, "sim3d no disponible")
@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestUniportalFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = app3d.Sim3D(640, 360, "baja", "cpu", verbose=False, procedure="uniportal")
        cls.a = np.array([0.05, 0.035, 0.01])

    def setUp(self):
        S = self.S; S.port_hits = 0; S.port_conflict_s = 0.0; S._port_in = False; S._port_last_hit = -1e9

    def tools(self, order):
        a = self.a; d = {"izquierda": {"pos": a + [0.02, 0, 0.01]}, "derecha": {"pos": a + [0.0, 0, 0.0]}}
        return {k: {"pos": np.array(d[k]["pos"], float)} for k in order}

    def test_right_hand_moves_regardless_of_order(self):
        for order in (("izquierda", "derecha"), ("derecha", "izquierda")):
            self.setUp(); t = self.tools(order); l0 = t["izquierda"]["pos"].copy(); r0 = t["derecha"]["pos"].copy()
            self.S._port_collide(t, 1 / 60, 1.0)
            np.testing.assert_array_equal(t["izquierda"]["pos"], l0)
            self.assertGreater(np.linalg.norm(t["derecha"]["pos"] - r0), 1e-5, order)

    def test_grazing_counts_once(self):
        now = 1.0
        for k in range(12):                          # roce que parpadea: contacto / libre cada frame (60 fps)
            t = self.tools(("izquierda", "derecha")) if k % 2 == 0 else {"izquierda": {"pos": self.a + [0.02, 0, 0.01]}}
            self.S._port_collide(t, 1 / 60, now); now += 1 / 60
        self.assertEqual(self.S.port_hits, 1)

    def test_new_hit_after_rearm(self):
        self.S._port_collide(self.tools(("izquierda", "derecha")), 1 / 60, 1.0)
        self.S._port_collide({"izquierda": {"pos": self.a + [0.02, 0, 0.01]}}, 1 / 60, 1.0 + app3d.PORT_REARM_S + 0.01)
        self.S._port_collide(self.tools(("izquierda", "derecha")), 1 / 60, 1.0 + app3d.PORT_REARM_S + 0.03)
        self.assertEqual(self.S.port_hits, 2)


if __name__ == "__main__":
    unittest.main()
