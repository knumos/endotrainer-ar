"""Ranura (slot) del solver estable por mano mientras dura un agarre 3D.

Antes: Tissue3D.step asignaba la ranura h por orden alfabetico de las manos PRESENTES en el frame
("derecha" < "izquierda"). Si la izquierda agarraba sola (ranura 0) y luego entraba la derecha,
la derecha pasaba a la ranura 0 y las particulas agarradas (grab = 0 + 1) seguian a la punta DERECHA:
el tejido "saltaba" de pinza. Ocurre al sacar/meter un instrumento del campo (FieldSwapper v1.4.0).
"""
import importlib.util
import unittest
import numpy as np

CLOSED, OPEN = "CERRADA", "ABIERTA"


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestGraspSlotStable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from endotrainer.sim3d.app3d import Sim3D
        except Exception as e:   # noqa
            raise unittest.SkipTest(f"sim3d no disponible: {e}")
        cls.Sim3D = Sim3D

    def _setup(self):
        sim = self.Sim3D(320, 180, "test", "cpu", verbose=False)
        T = sim.tissue
        x = T.positions(); vs = np.unique(T.surface()); P = x[vs]
        top = P[np.argmax(P[:, 2])]
        far = P[np.argmax(np.linalg.norm(P[:, :2] - top[:2], axis=1))]   # superficie lejos de la izquierda
        return T, top.astype(float), far.astype(float)

    def _run(self, T, tools, n, t):
        for _ in range(n):
            T.step(1 / 60, tools, t); t += 1 / 60
        return t

    def test_left_grasp_stays_with_left_when_right_enters(self):
        T, pl, pr = self._setup()
        t = self._run(T, {"izquierda": {"pos": pl, "jaw": OPEN}}, 3, 0.0)
        t = self._run(T, {"izquierda": {"pos": pl, "jaw": CLOSED}}, 3, t)
        self.assertIn("izquierda", T.grab, "no hubo agarre con la izquierda sola")
        idx = T.grab["izquierda"]["idx"]
        # entra la derecha (abierta, lejos) y la izquierda sigue cerrada en el mismo sitio
        t = self._run(T, {"izquierda": {"pos": pl, "jaw": CLOSED}, "derecha": {"pos": pr, "jaw": OPEN}}, 20, t)
        self.assertIn("izquierda", T.grab)
        c = T.positions()[idx].mean(0)
        d_left = float(np.linalg.norm(c[:2] - pl[:2])); d_right = float(np.linalg.norm(c[:2] - pr[:2]))
        self.assertLess(d_left, 0.005, f"el tejido agarrado se fue de la pinza izquierda ({d_left * 1000:.1f} mm)")
        self.assertGreater(d_right, d_left)

    def test_two_hands_from_start_unchanged(self):
        """Con las dos manos presentes desde el principio la asignacion es la de siempre (derecha 0, izquierda 1)."""
        T, pl, pr = self._setup()
        both = lambda jl, jr: {"izquierda": {"pos": pl, "jaw": jl}, "derecha": {"pos": pr, "jaw": jr}}
        t = self._run(T, both(OPEN, OPEN), 3, 0.0)
        t = self._run(T, both(CLOSED, CLOSED), 3, t)
        for hand in ("izquierda", "derecha"):
            if hand in T.grab:
                self.assertEqual(T.grab[hand]["h"], {"derecha": 0, "izquierda": 1}[hand])


if __name__ == "__main__":
    unittest.main()
