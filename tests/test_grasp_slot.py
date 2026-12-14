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


    def test_reentry_closed_never_interpolates_from_sentinel(self):
        """Inspect every predict substep: checking only the final frame hides the yank."""
        T, pl, _ = self._setup()
        T.step(1 / 60, {"izquierda": {"pos": pl, "jaw": OPEN}}, 0.0)
        T.step(1 / 60, {}, 1 / 60)
        self.assertIsNone(T.jaw["izquierda"])
        self.assertLess(T.solver.tip.to_numpy()[0, 0], -5)
        # Seed a new grasp at the solver boundary; jaw reset is a separate guard.
        T._try_grasp("izquierda", 0, pl, T.positions(), 2 / 60)
        self.assertIn("izquierda", T.grab)
        center = T.grab["izquierda"]["center"]
        predict = T.solver._predict
        snapshots = []

        def observe(*args):
            predict(*args)
            snapshots.append(T.solver.positions())

        T.solver._predict = observe
        try:
            T.solver.step(1 / 60, T.substeps, [center, None], [0, 0])
        finally:
            T.solver._predict = predict
        self.assertIn("izquierda", T.grab)
        idx = T.grab["izquierda"]["idx"]
        self.assertEqual(len(snapshots), T.substeps)
        for x in snapshots:
            self.assertTrue(np.isfinite(x).all())
            self.assertLess(float(np.max(np.linalg.norm(x[idx] - pl, axis=1))), 0.05)
        np.testing.assert_allclose(T.solver.tip_prev.to_numpy()[0], center, atol=1e-7)

    def test_anastomosis_reserved_left_slot_survives_right_entry(self):
        from endotrainer.sim3d.bowel import Anastomosis3D, OPEN as BOPEN
        from endotrainer.sim3d.app3d import cfg3d
        from endotrainer.sim3d import backend
        backend.init(["cpu"], verbose=False)     # el modulo solo (sin Sim3D previo) no tenia taichi inicializado
        A = Anastomosis3D(cfg3d(), "test")
        pl, pr = A.scene.X[0].copy(), A.scene.X[-1].copy()
        A.step(1 / 60, {"izquierda": {"pos": pl, "jaw": BOPEN}})
        # Reserve an existing grasp exactly as _slots consumes it. Anastomosis
        # currently drives needle/thread rather than creating tissue grabs itself.
        A.grab["izquierda"] = {"h": 0}
        tools = {"izquierda": {"pos": pl, "jaw": BOPEN},
                 "derecha": {"pos": pr, "jaw": BOPEN}}
        self.assertEqual(dict((hand, h) for h, (hand, _) in A._slots(tools)),
                         {"izquierda": 0, "derecha": 1})
        A.step(1 / 60, tools)
        np.testing.assert_allclose(A.solver.tip.to_numpy()[0], pl, atol=1e-7)
        np.testing.assert_allclose(A.solver.tip.to_numpy()[1], pr, atol=1e-7)
        self.assertEqual(A.grab["izquierda"]["h"], 0)

    def test_slot_owner_change_does_not_sweep(self):
        """v1.3.19 [01] + Tissue3D._slots: al perderse la derecha la izquierda pasa de la ranura 1 a la 0 y la ranura 0
        interpolaba desde la ultima punta DERECHA hasta la IZQUIERDA, barriendo el tejido entre ambas pinzas (9 nov 2026).
        v1.3.20: al cambiar de dueno, tip_prev = tip."""
        T, pl, pr = self._setup()
        both = {"izquierda": {"pos": pl, "jaw": OPEN}, "derecha": {"pos": pr, "jaw": OPEN}}
        t = self._run(T, both, 3, 0.0)
        np.testing.assert_allclose(T.solver.tip.to_numpy()[0], pr, atol=1e-6)        # derecha en la ranura 0
        collide = T.solver._collide_update; seen = []

        def observe(dt, a):
            seen.append(T.solver.tip_prev.to_numpy()[0].copy())
            collide(dt, a)

        T.solver._collide_update = observe
        try:
            T.step(1 / 60, {"izquierda": {"pos": pl, "jaw": OPEN}}, t)                  # derecha perdida
        finally:
            T.solver._collide_update = collide
        self.assertTrue(seen)
        for tp in seen:
            np.testing.assert_allclose(tp, pl, atol=1e-6, err_msg="la ranura 0 interpola desde la punta derecha")
        # y al volver la derecha a la ranura 0 tampoco barre desde la izquierda
        T.step(1 / 60, both, t + 1 / 60)
        np.testing.assert_allclose(T.solver.tip_prev.to_numpy()[0], pr, atol=1e-6)
        np.testing.assert_allclose(T.solver.tip_prev.to_numpy()[1], pl, atol=1e-6)

    def test_position_cache_invalidated_on_reset_and_step(self):
        T, pl, _ = self._setup()
        first = T.positions()
        self.assertIs(T.positions(), first)
        T.step(1 / 60, {"izquierda": {"pos": pl, "jaw": OPEN}})
        self.assertIsNot(T.positions(), first)
        previous = T.positions()
        T.reset()
        self.assertIsNot(T.positions(), previous)
        ref = T.solver.xh.to_numpy() if hasattr(T.scene, "home_k") else T.scene.X     # 1.3.64: soporte ON asienta el reposo en reset
        np.testing.assert_allclose(T.positions(), ref, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
