"""Antirrebote temporal del cierre y retencion acotada por oclusion (phys/grasp-debounce)."""
import importlib.util
import unittest
from endotrainer import shared
from endotrainer.core.grasp import GraspMonitor, OPEN, CLOSED, DEBOUNCE_S, OCCLUSION_HOLD_S

# secuencia temporal de EndoPhys (phys/web-debounce 0c8df42): rebote, cierre a 60 fps, oclusion < tope y > tope
TIMED_SEQ = ([[0.0, 0.09], [0.1, 0.01], [0.13, 0.09]] + [[0.2 + i / 60, 0.01] for i in range(8)]
             + [[0.35 + i * 0.05, None] for i in range(4)] + [[0.55, 0.02]]
             + [[0.6 + i * 0.05, None] for i in range(8)] + [[1.05, 0.09], [1.1, 0.09]])


def run(seq, **over):
    """seq: [(t, apertura|None)] -> (estados, monitor)"""
    g = GraspMonitor({**shared.data()["grasp"], **over}); out = []
    for t, o in seq:
        g.update({"izquierda": o}, {}, [], None, t); out.append(g.state["izquierda"])
    return out, g


class TestDebounce(unittest.TestCase):
    def test_thresholds_unchanged(self):
        g = GraspMonitor(shared.data()["grasp"])
        self.assertEqual(g.thresholds("izquierda"), (0.035, 0.06))
        self.assertAlmostEqual(DEBOUNCE_S, 0.08); self.assertLessEqual(OCCLUSION_HOLD_S, 0.3)

    def test_close_needs_80ms(self):
        seq = [(0.0, 0.09)] + [(0.1 + i / 60, 0.01) for i in range(8)]   # 60 fps, cerrada desde t=0.1
        s, g = run(seq)
        t_closed = next(t for (t, _), st in zip(seq, s) if st == CLOSED)
        self.assertAlmostEqual(t_closed - 0.1, 5 / 60, places=6)        # primer frame con >= 80 ms
        self.assertEqual(g.grasps["izquierda"], 1)

    def test_time_based_not_frame_based(self):
        s30, _ = run([(0.0, 0.09), (0.1, 0.01), (0.1 + 1 / 30, 0.01), (0.1 + 2 / 30, 0.01), (0.1 + 3 / 30, 0.01)])
        self.assertEqual(s30, [OPEN, OPEN, OPEN, OPEN, CLOSED])          # 30 fps: 3 frames (100 ms)

    def test_brief_flicker_rejected(self):
        s, g = run([(0.0, 0.09), (0.1, 0.01), (0.13, 0.09), (0.16, 0.09), (0.3, 0.09)])
        self.assertNotIn(CLOSED, s); self.assertEqual(g.grasps.get("izquierda", 0), 0)

    def test_debounce_zero_is_legacy(self):
        s, _ = run([(0.0, 0.09), (0.1, 0.01)], close_debounce_s=0.0)
        self.assertEqual(s, [OPEN, CLOSED])

    def _closed(self):
        return [(0.0, 0.09)] + [(0.1 + i * 0.05, 0.01) for i in range(4)]   # cerrada en t=0.2

    def test_occlusion_hold_within_cap(self):
        seq = self._closed() + [(0.3 + i * 0.05, None) for i in range(5)]   # perdida 0.3..0.5 (<0.3 s)
        s, g = run(seq)
        self.assertTrue(all(x == CLOSED for x in s[5:])); self.assertTrue(g.holding["izquierda"])
        s2, g2 = run(seq + [(0.55, 0.01)])                 # reaparece cerrada: no cuenta un agarre nuevo
        self.assertEqual(s2[-1], CLOSED); self.assertEqual(g2.grasps["izquierda"], 1)

    def test_forced_release_after_cap(self):
        seq = self._closed() + [(0.3 + i * 0.05, None) for i in range(8)]   # 0.3..0.65 >= 0.3 s
        s, g = run(seq)
        self.assertEqual(s[-1], None); self.assertFalse(g.holding["izquierda"])
        self.assertEqual(s[5:11], [CLOSED] * 6)

    def test_cap_is_enforced(self):
        g = GraspMonitor({**shared.data()["grasp"], "occlusion_hold_s": 5.0})
        self.assertLessEqual(g.hold_s, 0.3)

    def test_reacquire_open_releases(self):
        seq = self._closed() + [(0.3, None), (0.35, None), (0.4, 0.09)]
        s, _ = run(seq)
        self.assertEqual(s[-1], OPEN)

    def test_lost_while_open_is_none(self):
        s, _ = run([(0.0, 0.09), (0.05, None)])
        self.assertEqual(s, [OPEN, None])


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestSim3DOcclusion(unittest.TestCase):
    """Camino 3D: al perderse el marcador tras el tope el tejido se suelta (nunca queda pegado)."""
    def test_release_after_cap_3d(self):
        try:
            from endotrainer.sim3d.app3d import Sim3D
            from endotrainer.sim3d import backend
            from endotrainer.core.camera import synthetic_frame
        except Exception as e:   # noqa
            self.skipTest(f"sim3d no disponible: {e}")
        import yaml, numpy as np
        sim = Sim3D(640, 360, "baja", "cpu", verbose=False); sim.mode = "virtual"
        R0, t0 = sim.scope.pose(); x = sim.tissue.positions(); vs = np.unique(sim.tissue.surface())
        top = x[vs][np.argmax(x[vs][:, 2])]                # punto de superficie mas alto (visible)
        q = sim.K @ (R0 @ top + t0); px = (float(q[0] / q[2]), float(q[1] / q[2]))
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim.setup_tracking(DEFAULT_MARKERS, {"smoothing": 0.0, "hold_frames": 0})
        hand = "izquierda"
        # sustituimos el tracker por uno guionizado (sin camara): apertura y punta controladas
        class FakeTr:
            def __init__(s): s.opening = {hand: 0.2 * 180, "derecha": None}; s.pt = px
            def update(s, *a, **k): return []
            def tips(s, dets): return {hand: s.pt, "derecha": None}
            def opening_units(s, o, unit): return None if o is None else o / unit   # interfaz tras jaw_scale_norm (OFF)
        tr = FakeTr(); sim.tracker = tr
        raw = np.zeros((360, 640, 3), np.uint8); t = 0.0
        for i in range(30):                         # abierta
            sim.frame(raw, t); t += 1 / 30
        tr.opening[hand] = 0.0
        for i in range(15):                         # cerrada > 80 ms -> agarre
            sim.frame(raw, t); t += 1 / 30
        if hand not in sim.tissue.grab:
            self.fail("no hubo agarre en el camino 3D")
        tr.pt = None; tr.opening[hand] = None
        sim.frame(raw, t); t += 0.1
        self.assertIn(hand, sim.tissue.grab)          # oclusion breve: sigue agarrado
        for i in range(10):
            sim.frame(raw, t); t += 0.1
        self.assertNotIn(hand, sim.tissue.grab)       # tras el tope: suelto


if __name__ == "__main__":
    unittest.main()
