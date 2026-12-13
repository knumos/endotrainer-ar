"""Pinza abierta/cerrada: tracker de dos mordazas, histeresis, agarres y 'pinza sobre estructura critica'."""
import unittest
import yaml
from endotrainer import shared
from endotrainer.core.app import State, render
from endotrainer.core.camera import synthetic_frame
from endotrainer.core.grasp import GraspMonitor, OPEN, CLOSED
from endotrainer.tracking import ColorMarkerTracker

HYST_SEQ = [0.08, 0.05, 0.04, 0.03, 0.04, 0.05, 0.07, 0.05, 0.02, None, 0.02, 0.09]


def hyst_states(seq, dt=0.1, **over):
    # sin antirrebote ni retencion por oclusion = logica de histeresis v1.3.0 (umbrales sin cambios)
    over = {"close_debounce_s": 0.0, "occlusion_hold_s": 0.0, **over}
    g = GraspMonitor({**shared.data()["grasp"], **over}); out = []
    for i, o in enumerate(seq):
        g.update({"izquierda": o}, {}, [], None, i * dt); out.append(g.state["izquierda"])
    return out, g


class TestGrasp(unittest.TestCase):
    def test_tracker_measures_jaw_opening(self):
        tr = ColorMarkerTracker(smoothing=0.0, jaw={"tip_mode": "centroide"})   # 1.3.49: estas pruebas miden el CENTROIDE (la punta distal es nueva por defecto)
        for op, lo, hi in ((40, 34, 46), (0, -0.1, 0.1)):
            f = synthetic_frame(1280, 720, tips={"izquierda": (600, 380, op), "derecha": (900, 400)})
            tr.update(f, max_jaw_px=108)
            self.assertTrue(lo <= tr.opening["izquierda"] <= hi, (op, tr.opening))
            self.assertAlmostEqual(tr.opening["derecha"], 0.0)
            self.assertLess(abs(tr.state["izquierda"][0] - 600) + abs(tr.state["izquierda"][1] - 380), 4)

    def test_hysteresis(self):
        s, g = hyst_states(HYST_SEQ)
        self.assertEqual(s, [OPEN, OPEN, OPEN, CLOSED, CLOSED, CLOSED, OPEN, OPEN, CLOSED, None, CLOSED, OPEN])
        self.assertEqual(g.grasps["izquierda"], 2)       # re-detectar cerrada tras perderla no cuenta
        self.assertAlmostEqual(g.closed_time["izquierda"], 0.2, places=6)

    def test_calibration(self):
        g = GraspMonitor(shared.data()["grasp"])
        r = g.calibrate({"izquierda": 0.01, "derecha": 0.0}, {"izquierda": 0.11, "derecha": 0.005})
        self.assertEqual(list(r), ["izquierda"]); self.assertAlmostEqual(r["izquierda"][0], 0.045); self.assertAlmostEqual(r["izquierda"][1], 0.075)
        with self.assertRaises(ValueError):
            g.calibrate({"izquierda": 0.05}, {"izquierda": 0.055})

    def test_pipeline_grasp_on_critical(self):
        st = State(yaml.safe_load(open("config.yaml.example", encoding="utf-8"))); st.mode = 2; T = st.transform(1280, 720)
        ure = next(s for s in st.modes[2].anatomy if s.name.startswith("Uréter"))
        free, crit = T.to_px(-0.05, 0.32), T.to_px(*ure.pts[2])  # punto libre lejos del nuevo trayecto del ureter
        now = 0.0
        for p, op in [(free, 50), (free, 0), (free, 50), (crit, 50), (crit, 0), (crit, 0)]:
            for _ in range(3):
                render(synthetic_frame(1280, 720, tips={"izquierda": (p[0], p[1], op)}), st, 0, "", now); now += 0.1
        g = st.grasp
        self.assertEqual(g.grasps.get("izquierda"), 2)
        self.assertEqual(g.critical, 1); self.assertIn("Uréter (no-go)", g.per_structure)
        self.assertEqual(st.grasp.state["izquierda"], CLOSED)
        rep = st.session.report(st, st.alerts)
        self.assertEqual(rep["pinza"]["pinza_sobre_critica_total"], 1)


if __name__ == "__main__":
    unittest.main()
