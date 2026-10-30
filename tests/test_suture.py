"""Hilo de sutura (modo 1): armado/confirmacion de cada punto, espaciado, flecha (tension visual), detector HSV."""
import unittest
import numpy as np
from endotrainer import shared
from endotrainer.core.suture import SutureMonitor, demo_thread, densify, tension_label, needle_points
from endotrainer.core.camera import synthetic_frame
from endotrainer.tracking.thread import ThreadDetector
from endotrainer.core.geometry import bevel_transform

CFG = shared.data()["suture"]
N = 8


def suture_seq(n=N):
    """Fotogramas (listas de puntos normalizados) del hilo demo: aproximacion (punto ausente) y paso por cada punto."""
    planned, d, seq = needle_points(n), CFG["demo"], []
    for k in range(n):
        seq += [densify(demo_thread(planned, k - 1, d))] * d["approach_frames"]
        seq += [densify(demo_thread(planned, k, d))] * d["pass_frames"]
    return seq


def run_seq(seq, n=N):
    m, step = SutureMonitor(CFG, n), 0
    for i, pts in enumerate(seq):
        if m.update(pts, step, 1000 + 0.1 * i) and step + 1 < n:
            step += 1
    return m


class TestSuture(unittest.TestCase):
    def test_needs_arming(self):
        m = SutureMonitor(CFG, N); pts = densify(demo_thread(m.planned, 0, CFG["demo"]))
        for i in range(10):   # hilo ya presente desde el principio: no se cuenta hasta que desaparece
            self.assertIsNone(m.update(pts, 0, i))

    def test_done_after_confirm(self):
        m = SutureMonitor(CFG, N); d = CFG["demo"]
        for i in range(CFG["arm_frames"]):
            m.update(densify(demo_thread(m.planned, -1, d)), 0, i)
        recs = [m.update(densify(demo_thread(m.planned, 0, d)), 0, 10 + i) for i in range(CFG["confirm_frames"])]
        self.assertIsNone(recs[0]); self.assertIsNotNone(recs[-1]); self.assertEqual(recs[-1]["punto"], 1)

    def test_demo_full(self):
        r = run_seq(suture_seq()).report()
        self.assertEqual(r["puntos_hechos"], N)
        self.assertIn("floja", r["tension"]); self.assertIn("tensa", r["tension"])
        self.assertIn("aproximada", r["limites"])

    def test_tension_labels(self):
        self.assertEqual(tension_label(0.01, CFG), "tensa"); self.assertEqual(tension_label(0.1, CFG), "adecuada")
        self.assertEqual(tension_label(0.5, CFG), "floja"); self.assertEqual(tension_label(None, CFG), "sin datos")

    def test_detector_on_synthetic(self):
        T = bevel_transform(1280, 720, 0, False, 1.0, shared.data()["optic"]["bevel_offset"])
        poly = [T.to_px(*p) for p in demo_thread(needle_points(N), 2, CFG["demo"])]
        f = synthetic_frame(thread=poly, thread_bgr=CFG["colors"]["violeta"]["bgr_demo"])
        pts = ThreadDetector(CFG).points(f, T)
        self.assertGreater(len(pts), 100)
        P = needle_points(N)[1]
        self.assertGreater(int((np.hypot(pts[:, 0] - P[0], pts[:, 1] - P[1]) <= CFG["tolerance"]).sum()), CFG["min_pixels"])
        self.assertEqual(len(ThreadDetector(CFG, "naranja").points(f, T)), 0)


if __name__ == "__main__":
    unittest.main()
