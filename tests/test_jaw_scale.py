"""phys/jaw-scale-norm: apertura independiente de escala (flag OFF por defecto) y proxy visual de giro."""
import math
import unittest
import numpy as np
import cv2
import yaml
from endotrainer import shared
from endotrainer.core.app import State, jaw_calibration_step
from endotrainer.core.grasp import GraspMonitor
from endotrainer.tracking.color_marker import ColorMarkerTracker, grasp_cfg, tracker_kwargs, SCALE_NORM_GRASP

MK = {"izquierda": {"lower": [80, 100, 100], "upper": [100, 255, 255]}}
CYAN = cv2.cvtColor(np.uint8([[[90, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()


def jaws(scale=1.0, sep=40, ang=0.0, r2=None, w=640, h=480):
    img = np.zeros((h, w, 3), np.uint8); r = int(8 * scale); c = np.array([w / 2, h / 2])
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]) * sep * scale / 2
    cv2.circle(img, tuple(int(v) for v in c - u), r, CYAN, -1)
    cv2.circle(img, tuple(int(v) for v in c + u), int(r2 * scale) if r2 else r, CYAN, -1)
    return img


class TestFlagOff(unittest.TestCase):
    def test_defaults_off_and_identical(self):
        kw = tracker_kwargs(yaml.safe_load(open("config.yaml.example", encoding="utf-8")).get("tracking"))
        self.assertEqual(kw["scale_norm"], False); self.assertEqual(kw["roll_proxy"], False)
        base = shared.data()["grasp"]
        self.assertIs(grasp_cfg(base, {}), base)
        st = State(yaml.safe_load(open("config.yaml.example", encoding="utf-8")))
        self.assertEqual(st.grasp.thresholds("izquierda"), (base["close_threshold"], base["open_threshold"]))
        self.assertFalse(st.tracker.scale_norm)

    def test_off_opening_in_px_scales_with_distance(self):
        a, b = ColorMarkerTracker(MK, smoothing=0.0), ColorMarkerTracker(MK, smoothing=0.0)
        a.update(jaws(1.0)); b.update(jaws(2.0))
        self.assertAlmostEqual(b.opening["izquierda"] / a.opening["izquierda"], 2.0, delta=0.1)
        self.assertEqual(a.opening_units(40.0, 2.0), 20.0)
        self.assertIsNone(a.roll["izquierda"])

    def test_off_keeps_dissimilar_second_blob(self):
        t = ColorMarkerTracker(MK, smoothing=0.0); t.update(jaws(2.0, r2=4.5))   # area ~0.32x: v1.3.0 la acepta
        self.assertGreater(t.opening["izquierda"], 60)


class TestFlagOn(unittest.TestCase):
    def test_scale_invariant(self):
        vals = []
        for s in (1.0, 1.5, 2.0, 2.5):   # blobs muy pequenos (<8 px) se sesgan por la apertura morfologica 5x5
            t = ColorMarkerTracker(MK, smoothing=0.0, scale_norm=True); t.update(jaws(s)); vals.append(t.opening["izquierda"])
        self.assertLess((max(vals) - min(vals)) / np.mean(vals), 0.1, vals)

    def test_rejects_dissimilar_second_blob(self):
        t = ColorMarkerTracker(MK, smoothing=0.0, scale_norm=True); t.update(jaws(2.0, r2=4.5))
        self.assertEqual(t.opening["izquierda"], 0.0)

    def test_open_closed_vs_thresholds(self):
        g = GraspMonitor(grasp_cfg(shared.data()["grasp"], {"jaw_scale_norm": True}))
        c, o = g.thresholds("izquierda")
        self.assertEqual((c, o), (SCALE_NORM_GRASP["close_threshold"], SCALE_NORM_GRASP["open_threshold"]))
        t = ColorMarkerTracker(MK, smoothing=0.0, scale_norm=True)
        t.update(jaws(1.5, sep=60)); self.assertGreater(t.opening["izquierda"], o)
        t.update(jaws(1.5, sep=8)); self.assertLess(t.opening["izquierda"], c)   # blobs fundidos -> 0

    def test_jaw_calibration_still_works(self):
        cfg = yaml.safe_load(open("config.yaml.example", encoding="utf-8")); cfg["tracking"]["jaw_scale_norm"] = True
        st = State(cfg); self.assertTrue(st.tracker.scale_norm)
        jaw_calibration_step(st); st.openings = {"izquierda": 0.0, "derecha": None}
        jaw_calibration_step(st); st.openings = {"izquierda": 3.0, "derecha": None}
        jaw_calibration_step(st)
        lo, hi = st.grasp.thresholds("izquierda")
        self.assertAlmostEqual(lo, 0.35 * 3.0); self.assertAlmostEqual(hi, 0.65 * 3.0)
        self.assertTrue(st.msg.startswith("Pinza calibrada"))

    def test_roll_proxy(self):
        for ang in (0, 30, 90, 135):
            t = ColorMarkerTracker(MK, smoothing=0.0, roll_proxy=True); t.update(jaws(1.5, ang=ang))
            self.assertLess(abs(((t.roll["izquierda"] - ang) + 90) % 180 - 90), 3, (ang, t.roll))
        out = t.draw(jaws(1.5), [])
        self.assertEqual(out.shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
