import unittest
import numpy as np
import cv2
from endotrainer.tracking.filters import OneEuro
from endotrainer.tracking.color_marker import ColorMarkerTracker


class TestOneEuro(unittest.TestCase):
    def test_jitter_reduced_at_rest(self):
        rng = np.random.default_rng(0); f = OneEuro(1.0, 0.02)
        raw = 100 + rng.normal(0, 2.0, 300); out = [f(v, i / 30) for i, v in enumerate(raw)]
        self.assertLess(np.std(out[50:]), 0.5 * np.std(raw[50:]))

    def test_less_lag_than_ema_on_fast_move(self):
        f = OneEuro(1.0, 0.05); ema = None; t = np.arange(60) / 30; x = 20 * 30 * t   # 600 px/s
        lo = le = 0
        for ti_, xi in zip(t, x):
            y = f(xi, ti_); ema = xi if ema is None else 0.5 * ema + 0.5 * xi
            lo, le = xi - y, xi - ema
        self.assertLess(abs(lo), abs(le))

    def test_tracker_default_unchanged_and_optin(self):
        img = np.zeros((240, 320, 3), np.uint8)
        hsv_col = cv2.cvtColor(np.uint8([[[90, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        mk = {"izquierda": {"lower": [80, 100, 100], "upper": [100, 255, 255]}}
        for oe in (None, {"min_cutoff": 1.0, "beta": 0.02}):
            tr = ColorMarkerTracker(mk, one_euro=oe, jaw={"tip_mode": "centroide"})   # 1.3.49: estas pruebas miden el CENTROIDE (la punta distal es nueva por defecto)
            for i in range(5):
                im = img.copy(); cv2.circle(im, (100 + i, 120), 10, hsv_col, -1)
                d = tr.update(im, now=i / 30)
            self.assertEqual(len(d), 1); self.assertLess(abs(d[0].x - 104), 4)


if __name__ == "__main__":
    unittest.main()
