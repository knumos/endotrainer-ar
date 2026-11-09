"""Rangos HSV de las pinzas (v1.3.21). Caso real 9 nov 2026 (sesion 1.3.20): config.yaml con izquierda H 0-91 S>=30 y
derecha H 0-91 S>=30, guardados por el asistente --setup; deteccion de color 100 % en las dos manos (fondo/piel),
pinzas "cerradas" 120 s de 171 s. Causas: el asistente media los clics en el frame de ENTER (no en el del clic) y
unia el min/max de todos los clics (un clic en el borde de la cinta abria la ventana a H 0-99)."""
import unittest
import numpy as np
import cv2
from endotrainer import setup_wizard as W
from endotrainer.tracking.color_marker import (ColorMarkerTracker, DEFAULT_MARKERS, HUE_MAX_SPAN, MASK_MAX_FRAC,
                                               hsv_problems, sanitize_markers)

HIS = {"izquierda": {"lower": [0, 30, 128], "upper": [91, 255, 255]}, "derecha": {"lower": [0, 30, 107], "upper": [91, 255, 255]}}
BG = (90, 110, 170)          # pad rosado / piel: H ~8, S ~120
CYAN = (200, 190, 0)          # H ~91


def frame(x=200, f=None):
    f = np.full((720, 1280, 3), BG, np.uint8) if f is None else f
    cv2.rectangle(f, (x, 300), (x + 30, 330), CYAN, -1)
    return f


class Sanity(unittest.TestCase):
    def test_defaults_are_sane(self):
        self.assertEqual(hsv_problems(DEFAULT_MARKERS), {})

    def test_his_ranges_replaced_by_factory_with_warning(self):
        m, warns = sanitize_markers({k: dict(v) for k, v in HIS.items()})
        for k in HIS:
            self.assertEqual(m[k]["lower"], DEFAULT_MARKERS[k]["lower"]); self.assertEqual(m[k]["upper"], DEFAULT_MARKERS[k]["upper"])
        self.assertEqual(len(warns), 2); self.assertIn("H 0-91", warns[0]); self.assertIn("--setup", warns[0])

    def test_overlap_only_warns(self):
        m = {"izquierda": {"lower": [70, 120, 80], "upper": [95, 255, 255]}, "derecha": {"lower": [60, 120, 80], "upper": [85, 255, 255]}}
        out, warns = sanitize_markers(m)
        self.assertEqual(out["izquierda"]["lower"], [70, 120, 80])          # se respeta la calibracion
        self.assertTrue(any("solapado" in w for w in warns))

    def test_his_range_marks_background_tracker_reports_mask(self):
        t = ColorMarkerTracker({k: dict(v) for k, v in HIS.items()}); t.update(frame())
        self.assertGreater(t.mask_frac["izquierda"], MASK_MAX_FRAC)        # el fondo entra: no es la cinta
        t2 = ColorMarkerTracker(); t2.update(frame())
        self.assertLess(t2.mask_frac["izquierda"], 0.01); self.assertTrue(t2.blobs["izquierda"])
        self.assertAlmostEqual(t2.blobs["izquierda"][0][1][0], 215, delta=2)


class WizardSampling(unittest.TestCase):
    def test_sample_taken_at_click_not_at_enter(self):
        wz = W.Wizard([(0, frame())], {})
        wz.render(frame(200)); wz.click(215, 315); wz.click(212, 318)
        for x in (260, 330, 400):
            wz.render(frame(x))                     # la pinza se mueve antes de ENTER
        r = wz.current_range()
        self.assertGreaterEqual(r["lower"][0], 75); self.assertLessEqual(r["upper"][0] - r["lower"][0], HUE_MAX_SPAN)
        wz.key(13); self.assertIn("izquierda", wz.res["markers"])

    def test_edge_click_on_background_discarded(self):
        wz = W.Wizard([(0, frame())], {}); wz.render(frame(200))
        for p in [(215, 315), (203, 302), (228, 328), (150, 315)]:      # centro, bordes y un clic en el fondo
            wz.click(*p)
        r = wz.current_range()
        self.assertLessEqual(r["upper"][0] - r["lower"][0], HUE_MAX_SPAN); self.assertGreater(r["lower"][0], 50)
        self.assertGreaterEqual(r["lower"][1], 50)
        m = W.mask_of(frame(200), r); self.assertEqual(int(m[100, 100]), 0)
        self.assertEqual(hsv_problems({"izquierda": r}), {})

    def test_enter_refuses_background_range(self):
        wz = W.Wizard([(0, frame())], {}); wz.render(frame(200))
        wz.click(600, 500); wz.key(13)                                   # solo fondo (piel): marca toda la imagen
        self.assertEqual(wz.ti, 0); self.assertNotIn("izquierda", wz.res["markers"]); self.assertIn("imagen", wz.error)
        wz.key(8); self.assertIsNone(wz.error); wz.render(frame(200)); wz.click(215, 315); wz.key(13)
        self.assertEqual(wz.ti, 1); self.assertIn("izquierda", wz.res["markers"])

    def test_old_union_bug_reproduced_by_legacy_math(self):
        """Documenta el fallo: con la union min/max de 1.3.20 un clic en el borde daba H 0-99."""
        hsv = cv2.cvtColor(frame(200), cv2.COLOR_BGR2HSV)
        meds = [np.median(hsv[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3), 0) for x, y in [(215, 315), (203, 302), (228, 328)]]
        lo, hi = np.min(meds, 0), np.max(meds, 0)
        self.assertGreater(hi[0] + 8 - max(0, lo[0] - 8), HUE_MAX_SPAN)


class AppsUseSanitized(unittest.TestCase):
    def test_2d_state(self):
        from endotrainer.core import app
        st = app.State({"tracking": {"markers": {k: dict(v) for k, v in HIS.items()}}})
        self.assertEqual(st.tracker.markers["izquierda"]["lower"], DEFAULT_MARKERS["izquierda"]["lower"])
        self.assertIn("AVISO", st.msg)


    @unittest.skipUnless(__import__("importlib").util.find_spec("taichi") is not None, "taichi no disponible")
    def test_3d_report_and_hud(self):
        import json
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        bad = {k: dict(v) for k, v in HIS.items()}
        bad["derecha"] = {"lower": [0, 60, 80], "upper": [30, 255, 255]}       # valido en forma, pero es la piel del fondo
        sim.setup_tracking(bad, {}, None); sim.mouse["enabled"] = False
        self.assertEqual(sim.tracker.markers["izquierda"]["upper"], DEFAULT_MARKERS["izquierda"]["upper"])
        img = cv2.resize(frame(200), (640, 360))
        for i in range(12):
            sim.frame(img.copy(), i / 30)
        tr = json.loads(json.dumps(sim.report(), default=float))["tracking"]
        self.assertEqual(tr["hsv_config"]["izquierda"], HIS["izquierda"])
        self.assertTrue(any("izquierda" in w and "H 0-91" in w for w in tr["hsv_avisos"]))
        self.assertTrue(any("derecha" in w and "imagen" in w for w in tr["hsv_avisos"]))
        self.assertGreater(tr["mascara_pct"]["derecha"], 100 * MASK_MAX_FRAC)


if __name__ == "__main__":
    unittest.main()
