"""1.3.57: punta curva (jaw_tip_curva, OFF), semilla de jaw_ref desde la calibracion (jaw_ref_semilla, OFF), bloqueo de
exposicion / balance de blancos en --setup, fundas con capuchon distal (script companero) y version."""
import json, math, os, sys, tempfile, unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def funda_curva(curva_deg=35.0, recto=60.0, total=120.0, ancho=8.0):
    """Pixeles de una funda Maryland: tramo recto hacia arriba y luego un arco hacia la derecha. Devuelve (P, punta real)."""
    R_ = (total - recto) / math.radians(curva_deg); pts = []; c = None
    for s in np.linspace(0, total, 240):
        if s < recto:
            c = np.array([300.0, 400.0 - s]); t = np.array([0.0, -1.0])
        else:
            a = (s - recto) / R_
            c = np.array([300.0 + R_ * (1 - math.cos(a)), 400.0 - recto - R_ * math.sin(a)]); t = np.array([math.sin(a), -math.cos(a)])
        n = np.array([-t[1], t[0]])
        for w in np.linspace(-ancho / 2, ancho / 2, 9):
            pts.append(c + w * n)
    return np.array(pts), c


class PuntaCurva(unittest.TestCase):
    def test_off_por_defecto_y_texto_false(self):
        from endotrainer.tracking.color_marker import JAW_DEFAULTS, jaw_cfg
        self.assertFalse(JAW_DEFAULTS["tip_curva"])
        self.assertFalse(jaw_cfg({"jaw_tip_curva": "false"})["tip_curva"])      # antes bool("false") = True
        self.assertTrue(jaw_cfg({"jaw_tip_curva": "on"})["tip_curva"])
        self.assertFalse(jaw_cfg({"jaw_second_ref_base": "off"})["second_ref_base"])

    def test_curva_acerca_la_punta_al_final_real(self):
        from endotrainer.tracking.color_marker import distal_tip
        P, end = funda_curva()
        t0, _, s0 = distal_tip(P, ref_dir=(0, -1), area=len(P))
        t1, _, s1 = distal_tip(P, ref_dir=(0, -1), area=len(P), curva=True)
        e0 = math.dist(t0, end); e1 = math.dist(t1, end)
        self.assertTrue(s1.endswith("+curva"))
        self.assertLess(e1, e0 * 0.5)
        self.assertLess(e1, 3.0)

    def test_funda_recta_igual_con_y_sin_curva(self):
        from endotrainer.tracking.color_marker import distal_tip
        P, end = funda_curva(curva_deg=0.001)
        t0, _, _ = distal_tip(P, ref_dir=(0, -1), area=len(P))
        t1, _, _ = distal_tip(P, ref_dir=(0, -1), area=len(P), curva=True)
        self.assertLessEqual(math.dist(t1, end), math.dist(t0, end) + 0.5)   # recta: igual o mas cerca del extremo
        self.assertLess(abs(t1[0] - end[0]), 1.5)                            # sin desvio lateral

    def test_tracker_cuenta_la_fuente_curva(self):
        import cv2
        from endotrainer.tracking.color_marker import ColorMarkerTracker, tracker_kwargs
        mk = {"izquierda": {"lower": [90, 120, 80], "upper": [110, 255, 255]}}
        img = np.zeros((480, 640, 3), np.uint8)
        P, _ = funda_curva()
        for x, y in P.astype(int):
            cv2.circle(img, (int(x), int(y)), 2, (200, 180, 0), -1)
        tr = ColorMarkerTracker(mk, 80, **tracker_kwargs({"jaw_tip_curva": True}))
        tr.shaft_ref = {"izquierda": (300.0, 470.0)}
        tr.update(img, now=0.0); tr.update(img, now=0.033)
        self.assertTrue(any(k.endswith("+curva") for k, v in tr.tip_counts["izquierda"].items() if v))


class SemillaJawRef(unittest.TestCase):
    def _tr(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        return ColorMarkerTracker({"izquierda": {"lower": [90, 120, 80], "upper": [110, 255, 255]},
                                   "derecha": {"lower": [35, 120, 80], "upper": [50, 255, 255]}}, 80)

    def test_seed(self):
        tr = self._tr()
        out = tr.seed_jaw_ref({"izquierda": 140.0, "derecha": "x", "otra": 10, "x": float("nan")})
        self.assertEqual(out, {"izquierda": 140.0})
        self.assertEqual(tr.jaw_ref["izquierda"], 140.0); self.assertIsNone(tr.jaw_ref["derecha"])

    def test_calibrador_da_jaw_ref(self):
        from endotrainer.tracking.jaw_calib import JawCalibrator
        jc = JawCalibrator.__new__(JawCalibrator)
        jc.extra = {("derecha", "open"): {"jaw_ref": 96.4}, ("izquierda", "open"): {"area": 300.0}}
        self.assertEqual(jc.jaw_ref_mano("derecha"), 96.4)
        self.assertEqual(jc.jaw_ref_mano("izquierda"), 150.0)
        self.assertIsNone(jc.jaw_ref_mano("otra"))

    def test_cal_load_lee_y_siembra_solo_con_la_opcion(self):
        from endotrainer.sim3d.app3d import Sim3D
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "calibracion_pinzas.json")
            json.dump({"mordazas": {}, "jaw_ref": {"izquierda": 120.0}}, open(p, "w"))
            for flag, esperado in ((False, None), (True, 120.0)):
                ns = SimpleNamespace(grasp=None, tracker=self._tr(), jaw_ref_semilla=flag)
                Sim3D.cal_load(ns, p)
                self.assertEqual(ns.jaw_ref_cal, {"izquierda": 120.0})
                self.assertEqual(ns.tracker.jaw_ref["izquierda"], esperado)


class BloqueoCamara(unittest.TestCase):
    def test_tecla_b_y_config(self):
        from endotrainer.setup_wizard import Wizard, apply_results
        wz = Wizard(cams=[(0, np.zeros((10, 10, 3), np.uint8))], cfg={})
        wz.stage = "summary"; wz.key(ord('b'))
        self.assertTrue(wz.res["bloquear_cam"])
        wz.key(ord('b')); self.assertFalse(wz.res["bloquear_cam"])
        self.assertNotIn("auto_exposure", apply_results({}, wz.res).get("camera", {}))
        c = apply_results({"camera": {"index": 1}}, {"camera": 1, "bloquear_cam": {"exposure": -6.0, "wb_temperature": 4600.0}})["camera"]
        self.assertEqual((c["auto_exposure"], c["exposure"], c["auto_wb"], c["wb_temperature"]), (0.25, -6.0, 0, 4600))
        c = apply_results({}, {"camera": 0, "bloquear_cam": {"exposure": None, "wb_temperature": None}})["camera"]
        self.assertEqual(c["auto_wb"], 0); self.assertNotIn("exposure", c)

    def test_leer_exposicion(self):
        import cv2
        from endotrainer.setup_wizard import leer_exposicion
        self.assertIs(leer_exposicion(SimpleNamespace(cap=None)), True)
        vals = {cv2.CAP_PROP_EXPOSURE: -5.0}
        if hasattr(cv2, "CAP_PROP_WB_TEMPERATURE"):
            vals[cv2.CAP_PROP_WB_TEMPERATURE] = 99999.0             # fuera de rango -> None
        cap = SimpleNamespace(get=lambda p: vals.get(p, 0.0))
        self.assertEqual(leer_exposicion(SimpleNamespace(cap=cap)), {"exposure": -5.0, "wb_temperature": None})


class FundasCanto(unittest.TestCase):
    def test_script_companero(self):
        try:
            import trimesh, scipy, manifold3d  # noqa: F401
        except ImportError:
            self.skipTest("trimesh/scipy/manifold3d no instalados (ver tools/fundas_mordaza/README.md)")
        sys.path.insert(0, os.path.join(ROOT, "tools", "fundas_mordaza"))
        import fundas_canto_distal as fc
        import generar_fundas as gf
        with tempfile.TemporaryDirectory() as d:
            info = fc.generar(d, 1.2, preview=False, simular=False)
            self.assertTrue(all(v["cerrada"] for v in info.values()))
            orig, _ = gf.funda_maryland_pla(largo=17.5, ancho_base=4.9, ancho_punta=1.9, grosor=1.1)
            self.assertGreater(max(info["funda_maryland_canto.stl"]["mm"]), max(orig.extents) + 0.5)

    def test_original_sin_tocar(self):
        src = open(os.path.join(ROOT, "tools", "fundas_mordaza", "generar_fundas.py"), encoding="utf-8").read()
        self.assertNotIn("canto_distal", src); self.assertIn("funda_maryland.stl", src)


class Version(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.70")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], "1.3.70")


if __name__ == "__main__":
    unittest.main()
