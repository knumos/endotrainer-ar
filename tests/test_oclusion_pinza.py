"""Oclusion de la pinza REAL sobre el tejido virtual (feat/oclusion-pinza) + calibracion de mordazas en 3D (tecla c).
Sesion de Oswaldo 16 nov 2026: el modelo 3D siempre quedaba entre la pinza real y el ojo."""
import importlib.util
import unittest
import numpy as np
import cv2

from endotrainer.sim3d.oclusion import occ_cfg, occluder_specs, OCC_DEFAULTS, post_with_occlusion
from endotrainer.sim3d.app3d import occ_inside_point
from endotrainer.core.grasp import GraspMonitor
from endotrainer import shared

HAVE_TAICHI = importlib.util.find_spec("taichi") is not None
HAVE_GL = importlib.util.find_spec("moderngl") is not None


class OccConfig(unittest.TestCase):
    def test_defaults_and_bool(self):
        self.assertEqual(occ_cfg(None), OCC_DEFAULTS)
        self.assertFalse(occ_cfg(False)["enabled"])
        c = occ_cfg({"radio_mm": 3, "dilatacion": "x", "borde": -1})
        self.assertEqual(c["radio_mm"], 3.0); self.assertEqual(c["dilatacion"], OCC_DEFAULTS["dilatacion"])
        self.assertEqual(c["borde"], OCC_DEFAULTS["borde"])

    def test_specs_only_real_tools(self):
        base = {"pos": np.zeros(3), "axis": np.array([0, 0, 1.0]), "len": 0.2, "jaw": "ABIERTA"}
        self.assertEqual(occluder_specs([base], occ_cfg(None)), [])
        sp = occluder_specs([{**base, "occ": True, "occ_eje": True}], occ_cfg(None))
        self.assertEqual(len(sp), 2)
        self.assertAlmostEqual(sp[1][0][1][2], 0.2)                          # vastago hasta len (eje desde la imagen)
        self.assertAlmostEqual(sp[0][1], 0.00625)                             # 1.3.56: max(6 mm abierta, 2,5 mm x dilatacion 2,5)
        sp2 = occluder_specs([{**base, "occ": True, "occ_eje": False, "jaw": "CERRADA"}], occ_cfg(None))
        self.assertAlmostEqual(sp2[1][0][1][2], 0.025)                        # sin eje fiable: 25 mm
        self.assertAlmostEqual(sp2[0][1], 0.00625)                            # cerrada: max(3,5 mm, radio dilatado 6,25 mm; 1.3.56)
        bad = occluder_specs([{**base, "occ": True, "axis": np.zeros(3)}], occ_cfg(None))
        self.assertEqual(bad, [])

    def test_occ_pos_used(self):
        tl = {"pos": np.zeros(3), "occ_pos": np.array([0, 0, -0.01]), "axis": np.array([0, 0, 1.0]), "occ": True}
        sp = occluder_specs([tl], occ_cfg(None))
        self.assertLess(sp[0][0][0][2], -0.01)

    def test_inside_point(self):
        o, d, surf = np.zeros(3), np.array([0, 0, 1.0]), np.array([0, 0, 0.10])
        self.assertIsNone(occ_inside_point(o, d, None, surf))
        self.assertIsNone(occ_inside_point(o, d, 0.08, surf))                 # delante de la superficie
        self.assertIsNone(occ_inside_point(o, d, 0.102, surf, 0.004))         # contacto (snap)
        np.testing.assert_allclose(occ_inside_point(o, d, 0.11, surf, 0.004), [0, 0, 0.11])
        np.testing.assert_allclose(occ_inside_point(o, d, 0.50, surf, 0.004, 0.025), [0, 0, 0.125])   # tope

    def test_post_shader_patch(self):
        from endotrainer.sim3d.render_gl import FS_POST
        s = post_with_occlusion(FS_POST)
        self.assertIn("occ_d", s); self.assertIn("1.0 - suv.y", s); self.assertEqual(s.count("void main"), 1)


class JawCalibration(unittest.TestCase):
    def cfg(self, **kw):
        return {**shared.data()["grasp"], **kw}

    def test_inverted_thresholds_sorted(self):
        g = GraspMonitor(self.cfg(close_threshold=0.06, open_threshold=0.035))
        self.assertEqual(g.thresholds("x"), (0.035, 0.06)); self.assertTrue(g.avisos)
        self.assertEqual(GraspMonitor(self.cfg()).avisos, [])

    def test_inverted_hands(self):
        g = GraspMonitor(self.cfg())
        self.assertEqual(g.inverted_hands({"derecha": 0.2, "izquierda": 0.01}, {"derecha": 0.05, "izquierda": 0.2}), ["derecha"])
        r = g.calibrate({"derecha": 0.2, "izquierda": 0.01}, {"derecha": 0.05, "izquierda": 0.2})
        self.assertIn("izquierda", r); self.assertNotIn("derecha", r)

    def test_live_defaults(self):
        from endotrainer.sim3d.app3d import live_jaw_defaults
        t, g, n = live_jaw_defaults({}, None)
        self.assertFalse(t["jaw_robust"]); self.assertFalse(t["jaw_scale_norm"]); self.assertIsNone(g); self.assertEqual(n, [])   # 1.3.38: OFF
        t, g, n = live_jaw_defaults({"jaw_robust": True, "jaw_scale_norm": True}, None)
        self.assertTrue(t["jaw_robust"] and t["jaw_scale_norm"])
        t, g, n = live_jaw_defaults({"jaw_robust": False, "jaw_scale_norm": False}, {"close_threshold": 0.03, "open_threshold": 0.05})
        self.assertFalse(t["jaw_robust"]); self.assertEqual(g["close_threshold"], 0.03); self.assertEqual(n, [])
        t, g, n = live_jaw_defaults({}, {"close_threshold": 0.03, "open_threshold": 0.05, "banner_s": 2})
        self.assertEqual(g["close_threshold"], 0.03)             # sin scale_norm (defecto 1.3.38) los umbrales se respetan
        t, g, n = live_jaw_defaults({"jaw_scale_norm": True}, {"close_threshold": 0.03, "open_threshold": 0.05, "banner_s": 2})
        self.assertEqual(g, {"banner_s": 2}); self.assertTrue(any("tecla c" in x for x in n))   # px viejos con scale_norm

    @unittest.skipUnless(HAVE_TAICHI and HAVE_GL, "taichi/moderngl no instalados")
    def test_key_c_flow_and_hud(self):
        from endotrainer.sim3d import app3d
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        try:
            self.assertTrue(sim.depth_cfg["enabled"])                      # profundidad ON por defecto
            sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
            self.assertFalse(sim.jaw_calibrated())
            self.assertEqual(sim.jaw_calibration_step(), "1/4")               # 1.3.48: guiada, IZQ (abierta, cerrada) y DER
            self.assertEqual(sim.jaw_cal, "open")
            L = " ".join(sim.jaw_cal_lines())
            self.assertIn("CALIBRAR MORDAZAS", L); self.assertIn("IZQUIERDA", L); self.assertIn("ABRE", L)
            self.assertIn("IZQUIERDA", " ".join(map(str, sim.jaw_cal_big())))
            self.assertIn("CANCELADA", sim.jaw_calibration_cancel()); self.assertIsNone(sim.jaw_cal)
            self.assertEqual(sim.jaw_calibration_step("derecha"), "1/2")      # recalibrar UNA mano
            self.assertIn("DERECHA", " ".join(map(str, sim.jaw_cal_big())))
            sim.jaw_calibration_cancel()
        finally:
            sim.renderer.release()


@unittest.skipUnless(HAVE_TAICHI and HAVE_GL, "taichi/moderngl no instalados")
class RenderOcclusion(unittest.TestCase):
    """La pinza real (pixeles magenta en la camara) se ve sobre el tejido donde su geometria estimada esta delante."""

    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        from endotrainer.sim3d.ar import pixel_ray
        cls.app3d = app3d
        cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        R, t = cls.sim.scope.pose()
        for i in range(2):
            cls.sim.frame(app3d.synthetic_box_frame(cls.sim, R, t, 320, 180), i / 30)
        o, d = pixel_ray((160, 95), cls.sim.K, R, t)
        cls.surf = np.asarray(cls.sim.tissue.surface_point(o, d), float)
        cls.eye = np.asarray(o, float)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def frame_with_forceps(self, tool):
        """Camara sintetica con el vastago REAL (magenta) dibujado sobre la proyeccion de la herramienta."""
        sim = self.sim; R, t = sim.scope.pose()
        raw = self.app3d.synthetic_box_frame(sim, R, t, 320, 180)
        ax = np.asarray(tool["axis"], float); ax /= np.linalg.norm(ax)
        pts = np.array([tool["pos"], tool["pos"] + ax * 0.06])
        px, _ = cv2.projectPoints(pts, cv2.Rodrigues(np.asarray(R, float))[0], np.asarray(t, float), sim.K, None)
        a, b = [tuple(int(round(v)) for v in p.ravel()) for p in px]
        cv2.line(raw, a, b, (255, 0, 255), 6)
        return raw

    def magenta(self, img):
        i = img.astype(int)
        return int(((i[..., 0] - i[..., 1] > 60) & (i[..., 2] - i[..., 1] > 60)).sum())   # tonemapping: solo dominancia

    def render(self, raw, tools):
        sim = self.sim; R, t = sim.scope.pose()
        return sim.renderer.render(raw, sim.K, R, t, 1.0, tools, 0.97)

    def tool_above(self, **kw):
        ax = self.eye - self.surf; ax = ax / np.linalg.norm(ax) + np.array([0.9, 0.2, 0.0])   # sube hacia la camara
        return {"pos": self.surf.copy(), "axis": ax, "len": 0.12, "jaw": "CERRADA", "cautery": False, **kw}

    def test_real_forceps_visible_in_front(self):
        tl = self.tool_above(); raw = self.frame_with_forceps(tl)
        cam_px = self.magenta(raw); self.assertGreater(cam_px, 30)
        before = self.magenta(self.render(raw, [dict(tl)]))           # 1.3.35: tejido + pinza virtual encima
        after = self.magenta(self.render(raw, [dict(tl, occ=True, occ_eje=True)]))
        self.assertLess(before, 0.3 * cam_px)                         # 1.3.56: sin pinza virtual, solo el tejido la tapa
        self.assertGreater(after, 0.6 * cam_px)
        self.assertEqual(self.sim.renderer.occ_last["ocultas"], 1)

    def test_tip_inside_tissue_is_covered(self):
        # punta 8 mm bajo la superficie y vastago casi paralelo: dentro de la grasa -> el tejido la tapa
        p = self.surf - np.array([0, 0, 0.008])
        # 1.3.45: hemicolectomia_izq reflejada en x (revision de orientacion): el vastago se refleja igual (antes +x)
        tl = {"pos": self.surf.copy(), "occ_pos": p, "axis": np.array([-1.0, 0.15, 0.0]), "len": 0.05, "jaw": "CERRADA",
              "cautery": False, "occ": True, "occ_eje": True}
        raw = self.frame_with_forceps({**tl, "pos": p})
        cam_px = self.magenta(raw); self.assertGreater(cam_px, 30)
        r = self.sim.renderer; r.occ_cfg["profundidad"] = True             # 1.3.56: profundidad opcional (defecto false)
        try:
            self.assertLess(self.magenta(self.render(raw, [tl])), 0.3 * cam_px)
        finally:
            r.occ_cfg["profundidad"] = False
        self.assertGreater(self.magenta(self.render(raw, [tl])), 0.3 * cam_px)   # defecto: la pinza real siempre delante

    def test_toggle_off_is_135(self):
        tl = self.tool_above(); raw = self.frame_with_forceps(tl)
        ref = self.render(raw, [dict(tl)])
        r = self.sim.renderer; r.occ_cfg["enabled"] = False
        try:
            off = self.render(raw, [dict(tl, occ=True, occ_eje=True)])
        finally:
            r.occ_cfg["enabled"] = True
        self.assertTrue(np.array_equal(ref, off))

    def test_live_report_and_key(self):
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = self.sim
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
        R, t = sim.scope.pose()
        sim.pose = lambda raw: (setattr(sim, "pose_ar", True) or (R, np.ravel(t)))   # 1.3.48: el oclusor solo actua en AR
        try:
            for i in range(3):
                raw = self.app3d.synthetic_box_frame(sim, R, t, 320, 180)
                cv2.line(raw, (319, 60), (200, 100), (20, 20, 20), 8)
                for sg in (-1, 1):
                    cv2.circle(raw, (200, 100 + sg * 9), 6, (0, 255, 0), -1)
                sim.frame(raw, 60.0 + i / 30)
            rep = sim.report()["tracking"]["oclusion_pinza"]
            self.assertTrue(rep["activado"]); self.assertGreater(rep["por_mano"].get("derecha", 0), 0)
            self.assertFalse(sim.toggle_occlusion()); self.assertTrue(sim.toggle_occlusion())
        finally:
            sim.tracker = None; sim.grasp = None; del sim.pose


if __name__ == "__main__":
    unittest.main()
