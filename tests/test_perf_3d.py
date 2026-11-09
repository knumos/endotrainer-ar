"""Rendimiento del bucle 3D (v1.3.20): la sesion real del 9 nov 2026 iba a ~8 fps (frame 121 ms en GTX 1050).
Tiempos por etapa en el informe, HUD por regiones con cache de texto, heightmap de superficie cacheado por paso,
rayo vectorizado y deteccion ArUco de la hoja a media resolucion (collar desactivado)."""
import importlib.util, json, unittest
import numpy as np

SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("cv2") is not None
CV = importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class StagesAndTissue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.app3d import Sim3D
        cls.sim = Sim3D(640, 360, "test", "cpu", {}, procedure="hemicolectomia_izq", verbose=False)

    def test_stage_timings_in_report(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None); sim.mouse["enabled"] = False
        for i in range(3):
            sim.frame(np.full((360, 640, 3), 90, np.uint8), i / 30)
        tr = json.loads(json.dumps(sim.report(), default=float))["tracking"]
        st = tr["tiempos_ms"]
        for k in ("aruco_hoja", "color_hsv", "pinzas_y_puntas_3d", "tejido_paso", "render", "hud"):
            self.assertIn(k, st); self.assertGreaterEqual(st[k]["medio"], 0.0); self.assertIn("p95", st[k])
        self.assertIn("bucle_ms", tr)

    def test_heightmap_cached_until_step(self):
        T = self.sim.tissue
        a = T._heightmap(); self.assertIs(T._heightmap(), a)          # 2 pinzas en el mismo frame: una sola construccion
        T.step(1 / 30, {}, 0.0)
        self.assertIsNot(T._heightmap(), a)                           # tras el paso las posiciones cambian

    def test_surface_point_matches_reference_march(self):
        T = self.sim.tissue; hm = T._heightmap(); W, H = T.cfg["field_m"]; g = hm.shape[0]

        def ref(o, d, max_t=1.0):       # bucle de 1.3.19
            d = d / np.linalg.norm(d); step = 0.0005
            for k in range(int(max_t / step)):
                p = o + d * (k * step)
                if 0 <= p[0] < W and 0 <= p[1] < H:
                    h = hm[int(p[0] / W * g), int(p[1] / H * g)]
                    if h >= 0 and p[2] <= h:
                        return p
                if p[2] < 0:
                    return p
            return None
        rng = np.random.default_rng(3)
        for _ in range(60):
            o = np.array([rng.uniform(-.05, .15), rng.uniform(-.1, .1), rng.uniform(.05, .25)])
            d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(.1, 1)])
            a, b = ref(o, d), T.surface_point(o, d)
            self.assertEqual(a is None, b is None)
            if a is not None:
                np.testing.assert_allclose(a, b, atol=1e-12)


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class HudRegions(unittest.TestCase):
    def test_hud_draws_panel_and_text_with_bounded_cache(self):
        from endotrainer.sim3d.app3d import HUD
        h = HUD(); img = np.full((720, 1280, 3), 200, np.uint8)
        out = h.draw(img.copy(), ["Linea 1 · ñ á", "Pose: AR ArUco (4/4, 0.5 px)"], "PINZA SOBRE ESTRUCTURA CRÍTICA", None, "Paso 1")
        self.assertEqual(out.shape, img.shape)
        self.assertLess(out[30:50, 300:400].mean(), 150)              # panel oscurecido
        self.assertTrue((out[:60, :400] > 230).any())                 # texto claro dibujado
        self.assertTrue((np.abs(out[600:, :].astype(int) - 200) > 20).any())   # banner / pista inferior
        self.assertTrue(np.array_equal(out[300:500, 900:1200], img[300:500, 900:1200]))   # fuera de los paneles intacto
        for i in range(700):
            h.draw(img.copy(), [f"t={i}"], None, None, None)
        self.assertLessEqual(len(h._cache), 512)


@unittest.skipUnless(CV, "cv2 no disponible")
class ArucoHalfRes(unittest.TestCase):
    def test_half_res_pose_matches_full(self):
        try:
            from tests.test_floor_sheet import FloorSheet, OK
        except ImportError:
            from test_floor_sheet import FloorSheet, OK
        if not OK:
            self.skipTest("aruco no disponible")
        FloorSheet.setUpClass(); t = FloorSheet("test_correct_sheet_no_warning"); img = t.frame()
        poses = {}
        for full in (True, False):
            r = t.reg(); r.full_res = full
            self.assertTrue(r.update(img)); self.assertEqual(r.n_seen, 4); self.assertLess(r.reproj, 2.0)
            poses[full] = r.pose()
        np.testing.assert_allclose(poses[False][1], poses[True][1], atol=1e-3)     # traslacion < 1 mm
        np.testing.assert_allclose(poses[False][0], poses[True][0], atol=5e-3)


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class CollarKeepsFullRes(unittest.TestCase):
    def test_full_res_only_with_collar(self):
        from endotrainer.sim3d.app3d import Sim3D
        for on in (False, True):
            sim = Sim3D(640, 360, "test", "cpu", {"tracking": {"collar": {"enabled": on}}}, procedure="pelvis", verbose=False)
            self.assertEqual(sim.reg.full_res, sim.collar is not None)


if __name__ == "__main__":
    unittest.main()
