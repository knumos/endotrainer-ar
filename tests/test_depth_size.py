import unittest
import numpy as np
try:
    from endotrainer.sim3d.app3d import depth_from_area, depth_point
    OK = True
except Exception:
    OK = False


@unittest.skipUnless(OK, "dependencias 3D no disponibles")
class DepthFromSize(unittest.TestCase):
    o = np.zeros(3); d = np.array([0.0, 0.0, -1.0]); surf = np.array([0.0, 0.0, -0.2])

    def test_bigger_blob_closer(self):
        far = depth_from_area(100, 1000, 10); near = depth_from_area(400, 1000, 10)
        self.assertLess(near, far)
        pn = depth_point(self.o, self.d, near, None); pf = depth_point(self.o, self.d, far, None)
        self.assertLess(np.linalg.norm(pn - self.o), np.linalg.norm(pf - self.o))

    def test_missing_size_surface(self):
        self.assertIsNone(depth_from_area(0, 1000, 10))
        self.assertIsNone(depth_from_area(None, 1000, 10))
        self.assertIs(depth_point(self.o, self.d, None, self.surf), self.surf)

    def test_in_front_vs_contact(self):
        p = depth_point(self.o, self.d, 0.1, self.surf)
        self.assertAlmostEqual(p[2], -0.1)
        self.assertIs(depth_point(self.o, self.d, 0.25, self.surf), self.surf)   # detras -> superficie
        self.assertIs(depth_point(self.o, self.d, 0.198, self.surf), self.surf)  # dentro de snap



def _jaws(img, center, z_m, f_px, color, open_mm, tape_w_mm=5.0, tape_l_mm=10.0):
    """Dos trozos de cinta (uno por mordaza) a z_m de la camara; open_mm <= tape_w_mm -> se tocan (pinza cerrada)."""
    import cv2
    s = f_px / z_m / 1000.0
    for sg in (-1, 1):
        box = ((center[0] + sg * open_mm / 2 * s, center[1]), (tape_w_mm * s, tape_l_mm * s), 0.0)
        cv2.fillPoly(img, [np.int32(cv2.boxPoints(box))], color)
    return img


try:
    import importlib.util
    SIM = OK and importlib.util.find_spec("taichi") is not None
except Exception:
    SIM = False


@unittest.skipUnless(SIM, "taichi/sim3d no disponible")
class DepthGraspRegression(unittest.TestCase):
    """v1.3.19 (informe 9 nov 2026): con profundidad por tamano, al cerrar las dos cintas se fusionan, el area se
    duplica y la punta saltaba 2-4 cm hacia la optica justo al cerrar -> nunca agarraba. v1.3.20: por defecto off;
    si se activa, area de las dos marcas y profundidad congelada al cerrar."""
    CYAN = (230, 200, 0)

    def _run(self, depth_enabled):
        import copy, yaml
        from pathlib import Path
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.sim3d.ar import pixel_ray
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root / "config.yaml.example").read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg); t = cfg["tracking"]
        if depth_enabled is not None:
            t["depth"]["enabled"] = depth_enabled
        t.setdefault("collar", {})["enabled"] = False
        sim = Sim3D(1280, 720, "test", "cpu", cfg, procedure="hemicolectomia_izq", verbose=False); sim.mode = "virtual"
        sim.setup_tracking({k: {**DEFAULT_MARKERS[k], **v} for k, v in t["markers"].items()}, t, cfg.get("grasp"))
        sim.mouse["enabled"] = False
        R, tv = sim.scope.pose(); f = float(sim.K[0, 0]); px = (560, 400)
        o, d = pixel_ray(px, sim.K, R, tv); ds = float(np.dot(sim.tissue.surface_point(o, d) - o, d))
        now = 0.0
        for i in range(40):
            img = np.full((720, 1280, 3), (70, 80, 110), np.uint8)
            _jaws(img, px, ds, f, self.CYAN, 5.0 if i >= 20 else 12.0)
            now += 1 / 30; sim.frame(img, now)
        return sim

    def test_default_config_depth_on(self):
        # feat/oclusion-pinza: profundidad ON por defecto (antes off desde 1.3.20); el agarre sigue funcionando
        sim = self._run(None)
        self.assertTrue(sim.depth_cfg["enabled"])
        self.assertGreaterEqual(sim.tissue.grasps, 1)

    def test_depth_on_closing_still_grasps(self):
        sim = self._run(True)
        self.assertTrue(sim.depth_cfg["enabled"])
        self.assertGreaterEqual(sim.tissue.grasps, 1, "al cerrar la punta se separo del tejido (profundidad no congelada)")


class CombinedArea(unittest.TestCase):
    def test_area_total_two_marks_and_merged(self):
        try:
            import cv2
            from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS
        except Exception as e:   # noqa
            self.skipTest(str(e))
        tr = ColorMarkerTracker({"izquierda": DEFAULT_MARKERS["izquierda"]}, 80, 40, 0.0, 5)
        areas = []
        for open_mm in (12.0, 5.0):
            img = _jaws(np.full((720, 1280, 3), (70, 80, 110), np.uint8), (640, 360), 0.17, 914.0, (230, 200, 0), open_mm)
            tr.update(img, 108, 0.25); areas.append(tr.area_total["izquierda"])
        self.assertAlmostEqual(areas[0], areas[1], delta=0.1 * areas[0])    # abierta (2 blobs) ~ cerrada (1 blob fusionado)


if __name__ == "__main__":
    unittest.main()
