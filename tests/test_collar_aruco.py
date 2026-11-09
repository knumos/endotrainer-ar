import math, os, tempfile, unittest
from pathlib import Path
import yaml
import numpy as np
try:
    import cv2
    from endotrainer.sim3d.ar import COLLAR_DEFAULT, CollarTracker, collar_cfg, make_collar, intrinsics
    from endotrainer.sim3d import app3d
    OK = hasattr(cv2, "aruco")
except Exception:
    OK = False


def scene(ids_pos, w=640, h=480, side=60):
    img = np.full((h, w), 255, np.uint8)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (x, y) in ids_pos.items():
        img[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(dic, i, side)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@unittest.skipUnless(OK, "dependencias 3D/aruco no disponibles")
class Collar(unittest.TestCase):
    def setUp(self):
        self.cfg = {"aruco": {"dict": "DICT_4X4_50", "ids": [0, 1, 2, 3]}}
        K, dist = intrinsics(640, 480, 70.0)
        self.t = CollarTracker(self.cfg, K, dist)

    def test_hands_and_sheet_ignored(self):
        seen = self.t.detect(scene({5: (60, 100), 9: (400, 100), 0: (250, 300)}))
        self.assertEqual(seen["izquierda"]["id"], 5)
        self.assertEqual(seen["derecha"]["id"], 9)
        self.assertEqual(set(seen), {"izquierda", "derecha"})
        self.assertGreater(seen["izquierda"]["dist_m"], 0)

    def test_no_collar_empty(self):
        self.assertEqual(self.t.detect(scene({0: (60, 100), 2: (400, 100)})), {})

    def test_ids_never_sheet(self):
        c = collar_cfg(self.cfg["aruco"])
        ids = c["ids"]["izquierda"] + c["ids"]["derecha"]
        self.assertEqual(ids, [4, 5, 6, 7, 8, 9, 10, 11])
        with self.assertRaises(ValueError):
            collar_cfg(self.cfg["aruco"], {"ids": {"izquierda": [3, 4]}})

    def test_direct_shaft_defaults(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
        local = config["tracking"]["collar"]
        for c in (COLLAR_DEFAULT, collar_cfg(), local, collar_cfg(self.cfg["aruco"], local)):
            self.assertEqual(c["marker_mm"], 3)
            self.assertEqual(c["diameter_mm"], 5)
        self.assertEqual(config["tracking"]["depth"]["marker_mm"], 10)
        np.testing.assert_allclose(np.ptp(self.t.obj, axis=0), [0.003, 0.003, 0])

    def test_pose_surface_to_axis(self):
        # Tilted marker avoids the exactly frontal IPPE degeneracy; axis offset is 2.5 mm behind the printed face.
        r = np.array([2.9, 0.2, 0.])
        t = np.array([0., 0., 0.1])
        points, _ = cv2.projectPoints(self.t.obj, r, t, self.t.K, self.t.dist)
        seen = self.t.detect(corners=[points.reshape(1, 4, 2)], ids=np.array([[4]]))
        R, _ = cv2.Rodrigues(r)
        np.testing.assert_allclose(seen["izquierda"]["tvec"], t - R[:, 2] * 0.0025, atol=1e-6)
        # el eje queda DETRAS de la cara impresa (mas lejos de la optica), nunca delante
        self.assertGreater(seen["izquierda"]["dist_m"], float(np.linalg.norm(t)))
        self.assertAlmostEqual(seen["izquierda"]["side_px"], float(np.mean(np.linalg.norm(points.reshape(4, 2) - np.roll(points.reshape(4, 2), -1, 0), axis=1))), places=6)

    def test_layout_physical_size_and_gap(self):
        c = collar_cfg()
        m, circ = c["marker_mm"], math.pi * c["diameter_mm"]
        gap = circ / 4 - m
        self.assertGreater(gap, 0)
        self.assertAlmostEqual(gap, 0.9269908169872414)
        self.assertAlmostEqual(circ + 8, 23.707963267948966)  # wrap + glue flap
        with tempfile.TemporaryDirectory() as d:
            dpi = 600
            mm = lambda v: int(round(v / 25.4 * dpi))
            img = make_collar(self.cfg, os.path.join(d, "c.png"), dpi=dpi)
            dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            for row, ids in enumerate(c["ids"].values()):
                previous_end = None
                for k, i in enumerate(ids):
                    x = mm(40 + gap / 2 + k * (m + gap))
                    y = mm(40 + row * 60 + 4)
                    side = mm(m)
                    self.assertLessEqual(abs(side * 25.4 / dpi - 3), 25.4 / dpi / 2)
                    np.testing.assert_array_equal(img[y:y + side, x:x + side],
                                                  cv2.aruco.generateImageMarker(dic, i, side))
                    if previous_end is not None:
                        self.assertGreater(x, previous_end)
                        self.assertTrue(np.all(img[y:y + side, previous_end:x] == 255))
                    previous_end = x + side
                    self.assertLess(previous_end, mm(40 + circ))

    def test_generator_ids(self):
        d = tempfile.mkdtemp(); p = os.path.join(d, "c.png")
        img = make_collar(self.cfg, p, dpi=300)
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        _, ids, _ = det.detectMarkers(img)
        self.assertEqual(sorted(int(i) for i in ids.ravel()), list(range(4, 12)))

    def test_fallback_color_path(self):
        class S:  # sin collar: collar_seen devuelve {} -> camino color/tamano de 1.3.14
            collar = None
        self.assertEqual(app3d.Sim3D.collar_seen(S(), None), {})


@unittest.skipUnless(OK, "dependencias 3D/aruco no disponibles")
class CollarReliability(unittest.TestCase):
    """v1.3.20: collar opcional (off), solo diagnostico; se ignora si el lado < 20 px o la deteccion < 50 %."""
    def _sim(self):
        from types import SimpleNamespace
        sim = app3d.Sim3D.__new__(app3d.Sim3D)
        sim.collar = SimpleNamespace(c={"ids": {"izquierda": [4, 5, 6, 7], "derecha": [8, 9, 10, 11]}})
        sim._collar_hist = {}; sim.collar_status = {}; sim._collar = {}
        return sim

    def test_small_markers_ignored(self):
        sim = self._sim(); cs = {"id": 9, "side_px": 12.0, "dist_m": 0.2}
        for _ in range(30):
            out = sim._collar_reliable({"derecha": cs}, {"derecha": (10, 10)})
        self.assertEqual(out, {}); st = sim.collar_status["derecha"]
        self.assertFalse(st["fiable"]); self.assertIn("lado 12 px", st["nota"])
        sim._collar = out; self.assertIn("collar ignorado", sim._collar_hud("derecha"))

    def test_intermittent_ignored_then_reliable(self):
        sim = self._sim(); cs = {"id": 5, "side_px": 30.0}
        for i in range(30):
            out = sim._collar_reliable({"izquierda": cs} if i % 3 == 0 else {}, {"izquierda": (1, 1)})
        self.assertEqual(out, {}); self.assertIn("detección 33%", sim.collar_status["izquierda"]["nota"])
        for _ in range(30):
            out = sim._collar_reliable({"izquierda": cs}, {"izquierda": (1, 1)})
        self.assertEqual(out["izquierda"]["id"], 5); self.assertTrue(sim.collar_status["izquierda"]["fiable"])

    def test_defaults_off(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / ("config.yaml" if (Path(__file__).resolve().parents[1] / "config.yaml").exists() else "config.yaml.example")).read_text(encoding="utf-8"))
        self.assertFalse(config["tracking"]["collar"]["enabled"])
        self.assertFalse(config["tracking"]["depth"]["enabled"])


try:
    import importlib.util
    SIM = OK and importlib.util.find_spec("taichi") is not None
except Exception:
    SIM = False


@unittest.skipUnless(SIM, "taichi/sim3d no disponible")
class CollarNeverMovesTip(unittest.TestCase):
    def test_collar_alone_does_not_create_tip(self):
        """1.3.15-1.3.19: sin cinta verde, la punta derecha se ponia en el pixel del collar (en el vastago). Ya no."""
        sim = app3d.Sim3D(1280, 720, "test", "cpu", {"tracking": {"collar": {"enabled": True}}}, procedure="hemicolectomia_izq", verbose=False)
        sim.mode = "virtual"
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None); sim.mouse["enabled"] = False
        img = scene({9: (600, 300)}, 1280, 720, 60)
        for i in range(12):
            sim.frame(img, i / 30)
        self.assertNotIn("derecha", sim._last_px)
        self.assertEqual(sim.tissue.grab, {})
        self.assertIn("derecha", sim.collar_status)


if __name__ == "__main__":
    unittest.main()
