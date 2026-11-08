import os, tempfile, unittest
import numpy as np
try:
    import cv2
    from endotrainer.sim3d.ar import CollarTracker, collar_cfg, make_collar, intrinsics
    from endotrainer.sim3d import app3d
    OK = hasattr(cv2, "aruco")
except Exception:
    OK = False


def scene(ids_pos, w=640, h=480, side=60):
    from endotrainer.sim3d.ar import COLLAR_DEFAULT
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


if __name__ == "__main__":
    unittest.main()
