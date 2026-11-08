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


if __name__ == "__main__":
    unittest.main()
