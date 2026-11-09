"""Hoja ArUco del suelo (IDs 0-3) mal colocada (v1.3.20).

Caso real (9 nov 2026): la hoja se coloco en otra orientacion y la escena aparecia girada; con IDs pegados en esquinas
equivocadas la pose se aceptaba aunque la reproyeccion fuera de cientos de px. Ahora: puerta de reproyeccion
(~20 px, se conserva la pose anterior; la sesion real bien colocada daba 6.5 px) y aviso de hoja girada (eje x del campo no va de izquierda a derecha)."""
import unittest
import numpy as np
try:
    import cv2
    from endotrainer.sim3d.app3d import proc_cfg
    from endotrainer.sim3d.ar import ArucoRegistrar, VirtualScope, intrinsics, make_sheet, MAX_REPROJ_PX
    OK = hasattr(cv2, "aruco")
except Exception:
    OK = False


@unittest.skipUnless(OK, "dependencias 3D/aruco no disponibles")
class FloorSheet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile, os
        c = cls.c = proc_cfg("hemicolectomia_izq"); cls.W, cls.H = c["field_m"]; cls.w, cls.h = 1280, 720
        cls.K, cls.dist = intrinsics(cls.w, cls.h, c["camera"]["hfov_deg"])
        cls.R0, cls.t0 = VirtualScope(c).pose()
        with tempfile.TemporaryDirectory() as d:
            cls.sheet = make_sheet(c, os.path.join(d, "s.png"), dpi=100)
        cls.dpm = cls.sheet.shape[1] / 0.297

    def frame(self, rot_deg=0.0):
        W, H = self.W, self.H
        A = np.array([[1 / self.dpm, 0, -(0.1485 - W / 2)], [0, -1 / self.dpm, 0.105 + H / 2], [0, 0, 1]])
        a = np.radians(rot_deg); T = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        C = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1]]) @ T @ np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1]])
        M = self.K @ np.column_stack([self.R0[:, 0], self.R0[:, 1], self.t0]) @ C @ A
        img = np.full((self.h, self.w, 3), (60, 70, 105), np.uint8)
        warped = cv2.warpPerspective(cv2.cvtColor(self.sheet, cv2.COLOR_GRAY2BGR), M, (self.w, self.h), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(self.sheet.shape, 255, np.uint8), M, (self.w, self.h)) > 0
        img[mask] = warped[mask]
        return img

    def swapped(self, ids):
        """Hoja impresa con los IDs en otras esquinas (ids[k] en la esquina del ID k), vista con la misma pose."""
        import copy, tempfile, os
        c2 = copy.deepcopy(self.c); c2["aruco"]["ids"] = list(ids)
        with tempfile.TemporaryDirectory() as d:
            sheet = make_sheet(c2, os.path.join(d, "s.png"), dpi=100)
        keep, self.sheet = self.sheet, sheet
        try:
            return self.frame()
        finally:
            self.sheet = keep

    def reg(self):
        return ArucoRegistrar(self.c, self.K, self.dist)

    def test_correct_sheet_no_warning(self):
        r = self.reg(); self.assertTrue(r.update(self.frame()))
        self.assertEqual(r.n_seen, 4); self.assertLess(r.reproj, 2.0)
        self.assertIsNone(r.warning); self.assertLess(abs(r.rotation_deg), 5.0)

    def test_id_corners_match_hud_text(self):
        """ID 0 arriba-izq., 1 arriba-der., 2 abajo-der., 3 abajo-izq. vistos desde la camara (texto del aviso)."""
        r = self.reg(); r.update(self.frame())
        c = {i: (self.K @ (self.R0 @ o.mean(0) + self.t0)) for i, o in r.obj.items()}
        c = {i: v[:2] / v[2] for i, v in c.items()}
        self.assertLess(c[0][0], c[1][0]); self.assertLess(c[3][0], c[2][0])     # izquierda < derecha
        self.assertLess(c[0][1], c[3][1]); self.assertLess(c[1][1], c[2][1])     # arriba < abajo

    def test_rotated_180_warns(self):
        r = self.reg(); self.assertTrue(r.update(self.frame(180)))
        self.assertLess(r.reproj, 2.0)                    # pose coherente: solo el aviso lo delata
        self.assertIn("girada ~180", r.warning)

    def test_swapped_ids_rejected_keeps_previous_pose(self):
        r = self.reg(); good = self.frame()
        self.assertTrue(r.update(good)); R1, t1 = r.pose()
        bad = self.swapped([1, 0, 2, 3])
        self.assertTrue(r.update(bad))                    # se conserva la pose anterior
        R2, t2 = r.pose()
        np.testing.assert_allclose(R1, R2); np.testing.assert_allclose(t1, t2)
        self.assertIn("mal colocada", r.warning); self.assertGreater(r.last_rejected_reproj, MAX_REPROJ_PX)
        self.assertEqual(r.rejected, 1)

    def test_swapped_from_start_no_pose(self):
        r = self.reg()
        self.assertFalse(r.update(self.swapped([2, 3, 0, 1])))   # -> laparoscopio virtual
        self.assertIn("mal colocada", r.warning)

    def test_no_markers_clears_warning(self):
        r = self.reg(); r.update(self.frame(180)); self.assertIsNotNone(r.warning)
        r.update(np.full((self.h, self.w, 3), 90, np.uint8)); self.assertIsNone(r.warning)


if __name__ == "__main__":
    unittest.main()
