"""Pruebas headless: python -m unittest discover -s tests -v"""
import hashlib, os, unittest
import cv2
import numpy as np
from endotrainer.core.alerts import AlertManager
from endotrainer.core.anatomy import draw_structure
from endotrainer.core.camera import synthetic_frame
from endotrainer.core.drawing import Canvas
from endotrainer.core.geometry import Transform, bevel_transform
from endotrainer.overlays import build_modes
from endotrainer.tracking import ColorMarkerTracker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = [(1280, 720), (640, 480), (1920, 1080)]
BEVELS = range(-180, 181, 45)


def transforms():
    for w, h in SIZES:
        for b in BEVELS:
            for lock in (False, True):
                for sc in (1.0, 0.82):
                    yield bevel_transform(w, h, b, lock, sc, 0.1)


class TestTransform(unittest.TestCase):
    def test_roundtrip(self):
        for T in transforms():
            for p in [(0, 0), (0.5, -0.3), (-1.2, 0.8)]:
                q = T.to_norm(*T.to_px_f(*p))
                self.assertAlmostEqual(q[0], p[0], 6); self.assertAlmostEqual(q[1], p[1], 6)

    def test_model_matrix_matches_to_px(self):
        for T in transforms():
            A = T.model_to_display_matrix(200.0)
            for p in [(0.3, 0.2), (-0.9, -0.5)]:
                m = np.array([*T.norm_to_model(*p, 200.0), 1.0])
                np.testing.assert_allclose(A @ m, T.to_px_f(*p), atol=1e-6)


class TestHitTestMatchesDrawing(unittest.TestCase):
    """Cada vertice de cada estructura: distancia 0 Y pixel pintado en la capa dibujada, bajo cualquier bisel/escala."""

    def test_all_modes(self):
        modes = build_modes()
        n = 0
        for T in transforms():
            for ov in modes.values():
                cv = Canvas(np.zeros((T.h, T.w, 3), np.uint8), T=T)
                for st in ov.anatomy:
                    draw_structure(cv, st)
                cv.texts = []
                drawn = (cv.struct_mask > 0) | (cv.fill_mask > 0) | cv.compose().any(axis=2)
                for st in ov.anatomy:
                    for p in st.pts:
                        x, y = T.to_px(*p)
                        if not (0 <= x < T.w and 0 <= y < T.h):
                            continue
                        self.assertLessEqual(st.distance_px((x, y), T), 1.0, (st.name, T.rot_deg))  # <=1 px (redondeo)
                        self.assertTrue(drawn[y, x], (st.name, T.rot_deg, T.w))
                        n += 1
                    # punto lejano: fuera de la zona de aviso
                    far = T.to_px(st.pts[0][0] + 3.0, st.pts[0][1] + 3.0)
                    self.assertGreater(st.distance_px(far, T), 0.1 * T.u)
        self.assertGreater(n, 1000)

    def test_rotation_moves_hit(self):
        """El bug del simulador HTML: el hit-test debe seguir a la estructura rotada, no a la posicion sin rotar."""
        ov = build_modes()[2]
        ure = next(s for s in ov.anatomy if s.name.startswith("Uréter"))
        T0, T90 = Transform(1280, 720), Transform(1280, 720, rot_deg=90)
        p_unrot = T0.to_px(*ure.pts[-1])
        self.assertEqual(ure.distance_px(T90.to_px(*ure.pts[-1]), T90), 0.0)
        self.assertGreater(ure.distance_px(p_unrot, T90), 0.05 * T90.u)


class TestAlerts(unittest.TestCase):
    def test_levels_and_cooldown(self):
        ov = build_modes()[2]; T = bevel_transform(1280, 720, 30, False, 1.0, 0.1)
        nerve = next(s for s in ov.anatomy if s.name.startswith("N. obturador"))
        a = AlertManager({"cooldown_s": 1.0})
        on = T.to_px(*nerve.pts[1]); far = T.to_px(1.5, 0.9)
        warn = T.to_px(nerve.pts[1][0] + nerve.width / 2 + 0.06, nerve.pts[1][1])
        self.assertEqual(a.update({"izquierda": on}, ov.anatomy, T, 0.0).get(nerve.name), 2)
        self.assertEqual(a.invasions, 1)
        a.update({"izquierda": on}, ov.anatomy, T, 0.1); self.assertEqual(a.invasions, 1)       # permanecer no suma
        a.update({"izquierda": far}, ov.anatomy, T, 0.2)
        a.update({"izquierda": on}, ov.anatomy, T, 0.5); self.assertEqual(a.invasions, 1)       # en cooldown
        a.update({"izquierda": far}, ov.anatomy, T, 1.0)
        a.update({"izquierda": on}, ov.anatomy, T, 2.0); self.assertEqual(a.invasions, 2)
        self.assertEqual(a.update({"izquierda": warn}, ov.anatomy, T, 3.0).get(nerve.name), 1)

    def test_collision_relative(self):
        for w, h in SIZES:
            T = Transform(w, h); a = AlertManager({"collision_ratio": 0.06}); d = 0.06 * min(w, h)
            a.update({"izquierda": (100, 100), "derecha": (100 + 0.8 * d, 100)}, [], T, 0, collision=True)
            self.assertTrue(a.collision_now); self.assertEqual(a.collisions, 1)
            a.update({"izquierda": (100, 100), "derecha": (100 + 1.2 * d, 100)}, [], T, 5, collision=True)
            self.assertFalse(a.collision_now)


class TestDissection(unittest.TestCase):
    def test_mask_consistent_under_rotation(self):
        for T in [bevel_transform(1280, 720, b, False, 1.0, 0.1) for b in (0, 45, -120)]:
            ov = build_modes()[6]
            tip = T.to_px(0.1, 0.0)
            ov.update({"izquierda": tip}, T, 0.0)
            m = cv2.warpAffine(ov.fat, T.model_to_display_matrix(200.0), (1280, 720))
            self.assertEqual(m[tip[1], tip[0]], 0)
            fx, fy = T.to_px(0.1, 0.4)
            self.assertEqual(m[fy, fx], 255)
            self.assertGreater(ov.metrics(1.0)["zona_objetivo_despejada_pct"], 0)

    def test_full_clear(self):
        ov = build_modes()[6]; T = Transform(1280, 720)
        for y in np.arange(-0.5, 0.51, 0.04):
            for x in np.arange(-0.5, 0.66, 0.04):
                ov.update({"izquierda": T.to_px(x, y)}, T, 0.0)
        m = ov.metrics(10.0)
        self.assertGreaterEqual(m["zona_objetivo_despejada_pct"], 99.0)
        self.assertEqual(m["ganglios_expuestos"], m["ganglios_total"])


class TestTracker(unittest.TestCase):
    def test_two_hands(self):
        tr = ColorMarkerTracker(smoothing=0.0, jaw={"tip_mode": "centroide"})   # 1.3.49: estas pruebas miden el CENTROIDE (la punta distal es nueva por defecto)
        for w, h in SIZES:
            tips = {"izquierda": (int(w * 0.3), int(h * 0.4)), "derecha": (int(w * 0.7), int(h * 0.5))}
            got = tr.tips(tr.update(synthetic_frame(w, h, tips=tips)))
            for k, p in tips.items():
                self.assertIsNotNone(got[k], k)
                self.assertLess(np.hypot(got[k][0] - p[0], got[k][1] - p[1]), 3, (k, w))


class TestOriginalUntouched(unittest.TestCase):
    def test_hash(self):
        with open(os.path.join(ROOT, "endotrainer_ar_prototype.py"), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), ORIGINAL_SHA256)


ORIGINAL_SHA256 = "a404258277ee06b524b08268b02d717380c77e780756d034def8bf3fdf22cf51"

if __name__ == "__main__":
    unittest.main()
