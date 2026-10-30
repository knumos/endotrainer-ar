"""Primer uso: asistente (colores, ArUco, guardado), eleccion de preset por FPS, informe de autodiagnostico, fallback 2D."""
import os, subprocess, sys, tempfile, unittest
import numpy as np
import cv2
import yaml
from endotrainer import setup_wizard as W
from endotrainer import shared

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frame_with_tapes():
    f = np.full((720, 1280, 3), (60, 70, 150), np.uint8)               # fondo rojizo (tejido)
    cv2.rectangle(f, (200, 300), (260, 340), (230, 220, 0), -1)          # cian (BGR)
    cv2.rectangle(f, (900, 300), (960, 340), (40, 200, 40), -1)          # verde
    cv2.line(f, (500, 500), (800, 560), (170, 40, 150), 6)               # violeta
    return f


class TestWizard(unittest.TestCase):
    def test_rango_hsv_aisla_la_cinta(self):
        f = frame_with_tapes()
        r = W.hsv_range_from_samples(f, [(230, 320), (210, 310)])
        m = W.mask_of(f, r); area, c = W.largest_blob(m)
        self.assertGreater(area, 2000); self.assertLess(abs(c[0] - 230), 5)
        self.assertEqual(int(m[100, 100]), 0)                            # el fondo no se marca

    def test_flujo_completo_y_guardado(self):
        f = frame_with_tapes()
        wz = W.Wizard([(0, f), (1, f)], {})
        self.assertEqual(wz.stage, "camera"); wz.render(f); wz.key(ord('1')); self.assertEqual(wz.res["camera"], 1)
        for p in [(230, 320), (930, 320), (650, 530)]:
            wz.render(f); wz.click(*p); out = wz.render(f); self.assertEqual(out.shape, f.shape); wz.key(13)
        self.assertEqual(wz.stage, "aruco")
        from endotrainer.sim3d.ar import make_sheet
        with tempfile.TemporaryDirectory() as d:
            make_sheet(shared.data()["sim3d_gpu"], os.path.join(d, "s.png"))
            sheet = cv2.resize(cv2.imread(os.path.join(d, "s.png")), (1280, 720))
        wz.render(sheet); self.assertEqual(wz.aruco_n, 4); wz.key(13); wz.render(f); wz.key(13)
        self.assertTrue(wz.done)
        cfg = W.apply_results({"camera": {"index": 0, "width": 1280}, "ui": {"x": 1}}, wz.res)
        self.assertEqual(cfg["camera"], {"index": 1, "width": 1280}); self.assertEqual(cfg["ui"], {"x": 1})
        self.assertIn("izquierda", cfg["tracking"]["markers"]); self.assertEqual(cfg["tracking"]["markers"]["izquierda"]["label"], "Izq.")
        self.assertEqual(cfg["suture"]["color"], "violeta"); self.assertIn("naranja", cfg["suture"]["colors"])
        self.assertTrue(cfg["primer_uso"]["aruco_4de4"])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.yaml"); open(p, "w").write("camera: {index: 0}\n")
            W.save_config(p, cfg); self.assertTrue(os.path.exists(p + ".bak"))
            self.assertEqual(yaml.safe_load(open(p, encoding="utf-8"))["camera"]["index"], 1)

    def test_saltar_mantiene_valores(self):
        f = frame_with_tapes(); wz = W.Wizard([(0, f)], {})
        self.assertEqual(wz.stage, "markers")
        for _ in range(3):
            wz.render(f); wz.key(32)
        self.assertEqual(wz.res["markers"], {}); self.assertIsNone(wz.res["thread"])
        cfg = W.apply_results({}, wz.res); self.assertNotIn("tracking", cfg)

    def test_calibracion_2d_lee_hilo_de_config(self):
        """La version 2D usa suture.colors de config.yaml (lo que guarda el asistente)."""
        from endotrainer.tracking.thread import ThreadDetector
        res = {"thread": ("naranja", {"lower": [5, 100, 100], "upper": [20, 255, 255]}), "markers": {}}
        cfg = W.apply_results({}, res)
        td = ThreadDetector({**shared.data()["suture"], **cfg["suture"]})
        self.assertEqual(td.color, "naranja"); self.assertEqual(td.colors["naranja"]["lower"], [5, 100, 100])


class TestPresetYFallback(unittest.TestCase):
    def test_pick_by_fps(self):
        try:
            from endotrainer.sim3d.app3d import pick_by_fps
        except Exception:
            self.skipTest("sin motor 3D")
        self.assertEqual(pick_by_fps([("ultra", 50), ("alta", 30), ("media", 20)], 33.3), "alta")
        self.assertEqual(pick_by_fps([("media", 60), ("baja", 45)], 33.3), "baja")
        self.assertEqual(pick_by_fps([("baja", None)], 33.3), "baja")

    def test_bat_crlf_y_sin_caracteres_no_ascii(self):
        b = open(os.path.join(ROOT, "run3d_windows.bat"), "rb").read()
        self.assertNotIn(b"\n", b.replace(b"\r\n", b"")); b.decode("ascii")
        for opt in (b"--selftest", b"--setup", b"--check"):
            self.assertIn(opt, b)

    def test_fallback_2d_si_el_3d_no_importa(self):
        """Si el motor 3D no carga, main3d guarda informes/error_3d_*.txt y (con --no-fallback) sale con codigo 2."""
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "taichi")); open(os.path.join(d, "taichi", "__init__.py"), "w").write("raise ImportError('simulado')\n")
            env = {**os.environ, "PYTHONPATH": d + os.pathsep + ROOT}
            r = subprocess.run([sys.executable, os.path.join(ROOT, "main3d.py"), "--test", "--no-fallback"], cwd=d, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertTrue(any(n.startswith("error_3d_") for n in os.listdir(os.path.join(d, "informes"))))
            self.assertIn("2D", r.stdout)
