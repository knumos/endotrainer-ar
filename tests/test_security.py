"""Defensive hardening tests: mocked capture and UI only, never real cameras."""
import json
import os
from pathlib import Path
import stat
import tempfile
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from endotrainer.core import app
from endotrainer.core.camera import Camera, ScoringClock, synthetic_frame, live_frame
from endotrainer.core.session import Session
from endotrainer.core.storage import private_dir, private_open

ROOT = Path(__file__).resolve().parents[1]


class TestCameraFreshness(unittest.TestCase):
    def test_read_failure_freezes_then_recovers_without_hardware(self):
        image = np.zeros((24, 32, 3), np.uint8)
        capture = Mock(); capture.isOpened.return_value = True
        capture.read.side_effect = [(True, image), (False, None), (True, image + 1)]
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=capture):
            cam = Camera(backend="any")
            cam.read(); self.assertTrue(cam.fresh); self.assertEqual(cam.frame_state, "vigente")
            frozen = cam.read(); self.assertFalse(cam.fresh); self.assertEqual(cam.frame_state, "congelada")
            np.testing.assert_array_equal(frozen, image)
            cam.read(); self.assertTrue(cam.fresh); self.assertEqual(cam.frame_state, "vigente")
            cam.release()

    def test_no_camera_is_not_silently_a_scored_demo(self):
        capture = Mock(); capture.isOpened.return_value = False
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=capture):
            cam = Camera(width=32, height=24, backend="any")
            self.assertEqual(cam.read().shape, (24, 32, 3))
            self.assertFalse(cam.fresh); self.assertEqual(cam.frame_state, "sin_imagen")

    def test_explicit_test_mode_is_fresh_synthetic_input(self):
        with patch("endotrainer.core.camera.cv2.VideoCapture") as capture:
            cam = Camera(width=32, height=24, test=True)
            cam.read(); self.assertTrue(cam.fresh); self.assertEqual(cam.frame_state, "sintetica")
            capture.assert_not_called()

    def test_scoring_clock_excludes_pause_and_first_recovery_gap(self):
        c = ScoringClock()
        got = [c.advance(t, good) for t, good in [(10, True), (11, True), (20, False), (40, False), (41, True), (42, True)]]
        self.assertEqual(got, [10, 11, 11, 11, 11, 12])

    def test_2d_frozen_frame_skips_scoring_and_excludes_time_gap(self):
        # Determinista: report() lleva "fecha" con datetime.now() (resolucion de 1 s); con carga, las dos llamadas
        # podian caer a ambos lados de un cambio de segundo (~1 de 18 ejecuciones). Se fija el reloj de pared del
        # informe; los tiempos de la simulacion ya van con now explicito. No cambia ningun umbral del producto.
        clock = patch("endotrainer.core.session.datetime", SimpleNamespace(now=lambda: datetime(2026, 11, 11, 3, 0, 0)))
        clock.start(); self.addCleanup(clock.stop)
        st = app.State({"tracking": {"enabled": False}}); st.mode = 2
        image = synthetic_frame(320, 180)
        app.render(image, st, now=10)
        app.render(image, st, now=11)
        before = st.session.report(st, st.alerts)
        with patch("endotrainer.core.app.process", wraps=app.process) as process:
            app.render(image, st, now=30, fresh=False)
            process.assert_not_called()
        self.assertEqual(st.session.report(st, st.alerts), before)
        app.render(image, st, now=31, fresh=True)
        self.assertEqual(st.session.report(st, st.alerts)["duracion_s"], 1)
        app.render(image, st, now=32, fresh=True)
        self.assertEqual(st.session.report(st, st.alerts)["duracion_s"], 2)

    def test_3d_live_gate_does_not_call_simulation_when_frozen(self):
        gate = live_frame; sim = Mock(); image = np.zeros((100, 640, 3), np.uint8)
        out = gate(sim, image, 10, False)
        sim.frame.assert_not_called(); self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out.max()), 0)
        gate(sim, image, 11, True); sim.frame.assert_called_once_with(image, 11)


class TestPrivateSession(unittest.TestCase):
    def test_default_save_has_no_image_and_opt_in_keeps_manual_image(self):
        st = app.State({"tracking": {"enabled": False}})
        with tempfile.TemporaryDirectory() as d:
            outdir = str(Path(d) / "sessions")
            stem, _ = st.session.save(st, st.alerts, outdir=outdir)
            self.assertTrue(Path(stem + ".json").exists()); self.assertFalse(Path(stem + ".png").exists())
            image = synthetic_frame(320, 180)
            stem2, _ = st.session.save(st, st.alerts, image, outdir, with_image=True)
            self.assertTrue(Path(stem2 + ".png").exists()); self.assertNotEqual(stem, stem2)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(os.stat(outdir).st_mode), 0o700)
                for p in Path(outdir).iterdir(): self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)

    def run_mocked_2d(self, directory, keys, opt_in=False):
        image = synthetic_frame(320, 180)
        camera = Mock(); camera.status = ""; camera.fresh = True; camera.read.return_value = image
        cfg = {"camera": {"width": 320, "height": 180}, "tracking": {"enabled": False},
               "screenshots_dir": str(Path(directory) / "shots"), "sessions_dir": str(Path(directory) / "sessions"),
               "session": {"save_image_on_exit": opt_in}}
        with patch("endotrainer.core.app.Camera", return_value=camera), patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", side_effect=keys), patch.object(cv2, "destroyAllWindows"):
            app.run(cfg)
        return list((Path(directory) / "sessions").iterdir())

    def test_normal_and_fallback_2d_exit_only_writes_json(self):
        # fallback_2d invokes this same run(cfg, ...) path.
        with tempfile.TemporaryDirectory() as d:
            files = self.run_mocked_2d(d, [ord("q")])
            self.assertEqual([f.suffix for f in files], [".json"])

    def test_manual_image_and_configured_exit_image_still_work(self):
        with tempfile.TemporaryDirectory() as d:
            files = self.run_mocked_2d(d, [ord("e"), ord("q")])
            self.assertEqual(sum(f.suffix == ".png" for f in files), 1)
            self.assertEqual(sum(f.suffix == ".json" for f in files), 2)
        with tempfile.TemporaryDirectory() as d:
            files = self.run_mocked_2d(d, [ord("q")], opt_in=True)
            self.assertEqual(sorted(f.suffix for f in files), [".json", ".png"])

    def test_private_file_creation_does_not_overwrite_an_existing_result(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "result.json"
            with private_open(p) as f: json.dump({"value": 1}, f)
            with self.assertRaises(FileExistsError):
                with private_open(p) as f: json.dump({"value": 2}, f)
            self.assertEqual(json.loads(p.read_text()), {"value": 1})

    def test_windows_installer_respects_requirements_and_keeps_crlf(self):
        raw = (ROOT / "run3d_windows.bat").read_bytes(); raw.decode("ascii")
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
        self.assertNotIn(b'--no-deps "opencv-contrib-python', raw)
        self.assertEqual(raw.count(b"pip install --force-reinstall -r requirements-3d.txt"), 2)
