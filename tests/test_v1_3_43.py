"""v1.3.43: lo que se integro de la 1.3.42 de Oswaldo (salida GPU opcional, camara/vision no bloqueantes, ports
menores, colision CSR tras flag OFF) con todos los defaults como en v1.3.41."""
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
from collections import deque
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_TI = importlib.util.find_spec("taichi") is not None
HAS_GL = importlib.util.find_spec("moderngl") is not None


def _gl_ctx():
    from endotrainer.sim3d.render_gl import create_context
    try:
        return create_context()
    except Exception as e:  # noqa
        raise unittest.SkipTest(f"sin contexto OpenGL: {e!r}")


class TestVersionYDefaults(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.47")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], "1.3.47")

    def test_defaults_como_v1_3_41(self):
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT, fp_on
        from endotrainer.tracking.vision_worker import vision_worker_on
        from endotrainer.core.camera import camera_kwargs
        self.assertEqual(FISICA_PERF_DEFAULT["colision_csr"], "off")
        self.assertFalse(fp_on({}, "colision_csr"))
        self.assertEqual(FISICA_PERF_DEFAULT["kernel_subpaso"], "off")
        self.assertFalse(vision_worker_on({}))
        self.assertEqual(camera_kwargs({}), {})                       # exposicion / WB / open_params: OFF
        self.assertEqual(camera_kwargs({"exposure": -6, "auto_wb": 0, "fps": 30}), {"exposure": -6, "auto_wb": 0})

    def test_display_choice(self):
        from endotrainer.sim3d.app3d import display_choice
        self.assertEqual(display_choice({}), "opencv")
        self.assertEqual(display_choice({"display": {"backend": "glfw"}}), "glfw")
        self.assertEqual(display_choice({"display": {"backend": "glfw"}}, "opencv"), "opencv")   # --display gana
        self.assertEqual(display_choice({}, "GLFW"), "glfw")
        self.assertEqual(display_choice({"display": {"backend": "auto"}}), "opencv")            # desconocido -> opencv

    def test_sin_glfw_vuelve_a_opencv(self):
        from endotrainer.sim3d import app3d, window_gl
        with mock.patch.object(window_gl, "glfw_available", return_value=False), \
                mock.patch.object(app3d.backend, "init") as ini:
            self.assertIsNone(app3d._open_gl_window({"display": {"backend": "glfw"}}, None, 320, 180, "cpu", "pelvis"))
            ini.assert_not_called()
        with mock.patch.object(app3d.backend, "init") as ini:            # opencv: ni ventana ni init previo
            self.assertIsNone(app3d._open_gl_window({}, None, 320, 180, "cpu", "pelvis"))
            ini.assert_not_called()

    def test_backend_init_no_se_traga_errores(self):
        from endotrainer.sim3d import app3d, window_gl
        with mock.patch.object(window_gl, "glfw_available", return_value=True), \
                mock.patch.object(app3d.backend, "init", side_effect=RuntimeError("sin backend")):
            with self.assertRaises(RuntimeError):
                app3d._open_gl_window({}, "glfw", 320, 180, "cpu", "pelvis")

    def test_main3d_tiene_display(self):
        with open(os.path.join(ROOT, "main3d.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--display"', src); self.assertIn("display=a.display", src)


class TestCamaraYVision(unittest.TestCase):
    def test_read_latest_modo_prueba(self):
        from endotrainer.core.camera import Camera
        cam = Camera(test=True, width=64, height=48)
        f, new = cam.read_latest()
        self.assertTrue(new); self.assertEqual(f.shape[:2], (48, 64))

    def test_read_latest_hilo_sin_bloquear(self):
        from endotrainer.core.camera import Camera
        cam = Camera(test=True, width=64, height=48)
        cam.test = False; cam.threaded = True; cam.freeze_timeout_s = 0.3
        fr = np.full((48, 64, 3), 7, np.uint8)
        with cam._cond:
            cam._latest = fr; cam._latest_meta = (5, 1.25); cam._latest_wall_t = time.perf_counter(); cam._seq = 1
        f, new = cam.read_latest()
        self.assertTrue(new); self.assertIs(f, fr); self.assertEqual((cam.frame_index, cam.frame_t), (5, 1.25))
        t = time.perf_counter(); f, new = cam.read_latest()
        self.assertLess(time.perf_counter() - t, 0.05)                    # no bloquea esperando otro frame
        self.assertFalse(new); self.assertTrue(cam.fresh)
        cam._latest_wall_t = time.perf_counter() - 1.0                    # mas viejo que freeze_timeout_s
        f, new = cam.read_latest()
        self.assertFalse(new); self.assertFalse(cam.fresh); self.assertTrue(cam.frozen)

    def test_vision_worker_poll_try_submit(self):
        from endotrainer.tracking.vision_worker import VisionWorker
        ev = threading.Event()

        def fn(job):
            ev.wait(2.0)
            return {"x": job["x"]}
        w = VisionWorker(fn).start(); self.addCleanup(w.stop, 2.0)
        self.assertIsNone(w.poll())
        self.assertTrue(w.try_submit({"x": 1}))
        self.assertFalse(w.try_submit({"x": 2}))                          # ocupado: no bloquea, no se acepta
        ev.set()
        t = time.time(); r = None
        while r is None and time.time() - t < 3:
            r = w.poll(); time.sleep(0.005)
        self.assertEqual(r["x"], 1)
        self.assertIsNone(w.poll())


class TestPortsMenores(unittest.TestCase):
    def test_ray_lens_igual_a_ray_len(self):
        from endotrainer.tracking.shaft import _ray_len, _ray_lens
        rng = np.random.default_rng(3)
        angs = np.radians(np.arange(0, 360, 3.0)); u = np.stack([np.cos(angs), np.sin(angs)], 1)
        u = np.vstack([u, [[1, 0], [0, 1], [-1, 0], [0, -1], [0, 0]]])
        for _ in range(20):
            tx, ty = rng.uniform(0, 639), rng.uniform(0, 359)
            ref = np.array([_ray_len((tx, ty), uu, 640, 360) for uu in u])
            np.testing.assert_allclose(_ray_lens(tx, ty, u, 640, 360), ref, rtol=0, atol=1e-9)

    def test_grasp_por_mano(self):
        from endotrainer.core.grasp import GraspMonitor
        from endotrainer import shared
        g = dict(shared.data()["grasp"]); g["por_mano"] = {"izquierda": [0.3, 0.5], "derecha": [0.6, 0.4], "x": "malo"}
        gm = GraspMonitor(g)
        self.assertEqual(gm.thr["izquierda"], (0.3, 0.5))
        self.assertEqual(gm.thr["derecha"], (0.4, 0.6))                   # invertidos: ordenados + aviso
        self.assertNotIn("x", gm.thr)
        self.assertTrue(any("por_mano.derecha" in a for a in gm.avisos))
        self.assertEqual(GraspMonitor(dict(shared.data()["grasp"])).thr, {})   # sin por_mano: como antes

    def test_live_jaw_defaults_descarta_por_mano_en_px(self):
        from endotrainer.sim3d.app3d import live_jaw_defaults
        _, g, _ = live_jaw_defaults({"jaw_scale_norm": True}, {"close_threshold": 0.2, "open_threshold": 0.3, "por_mano": {"izquierda": [0.2, 0.3]}})
        self.assertIsNone(g)

    def test_parche_7x7(self):
        import inspect
        from endotrainer.setup_wizard import sample_hsv
        self.assertEqual(inspect.signature(sample_hsv).parameters["k"].default, 3)
        img = np.zeros((40, 40, 3), np.uint8); img[17:24, 17:24] = (0, 0, 255)     # cinta de 7 px
        h = sample_hsv(img, 20, 20)
        self.assertEqual(int(h[2]), 255)                                  # 7x7: solo la cinta

    def test_session_nombre_unico(self):
        from endotrainer.core import session as S
        from datetime import datetime as _dt

        class FixedDT(_dt):
            @classmethod
            def now(cls, tz=None):
                return _dt(2026, 11, 22, 10, 0, 0, 123456)
        s = S.Session.__new__(S.Session)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "datetime", FixedDT), \
                mock.patch.object(S.Session, "report", return_value={"ok": 1}):
            s.save(None, None, outdir=d); s.save(None, None, outdir=d)
            names = sorted(os.listdir(d))
        self.assertEqual(names, ["session_20261122_100000_123456.json", "session_20261122_100000_123456_1.json"])


class TestOverlayLayer(unittest.TestCase):
    def test_capa_reproduce_el_dibujo_opencv(self):
        from endotrainer.sim3d.window_gl import overlay_layer, composite_premult
        rng = np.random.default_rng(1)
        scene = rng.integers(0, 256, (180, 320, 3), np.uint8)

        def draw(img):
            r = img[10:60, 10:200]; r[:] = cv2.convertScaleAbs(r, alpha=0.40)
            h = img[150:180]; h[:] = cv2.addWeighted(np.full_like(h, (60, 40, 0)), 0.7, h, 0.3, 0)
            cv2.putText(img, "HUD 1.3.43", (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, 0), (319, 179), (0, 0, 255), 3)
            return img
        ref = draw(scene.copy())
        rgba, any_ = overlay_layer(draw, 320, 180)
        self.assertTrue(any_)
        out = composite_premult(scene, rgba)
        self.assertLessEqual(int(np.abs(out.astype(int) - ref).max()), 3)
        rgba0, any0 = overlay_layer(lambda img: img, 320, 180)
        self.assertFalse(any0); self.assertEqual(int(rgba0.max()), 0)


@unittest.skipUnless(HAS_GL, "moderngl no instalado")
class TestPresentTarget(unittest.TestCase):
    def test_lectura_del_fbo_propio_no_tras_swap(self):
        """La captura (s / grabacion / tarjeta) sale del FBO propio: valida aunque el back buffer quede basura tras swap."""
        from endotrainer.sim3d.window_gl import PresentTarget
        ctx = _gl_ctx(); self.addCleanup(ctx.release)
        pt = PresentTarget(ctx, 64, 32); self.addCleanup(pt.release)
        scr_rb = ctx.renderbuffer((64, 32), 4); scr = ctx.framebuffer([scr_rb])     # "pantalla" simulada
        fbo = pt.begin(); fbo.clear(1.0, 0.0, 0.0, 1.0)                              # rojo (RGB)
        ctx.scissor = (0, 0, 16, 32); fbo.clear(0.0, 1.0, 0.0, 1.0); ctx.scissor = None   # franja verde a la izquierda
        seen = {}

        def swap():                                                                  # tras swap: back buffer indefinido
            seen["antes"] = np.frombuffer(scr.read(components=3), np.uint8).reshape(32, 64, 3)[::-1, :, ::-1].copy()
            scr.clear(0.5, 0.1, 0.9, 1.0)
        pt.present(scr, (64, 32), swap)
        img = pt.read_bgr()
        self.assertEqual(tuple(img[5, 40]), (0, 0, 255)); self.assertEqual(tuple(img[5, 5]), (0, 255, 0))
        self.assertTrue(np.array_equal(seen["antes"], img))                          # la pantalla recibio lo mismo
        after = np.frombuffer(scr.read(components=3), np.uint8).reshape(32, 64, 3)[::-1, :, ::-1]
        self.assertFalse(np.array_equal(after, img))                                 # leer la pantalla daria basura
        self.assertTrue(np.array_equal(pt.read_bgr(), img))
        # capa de pantalla (REC/avisos): va a la pantalla, NO al FBO propio (como en OpenCV no va a la captura)
        layer = np.zeros((32, 64, 4), np.uint8); layer[:4, :] = (255, 255, 255, 255)
        pt.present(scr, (64, 32), lambda: seen.__setitem__("antes", np.frombuffer(scr.read(components=3), np.uint8).reshape(32, 64, 3)[::-1, :, ::-1].copy()), screen_layer=layer)
        self.assertEqual(tuple(seen["antes"][1, 40]), (255, 255, 255))
        self.assertEqual(tuple(pt.read_bgr()[1, 40]), (0, 0, 255))
        # ventana de otro tamano (DPI): blit escalado
        scr2_rb = ctx.renderbuffer((128, 64), 4); scr2 = ctx.framebuffer([scr2_rb])
        pt.present(scr2, (128, 64), None)
        big = np.frombuffer(scr2.read(components=3), np.uint8).reshape(64, 128, 3)[::-1, :, ::-1]
        self.assertEqual(tuple(big[10, 100]), (0, 0, 255)); self.assertEqual(tuple(big[10, 8]), (0, 255, 0))
        for o in (scr, scr_rb, scr2, scr2_rb):
            o.release()


@unittest.skipUnless(HAS_TI and HAS_GL, "taichi/moderngl no instalados")
class TestSalidaGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.app3d import Sim3D, synthetic_box_frame
        try:
            cls.sim = Sim3D(320, 180, "test", "cpu", verbose=False)
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"Sim3D no disponible: {e!r}")
        R0, t0 = cls.sim.scope.pose()
        cls.raw = synthetic_box_frame(cls.sim, R0, t0, 320, 180)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_render_to_screen_igual_que_render(self):
        from endotrainer.sim3d.window_gl import PresentTarget
        sim = self.sim; R0, t0 = sim.scope.pose()
        W, Hh = sim.tissue.cfg["field_m"]
        for occ in (False, True):
            tools = [{"pos": np.array([W * 0.5, Hh * 0.5, 0.025]), "axis": np.array([0.3, -0.4, 0.85]), "len": 0.16,
                      "jaw": "ABIERTA", "cautery": False, "occ": occ, "occ_eje": occ}]
            a = sim.renderer.render(self.raw, sim.K, R0, t0, 1.0, tools, 0.96)
            pt = PresentTarget(sim.renderer.ctx, 320, 180)
            try:
                sim.renderer.render_to_screen(self.raw, sim.K, R0, t0, 1.0, tools, 0.96, mirror=False, target_fbo=pt.begin())
                b = pt.read_bgr()
                sim.renderer.render_to_screen(self.raw, sim.K, R0, t0, 1.0, tools, 0.96, mirror=True, target_fbo=pt.begin(), upload_cam=False)
                c = pt.read_bgr()
            finally:
                pt.release()
            self.assertLessEqual(int(np.abs(a.astype(int) - b).max()), 2)
            self.assertLessEqual(int(np.abs(a[:, ::-1].astype(int) - c).max()), 2)

    def test_frame_gl_igual_que_opencv_con_hud(self):
        from endotrainer.sim3d.app3d import GL_FRAME
        from endotrainer.sim3d.window_gl import PresentTarget
        sim = self.sim
        sim.frame(self.raw, 1.0)
        with mock.patch.object(sim.tissue, "step", lambda *a, **k: None):
            for mirror, gl in ((False, False), (True, True)):
                sim.mirror, sim.show_gl = mirror, gl
                a = sim.frame(self.raw, 2.0)
                pt = PresentTarget(sim.renderer.ctx, 320, 180); sim.gl_out = pt
                try:
                    r = sim.frame(self.raw, 2.0)
                    b = pt.read_bgr()
                finally:
                    sim.gl_out = None; pt.release()
                self.assertIs(r, GL_FRAME)
                self.assertLessEqual(int(np.abs(a.astype(int) - b).max()), 3)
        sim.mirror = False; sim.show_gl = False

    def test_bucle_gl_captura_s_y_tarjeta_desde_fbo(self):
        """Bucle GLFW con una ventana falsa (headless): la captura de s y el ultimo out (tarjeta final) salen del FBO
        propio; fisica: un paso por fotograma NUEVO de camara (sin fotograma nuevo no se simula)."""
        from endotrainer.sim3d import app3d
        from endotrainer.sim3d.window_gl import PresentTarget
        from endotrainer.core.camera import ScoringClock
        sim = self.sim

        class FakeCam:
            def __init__(s):
                s.n = 0; s.fresh = True; s.frame_index = 0; s.frame_t = 0.0

            def read_latest(s):
                s.n += 1
                new = s.n % 2 == 1                # un fotograma nuevo cada 2 lecturas
                if new:
                    s.frame_index += 1
                return self.raw, new

            def capture_fps(s):
                return 30.0

        class FakeWin:
            def __init__(s):
                s.target = PresentTarget(sim.renderer.ctx, 320, 180); s.keys = deque(); s.presents = 0

            def should_close(s): return False
            def poll_events(s): pass

            def poll_key(s):
                if s.presents == 3 and not s.keys and not getattr(s, "_sent", False):
                    s._sent = True; s.keys.extend([ord('s'), ord('q')])
                return s.keys.popleft() if s.keys else -1

            def present(s, screen_layer=None):
                s.target.present(None, None, None, screen_layer=screen_layer); s.presents += 1

            def read_screen_bgr(s): return s.target.read_bgr()

        rec = mock.Mock(); rec.active = False
        sim.loop_ms = {"camara_lectura": deque(maxlen=600), "frame_3d": deque(maxlen=600), "pantalla": deque(maxlen=600)}
        win = FakeWin(); cam = FakeCam(); shots = []
        steps = []
        orig_step = sim.tissue.step
        try:
            with mock.patch.object(sim.tissue, "step", side_effect=lambda *a, **k: (steps.append(1), orig_step(*a, **k))[1]):
                app3d._run_live_loop_gl(sim, win, cam, ScoringClock(), rec, None, None, None, sim.mouse,
                                        lambda *a, **k: {}, lambda p, img: shots.append(img.copy()))
            self.assertEqual(len(steps), 3)                               # 3 fotogramas nuevos -> 3 pasos
            self.assertEqual(win.presents, 3)
            self.assertEqual(len(shots), 1)
            self.assertTrue(np.array_equal(shots[0], win.target.read_bgr()))
            self.assertTrue(np.array_equal(sim._last_out, shots[0]))
            self.assertEqual(sim.salida["backend"], "glfw"); self.assertEqual(sim.salida["fps_camara"], 30.0)
            self.assertIsNone(sim.gl_out)
        finally:
            win.target.release()


@unittest.skipUnless(HAS_TI, "taichi no instalado")
class TestColisionCSR(unittest.TestCase):
    def test_csr_igual_a_fuerza_bruta(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.sim3d.xpbd import XPBDSolver
        for proc in ("colecistectomia", "pelvis"):
            sim = Sim3D(320, 180, "test", "cpu", verbose=False, procedure=proc)
            try:
                sc, cfg = sim.tissue.scene, sim.tissue.cfg
                for fused in ("off", "on"):
                    c2 = {**cfg, "fisica_perf": {**cfg["fisica_perf"], "kernel_subpaso": fused}}
                    a = XPBDSolver(sc, c2, csr=False); b = XPBDSolver(sc, c2, csr=True)
                    self.assertFalse(a.csr); self.assertTrue(b.csr)
                    self.assertLess(b.vseg_pairs, b.n * b.ns)
                    W, H = cfg["field_m"]
                    for k in range(20):
                        tip = np.array([W * 0.5 + 0.01 * np.sin(k / 5), H * 0.5, 0.01 - 0.0005 * k], np.float32)
                        for s_ in (a, b):
                            s_.step(1 / 60, 4, [tip, None], [0.004, 0.0], [None, None])
                    self.assertTrue(np.array_equal(a.positions(), b.positions()), (proc, fused))
            finally:
                sim.close()

    def test_flag_off_por_defecto_en_el_tejido(self):
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(320, 180, "test", "cpu", verbose=False)
        try:
            self.assertFalse(sim.tissue.solver.csr)
        finally:
            sim.close()


@unittest.skipUnless(HAS_TI and HAS_GL, "taichi/moderngl no instalados")
class TestProfundidadUnaCinta(unittest.TestCase):
    def test_sin_division_con_una_cinta_sin_fusion(self):
        from endotrainer.sim3d.app3d import Sim3D, depth_from_area
        sim = Sim3D(320, 180, "test", "cpu", verbose=False)
        try:
            f = float(sim.K[0, 0]); mm = sim.depth_cfg["marker_mm"]
            sim._areas = {"izquierda": 400.0}; sim._closing = {"izquierda": False}
            sim._jaw_blobs = {"izquierda": 2}; sim._jaw_mode = {"izquierda": "dos"}
            z2 = sim._tip_depth("izquierda")
            self.assertAlmostEqual(z2, depth_from_area(200.0, f, mm))     # dos cintas: area / 2 (como siempre)
            sim._jaw_blobs = {"izquierda": 1}; sim._jaw_mode = {"izquierda": "retenida"}
            self.assertAlmostEqual(sim._tip_depth("izquierda"), z2)       # una cinta: se congela la ultima valida
            sim._depth_frozen.clear()
            z1 = sim._tip_depth("izquierda")
            self.assertAlmostEqual(z1, depth_from_area(400.0, f, mm))     # sin previa: area de UNA cinta, sin /2
            self.assertAlmostEqual(z2 / z1, 2 ** 0.5, places=3)           # el salto x1,41 que se corrige
            sim._jaw_mode = {"izquierda": "fusion"}; sim._depth_frozen.clear()
            self.assertAlmostEqual(sim._tip_depth("izquierda"), z2)       # blob fusionado: /2 (como siempre)
        finally:
            sim.close()

    def test_cache_de_superficie(self):
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(320, 180, "test", "cpu", verbose=False)
        try:
            T = sim.tissue
            v1 = T._surface_verts(); self.assertTrue(np.array_equal(v1, np.unique(T.surface())))
            self.assertIs(T._surface_verts(), v1)
            T.topo += 1; T._surf = None
            self.assertIsNot(T._surface_verts(), v1)
        finally:
            sim.close()


class TestWebCongelada(unittest.TestCase):
    def test_readme_y_changelog_marcan_web_congelada(self):
        # 1.3.47: el README publicado ya no lleva el changelog por versión: el de 1.3.43 vive en FEATURES.md; el README
        # conserva el aviso de que web/ está congelada.
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        with open(os.path.join(ROOT, "FEATURES.md"), encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("## 1.3.43", txt)
        self.assertIn("CONGELAD", (txt + readme).upper())
        self.assertIn("CONGELAD", readme.upper())
        self.assertIn("--display glfw", txt)


if __name__ == "__main__":
    unittest.main()
