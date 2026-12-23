"""v1.3.38: defaults conservadores (vision_worker, normales_kernel, jaw_robust, jaw_scale_norm OFF; config_version 4),
afinados de Phys (r pendiente no puntua, aviso «pendiente») y opcionales de Sec (c/x bajo vision_lock, aviso limitado,
validacion de F en CPU, textsafe, save_report con try/except en el reinicio)."""
import importlib.util
import os
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class TestDefaultsYMigracion(unittest.TestCase):
    def test_plantilla_config_v4_y_todo_apagado(self):
        from endotrainer.localcfg import CONFIG_VERSION
        cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8"))
        self.assertEqual(CONFIG_VERSION, 4); self.assertEqual(cfg["config_version"], 4)
        t = cfg["tracking"]
        self.assertIn(t.get("vision_worker", False), (False, "off"))      # YAML 1.1: off == false (1.3.70: la plantilla ya no fija la clave)
        self.assertFalse(t["jaw_robust"]); self.assertFalse(t.get("jaw_scale_norm", False))
        self.assertTrue(t["depth"].get("enabled", True))            # la profundidad sigue ON (1.3.36)

    def test_vision_worker_off_por_defecto(self):
        from endotrainer.tracking.vision_worker import vision_worker_on
        self.assertFalse(vision_worker_on(None)); self.assertFalse(vision_worker_on({}))
        self.assertFalse(vision_worker_on({"tracking": {"vision_worker": "off"}}))
        self.assertTrue(vision_worker_on({"tracking": {"vision_worker": "on"}}))
        self.assertTrue(vision_worker_on({"tracking": {"vision_worker": True}}))

    def test_normales_kernel_off_por_defecto_y_en_la_plantilla(self):
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT
        self.assertEqual(FISICA_PERF_DEFAULT["normales_kernel"], "off")
        src = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        self.assertIn("normales_kernel: off}", src); self.assertNotIn("normales_kernel: on}", src)

    def test_jaw_live_defaults_off(self):
        from endotrainer.sim3d.app3d import LIVE_JAW_DEFAULTS, live_jaw_defaults
        self.assertEqual(LIVE_JAW_DEFAULTS, {"jaw_robust": False, "jaw_scale_norm": False})
        t, g, n = live_jaw_defaults({}, {"close_threshold": 0.03})
        self.assertFalse(t["jaw_robust"] or t["jaw_scale_norm"]); self.assertEqual(g, {"close_threshold": 0.03}); self.assertEqual(n, [])

    def test_migracion_v3_a_v4_apaga_los_jaw_y_deja_la_profundidad(self):
        from endotrainer.localcfg import migrate
        old = {"config_version": 3, "tracking": {"jaw_robust": True, "jaw_scale_norm": True, "depth": {"enabled": True, "marker_mm": 9}}}
        cfg, notes = migrate(old)
        self.assertIs(cfg["tracking"]["jaw_robust"], False); self.assertIs(cfg["tracking"]["jaw_scale_norm"], False)
        self.assertEqual(cfg["tracking"]["depth"], {"enabled": True, "marker_mm": 9}); self.assertEqual(len(notes), 2)
        self.assertTrue(old["tracking"]["jaw_robust"])               # no muta la entrada
        # dict con parametros (jaw_robust: {far_max_mult: 2.0}) tambien cuenta como encendido
        cfg, notes = migrate({"config_version": 3, "tracking": {"jaw_robust": {"far_max_mult": 2.0}}})
        self.assertIs(cfg["tracking"]["jaw_robust"], False); self.assertEqual(len(notes), 1)
        # sin version (esquema 1) y esquema 2: tambien
        for ver in ({}, {"config_version": 2}):
            cfg, notes = migrate({**ver, "tracking": {"jaw_scale_norm": True}})
            self.assertIs(cfg["tracking"]["jaw_scale_norm"], False); self.assertTrue(any("jaw_scale_norm" in x for x in notes))

    def test_migracion_no_toca_false_ausentes_ni_v4(self):
        from endotrainer.localcfg import migrate
        for c in ({"config_version": 3, "tracking": {"jaw_robust": False}}, {"config_version": 3, "tracking": {}}, {"config_version": 3}):
            cfg, notes = migrate(c); self.assertEqual((cfg, notes), (c, []))
        c = {"config_version": 4, "tracking": {"jaw_robust": True, "jaw_scale_norm": True}}
        cfg, notes = migrate(c); self.assertEqual(cfg, c); self.assertEqual(notes, [])   # v4: eleccion del usuario, se respeta

    def test_migracion_depth_v2_sigue_igual(self):
        from endotrainer.localcfg import migrate
        cfg, notes = migrate({"config_version": 2, "tracking": {"depth": {"enabled": False}}})
        self.assertNotIn("enabled", cfg["tracking"]["depth"]); self.assertEqual(len(notes), 1)


class TestAvisoYLock(unittest.TestCase):
    def _ns(self):
        import threading as th
        from endotrainer.sim3d import app3d
        base = dict(vision_lock=th.RLock(), lock_skips={}, _notice=None)
        s = types.SimpleNamespace(**base)
        s.try_vision_lock = types.MethodType(app3d.Sim3D.try_vision_lock, s)
        return s

    def _ocupar(self, sim):
        go, done = threading.Event(), threading.Event()
        def hold():
            with sim.vision_lock:
                go.set(); done.wait(10)
        th = threading.Thread(target=hold, daemon=True); th.start(); go.wait(2)
        self.addCleanup(lambda: (done.set(), th.join(2)))

    def test_aviso_dice_pendiente_para_r_y_j_y_omitido_para_el_resto(self):
        from endotrainer.sim3d import app3d
        sim = self._ns(); self._ocupar(sim)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.01), mock.patch("builtins.print"):
            self.assertFalse(app3d._key_reset(sim)); self.assertIn("tecla r pendiente", sim._notice[0])
            app3d._key_report(sim)
            self.assertIn("tecla j pendiente", sim._notice[0]); self.assertNotIn("omitido", sim._notice[0])
            self.assertFalse(sim.try_vision_lock("HUD")); self.assertIn("HUD omitido", sim._notice[0])

    def test_print_limitado_a_una_vez_por_segundo(self):
        from endotrainer.sim3d import app3d
        sim = self._ns(); self._ocupar(sim)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.0), mock.patch("builtins.print") as pr:
            for _ in range(5):
                self.assertFalse(sim.try_vision_lock("HUD"))
            self.assertEqual(pr.call_count, 1)                      # la primera vez siempre; las demas dentro de 1 s no
            self.assertEqual(sim.lock_skips["HUD"], 5)               # pero se siguen contando
            sim._lock_print_t["HUD"] -= 1.5                           # pasa mas de un segundo
            sim.try_vision_lock("HUD"); self.assertEqual(pr.call_count, 2)


class TestFacesCPU(unittest.TestCase):
    def test_check_faces(self):
        from endotrainer.sim3d.geom_util import check_faces
        F = np.array([[0, 1, 2], [1, 2, 3]])
        self.assertIs(check_faces(F, 4), F)
        for bad in (np.array([[0, 1, 4]]), np.array([[-1, 0, 1]]), np.array([[0.0, 1.0, 2.0]]), np.array([0, 1, 2]), np.array([[0, 1]])):
            with self.assertRaises(ValueError): check_faces(bad, 4)
        self.assertEqual(check_faces(np.zeros((0, 3), np.int32), 4).size, 0)

    @unittest.skipUnless(HAVE_SIM, "taichi/moderngl no instalados")
    def test_vertex_normals_cpu_valida_F(self):
        from endotrainer.sim3d.render_gl import vertex_normals
        x = np.random.rand(4, 3).astype(np.float32); F = np.array([[0, 1, 2], [1, 2, 3]])
        self.assertEqual(vertex_normals(x, F).shape, (4, 3))
        with self.assertRaises(ValueError): vertex_normals(x, np.array([[0, 1, 9]]))
        with self.assertRaises(ValueError): vertex_normals(x, np.array([[-1, 1, 2]]))     # negativo: antes envolvia en silencio


class TestCodigo(unittest.TestCase):
    def test_clean_alumno_de_textsafe(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("from .textsafe import clean_alumno", src); self.assertNotIn("from .menu import clean_alumno", src)

    def test_version(self):
        import endotrainer, json
        self.assertEqual(endotrainer.__version__, "1.3.76")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.76")


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class TestSim(unittest.TestCase):
    def _sim(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", verbose=False); sim.mode = "virtual"
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0, "hold_frames": 0}, None)
        sim.mouse["enabled"] = False
        self.addCleanup(sim.close)
        return sim

    def _frames(self, sim, n):
        from endotrainer.core.camera import synthetic_frame
        R0, t0 = sim.scope.pose(); x = sim.tissue.positions(); vs = np.unique(sim.tissue.surface())
        top = x[vs][np.argmax(x[vs][:, 2])]
        q = sim.K @ (R0 @ top + t0); px = np.array([q[0] / q[2], q[1] / q[2]])
        return [synthetic_frame(640, 360, i / 30, tips={"izquierda": (px[0] + 2 * i, px[1], 0.0 if i > 1 else 30.0), "derecha": None}) for i in range(n)]

    def _ocupar(self, sim):
        go, done = threading.Event(), threading.Event()
        def hold():
            with sim.vision_lock:
                go.set(); done.wait(10)
        th = threading.Thread(target=hold, daemon=True); th.start(); go.wait(2)
        self.addCleanup(lambda: (done.set(), th.join(2))); return done, th

    def test_item4_con_r_pendiente_no_se_puntua_visión_previa(self):
        from endotrainer.sim3d import app3d
        from endotrainer.tracking.vision_worker import VisionWorker, live_frame_worker
        sim = self._sim(); fr = self._frames(sim, 8)
        w = VisionWorker(sim.vision_stage).start(); self.addCleanup(w.stop, 2.0); sim.vision_worker = w
        prev = None; sc = []
        for i in range(3):
            out, s, meta = live_frame_worker(sim, w, fr[i], i / 30, True, prev, (i, i / 30)); sc.append(s); prev = out if s else prev
        self.assertEqual(sc, [False, True, True])
        calls = []; orig = sim.frame_from_vision
        sim.frame_from_vision = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        sim._reset_pendiente = True
        out, s, meta = live_frame_worker(sim, w, fr[3], 3 / 30, True, prev, (3, 3 / 30))
        self.assertFalse(s); self.assertEqual(calls, []); self.assertEqual(sim.vision_reset_pend_drops, 1)
        out, s, meta = live_frame_worker(sim, w, fr[4], 4 / 30, True, prev, (4, 4 / 30))
        self.assertFalse(s); self.assertEqual(calls, []); self.assertEqual(sim.vision_reset_pend_drops, 2)
        for _ in range(100):                                         # el hilo puede tener el lock un instante
            if app3d._apply_pending_keys(sim): break
            time.sleep(0.02)
        self.assertFalse(sim._reset_pendiente)
        for i in (5, 6, 7):                                          # el primer job de la epoca nueva vuelve a puntuar
            out, s, meta = live_frame_worker(sim, w, fr[i], i / 30, True, prev, (i, i / 30))
        self.assertTrue(s); self.assertGreaterEqual(len(calls), 1)

    def test_item6_toggle_occlusion_toma_el_lock(self):
        from endotrainer.sim3d import app3d
        sim = self._sim(); e0 = bool(sim.renderer.occ_cfg.get("enabled", True)); n0 = sim.occ_stats["alternada"]
        self.assertEqual(sim.toggle_occlusion(), not e0); self.assertEqual(sim.occ_stats["alternada"], n0 + 1)
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()   # no queda tomado
        done, th = self._ocupar(sim)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.02), mock.patch("builtins.print"):
            self.assertEqual(sim.toggle_occlusion(), not e0)         # lock ocupado: no cambia y devuelve el estado actual
        self.assertEqual(sim.occ_stats["alternada"], n0 + 1); self.assertEqual(sim.lock_skips.get("tecla x"), 1)
        done.set(); th.join(2)
        self.assertEqual(sim.toggle_occlusion(), e0)

    def test_item6_jaw_calibration_step_toma_el_lock(self):
        from endotrainer.sim3d import app3d
        sim = self._sim()
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
        self.assertEqual(sim.jaw_calibration_step(), "1/4"); self.assertEqual(sim.jaw_cal, "open")   # 1.3.48: guiada por mano
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()
        done, th = self._ocupar(sim)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.02), mock.patch("builtins.print"):
            msg = sim.jaw_calibration_step()
        self.assertIn("vuelve a presionar C", msg); self.assertEqual(sim.jaw_cal, "open")   # el paso no avanzo
        self.assertEqual(sim.lock_skips.get("tecla c"), 1)
        done.set(); th.join(2)
        self.assertIn("No veo", sim.jaw_calibration_step())        # c en pleno flujo = capturar ya; sin lectura valida no avanza
        self.assertEqual(sim.jaw_cal, "open")

    def test_item10_fallo_de_save_report_no_impide_el_reinicio(self):
        from endotrainer.sim3d import app3d
        sim = self._sim(); sim.tissue.t = 20.0; sim.t_start = 5.0; e0 = sim.vision_epoch
        with mock.patch.object(app3d, "save_report", side_effect=OSError("disco lleno")), mock.patch("builtins.print") as pr:
            self.assertTrue(app3d._key_reset(sim))
        self.assertIsNone(sim.t_start); self.assertEqual(sim.vision_epoch, e0 + 1); self.assertFalse(sim._reset_pendiente)
        self.assertTrue(any("disco lleno" in str(c) for c in pr.call_args_list))      # el error se registra
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()

    def test_secuencial_por_defecto_sin_hilo(self):
        sim = self._sim(); fr = self._frames(sim, 3)
        for i in range(3):
            sim.frame(fr[i], i / 30)
        self.assertEqual(sim.vision_epoch_drops, 0)


if __name__ == "__main__":
    unittest.main()
