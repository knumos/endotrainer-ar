"""v1.3.37: revision de v1.3.36 (items 1-16), correcciones de Phys (epoca de vision, r/j pendientes) e integracion del
build aislado 1.5+1.2 (VisionWorker + normales Taichi)."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class TestPuros(unittest.TestCase):
    def test_item1_main3d_bench_y_demo_usan_proc_por_defecto(self):
        src = open(os.path.join(ROOT, "main3d.py"), encoding="utf-8").read()
        self.assertIn('proc_cli = a.proc or "pelvis"', src)
        i = src.index("if a.bench:"); j = src.index("try:\n    from endotrainer.sim3d import menu as menu3d")
        bloque = src[i:j]
        self.assertNotIn("a.proc", bloque)             # ni bench ni demo pasan None
        self.assertEqual(bloque.count("proc_cli"), 4)
        self.assertEqual(bloque.count("sim_.close()"), 1)

    def test_item6_pase_oclusion_en_PASES_y_en_el_orden_del_frame(self):
        from endotrainer.sim3d import render_d as D
        self.assertIn("oclusion", D.PASES)
        self.assertLess(D.PASES.index("sombra_mapa"), D.PASES.index("oclusion"))
        self.assertLess(D.PASES.index("oclusion"), D.PASES.index("bg"))     # en render_gl va antes del fondo
        self.assertIn("gl_oclusion", D.PassCSV.COLS)

    def test_item8_put_solo_pinta_la_roi_y_da_el_mismo_resultado(self):
        from endotrainer.sim3d import menu
        fonts = menu._font()
        if fonts is None:
            self.skipTest("sin fuente TrueType")
        from PIL import Image, ImageDraw
        rng = np.random.RandomState(3)
        base = rng.randint(0, 255, (180, 420, 3), dtype=np.uint8)
        for (x, y, size, text) in [(20, 30, 18, "Linfadenectomía pélvica ñ"), (-5, 150, 22, "recorte izquierdo"),
                                   (330, 160, 28, "recorte derecho/abajo"), (10, 10, 16, "")]:
            a = base.copy(); menu._put(a, text, x, y, size, (10, 200, 240), fonts)
            b = base.copy()                                     # referencia: la version de v1.3.36 (lienzo completo)
            if text:
                f = fonts[min(fonts, key=lambda s: abs(s - size))]
                im = Image.fromarray(b[:, :, ::-1]); ImageDraw.Draw(im).text((x, y), text, font=f, fill=(240, 200, 10))
                b[:] = np.asarray(im)[:, :, ::-1]
            diff = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
            self.assertLessEqual(int(diff.max()), 0, (text, int(diff.max())))
        a = base.copy(); menu._put(a, "x", 200, 90, 18, (255, 255, 255), fonts)
        changed = np.argwhere((a != base).any(axis=2))
        self.assertLess(len(changed), 400)                      # no se toco el lienzo completo
        self.assertGreater(len(changed), 0)

    def test_item9_menu_lee_progreso_de_sessions_dir(self):
        from endotrainer.sim3d import menu, niveles
        with tempfile.TemporaryDirectory() as d:
            seen = []
            with mock.patch.object(niveles, "read_history", side_effect=lambda p: seen.append(p) or []):
                menu.run({"sessions_dir": d}, alumno="ana", display=False)
                menu.run({}, alumno="ana", display=False)
                menu.run({"sessions_dir": d}, history_path="otro.csv", alumno="ana", display=False)
            self.assertEqual(seen[0], os.path.join(d, "progreso.csv"))
            self.assertEqual(seen[1], os.path.join("sessions", "progreso.csv"))
            self.assertEqual(seen[2], "otro.csv")

    def test_item10_lado_de_mordazas_con_eje_vertical(self):
        from endotrainer.sim3d.geom_util import side_vector
        for ax in ([0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0], [0.3, 0.4, 0.5]):
            s = side_vector(ax)
            self.assertAlmostEqual(float(np.linalg.norm(s)), 1.0, 6)
            self.assertAlmostEqual(float(s @ (np.asarray(ax) / np.linalg.norm(ax))), 0.0, 6)
        np.testing.assert_allclose(side_vector([0.3, 0.4, 0.5]), np.cross([0.3, 0.4, 0.5], [0, 0, 1.0]) / np.linalg.norm(np.cross([0.3, 0.4, 0.5], [0, 0, 1.0])))
        from endotrainer.sim3d import ao_vol
        tl = {"pos": [0.0, 0.0, 0.05], "axis": [0, 0, 1.0], "jaw": "ABIERTA"}
        n, A, B, R = ao_vol.capsulas_instr([tl])
        self.assertGreaterEqual(n, 3)
        self.assertGreater(float(np.linalg.norm(A[1] - A[2])), 1e-6)    # las dos mordazas ya no colapsan sobre el eje

    def test_item11_line_side_con_linea_vertical(self):
        from endotrainer.sim3d.tissue import _line_side
        c = np.array([[0.0, 0.1, 0], [0.5, 0.2, 0]])
        m = _line_side(c, {"a": (0.2, 0.0), "b": (0.2, 1.0)})      # a.x == b.x: antes ZeroDivisionError
        self.assertEqual(m.shape, (2,))
        m2 = _line_side(c, {"a": (0.0, 0.0), "b": (1.0, 1.0), "lado": "caudal"})   # caso normal sin cambios
        self.assertEqual([bool(v) for v in m2], [True, False])

    def test_item16_wizard_guarda_la_marca_junto_a_config(self):
        src = open(os.path.join(ROOT, "endotrainer", "setup_wizard.py"), encoding="utf-8").read()
        self.assertIn("os.path.dirname(os.path.abspath(config_path))", src)
        self.assertNotIn('open(DONE_FLAG, "w")', src)

    def test_alta_bat(self):
        raw = open(os.path.join(ROOT, "alta.bat"), "rb").read()
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))      # solo CRLF
        lines = raw.decode().split("\r\n")
        self.assertEqual(lines[0], "@echo off")
        self.assertIn("call run3d_windows.bat --preset alta", lines)
        self.assertIn('cd /d "%~dp0"', lines)
        self.assertLess(lines.index('cd /d "%~dp0"'), lines.index("call run3d_windows.bat --preset alta"))

    def test_item17_archivos_con_with(self):
        for rel, bad in (("tools/perf_bench.py", 'open(base + ".json", "w", encoding="utf-8"), indent'),
                         ("tools/bench_sombra_render.py", 'json.dump(out, open(a.salida, "w")')):
            self.assertNotIn(bad, open(os.path.join(ROOT, rel), encoding="utf-8").read())
        self.assertIn("r_on.release(); r_off.release()", open(os.path.join(ROOT, "tools/bench_sombra_render.py"), encoding="utf-8").read())

    def test_item12_cache_de_vertices_en_la_instancia(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "sombra.py"), encoding="utf-8").read()
        self.assertNotIn("_VIDX", src); self.assertIn("_sombra_vidx", src)


@unittest.skipUnless(HAVE_SIM, "taichi/moderngl no instalados")
class TestSim(unittest.TestCase):
    def _sim(self, proc="pelvis"):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", verbose=False, procedure=proc); sim.mode = "virtual"
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0, "hold_frames": 0}, None)
        sim.mouse["enabled"] = False
        self.addCleanup(sim.close)
        return sim

    def test_item2_close_libera_el_renderer_y_es_idempotente(self):
        sim = self._sim(); r = sim.renderer
        self.assertFalse(getattr(r, "_released", False))
        sim.close(); self.assertTrue(r._released); sim.close()

    def test_item2_bench_libera_el_contexto_gl(self):
        from endotrainer.sim3d import app3d
        cerrados = []
        orig = app3d.Sim3D.close
        def spy(self):
            cerrados.append(self); orig(self)
        with mock.patch.object(app3d.Sim3D, "close", spy):
            b = app3d.bench("test", "cpu", frames=3, warmup=1, w=320, h=180)
        self.assertEqual(len(cerrados), 1); self.assertTrue(cerrados[0].renderer._released)
        self.assertIn("gl", b)

    def test_item3_el_render_recibe_el_reloj_de_sesion(self):
        from endotrainer.sim3d.app3d import synthetic_box_frame
        sim = self._sim(); R0, t0 = sim.scope.pose(); raw = synthetic_box_frame(sim, R0, t0, sim.w, sim.h)
        vistos = []; orig = sim.renderer.render
        def spy(frame, K, R, tv, now, *a, **k):
            vistos.append(now); return orig(frame, K, R, tv, now, *a, **k)
        sim.renderer.render = spy
        for i in range(3):
            sim.frame(raw, 50000.0 + i / 60)                    # now crudo enorme (como time.monotonic())
        self.assertAlmostEqual(vistos[0], 0.0, 6)
        self.assertAlmostEqual(vistos[2] - vistos[0], 2 / 60, 6)
        self.assertLess(max(vistos), 1.0)                       # no 50000: sangrado crece y coagula en la escala de la fisica

    def test_item5_anastomosis_suelta_lo_que_sujetaba_una_mano_perdida(self):
        from endotrainer.sim3d.bowel import Anastomosis3D, OPEN, CLOSED
        from endotrainer.sim3d.app3d import cfg3d
        from endotrainer.sim3d import backend
        backend.init(["cpu"], verbose=False)
        A = Anastomosis3D(cfg3d(), "test")
        needle = A.a["needle_hand"]; otra = "derecha" if needle == "izquierda" else "izquierda"
        p = A.scene.X[0].copy()
        A.step(1 / 60, {otra: {"pos": p, "jaw": OPEN}})
        A.step(1 / 60, {otra: {"pos": p, "jaw": CLOSED}})
        self.assertTrue(A.pulling.get(otra)); A.pull_plane = (p, np.array([0, 0, 1.0]))
        A.alert_levels[otra] = (1, "x", 0.1)
        A.step(1 / 60, {})                                       # tracking perdido: la mano desaparece
        self.assertFalse(A.pulling.get(otra)); self.assertIsNone(A.pull_plane)
        self.assertNotIn(otra, A.alert_levels); self.assertEqual(A.jaw.get(otra), OPEN)
        # pasada de aguja en curso de una mano que pierde el tracking (pos None): se libera
        A.cur = {"hand": needle, "tube": 0, "entry": p.copy(), "n": np.array([0, 0, 1.0]), "depth": 0.0, "t0": 0.0, "de": 0.001, "theta": 0.0}
        A.step(1 / 60, {needle: {"pos": None, "jaw": OPEN}})
        self.assertIsNone(A.cur)

    # ---------------------------------------------------------------- item 7 + Phys (a)(b)
    def test_item7_r_reinicia_todo_el_estado_de_sesion(self):
        from endotrainer.sim3d import app3d
        sim = self._sim()
        sim.occ_stats["frames"] = 9; sim.occ_stats["por_mano"] = {"izquierda": 3}
        sim.pose_frames["ar"] = 7; sim.mode_changes = 2
        sim._areas = {"izquierda": 10.0}; sim._depth_frozen = {"izquierda": 0.1}; sim._last_px = {"izquierda": (1, 2)}
        sim.loop_ms = {"frame_3d": app3d.deque([1.0, 2.0], maxlen=5)}
        sim.scope_clean = False; sim._real_hands = {"izquierda"}; sim._occ_pos = {"izquierda": 1}
        sv = mock.Mock(); sim.renderer.sangrado = sv
        try:
            e0 = sim.vision_epoch
            self.assertTrue(app3d._key_reset(sim))
        finally:
            sim.renderer.sangrado = None
        self.assertEqual(sim.occ_stats, app3d.new_occ_stats()); self.assertEqual(sim.pose_frames, {"ar": 0, "virtual": 0, "sin_hoja": 0})
        self.assertEqual(sim.mode_changes, 0); self.assertEqual((sim._areas, sim._depth_frozen, sim._last_px), ({}, {}, {}))
        self.assertEqual(len(sim.loop_ms["frame_3d"]), 0); self.assertTrue(sim.scope_clean)
        self.assertEqual((sim._real_hands, sim._occ_pos), (set(), {}))
        sv.reset.assert_called_once(); self.assertEqual(sim.vision_epoch, e0 + 1); self.assertIsNone(sim.t_start)

    def _frames(self, sim, n):
        from endotrainer.core.camera import synthetic_frame
        R0, t0 = sim.scope.pose(); x = sim.tissue.positions(); vs = np.unique(sim.tissue.surface())
        top = x[vs][np.argmax(x[vs][:, 2])]
        q = sim.K @ (R0 @ top + t0); px = np.array([q[0] / q[2], q[1] / q[2]])
        return [synthetic_frame(640, 360, i / 30, tips={"izquierda": (px[0] + 2 * i, px[1], 0.0 if i > 1 else 30.0), "derecha": None}) for i in range(n)]

    def test_phys_a_resultado_anterior_a_r_se_descarta_con_hilo(self):
        from endotrainer.sim3d import app3d
        from endotrainer.tracking.vision_worker import VisionWorker, live_frame_worker
        sim = self._sim(); fr = self._frames(sim, 6)
        w = VisionWorker(sim.vision_stage).start(); self.addCleanup(w.stop, 2.0); sim.vision_worker = w
        prev = None; sc = []
        for i in range(3):
            out, s, meta = live_frame_worker(sim, w, fr[i], i / 30, True, prev, (i, i / 30)); sc.append(s)
            prev = out if s else prev
        self.assertEqual(sc, [False, True, True])                # primer frame sin resultado, luego se puntua el anterior
        self.assertEqual(sim.vision_epoch_drops + sim.vision_epoch_drops_main, 0)
        self.assertTrue(app3d._key_reset(sim))                   # r: el job enviado en i=2 es anterior al reinicio
        out, s, meta = live_frame_worker(sim, w, fr[3], 3 / 30, True, prev, (3, 3 / 30))
        self.assertFalse(s)                                      # su resultado se descarta (agarre fantasma)
        out, s, meta = live_frame_worker(sim, w, fr[4], 4 / 30, True, prev, (4, 4 / 30))
        self.assertTrue(s); self.assertEqual(meta, (3, 3 / 30))   # el primer job de la epoca nueva si se puntua
        self.assertEqual(sim.vision_epoch_drops + sim.vision_epoch_drops_main, 1)
        self.assertEqual(sim.tracking_report()["vision_worker"]["descartados_epoca"], 1)

    def test_phys_a_vision_stage_no_toca_el_estado_con_un_job_de_epoca_vieja(self):
        sim = self._sim(); fr = self._frames(sim, 2)
        sim.vision_epoch = 3
        n0 = sim._track_frames
        r = sim.vision_stage({"raw": fr[0], "now": 0.0, "scripted": False, "tips_given": False, "epoch": 2, "meta": (0, 0.0)})
        self.assertTrue(r["descartado_epoca"]); self.assertEqual(r["meta"], (0, 0.0))
        self.assertEqual(sim._track_frames, n0); self.assertEqual(sim.vision_epoch_drops, 1)
        r = sim.vision_stage({"raw": fr[0], "now": 0.0, "scripted": False, "tips_given": False, "epoch": 3})
        self.assertNotIn("descartado_epoca", r); self.assertEqual(r["epoch"], 3); self.assertGreater(sim._track_frames, n0)

    def test_phys_a_camino_secuencial_no_se_descarta(self):
        sim = self._sim(); fr = self._frames(sim, 3)
        for i in range(3):
            sim.frame(fr[i], i / 30)
        self.assertEqual(sim.vision_epoch_drops, 0)

    def test_phys_b_r_y_j_no_se_pierden_si_el_lock_esta_ocupado(self):
        from endotrainer.sim3d import app3d
        sim = self._sim()
        sim.t_start = 12.0
        holder_go = threading.Event(); holder_done = threading.Event()
        def hold():
            with sim.vision_lock:
                holder_go.set(); holder_done.wait(10)
        th = threading.Thread(target=hold, daemon=True); th.start(); holder_go.wait(2)
        self.addCleanup(lambda: (holder_done.set(), th.join(2)))
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.05), mock.patch.object(app3d, "save_report") as sr:
            e0 = sim.vision_epoch
            t0 = time.perf_counter()
            self.assertFalse(app3d._key_reset(sim)); self.assertIsNone(app3d._key_report(sim))
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertTrue(sim._reset_pendiente); self.assertTrue(sim._reporte_pendiente)
            self.assertEqual(sim.vision_epoch, e0); self.assertEqual(sim.t_start, 12.0)
            self.assertFalse(app3d._apply_pending_keys(sim))     # sigue ocupado: sin bloquear y sigue pendiente
            self.assertTrue(sim._reset_pendiente)
            holder_done.set(); th.join(2)
            self.assertTrue(app3d._apply_pending_keys(sim))      # siguiente frame: se aplica (informe y luego reinicio)
            self.assertFalse(sim._reset_pendiente); self.assertFalse(sim._reporte_pendiente)
            self.assertEqual(sim.vision_epoch, e0 + 1); self.assertIsNone(sim.t_start)
            sr.assert_called_once_with(sim)
            self.assertFalse(app3d._apply_pending_keys(sim))     # nada mas pendiente
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()

    def test_item2_run_live_cierra_el_renderer_en_el_finally(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        i = src.index("res = _live_teardown("); self.assertIn("sim.close()", src[i:i + 300])


if __name__ == "__main__":
    unittest.main()
