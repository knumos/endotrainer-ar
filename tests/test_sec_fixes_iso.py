"""Build aislado iso-1.5-1.2, cambios pedidos por Sec (eval2):
- H1: con VisionWorker, la linea JSONL de la grabacion lleva el indice/tiempo Y los datos de tracking del MISMO frame
  (instantanea tomada en vision_stage), no el tracker/grasp vivo (que ya va un frame por delante).
- H2: HUD, registro de la grabacion y teclas r/j usan vision_lock.acquire(timeout): si un job de vision lo retiene,
  se omite ese paso con aviso en el HUD y la ventana nunca se bloquea.
- H3: el cierre de run_live (hilo, grabacion, CSV, informe, camara) corre siempre, tambien con excepcion; el informe
  final solo con el hilo terminado o bajo el lock con timeout; si no, informe marcado incompleto."""
import importlib.util
import json
import os
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from endotrainer.core.recorder import frame_record, frame_snapshot
from endotrainer.tracking.vision_worker import VisionWorker, live_frame_worker
from endotrainer.sim3d import app3d

HAVE_SIM = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
TRACK_KEYS = ("blobs", "apertura_px", "mordazas", "held", "pinza", "holding", "aruco")


class _Holder:
    """Otro hilo (como un job de vision atascado) que retiene el lock hasta release()."""
    def __init__(self, lock):
        self.lock = lock; self.go = threading.Event(); self.done = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start(); self.go.wait(2)

    def _run(self):
        with self.lock:
            self.go.set(); self.done.wait(10)

    def release(self):
        self.done.set(); self.t.join(2)


def _ns_sim(**kw):
    base = dict(vision_lock=threading.RLock(), lock_skips={}, _notice=None, stage_ms={}, mode="virtual",
                tracker=None, grasp=None, reg=None, _vis_record=None, vision_epoch=0, _areas={}, _depth_frozen={}, _last_px={}, renderer=None)
    base.update(kw); s = types.SimpleNamespace(**base)
    s.try_vision_lock = types.MethodType(app3d.Sim3D.try_vision_lock, s)
    s.draw_notice = types.MethodType(app3d.Sim3D.draw_notice, s)
    return s


class TestH1Registro(unittest.TestCase):
    def test_snapshot_da_la_misma_linea_que_el_estado_vivo(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS
        from endotrainer.core.grasp import GraspMonitor
        from endotrainer.core.camera import synthetic_frame
        from endotrainer import shared
        tr = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])}); g = GraspMonitor(shared.data()["grasp"])
        tr.update(synthetic_frame(640, 360, 0.0, tips={"derecha": (300, 200, 30.0)}), 54, 0.25, now=0.0)
        a = frame_record(7, 0.5, tr, g, 3, {"color_hsv": 1.0}, [{"t": 0, "tipo": "x"}])
        b = frame_record(7, 0.5, None, None, None, {"color_hsv": 1.0}, [{"t": 0, "tipo": "x"}], snapshot=frame_snapshot(tr, g, 3))
        self.assertEqual(json.dumps(a), json.dumps(b))       # mismo contenido y mismo orden de claves

    def test_log_usa_la_instantanea_y_los_ms_de_vision(self):
        snap = {"pinza": {"izquierda": "CERRADA"}, "holding": {"izquierda": True}}
        g = types.SimpleNamespace(state={"izquierda": "ABIERTA"}, holding={"izquierda": False})   # vivo = frame N+1
        sim = _ns_sim(grasp=g, tissue=types.SimpleNamespace(events=[]))
        sim.stage_ms = {"color_hsv": [9.0], "fisica": [3.0]}; sim._vis_record = (snap, {"color_hsv": 1.5})
        rows = []; rec = types.SimpleNamespace(rel_time=lambda t: t, log_frame=rows.append)
        app3d._log_rec_frame(sim, rec, (4, 0.2), 0, True, frame_record)
        self.assertEqual(rows[0]["i"], 4); self.assertEqual(rows[0]["pinza"], {"izquierda": "CERRADA"})
        self.assertEqual(rows[0]["ms"], {"color_hsv": 1.5, "fisica": 3.0})
        app3d._log_rec_frame(sim, rec, (4, 0.2), 0, False, frame_record)    # secuencial: estado vivo (v1.3.33)
        self.assertEqual(rows[1]["pinza"], {"izquierda": "ABIERTA"}); self.assertEqual(rows[1]["ms"]["color_hsv"], 9.0)


class TestH2LockConTimeout(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.05); p.start(); self.addCleanup(p.stop)

    def test_lock_ocupado_no_bloquea_y_avisa(self):
        sim = _ns_sim(); h = _Holder(sim.vision_lock); self.addCleanup(h.release)
        t0 = time.perf_counter(); self.assertFalse(sim.try_vision_lock("HUD"))
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(sim.lock_skips, {"HUD": 1}); self.assertIn("HUD", sim._notice[0])
        img = np.zeros((80, 400, 3), np.uint8); shown = sim.draw_notice(img)
        self.assertIsNot(shown, img); self.assertTrue(shown.any()); self.assertFalse(img.any())   # sobre una copia
        h.release(); self.assertTrue(sim.try_vision_lock("HUD")); sim.vision_lock.release()

    def test_sin_aviso_devuelve_el_mismo_objeto(self):
        sim = _ns_sim(); img = np.zeros((8, 8, 3), np.uint8)
        self.assertIs(sim.draw_notice(img), img)

    def test_teclas_r_y_j_se_omiten_si_vision_atascada(self):
        tissue = mock.Mock(t=0.0); sim = _ns_sim(tissue=tissue, frame_ms=[], render_ms=[], tq=mock.Mock())
        h = _Holder(sim.vision_lock); self.addCleanup(h.release)
        with mock.patch.object(app3d, "save_report") as sr:
            t0 = time.perf_counter()
            self.assertFalse(app3d._key_reset(sim)); self.assertIsNone(app3d._key_report(sim))
            self.assertLess(time.perf_counter() - t0, 1.0)
            tissue.reset.assert_not_called(); sr.assert_not_called()
            self.assertEqual(sim.lock_skips, {"tecla r": 1, "tecla j": 1})
            h.release()
            self.assertTrue(app3d._key_reset(sim)); tissue.reset.assert_called_once()
            app3d._key_report(sim); sr.assert_called_once_with(sim)
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()   # nunca queda tomado

    def test_registro_se_omite_y_los_eventos_pasan_a_la_siguiente_linea(self):
        evs = [{"t": 0.1, "tipo": "a"}]; sim = _ns_sim(tissue=types.SimpleNamespace(events=evs))
        rows = []; rec = types.SimpleNamespace(rel_time=lambda t: t, log_frame=rows.append)
        h = _Holder(sim.vision_lock); self.addCleanup(h.release)
        self.assertEqual(app3d._log_rec_frame(sim, rec, (1, 0.0), 0, True, frame_record), 0)
        self.assertEqual(rows, []); self.assertEqual(sim.lock_skips, {"registro de grabacion": 1})
        h.release()
        self.assertEqual(app3d._log_rec_frame(sim, rec, (2, 0.0), 0, True, frame_record), 1)
        self.assertEqual(rows[0]["i"], 2); self.assertEqual(rows[0]["eventos"], [{"t": 0.1, "tipo": "a"}])


class TestH3Cierre(unittest.TestCase):
    def _parts(self, stop_ok=True):
        log = []
        sim = _ns_sim(_last_out="OUT")
        worker = mock.Mock(); worker.stop.side_effect = lambda t: (log.append("worker.stop"), stop_ok)[1]
        cam = mock.Mock(); cam.release.side_effect = lambda: log.append("cam.release")
        rec = mock.Mock(); rec.stop.side_effect = lambda: log.append(("rec.stop", cam.on_frame))
        csv = mock.Mock(path="x.csv"); csv.close.side_effect = lambda: log.append("csv.close")
        return log, sim, worker, cam, rec, csv

    def test_orden_normal(self):
        log, sim, worker, cam, rec, csv = self._parts()
        with mock.patch.object(app3d, "save_report", side_effect=lambda s, **k: (log.append(("save", k)), "S")[1]):
            out, summ = app3d._live_teardown(sim, cam, rec, worker, csv)
        self.assertEqual((out, summ), ("OUT", "S"))
        self.assertEqual(log, ["worker.stop", ("rec.stop", None), "csv.close", ("save", {}), "cam.release"])

    def test_con_excepcion_en_curso_cierra_todo(self):
        log, sim, worker, cam, rec, csv = self._parts()
        rec.stop.side_effect = RuntimeError("disco lleno")
        with mock.patch.object(app3d, "save_report", side_effect=lambda s, **k: (log.append("save"), None)[1]):
            app3d._live_teardown(sim, cam, rec, worker, csv, raise_errors=False)          # no tapa la excepcion original
            self.assertEqual(log, ["worker.stop", "csv.close", "save", "cam.release"])
            log.clear()
            with self.assertRaises(RuntimeError):                                          # salida normal: se re-lanza...
                app3d._live_teardown(sim, cam, rec, worker, csv, raise_errors=True)
            self.assertEqual(log, ["worker.stop", "csv.close", "save", "cam.release"])     # ...despues de cerrar todo

    def test_run_live_llama_al_cierre_tambien_con_excepcion(self):
        import inspect
        src = inspect.getsource(app3d.run_live)
        self.assertIn("finally:", src); self.assertIn("_live_teardown(", src.split("finally:")[1])

    def test_hilo_sin_terminar_informe_bajo_lock(self):
        log, sim, worker, cam, rec, csv = self._parts(stop_ok=False)
        owned = []
        with mock.patch.object(app3d, "save_report", side_effect=lambda s, **k: (owned.append((s.vision_lock._is_owned(), k)), "S")[1]):
            _, summ = app3d._live_teardown(sim, cam, rec, worker, None)
        self.assertEqual(summ, "S"); self.assertEqual(owned, [(True, {})])

    def test_hilo_atascado_con_lock_informe_incompleto(self):
        log, sim, worker, cam, rec, csv = self._parts(stop_ok=False)
        h = _Holder(sim.vision_lock); self.addCleanup(h.release)
        calls = []
        with mock.patch.object(app3d, "save_report", side_effect=lambda s, **k: (calls.append(k), None)[1]):
            t0 = time.perf_counter(); app3d._live_teardown(sim, cam, rec, worker, None)
        self.assertLess(time.perf_counter() - t0, 5.0)
        self.assertEqual(len(calls), 1); self.assertIn("incomplete", calls[0]); self.assertTrue(calls[0]["incomplete"])
        self.assertIn("cam.release", log)

    def test_informe_incompleto_no_lee_el_tracking(self):
        with tempfile.TemporaryDirectory() as d:
            sim = types.SimpleNamespace(procedure="pelvis")          # sin report()/tracker: no se leen
            self.assertIsNone(app3d.save_report(sim, d, incomplete="hilo atascado"))
            fs = os.listdir(d); js = [f for f in fs if f.endswith("_incompleto.json")]
            self.assertEqual(len(js), 1); self.assertNotIn("progreso.csv", fs)
            with open(os.path.join(d, js[0]), encoding="utf-8") as f:
                rep = json.load(f)
            self.assertTrue(rep["incompleto"]); self.assertEqual(rep["procedimiento"], "pelvis")
            self.assertNotIn("tracking", rep)


@unittest.skipUnless(HAVE_SIM, "taichi/moderngl no instalados")
class TestSim3DSec(unittest.TestCase):
    N = 30

    def _sim(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", verbose=False); sim.mode = "virtual"
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0, "hold_frames": 0}, None)
        sim.mouse["enabled"] = False
        self.addCleanup(sim.renderer.release)
        return sim

    def _frames(self, sim):
        from endotrainer.core.camera import synthetic_frame
        R0, t0 = sim.scope.pose(); x = sim.tissue.positions(); vs = np.unique(sim.tissue.surface())
        top = x[vs][np.argmax(x[vs][:, 2])]
        q = sim.K @ (R0 @ top + t0); px = np.array([q[0] / q[2], q[1] / q[2]])
        out = []
        for i in range(self.N):
            op = 0.0 if 10 <= i < 20 else 30.0
            p = px + np.array([3.0 * i, 0.5 * i])               # la punta se mueve en cada frame
            out.append(synthetic_frame(640, 360, i / 30, tips={"izquierda": (p[0], p[1], op), "derecha": None}))
        return out

    def test_h1_indice_y_datos_del_mismo_frame_con_hilo(self):
        a = self._sim(); frames = self._frames(a); expected = []
        for i, f in enumerate(frames):
            a.frame(f, i / 30); expected.append(frame_snapshot(a.tracker, a.grasp, None))
        self.assertIsNone(a._vis_record)                       # secuencial: no se toma instantanea (v1.3.33)
        b = self._sim(); b.recorder = types.SimpleNamespace(active=True)
        w = VisionWorker(b.vision_stage).start(); self.addCleanup(w.stop, 2.0); b.vision_worker = w
        rows = []; rec = types.SimpleNamespace(rel_time=lambda t: t, log_frame=rows.append)
        live_differs = 0; prev = None; ev_n = 0
        for i, f in enumerate(frames + [frames[-1]]):
            out, sc, meta = live_frame_worker(b, w, f, i / 30, True, prev, (i, i / 30))
            if not sc:
                continue
            prev = out
            with w._cond:                                      # el hilo ya termino el frame i: el estado vivo es de i
                w._cond.wait_for(lambda: not w._busy, 2.0)
            live = frame_snapshot(b.tracker, b.grasp, None)
            ev_n = app3d._log_rec_frame(b, rec, meta, ev_n, True, frame_record)
            j = meta[0]
            self.assertEqual(rows[-1]["i"], j); self.assertEqual(rows[-1]["t"], frame_record(j, j / 30)["t"])
            exp = frame_record(j, j / 30, snapshot=expected[j])
            for k in TRACK_KEYS:
                self.assertEqual(rows[-1].get(k), exp.get(k), f"frame {j}: {k}")
            live_differs += int(i < self.N and frame_record(j, 0, snapshot=live).get("blobs") != exp.get("blobs"))
        self.assertTrue(w.stop(2.0))
        self.assertEqual(len(rows), self.N)
        self.assertGreater(live_differs, self.N // 2, "el estado vivo debe ir un frame por delante (la prueba discrimina)")
        self.assertEqual(b.lock_skips, {})

    def test_h2_hud_no_bloquea_con_vision_atascada(self):
        b = self._sim(); f = self._frames(b)[0]
        vis = b.vision_stage({"raw": f, "now": 0.0, "scripted": False, "tips_given": False})
        ref = b.frame_from_vision(dict(vis))
        h = _Holder(b.vision_lock); self.addCleanup(h.release)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.05):
            t0 = time.perf_counter(); out = b.frame_from_vision(dict(vis))
        self.assertLess(time.perf_counter() - t0, 5.0)
        self.assertEqual(b.lock_skips, {"HUD": 1}); self.assertEqual(out.shape, ref.shape)
        h.release()


if __name__ == "__main__":
    unittest.main()
