"""1.5 (build aislado iso-1.5-1.2): VisionWorker (vision en hilo dedicado).
- Hilo: arranque/parada limpios, cada job -> exactamente un resultado devuelto una vez y en orden, excepcion del hilo
  re-lanzada en el principal, timeout sin aceptar el job nuevo, parada con un job en curso, daemon.
- Buffers compartidos: escritor (hilo de vision) y lector (principal) con sim.vision_lock nunca ven un estado a medias.
- Guardia de camara (1.3.12): sin frame fresco no se envia nada ni se simula; el primer frame no se puntua.
- Sim3D real (tracker de color + GraspMonitor + XPBD): con el hilo, la fisica recibe exactamente las mismas puntas,
  pinzas y posiciones que el camino secuencial (desfasadas un frame, como dice el pipeline)."""
import importlib.util
import threading
import time
import unittest
from unittest import mock

import numpy as np

from endotrainer.tracking.vision_worker import VisionWorker, VisionWorkerError, live_frame_worker, vision_worker_on

HAVE_SIM = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class TestHilo(unittest.TestCase):
    def _w(self, fn, **kw):
        w = VisionWorker(fn, **kw).start()
        self.addCleanup(w.stop, 2.0)
        return w

    def test_arranca_y_para(self):
        w = self._w(lambda j: {"x": j["x"]})
        self.assertTrue(w.alive); self.assertEqual(w._thread.name, "vision"); self.assertTrue(w._thread.daemon)
        self.assertTrue(w.stop(2.0)); self.assertFalse(w.alive)
        with self.assertRaises(VisionWorkerError):
            w.exchange({"x": 1})
        self.assertTrue(w.stop(2.0))                       # idempotente

    def test_un_resultado_por_job_en_orden(self):
        w = self._w(lambda j: {"x": j["x"] * 2, "hilo": threading.current_thread().name})
        got = [w.exchange({"x": i}) for i in range(200)]
        self.assertIsNone(got[0])                         # primer frame: aun no hay resultado
        self.assertEqual([g["x"] for g in got[1:]], [2 * i for i in range(199)])
        self.assertEqual([g["seq"] for g in got[1:]], list(range(1, 200)))
        self.assertTrue(all(g["hilo"] == "vision" for g in got[1:]))
        self.assertEqual((w.submitted, w.returned), (200, 199))
        info = w.info(); self.assertEqual(info["enviados"], 200); self.assertEqual(info["timeouts"], 0)

    def test_excepcion_del_hilo_llega_al_principal(self):
        def fn(j):
            if j["x"] == 3:
                raise ValueError("fallo de vision")
            return {"x": j["x"]}
        w = self._w(fn)
        for i in range(4):
            w.exchange({"x": i})
        with self.assertRaises(VisionWorkerError) as cm:
            w.exchange({"x": 4})
        self.assertIsInstance(cm.exception.__cause__, ValueError)
        self.assertTrue(w.alive)                          # el hilo sigue vivo y usable
        self.assertIsNone(w.exchange({"x": 5}))           # el job 4 no se acepto; el 5 si
        self.assertEqual(w.exchange({"x": 6})["x"], 5)

    def test_timeout_no_acepta_el_job_nuevo(self):
        gate = threading.Event()

        def fn(j):
            if j["x"] == 1:
                gate.wait(5)
            return {"x": j["x"]}
        w = self._w(fn, timeout_s=0.05)
        self.assertIsNone(w.exchange({"x": 0}))
        self.assertEqual(w.exchange({"x": 1})["x"], 0)    # 1 queda bloqueado en el hilo
        self.assertIsNone(w.exchange({"x": 2}))           # timeout: 2 NO se acepta
        self.assertEqual(w.timeouts, 1)
        gate.set()
        self.assertEqual(w.exchange({"x": 3})["x"], 1)    # llega 1 (nunca 2)
        self.assertEqual(w.exchange({"x": 4})["x"], 3)

    def test_parar_con_job_en_curso(self):
        started = threading.Event()

        def fn(j):
            started.set(); time.sleep(0.2); return {"x": 1}
        w = self._w(fn)
        w.exchange({"x": 0}); started.wait(2)
        t0 = time.perf_counter(); self.assertTrue(w.stop(2.0))
        self.assertLess(time.perf_counter() - t0, 1.5)

    def test_flag(self):
        self.assertFalse(vision_worker_on({}))                  # 1.3.38: OFF si falta la clave
        self.assertFalse(vision_worker_on({"tracking": {}}))
        self.assertTrue(vision_worker_on({"tracking": {"vision_worker": "on"}}))
        self.assertTrue(vision_worker_on({"tracking": {"vision_worker": True}}))
        self.assertFalse(vision_worker_on({"tracking": {"vision_worker": False}}))
        self.assertFalse(vision_worker_on({"tracking": {"vision_worker": "OFF"}}))


class TestBufferCompartido(unittest.TestCase):
    def test_lector_nunca_ve_estado_a_medias(self):
        """El hilo escribe una 'pose' en dos pasos (como tracker.update + grasp.update) bajo el RLock; el principal
        lee bajo el mismo lock (como el HUD) miles de veces: siempre coherente."""
        lock = threading.RLock(); st = {"a": 0, "b": 0, "trail": []}

        def fn(j):
            with lock:
                st["a"] = j["x"]; time.sleep(0); st["trail"].append(j["x"]); time.sleep(0); st["b"] = j["x"]
                if len(st["trail"]) > 50:
                    del st["trail"][:25]
            return {"x": j["x"]}
        w = VisionWorker(fn).start(); self.addCleanup(w.stop, 2.0)
        bad = 0
        for i in range(3000):
            if i % 3 == 0:
                w.exchange({"x": i})
            with lock:
                bad += int(st["a"] != st["b"] or bool(st["trail"] and st["trail"][-1] != st["a"]))
                _ = sum(st["trail"])                      # iterar mientras el otro hilo esta bloqueado
        self.assertEqual(bad, 0)


class TestGuardiaCamara(unittest.TestCase):
    def test_sin_frame_fresco_no_simula_ni_envia(self):
        sim = mock.Mock(); sim.mouse = {"hand": "izquierda", "enabled": False, "px": None}
        w = mock.Mock(); img = np.zeros((100, 640, 3), np.uint8); prev = np.full((100, 640, 3), 7, np.uint8)
        out, scored, meta = live_frame_worker(sim, w, img, 1.0, False, prev)
        self.assertFalse(scored); self.assertIsNone(meta)
        w.exchange.assert_not_called(); sim.frame_from_vision.assert_not_called()
        self.assertFalse(np.array_equal(out, prev))       # banner PUNTUACION EN PAUSA dibujado
        self.assertTrue((prev == 7).all())                # sobre una copia

    def test_primer_frame_y_timeout_no_puntuan(self):
        sim = mock.Mock(); sim.mouse = {"hand": "izquierda", "enabled": False, "px": None}
        w = mock.Mock(); w.exchange.return_value = None; img = np.zeros((10, 10, 3), np.uint8)
        out, scored, _ = live_frame_worker(sim, w, img, 1.0, True, None, (5, 0.1))
        self.assertFalse(scored); sim.frame_from_vision.assert_not_called()
        job = w.exchange.call_args[0][0]
        self.assertIs(job["raw"], img); self.assertEqual(job["now"], 1.0); self.assertEqual(job["meta"], (5, 0.1))
        self.assertIsNot(job["mouse"], sim.mouse)          # copia del raton, no el dict vivo

    def test_resultado_se_puntua_con_su_meta(self):
        sim = mock.Mock(); sim.mouse = {"hand": "izquierda", "enabled": False, "px": None}
        w = mock.Mock(); w.exchange.return_value = {"meta": (4, 0.05)}
        out, scored, meta = live_frame_worker(sim, w, np.zeros((10, 10, 3), np.uint8), 2.0, True, None, (5, 0.1))
        self.assertTrue(scored); self.assertEqual(meta, (4, 0.05)); sim.frame_from_vision.assert_called_once()


@unittest.skipUnless(HAVE_SIM, "taichi/moderngl no instalados")
class TestSim3DConHilo(unittest.TestCase):
    """Misma secuencia de frames sinteticos (pinza izquierda que baja, cierra, arrastra y abre) por el camino
    secuencial y por VisionWorker: la fisica debe recibir lo mismo y dar posiciones identicas bit a bit."""
    N = 40

    def _frames(self, sim):
        from endotrainer.core.camera import synthetic_frame
        R0, t0 = sim.scope.pose(); x = sim.tissue.positions(); vs = np.unique(sim.tissue.surface())
        top = x[vs][np.argmax(x[vs][:, 2])]
        q = sim.K @ (R0 @ top + t0); px = np.array([q[0] / q[2], q[1] / q[2]])
        out = []
        for i in range(self.N):
            op = 0.0 if 14 <= i < 30 else 30.0                 # px de apertura: abierta / cerrada (agarre) / abierta
            p = px + (np.array([1.5 * (i - 14), 0.0]) if 14 <= i < 30 else 0)
            out.append(synthetic_frame(640, 360, i / 30, tips={"izquierda": (p[0], p[1], op), "derecha": None}))
        return out

    def _sim(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", verbose=False); sim.mode = "virtual"
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0, "hold_frames": 0}, None)
        sim.mouse["enabled"] = False
        self.addCleanup(sim.renderer.release)
        return sim

    def _trace(self, sim, rec):
        orig = sim.tissue.step

        def step(dt, tools, t):
            rec.append(({h: (None if v["pos"] is None else np.asarray(v["pos"]).copy(), v["jaw"]) for h, v in tools.items()}, t))
            r = orig(dt, tools, t)
            rec[-1] += (sim.tissue.positions().copy(), sorted(sim.tissue.grab))
            return r
        sim.tissue.step = step

    def test_misma_fisica_que_secuencial(self):
        a = self._sim(); ta = []; self._trace(a, ta); frames = self._frames(a)
        for i, f in enumerate(frames):
            a.frame(f, i / 30)
        b = self._sim(); tb = []; self._trace(b, tb)
        w = VisionWorker(b.vision_stage).start(); self.addCleanup(w.stop, 2.0)
        threads = set(); orig = b.vision_stage
        b_vs = lambda job: (threads.add(threading.current_thread().name), orig(job))[1]
        w._fn = b_vs
        scored = 0; prev = None
        for i, f in enumerate(frames + [frames[-1]]):         # un frame extra para vaciar el pipeline
            out, sc, meta = live_frame_worker(b, w, f, i / 30, True, prev, (i, i / 30))
            if sc:
                self.assertEqual(meta, (i - 1, (i - 1) / 30))  # se puntua el frame anterior con SU meta
                scored += 1; prev = out
        self.assertTrue(w.stop(2.0))
        self.assertEqual(threads, {"vision"})
        self.assertEqual(scored, self.N); self.assertEqual(len(ta), len(tb))
        self.assertTrue(any(g for *_, g in ta), "el escenario debe agarrar tejido")
        for k, (x, y) in enumerate(zip(ta, tb)):
            self.assertEqual(x[1], y[1], f"frame {k}: tiempo")
            self.assertEqual(set(x[0]), set(y[0]), f"frame {k}: manos")
            for h in x[0]:
                self.assertEqual(x[0][h][1], y[0][h][1], f"frame {k}: pinza {h}")
                if x[0][h][0] is None or y[0][h][0] is None:
                    self.assertIs(x[0][h][0], y[0][h][0])
                else:
                    self.assertTrue(np.array_equal(x[0][h][0], y[0][h][0]), f"frame {k}: punta {h}")
            self.assertEqual(x[3], y[3], f"frame {k}: agarre")
            self.assertTrue(np.array_equal(x[2], y[2]), f"frame {k}: posiciones")
        self.assertEqual(b._track_frames, a._track_frames + 1)   # + el frame extra que vacio el pipeline
        self.assertEqual(a.tissue.grasps, b.tissue.grasps)

    def test_informe_y_parada(self):
        b = self._sim(); w = VisionWorker(b.vision_stage).start(); b.vision_worker = w
        frames = self._frames(b)[:6]
        for i, f in enumerate(frames):
            live_frame_worker(b, w, f, i / 30, True, None, (i, 0.0))
        self.assertTrue(w.stop(2.0)); self.assertFalse(w.alive)
        rep = b.tracking_report()["vision_worker"]
        self.assertEqual(rep["enviados"], 6); self.assertEqual(rep["devueltos"], 5)
        self.assertIsNotNone(rep["vision_ms_medio"])


if __name__ == "__main__":
    unittest.main()
