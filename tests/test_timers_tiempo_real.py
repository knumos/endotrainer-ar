"""sim3d_gpu.timers (1.3.26): temporizadores de EVENTOS en tiempo real (ligadura, conflicto de puerto, aguja y nudo, humo).
El solver XPBD sigue con su dt. Reproduce la medicion del 10 nov 2026 (runs/review_20261110/ligadura_fps.log):
OFF (= 1.3.24) la ligadura de 0,3 s tardaba 0,567/1,417/1,70 s a 30/12/10 fps y nunca a 8 fps; ON ~0,3 s (+- 1 frame)."""
import unittest
import numpy as np
try:
    import taichi
    from endotrainer.sim3d import backend, app3d
    backend.init(["cpu"], verbose=False)
    from endotrainer.sim3d.tissue import Tissue3D
    from endotrainer.sim3d.bowel import Anastomosis3D, OPEN, CLOSED
    HAVE = True
except ImportError:
    HAVE = False
from endotrainer.sim3d.timers import timers_cfg, event_dt, TIMERS_DEFAULT

FPS = (8, 10, 12, 30)
OFF_LIGATION = {30: 0.567, 12: 1.417, 10: 1.7, 8: None}     # 1.3.24, medido el 10 nov 2026
ON = dict(TIMERS_DEFAULT); OFF = {**TIMERS_DEFAULT, "tiempo_real": False}


class Cfg(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(timers_cfg({}), {"tiempo_real": True, "max_frame_s": 0.15, "ligadura_hueco_max_s": 0.3})
        self.assertFalse(timers_cfg({"timers": {"tiempo_real": False}})["tiempo_real"])

    def test_event_dt(self):
        self.assertEqual(event_dt(OFF, 1 / 60, 5.0, 4.0), 1 / 60)              # OFF: el dt del solver tal cual
        self.assertAlmostEqual(event_dt(ON, 1 / 60, 1.125, 1.0), 0.125)         # 8 fps: frame real
        self.assertEqual(event_dt(ON, 1 / 60, 9.0, 1.0), 0.15)                  # frame largo: tope
        self.assertEqual(event_dt(ON, 1 / 60, 0.0, None), 1 / 60)               # primer paso
        self.assertEqual(event_dt(ON, 1 / 60, 0.0, 3.0), 1 / 60)                # reloj reiniciado (tecla r)


@unittest.skipUnless(HAVE, "taichi no disponible")
class Ligadura(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Tissue3D(app3d.proc_cfg("hemicolectomia_der"), "baja")
        cls.v = next(s for s in cls.t.scene.structures if s.get("ligate") and not s.get("critical"))
        cls.p = np.asarray(cls.v["pts"][-1]) + [0, 0, cls.v["radius"]]

    def run_step(self, fps, timers, energy=lambda t: True, T=4.0, skip=lambda t: False):
        """Tissue3D.step real (dt del solver 1/60 como Sim3D.frame; now = reloj a fps). -> s hasta vaso_ligado o None."""
        t = self.t; t.reset(); t.timers = dict(timers)
        for i in range(int(T * fps) + 1):
            now = i / fps
            if skip(now):
                continue
            t.step(1 / 60, {"izquierda": {"pos": self.p, "jaw": OPEN, "cautery": bool(energy(now))}}, now)
            if self.v["name"] in t.vasos_ligados:
                return round(now, 3)
        return None

    def test_tabla_on_off(self):
        out = {}
        for fps in FPS:
            off = self.run_step(fps, OFF); on = self.run_step(fps, ON)
            out[fps] = (on, off)
            self.assertEqual(off, OFF_LIGATION[fps], fps)                       # OFF reproduce 1.3.24
            self.assertIsNotNone(on, fps)
            self.assertLessEqual(abs(on - 0.3), 1.0 / fps + 1e-9, (fps, on))    # ON: 0,3 s +- 1 frame
        print("\nligadura (s reales, ON, OFF):", out)

    def test_interrupcion_reinicia(self):
        """Energia 0,2 s, UN paso sin energia, y energia otra vez: el contador vuelve a empezar (a cualquier fps)."""
        for fps in FPS:
            k = max(1, round(0.2 * fps))
            off_at = k / fps
            r = self.run_step(fps, ON, energy=lambda t: abs(t - off_at) > 1e-9)
            self.assertIsNotNone(r)
            self.assertGreaterEqual(r, off_at + 0.3 - 1.0 / fps - 1e-9, (fps, r))   # 0,3 s desde la reanudacion
            # hueco sin pasos (camara congelada) > ligadura_hueco_max_s tambien reinicia
            r = self.run_step(fps, ON, skip=lambda t: 0.2 - 1e-9 < t < 0.65)
            self.assertGreaterEqual(r, 0.65 + 0.3 - 1.0 / fps - 1e-9, (fps, r))

    def test_frame_largo_no_completa(self):
        t = self.t; t.reset(); t.timers = dict(ON)
        for now in (0.0, 5.0, 10.0):          # tres pasos separados 5 s: tope 0,15 y hueco > 0,3 -> nunca
            t.step(1 / 60, {"izquierda": {"pos": self.p, "jaw": OPEN, "cautery": True}}, now)
        self.assertFalse(t.vasos_ligados)
        t._ligation_hold.clear(); t._ligate("izquierda", self.p, True, 5, 5)        # llamada directa: dt 5 s -> tope
        self.assertFalse(t.vasos_ligados)

    def test_distancia_termica_criticas_on(self):
        """Regla de difusion termica (>= clear.thermal_spread_m de una critica) intacta con ON a 8 fps."""
        for s in self.t.scene.structures:
            if s.get("critical"):
                t = self.t; t.reset(); t.timers = dict(ON)
                for i in range(30):
                    t._ligate("izquierda", np.asarray(s["pts"][0]), True, i / 8, 1 / 8)
                self.assertFalse(t.vasos_ligados, s["name"])


def _reinit_taichi():
    """Libera campos nativos de Taichi entre Sim3D (como test_v13, ceb51d2): 8 Sim3D seguidos en el shard grande de
    py310 segfaultaban (exit 139) al acumularse. Solo tests."""
    import gc
    import taichi as ti
    gc.collect(); ti.reset(); backend._ACTIVE = None; backend.init(["cpu"], verbose=False)


@unittest.skipUnless(HAVE, "taichi no disponible")
class Puerto(unittest.TestCase):
    def test_conflicto_on_off(self):
        """uniportal: ejes en choque durante 1,0 s reales con Sim3D.frame (tips_3d de guion, render real)."""
        out = {}; S = None
        for fps in FPS:
            n = int(1.0 * fps)
            for name, tc in (("on", ON), ("off", OFF)):
                S = None; _reinit_taichi()
                S = app3d.Sim3D(320, 180, "baja", "cpu", verbose=False, procedure="uniportal", local_cfg={"sim3d_gpu": {"timers": tc}})
                a = np.array([0.05, 0.035, 0.01]); raw = np.zeros((180, 320, 3), np.uint8)
                tips = {"izquierda": (a + [0.02, 0, 0.01]).tolist(), "derecha": a.tolist()}
                for i in range(n + 1):
                    S.frame(raw, i / fps, tips_px={"izquierda": (100, 90), "derecha": (220, 90)}, tips_3d=tips)
                out.setdefault(fps, {})[name] = round(S.port_conflict_s, 3)
            self.assertAlmostEqual(out[fps]["on"], 1.0 + 1 / 60, delta=1e-3, msg=(fps, out[fps]))    # 1er frame: dt 1/60
            self.assertAlmostEqual(out[fps]["off"], (n + 1) / 60, delta=1e-3, msg=(fps, out[fps]))   # 1.3.24: frames x 1/60
        print("\nconflicto de puerto en 1,0 s reales (ON, OFF):", out)


@unittest.skipUnless(HAVE, "taichi no disponible")
class AgujaYNudo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A = Anastomosis3D(app3d.cfg3d(), "test")

    def depth_after(self, fps, timers, T=1.0):
        A = self.A; A.reset(); A.timers = dict(timers); p = A.plan[0]["A"]; i = 0
        A.step(1 / 60, {"izquierda": {"pos": p, "jaw": OPEN}}, 0.0)
        while i / fps < T - 1e-9:
            i += 1; A.step(1 / 60, {"izquierda": {"pos": p, "jaw": CLOSED}}, i / fps)
        return A.cur["depth"]

    def test_aguja_on_off(self):
        d = self.A.a["drive_mps"]; out = {}
        for fps in FPS:
            on, off = self.depth_after(fps, ON), self.depth_after(fps, OFF)
            out[fps] = (round(on * 1000, 3), round(off * 1000, 3))
            self.assertAlmostEqual(on, d * 1.0, delta=1e-9)                       # 1,0 s reales -> 3 mm
            self.assertAlmostEqual(off, d * fps / 60, delta=1e-9)                 # 1.3.24: fps/60 x
        print("\naguja: profundidad (mm) tras 1,0 s cerrada (ON, OFF):", out)

    def nudo_t(self, fps, timers):
        A = self.A; A.reset(); A.timers = dict(timers); now = 0.0
        for q in "AB":
            p = A.plan[0][q]
            for n, j in ((2, OPEN), (50, CLOSED), (2, OPEN)):
                for _ in range(n):
                    now += 1 / 60; A.step(1 / 60, {"izquierda": {"pos": p, "jaw": j}}, now)
        self.assertTrue(A.tie_knot(now, [2, 1, 1])); t0 = now
        for i in range(1, int(8 * fps)):
            A.step(1 / 60, {}, t0 + i / fps)
            if A.knot["phase"] != "cierre":
                return round(i / fps, 3), A.knot.get("tension_cierre_N")
        return None, None

    def test_nudo_on_off(self):
        ref, _ = self.nudo_t(60, ON); out = {60: ref}
        for fps in FPS:
            on, ton = self.nudo_t(fps, ON); off, toff = self.nudo_t(fps, OFF); out[fps] = (on, off)
            self.assertIsNotNone(on)
            self.assertLessEqual(abs(on - ref), 0.1 + 1.0 / fps, (fps, on, ref))   # ON: mismo tiempo real que a 60 fps
            self.assertGreater(off, on, fps)                                       # OFF: mas lento a bajo fps
        print("\nnudo: s reales hasta cerrar el primer lazo (ON, OFF):", out)


if __name__ == "__main__":
    unittest.main()
