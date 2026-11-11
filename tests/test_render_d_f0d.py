"""Opcion D, F0-d (rendimiento CPU, salida identica): frontera del tejido tras cada desgarro sin np.unique
(render_d.superficie_rapida) y lectura del frame final RGBA + volteo OpenCV (render_d.lectura_rapida). Ambos ON por
defecto con kill switch; mismos arrays y mismos bytes que v1.3.29."""
import hashlib
import importlib.util
import math
import time
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class Flags(unittest.TestCase):
    def test_kill_switches(self):
        f, av = D.render_d_cfg({}); self.assertEqual((f["superficie_rapida"], f["lectura_rapida"]), ("on", "on")); self.assertFalse(av)
        self.assertFalse(D.any_on(f))
        for k in ("superficie_rapida", "lectura_rapida"):
            f, av = D.render_d_cfg({"render_d": {k: "off"}}); self.assertEqual(f[k], "off"); self.assertFalse(D.any_on(f)); self.assertFalse(av)
            f, av = D.render_d_cfg({"render_d": {k: "raro"}}); self.assertEqual(f[k], "on"); self.assertTrue(av)


def _sim(proc, rd, w=320, h=180, preset="test"):
    from endotrainer.sim3d import app3d
    lc = {"sim3d_gpu": {"render_d": rd}} if rd is not None else None
    return app3d, app3d.Sim3D(w, h, preset, "cpu", local_cfg=lc, verbose=False, procedure=proc)


def _bench(app3d, sim, n, hands=("izquierda", "derecha")):
    """Entradas de tools/perf_bench.py (circulo + pinza que cierra 1 s de cada 3 s): agarra, tracciona y desgarra."""
    w, h = sim.renderer.w, sim.renderer.h
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, w, h)
    hs = []; orig = sim.renderer.render; topo = []
    def spy(*a, **k):
        img = orig(*a, **k); hs.append(hashlib.sha256(img.tobytes()).hexdigest()); return img
    sim.renderer.render = spy
    now = 0.0
    for _ in range(n):
        tips, jaws = {}, {}
        for k, hd in enumerate(hands):
            ph = now * 0.6 + k * math.pi; cx = w * (0.42 if k == 0 else 0.58)
            tips[hd] = (cx + 0.12 * w * math.cos(ph), h * 0.5 + 0.12 * h * math.sin(ph))
            jaws[hd] = app3d.CLOSED if (now + k * 1.5) % 3.0 < 1.0 else app3d.OPEN
        sim.frame(raw, now, tips, jaws, {hd: False for hd in hands}); now += 1 / 15; topo.append(sim.tissue.topo)
    pos = hashlib.sha256(np.ascontiguousarray(sim.tissue.positions()).tobytes()).hexdigest()
    return hs, pos, [dict(e) for e in getattr(sim.tissue, "events", [])], topo


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class Superficie(unittest.TestCase):
    def test_igual_bit_a_bit_tras_desactivar_tets(self):
        for proc in ("pelvis", "colecistectomia"):
            a3, sim = _sim(proc, None); t = sim.tissue; rng = np.random.default_rng(1)
            for it in range(8):
                if it:
                    idx = np.nonzero(t.active)[0]; t.active[rng.choice(idx, max(1, len(idx) // 20), replace=False)] = False; t._surf = None
                A = t._surface_rapida(); B = t._surface_ref()
                self.assertEqual(A.dtype, B.dtype); np.testing.assert_array_equal(A, B)
            t._surf = None; t.cfg["render_d"] = {"superficie_rapida": "off"}
            np.testing.assert_array_equal(t.surface(), B)                     # kill switch: camino de 1.3.29
            sim.renderer.release()

    def test_coste(self):
        a3, sim = _sim("colecistectomia", None); t = sim.tissue; t._surface_prep()
        t.active[np.nonzero(t.active)[0][:50]] = False
        t0 = time.perf_counter(); t._surface_rapida(); dt = time.perf_counter() - t0
        t0 = time.perf_counter(); t._surface_ref(); dr = time.perf_counter() - t0
        self.assertLess(dt, 0.25 * dr); sim.renderer.release()


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class Lectura(unittest.TestCase):
    def test_mismos_bytes_que_el_camino_rgb(self):
        a3, sim = _sim("pelvis", None, 330, 186); r = sim.renderer     # ancho impar de fila RGB (alineacion)
        self.assertTrue(r._lectura_rapida)
        R0, t0 = sim.scope.pose(); raw = a3.synthetic_box_frame(sim, R0, t0, 330, 186)
        a = r.render(raw.copy(), sim.K, R0, t0, 1.0, [], sim.opacity).copy()
        r._lectura_rapida = False
        b = r.render(raw.copy(), sim.K, R0, t0, 1.0, [], sim.opacity).copy()
        self.assertEqual(a.shape, b.shape); self.assertTrue(a.flags["C_CONTIGUOUS"] and a.flags["WRITEABLE"])
        np.testing.assert_array_equal(a, b); r.release()

    def test_devuelve_un_array_nuevo_por_frame(self):
        a3, sim = _sim("pelvis", None); r = sim.renderer
        R0, t0 = sim.scope.pose(); raw = a3.synthetic_box_frame(sim, R0, t0, 320, 180)
        a = r.render(raw.copy(), sim.K, R0, t0, 1.0, [], sim.opacity); a[:] = 0       # el HUD dibuja encima
        b = r.render(raw.copy(), sim.K, R0, t0, 1.0, [], sim.opacity)
        self.assertGreater(int(b.sum()), 0); self.assertFalse(np.shares_memory(a, b)); r.release()


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class Identidad(unittest.TestCase):
    def test_guion_con_desgarros_igual_que_v1329(self):
        out = {}
        for name, rd in (("rapido", None), ("1329", {"superficie_rapida": "off", "lectura_rapida": "off"})):
            a3, sim = _sim("colecistectomia", rd); out[name] = _bench(a3, sim, 60); sim.renderer.release()
        self.assertGreater(len(set(out["1329"][3])), 1)                     # hubo cambios de topologia
        self.assertEqual(out["rapido"], out["1329"])


if __name__ == "__main__":
    unittest.main()
