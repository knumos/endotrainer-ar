"""Opcion D, F0-b (render_d.instr_cache): mallas de instrumento sin bucles Python por vertice y con buffers/VAO
persistentes. Debe dar la MISMA imagen byte a byte que el camino de v1.3.29 (flag off) y no crear buffers por frame."""
import hashlib
import importlib.util
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D
from endotrainer.sim3d.render_gl import LapRenderer, tube_mesh, tube_mesh_fast, tubes_fast

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
ON = {"sim3d_gpu": {"render_d": {"instr_cache": "on"}}}


def _eq(a, b):
    return all(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


class MallasIdenticas(unittest.TestCase):
    def test_tube_mesh_bit_a_bit(self):
        rng = np.random.default_rng(7)
        for i in range(600):
            pts = rng.normal(size=(int(rng.integers(2, 6)), 3)) * float(rng.choice([0.01, 0.1, 1.0]))
            if i % 5 == 0:
                pts[:, :2] = pts[0, :2]            # tubo vertical (rama up = x)
            if i % 11 == 0:
                pts[1] = pts[0]                    # tramo degenerado
            seg, rings, r = int(rng.choice([10, 12, 18])), int(rng.choice([2, 10])), float(rng.uniform(5e-4, 1e-2))
            self.assertTrue(_eq(tube_mesh(pts, r, seg, rings), tube_mesh_fast(pts, r, seg, rings)), i)

    def test_lote_igual_a_llamadas_sueltas(self):
        rng = np.random.default_rng(3)
        specs = [(rng.normal(size=(2, 3)) * 0.05, 0.002, s, 2) for s in (12, 10, 10, 12, 10, 10)]
        for (V, N, F), sp in zip(tubes_fast(specs), specs):
            self.assertTrue(_eq((V, N, F), tube_mesh(*sp)))
        self.assertEqual(tubes_fast([]), [])

    def test_tool_meshes_bit_a_bit(self):
        rng = np.random.default_rng(11)
        for i in range(400):
            tools = [{"pos": rng.normal(size=3) * 0.05, "axis": rng.normal(size=3) * float(rng.choice([1e-3, 1.0, 5.0])),
                      "len": float(rng.uniform(0.05, 0.5)), "jaw": rng.choice(["ABIERTA", "CERRADA", None]),
                      "cautery": bool(rng.integers(2))} for _ in range(int(rng.integers(0, 3)))]
            if i % 7 == 0 and tools:
                tools[0]["axis"] = np.array([0.0, 0.0, 1.0])
            a = LapRenderer._tool_meshes(None, tools); b = LapRenderer._tool_meshes_fast(None, tools)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assertTrue(_eq(x, y), i)


class Flag(unittest.TestCase):
    def test_off_por_defecto_y_auto(self):
        f, _ = D.render_d_cfg({})
        self.assertFalse(D.resolve_effects(f, "modesta", "media")[0]["instr_cache"])
        f, _ = D.render_d_cfg({"render_d": {"modo": "auto"}})
        for tier in D.TIERS:
            self.assertTrue(D.resolve_effects(f, tier, "media")[0]["instr_cache"], tier)     # matriz §5: on en todos
        f, _ = D.render_d_cfg({"render_d": {"modo": "off", "instr_cache": "on"}})
        self.assertFalse(D.resolve_effects(f, "normal", "alta")[0]["instr_cache"])

    def test_auto_con_medida(self):
        f, _ = D.render_d_cfg({"render_d": {"instr_cache": "auto"}})
        mal = {"efectos": {"instr_cache": {"ms": 0.5, "ok": False}}}
        bien = {"efectos": {"instr_cache": {"ms": -1.2, "ok": True}}}
        self.assertFalse(D.resolve_effects(f, "modesta", "media", mal)[0]["instr_cache"])
        self.assertTrue(D.resolve_effects(f, "modesta", "media", bien)[0]["instr_cache"])
        f, _ = D.render_d_cfg({"render_d": {"instr_cache": "on"}})
        self.assertTrue(D.resolve_effects(f, "software", "baja", mal)[0]["instr_cache"])    # on = forzado


def _frames(lc, proc="pelvis", n=14, spy_after=None):
    from endotrainer.sim3d import app3d
    sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)
    hs = []; orig = sim.renderer.render
    def spy(*a, **k):
        img = orig(*a, **k); hs.append(hashlib.sha256(img.tobytes()).hexdigest()); return img
    sim.renderer.render = spy
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
    for i in range(n):
        if spy_after is not None and i == spy_after[0]:
            spy_after[1]()
        sim.frame(raw.copy(), 100.0 + i / 60, {"derecha": (170 + 2 * i, 95), "izquierda": (120, 80 + i)},
                  {"derecha": app3d.OPEN if i % 6 < 3 else app3d.CLOSED, "izquierda": app3d.CLOSED},
                  {"derecha": i % 4 == 0, "izquierda": i > 4})
    return sim, hs


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class RenderIdentico(unittest.TestCase):
    def test_pelvis_y_anastomosis_byte_a_byte(self):
        for proc in ("pelvis", "anastomosis"):          # anastomosis: hilo y aguja (extra_meshes) por el mismo camino
            a, ha = _frames(None, proc); b, hb = _frames(ON, proc)
            self.assertTrue(b.renderer.rd_act["instr_cache"]); self.assertFalse(a.renderer.rd_act["instr_cache"])
            self.assertEqual(ha, hb, proc)
            if proc == "anastomosis":
                self.assertGreater(len(b.renderer._extra_slots), 0)
            a.renderer.release(); b.renderer.release()

    def test_sin_buffers_por_frame(self):
        import moderngl
        import traceback
        made = []; orig = moderngl.Context.buffer
        def spy(self, *a, **k):              # solo buffers de mallas de instrumento/extra (el indice del tejido se
            caller = traceback.extract_stack(limit=2)[0].name      # rehace al cambiar la topologia, como en v1.3.29)
            if caller in ("_alloc", "_mesh_vao"):
                made.append(caller)
            return orig(self, *a, **k)
        temp = []
        def arm():
            moderngl.Context.buffer = spy
        try:
            sim, _ = _frames(ON, "pelvis", 30, (4, arm))       # tras 4 frames de calentamiento (reserva de slots)
        finally:
            moderngl.Context.buffer = orig
        r = sim.renderer
        orig_mv = r._mesh_vao
        r._mesh_vao = lambda *a, **k: temp.append(1) or orig_mv(*a, **k)
        R0, t0 = sim.scope.pose()
        from endotrainer.sim3d import app3d
        raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        sim.frame(raw, 200.0, {"derecha": (160, 90)}, {"derecha": app3d.OPEN}, {"derecha": False})
        self.assertEqual(made, []); self.assertEqual(temp, [])
        self.assertEqual(len(r._tool_slots), 6)                 # 2 instrumentos x (vastago + 2 mordazas)
        slots = list(r._tool_slots); r.release()
        self.assertTrue(all(s.vao is None for s in slots))


if __name__ == "__main__":
    unittest.main()
