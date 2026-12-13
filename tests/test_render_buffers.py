"""v1.3.8: regresion de la fuga de buffers GPU en las mallas dinamicas (instrumentos/extras) de LapRenderer.render.
v1.3.34 (perf 1.1): ya no hay mallas temporales: VAO/VBO reservados una vez (vao_extra, b_extra_*); por frame no se
crea ningun buffer ni VAO y release() libera los reservados."""
import importlib.util
import unittest

from endotrainer.sim3d import app3d


def _run(sim, n, t0=100.0, proc_x=160):
    R0, t0_ = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0_, 320, 180)
    for i in range(n):
        sim.frame(raw.copy(), t0 + i / 30, {"derecha": (proc_x + i, 100), "izquierda": (120, 90)},
                  {"derecha": app3d.OPEN, "izquierda": app3d.CLOSED}, {"derecha": False, "izquierda": False})


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestRenderBuffersReleased(unittest.TestCase):
    def test_sin_buffers_ni_vao_por_frame(self):
        import moderngl
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False)
        r = sim.renderer
        _run(sim, 3)                                   # calentamiento
        import traceback
        made = []; ob, ov = moderngl.Context.buffer, moderngl.Context.vertex_array
        def who():          # el indice/VAO del TEJIDO se rehace al cambiar su topologia (como en v1.3.29): no se cuenta
            n = traceback.extract_stack(limit=3)[0].name
            return None if n == "_subir_tejido" else n
        moderngl.Context.buffer = lambda self, *a, **k: (who() and made.append(who())) or ob(self, *a, **k)
        moderngl.Context.vertex_array = lambda self, *a, **k: (who() and made.append(who())) or ov(self, *a, **k)
        try:
            _run(sim, 30, 110.0)
        finally:
            moderngl.Context.buffer, moderngl.Context.vertex_array = ob, ov
        self.assertEqual(made, [], "%d objetos GL creados en 30 frames" % len(made))
        self.assertEqual(len(r._extra_ranges), 0)       # 1.3.56: pinza virtual eliminada (antes 2 x (vastago + 2 mordazas))
        objs = [r.vao_extra, r.b_extra_pos, r.b_extra_nrm, r.b_extra_col, r.b_extra_bld, r.b_extra_idx]
        r.release()
        alive = [o for o in objs if type(o.mglo).__name__ != "InvalidObject"]
        self.assertEqual(alive, [], "%d objetos reservados sin liberar" % len(alive))

    def test_crece_sin_rehacer_vao(self):
        import numpy as np
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False)
        r = sim.renderer; vao = r.vao_extra
        n = r._extra_cap[0] + 50                       # malla mayor que la reserva: orphan con tamano nuevo
        V = np.random.default_rng(0).random((n, 3)).astype(np.float32); F = np.arange(n - n % 3, dtype=np.int32).reshape(-1, 3)
        rg = r._extra_upload([(V, V, V, F)])
        self.assertEqual(rg, [(0, F.size)]); self.assertIs(r.vao_extra, vao); self.assertEqual(r.extra_grows, 1)
        self.assertGreaterEqual(r._extra_cap[0], n)
        self.assertEqual(np.frombuffer(r.b_extra_pos.read(size=V.nbytes), np.float32).reshape(-1, 3).tolist(), V.tolist())
        r.release()


if __name__ == "__main__":
    unittest.main()
