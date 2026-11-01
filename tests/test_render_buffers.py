"""v1.3.8: regresion de la fuga de buffers GPU en las mallas temporales (instrumentos/extras) de LapRenderer.render."""
import importlib.util
import unittest

from endotrainer.sim3d import app3d


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestRenderBuffersReleased(unittest.TestCase):
    def test_temp_mesh_buffers_released_each_frame(self):
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False)
        r = sim.renderer
        made = []
        orig = r._mesh_vao

        def spy(*a, **k):
            vao, bufs = orig(*a, **k)
            made.extend(bufs)
            return vao, bufs
        r._mesh_vao = spy
        R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        for i in range(30):
            sim.frame(raw.copy(), 100.0 + i / 30, {"derecha": (160 + i, 100), "izquierda": (120, 90)},
                      {"derecha": app3d.OPEN, "izquierda": app3d.CLOSED}, {"derecha": False, "izquierda": False})
        self.assertGreater(len(made), 30)       # 2 instrumentos x varias mallas x 30 frames
        alive = [b for b in made if type(b.mglo).__name__ != "InvalidObject"]
        self.assertEqual(alive, [], "%d buffers temporales sin liberar" % len(alive))


if __name__ == "__main__":
    unittest.main()
