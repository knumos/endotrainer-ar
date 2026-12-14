"""1.3.65 (hotfix): regla absoluta de Oswaldo, ningun instrumento virtual dibujado (ni engrapadora ni succion)."""
import unittest
import numpy as np


def PROJ(P):
    P = np.asarray(P, float)
    return np.stack([340 + 4000 * P[:, 0], 240 - 4000 * P[:, 1]], 1), np.ones(len(P), bool)


class SinEngrapadoraDibujada(unittest.TestCase):
    def _g(self):
        from endotrainer.sim3d.engrapadora import Engrapadora
        g = Engrapadora({"cartucho": "35mm"})
        a = np.array([0.02, 0.02, 0.0]); b = np.array([0.055, 0.035, 0.0])
        g.banda = (a, b, "dentro")
        return g

    def test_banda_no_se_dibuja_en_ningun_estado(self):
        g = self._g()
        self.assertFalse(g.dibujar_banda)
        for st in ("dentro", "parcial", "libre"):
            for estado in ("abierta", "compresion", "lista"):
                g.banda = (g.banda[0], g.banda[1], st); g.estado = estado
                for rgba in (False, True):
                    img = np.zeros((480, 680, 4 if rgba else 3), np.uint8)
                    g.draw(img, PROJ, rgba=rgba)
                    self.assertEqual(int(img.sum()), 0, (st, estado, rgba))

    def test_grapado_f4_no_dibuja_grapas_de_la_engrapadora(self):
        g = self._g(); g.dibujar_grapas = False          # con grapado.on las grapas las pinta el tejido
        img = np.zeros((480, 680, 3), np.uint8); g.draw(img, PROJ)
        self.assertEqual(int(img.sum()), 0)

    def test_overlay_de_app_no_pinta_la_banda(self):
        import inspect
        from endotrainer.sim3d import app3d
        src = inspect.getsource(app3d.Sim3D.overlay_v1351)
        self.assertNotIn("banda", src)


class CacheDiscoReposoAsentado(unittest.TestCase):
    """1.3.65: el reposo asentado (xh) se guarda en disco por hash; otro proceso lo lee igual bit a bit."""

    def test_disco_igual_y_mismo_estado(self):
        import os, tempfile
        from endotrainer.sim3d import xpbd as XP, backend
        backend.init(["cpu"], verbose=False)
        from endotrainer.sim3d.tissue import Tissue3D
        from endotrainer.sim3d import app3d
        d = tempfile.mkdtemp(); old = os.environ.get("ENDOTRAINER_CACHE"); os.environ["ENDOTRAINER_CACHE"] = d
        try:
            t1 = Tissue3D(app3d.proc_cfg("pelvis"), "test")
            if not hasattr(t1.scene, "home_k"):
                self.skipTest("soporte apagado")
            self.assertEqual(len([f for f in os.listdir(d) if f.endswith(".npy")]), 1)
            xh1 = t1.solver.xh.to_numpy().copy()
            XP._XH_CACHE.clear()                                   # como un proceso nuevo
            t2 = Tissue3D(app3d.proc_cfg("pelvis"), "test")
            self.assertTrue(np.array_equal(xh1, t2.solver.xh.to_numpy()))
            self.assertTrue(np.array_equal(t1.positions(), t2.positions()))
        finally:
            if old is None:
                os.environ.pop("ENDOTRAINER_CACHE", None)
            else:
                os.environ["ENDOTRAINER_CACHE"] = old
