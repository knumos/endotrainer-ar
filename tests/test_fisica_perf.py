"""fisica-perf: kill switches (fisica_perf.py) y equivalencia bit a bit de cada optimizacion con su camino original."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT, fisica_perf_cfg, fp_on


class TestFlags(unittest.TestCase):
    def test_defaults_y_parseo(self):
        c, av = fisica_perf_cfg(None)
        self.assertEqual(c, FISICA_PERF_DEFAULT); self.assertEqual(av, [])
        self.assertEqual(FISICA_PERF_DEFAULT["kernel_subpaso"], "off")     # C: sin CUDA en la caja -> off
        self.assertEqual(FISICA_PERF_DEFAULT["solape_gpu"], "off")         # E: off por diseno
        c, av = fisica_perf_cfg({"hud_panel": False, "dist_vec": "ON", "kernel_subpaso": "quiza", "xx": "on"})
        self.assertEqual(c["hud_panel"], "off"); self.assertEqual(c["dist_vec"], "on")
        self.assertEqual(c["kernel_subpaso"], FISICA_PERF_DEFAULT["kernel_subpaso"]); self.assertEqual(len(av), 2)

    def test_fp_on(self):
        self.assertEqual(fp_on({}, "hud_panel"), FISICA_PERF_DEFAULT["hud_panel"] == "on")
        self.assertTrue(fp_on({"fisica_perf": {"solape_gpu": "on"}}, "solape_gpu"))
        self.assertFalse(fp_on({"fisica_perf": {"hud_panel": "off"}}, "hud_panel"))


class TestHudPanel(unittest.TestCase):
    """B: panel en una mezcla == linea a linea, byte a byte."""
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.app3d import HUD
        cls.a, cls.b = HUD(panel=False), HUD(panel=True)
        if cls.a.font is None:
            raise unittest.SkipTest("sin fuente TrueType: el HUD usa cv2.putText (sin mezcla)")

    def _cmp(self, img, lines, **kw):
        x, y = img.copy(), img.copy()
        self.a.draw(x, list(lines), **kw); self.b.draw(y, list(lines), **kw)
        self.assertTrue(np.array_equal(x, y), lines[:2])
        if not kw.get("no_panel"):
            self.assertTrue(self.b._text_panel(img.copy(), [l for l in lines], 16, 14, 22, 16, (240, 240, 240)))

    def test_identico(self):
        rng = np.random.default_rng(7)
        base = ["Endotrainer 3D · pelvis · MEDIA (cuda) · 14 subpasos", "Nivel 2 · Disección pélvica · lado izquierda",
                "sim 23.4 ms  ·  render 26.7 ms", "¡Atención! uréter a 3.2 mm — retrae", "CVS: ventana 80% · conducto 40%",
                "jgpqy ÁÉÍÓÚ Ññ |{}[]()", "", "x" * 120]
        for k in range(40):
            n = int(rng.integers(1, 30)); lines = [base[int(i)] for i in rng.integers(0, len(base), n)]
            h, w = [(720, 1280), (180, 320), (120, 900), (60, 200)][k % 4]
            img = rng.integers(0, 256, (h, w, 3), np.uint8)
            self._cmp(img, lines, banner="PINZA ABIERTA" if k % 3 == 0 else None, hint="h: ayuda" if k % 2 else None,
                      alert=(2, "x") if k % 5 == 0 else None)

    def test_solape_cae_a_por_linea(self):
        img = np.zeros((40, 200, 3), np.uint8)
        self.assertGreater(self.b._mask("Ág", 28).shape[0], 4)
        self.assertFalse(self.b._text_panel(img, ["Ág", "Ág"], 0, 0, 4, 28, (255, 255, 255)))
        self.assertFalse(img.any())                     # no toca la imagen si cae al camino por linea

    def test_recorte_bordes(self):
        rng = np.random.default_rng(3)
        for x, y in ((-30, -5), (1200, 690), (-5, 700)):
            img = rng.integers(0, 256, (720, 1280, 3), np.uint8); a, b = img.copy(), img.copy()
            for i, s in enumerate(["hola · ÁÉ jg", "x" * 50]):
                self.a._text(a, s, x, y + 22 * i, 16, (1, 2, 3))
            self.assertTrue(self.b._text_panel(b, ["hola · ÁÉ jg", "x" * 50], x, y, 22, 16, (1, 2, 3)))
            self.assertTrue(np.array_equal(a, b))

    def test_sim3d_lee_flag(self):
        import inspect
        from endotrainer.sim3d import app3d
        src = inspect.getsource(app3d.Sim3D.__init__)
        self.assertIn('fisica_perf"]["hud_panel"]', src)


if __name__ == "__main__":
    unittest.main()
