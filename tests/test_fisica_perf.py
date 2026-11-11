"""fisica-perf: kill switches (fisica_perf.py) y equivalencia bit a bit de cada optimizacion con su camino original."""
import importlib.util, os, sys, unittest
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


CLOSED, OPEN = "CERRADA", "ABIERTA"


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado")
class TestSolverIdentico(unittest.TestCase):
    """C/D: posiciones bit a bit iguales al camino original (CPU x64), con agarre, empuje y cambio de ranura."""
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.app3d import Sim3D
        cls.Sim3D = Sim3D

    def _run(self, fp, procedure="pelvis"):
        sim = self.Sim3D(320, 180, "test", "cpu", verbose=False, procedure=procedure,
                         local_cfg={"sim3d_gpu": {"fisica_perf": fp}})
        T = sim.tissue; x = T.positions(); vs = np.unique(T.surface()); P = x[vs]
        top = P[np.argmax(P[:, 2])].astype(float); far = P[np.argmax(np.linalg.norm(P[:, :2] - top[:2], axis=1))].astype(float)
        t = 0.0; out = []; grabbed = 0
        seq = ([{"izquierda": {"pos": top + [0, 0, 0.004 - 0.0002 * k], "jaw": OPEN}} for k in range(8)]
               + [{"izquierda": {"pos": top + [0.001 * k, 0, 0.002], "jaw": CLOSED}} for k in range(12)]
               + [{"izquierda": {"pos": top + [0.012, 0.001 * k, 0.003], "jaw": CLOSED},
                   "derecha": {"pos": far + [0, 0, -0.0005 * k], "jaw": OPEN}} for k in range(12)]
               + [{"derecha": {"pos": far + [0.0005 * k, 0, -0.003], "jaw": OPEN}} for k in range(8)])
        for tools in seq:
            T.step(1 / 60, tools, t); t += 1 / 60
            out.append(T.positions().copy()); grabbed = max(grabbed, int((T.solver.grab.to_numpy() > 0).sum()))
        sim.renderer.release()
        return np.stack(out), grabbed

    def _cmp(self, fp, procedure="pelvis"):
        a, ga = self._run({k: "off" for k in FISICA_PERF_DEFAULT}, procedure)
        b, gb = self._run({**{k: "off" for k in FISICA_PERF_DEFAULT}, **fp}, procedure)
        if procedure == "pelvis":
            self.assertGreater(ga, 0, "el escenario debe agarrar tejido")
        self.assertEqual(ga, gb)
        self.assertTrue(np.array_equal(a, b), f"{fp}: max|dx| = {np.abs(a - b).max()}")

    def test_c_kernel_subpaso(self):
        self._cmp({"kernel_subpaso": "on"})

    def test_c_anastomosis(self):          # mismo solver en bowel.py
        self._cmp({"kernel_subpaso": "on"}, "anastomosis")

    def test_d_puntas_args(self):
        self._cmp({"puntas_args": "on"})

    def test_d_anastomosis(self):
        self._cmp({"puntas_args": "on"}, "anastomosis")

    def test_c_mas_d(self):
        self._cmp({"kernel_subpaso": "on", "puntas_args": "on"})

    def test_e_solape(self):
        self._cmp({"solape_gpu": "on"})

    def test_e_solape_anastomosis(self):
        self._cmp({"solape_gpu": "on"}, "anastomosis")

    def test_e_timer_y_adapt(self):
        """E: cada frame deja exactamente un sim_ms (anotado al sincronizar) y _adapt lo ve en ese mismo frame."""
        from endotrainer.sim3d.app3d import Sim3D, synthetic_box_frame, OPEN, CLOSED
        sim = Sim3D(320, 180, "test", "cpu", verbose=False, local_cfg={"sim3d_gpu": {"fisica_perf": {"solape_gpu": "on"}}})
        T = sim.tissue; seen = []; orig = sim._adapt
        sim._adapt = lambda: (seen.append((len(T.sim_ms), T.__dict__.get("_fis_t0"))), orig())
        R0, t0 = sim.scope.pose(); raw = synthetic_box_frame(sim, R0, t0, 320, 180)
        for i in range(6):
            sim.frame(raw.copy(), 1.0 + i / 60, {"izquierda": (150, 90 + i)}, {"izquierda": CLOSED if i > 2 else OPEN})
        self.assertTrue(T._solape)
        self.assertEqual([n for n, _ in seen], list(range(1, 7)))
        self.assertTrue(all(p is None for _, p in seen))
        self.assertEqual(len(T.sim_ms), 6); self.assertTrue(all(v > 0 for v in T.sim_ms))
        sim.renderer.release()

    def test_d_campos_al_dia(self):
        """D sigue escribiendo tip/tip_prev/tip_r en la GPU (una llamada): mismos valores que el camino original."""
        from endotrainer.sim3d.xpbd import XPBDSolver
        sim = self.Sim3D(320, 180, "test", "cpu", verbose=False, local_cfg={"sim3d_gpu": {"fisica_perf": {"puntas_args": "on"}}})
        S = sim.tissue.solver; self.assertTrue(S._perf_flags()[1])
        S.step(1 / 60, 2, [np.array([0.01, 0.02, 0.03]), None], [0.0012, 0.0], ["izquierda", None])
        S.step(1 / 60, 2, [np.array([0.011, 0.02, 0.03]), np.array([0.0, 0.0, 0.01])], [0.0012, 0.0015], ["izquierda", "derecha"])
        np.testing.assert_array_equal(S.tip.to_numpy(), np.array([[0.011, 0.02, 0.03], [0.0, 0.0, 0.01]], np.float32))
        np.testing.assert_array_equal(S.tip_prev.to_numpy(), np.array([[0.01, 0.02, 0.03], [0.0, 0.0, 0.01]], np.float32))
        np.testing.assert_array_equal(S.tip_r.to_numpy(), np.array([0.0012, 0.0015], np.float32))
        np.testing.assert_array_equal(S.tip.to_numpy(), S._h_tip)
        S.reset(); self.assertTrue((S._h_tip == -10).all()); self.assertTrue((S.tip.to_numpy() == -10).all())
        sim.renderer.release()



@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado")
class TestDistVec(unittest.TestCase):
    """G: structure_distances vectorizado == segmento a segmento, bit a bit (dict completo)."""
    def _check(self, procedure, preset):
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(320, 180, preset, "cpu", verbose=False, procedure=procedure)
        T = sim.tissue; rng = np.random.default_rng(5); X = T.positions()
        P = [rng.uniform(X.min(0) - 0.01, X.max(0) + 0.01, (600, 3))]
        for s in T.scene.structures:
            pts = np.asarray(s["pts"]); P.append(pts[rng.integers(0, len(pts), 60)] + rng.normal(size=(60, 3)) * s["radius"] * 1.5)
            P.append(pts)                                      # extremos exactos (t = 0 / 1)
        P = np.vstack(P)
        T._dvec = False; ref = [T.structure_distances(p) for p in P]; nref = [T.nearest_critical(p) for p in P]
        T._dvec = True; new = [T.structure_distances(p) for p in P]; nnew = [T.nearest_critical(p) for p in P]
        self.assertEqual(ref, new); self.assertEqual(nref, nnew)
        self.assertEqual([list(d) for d in ref], [list(d) for d in new])       # mismo orden de claves
        sim.renderer.release()

    def test_pelvis(self):
        self._check("pelvis", "test")

    def test_colecisto(self):
        self._check("colecistectomia", "baja")

    def test_flag(self):
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(320, 180, "test", "cpu", verbose=False, local_cfg={"sim3d_gpu": {"fisica_perf": {"dist_vec": "off"}}})
        self.assertFalse(sim.tissue._dist_vec_on()); sim.renderer.release()


if __name__ == "__main__":
    unittest.main()
