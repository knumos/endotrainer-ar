"""1.2 (build aislado iso-1.5-1.2): normales por vertice en el kernel Taichi (XPBDSolver.vertex_normals) frente a
las normales de CPU de v1.3.33 (render_gl.vertex_normals): pelvis y anastomosis, tras agarre/empuje, tras cambio de
topologia (CSR reconstruido), kill switch y fallback a CPU. En CPU x64 (acumulacion f64, mismo orden que bincount)
salen identicas bit a bit; en GPU se exige |dn| < 1e-5."""
import importlib.util
import unittest

import numpy as np

HAVE = bool(importlib.util.find_spec("taichi"))
HAVE_GL = HAVE and bool(importlib.util.find_spec("moderngl"))
CLOSED, OPEN = "CERRADA", "ABIERTA"
TOL = 1e-5


def _cmp(tc, T, msg=""):
    from endotrainer.sim3d.render_gl import vertex_normals
    x = T.positions().astype(np.float32); F = T.surface()
    a = vertex_normals(x, F); b = T.solver.vertex_normals(F)
    tc.assertEqual(a.shape, b.shape); tc.assertEqual(b.dtype, np.float32)
    tc.assertTrue(np.isfinite(b).all(), msg)
    tc.assertLess(float(np.abs(a - b).max()), TOL, msg)
    if getattr(T.solver, "_nrm_f64", False):
        tc.assertTrue(np.array_equal(a, b), f"{msg}: CPU x64 debe ser bit a bit (max {np.abs(a - b).max()})")
    return a, b


@unittest.skipUnless(HAVE, "taichi no instalado")
class TestNormalesKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.app3d import Sim3D
        cls.Sim3D = Sim3D

    def _sim(self, procedure="pelvis", lc=None):
        sim = self.Sim3D(320, 180, "test", "cpu", verbose=False, procedure=procedure, local_cfg=lc)
        self.addCleanup(sim.renderer.release)
        return sim

    def _escenario(self, T):
        x = T.positions(); vs = np.unique(T.surface()); P = x[vs]
        top = P[np.argmax(P[:, 2])].astype(float)
        seq = ([{"izquierda": {"pos": top + [0, 0, 0.004 - 0.0002 * k], "jaw": OPEN}} for k in range(8)]
               + [{"izquierda": {"pos": top + [0.001 * k, 0, 0.002], "jaw": CLOSED}} for k in range(10)])
        t = 0.0
        for k, tools in enumerate(seq):
            T.step(1 / 60, tools, t); t += 1 / 60
            if k % 6 == 5:
                yield k

    def test_pelvis_reposo_y_agarre(self):
        T = self._sim().tissue
        _cmp(self, T, "reposo")
        for k in self._escenario(T):
            _cmp(self, T, f"paso {k}")

    def test_anastomosis(self):
        T = self._sim("anastomosis").tissue
        _cmp(self, T, "reposo")
        for k in self._escenario(T):
            _cmp(self, T, f"paso {k}")

    def test_cambio_de_topologia(self):
        T = self._sim().tissue
        F0 = T.surface(); _cmp(self, T, "antes")
        live = np.nonzero(T.active)[0]
        T._deactivate(live[:: max(1, len(live) // 40)][:40])        # quita tets: cambia la superficie
        F1 = T.surface()
        self.assertIsNot(F0, F1); self.assertNotEqual(F0.shape, F1.shape)
        _cmp(self, T, "despues")
        self.assertIs(T.solver._nrm_Fref, F1)                         # CSR reconstruido para la superficie nueva
        T.step(1 / 60, {}, 0.0); _cmp(self, T, "paso tras corte")

    def test_h4_indices_fuera_de_rango(self):
        """Sec H4: 0 <= F < n se valida explicitamente (el kernel no comprueba limites)."""
        T = self._sim().tissue; n = T.solver.n; F = np.array(T.surface())
        for bad in (n, -1, 2 ** 33):
            G = F.astype(np.int64); G[0, 1] = bad
            with self.assertRaises(ValueError, msg=str(bad)):
                T.solver.vertex_normals(G)
        with self.assertRaises(ValueError):
            T.solver.vertex_normals(F.astype(np.float32))
        _cmp(self, T, "valida tras rechazar")                         # la cache no quedo con la F mala

    def test_h4_cache_por_contenido(self):
        """Sec H4: la cache del CSR se invalida por CONTENIDO: F mutada en sitio (mismo objeto) reconstruye; una F
        nueva con el mismo contenido no."""
        from endotrainer.sim3d.render_gl import vertex_normals
        T = self._sim().tissue; sv = T.solver
        F = np.array(T.surface(), np.int32); x = T.positions().astype(np.float32)
        calls = {"k": 0}; orig = sv._nrm_topology

        def spy(G):
            calls["k"] += 1; return orig(G)
        sv._nrm_topology = spy
        sv.vertex_normals(F); self.assertEqual(calls["k"], 1)
        sv.vertex_normals(F.copy()); self.assertEqual(calls["k"], 1)  # mismo contenido, otro objeto: sin reconstruir
        F[: len(F) // 2, [1, 2]] = F[: len(F) // 2, [2, 1]]           # invierte caras EN SITIO (misma identidad)
        b = sv.vertex_normals(F); self.assertEqual(calls["k"], 2)
        a = vertex_normals(x, F)
        self.assertLess(float(np.abs(a - b).max()), TOL)

    def test_vertices_interiores_cero(self):
        T = self._sim().tissue
        F = T.surface(); n = T.solver.vertex_normals(F)
        inter = np.setdiff1d(np.arange(len(n)), np.unique(F))
        if len(inter):
            self.assertTrue(np.array_equal(n[inter], np.zeros((len(inter), 3), np.float32)))
        sup = np.unique(F)
        self.assertTrue(np.allclose(np.linalg.norm(n[sup], axis=1), 1.0, atol=1e-5))

    def test_flag_default_y_kill_switch(self):
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT, fp_on
        self.assertEqual(FISICA_PERF_DEFAULT["normales_kernel"], "off")      # 1.3.38
        self.assertFalse(fp_on({}, "normales_kernel")); self.assertTrue(fp_on({"fisica_perf": {"normales_kernel": "on"}}, "normales_kernel"))
        self.assertFalse(fp_on({"fisica_perf": {"normales_kernel": "off"}}, "normales_kernel"))


@unittest.skipUnless(HAVE_GL, "taichi/moderngl no instalados")
class TestRenderNormales(unittest.TestCase):
    """El renderer usa el kernel con el flag on, la CPU con off, y la imagen es la misma."""
    def _render(self, flag):
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, local_cfg={"sim3d_gpu": {"fisica_perf": {"normales_kernel": flag}}})
        self.addCleanup(sim.renderer.release)
        R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        calls = {"k": 0}; orig = sim.tissue.solver.vertex_normals

        def spy(F):
            calls["k"] += 1; return orig(F)
        sim.tissue.solver.vertex_normals = spy
        W, Hh = sim.tissue.cfg["field_m"]
        tools = [{"pos": np.array([W * 0.4, Hh * 0.5, 0.02]), "axis": np.array([-0.3, -0.5, 0.8]), "len": 0.2, "jaw": OPEN, "cautery": False}]
        outs = []
        for i in range(3):
            sim.tissue.step(1 / 60, {}, i / 60)
            outs.append(sim.renderer.render(raw, sim.K, R0, t0, 1.0 + i / 60, tools, 0.96))
        return outs, calls["k"], sim

    def test_on_off_misma_imagen(self):
        a, ka, sa = self._render("on"); b, kb, _ = self._render("off")
        self.assertGreater(ka, 0); self.assertEqual(kb, 0)
        if getattr(sa.tissue.solver, "_nrm_f64", False):
            for i, (x, y) in enumerate(zip(a, b)):
                self.assertTrue(np.array_equal(x, y), f"frame {i}")

    def test_fallback_si_el_kernel_falla(self):
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False)
        self.addCleanup(sim.renderer.release)

        def boom(F):
            raise RuntimeError("sin f64")
        sim.tissue.solver.vertex_normals = boom
        x = sim.tissue.positions().astype(np.float32); F = sim.tissue.surface()
        from endotrainer.sim3d.render_gl import vertex_normals
        self.assertTrue(np.array_equal(sim.renderer._normales(x, F), vertex_normals(x, F)))
        self.assertFalse(sim.renderer._nk)


if __name__ == "__main__":
    unittest.main()
