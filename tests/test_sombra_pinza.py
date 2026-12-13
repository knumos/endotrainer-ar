"""feat/sombra-pinza: sombra virtual de la pinza sobre el tejido + aviso de proximidad (sim3d_gpu.sombra). Solo dibujo."""
import hashlib
import importlib.util
import math
import unittest

import numpy as np

from endotrainer.sim3d import sombra as S
from endotrainer.sim3d import render_gl

HAVE = bool(importlib.util.find_spec("taichi"))
FS_MESH_1326 = "f363086f6a5555655caaafd5494b639fb80b24cf4763697c836a67dc0b2b0e51"   # sha256 de FS_MESH en v1.3.26


class FakeTissue:
    """Tejido plano a z0 sobre field_m (heightmap constante)."""
    def __init__(self, z0=0.02, W=0.16, H=0.12):
        self.cfg = {"field_m": [W, H]}; self.z0 = z0

    def _heightmap(self, g=72):
        return np.full((g, g), self.z0)


class FakeMesh:
    """Motor sin heightmap (como anastomosis): solo vertices/superficie."""
    def __init__(self, z0=0.01):
        xs, ys = np.meshgrid(np.linspace(0, 0.1, 21), np.linspace(0, 0.1, 21))
        self.x = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, z0)]
        self.F = np.array([[i, i + 1, i + 21] for i in range(400) if (i + 1) % 21])

    def positions(self):
        return self.x

    def surface(self):
        return self.F


SC = S.sombra_cfg({})


class Proyeccion(unittest.TestCase):
    def test_punta_y_vastago(self):
        t = FakeTissue(0.02); ax = np.array([0.0, -0.6, 0.8])
        n, A, B, P = S.project_tools([{"pos": np.array([0.05, 0.06, 0.025]), "axis": ax * 3}], t, SC)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(A[0], [0.05, 0.06, 0.025], atol=1e-7)
        np.testing.assert_allclose(B[0], A[0] + ax * SC["vastago_mm"] / 1000, atol=1e-6)    # eje normalizado
        r, a, ring, ct = S.params_for_height(0.005, SC)
        np.testing.assert_allclose(P[0], [r, a, ring, ct], atol=1e-6)                          # altura = 5 mm

    def test_dos_manos_y_maximo(self):
        t = FakeTissue(0.02)
        tl = [{"pos": np.array([0.03 + 0.02 * i, 0.06, 0.021]), "axis": np.array([0, 0, 1.0])} for i in range(3)]
        n, A, B, P = S.project_tools(tl, t, SC)
        self.assertEqual(n, 2); self.assertTrue((P[:, 1] > 0).all())

    def test_motor_sin_heightmap(self):
        m = FakeMesh(0.01)
        self.assertAlmostEqual(S.surface_height_under(m, [0.05, 0.05, 0.02]), 0.01)
        self.assertIsNone(S.surface_height_under(m, [0.5, 0.5, 0.02]))           # fuera de la malla
        self.assertIsNone(S.surface_height_under(m, [0.05, 0.05, 0.0]))           # tejido por ENCIMA de la punta

    def test_eje_degenerado(self):
        n, A, B, P = S.project_tools([{"pos": np.array([0.05, 0.06, 0.02]), "axis": np.zeros(3)}], FakeTissue(), SC)
        np.testing.assert_allclose(B[0] - A[0], [0, 0, SC["vastago_mm"] / 1000], atol=1e-7)


class SinNaN(unittest.TestCase):
    def test_punta_perdida_o_fuera(self):
        t = FakeTissue(0.02)
        casos = [{"pos": None}, {"pos": np.array([np.nan, 0.05, 0.03])}, {"pos": np.array([0.05, np.inf, 0.03])},
                 {"pos": np.array([0.5, 0.05, 0.03])}, {"pos": np.array([-0.01, 0.05, 0.03])},     # fuera del campo
                 {"pos": np.array([0.05, 0.05, 0.5])}, {"pos": np.array([0.05, 0.05, 0.02]), "axis": np.array([np.nan] * 3)}]
        n, A, B, P = S.project_tools(casos, t, SC)
        for X in (A, B, P):
            self.assertTrue(np.isfinite(X).all())
        self.assertEqual(n, 2)                    # solo las finitas; fuera del campo / muy alta -> alpha 0
        self.assertTrue((P[:n, 1] == 0).all())
        for h in (None, float("nan"), float("inf"), -float("inf")):
            self.assertEqual(S.params_for_height(h, SC), (0.0, 0.0, 0.0, 0.0))

    def test_shadow_at_finito(self):
        n, A, B, P = S.project_tools([{"pos": np.array([0.05, 0.05, np.nan])}], FakeTissue(), SC)
        self.assertEqual(n, 0)
        self.assertEqual(S.shadow_at([0.05, 0.05, 0.02], A[0], B[0], P[0], SC), 0.0)


class DistanciaAlpha(unittest.TestCase):
    def test_monotono(self):
        hs = [0, 0.0005, 0.001, 0.003, 0.005, 0.01, 0.02, 0.029]
        ps = [S.params_for_height(h, SC) for h in hs]
        r = [p[0] for p in ps]; a = [p[1] for p in ps]
        self.assertEqual(r, sorted(r)); self.assertEqual(a, sorted(a, reverse=True))   # mas cerca: mas pequena y oscura
        self.assertAlmostEqual(a[0], SC["intensidad"]); self.assertAlmostEqual(r[0], 0.45 * SC["radio_mm"] / 1000)
        self.assertEqual(S.params_for_height(0.031, SC)[1], 0.0)                       # lejos: sin mancha

    def test_aviso_y_contacto(self):
        self.assertEqual(S.params_for_height(0.003, SC)[2], 1.0)        # <= aviso_mm (3 mm): anillo
        self.assertAlmostEqual(S.params_for_height(0.0045, SC)[2], 0.0)
        self.assertTrue(0 < S.params_for_height(0.004, SC)[2] < 1)
        self.assertEqual(S.params_for_height(0.0, SC)[3], 1.0)          # contacto
        self.assertEqual(S.params_for_height(0.001, SC)[3], 0.0)
        self.assertEqual(S.params_for_height(-0.002, SC), S.params_for_height(0.0, SC))   # bajo la superficie = contacto

    def test_campo_de_oscurecimiento(self):
        t = FakeTissue(0.02); tip = np.array([0.05, 0.06, 0.025])
        n, A, B, P = S.project_tools([{"pos": tip, "axis": np.array([0.6, 0, 0.8])}], t, SC)
        f = lambda q: S.shadow_at(q, A[0], B[0], P[0], SC)
        self.assertAlmostEqual(f([0.05, 0.06, 0.02]), P[0][1])                   # bajo la punta: alpha completo
        self.assertEqual(f([0.09, 0.09, 0.02]), 0.0)                             # lejos
        self.assertGreater(f([0.06, 0.06, 0.02]), 0.0)                           # franja bajo el vastago
        self.assertEqual(f([0.05, 0.06, 0.03]), 0.0)                             # por encima de la punta: nada

    def test_config(self):
        self.assertEqual(S.sombra_cfg({})["aviso_mm"], 3.0)
        self.assertTrue(S.sombra_cfg({})["activa"])
        c = S.sombra_cfg({"sombra": {"activa": False, "intensidad": 0.3, "radio_mm": 5, "desconocida": 1}})
        self.assertEqual((c["activa"], c["intensidad"], c["radio_mm"]), (False, 0.3, 5.0)); self.assertNotIn("desconocida", c)


class Shader(unittest.TestCase):
    def test_fs_mesh_1326_intacto(self):
        self.assertEqual(hashlib.sha256(render_gl.FS_MESH.encode()).hexdigest(), FS_MESH_1326)

    def test_inyeccion(self):
        src = S.inject(render_gl.FS_MESH)
        self.assertIn("c = sombra(c, wp); o = vec4(c, alpha);", src); self.assertIn("uniform vec4 shP[2];", src)
        self.assertTrue(src.startswith("#version 330"))


@unittest.skipUnless(HAVE, "taichi no disponible")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        cls.app3d = app3d
        cls.sims = {on: app3d.Sim3D(320, 180, "test", "cpu", verbose=False, local_cfg={"sim3d_gpu": {"sombra": {"activa": on}}})
                    for on in (False, True)}

    @classmethod
    def tearDownClass(cls):
        for s in cls.sims.values():
            try:
                s.renderer.release()
            except Exception:
                pass
        cls.sims = None

    def _render(self, sim, tools):
        R, tv = sim.scope.pose(); raw = self.app3d.synthetic_box_frame(sim, R, tv, 320, 180)
        with sim.renderer.ctx:          # dos Sim3D = dos contextos standalone: hacer actual el de este
            return sim.renderer.render(raw, sim.K, R, tv, 0.0, tools, sim.opacity)

    def _tool(self, sim, h, dx=0.0):
        W, H = sim.tissue.cfg["field_m"]; p = np.array([W * 0.5 + dx, H * 0.5, 1.0])
        p[2] = S.surface_height_under(sim.tissue, p) + h
        return {"pos": p, "axis": np.array([0.3, -0.5, 0.8]), "len": 0.2, "jaw": 0.0, "cautery": False}

    def test_off_usa_shader_1326_y_no_proyecta(self):
        r = self.sims[False].renderer
        self.assertEqual(r._fs_mesh_src, render_gl.FS_MESH); self.assertNotIn("nsh", r.p_mesh)
        orig = S.project_tools
        try:
            S.project_tools = lambda *a, **k: (_ for _ in ()).throw(AssertionError("OFF no debe proyectar"))
            a = self._render(self.sims[False], [self._tool(self.sims[False], 0.005)])
            b = self._render(self.sims[False], [self._tool(self.sims[False], 0.005)])
        finally:
            S.project_tools = orig
        self.assertIsNone(r.sombra_last); self.assertTrue(np.array_equal(a, b))

    @unittest.skip("1.3.56: pinza virtual eliminada; el renderer no proyecta sombra de instrumento (sombra.py sigue probado en Proyeccion)")
    def test_on_oscurece(self):
        on, off = self.sims[True], self.sims[False]
        a = self._render(off, [self._tool(off, 0.005)]).astype(int); b = self._render(on, [self._tool(on, 0.005)]).astype(int)
        self.assertLess(b.sum(), a.sum())                                    # hay sombra
        self._render(on, [self._tool(on, 0.0)])
        n, A, B, P = on.renderer.sombra_last
        self.assertEqual(n, 1); self.assertEqual(P[0][3], 1.0)               # tocando: contacto

    def test_sin_pinza_o_muy_alta_sin_mancha(self):
        on = self.sims[True]
        for tl in ([], [self._tool(on, 0.4)]):
            img = self._render(on, tl)
            self.assertEqual(img.shape, (180, 320, 3))
            n, A, B, P = on.renderer.sombra_last
            self.assertTrue(np.isfinite(P).all() and np.isfinite(A).all() and np.isfinite(B).all())
            self.assertTrue((P[:, 1] == 0).all())
        n, A, B, P = S.project_tools([{"pos": np.array([0.05, np.nan, 0.03])}], on.renderer.t, on.renderer.sombra)
        self.assertEqual(n, 0)                                               # punta perdida (NaN) con tejido real

    def test_fisica_no_cambia(self):
        """El render ON/OFF no toca el estado de simulacion (solo lee el heightmap cacheado)."""
        on = self.sims[True]; x0 = on.tissue.positions().copy()
        self._render(on, [self._tool(on, 0.003)])
        np.testing.assert_array_equal(on.tissue.positions(), x0)


if __name__ == "__main__":
    unittest.main()
