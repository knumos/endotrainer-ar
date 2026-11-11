"""Opcion D, F0-c (render_d.sombra_celdas, ON por defecto): la sombra analitica y el rayo de las puntas leen solo las
celdas del heightmap del tejido que necesitan, sin reconstruir el mapa 72x72 completo tras cada paso de fisica.
Debe dar EXACTAMENTE los mismos valores (==, no aproximado) que _heightmap() completo de v1.3.29."""
import importlib.util
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
G = 72


def _sim(proc, rd=None, w=320, h=180):
    from endotrainer.sim3d import app3d
    lc = {"sim3d_gpu": {"render_d": rd}} if rd is not None else None
    return app3d, app3d.Sim3D(w, h, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)


def _mover(app3d, sim, rng, n=8, t0=0.0):
    """Pinza derecha agarrando/soltando en puntos aleatorios + energia: deforma el tejido (y puede cortar)."""
    for i in range(n):
        sim.frame(sim._raw, t0 + i / 60,
                  {"derecha": (int(rng.integers(20, 300)), int(rng.integers(15, 165))), "izquierda": (160, 90)},
                  {"derecha": app3d.CLOSED if i % 3 else app3d.OPEN, "izquierda": app3d.CLOSED},
                  {"derecha": bool(i % 2), "izquierda": False})


def _fresco(t):
    t._hm = None; t._hmk = None


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class CeldasExactas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.casos = {}
        for proc in ("pelvis", "colecistectomia"):
            app3d, sim = _sim(proc)
            R0, t0 = sim.scope.pose(); sim._raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
            cls.casos[proc] = (app3d, sim)

    @classmethod
    def tearDownClass(cls):
        for _, sim in cls.casos.values():
            sim.renderer.release()

    def test_celdas_igual_a_heightmap_completo(self):
        rng = np.random.default_rng(11)
        for proc, (app3d, sim) in self.casos.items():
            t = sim.tissue
            for pose in range(4):
                _mover(app3d, sim, rng, 6, 10.0 * pose)
                _fresco(t); full = t._heightmap(G).copy()
                for k in range(60):                        # celdas sueltas, pares (2 manos), bordes y esquinas
                    _fresco(t)
                    n = int(rng.integers(1, 4))
                    ix = rng.integers(0, G, n); iy = rng.integers(0, G, n)
                    if k % 4 == 0:
                        ix[0] = rng.choice([0, 1, G - 2, G - 1]); iy[0] = rng.integers(0, G)
                    if k % 4 == 1:
                        ix[0] = rng.choice([0, G - 1]); iy[0] = rng.choice([0, G - 1])
                    np.testing.assert_array_equal(t.height_cells(ix, iy, G), full[ix, iy], err_msg=f"{proc} {pose} {k}")
                _fresco(t)                                  # todo el mapa por celdas (huecos rellenados incluidos)
                I, J = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
                np.testing.assert_array_equal(t.height_cells(I, J, G), full)
                self.assertIsNone(t._hm, "no debe construir el heightmap completo")

    def test_cache_por_paso(self):
        app3d, sim = self.casos["pelvis"]; t = sim.tissue; _fresco(t)
        a = t.height_cells([10], [20], G)
        self.assertIs(t._hmk[0], t.positions())
        self.assertTrue(np.isfinite(t._hmk[2][10, 20])); self.assertEqual(int(np.isnan(t._hmk[2]).sum() > 0), 1)
        self.assertEqual(t.height_cells([10], [20], G)[0], a[0])

    def test_sombra_puntas_fuera_y_dentro(self):
        from endotrainer.sim3d.sombra import surface_height_under
        rng = np.random.default_rng(5)
        for proc, (app3d, sim) in self.casos.items():
            t = sim.tissue; W, H = t.cfg["field_m"]
            _fresco(t); full = t._heightmap(G).copy()
            pts = [np.array([rng.uniform(-0.03, W + 0.03), rng.uniform(-0.03, H + 0.03), 0.05]) for _ in range(200)]
            pts += [np.array([0.0, 0.0, 0.05]), np.array([W, H, 0.05]), np.array([W - 1e-9, H - 1e-9, 0.05]),
                    np.array([-1e-9, 0.01, 0.05]), np.array([0.01, H, 0.05])]
            for p in pts:
                _fresco(t); new = surface_height_under(t, p)
                if not (0 <= p[0] < W and 0 <= p[1] < H):
                    self.assertIsNone(new); continue
                z = full[int(p[0] / W * G), int(p[1] / H * G)]
                self.assertEqual(new, None if z < 0 else float(z))
            self.assertIsNone(t._hm)

    def test_surface_point_igual(self):
        rng = np.random.default_rng(3)
        for proc, (app3d, sim) in self.casos.items():
            t = sim.tissue; W, H = t.cfg["field_m"]; x = t.positions()
            _fresco(t); full = t._heightmap(G).copy()
            for k in range(80):
                o = np.array([rng.uniform(-0.05, W + 0.05), rng.uniform(-0.05, H + 0.05), rng.uniform(0.02, 0.25)])
                d = np.array([rng.uniform(-0.02, W + 0.02), rng.uniform(-0.02, H + 0.02), 0.0]) - o
                if k % 10 == 0:
                    d = np.array([0.0, 0.0, 1.0])               # hacia arriba: None en ambos
                t._hm = (x, t.topo, full); a = t.surface_point(o, d)
                _fresco(t); b = t.surface_point(o, d)
                self.assertEqual(a is None, b is None, k)
                if a is not None:
                    np.testing.assert_array_equal(a, b)

    def test_cubre_los_dos_caminos(self):
        """Malla 'test' (gruesa): muchas celdas vacias tras rasterizar -> se usa el relleno con margen; y celdas llenas
        -> camino corto (solo la caja). Ambos deben coincidir con el mapa completo (test_celdas_igual...)."""
        app3d, sim = self.casos["pelvis"]; t = sim.tissue; _fresco(t)
        r = t._hm_raster(t.positions(), 0, G - 1, 0, G - 1, G); full = t._heightmap(G)
        self.assertGreater(int((r < 0).sum()), 100); self.assertGreater(int((r >= 0).sum()), 100)
        np.testing.assert_array_equal(r[r >= 0], full[r >= 0])

    def test_topologia_invalida_cache(self):
        app3d, sim = self.casos["colecistectomia"]; t = sim.tissue; _fresco(t)
        t.height_cells([5], [5], G); k0 = t._hmk
        t.topo += 1
        try:
            full = t._heightmap(G).copy(); t._hm = None
            self.assertEqual(t.height_cells([5], [5], G)[0], full[5, 5]); self.assertIsNot(t._hmk, k0)
        finally:
            t.topo -= 1; _fresco(t)


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class KillSwitch(unittest.TestCase):
    def test_off_usa_heightmap_completo(self):
        app3d, sim = _sim("pelvis", {"sombra_celdas": "off"})
        try:
            t = sim.tissue; _fresco(t)
            self.assertFalse(t._celdas_on())
            t.height_cells([3], [4], G); self.assertIsNotNone(t._hm)      # camino v1.3.29
            self.assertFalse(sim.renderer.rd_on)                              # no es un efecto: no activa render_d
            self.assertNotIn("render_d", sim.report())
        finally:
            sim.renderer.release()

    def test_flags(self):
        f, av = D.render_d_cfg({"render_d": {"sombra_celdas": "off"}}); self.assertEqual(f["sombra_celdas"], "off"); self.assertFalse(D.any_on(f))
        f, av = D.render_d_cfg({}); self.assertEqual(f["sombra_celdas"], "on"); self.assertFalse(av)
        f, av = D.render_d_cfg({"render_d": {"sombra_celdas": "raro"}}); self.assertEqual(f["sombra_celdas"], "on"); self.assertTrue(av)


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class InformeAvisoGPU(unittest.TestCase):
    def test_aviso_optimus_en_informe(self):
        app3d, sim = _sim("pelvis")
        try:
            self.assertNotIn("aviso_gpu", sim.report())
            sim.gl_aviso = D.optimus_aviso("AMD Radeon 780M Graphics", "", "NVIDIA GeForce RTX 5060 Laptop GPU, 1, 2")
            r = sim.report(); self.assertIn("780M", r["aviso_gpu"]); self.assertNotIn("render_d", r)
            out = np.zeros((360, 640, 3), np.uint8); sim.gl_panel(out); self.assertGreater(int(out.sum()), 0)
        finally:
            sim.renderer.release()


if __name__ == "__main__":
    unittest.main()
