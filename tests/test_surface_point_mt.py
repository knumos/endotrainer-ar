"""1.3.34 (perf 1.3).
POR DEFECTO surface_point es el heightfield de v1.3.33 (MISMO punto, ==) con la marcha recortada a los pasos que
pueden decidir el resultado. EXPERIMENTAL (fisica_perf.ray_mt: on, off por defecto): interseccion rayo-triangulo
vectorizada (geom.ray_triangles, Moller-Trumbore) con prefiltro AABB (_surface_point_mt):

- El prefiltro no cambia nada: mismo punto (==) que probar TODOS los triangulos de superficie.
- Coincide con la referencia anterior dentro de tolerancia donde la referencia es fiel (malla 'media', puntos sobre
  el tejido): la diferencia es el cuantizado de 0,5 mm de la marcha y la altura maxima por celda.
- Donde difieren mucho, el heightfield era el impreciso (huecos rellenados con la altura vecina fuera del tejido,
  muestreo 5x5 de triangulos grandes en 'baja'): el punto nuevo esta SOBRE un triangulo de superficie.
- Sin impacto: mismo suelo (z < 0) que antes."""
import importlib.util
import unittest

import numpy as np

HAVE = bool(importlib.util.find_spec("taichi"))


def _rays(W, H, n, seed):
    rng = np.random.default_rng(seed)
    for k in range(n):
        if k % 2 == 0:       # vertical (optica a 0 grados sobre la punta)
            yield np.array([rng.uniform(0, W), rng.uniform(0, H), 0.2]), np.array([0, 0, -1.0])
        else:                # oblicuo desde una optica cerca del centro
            o = np.array([W / 2 + rng.normal() * 0.02, H / 2 + rng.normal() * 0.02, rng.uniform(0.08, 0.2)])
            yield o, np.array([rng.uniform(0, W), rng.uniform(0, H), 0.0]) - o


@unittest.skipUnless(HAVE, "taichi no disponible")
class SurfacePointMT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d, backend
        from endotrainer.sim3d.tissue import Tissue3D
        backend.init(["cpu"], verbose=False)
        cls.app3d, cls.Tissue3D = app3d, Tissue3D
        cls.T = {(p, pr): Tissue3D(app3d.proc_cfg(p), pr) for p in ("pelvis", "hemicolectomia_izq", "tamis")
                 for pr in ("baja", "media")}

    def test_ray_triangles_es_el_de_bowel(self):
        from endotrainer.sim3d import bowel, geom
        self.assertIs(bowel.ray_triangles, geom.ray_triangles)

    def test_prefiltro_aabb_exacto(self):
        """Mismo punto (==) que Moller-Trumbore sobre todos los triangulos (o el suelo si no corta ninguno)."""
        from endotrainer.sim3d.geom import ray_triangles
        for (p, pr), T in self.T.items():
            W, H = T.cfg["field_m"]; x = T.positions(); F = T.surface()
            for o, d in _rays(W, H, 120, 5):
                a = T._surface_point_mt(o, d)
                dn = d / np.linalg.norm(d)
                t, _ = ray_triangles(o, dn, x[F[:, 0]], x[F[:, 1]], x[F[:, 2]])
                ref_floor = T._surface_point_hf(o, d) if t is None else None
                if t is not None and (o + dn * t)[2] >= -1e-9:
                    np.testing.assert_array_equal(a, o + dn * t, err_msg=f"{p}/{pr}")
                elif t is None:                         # sin triangulo: suelo z<0 identico al camino anterior o None
                    self.assertEqual(a is None, ref_floor is None)
                    if a is not None:
                        self.assertLess(a[2], 0.0)

    def test_coincide_con_heightfield_en_malla_media(self):
        """Referencia v1.3.33 (heightfield): en 'media' y sobre el tejido, mediana <= 0,4 mm y p95 <= 1,5 mm."""
        for p in ("pelvis", "hemicolectomia_izq", "tamis"):
            T = self.T[(p, "media")]; W, H = T.cfg["field_m"]; x = T.positions()
            xmax, ymax = x[:, 0].max(), x[:, 1].max(); dif = []
            for o, d in _rays(W, H, 200, 11):
                if not (0 <= o[0] <= xmax and 0 <= o[1] <= ymax):
                    continue
                T._hm = None; T._hmk = None
                a, b = T._surface_point_hf(o, d), T._surface_point_mt(o, d)
                self.assertEqual(a is None, b is None, p)
                if a is not None:
                    dif.append(float(np.linalg.norm(a - b)))
            dif = np.array(dif) * 1000
            self.assertGreater(len(dif), 80)
            self.assertLessEqual(np.median(dif), 0.4, p); self.assertLessEqual(np.percentile(dif, 95), 1.5, p)

    def test_puntos_de_referencia_verticales(self):
        """Varios puntos fijos (rayo vertical, como las puntas): misma x,y y z dentro de 1 mm de la referencia."""
        T = self.T[("pelvis", "media")]; W, H = T.cfg["field_m"]
        for fx, fy in ((0.5, 0.5), (0.25, 0.3), (0.7, 0.6), (0.4, 0.8), (0.8, 0.2), (0.15, 0.55)):
            o = np.array([fx * W, fy * H, 0.2]); d = np.array([0, 0, -1.0])
            T._hm = None; T._hmk = None
            a, b = T._surface_point_hf(o, d), T._surface_point_mt(o, d)
            np.testing.assert_allclose(b[:2], a[:2], atol=1e-12)
            self.assertLessEqual(abs(a[2] - b[2]), 0.001, (fx, fy))

    def test_punto_sobre_la_superficie(self):
        """En TODAS las mallas (tambien 'baja', donde el heightfield se desviaba): el impacto esta en un triangulo."""
        for (p, pr), T in self.T.items():
            W, H = T.cfg["field_m"]; x = T.positions(); F = T.surface()
            A, B, C = x[F[:, 0]], x[F[:, 1]], x[F[:, 2]]; n = np.cross(B - A, C - A)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
            for o, d in _rays(W, H, 60, 3):
                q = T._surface_point_mt(o, d)
                if q is None or q[2] < 0:
                    continue
                self.assertLess(np.min(np.abs(((q - A) * n).sum(1)) + 1e3 * (np.linalg.norm(q - (A + B + C) / 3, axis=1) > 0.03)), 1e-9)

    def test_suelo_y_none(self):
        T = self.T[("pelvis", "media")]
        self.assertIsNone(T.surface_point(np.array([0.05, 0.03, 0.2]), np.array([0, 0, 1.0])))       # hacia arriba
        o = np.array([-0.05, -0.05, 0.01]); d = np.array([0, 0, -1.0])                                # fuera del campo
        np.testing.assert_array_equal(T.surface_point(o, d), T._surface_point_hf(o, d))
        o = np.array([0.05, 0.03, -0.002])                                                             # bajo z = 0
        np.testing.assert_array_equal(T.surface_point(o, d), o)

    def test_defecto_igual_a_la_marcha_de_referencia(self):
        """Por defecto (ray_mt off): mismo punto (==) que la marcha vectorizada completa de v1.3.33 sobre _heightmap()
        y, dentro de 1e-12 (redondeo escalar vs vectorizado, como test_perf_3d), que el bucle de 1.3.19."""
        for (p, pr), T in self.T.items():
            self.assertFalse(T._ray_mt_on())
            W, H = T.cfg["field_m"]; T._hm = None; T._hmk = None; hm = T._heightmap(); g = hm.shape[0]
            rng = np.random.default_rng(13)
            for _ in range(80):
                o = np.array([rng.uniform(-.05, .15), rng.uniform(-.1, .1), rng.uniform(-.01, .25)])
                d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, .3)]); d /= np.linalg.norm(d)
                ref = None
                for k in range(2000):
                    q = o + d * (k * 0.0005)
                    if 0 <= q[0] < W and 0 <= q[1] < H:
                        h = hm[int(q[0] / W * g), int(q[1] / H * g)]
                        if h >= 0 and q[2] <= h:
                            ref = q; break
                    if q[2] < 0:
                        ref = q; break
                T._hm = None; T._hmk = None                 # camino por celdas (el recortado)
                b = T.surface_point(o, d)
                T._hm = (T.positions(), T.topo, hm)       # camino de heightmap completo de v1.3.33
                full = T._surface_point_hf(o, d)
                self.assertEqual(ref is None, b is None, (p, pr)); self.assertEqual(full is None, b is None, (p, pr))
                if ref is not None:
                    np.testing.assert_array_equal(b, full); np.testing.assert_allclose(b, ref, atol=1e-12)

    def test_ray_mt_on_opcional(self):
        c = self.app3d.proc_cfg("pelvis"); c["fisica_perf"] = {"ray_mt": "on"}
        T = self.Tissue3D(c, "media"); W, H = c["field_m"]
        for o, d in _rays(W, H, 30, 9):
            a = T.surface_point(o, d); b = T._surface_point_mt(o, d)
            self.assertEqual(a is None, b is None)
            if a is not None:
                np.testing.assert_array_equal(a, b)

    def test_cache_de_celdas_sigue_a_la_malla(self):
        """Regresion 1.3.34 (test_overlay_v1322 con ray_mt on): si surface() cambia dentro del mismo paso (el test del
        instrumento delante oculta el tejido), height_cells no debe reutilizar las cajas de la malla anterior."""
        T = self.Tissue3D(self.app3d.proc_cfg("pelvis"), "baja")
        T.height_cells([3], [3]); surf = T.surface
        T.surface = lambda: np.zeros((0, 3), np.int32)
        try:
            self.assertEqual(float(T.height_cells([40], [40])[0]), -1.0)       # sin triangulos: celda vacia
        finally:
            T.surface = surf
        T._hmk = None
        T._hm = None; ref = T._heightmap()[40, 40]; T._hm = None
        self.assertEqual(T.height_cells([40], [40])[0], ref)

    def test_mas_rapido_con_cache_de_cajas(self):
        """Dos puntas por frame: la 2.a llamada reutiliza las cajas del paso (no se recalculan)."""
        T = self.T[("pelvis", "media")]; T.__dict__.pop("_tbx", None)
        T._surface_point_mt(np.array([0.05, 0.03, 0.2]), np.array([0, 0, -1.0])); k = T._tbx
        T._surface_point_mt(np.array([0.04, 0.02, 0.2]), np.array([0, 0, -1.0])); self.assertIs(T._tbx, k)


if __name__ == "__main__":
    unittest.main()
