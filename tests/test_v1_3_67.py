"""v1.3.67: Bloque D F5 (Phys): vesicula deformable (cascaron XPBD), OFF por defecto."""
import unittest

import numpy as np

from endotrainer.sim3d import vesicula as VS

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

DT = 1.0 / 60.0


def cfg_colecisto(extra=None):
    from endotrainer.sim3d import app3d, contexto as CX
    cfg = app3d._merge(app3d.proc_cfg("colecistectomia"), extra or {})
    return CX.aplicar(cfg, "colecistectomia")


class Geometria(unittest.TestCase):
    def test_icosfera_cerrada_642_vertices(self):
        V, F = VS.icosfera(3)
        self.assertEqual((len(V), len(F)), (642, 1280))
        E, H, ef, Hi = VS.aristas_y_bisagras(F)
        self.assertEqual(len(E), 1920); self.assertEqual(len(H), 1920)           # variedad cerrada: cada arista con 2 caras
        self.assertTrue((ef >= 0).all())
        self.assertTrue(np.allclose(np.linalg.norm(V, axis=1), 1.0))

    def test_coloreado_sin_vertices_compartidos(self):
        V, F = VS.icosfera(3); E, H, _, _ = VS.aristas_y_bisagras(F)
        for par in (E, H):
            col, nc = VS.colorear(par, len(V)); self.assertLessEqual(nc, VS.NC_MAX)
            for c in range(nc):
                q = par[col == c].ravel(); self.assertEqual(len(q), len(set(q.tolist())))

    def test_pera_positiva_y_dimensiones(self):
        cfg = cfg_colecisto(); pts, rad = VS.cadena_vesicula(cfg)
        self.assertGreaterEqual(len(pts), 6)
        V, F = VS.icosfera(3); X, u, L = VS.forma_pera(pts, rad, V)
        vol = VS.volumen(X, F)
        if vol < 0:
            vol = -vol
        self.assertTrue(20e-6 < vol < 80e-6, vol)              # 20-80 ml (vesicula humana ~30-50 ml)
        self.assertTrue(0.07 < L < 0.12)

    def test_defecto_off(self):
        self.assertFalse(VS.vesicula_on({})); self.assertFalse(VS.vesicula_on({"vesicula": {"on": False}}))
        self.assertTrue(VS.vesicula_on({"vesicula": {"on": "on"}}))
        p = VS.parametros({}); self.assertFalse(p["on"]); self.assertEqual(p["substeps"], 4)


@unittest.skipUnless(HAS_TI, "taichi")
class Dinamica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D
        cls.cfg = cfg_colecisto(); cls.t = Tissue3D(cls.cfg, "test")

    def nueva(self, **kw):
        return VS.Vesicula(self.t, {**self.cfg, "vesicula": {"on": True, **kw}})

    @staticmethod
    def penetracion(v):
        w = 0.0
        for s in range(v.ns):
            if not v.cm0[s]:
                continue
            a, b = v.ca[s], v.cb[s]; ab = b - a; q = np.clip(((v.x - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            d = np.linalg.norm(v.x - (a + q[:, None] * ab), axis=1); pn = v.cr[s] - d; pn[v.exentos[:, s] > 0] = -1.0
            w = max(w, float(pn.max()))
        return w

    def test_reposo_estable_y_se_duerme(self):
        v = self.nueva()
        for i in range(300):
            v.update(i * DT, {}, DT)
        self.assertFalse(np.isnan(v.x).any())
        self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03)
        self.assertLess(float(np.abs(v.x - v.x0).max()), 0.004)      # asienta < 4 mm
        self.assertLess(v.max_stretch, 1.3); self.assertEqual(v.perforaciones, 0)

    def test_fondo_2cm_craneal_sin_interpenetracion_y_volumen_3pc(self):
        v = self.nueva()
        for i in range(60):
            v.update(i * DT, {}, DT)
        i0 = int(np.argmax(v.u)); p0 = v.x[i0].astype(float)
        self.assertTrue(v.try_grasp("R", p0, 1.0)); now = 1.0
        for k in range(190):                                         # 1,67 s de subida (-y = craneal) y 1,5 s de sostener
            now += DT; a = min(1.0, k / 100.0)
            v.update(now, {"R": {"pos": p0 + np.array([0.0, -0.02 * a, 0.0]), "cautery": False}}, DT)
            self.assertLess(self.penetracion(v), 0.0005, k)
            self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03, k)
        self.assertLess(float(v.x[i0, 1] - p0[1]), -0.018)           # el fondo subio ~2 cm
        self.assertEqual(v.perforaciones, 0); self.assertFalse(np.isnan(v.x).any())
        v.soltar("R")
        for k in range(120):
            now += DT; v.update(now, {}, DT)
        self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03); self.assertEqual(v.perforaciones, 0)
        self.assertLess(self.penetracion(v), 0.0005)

    def test_union_se_rompe_con_energia_0p2s(self):
        v = self.nueva(); i = int(np.nonzero(v.aon)[0][0]); n0 = int((v.aon > 0).sum()); now = 0.0
        tip = {"R": {"pos": v.apos[i].astype(float), "cautery": True}}
        for k in range(9):                                           # 0,15 s: aun no
            now += DT; v.update(now, tip, DT)
        self.assertGreater(v.aon[i], 0)
        for k in range(6):                                           # >= 0,2 s
            now += DT; v.update(now, tip, DT)
        self.assertEqual(int(v.aon[i]), 0); self.assertLess(int((v.aon > 0).sum()), n0)
        self.assertEqual(v.perforaciones, 0)

    def test_perforacion_por_energia_evento_y_columna(self):
        v = self.nueva(); N = VS.normales(v.x0.astype(float), v.F)
        j = int(np.nonzero((N[:, 2] > 0.8) & (v.u > 0.4) & (v.u < 0.6))[0][0]); now = 0.0
        tip = {"R": {"pos": v.x[j].astype(float) + N[j] * 0.001, "cautery": True}}
        n_ev = len(getattr(self.t, "events", []))
        for k in range(20):                                          # 0,33 s: aun no (perf_energia_s = 0,5)
            now += DT; v.update(now, tip, DT)
        self.assertEqual(v.perforaciones, 0)
        for k in range(20):
            now += DT; v.update(now, tip, DT)
        self.assertEqual(v.perforaciones, 1); self.assertTrue(v.perforada)
        self.assertLess(len(v.F_vis), len(v.F))                      # agujero: caras sin dibujar
        evs = [e for e in getattr(self.t, "events", [])[n_ev:] if e.get("tipo", e.get("type", e.get("nombre"))) == "vesicula_perforada" or "vesicula_perforada" in str(e)]
        self.assertTrue(evs)

    def test_colision_unidireccional_no_mueve_capsulas(self):
        v = self.nueva(); sa0 = self.t.solver.sa.to_numpy().copy()
        for i in range(30):
            v.update(i * DT, {}, DT)
        self.assertTrue(np.array_equal(sa0, self.t.solver.sa.to_numpy()))
        self.assertEqual(int(v.cm[0]), 0)                            # segmento ficticio 0 fuera


if __name__ == "__main__":
    unittest.main()
